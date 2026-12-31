#!/usr/bin/env python3
"""Stage-2 DDP Distillation Replay & Zero-Modification Plug-In Verifier (`verify_stage2_distill_replay.py`).

Feeds EVERY actually exported `.pkl.gz` from `rfam_teacher_manifest.jsonl` and `tfg_teacher_manifest.jsonl`
directly through the EXACT Stage-1/Stage-2 DDP training data + forward + loss + backward contract:
  1. `T001BioassemblyFeaturizer.load_bioassembly(pkl)`
  2. `T001BioassemblyFeaturizer.build_sample(..., domain="RNA", crop_size=384, full_max_tokens=384,
     training=True, include_gt_labels=True)` (exact `prefetch_worker_v3_full250630.py` contract!)
  3. `Stage2MultiDirRNet2Provider.build_rnet2_cond(bio, ..., training=True, rnet2_drop_prob=0.0)`
     (verifying `has_rnet2=True`, `n_valid_tokens == L`, ZERO `z` allocation!)
  4. 1-step FP32 deterministic `UnifiedFlagshipV3J2Model` forward + Stage-1/2 composite loss
     (`MSELoss + smooth_lddt + DistogramLoss + compute_low_noise_geom_reg_p2 + rg_losses`) + `loss.backward()`!
  5. Asserts finite loss, finite non-zero gradients on `host` & `rnet2_s_branch`, `rnet2_z_params == 0`,
     and `model.verify_frozen_intact() == True`!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

W6_DIR = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w6_stage2_distill_engine")
if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))

import stage2_bioassembly_io as s2io  # noqa: E402
import eval_flagship_v3_j2 as base_ej2  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from protenix.model import utils as _ptx_utils  # noqa: E402
from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
import prefetch_worker_v3_full250630 as pworker  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer  # noqa: E402
from v3_tfg_core import check_fp32_deterministic, lock_fp32_deterministic  # noqa: E402


def _move_sample_to_device(
    samp: Dict[str, Any], rnet2_cond: Dict[str, Any], host: torch.nn.Module, device: torch.device
) -> Dict[str, Any]:
    ifd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in samp["input_feature_dict"].items()}
    ifd.pop("bond_mask", None)
    if "relp" not in ifd:
        ifd = host.relative_position_encoding.generate_relp(ifd)
    ifd = update_input_feature_dict(ifd)
    return {
        "pdb_id": str(samp["pdb_id"]),
        "domain": str(samp.get("domain", "RNA")),
        "ifd": ifd,
        "cond": {
            "rfm_pair": None,
            "rfm_valid": None,
            "rna_2d_available": False,
        },
        "rnet2_cond": {
            "has_rnet2": bool(rnet2_cond["has_rnet2"]),
            "s_rnet": rnet2_cond["s_rnet"].to(device),
            "s_mask": rnet2_cond["s_mask"].to(device),
        },
        "gt_coords": samp["gt_coords"].to(device).float(),
        "gt_atom_mask": samp["gt_atom_mask"].to(device).float(),
        "token_orig_res_id": samp["token_orig_res_id"].to(device),
        "train_o3p_pairs": samp["train_o3p_pairs"].to(device),
        "atom_ref_uid": samp["atom_ref_uid"].to(device),
        "depth_feat": float(samp["depth_feat"]),
        "is_cropped": bool(samp["is_cropped"]),
        "orig_has_protein": bool(samp["orig_has_protein"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Stage-2 DDP Replay (Featurizer + Forward + Backward) on Exported .pkl.gz")
    ap.add_argument("--manifests", type=str, required=True, help="Comma-separated list of manifest JSONL files")
    ap.add_argument("--ckpt_path", type=str, default="")
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--n_cycle", type=int, default=1)
    ap.add_argument("--diff_bs", type=int, default=2)
    ap.add_argument("--out_json", type=Path, default=s2io.W6_DIR / "stage2_replay_verification.json")
    args = ap.parse_args()

    lock_fp32_deterministic()
    check_fp32_deterministic()
    device = torch.device("cuda:0")

    entries: List[Dict[str, Any]] = []
    for mp in [Path(x.strip()) for x in args.manifests.split(",") if x.strip()]:
        assert mp.exists(), f"Missing manifest: {mp}"
        for ln in mp.open("r", encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                r["_manifest"] = str(mp)
                entries.append(r)
    assert entries, "No entries loaded from manifests!"
    print(f"[STAGE2-REPLAY] Verifying {len(entries)} exported .pkl.gz bioassemblies...", flush=True)

    banned, ban_sha = pworker.load_ban_future_250630()
    feat = T001BioassemblyFeaturizer(
        rfm_provider=None,
        banned_template_pdbs=banned,
        rna_msa_index_json=None,
        rna_msa_raw_dir=None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="train",
        ref_pos_augment=False,
        global_cutoff_date=s2io.GLOBAL_CUTOFF_DATE,
    )
    rnet2_prov = s2io.Stage2MultiDirRNet2Provider()

    ckpt_arg = Path(args.ckpt_path) if args.ckpt_path.strip() else None
    model, cfg, model_meta = base_ej2.build_flagship_j2_model(
        ckpt_path=ckpt_arg,
        device=device,
        use_rfm=True,
        use_rnet2=True,
        prebuild_tbm=True,
        n_cycle=int(args.n_cycle),
        n_sample=int(args.diff_bs),
        n_step=200,
    )
    cfg.enable_tf32 = False
    lock_fp32_deterministic()
    check_fp32_deterministic()
    diag = model.checkpoint_diagnostics()
    assert int(diag["rnet2_z_params"]) == 0, f"Forbidden RNet2 z params: {diag}"

    disto_loss_fn = DistogramLoss(min_bin=2.0, max_bin=22.0, no_bins=64).to(device)
    mse_loss_fn = MSELoss().to(device)
    sigma_data = float(getattr(model.host.train_noise_sampler, "sigma_data", 16.0))

    results: List[Dict[str, Any]] = []
    for idx, row in enumerate(entries):
        t0 = time.perf_counter()
        pkl_p = Path(row["bioassembly_pkl"])
        assert pkl_p.exists(), f"Missing exported .pkl.gz: {pkl_p}"
        expected_sha = row.get("bioassembly_pkl_sha256")
        actual_sha = s2io.sha256_file(pkl_p)
        if expected_sha:
            assert actual_sha == expected_sha, f"SHA mismatch on {pkl_p}"

        # 1. Exact prefetch_worker_v3_full250630.py loading + cropping + RNet2 S-only contract!
        bio = feat.load_bioassembly(pkl_p)
        slot_tag = f"W6_REPLAY|{idx}|{row['pdb_id']}"
        samp = feat.build_sample(
            bio,
            domain="RNA",
            slot_seed_tag=slot_tag,
            crop_size=int(args.crop_size),
            full_max_tokens=int(args.crop_size),
            training=True,
            forbidden_centers=None,
            rnp_interface_safe_crop=False,
            force_rna_msa=False,
            include_gt_labels=True,
        )
        rcond = rnet2_prov.build_rnet2_cond(
            bio,
            domain="RNA",
            slot_seed_tag=slot_tag,
            crop_size=int(args.crop_size),
            full_max_tokens=int(args.crop_size),
            training=True,
            rnp_interface_safe_crop=False,
            rnet2_drop_prob=0.0,
            forbidden_centers=None,
        )
        L_crop = int(samp["cropped_n_tokens"])
        assert len(rcond["s_mask"]) == L_crop
        assert bool(rcond["has_rnet2"]) and int(rcond["n_valid_tokens"]) == L_crop, (
            f"RNet2 replay mismatch on {row['pdb_id']}: {rcond}"
        )

        # 2. Exact 1-step forward + composite training loss + backward in pure FP32!
        model.set_train_mode()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)

        sdev = _move_sample_to_device(samp, rcond, model.host, device)
        ifd = sdev["ifd"]
        gt_c = sdev["gt_coords"]
        gt_m = sdev["gt_atom_mask"]
        valid_a = gt_m > 0.5
        supervised_count = int(valid_a.sum().item())
        assert supervised_count == int(gt_c.shape[0]) and supervised_count > 0

        L = int(len(ifd["token_index"]))
        rna_tok = extract_rna_token_mask(ifd, L)
        rep = ifd["distogram_rep_atom_mask"].bool()
        chain = ifd["asym_id"]
        is_rna_a = ifd["is_rna"].bool()
        is_prot_a = ifd["is_protein"].bool()
        is_nuc_a = is_rna_a | ifd["is_dna"].bool()
        a2t = ifd["atom_to_token_idx"].long()
        _cm = crop_masks(
            is_cropped=sdev["is_cropped"],
            visible=valid_a[rep],
            chain=chain,
            original_index=sdev["token_orig_res_id"],
        )

        rnet2_audit: List[Dict[str, Any]] = []
        seed = 20261230 + idx * 17
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        with torch.autocast(device_type="cuda", enabled=False):
            ctx = model.encode_2d(rna_tok, chain, has_protein_context=False, cond=sdev["cond"])
            s_in, s_st, z_st, tbm_applied = model.forward_trunk(
                ifd,
                ctx,
                n_cycle=int(args.n_cycle),
                train_grad=True,
                use_bf16_trunk=False,
                depth_feat=sdev["depth_feat"],
                rnet2_cond=sdev["rnet2_cond"],
                enable_tbm=False,
                rnet2_audit=rnet2_audit,
            )
            z_diff = model.refine_pair(z_st, rna_tok, ctx)
            disto_logits = model.host.distogram_head(z_diff.float())
            l_dist = disto_loss_fn(logits=disto_logits, true_coordinate=gt_c, coordinate_mask=gt_m, rep_atom_mask=rep)
            pair_z = model.host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff.float(), False)
            p_lm, c_l = model.host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

            _rot_rng = np.random.default_rng(seed ^ 0x5A5A5A5A)
            _orig_urr = _ptx_utils.uniform_random_rotation

            def _det_urr(N_sample: int = 1) -> torch.Tensor:
                r = Rotation.random(num=N_sample, random_state=_rot_rng)
                return torch.from_numpy(r.as_matrix()).float()

            _ptx_utils.uniform_random_rotation = _det_urr
            try:
                _, x_den_f, sig_f = sample_diffusion_training(
                    noise_sampler=model.host.train_noise_sampler,
                    denoise_net=model.host.diffusion_module,
                    label_dict={"coordinate": gt_c, "coordinate_mask": gt_m},
                    input_feature_dict=ifd,
                    s_inputs=s_in.float(), s_trunk=s_st.float(), z_trunk=None,
                    pair_z=pair_z, p_lm=p_lm, c_l=c_l,
                    N_sample=int(args.diff_bs), diffusion_chunk_size=1,
                    use_conditioning=True, enable_efficient_fusion=False,
                )
            finally:
                _ptx_utils.uniform_random_rotation = _orig_urr

            with torch.no_grad():
                true_aligned, _ = mse_loss_fn.weighted_rigid_align(
                    pred_coordinate=x_den_f.float(), true_coordinate=gt_c, coordinate_mask=gt_m,
                    is_dna=ifd["is_dna"], is_rna=ifd["is_rna"], is_ligand=ifd["is_ligand"],
                )
            per_sample_scale = (sig_f ** 2 + sigma_data ** 2) / ((sigma_data * sig_f) ** 2)
            atom_sq = (1.0 / 3.0) * (x_den_f.float() - true_aligned.detach()).pow(2).sum(dim=-1) * per_sample_scale[:, None]
            empty = torch.zeros_like(valid_a).unsqueeze(0)
            l_mse = domain_mean(atom_sq, {"rna": (valid_a & is_rna_a).unsqueeze(0), "protein": empty, "interface": empty})
            l_sl = smooth_lddt(x_den_f.float(), gt_c, valid_a, is_nuc_a, chunk=256, rna=is_rna_a, protein=is_prot_a)
            reg = compute_low_noise_geom_reg_p2(
                x_den_f.float(), sig_f.float(), gt_m, a2t, chain,
                sdev["token_orig_res_id"], sdev["train_o3p_pairs"],
                atom_ref_uid=sdev["atom_ref_uid"],
                clash_cut=2.0, bond_lo=1.52, bond_hi=1.70, sigma_gate=2.0, block_size=256,
            )
            rgs = rg_losses(x_den_f.float(), gt_c, valid_a, is_rna_a, is_cropped=sdev["is_cropped"], low_noise=(sig_f < 2.0))
            loss = 4.0 * (l_mse + l_sl) + 1.0 * l_dist + 0.05 * reg["loss_clash"] + 0.05 * reg["loss_bond"] + 0.05 * rgs["rna"]
            assert torch.isfinite(loss), f"Non-finite loss on {row['pdb_id']}!"
            loss.backward()

        # Verify finite & non-zero gradients on host and rnet2_s_branch
        pmap = dict(model.named_parameters())
        host_gn2 = 0.0
        host_finite = True
        for n in model.host_trainable_names:
            g = pmap[n].grad
            if g is not None:
                if not torch.isfinite(g).all():
                    host_finite = False
                host_gn2 += float(g.float().pow(2).sum().item())
        rnet2_gn2 = 0.0
        rnet2_finite = True
        for n in model.rnet2_trainable_names:
            g = pmap[n].grad
            if g is not None:
                if not torch.isfinite(g).all():
                    rnet2_finite = False
                rnet2_gn2 += float(g.float().pow(2).sum().item())

        host_gn = float(np.sqrt(host_gn2))
        rnet2_gn = float(np.sqrt(rnet2_gn2))
        frozen_intact = bool(model.verify_frozen_intact())
        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        assert host_finite and rnet2_finite and host_gn > 0.0 and rnet2_gn > 0.0 and frozen_intact, (
            f"Replay grad check failed on {row['pdb_id']}: host_gn={host_gn}, rnet2_gn={rnet2_gn}, frozen={frozen_intact}"
        )

        rec = {
            "pdb_id": str(row["pdb_id"]),
            "bioassembly_pkl": str(pkl_p),
            "bioassembly_pkl_sha256": actual_sha,
            "n_tokens": L_crop,
            "n_atoms": int(gt_c.shape[0]),
            "supervised_atoms": supervised_count,
            "is_cropped": bool(sdev["is_cropped"]),
            "rnet2_has": bool(rcond["has_rnet2"]),
            "rnet2_n_valid": int(rcond["n_valid_tokens"]),
            "rnet2_z_allocated": False,
            "tbm_applied": bool(tbm_applied),
            "loss": round(float(loss.detach().item()), 6),
            "l_mse": round(float(l_mse.detach().item()), 5),
            "l_slddt": round(float(l_sl.detach().item()), 5),
            "l_dist": round(float(l_dist.detach().item()), 5),
            "host_grad_norm": round(host_gn, 5),
            "rnet2_s_grad_norm": round(rnet2_gn, 5),
            "all_grads_finite": True,
            "frozen_host_intact": frozen_intact,
            "peak_vram_gib": peak_gib,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        results.append(rec)
        model.zero_grad(set_to_none=True)
        del sdev, ctx, s_in, s_st, z_st, z_diff, disto_logits, pair_z, p_lm, c_l, x_den_f, loss
        torch.cuda.empty_cache()
        print(
            f"[STAGE2-REPLAY PASS] {rec['pdb_id']} L={L_crop} atoms={supervised_count} "
            f"loss={rec['loss']:.4f} host_gn={host_gn:.3f} rnet2_gn={rnet2_gn:.4f} "
            f"vram={peak_gib:.2f}GiB {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    out_obj = {
        "verifier": "verify_stage2_distill_replay_v1",
        "ban_future_250630_sha256": ban_sha,
        "model_meta": model_meta,
        "rnet2_z_params": int(diag["rnet2_z_params"]),
        "n_verified_pkls": len(results),
        "all_replay_passed": True,
        "records": results,
    }
    out_sha = s2io.atomic_write_json(args.out_json, out_obj)
    print(f"[STAGE2-REPLAY ALL PASS] {len(results)}/{len(results)} .pkl.gz -> {args.out_json} ({out_sha[:16]})", flush=True)


if __name__ == "__main__":
    main()
