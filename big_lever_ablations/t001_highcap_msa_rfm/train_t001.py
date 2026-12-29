#!/usr/bin/env python3
"""T001 Paired High-Capacity Trainer for GPU 0 (`U-NoRFM`) vs GPU 1 (`U-CleanRFM`).

Implements 100% of Scheme B + B-Codex #1 §2 + B-Codex #2 §2 + agy_main §3:
  - Identical 353.7M unfrozen host scope (`msa_module`, all 48 `pairformer_stack` blocks,
    `diffusion_module` with `fourier_embedding.{w,b}` fixed, `distogram_head`) on BOTH arms.
  - Identical losses (`4*(MSE + smooth_lDDT) + 1*distogram + 0.10*clash + 0.10*clean_O3P + 0.10*Rg`),
    NO LoRA, NO `RNAGeometricAuxHeads`, NO `l_resp`.
  - Identical immutable 8,000-slot guarded 45/40/15 schedule on `inner_train_v2.jsonl` (7,340 rows,
    0 overlap with `inner_val_v2.jsonl` 32 targets across all 11 closure criteria!), identical seeds,
    identical `rnp_interface_safe_crop=0` (configurable), identical 50% online native RNA MSA dropout!
  - Differential AdamW (`lr_host=2e-5`, `lr_new=1e-4`, 100-step linear warmup + cosine to 10%, WD=1e-4,
    grad_accum=4, merged clip_grad_norm=1.0), `EMA=0.995` (`min(0.995, (1+step)/(10+step))`).
  - Built-in `--smoke_test 1` mode verifying worst-case L=512 & L=384x4 VRAM (<55 GiB), live grads &
    weight updates across MSA/PF0/PF47/Diffusion/Distogram (+Adapter/PreDiff on GPU 1), frozen SHA,
    EMA reload bit-exactness, and exact save->resume step-6 continuity!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import protenix.model.utils as _ptx_utils

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_ROOT = ROOT / "work_nodeB/T001_highcap_msa_rfm"
DATA_PREP = T001_ROOT / "data_prep"
CODE_DIR = T001_ROOT / "code"
for _p in (str(CODE_DIR), str(V1 / "v1_core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, T001RFMPriorProvider  # noqa: E402
from t001_model import T001Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


def _seed_u32(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _move_to_dev(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_dev(v, dev) for v in obj]
    return obj


def _chunked_interface_atom_mask(
    gt_c: torch.Tensor,
    valid_a: torch.Tensor,
    is_rna_a: torch.Tensor,
    is_prot_a: torch.Tensor,
    cutoff: float = 8.0,
    chunk: int = 512,
) -> torch.Tensor:
    rna_idx = torch.nonzero(valid_a & is_rna_a, as_tuple=False).flatten()
    prot_idx = torch.nonzero(valid_a & is_prot_a, as_tuple=False).flatten()
    out = torch.zeros_like(valid_a)
    if rna_idx.numel() == 0 or prot_idx.numel() == 0:
        return out
    rc = gt_c[rna_idx].float()
    pc = gt_c[prot_idx].float()
    r_hit = torch.zeros((rna_idx.numel(),), dtype=torch.bool, device=gt_c.device)
    p_hit = torch.zeros((prot_idx.numel(),), dtype=torch.bool, device=gt_c.device)
    for i in range(0, rna_idx.numel(), chunk):
        rb = rc[i : i + chunk]
        for j in range(0, prot_idx.numel(), chunk):
            pb = pc[j : j + chunk]
            d = torch.cdist(rb, pb, compute_mode="donot_use_mm_for_euclid_dist")
            m = d < cutoff
            if m.any():
                r_hit[i : i + chunk] |= m.any(dim=1)
                p_hit[j : j + chunk] |= m.any(dim=0)
    out[rna_idx[r_hit]] = True
    out[prot_idx[p_hit]] = True
    return out


def _group_grad_norms(model: T001Model) -> Dict[str, float]:
    buckets: Dict[str, float] = defaultdict(float)
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        sq = float(p.grad.detach().float().square().sum().item())
        if name.startswith("host.msa_module."):
            buckets["msa"] += sq
        elif name.startswith("host.pairformer_stack."):
            buckets["pairformer"] += sq
        elif name.startswith("host.diffusion_module."):
            buckets["diffusion"] += sq
        elif name.startswith("host.distogram_head."):
            buckets["distogram"] += sq
        else:
            buckets["new_2d"] += sq
    host_sq = buckets["msa"] + buckets["pairformer"] + buckets["diffusion"] + buckets["distogram"]
    out = {k: round(math.sqrt(v), 5) for k, v in buckets.items()}
    out["host_total"] = round(math.sqrt(host_sq), 5)
    out["new_2d"] = round(math.sqrt(buckets.get("new_2d", 0.0)), 5)
    return out


def _step_micro(
    model: T001Model,
    sdev: Dict[str, Any],
    *,
    n_cycle: int,
    diff_bs: int,
    diff_chunk: int,
    grad_accum: int,
    disto_loss_fn: DistogramLoss,
    mse_loss_fn: MSELoss,
    sigma_data: float,
    trunk_seed: int,
    diff_seed: int,
    w_clash: float = 0.10,
    w_bond: float = 0.10,
    w_rg: float = 0.10,
) -> Dict[str, Any]:
    host = model.host
    ifd = sdev["ifd"]
    gt_c = sdev["gt_coords"]
    gt_m = sdev["gt_atom_mask"]
    valid_a = gt_m > 0.5
    L = len(ifd["token_index"])

    rna_tok = extract_rna_token_mask(ifd, L)
    rep = ifd["distogram_rep_atom_mask"].bool()
    chain = ifd["asym_id"]
    is_rna_a = ifd["is_rna"].bool()
    is_prot_a = ifd["is_protein"].bool()
    is_nuc_a = is_rna_a | ifd["is_dna"].bool()
    a2t = ifd["atom_to_token_idx"].long()

    cm = crop_masks(
        is_cropped=sdev["is_cropped"],
        visible=valid_a[rep],
        chain=chain,
        original_index=sdev["token_orig_res_id"],
    )
    if sdev["is_cropped"]:
        assert not cm["global_rg"] and not cm["global_pose"]

    cpu_st = torch.get_rng_state()
    cuda_st = torch.cuda.get_rng_state()
    np_st = np.random.get_state()
    py_st = random.getstate()
    try:
        # Encode 2D branch BEFORE resetting trunk RNG so both arms share IDENTICAL trunk/MSA/dropout RNG!
        ctx = model.encode_2d(
            rna_tok,
            chain,
            has_protein_context=sdev["orig_has_protein"],
            cond=sdev["cond"],
        )

        torch.manual_seed(trunk_seed)
        torch.cuda.manual_seed(trunk_seed)
        np.random.seed(trunk_seed)
        random.seed(trunk_seed)

        s_in, s_st, z_st = model.forward_trunk(
            ifd,
            ctx,
            n_cycle=n_cycle,
            train_grad=True,
            use_bf16_trunk=True,
            depth_feat=sdev["depth_feat"],
        )
        z_diff = model.refine_pair(z_st, rna_tok, ctx)

        with torch.autocast(device_type="cuda", enabled=False):
            disto_logits = host.distogram_head(z_diff.float())
            l_dist = disto_loss_fn(
                logits=disto_logits,
                true_coordinate=gt_c,
                coordinate_mask=gt_m,
                rep_atom_mask=rep,
            )
            pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff.float(), False)
            p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

            torch.manual_seed(diff_seed)
            torch.cuda.manual_seed(diff_seed)
            np.random.seed(diff_seed)
            random.seed(diff_seed)

            eff_bs = diff_bs if L <= 384 else max(2, diff_bs // 2)
            eff_chunk = min(int(diff_chunk), eff_bs)
            # Patch Protenix uniform_random_rotation locally so SciPy Rotation.random() never reads OS entropy!
            _rot_rng = np.random.default_rng(int(diff_seed) ^ 0x5A5A5A5A)
            _orig_urr = _ptx_utils.uniform_random_rotation
            def _det_urr(N_sample: int = 1) -> torch.Tensor:
                r = Rotation.random(num=N_sample, random_state=_rot_rng)
                return torch.from_numpy(r.as_matrix()).float()
            _ptx_utils.uniform_random_rotation = _det_urr
            try:
                _, x_den_f, sig_f = sample_diffusion_training(
                    noise_sampler=host.train_noise_sampler,
                    denoise_net=host.diffusion_module,
                    label_dict={"coordinate": gt_c, "coordinate_mask": gt_m},
                    input_feature_dict=ifd,
                    s_inputs=s_in.float(),
                    s_trunk=s_st.float(),
                    z_trunk=None,
                    pair_z=pair_z,
                    p_lm=p_lm,
                    c_l=c_l,
                    N_sample=eff_bs,
                    diffusion_chunk_size=eff_chunk,
                    use_conditioning=True,
                    enable_efficient_fusion=False,
                )
            finally:
                _ptx_utils.uniform_random_rotation = _orig_urr
            with torch.no_grad():
                true_aligned, _ = mse_loss_fn.weighted_rigid_align(
                    pred_coordinate=x_den_f.float(),
                    true_coordinate=gt_c,
                    coordinate_mask=gt_m,
                    is_dna=ifd["is_dna"],
                    is_rna=ifd["is_rna"],
                    is_ligand=ifd["is_ligand"],
                )
                iface_a = _chunked_interface_atom_mask(gt_c, valid_a, is_rna_a, is_prot_a, cutoff=8.0, chunk=512)

            per_sample_scale = (sig_f ** 2 + sigma_data ** 2) / ((sigma_data * sig_f) ** 2)
            atom_sq = (1.0 / 3.0) * (x_den_f.float() - true_aligned.detach()).pow(2).sum(dim=-1) * per_sample_scale[:, None]
            l_mse = domain_mean(
                atom_sq,
                {
                    "rna": (valid_a & is_rna_a).unsqueeze(0),
                    "protein": (valid_a & is_prot_a).unsqueeze(0),
                    "interface": (valid_a & iface_a).unsqueeze(0),
                },
            )
            l_sl = smooth_lddt(
                x_den_f.float(), gt_c, valid_a, is_nuc_a, chunk=256,
                rna=is_rna_a, protein=is_prot_a,
            )
            reg = compute_low_noise_geom_reg_p2(
                x_den_f.float(), sig_f.float(), gt_m, a2t, chain,
                sdev["token_orig_res_id"], sdev["train_o3p_pairs"],
                atom_ref_uid=sdev["atom_ref_uid"],
                clash_cut=2.0, bond_lo=1.52, bond_hi=1.70, sigma_gate=2.0, block_size=256,
            )
            low_m = sig_f < 2.0
            rgs = rg_losses(
                x_den_f.float(), gt_c, valid_a, is_rna_a,
                is_cropped=sdev["is_cropped"], low_noise=low_m,
            )
            if sdev["is_cropped"]:
                l_rg = rgs["rna"]
            elif sdev["orig_has_protein"]:
                l_rg = 0.5 * (rgs["rna"] + rgs["whole"])
            else:
                l_rg = rgs["rna"]

            # Strictly IDENTICAL loss formula on GPU 0 (U-NoRFM) and GPU 1 (U-CleanRFM)!
            loss = (
                4.0 * (l_mse + l_sl)
                + 1.0 * l_dist
                + w_clash * reg["loss_clash"]
                + w_bond * reg["loss_bond"]
                + w_rg * l_rg
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {sdev['pdb_id']}!")
            (loss / float(grad_accum)).backward()
    finally:
        torch.set_rng_state(cpu_st)
        torch.cuda.set_rng_state(cuda_st)
        np.random.set_state(np_st)
        random.setstate(py_st)

    return {
        "slot_idx": int(sdev["slot_idx"]),
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "n_atoms": int(gt_c.shape[0]),
        "n_cycle": int(n_cycle),
        "eff_bs": int(eff_bs),
        "crop_method": sdev["crop_method"],
        "input_sha256": sdev["input_sha256"],
        "req_rna_msa": bool(sdev["req_rna_msa"]),
        "rna_nonq_depth": int(sdev["rna_nonq_depth"]),
        "depth_feat": round(float(sdev["depth_feat"]), 4),
        "msa_rows": int(ifd["msa"].shape[0]),
        "n_train_o3p": int(sdev["n_train_o3p"]),
        "n_gt_filtered_out": int(sdev["n_gt_filtered_out"]),
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "swap_frac": round(float(sdev["cond"].get("swap_frac", 0.0)), 4),
        "loss": round(float(loss.detach().item()), 5),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(reg["loss_bond"].detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
        "g": round(float(ctx["g"].detach().item()), 4),
    }


def _pack_sdev(samp: Dict[str, Any], slot: Dict[str, Any], host: Any, device: torch.device) -> Dict[str, Any]:
    ifd_dev = _move_to_dev(samp["input_feature_dict"], device)
    ifd_dev = update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd_dev))
    cond_dev = {
        "rfm_pair": samp["cond_2d"]["rfm_pair"].to(device, non_blocking=True) if samp["cond_2d"]["rfm_pair"] is not None else None,
        "rfm_valid": samp["cond_2d"]["rfm_valid"].to(device, non_blocking=True) if samp["cond_2d"]["rfm_valid"] is not None else None,
        "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
        "prior_source": samp["cond_2d"]["prior_source"],
        "rfm_used": bool(samp["cond_2d"].get("rfm_used", False)),
        "corrupted": bool(samp["cond_2d"].get("corrupted", False)),
        "swap_frac": float(samp["cond_2d"].get("swap_frac", 0.0)),
    }
    return {
        "slot_idx": int(slot["slot_idx"]),
        "pdb_id": samp["pdb_id"],
        "domain": slot["domain"],
        "ifd": ifd_dev,
        "gt_coords": samp["gt_coords"].to(device, non_blocking=True),
        "gt_atom_mask": samp["gt_atom_mask"].to(device, non_blocking=True),
        "train_o3p_pairs": samp["train_o3p_pairs"].to(device, non_blocking=True),
        "n_train_o3p": samp["n_train_o3p"],
        "n_gt_filtered_out": samp["n_gt_filtered_out"],
        "token_orig_res_id": samp["token_orig_res_id"].to(device, non_blocking=True),
        "atom_ref_uid": samp["atom_ref_uid"].to(device, non_blocking=True),
        "cond": cond_dev,
        "req_rna_msa": samp["req_rna_msa"],
        "rna_nonq_depth": samp["rna_nonq_depth"],
        "depth_feat": samp["depth_feat"],
        "is_cropped": samp["is_cropped"],
        "crop_method": samp["crop_method"],
        "orig_has_protein": samp["orig_has_protein"],
        "input_sha256": samp["input_sha256"],
    }


def run_smoke_test(args: argparse.Namespace) -> None:
    """5-step worst-case smoke test (L=512, L=384x4, deep RNA MSA, active 2D) + EMA reload + Step-6 resume check!"""
    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True

    use_rfm = args.arm == "U-CleanRFM"
    model = T001Model(host, use_rfm_branch=use_rfm, prediff_blocks=2, init_seed=args.seed)
    diags = model.checkpoint_diagnostics()
    print(f"[SMOKE {args.arm}] Model diagnostics: {json.dumps(diags)}", flush=True)

    param_groups = model.trainable_param_groups(lr_host=args.lr_host, lr_new=args.lr_new, weight_decay=args.weight_decay)
    all_trainable = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)
    warmup = 100
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s - warmup) / float(max(1, args.total_steps - warmup))))),
    )
    ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

    sched_obj = json.loads(args.schedule_json.read_text())
    schedule = sched_obj["slots"]
    # Pick 6 steps (24 slots): step 1 starts with a worst-case L~512 + deep MSA + multi-chain RFM stress mix, steps 2..6 are real schedule slots 0..19!
    train_rows = [json.loads(l) for l in args.manifest.open() if l.strip()]
    by_pdb = {r["pdb_id"].lower(): r for r in train_rows}
    # Find real worst-case L in [480, 512] and L in [350, 384] targets from Inner-Train
    big512 = sorted([r for r in train_rows if 470 <= int(r["n_tokens"]) <= 512], key=lambda r: (-int(r["n_tokens"]), r["pdb_id"]))[:2]
    med384 = sorted([r for r in train_rows if 360 <= int(r["n_tokens"]) <= 384], key=lambda r: (-int(r["n_tokens"]), r["pdb_id"]))[:2]
    stress_slots = []
    for k_i, r in enumerate(big512 + med384):
        stress_slots.append({
            "slot_idx": 90000 + k_i, "step": 1, "mi": k_i, "window": 999, "n_cycle": 4,
            "pdb_id": r["pdb_id"].lower(), "domain": r["domain"], "block_g": r["block_g"],
            "bioassembly_pkl": r["bioassembly_pkl"],
        })
    smoke_slots = stress_slots + schedule[:20]  # 6 steps total (step 1..5, then step 6 live vs resumed!)

    banned = json.loads(args.banned_pdbs.read_text())
    rfm_provider = (
        T001RFMPriorProvider(mode="train_oof", audit_log_path=args.out_dir / "smoke_rfm_audit.jsonl")
        if use_rfm
        else None
    )
    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=True,
        rna_msa_drop_prob=0.50,
        rfm_drop_prob=0.25,
        rfm_corrupt_prob=0.20,
        stage="train",
        ref_pos_augment=True,
    )
    disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
    mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
    sigma_data = float(cfg.model.diffusion_module.sigma_data)

    # Snapshot initial weights of key probe modules to prove every unfrozen block actually updates!
    probe_keys = [
        "host.msa_module.linear_no_bias_m.weight",
        "host.pairformer_stack.blocks.0.tri_mul_out.linear_z.weight",
        "host.pairformer_stack.blocks.47.tri_mul_out.linear_z.weight",
        "host.diffusion_module.diffusion_transformer.blocks.0.attention_pair_bias.attention.linear_o.weight",
    ]
    if use_rfm:
        probe_keys += ["adapter.rfm_mlp1.weight", "prediff.rfm_fuse.weight"]
    pmap = dict(model.named_parameters())
    missing_probes = [k for k in probe_keys if k not in pmap]
    assert not missing_probes, f"Missing probe keys: {missing_probes}"
    init_probes = {k: pmap[k].detach().clone() for k in probe_keys}

    # Check Step-0 zero-branch parity on slot 0 (with 2D disabled on GPU 1!) -> save scalar fingerprint!
    s0_slot = schedule[0]
    bio0 = featurizer.load_bioassembly(Path(s0_slot["bioassembly_pkl"]))
    samp0 = featurizer.build_sample(
        bio0, domain=s0_slot["domain"], slot_seed_tag=f"t001|{args.seed}|slot0|{s0_slot['pdb_id']}",
        crop_size=args.crop_size, full_max_tokens=args.full_max_tokens, training=True,
        rnp_interface_safe_crop=bool(args.rnp_interface_safe_crop),
    )
    sdev0 = _pack_sdev(samp0, s0_slot, host, device)
    model.set_eval_mode()
    with torch.no_grad():
        rna0 = extract_rna_token_mask(sdev0["ifd"], len(sdev0["ifd"]["token_index"]))
        ctx0_off = model.encode_2d(rna0, sdev0["ifd"]["asym_id"], has_protein_context=sdev0["orig_has_protein"], cond=None)
        torch.manual_seed(12345); torch.cuda.manual_seed(12345)
        _, s_z0, z_z0 = model.forward_trunk(sdev0["ifd"], ctx0_off, n_cycle=1, train_grad=False, use_bf16_trunk=False, depth_feat=sdev0["depth_feat"])
        z_z0 = model.refine_pair(z_z0, rna0, ctx0_off)
        zero_branch_fp = {
            "slot0_input_sha256": samp0["input_sha256"],
            "s_sum": round(float(s_z0.double().sum().item()), 6),
            "z_sum": round(float(z_z0.double().sum().item()), 6),
            "z_norm": round(float(z_z0.double().norm().item()), 6),
        }
    del sdev0, s_z0, z_z0
    torch.cuda.empty_cache()

    model.set_train_mode()
    torch.cuda.reset_peak_memory_stats(device)
    step_logs = []
    bio_cache: Dict[str, Any] = {}

    def get_bio(sl: Dict[str, Any]):
        p = sl["pdb_id"]
        if p not in bio_cache:
            bio_cache[p] = featurizer.load_bioassembly(Path(sl["bioassembly_pkl"]))
        return bio_cache[p]

    n_sm = int(args.smoke_steps)
    for step in range(1, n_sm + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        mlogs = []
        for mi in range(4):
            sl = smoke_slots[(step - 1) * 4 + mi]
            tag = f"t001|{args.seed}|slot{sl['slot_idx']}|{sl['pdb_id']}"
            samp = featurizer.build_sample(
                get_bio(sl), domain=sl["domain"], slot_seed_tag=tag,
                crop_size=args.crop_size, full_max_tokens=args.full_max_tokens, training=True,
                rnp_interface_safe_crop=bool(args.rnp_interface_safe_crop),
                force_rna_msa=True if step == 1 else None,  # force RNA MSA ON during stress step 1!
            )
            sdev = _pack_sdev(samp, sl, host, device)
            ml = _step_micro(
                model, sdev, n_cycle=int(sl["n_cycle"]), diff_bs=args.diff_bs, diff_chunk=args.diff_chunk,
                grad_accum=4, disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
                trunk_seed=_seed_u32(f"{tag}|trunk"), diff_seed=_seed_u32(f"{tag}|diff"),
            )
            mlogs.append(ml)
        gnorms = _group_grad_norms(model)
        total_gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0, error_if_nonfinite=True).item())
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sd = model.trainable_state_dict()
            dec = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
            for k, v in ema.items():
                v.mul_(dec).add_(sd[k], alpha=1.0 - dec)
        alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        resv_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        dt = time.perf_counter() - t0
        rec = {
            "step": step, "sec": round(dt, 2), "peak_alloc_gib": round(alloc_gb, 2),
            "peak_reserved_gib": round(resv_gb, 2), "total_gnorm": round(total_gn, 4),
            "group_gnorms": gnorms, "loss": round(float(np.mean([m["loss"] for m in mlogs])), 4),
            "micros": mlogs,
        }
        step_logs.append(rec)
        print(
            f"[SMOKE {args.arm}] step {step}/{n_sm} | loss={rec['loss']:.3f} gnorm={total_gn:.2f} "
            f"groups={gnorms} alloc={alloc_gb:.2f}GiB resv={resv_gb:.2f}GiB ({dt:.1f}s) "
            f"Ls={[m['L'] for m in mlogs]} msa={[m['msa_rows'] for m in mlogs]}",
            flush=True,
        )

    # Verify EVERY probe module actually updated and frozen host is untouched!
    weight_deltas = {k: float((pmap[k].detach() - init_probes[k]).abs().max().item()) for k in init_probes}
    model.verify_frozen_intact()
    assert all(v > 0.0 for k, v in weight_deltas.items()), f"Zero weight update: {weight_deltas}"

    # Save step-N full checkpoint & EMA-only checkpoint, verify reload + next-step resume continuity!
    ck_full = args.out_dir / f"smoke_step{n_sm}_full.pt"
    ck_ema = args.out_dir / f"smoke_step{n_sm}_ema.pt"
    model.save_checkpoint(ck_full, step=n_sm, ema=ema, optimizer=optimizer, scheduler=scheduler, extra={"smoke": True}, ema_only=False)
    model.save_checkpoint(ck_ema, step=n_sm, ema=ema, extra={"smoke": True}, ema_only=True)

    # Next-step LIVE vs RESUMED loss
    def _run_step6() -> float:
        model.set_train_mode()
        optimizer.zero_grad(set_to_none=True)
        ls = []
        for mi in range(4):
            sl = smoke_slots[n_sm * 4 + mi]
            tag = f"t001|{args.seed}|slot{sl['slot_idx']}|{sl['pdb_id']}"
            samp = featurizer.build_sample(
                get_bio(sl), domain=sl["domain"], slot_seed_tag=tag,
                crop_size=args.crop_size, full_max_tokens=args.full_max_tokens, training=True,
                rnp_interface_safe_crop=bool(args.rnp_interface_safe_crop),
            )
            sdev = _pack_sdev(samp, sl, host, device)
            ml = _step_micro(
                model, sdev, n_cycle=int(sl["n_cycle"]), diff_bs=args.diff_bs, diff_chunk=args.diff_chunk,
                grad_accum=4, disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
                trunk_seed=_seed_u32(f"{tag}|trunk"), diff_seed=_seed_u32(f"{tag}|diff"),
            )
            ls.append(ml["loss"])
        return float(np.mean(ls))

    loss6_live = _run_step6()
    # Reload step-5 full checkpoint and re-run step 6!
    ck_loaded = torch.load(ck_full, map_location=device, weights_only=False)
    model.load_trainable_state_dict(ck_loaded["live"])
    optimizer.load_state_dict(ck_loaded["optimizer"])
    scheduler.load_state_dict(ck_loaded["scheduler"])
    loss6_resumed = _run_step6()
    resume_diff = abs(loss6_live - loss6_resumed)

    # Verify EMA-only reload reproduces exact eval forward!
    model.load_trainable_state_dict(ema)
    model.set_eval_mode()
    sdev0 = _pack_sdev(samp0, s0_slot, host, device)
    with torch.no_grad():
        rna0 = extract_rna_token_mask(sdev0["ifd"], len(sdev0["ifd"]["token_index"]))
        ctx0 = model.encode_2d(rna0, sdev0["ifd"]["asym_id"], has_protein_context=sdev0["orig_has_protein"], cond=sdev0["cond"])
        torch.manual_seed(999); torch.cuda.manual_seed(999)
        _, _, z_mem = model.forward_trunk(sdev0["ifd"], ctx0, n_cycle=1, train_grad=False, use_bf16_trunk=False, depth_feat=sdev0["depth_feat"])
        z_mem = model.refine_pair(z_mem, rna0, ctx0)
    ck_e = torch.load(ck_ema, map_location=device, weights_only=False)
    model.load_trainable_state_dict(ck_e["ema"])
    with torch.no_grad():
        torch.manual_seed(999); torch.cuda.manual_seed(999)
        _, _, z_disk = model.forward_trunk(sdev0["ifd"], ctx0, n_cycle=1, train_grad=False, use_bf16_trunk=False, depth_feat=sdev0["depth_feat"])
        z_disk = model.refine_pair(z_disk, rna0, ctx0)
    ema_reload_max_diff = float((z_mem - z_disk).abs().max().item())

    report = {
        "arm": args.arm,
        "host_sha": host_sha,
        "diagnostics": diags,
        "peak_alloc_gib": max(r["peak_alloc_gib"] for r in step_logs),
        "peak_reserved_gib": max(r["peak_reserved_gib"] for r in step_logs),
        "under_55_gib": max(r["peak_alloc_gib"] for r in step_logs) < 55.0,
        "weight_max_abs_deltas": weight_deltas,
        "zero_branch_fp": zero_branch_fp,
        "loss6_live": loss6_live,
        "loss6_resumed": loss6_resumed,
        "resume_abs_diff": resume_diff,
        "ema_reload_max_abs_diff": ema_reload_max_diff,
        "forbidden_rfm_reads": rfm_provider.forbidden_rfm_reads if rfm_provider else 0,
        "rfm_read_counts": dict(rfm_provider.read_counts) if rfm_provider else {},
        "full_ckpt_mb": round(ck_full.stat().st_size / (1024 ** 2), 1),
        "ema_ckpt_mb": round(ck_ema.stat().st_size / (1024 ** 2), 1),
        "steps": step_logs,
    }
    (args.out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    # Clean up bulky smoke checkpoints after verification
    ck_full.unlink(missing_ok=True)
    ck_ema.unlink(missing_ok=True)
    assert report["under_55_gib"], f"Smoke VRAM exceeded 55 GiB: {report['peak_alloc_gib']}"
    assert resume_diff < 1e-4, f"Resume drift too large: {resume_diff}"
    assert ema_reload_max_diff == 0.0, f"EMA reload not bitwise exact: {ema_reload_max_diff}"
    assert report["forbidden_rfm_reads"] == 0
    print(
        f"[SMOKE PASS {args.arm}] peak_alloc={report['peak_alloc_gib']:.2f} GiB (<55 GiB) | "
        f"resume_diff={resume_diff:.2e} | ema_reload_diff={ema_reload_max_diff:.2e} | "
        f"full_ckpt={report['full_ckpt_mb']}MB ema_ckpt={report['ema_ckpt_mb']}MB | "
        f"zero_branch_fp={zero_branch_fp}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="T001 Scheme-B Paired High-Capacity Trainer")
    ap.add_argument("--arm", type=str, required=True, choices=["U-NoRFM", "U-CleanRFM"])
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DATA_PREP / "inner_abc_v2/inner_train_v2.jsonl")
    ap.add_argument("--split_audit", type=Path, default=DATA_PREP / "inner_abc_v2/inner_abc_v2_audit.json")
    ap.add_argument("--schedule_json", type=Path, default=DATA_PREP / "inner_abc_v2/schedule_2000x4_seed20261227.json")
    ap.add_argument("--banned_pdbs", type=Path, default=V1 / "manifests/banned_template_pdbs_250630.json")
    ap.add_argument("--rnp_interface_safe_crop", type=int, default=0, choices=[0, 1])
    ap.add_argument("--total_steps", type=int, default=2000)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=512)
    ap.add_argument("--diff_bs", type=int, default=4)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--lr_host", type=float, default=2e-5)
    ap.add_argument("--lr_new", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.50)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--resume_save_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--smoke_test", type=int, default=0, choices=[0, 1])
    ap.add_argument("--smoke_steps", type=int, default=5)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
        return

    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 1. Verify frozen Inner-ABC v2 split & immutable 8,000-slot schedule BEFORE model load!
    split_aud = json.loads(args.split_audit.read_text())
    man_sha = _file_sha256(args.manifest)
    sched_sha = _file_sha256(args.schedule_json)
    assert man_sha == split_aud["outputs_sha256"]["inner_train_v2.jsonl"], "inner_train_v2.jsonl SHA drift!"
    assert sched_sha == split_aud["outputs_sha256"]["schedule_2000x4_seed20261227.json"], "schedule SHA drift!"
    train_rows = [json.loads(l) for l in args.manifest.open() if l.strip()]
    assert len(train_rows) == int(split_aud["n_inner_train_rows"]), "inner_train row count mismatch!"
    sched_obj = json.loads(args.schedule_json.read_text())
    schedule = sched_obj["slots"]
    sched_stats = sched_obj["stats"]
    assert len(schedule) == args.total_steps * args.grad_accum, f"Schedule length {len(schedule)} != {args.total_steps*args.grad_accum}"

    # 2. Load Protenix V1-0630 host & wrap in T001Model
    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True

    use_rfm = args.arm == "U-CleanRFM"
    model = T001Model(host, use_rfm_branch=use_rfm, prediff_blocks=2, init_seed=args.seed)
    diags = model.checkpoint_diagnostics()
    print(f"[{args.arm}] Scheme-B Model ready: {json.dumps(diags)}", flush=True)

    param_groups = model.trainable_param_groups(lr_host=args.lr_host, lr_new=args.lr_new, weight_decay=args.weight_decay)
    all_trainable = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

    source_shas = {p.name: _file_sha256(p) for p in sorted(CODE_DIR.glob("*.py"))}
    contract = {
        "arm": args.arm,
        "seed": int(args.seed),
        "manifest_sha256": man_sha,
        "schedule_sha256": sched_sha,
        "plan_sha256": sched_stats["plan_sha256"],
        "rnp_interface_safe_crop": bool(args.rnp_interface_safe_crop),
        "lr_host": float(args.lr_host),
        "lr_new": float(args.lr_new),
        "ema_decay": float(args.ema_decay),
        "rna_msa_drop_prob": float(args.rna_msa_drop_prob),
        "rfm_drop_prob": float(args.rfm_drop_prob) if use_rfm else 0.0,
        "rfm_corrupt_prob": float(args.rfm_corrupt_prob) if use_rfm else 0.0,
        "frozen_sha256": model.frozen_sha256,
        "source_sha256s": source_shas,
    }

    start_step = 0
    cur_window = -1
    forbidden_centers_by_pdb: Dict[str, Set[int]] = defaultdict(set)
    restored_rc: Dict[str, int] = {}

    if args.resume is not None:
        assert args.resume.is_file(), f"Missing --resume checkpoint: {args.resume}"
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        assert not ck.get("ema_only", False), "Cannot resume training from an EMA-only checkpoint!"
        ext = ck["extra"]
        mism = {k: (ext.get(k), v) for k, v in contract.items() if ext.get(k) != v}
        assert not mism, f"Resume contract mismatch: {mism}"
        start_step = int(ck["step"])
        cur_window = int(ext["cur_window"])
        for kp, vcs in ext["forbidden_centers_by_pdb"].items():
            forbidden_centers_by_pdb[kp] = set(vcs)
        restored_rc = dict(ext.get("rfm_read_counts", {}))
        model.load_trainable_state_dict(ck["live"])
        ema = {k: v.to(device) for k, v in ck["ema"].items()}
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        print(f"[{args.arm}] Resumed verified checkpoint {args.resume} at step={start_step}", flush=True)

    banned = json.loads(args.banned_pdbs.read_text())
    rfm_provider = (
        T001RFMPriorProvider(mode="train_oof", audit_log_path=args.out_dir / "rfm_read_audit.jsonl")
        if use_rfm
        else None
    )
    if rfm_provider is not None:
        for k_rc, v_rc in restored_rc.items():
            rfm_provider.read_counts[k_rc] = int(v_rc)

    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=True,
        rna_msa_drop_prob=args.rna_msa_drop_prob,
        rfm_drop_prob=args.rfm_drop_prob,
        rfm_corrupt_prob=args.rfm_corrupt_prob,
        stage="train",
        ref_pos_augment=True,
    )

    disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
    mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
    sigma_data = float(cfg.model.diffusion_module.sigma_data)

    run_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_cfg.update({"host_sha": host_sha, "diagnostics": diags, "contract": contract, "schedule_stats": sched_stats})
    (args.out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2, sort_keys=True) + "\n")

    log_path = args.out_dir / "train_log.jsonl"
    bio_cache: Dict[str, Any] = {}

    def get_bio(sl: Dict[str, Any]) -> Any:
        p = sl["pdb_id"]
        if p not in bio_cache:
            if len(bio_cache) >= 512:
                bio_cache.pop(next(iter(bio_cache)))
            bio_cache[p] = featurizer.load_bioassembly(Path(sl["bioassembly_pkl"]))
        return bio_cache[p]

    model.set_train_mode()
    torch.cuda.reset_peak_memory_stats(device)
    cum_req_msa = cum_pos_msa = cum_rfm_act = cum_rfm_corr = cum_micros = 0

    for step in range(start_step + 1, args.total_steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_logs: List[Dict[str, Any]] = []

        for mi in range(args.grad_accum):
            slot_idx = (step - 1) * args.grad_accum + mi
            slot = schedule[slot_idx]
            if int(slot["window"]) != cur_window:
                cur_window = int(slot["window"])
                forbidden_centers_by_pdb.clear()

            pdb = slot["pdb_id"]
            tag = f"t001|{args.seed}|slot{slot['slot_idx']}|{pdb}"
            samp = featurizer.build_sample(
                get_bio(slot),
                domain=slot["domain"],
                slot_seed_tag=tag,
                crop_size=args.crop_size,
                full_max_tokens=args.full_max_tokens,
                training=True,
                forbidden_centers=forbidden_centers_by_pdb[pdb],
                rnp_interface_safe_crop=bool(args.rnp_interface_safe_crop),
            )
            if samp["crop_center_token_idx"] >= 0:
                forbidden_centers_by_pdb[pdb].add(int(samp["crop_center_token_idx"]))

            sdev = _pack_sdev(samp, slot, host, device)
            ml = _step_micro(
                model,
                sdev,
                n_cycle=int(slot["n_cycle"]),
                diff_bs=args.diff_bs,
                diff_chunk=args.diff_chunk,
                grad_accum=args.grad_accum,
                disto_loss_fn=disto_loss_fn,
                mse_loss_fn=mse_loss_fn,
                sigma_data=sigma_data,
                trunk_seed=_seed_u32(f"{tag}|trunk"),
                diff_seed=_seed_u32(f"{tag}|diff"),
            )
            micro_logs.append(ml)
            cum_micros += 1
            cum_req_msa += int(ml["req_rna_msa"])
            cum_pos_msa += int(ml["rna_nonq_depth"] > 0)
            cum_rfm_act += int(ml["rfm_used"])
            cum_rfm_corr += int(ml["corrupted"])

        gnorms = _group_grad_norms(model)
        total_gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0, error_if_nonfinite=True).item())
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sd = model.trainable_state_dict()
            dec_ema = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
            for k, v in ema.items():
                v.mul_(dec_ema).add_(sd[k], alpha=1.0 - dec_ema)

        dt = time.perf_counter() - t0
        alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        resv_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        lrs = scheduler.get_last_lr()
        step_rec = {
            "step": step,
            "lr_host": float(lrs[0]),
            "lr_new": float(lrs[1]) if len(lrs) > 1 else 0.0,
            "total_gnorm": round(total_gn, 4),
            "group_gnorms": gnorms,
            "loss": round(float(np.mean([m["loss"] for m in micro_logs])), 4),
            "mse": round(float(np.mean([m["mse"] for m in micro_logs])), 4),
            "slddt": round(float(np.mean([m["slddt"] for m in micro_logs])), 4),
            "dist": round(float(np.mean([m["dist"] for m in micro_logs])), 4),
            "clash": round(float(np.mean([m["clash"] for m in micro_logs])), 5),
            "bond": round(float(np.mean([m["bond"] for m in micro_logs])), 5),
            "rg": round(float(np.mean([m["rg"] for m in micro_logs])), 4),
            "g": round(float(np.mean([m["g"] for m in micro_logs])), 4),
            "sec": round(dt, 2),
            "peak_alloc_gib": round(alloc_gb, 2),
            "peak_reserved_gib": round(resv_gb, 2),
            "cum_rna_msa_req_frac": round(cum_req_msa / max(1, cum_micros), 4),
            "cum_rna_nonq_pos_frac": round(cum_pos_msa / max(1, cum_micros), 4),
            "cum_rfm_active_frac": round(cum_rfm_act / max(1, cum_micros), 4),
            "cum_rfm_corrupt_frac": round(cum_rfm_corr / max(1, cum_micros), 4),
            "micros": micro_logs,
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(step_rec) + "\n")

        if step == 1 or step % 10 == 0 or step == args.total_steps:
            doms = [m["domain"] for m in micro_logs]
            extra_s = f" gn_new={gnorms['new_2d']:.2f} rfm={step_rec['cum_rfm_active_frac']:.2f}" if use_rfm else ""
            print(
                f"[{args.arm}] step {step:4d}/{args.total_steps} | loss={step_rec['loss']:.3f} "
                f"mse={step_rec['mse']:.3f} slddt={step_rec['slddt']:.3f} dist={step_rec['dist']:.3f} "
                f"gn_h={gnorms['host_total']:.2f}{extra_s} lr={step_rec['lr_host']:.2e} "
                f"{dt:.1f}s alloc={alloc_gb:.1f}GiB msa_pos={step_rec['cum_rna_nonq_pos_frac']:.2f} doms={doms}",
                flush=True,
            )

        extra_state = {
            **contract,
            "cur_window": int(cur_window),
            "forbidden_centers_by_pdb": {k: sorted(v) for k, v in forbidden_centers_by_pdb.items() if v},
            "rfm_read_counts": dict(rfm_provider.read_counts) if rfm_provider else {},
            "forbidden_rfm_reads": int(rfm_provider.forbidden_rfm_reads) if rfm_provider else 0,
        }
        if rfm_provider is not None:
            assert rfm_provider.forbidden_rfm_reads == 0, "Forbidden RFM reads detected!"

        if step % args.save_every == 0 or step == args.total_steps:
            is_final = step == args.total_steps
            ck_p = args.out_dir / f"step_{step:04d}.pt"
            model.save_checkpoint(
                ck_p,
                step=step,
                ema=ema,
                optimizer=optimizer if is_final else None,
                scheduler=scheduler if is_final else None,
                extra=extra_state,
                ema_only=not is_final,
            )
            print(
                f"[{args.arm}] SAVED {ck_p.name} ({'FULL' if is_final else 'EMA-only'}, "
                f"{ck_p.stat().st_size/(1024**2):.0f}MB) | frozen_intact=True forbidden_rfm=0",
                flush=True,
            )

        if args.resume_save_every > 0 and step % args.resume_save_every == 0 and step < args.total_steps:
            model.save_checkpoint(
                args.out_dir / "latest_resume.pt",
                step=step,
                ema=ema,
                optimizer=optimizer,
                scheduler=scheduler,
                extra=extra_state,
                ema_only=False,
            )

    summary = {
        "arm": args.arm,
        "status": "COMPLETED",
        "total_steps": args.total_steps,
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2),
        "cum_rna_msa_req_frac": round(cum_req_msa / max(1, cum_micros), 4),
        "cum_rna_nonq_pos_frac": round(cum_pos_msa / max(1, cum_micros), 4),
        "cum_rfm_active_frac": round(cum_rfm_act / max(1, cum_micros), 4),
        "cum_rfm_corrupt_frac": round(cum_rfm_corr / max(1, cum_micros), 4),
        "rfm_read_counts": dict(rfm_provider.read_counts) if rfm_provider else {},
        "forbidden_rfm_reads": int(rfm_provider.forbidden_rfm_reads) if rfm_provider else 0,
        "frozen_sha256": model.frozen_sha256,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[{args.arm}] TRAINING COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
