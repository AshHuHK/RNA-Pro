#!/usr/bin/env python3
"""T003 Paired Unified Tri-Lever Trainer (`T003-2Lever-ZG` vs `T003-3Lever-FG`) with Independent Per-Group Clipping.

Fixes BOTH verified T001/T002 amplitude starvation bottlenecks:
  1. Independent per-group gradient clipping (`clip(host, 1.0)`, `clip(new_2d, 1.0)`, `clip(rna_tpl, 1.0)`).
  2. Decoupled fast-wakeup learning rates on fresh branches (`lr_2d=5e-4`, `lr_tpl_body=1e-3`,
     `lr_tpl_u=3e-3` with `WD=0` on zero-init `W_u`, `warmup=30`, `ema_decay=0.985`) + gentler
     co-adaptation `lr_host=1e-5` warm-started from certified `T002-ZeroGeom@1000` EMA host!
  3. Unseen schedule slice (`slot_offset=4000`, slots `4000..5399` for 350 steps = 1,400 micros,
     0 overlap with steps 1..1000) with cryptographic 64-hex `paired_mask_sha256` pairing between
     GPU 0 (`T003-2Lever-ZG`, `zero_geom=True`) and GPU 1 (`T003-3Lever-FG`, `zero_geom=False`)!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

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
T002_DIR = V2 / "dev_post_waveB/t002_native_rna_tpl"
T003_DIR = Path(__file__).resolve().parent
for _p in (str(T003_DIR), str(T002_DIR), str(T001_ROOT / "code"), str(V2 / "core"), str(V1 / "v1_core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
from t001_dataset import T001RFMPriorProvider  # noqa: E402
from t003_dataset import T003BioassemblyFeaturizer  # noqa: E402
from t003_model import T003Model  # noqa: E402
from train_t001 import _chunked_interface_atom_mask, _file_sha256, _move_to_dev, _seed_u32  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v2_bridge import V2TemplatePolicy  # noqa: E402


def _pack_sdev(samp: Dict[str, Any], slot: Dict[str, Any], host: Any, device: torch.device) -> Dict[str, Any]:
    ifd_dev = _move_to_dev(samp["input_feature_dict"], device)
    ifd_dev = update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd_dev))
    c2d = samp["cond_2d"]
    cond_dev = {
        "rfm_pair": c2d["rfm_pair"].to(device, non_blocking=True) if c2d["rfm_pair"] is not None else None,
        "rfm_valid": c2d["rfm_valid"].to(device, non_blocking=True) if c2d["rfm_valid"] is not None else None,
        "rna_2d_available": bool(c2d["rna_2d_available"]),
        "prior_source": c2d["prior_source"],
        "rfm_used": bool(c2d.get("rfm_used", False)),
        "corrupted": bool(c2d.get("corrupted", False)),
        "swap_frac": float(c2d.get("swap_frac", 0.0)),
    }
    return {
        "slot_idx": int(slot["slot_idx"]),
        "pdb_id": samp["pdb_id"],
        "domain": slot["domain"],
        "ifd": ifd_dev,
        "cond": cond_dev,
        "gt_coords": samp["gt_coords"].to(device, non_blocking=True),
        "gt_atom_mask": samp["gt_atom_mask"].to(device, non_blocking=True),
        "train_o3p_pairs": samp["train_o3p_pairs"].to(device, non_blocking=True),
        "n_train_o3p": samp["n_train_o3p"],
        "n_gt_filtered_out": samp["n_gt_filtered_out"],
        "token_orig_res_id": samp["token_orig_res_id"].to(device, non_blocking=True),
        "atom_ref_uid": samp["atom_ref_uid"].to(device, non_blocking=True),
        "req_rna_msa": samp["req_rna_msa"],
        "rna_nonq_depth": samp["rna_nonq_depth"],
        "depth_feat": samp["depth_feat"],
        "rna_tpl_meta": samp["rna_tpl_meta"],
        "is_cropped": samp["is_cropped"],
        "crop_method": samp["crop_method"],
        "orig_has_protein": samp["orig_has_protein"],
        "input_sha256": samp["input_sha256"],
        "paired_mask_sha256": samp["paired_mask_sha256"],
        "rna_tpl_hit_pdbs": samp["rna_tpl_hit_pdbs"],
        "rna_tpl_slot_entities": samp["rna_tpl_slot_entities"],
        "prot_tpl_hit_pdbs": samp["prot_tpl_hit_pdbs"],
    }


def _step_micro(
    model: T003Model,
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

    rep = ifd["distogram_rep_atom_mask"].bool()
    chain = ifd["asym_id"]
    is_rna_a = ifd["is_rna"].bool()
    is_prot_a = ifd["is_protein"].bool()
    is_nuc_a = is_rna_a | ifd["is_dna"].bool()
    a2t = ifd["atom_to_token_idx"].long()
    rna_tok = extract_rna_token_mask(ifd, L)
    has_prot_ctx = bool(sdev["orig_has_protein"] or is_prot_a.any().item())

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
        torch.manual_seed(trunk_seed)
        torch.cuda.manual_seed(trunk_seed)
        np.random.seed(trunk_seed)
        random.seed(trunk_seed)

        ctx = model.encode_2d(rna_tok, chain, has_protein_context=has_prot_ctx, cond=sdev["cond"])
        s_in, s_st, z_st = model.forward_trunk(
            ifd,
            ctx,
            n_cycle=n_cycle,
            train_grad=True,
            use_bf16_trunk=True,
            depth_feat=sdev["depth_feat"],
            record_tpl_stats=True,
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

    tst = model.rna_template_embedder.last_stats
    return {
        "slot_idx": int(sdev["slot_idx"]),
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "n_cycle": int(n_cycle),
        "eff_bs": int(eff_bs),
        "input_sha256": sdev["input_sha256"],
        "paired_mask_sha256": sdev["paired_mask_sha256"],
        "rna_tpl_hit_pdbs": sdev["rna_tpl_hit_pdbs"],
        "rna_tpl_slot_entities": sdev["rna_tpl_slot_entities"],
        "prot_tpl_hit_pdbs": sdev["prot_tpl_hit_pdbs"],
        "req_rna_msa": bool(sdev["req_rna_msa"]),
        "rna_nonq_depth": int(sdev["rna_nonq_depth"]),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "g": round(float(ctx["g"].detach().item()), 4),
        "rna_tpl_has": bool(sdev["rna_tpl_meta"]["has"]),
        "rna_tpl_slots": int(sdev["rna_tpl_meta"]["slots_used"]),
        "rna_tpl_rel_rms": round(float(tst.get("rel_rms", 0.0)), 5),
        "loss": round(float(loss.detach().item()), 5),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(reg["loss_bond"].detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="T003 Paired Unified Tri-Lever Trainer (Independent Per-Group Clip)")
    ap.add_argument("--arm", type=str, required=True, choices=["T003-2Lever-ZG", "T003-3Lever-FG"])
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--warmstart_t002_ckpt", type=Path, default=T002_DIR / "runs/T002_ZeroGeom_s20261227/step_1000.pt")
    ap.add_argument("--slot_offset", type=int, default=4000)
    ap.add_argument("--manifest", type=Path, default=DATA_PREP / "inner_abc_v2/inner_train_v2.jsonl")
    ap.add_argument("--split_audit", type=Path, default=DATA_PREP / "inner_abc_v2/inner_abc_v2_audit.json")
    ap.add_argument("--schedule_json", type=Path, default=DATA_PREP / "inner_abc_v2/schedule_2000x4_seed20261227.json")
    ap.add_argument("--banned_pdbs", type=Path, default=T002_DIR / "banned_template_pdbs_t002_inner.json")
    ap.add_argument("--rna_tpl_cache", type=Path, default=T002_DIR / "rna_tpl_inner_clean/cache")
    ap.add_argument("--tpl_drop_prob", type=float, default=0.25)
    ap.add_argument("--tpl_occlusion", type=float, default=0.15)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.50)
    ap.add_argument("--rnp_interface_safe_crop", type=int, default=0, choices=[0, 1])
    ap.add_argument("--total_steps", type=int, default=350)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=512)
    ap.add_argument("--diff_bs", type=int, default=4)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--lr_host", type=float, default=1.0e-5)
    ap.add_argument("--lr_2d", type=float, default=5.0e-4)
    ap.add_argument("--lr_tpl_body", type=float, default=1.0e-3)
    ap.add_argument("--lr_tpl_u", type=float, default=3.0e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--save_every", type=int, default=350)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--smoke_test", type=int, default=0, choices=[0, 1])
    ap.add_argument("--smoke_steps", type=int, default=5)
    args = ap.parse_args()

    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    split_aud = json.loads(args.split_audit.read_text())
    man_sha = _file_sha256(args.manifest)
    sched_sha = _file_sha256(args.schedule_json)
    assert man_sha == split_aud["outputs_sha256"]["inner_train_v2.jsonl"], "inner_train_v2.jsonl SHA drift!"
    assert sched_sha == split_aud["outputs_sha256"]["schedule_2000x4_seed20261227.json"], "schedule SHA drift!"
    sched_obj = json.loads(args.schedule_json.read_text())
    schedule = sched_obj["slots"]
    sched_stats = sched_obj["stats"]
    assert args.slot_offset + args.total_steps * args.grad_accum <= len(schedule), "Schedule slice out of bounds!"

    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True

    model = T003Model(host, init_zero_u=True, prediff_blocks=2, init_seed=args.seed)
    ws_info = model.load_warmstart_host_from_t002(args.warmstart_t002_ckpt)
    diags = model.checkpoint_diagnostics()
    print(f"[{args.arm}] T003 Model ready + warmstarted: {json.dumps(ws_info)} | {json.dumps(diags)}", flush=True)

    param_groups = model.trainable_param_groups(
        lr_host=args.lr_host,
        lr_2d=args.lr_2d,
        lr_tpl_body=args.lr_tpl_body,
        lr_tpl_u=args.lr_tpl_u,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    def _make_sched_fn(min_frac: float):
        def _fn(step_idx: int) -> float:
            if step_idx < args.warmup_steps:
                return float(step_idx + 1) / float(max(1, args.warmup_steps))
            prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
            return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return _fn

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        [_make_sched_fn(0.10), _make_sched_fn(0.20), _make_sched_fn(0.20), _make_sched_fn(0.20)],
    )
    ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

    zero_geom = args.arm == "T003-2Lever-ZG"
    tpl_policy = V2TemplatePolicy(
        training=True,
        include_high=False,
        keep=4,
        drop=float(args.tpl_drop_prob),
        occlusion=float(args.tpl_occlusion),
        zero_geom_control=zero_geom,
    )
    rfm_provider = T001RFMPriorProvider(
        mode="train_oof",
        audit_log_path=args.out_dir / "rfm_oof_audit.jsonl",
    )
    banned = json.loads(args.banned_pdbs.read_text())
    featurizer = T003BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        rna_tpl_cache_root=args.rna_tpl_cache,
        rna_tpl_policy=tpl_policy,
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

    if args.smoke_test:
        pmap = dict(model.named_parameters())
        probe_keys = [
            "rna_template_embedder.embedder.linear_no_bias_u.weight",
            "rna_template_embedder.embedder.linear_no_bias_a.weight",
            "a",
            "adapter.phase_fc2.weight",
            "prediff.blocks.0.proj_out.weight",
            "host.pairformer_stack.blocks.0.tri_mul_out.linear_z.weight",
            "host.diffusion_module.diffusion_transformer.blocks.0.attention_pair_bias.attention.linear_o.weight",
        ]
        init_probes = {k: pmap[k].detach().clone() for k in probe_keys}
        model.set_train_mode()
        torch.cuda.reset_peak_memory_stats(device)
        bio_cache: Dict[str, Any] = {}
        smoke_log_p = args.out_dir / "smoke_log.jsonl"
        smoke_log_p.unlink(missing_ok=True)
        n_tpl_hit = n_rfm_hit = 0
        for step in range(1, args.smoke_steps + 1):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            mlogs = []
            for mi in range(args.grad_accum):
                sl = schedule[args.slot_offset + (step - 1) * args.grad_accum + mi]
                p = sl["pdb_id"]
                if p not in bio_cache:
                    bio_cache[p] = featurizer.load_bioassembly(Path(sl["bioassembly_pkl"]))
                tag = f"t003|{args.seed}|slot{sl['slot_idx']}|{p}"
                samp = featurizer.build_sample(
                    bio_cache[p], domain=sl["domain"], slot_seed_tag=tag,
                    crop_size=args.crop_size, full_max_tokens=args.full_max_tokens, training=True,
                    rnp_interface_safe_crop=bool(args.rnp_interface_safe_crop),
                )
                sdev = _pack_sdev(samp, sl, host, device)
                ml = _step_micro(
                    model, sdev, n_cycle=int(sl["n_cycle"]), diff_bs=args.diff_bs, diff_chunk=args.diff_chunk,
                    grad_accum=args.grad_accum, disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
                    trunk_seed=_seed_u32(f"{tag}|trunk"), diff_seed=_seed_u32(f"{tag}|diff"),
                )
                n_tpl_hit += int(ml["rna_tpl_has"])
                n_rfm_hit += int(ml["rfm_used"])
                mlogs.append(ml)
            gnorms = model.clip_groups_independently(1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                sd = model.trainable_state_dict()
                dec = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
                for k, v in ema.items():
                    v.mul_(dec).add_(sd[k], alpha=1.0 - dec)
            alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            wu_nrm = float(pmap["rna_template_embedder.embedder.linear_no_bias_u.weight"].detach().float().norm().item())
            a_val = float(pmap["a"].detach().float().item())
            with smoke_log_p.open("a", encoding="utf-8") as slf:
                slf.write(json.dumps({"step": step, "arm": args.arm, "zero_geom": zero_geom, "group_gnorms": gnorms, "wu_norm": round(wu_nrm, 5), "a_val": round(a_val, 5), "micros": mlogs}) + "\n")
            print(
                f"[SMOKE {args.arm}] step {step}/{args.smoke_steps} | loss={np.mean([m['loss'] for m in mlogs]):.3f} "
                f"gn={gnorms} W_u={wu_nrm:.4f} a={a_val:+.4f} rfm={sum(m['rfm_used'] for m in mlogs)}/4 "
                f"tpl={sum(m['rna_tpl_has'] for m in mlogs)}/4 rel={[m['rna_tpl_rel_rms'] for m in mlogs]} "
                f"alloc={alloc_gb:.2f}GiB ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        wdeltas = {k: float((pmap[k].detach() - init_probes[k]).abs().max().item()) for k in probe_keys}
        model.verify_frozen_intact()
        assert rfm_provider.forbidden_rfm_reads == 0 and rfm_provider.verification_failures == 0
        assert n_tpl_hit > 0 and n_rfm_hit > 0
        assert all(v > 0.0 for v in wdeltas.values()), f"Zero weight update in probe: {wdeltas}"
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        assert peak_gb < 60.0, f"Peak VRAM too high: {peak_gb:.2f} GiB"
        rep = {
            "arm": args.arm, "peak_alloc_gib": round(peak_gb, 2),
            "n_tpl_hit": n_tpl_hit, "n_rfm_hit": n_rfm_hit,
            "forbidden_rfm_reads": rfm_provider.forbidden_rfm_reads,
            "wu_norm_step5": round(float(pmap["rna_template_embedder.embedder.linear_no_bias_u.weight"].detach().float().norm().item()), 5),
            "weight_deltas": wdeltas, "frozen_intact": True,
        }
        (args.out_dir / "smoke_report.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(f"[SMOKE PASS {args.arm}] {json.dumps(rep)}", flush=True)
        return

    source_shas = {p.name: _file_sha256(p) for p in sorted(T003_DIR.glob("*.py"))}
    contract = {
        "arm": args.arm,
        "zero_geom": bool(zero_geom),
        "warmstart_t002_ckpt": str(args.warmstart_t002_ckpt),
        "slot_offset": int(args.slot_offset),
        "seed": int(args.seed),
        "manifest_sha256": man_sha,
        "schedule_sha256": sched_sha,
        "plan_sha256": sched_stats["plan_sha256"],
        "rna_tpl_cache_index_sha256": _file_sha256(args.rna_tpl_cache / "index.json"),
        "banned_pdbs_sha256": _file_sha256(args.banned_pdbs),
        "tpl_drop_prob": float(args.tpl_drop_prob),
        "tpl_occlusion": float(args.tpl_occlusion),
        "rfm_drop_prob": float(args.rfm_drop_prob),
        "rfm_corrupt_prob": float(args.rfm_corrupt_prob),
        "rna_msa_drop_prob": float(args.rna_msa_drop_prob),
        "lr_host": float(args.lr_host),
        "lr_2d": float(args.lr_2d),
        "lr_tpl_body": float(args.lr_tpl_body),
        "lr_tpl_u": float(args.lr_tpl_u),
        "ema_decay": float(args.ema_decay),
        "ind_clip": 1.0,
        "frozen_sha256": model.frozen_sha256,
        "source_sha256s": source_shas,
    }
    run_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_cfg.update({"host_sha": host_sha, "warmstart": ws_info, "diagnostics": diags, "contract": contract, "schedule_stats": sched_stats})
    (args.out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2, sort_keys=True) + "\n")

    log_path = args.out_dir / "train_log.jsonl"
    bio_cache: Dict[str, Any] = {}
    pmap = dict(model.named_parameters())
    model.set_train_mode()
    torch.cuda.reset_peak_memory_stats(device)
    cur_window = -1
    forbidden_centers_by_pdb: Dict[str, Set[int]] = defaultdict(set)
    cum_tpl = cum_rfm = cum_msa_pos = cum_micros = 0

    for step in range(1, args.total_steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_logs: List[Dict[str, Any]] = []
        for mi in range(args.grad_accum):
            slot = schedule[args.slot_offset + (step - 1) * args.grad_accum + mi]
            if int(slot["window"]) != cur_window:
                cur_window = int(slot["window"])
                forbidden_centers_by_pdb.clear()
            pdb = slot["pdb_id"]
            if pdb not in bio_cache:
                if len(bio_cache) >= 512:
                    bio_cache.pop(next(iter(bio_cache)))
                bio_cache[pdb] = featurizer.load_bioassembly(Path(slot["bioassembly_pkl"]))
            tag = f"t003|{args.seed}|slot{slot['slot_idx']}|{pdb}"
            samp = featurizer.build_sample(
                bio_cache[pdb],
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
                model, sdev, n_cycle=int(slot["n_cycle"]), diff_bs=args.diff_bs, diff_chunk=args.diff_chunk,
                grad_accum=args.grad_accum, disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
                trunk_seed=_seed_u32(f"{tag}|trunk"), diff_seed=_seed_u32(f"{tag}|diff"),
            )
            micro_logs.append(ml)
            cum_micros += 1
            cum_tpl += int(ml["rna_tpl_has"])
            cum_rfm += int(ml["rfm_used"])
            cum_msa_pos += int(ml["rna_nonq_depth"] > 0)

        gnorms = model.clip_groups_independently(1.0)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sd = model.trainable_state_dict()
            dec_ema = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
            for k, v in ema.items():
                v.mul_(dec_ema).add_(sd[k], alpha=1.0 - dec_ema)

        dt = time.perf_counter() - t0
        alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        lrs = scheduler.get_last_lr()
        wu_nrm = float(pmap["rna_template_embedder.embedder.linear_no_bias_u.weight"].detach().float().norm().item())
        a_val = float(pmap["a"].detach().float().item())
        rel_hits = [m["rna_tpl_rel_rms"] for m in micro_logs if m["rna_tpl_has"]]
        step_rec = {
            "step": step,
            "arm": args.arm,
            "zero_geom": bool(zero_geom),
            "lr_host": float(lrs[0]),
            "lr_2d": float(lrs[1]),
            "lr_tpl_body": float(lrs[2]),
            "lr_tpl_u": float(lrs[3]),
            "group_gnorms": gnorms,
            "wu_norm": round(wu_nrm, 5),
            "a_val": round(a_val, 5),
            "mean_tpl_rel_rms": round(float(np.mean(rel_hits)), 5) if rel_hits else 0.0,
            "loss": round(float(np.mean([m["loss"] for m in micro_logs])), 4),
            "mse": round(float(np.mean([m["mse"] for m in micro_logs])), 4),
            "slddt": round(float(np.mean([m["slddt"] for m in micro_logs])), 4),
            "dist": round(float(np.mean([m["dist"] for m in micro_logs])), 4),
            "clash": round(float(np.mean([m["clash"] for m in micro_logs])), 5),
            "bond": round(float(np.mean([m["bond"] for m in micro_logs])), 5),
            "rg": round(float(np.mean([m["rg"] for m in micro_logs])), 4),
            "sec": round(dt, 2),
            "peak_alloc_gib": round(alloc_gb, 2),
            "cum_tpl_active_frac": round(cum_tpl / max(1, cum_micros), 4),
            "cum_rfm_active_frac": round(cum_rfm / max(1, cum_micros), 4),
            "cum_rna_nonq_pos_frac": round(cum_msa_pos / max(1, cum_micros), 4),
            "micros": micro_logs,
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(step_rec) + "\n")

        if step == 1 or step % 10 == 0 or step == args.total_steps:
            print(
                f"[{args.arm}] step {step:3d}/{args.total_steps} | loss={step_rec['loss']:.3f} "
                f"mse={step_rec['mse']:.3f} slddt={step_rec['slddt']:.3f} dist={step_rec['dist']:.3f} "
                f"gn(h/2d/tpl)={gnorms['host_total']:.2f}/{gnorms['new_2d']:.3f}/{gnorms['rna_tpl']:.3f} "
                f"W_u={wu_nrm:.3f} rel={step_rec['mean_tpl_rel_rms']:.4f} a={a_val:+.4f} "
                f"rfm={step_rec['cum_rfm_active_frac']:.2f} tpl={step_rec['cum_tpl_active_frac']:.2f} "
                f"{dt:.1f}s alloc={alloc_gb:.1f}GiB",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.total_steps:
            ck_p = args.out_dir / f"step_{step:04d}.pt"
            model.save_checkpoint(
                ck_p, step=step, ema=ema,
                optimizer=None, scheduler=None,
                extra={**contract, "forbidden_rfm_reads": rfm_provider.forbidden_rfm_reads},
                ema_only=True,
            )
            print(f"[{args.arm}] SAVED {ck_p.name} ({ck_p.stat().st_size/(1024**2):.0f}MB) | frozen_intact=True", flush=True)

    assert rfm_provider.forbidden_rfm_reads == 0 and rfm_provider.verification_failures == 0
    summary = {
        "arm": args.arm,
        "status": "COMPLETED",
        "total_steps": args.total_steps,
        "slot_offset": args.slot_offset,
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "cum_tpl_active_frac": round(cum_tpl / max(1, cum_micros), 4),
        "cum_rfm_active_frac": round(cum_rfm / max(1, cum_micros), 4),
        "cum_rna_nonq_pos_frac": round(cum_msa_pos / max(1, cum_micros), 4),
        "forbidden_rfm_reads": rfm_provider.forbidden_rfm_reads,
        "final_wu_norm_live": round(float(pmap["rna_template_embedder.embedder.linear_no_bias_u.weight"].detach().float().norm().item()), 5),
        "final_wu_norm_ema": round(float(ema["rna_template_embedder.embedder.linear_no_bias_u.weight"].detach().float().norm().item()), 5),
        "final_a_ema": round(float(ema["a"].detach().float().item()), 5),
        "frozen_sha256": model.frozen_sha256,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[{args.arm}] TRAINING COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
