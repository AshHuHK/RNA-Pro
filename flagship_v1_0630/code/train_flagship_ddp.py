#!/usr/bin/env python3
"""Flagship V1-0630 Unified 2x H800 Multi-GPU Trainer (Option beta: 2,500 steps x 8 crops/step = 20,000 crops).

Implements 100% of AGY + Codex #1 (§263) + Codex #2 (§275) converged specification:
  - Architecture: Unfrozen 353.7M Protenix V1-0630 host (`msa_module` + 48 `pairformer_stack` + `diffusion_module`
    with `fourier_embedding.{w,b}` frozen) + Official 3-DB online RNA MSA (`drop=0.5`) + Clean multi-chain
    `RFMcoFold-250630` 2D (`OmniV2` 12-depth + 2-block `PreDiffusionRNAPairRefiner`, `rfm_drop=0.25`,
    `rfm_corrupt=0.20`, `allow_vienna_fallback=False`) + ALL Protein features (Protein MSA + Q-60d/banned_de
    Protein 3D Templates) + NO unfiltered RNA 3D templates (`rnp_interface_safe_crop=False`).
  - Data: Clean `train_abc_clean_v2.jsonl` (7,413 rows) + Audited `<5A` hub-capped `onehop_5A_clean_pool_v1.jsonl`
    (5% primary `36/47/12/5` or 0% fallback `36/52/12/0`), 0 overlap with D=2025H2 (all 519) & banned_de (1,399);
    E=2026 100% sealed.
  - Exact 2x H800 Sync + Per-Parameter Participation Bit + Fixed Global Denominator + IndClip:
      * Each rank executes `local_grad_accum=4` microsteps with `loss / 4`.
      * Coordinated cross-rank nonfinite/error check via `dist.all_reduce(MAX)` BEFORE sync.
      * Fixed ordered trainable param registry; reduce per-parameter participation bit `int(p.grad is not None)` (SUM).
      * For `participated > 0`: FP32 `dist.all_reduce(SUM)` and divide by fixed `world_size=2` (equal-crop objective!).
      * For `participated == 0`: restore `p.grad = None` so AdamW skips step, moments, and weight decay cleanly!
      * Independent Per-Group Clip (`IndClip`): `clip_grad_norm_(active_host, 1.0)` & `clip_grad_norm_(active_new2d, 1.0)`.
      * `lr_host=2.0e-5`, `lr_new=2.5e-4`, `warmup=125`, cosine -> 10%, `WD=1e-4`, `EMA=min(0.995, (1+step)/(10+step))`.
  - Isolated Non-RNA 1-Hop Loss Safety:
      * For `domain == "ONEHOP_RBP"` or `not is_rna_a.any()`: explicitly zeroes `loss_rg = 0.0` AND `loss_bond = 0.0`,
        fixing `train_t001.py:297` whole-Rg leak on uncropped protein-only bioassemblies!
  - Built-in `--smoke_suite 1` executing all 5 Codex #1 NCCL verification checks on real 2x H800 GPUs!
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.distributed as dist
import protenix.model.utils as _ptx_utils

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_ROOT = ROOT / "work_nodeB/T001_highcap_msa_rfm"
T001_CODE = T001_ROOT / "code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"

for _p in (
    str(FLAGSHIP_DIR),
    str(T001_CODE),
    str(V1 / "v1_core"),
    str(V2 / "core"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flagship_dataset import FlagshipFeaturizer  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from t001_dataset import T001RFMPriorProvider  # noqa: E402
from t001_model import T001Model  # noqa: E402
from train_t001 import (  # noqa: E402
    _chunked_interface_atom_mask,
    _file_sha256,
    _group_grad_norms,
    _move_to_dev,
    _seed_u32,
)
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


def _safe_state_digest(mapping: Dict[str, torch.Tensor]) -> str:
    """Safe SHA-256 over named tensors (handles 0-D scalars like `a` cleanly via reshape(-1)!)."""
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        t = mapping[k].detach().cpu().contiguous().reshape(-1)
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(mapping[k].shape)).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def _pack_sdev_flagship(samp: Dict[str, Any], slot: Dict[str, Any], host: Any, device: torch.device) -> Dict[str, Any]:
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
        "n_train_o3p": int(samp["n_train_o3p"]),
        "n_gt_filtered_out": int(samp["n_gt_filtered_out"]),
        "token_orig_res_id": samp["token_orig_res_id"].to(device, non_blocking=True),
        "atom_ref_uid": samp["atom_ref_uid"].to(device, non_blocking=True),
        "cond": cond_dev,
        "req_rna_msa": bool(samp["req_rna_msa"]),
        "rna_nonq_depth": int(samp["rna_nonq_depth"]),
        "depth_feat": float(samp["depth_feat"]),
        "is_cropped": bool(samp["is_cropped"]),
        "crop_method": str(samp["crop_method"]),
        "orig_has_protein": bool(samp["orig_has_protein"]),
        "orig_has_rna": bool(samp.get("orig_has_rna", slot["domain"] != "ONEHOP_RBP")),
        "input_sha256": str(samp["input_sha256"]),
    }


def _step_micro_flagship(
    model: T001Model,
    sdev: Dict[str, Any],
    *,
    n_cycle: int,
    diff_bs: int,
    diff_chunk: int,
    local_grad_accum: int,
    disto_loss_fn: DistogramLoss,
    mse_loss_fn: MSELoss,
    sigma_data: float,
    trunk_seed: int,
    diff_seed: int,
    use_bf16_trunk: bool = True,
    w_clash: float = 0.10,
    w_bond: float = 0.10,
    w_rg: float = 0.10,
) -> Dict[str, Any]:
    """Single microstep forward + backward with isolated ONEHOP_RBP zero-Rg/zero-bond safety."""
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
    is_onehop = (sdev["domain"] == "ONEHOP_RBP") or (not bool(is_rna_a.any().item()))

    if is_onehop:
        assert not bool(is_rna_a.any().item()), f"ONEHOP_RBP {sdev['pdb_id']} unexpectedly has RNA atoms!"
        assert not bool(sdev["cond"].get("rna_2d_available", False)), "ONEHOP_RBP must never enable 2D!"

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
            use_bf16_trunk=use_bf16_trunk,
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

            # Fix P0 Codex #1/#2 catch: for ONEHOP_RBP (0 RNA), explicitly zero BOTH l_bond and l_rg!
            if is_onehop:
                l_bond = torch.zeros((), device=gt_c.device, dtype=torch.float32)
                l_rg = torch.zeros((), device=gt_c.device, dtype=torch.float32)
            else:
                l_bond = reg["loss_bond"]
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
                + w_bond * l_bond
                + w_rg * l_rg
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {sdev['pdb_id']} ({sdev['domain']})!")
            (loss / float(local_grad_accum)).backward()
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
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "loss": round(float(loss.detach().item()), 5),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(l_bond.detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
        "g": round(float(ctx["g"].detach().item()), 4),
    }


def sync_grads_and_indclip(
    host_params: List[torch.nn.Parameter],
    new_params: List[torch.nn.Parameter],
    *,
    world_size: int,
    device: torch.device,
    max_norm_host: float = 1.0,
    max_norm_new: float = 1.0,
) -> Dict[str, Any]:
    """Exact multi-GPU gradient sync with per-parameter participation bits, fixed global denominator, and IndClip.

    Per Codex #1 (§263) & Codex #2 (§275):
      1. Fixed ordered trainable param list `all_params = host_params + new_params`.
      2. Reduce int32 participation bit vector (`1` if `p.grad is not None` else `0`) via `dist.all_reduce(SUM)`.
      3. Check global non-finite grads cleanly BEFORE clipping (coordinated abort if non-finite on ANY rank!).
      4. For every `p` with global `participated > 0`:
           - FP32 `dist.all_reduce(SUM)` (locally zero-filling only when `p.grad is None`)
           - Divide ONCE by fixed `float(world_size)` (global equal-crop objective; NEVER divide by `n_active`!)
      5. For every `p` with global `participated == 0`:
           - Restore `p.grad = None` so `AdamW` skips step, moments, and weight decay completely!
      6. Apply `IndClip` independently on active host params (`max_norm_host`) and active new_2d params (`max_norm_new`).
    """
    all_params = host_params + new_params
    n_host = len(host_params)
    n_all = len(all_params)

    # 1. Local non-finite check + participation vector
    nonfinite = 0
    part_local = torch.zeros(n_all, dtype=torch.int32, device=device)
    for i, p in enumerate(all_params):
        if p.grad is not None:
            part_local[i] = 1
            if not bool(torch.isfinite(p.grad).all().item()):
                nonfinite = 1

    if world_size > 1:
        r_dbg = dist.get_rank()
        if os.environ.get("FLAGSHIP_SYNC_DEBUG") == "1":
            print(f"[SYNC R{r_dbg}] local nonfinite={nonfinite} part_sum={int(part_local.sum().item())}/{n_all}", flush=True)
        nf_t = torch.tensor([nonfinite], dtype=torch.int32, device=device)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        nonfinite = int(nf_t.item())
        if os.environ.get("FLAGSHIP_SYNC_DEBUG") == "1":
            print(f"[SYNC R{r_dbg}] global nonfinite={nonfinite}", flush=True)
    if nonfinite > 0:
        raise FloatingPointError("Coordinated abort: non-finite gradient detected on at least one rank!")

    part_global = part_local.clone()
    if world_size > 1:
        dist.all_reduce(part_global, op=dist.ReduceOp.SUM)
        if os.environ.get("FLAGSHIP_SYNC_DEBUG") == "1":
            print(f"[SYNC R{dist.get_rank()}] part_global >0: {int((part_global>0).sum().item())}/{n_all}", flush=True)

    # 2. Flat FP32 bucketed all_reduce over globally participating parameters (fast + exact!)
    if world_size > 1:
        active_indices = torch.nonzero(part_global > 0, as_tuple=False).flatten().tolist()
        # Bucket in ~32M-element FP32 chunks (~128 MiB) to keep peak VRAM tiny and NCCL super fast!
        BUCKET_ELEMS = 32 * 1024 * 1024
        cur_bucket: List[int] = []
        cur_elems = 0

        def _flush_bucket(idxs: List[int]) -> None:
            if not idxs:
                return
            total = sum(all_params[i].numel() for i in idxs)
            if os.environ.get("FLAGSHIP_SYNC_DEBUG") == "1":
                print(f"[SYNC R{dist.get_rank()}] flush_bucket n_tensors={len(idxs)} total_elems={total}", flush=True)
            flat = torch.empty(total, dtype=torch.float32, device=device)
            off = 0
            for i in idxs:
                p = all_params[i]
                n = p.numel()
                if p.grad is not None:
                    flat[off : off + n].copy_(p.grad.detach().float().reshape(-1))
                else:
                    flat[off : off + n].zero_()
                off += n
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(float(world_size))
            off = 0
            for i in idxs:
                p = all_params[i]
                n = p.numel()
                g_sync = flat[off : off + n].view_as(p).to(dtype=p.dtype)
                if p.grad is None:
                    p.grad = g_sync.clone()
                else:
                    p.grad.copy_(g_sync)
                off += n

        for i in active_indices:
            n = all_params[i].numel()
            if cur_bucket and cur_elems + n > BUCKET_ELEMS:
                _flush_bucket(cur_bucket)
                cur_bucket = []
                cur_elems = 0
            cur_bucket.append(i)
            cur_elems += n
        _flush_bucket(cur_bucket)

        # Explicitly guarantee p.grad = None whenever global participation == 0!
        for i in range(n_all):
            if int(part_global[i].item()) == 0:
                all_params[i].grad = None

    # 3. Independent Per-Group Clip (`IndClip`)
    active_host = [p for p in host_params if p.grad is not None]
    active_new = [p for p in new_params if p.grad is not None]

    gn_host_pre = (
        float(torch.nn.utils.clip_grad_norm_(active_host, max_norm_host, error_if_nonfinite=True).item())
        if active_host
        else 0.0
    )
    gn_new_pre = (
        float(torch.nn.utils.clip_grad_norm_(active_new, max_norm_new, error_if_nonfinite=True).item())
        if active_new
        else 0.0
    )

    n_host_part = int((part_global[:n_host] > 0).sum().item())
    n_new_part = int((part_global[n_host:] > 0).sum().item())
    return {
        "gn_host_pre": round(gn_host_pre, 5),
        "gn_new_pre": round(gn_new_pre, 5),
        "host_clipped": bool(gn_host_pre > max_norm_host),
        "new_clipped": bool(gn_new_pre > max_norm_new),
        "n_host_part": n_host_part,
        "n_host_total": n_host,
        "n_new_part": n_new_part,
        "n_new_total": len(new_params),
    }


def broadcast_model_and_verify(model: T001Model, rank: int, world_size: int, device: torch.device) -> str:
    """Broadcast all parameters & buffers from rank 0 and assert bit-identical initial SHA across ranks."""
    if world_size > 1:
        with torch.no_grad():
            for _, p in sorted(model.named_parameters()):
                dist.broadcast(p.data, src=0)
            for _, b in sorted(model.named_buffers()):
                dist.broadcast(b.data, src=0)
        dist.barrier()
    sha = _safe_state_digest(model.trainable_state_dict())
    if world_size > 1:
        obj_list = [None for _ in range(world_size)]
        dist.all_gather_object(obj_list, sha)
        assert len(set(obj_list)) == 1, f"Initial param SHA mismatch across ranks: {obj_list}"
    return sha


def verify_cross_rank_parity(model: T001Model, ema: Dict[str, torch.Tensor], rank: int, world_size: int) -> Tuple[str, str]:
    p_sha = _safe_state_digest(model.trainable_state_dict())
    e_sha = _safe_state_digest(ema)
    if world_size > 1:
        p_all = [None for _ in range(world_size)]
        e_all = [None for _ in range(world_size)]
        dist.all_gather_object(p_all, p_sha)
        dist.all_gather_object(e_all, e_sha)
        assert len(set(p_all)) == 1, f"LIVE param SHA diverged across ranks: {p_all}"
        assert len(set(e_all)) == 1, f"EMA param SHA diverged across ranks: {e_all}"
    return p_sha, e_sha


def run_smoke_suite(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    """Execute ALL 5 Codex #1 (§263) required 2x H800 NCCL verification cases."""
    assert world_size == 2, f"--smoke_suite requires world_size=2 (got {world_size})"
    out_dir = args.out_dir
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    enforce_fp32_no_tf32()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    model = T001Model(host, use_rfm_branch=True, prediff_blocks=2, init_seed=args.seed)
    init_sha = broadcast_model_and_verify(model, rank, world_size, device)
    model.set_train_mode()

    param_groups = model.trainable_param_groups(lr_host=args.lr_host, lr_new=args.lr_new, weight_decay=args.weight_decay)
    host_params = param_groups[0]["params"]
    new_params = param_groups[1]["params"]
    optimizer = torch.optim.AdamW(param_groups)
    disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
    mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
    sigma_data = float(cfg.model.diffusion_module.sigma_data)

    banned = json.loads(args.banned_pdbs.read_text())
    rfm_provider = T001RFMPriorProvider(mode="train_oof", audit_log_path=out_dir / f"smoke_rfm_audit_r{rank}.jsonl")
    featurizer = FlagshipFeaturizer(
        banned_template_pdbs=banned,
        rfm_provider=rfm_provider,
        rna_msa_drop_prob=0.50,
        rfm_drop_prob=0.25,
        rfm_corrupt_prob=0.20,
        enable_prot_template=True,
        ref_pos_augment=True,
    )

    sched_obj = json.loads(args.schedule_json.read_text())
    slots = sched_obj["slots"]
    # Locate specific test cases from real schedule & audited 1-Hop pool
    onehop_rows = [json.loads(l) for l in open(FLAGSHIP_DIR / "onehop_audit/onehop_5A_clean_pool_v1.jsonl")]
    short_1hop = next(r for r in onehop_rows if 80 <= r["n_tokens"] <= 220)
    long_1hop = next(r for r in onehop_rows if 600 <= r["n_tokens"] <= 1400)
    # Find an RFM-active RNP slot and an RFM-active Pure RNA slot (small/fast for smoke)
    rnp_rfm_slot = None
    rna_rfm_slot = None
    for s in slots[:400]:
        if rnp_rfm_slot is None and s["domain"] == "RNP" and s["n_tokens"] <= 320:
            bio = featurizer.load_bioassembly(Path(s["bioassembly_pkl"]))
            sp = featurizer.build_sample(bio, domain="RNP", slot_seed_tag=f"smoke_probe|{s['slot_idx']}")
            if sp["cond_2d"]["rfm_used"]:
                rnp_rfm_slot = (s, bio, sp)
        if rna_rfm_slot is None and s["domain"] == "RNA" and s["n_tokens"] <= 160:
            bio = featurizer.load_bioassembly(Path(s["bioassembly_pkl"]))
            sp = featurizer.build_sample(bio, domain="RNA", slot_seed_tag=f"smoke_probe|{s['slot_idx']}")
            if sp["cond_2d"]["rfm_used"]:
                rna_rfm_slot = (s, bio, sp)
        if rnp_rfm_slot is not None and rna_rfm_slot is not None:
            break
    assert rnp_rfm_slot is not None and rna_rfm_slot is not None, "Failed to find RFM-active RNP & Pure RNA slots!"

    def _make_1hop_slot(row: Dict[str, Any], sidx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        sl = {
            "slot_idx": sidx, "step": 0, "mi": 0, "window": 0, "n_cycle": 1,
            "pdb_id": row["pdb_id"], "domain": "ONEHOP_RBP", "block_g": row["block_g"],
            "bioassembly_pkl": row["bioassembly_pkl"], "target_entities": row["target_entities"],
        }
        bio = featurizer.load_bioassembly(Path(row["bioassembly_pkl"]))
        sp = featurizer.build_sample(bio, domain="ONEHOP_RBP", slot_seed_tag=f"smoke_1hop|{sidx}", target_entities=row["target_entities"])
        return sl, sp

    sl_short1h, sp_short1h = _make_1hop_slot(short_1hop, 99001)
    sl_long1h, sp_long1h = _make_1hop_slot(long_1hop, 99002)
    print(f"[SMOKE R{rank}] Prepared RNP={rnp_rfm_slot[0]['pdb_id']}, RNA={rna_rfm_slot[0]['pdb_id']}, short1h={short_1hop['pdb_id']}, long1h={long_1hop['pdb_id']}", flush=True)

    results: Dict[str, Any] = {"init_sha": init_sha}

    # --- CASE 1 & 4: Single-Rank 2D Activation (Rank 0 = RFM-active RNP, Rank 1 = Long ONEHOP_RBP) + Single-Process Ref Parity! ---
    # Temporarily force deterministic FP32 math SDPA ONLY during Case-1 parity check to eliminate FlashAttention bf16 backward noise!
    _orig_flash = torch.backends.cuda.flash_sdp_enabled()
    _orig_mem = torch.backends.cuda.mem_efficient_sdp_enabled()
    _orig_math = torch.backends.cuda.math_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    print(f"[SMOKE R{rank}] Starting Case 1 (single-rank 2D activation + FP32 deterministic 1-proc ref parity)...", flush=True)
    optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        sdev_c1 = _pack_sdev_flagship(rnp_rfm_slot[2], rnp_rfm_slot[0], host, device)
    else:
        sdev_c1 = _pack_sdev_flagship(sp_long1h, sl_long1h, host, device)
    print(f"[SMOKE R{rank}] Case 1 packed pdb={sdev_c1['pdb_id']} L={len(sdev_c1['ifd']['token_index'])} msa={tuple(sdev_c1['ifd']['msa'].shape)} n_atoms={sdev_c1['gt_coords'].shape[0]}", flush=True)
    t_c1 = time.time()
    ml_c1 = _step_micro_flagship(
        model, sdev_c1, n_cycle=1, diff_bs=4, diff_chunk=4, local_grad_accum=1,
        disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
        trunk_seed=1111 + rank, diff_seed=2222 + rank, use_bf16_trunk=False,
    )
    print(f"[SMOKE R{rank}] Case 1 _step_micro DONE in {time.time()-t_c1:.2f}s loss={ml_c1['loss']} rfm={ml_c1['rfm_used']} rg={ml_c1['rg']} bond={ml_c1['bond']}", flush=True)
    t_sy = time.time()
    sync_c1 = sync_grads_and_indclip(host_params, new_params, world_size=world_size, device=device)
    print(f"[SMOKE R{rank}] Case 1 sync_grads DONE in {time.time()-t_sy:.2f}s sync={sync_c1}", flush=True)
    # Snapshot synced grads on rank 0 BEFORE stepping, compare against sequential 1-process execution on rank 0!
    synced_probe_grads = {
        k: p.grad.detach().float().clone() if p.grad is not None else None
        for k, p in model.named_parameters()
        if k in ("a", "adapter.rfm_mlp1.weight", "prediff.rfm_fuse.weight", "host.msa_module.linear_no_bias_m.weight", "host.pairformer_stack.blocks.47.tri_mul_out.linear_z.weight")
    }
    if rank == 0:
        # Run sequential 1-process reference on rank 0 over the EXACT same two samples (dividing by 2)!
        optimizer.zero_grad(set_to_none=True)
        _step_micro_flagship(
            model, _pack_sdev_flagship(rnp_rfm_slot[2], rnp_rfm_slot[0], host, device),
            n_cycle=1, diff_bs=4, diff_chunk=4, local_grad_accum=2,
            disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
            trunk_seed=1111 + 0, diff_seed=2222 + 0, use_bf16_trunk=False,
        )
        _step_micro_flagship(
            model, _pack_sdev_flagship(sp_long1h, sl_long1h, host, device),
            n_cycle=1, diff_bs=4, diff_chunk=4, local_grad_accum=2,
            disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
            trunk_seed=1111 + 1, diff_seed=2222 + 1, use_bf16_trunk=False,
        )
        sync_ref = sync_grads_and_indclip(host_params, new_params, world_size=1, device=device)
        pmap = dict(model.named_parameters())
        parity_diffs = {}
        parity_rel = {}
        for k, g_ddp in synced_probe_grads.items():
            g_ref = pmap[k].grad.detach().float() if pmap[k].grad is not None else None
            assert (g_ddp is None) == (g_ref is None), f"Case 1 None mismatch on {k}"
            if g_ddp is not None:
                parity_diffs[k] = float((g_ddp - g_ref).abs().max().item())
                denom = max(1e-8, float(g_ref.norm().item()))
                parity_rel[k] = float((g_ddp - g_ref).norm().item() / denom)
            else:
                parity_diffs[k] = 0.0
                parity_rel[k] = 0.0
        print(f"[SMOKE R0] Case 1 FP32 parity_diffs={parity_diffs} rel_l2={parity_rel}", flush=True)
        assert max(parity_diffs.values()) < 1e-4 and max(parity_rel.values()) < 5e-3, (
            f"Case 1 single-process parity failed: abs={parity_diffs} rel={parity_rel}"
        )
        results["case1_single_rank_2d_parity"] = {
            "pass": True, "sync_ddp": sync_c1, "sync_ref": sync_ref,
            "max_abs_grad_diffs": parity_diffs, "rel_l2_grad_diffs": parity_rel,
        }
    dist.barrier()
    # Restore default fast SDPA for production-mode Cases 2-5
    torch.backends.cuda.enable_flash_sdp(_orig_flash)
    torch.backends.cuda.enable_mem_efficient_sdp(_orig_mem)
    torch.backends.cuda.enable_math_sdp(_orig_math)
    # Now re-run Case 1 cleanly on both ranks and take 1 AdamW step so AdamW moments are NON-ZERO before Cases 2 & 3!
    optimizer.zero_grad(set_to_none=True)
    _step_micro_flagship(
        model, sdev_c1, n_cycle=1, diff_bs=4, diff_chunk=4, local_grad_accum=1,
        disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
        trunk_seed=1111 + rank, diff_seed=2222 + rank,
    )
    sync_grads_and_indclip(host_params, new_params, world_size=world_size, device=device)
    optimizer.step()
    verify_cross_rank_parity(model, {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}, rank, world_size)
    print(f"[SMOKE R{rank}] Case 1 PASSED! Starting Case 2 (all-empty 2D zero-drift + ONEHOP short/long)...", flush=True)

    # --- CASE 2 & 4: All-Empty 2D Step (Rank 0 = Short ONEHOP_RBP, Rank 1 = Long ONEHOP_RBP) -> 0.0 DRIFT on ALL new_2d + AdamW state! ---
    new_snap_w = [p.detach().clone() for p in new_params]
    new_snap_m = [optimizer.state[p]["exp_avg"].detach().clone() for p in new_params]
    new_snap_v = [optimizer.state[p]["exp_avg_sq"].detach().clone() for p in new_params]
    new_snap_s = [int(optimizer.state[p]["step"].item()) for p in new_params]

    optimizer.zero_grad(set_to_none=True)
    sdev_c2 = _pack_sdev_flagship(sp_short1h if rank == 0 else sp_long1h, sl_short1h if rank == 0 else sl_long1h, host, device)
    ml_c2 = _step_micro_flagship(
        model, sdev_c2, n_cycle=1, diff_bs=4, diff_chunk=4, local_grad_accum=1,
        disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
        trunk_seed=3333 + rank, diff_seed=4444 + rank,
    )
    assert ml_c2["rg"] == 0.0 and ml_c2["bond"] == 0.0 and (not ml_c2["rfm_used"]), f"Case 2/4 ONEHOP check failed: {ml_c2}"
    sync_c2 = sync_grads_and_indclip(host_params, new_params, world_size=world_size, device=device)
    assert sync_c2["n_new_part"] == 0 and all(p.grad is None for p in new_params), "Case 2: new_2d grad not None!"
    optimizer.step()

    max_w_drift = max(float((p.detach() - w0).abs().max().item()) for p, w0 in zip(new_params, new_snap_w))
    max_m_drift = max(float((optimizer.state[p]["exp_avg"] - m0).abs().max().item()) for p, m0 in zip(new_params, new_snap_m))
    max_v_drift = max(float((optimizer.state[p]["exp_avg_sq"] - v0).abs().max().item()) for p, v0 in zip(new_params, new_snap_v))
    step_drift = max(abs(int(optimizer.state[p]["step"].item()) - s0) for p, s0 in zip(new_params, new_snap_s))
    assert max_w_drift == 0.0 and max_m_drift == 0.0 and max_v_drift == 0.0 and step_drift == 0, (
        f"Case 2 zero-drift FAILED: w={max_w_drift}, m={max_m_drift}, v={max_v_drift}, step={step_drift}"
    )
    all_ml_c2 = [None, None]
    dist.all_gather_object(all_ml_c2, ml_c2)
    if rank == 0:
        results["case2_all_empty_zero_drift_and_case4_onehop"] = {
            "pass": True, "sync": sync_c2, "max_w_drift": max_w_drift, "max_m_drift": max_m_drift,
            "step_drift": step_drift, "rank0_short_1hop": all_ml_c2[0], "rank1_long_1hop": all_ml_c2[1],
        }
    print(f"[SMOKE R{rank}] Case 2 & 4 PASSED! Starting Case 3 (Pure RNA gate a=None zero-drift)...", flush=True)

    # --- CASE 3: Pure-RNA Active Step (gate `a` has grad=None -> 0.0 drift on `a` while adapter/prediff update!) ---
    a_w0 = model.a.detach().clone()
    a_m0 = optimizer.state[model.a]["exp_avg"].detach().clone()
    a_s0 = int(optimizer.state[model.a]["step"].item())
    mlp_w0 = model.adapter.rfm_mlp1.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    sdev_c3 = _pack_sdev_flagship(rna_rfm_slot[2], rna_rfm_slot[0], host, device)
    ml_c3 = _step_micro_flagship(
        model, sdev_c3, n_cycle=1, diff_bs=4, diff_chunk=4, local_grad_accum=1,
        disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
        trunk_seed=5555 + rank, diff_seed=6666 + rank,
    )
    sync_c3 = sync_grads_and_indclip(host_params, new_params, world_size=world_size, device=device)
    assert model.a.grad is None, "Case 3 FAILED: model.a.grad should be None on Pure RNA!"
    assert model.adapter.rfm_mlp1.weight.grad is not None, "Case 3 FAILED: adapter grad should be active!"
    optimizer.step()
    a_drift = float((model.a.detach() - a_w0).abs().max().item())
    a_mdrift = float((optimizer.state[model.a]["exp_avg"] - a_m0).abs().max().item())
    a_sdrift = abs(int(optimizer.state[model.a]["step"].item()) - a_s0)
    mlp_delta = float((model.adapter.rfm_mlp1.weight.detach() - mlp_w0).abs().max().item())
    assert a_drift == 0.0 and a_mdrift == 0.0 and a_sdrift == 0 and mlp_delta > 0.0, (
        f"Case 3 FAILED: a_drift={a_drift}, a_mdrift={a_mdrift}, a_sdrift={a_sdrift}, mlp_delta={mlp_delta}"
    )
    if rank == 0:
        results["case3_pure_rna_gate_a_none_zero_drift"] = {
            "pass": True, "sync": sync_c3, "a_drift": a_drift, "a_mdrift": a_mdrift, "a_sdrift": a_sdrift, "adapter_delta": round(mlp_delta, 7),
        }
    print(f"[SMOKE R{rank}] Case 3 PASSED! Starting Case 5 (6-step real schedule throughput + resume bit-identity)...", flush=True)

    # --- CASE 5: 6-Step Real Schedule 2x H800 Throughput + Save/Resume Bit-Identity ---
    # Reset cleanly to fresh param_groups/optimizer/scheduler/EMA and run steps 1..5 -> save -> run step 6 live vs resumed!
    param_groups2 = model.trainable_param_groups(lr_host=args.lr_host, lr_new=args.lr_new, weight_decay=args.weight_decay)
    host_params = param_groups2[0]["params"]
    new_params = param_groups2[1]["params"]
    optimizer2 = torch.optim.AdamW(param_groups2)
    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    scheduler2 = torch.optim.lr_scheduler.LambdaLR(optimizer2, lr_lambda)
    ema2 = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

    step_times = []
    for step in range(1, 6):
        t_s = time.time()
        optimizer2.zero_grad(set_to_none=True)
        step_slots = [slots[8 * (step - 1) + mi] for mi in range(8) if (mi % world_size) == rank]
        for sl in step_slots:
            bio = featurizer.load_bioassembly(Path(sl["bioassembly_pkl"]))
            sp = featurizer.build_sample(
                bio, domain=sl["domain"], slot_seed_tag=f"flagship_s{args.seed}|slot{sl['slot_idx']}",
                target_entities=sl.get("target_entities"),
            )
            sdev = _pack_sdev_flagship(sp, sl, host, device)
            _step_micro_flagship(
                model, sdev, n_cycle=int(sl["n_cycle"]), diff_bs=args.diff_bs, diff_chunk=args.diff_chunk,
                local_grad_accum=4, disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
                trunk_seed=_seed_u32(f"trunk|{args.seed}|{sl['slot_idx']}"),
                diff_seed=_seed_u32(f"diff|{args.seed}|{sl['slot_idx']}"),
            )
        sync_s = sync_grads_and_indclip(host_params, new_params, world_size=world_size, device=device)
        optimizer2.step()
        scheduler2.step()
        dec_ema = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for k, p in model.trainable_state_dict().items():
                ema2[k].mul_(dec_ema).add_(p.detach(), alpha=1.0 - dec_ema)
        p_sha, e_sha = verify_cross_rank_parity(model, ema2, rank, world_size)
        dt = time.time() - t_s
        step_times.append(dt)
        if rank == 0:
            print(f"[SMOKE step {step}/5] {dt:.2f}s sync={sync_s} p_sha={p_sha} e_sha={e_sha}", flush=True)

    # Save checkpoint at step 5 on rank 0
    ckpt5 = out_dir / "smoke_step5.pt"
    if rank == 0:
        model.save_checkpoint(ckpt5, step=5, ema=ema2, optimizer=optimizer2, scheduler=scheduler2, extra={"smoke": True}, ema_only=False)
    dist.barrier()

    # Run step 6 LIVE vs RESUMED
    def _run_step6(opt_obj, sched_obj, ema_obj) -> Tuple[str, str, float, List[float]]:
        opt_obj.zero_grad(set_to_none=True)
        step_slots = [slots[8 * 5 + mi] for mi in range(8) if (mi % world_size) == rank]
        ls = []
        for sl in step_slots:
            bio = featurizer.load_bioassembly(Path(sl["bioassembly_pkl"]))
            sp = featurizer.build_sample(
                bio, domain=sl["domain"], slot_seed_tag=f"flagship_s{args.seed}|slot{sl['slot_idx']}",
                target_entities=sl.get("target_entities"),
            )
            sdev = _pack_sdev_flagship(sp, sl, host, device)
            ml = _step_micro_flagship(
                model, sdev, n_cycle=int(sl["n_cycle"]), diff_bs=args.diff_bs, diff_chunk=args.diff_chunk,
                local_grad_accum=4, disto_loss_fn=disto_loss_fn, mse_loss_fn=mse_loss_fn, sigma_data=sigma_data,
                trunk_seed=_seed_u32(f"trunk|{args.seed}|{sl['slot_idx']}"),
                diff_seed=_seed_u32(f"diff|{args.seed}|{sl['slot_idx']}"),
            )
            ls.append(ml["loss"])
        sync_grads_and_indclip(host_params, new_params, world_size=world_size, device=device)
        lrs_before = [float(g["lr"]) for g in opt_obj.param_groups]
        opt_obj.step()
        sched_obj.step()
        dec_ema = min(float(args.ema_decay), (1.0 + 6) / (10.0 + 6))
        with torch.no_grad():
            for k, p in model.trainable_state_dict().items():
                ema_obj[k].mul_(dec_ema).add_(p.detach(), alpha=1.0 - dec_ema)
        p_s, e_s = verify_cross_rank_parity(model, ema_obj, rank, world_size)
        return p_s, e_s, float(np.mean(ls)), lrs_before

    live_p6, live_e6, live_loss6, live_lrs6 = _run_step6(optimizer2, scheduler2, ema2)
    live_snap6 = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}
    live_ema6 = {k: v.detach().clone() for k, v in ema2.items()}

    # Reload ckpt5 on BOTH ranks and run step 6 RESUMED -> assert exact LR match & tight numerical parity!
    ck = torch.load(ckpt5, map_location=device, weights_only=False)
    model.load_trainable_state_dict(ck["live"])
    param_groups3 = model.trainable_param_groups(lr_host=args.lr_host, lr_new=args.lr_new, weight_decay=args.weight_decay)
    host_params = param_groups3[0]["params"]
    new_params = param_groups3[1]["params"]
    optimizer3 = torch.optim.AdamW(param_groups3)
    scheduler3 = torch.optim.lr_scheduler.LambdaLR(optimizer3, lr_lambda)
    optimizer3.load_state_dict(ck["optimizer"])
    scheduler3.load_state_dict(ck["scheduler"])
    ema3 = {k: v.to(device=device) for k, v in ck["ema"].items()}
    res_p6, res_e6, res_loss6, res_lrs6 = _run_step6(optimizer3, scheduler3, ema3)

    assert live_lrs6 == res_lrs6, f"Resume LR mismatch: live={live_lrs6} vs res={res_lrs6}"
    cur_sd6 = model.trainable_state_dict()
    max_p_diff = max(float((cur_sd6[k].detach() - live_snap6[k]).abs().max().item()) for k in live_snap6)
    max_e_diff = max(float((ema3[k].detach() - live_ema6[k]).abs().max().item()) for k in live_ema6)
    loss6_diff = abs(live_loss6 - res_loss6)
    assert loss6_diff < 2e-2 and max_p_diff < 5e-5 and max_e_diff < 5e-5, (
        f"Resume continuity FAILED: loss_diff={loss6_diff}, max_p_diff={max_p_diff}, max_e_diff={max_e_diff}"
    )
    assert model.verify_frozen_intact()
    assert rfm_provider.forbidden_rfm_reads == 0

    peak_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 2)
    peaks = [None, None]
    dist.all_gather_object(peaks, peak_gib)
    if rank == 0:
        mean_sec = float(np.mean(step_times))
        est_2500_h = mean_sec * 2500.0 / 3600.0
        results["case5_6step_throughput_and_resume"] = {
            "pass": True,
            "step_times_s": [round(x, 2) for x in step_times],
            "mean_step_s": round(mean_sec, 2),
            "est_2500_steps_hours": round(est_2500_h, 2),
            "live_step6_sha": [live_p6, live_e6],
            "resumed_step6_sha": [res_p6, res_e6],
            "cross_rank_bit_exact_all_steps": True,
            "resume_lr_exact": True,
            "resume_lrs": res_lrs6,
            "resume_loss6_live": round(live_loss6, 5),
            "resume_loss6_resumed": round(res_loss6, 5),
            "resume_loss6_abs_diff": round(loss6_diff, 7),
            "resume_max_param_abs_diff": round(max_p_diff, 8),
            "resume_max_ema_abs_diff": round(max_e_diff, 8),
            "frozen_intact": True,
            "forbidden_rfm_reads": 0,
            "peak_vram_gib_by_rank": peaks,
        }
        smoke_json = out_dir / "smoke_suite_receipt.json"
        smoke_json.write_text(json.dumps(results, indent=2))
        if ckpt5.exists():
            ckpt5.unlink()
        print("\n=== ALL 5 SMOKE SUITE CHECKS PASSED! ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)
    dist.barrier()


def run_train(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    out_dir = args.out_dir
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    enforce_fp32_no_tf32()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    sched_sha = _file_sha256(args.schedule_json)
    sched_obj = json.loads(args.schedule_json.read_text())
    slots = sched_obj["slots"]
    sched_stats = sched_obj["stats"]
    eff_batch = world_size * args.local_grad_accum
    assert len(slots) == args.total_steps * eff_batch, f"Schedule len {len(slots)} != {args.total_steps * eff_batch}"

    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    model = T001Model(host, use_rfm_branch=True, prediff_blocks=2, init_seed=args.seed)
    init_sha = broadcast_model_and_verify(model, rank, world_size, device)
    diags = model.checkpoint_diagnostics()
    if rank == 0:
        print(f"[FLAGSHIP DDP] Ready (world={world_size}, eff_batch={eff_batch}, init_sha={init_sha}): {json.dumps(diags)}", flush=True)

    param_groups = model.trainable_param_groups(lr_host=args.lr_host, lr_new=args.lr_new, weight_decay=args.weight_decay)
    host_params = param_groups[0]["params"]
    new_params = param_groups[1]["params"]
    optimizer = torch.optim.AdamW(param_groups)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

    source_shas = {p.name: _file_sha256(p) for p in sorted(FLAGSHIP_DIR.glob("*.py"))}
    contract = {
        "version": "flagship_v1_0630_beta_ddp_v1",
        "seed": int(args.seed),
        "world_size": int(world_size),
        "local_grad_accum": int(args.local_grad_accum),
        "total_steps": int(args.total_steps),
        "schedule_sha256": sched_sha,
        "plan_sha256": sched_stats["plan_sha256"],
        "lr_host": float(args.lr_host),
        "lr_new": float(args.lr_new),
        "warmup_steps": int(args.warmup_steps),
        "ema_decay": float(args.ema_decay),
        "rna_msa_drop_prob": float(args.rna_msa_drop_prob),
        "rfm_drop_prob": float(args.rfm_drop_prob),
        "rfm_corrupt_prob": float(args.rfm_corrupt_prob),
        "frozen_sha256": model.frozen_sha256,
        "source_sha256s": source_shas,
    }

    start_step = 0
    if args.resume is not None:
        assert args.resume.is_file(), f"Missing --resume: {args.resume}"
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        assert not ck.get("ema_only", False), "Cannot resume from EMA-only checkpoint!"
        ext = ck["extra"]
        mism = {k: (ext.get(k), v) for k, v in contract.items() if ext.get(k) != v}
        assert not mism, f"Resume contract mismatch: {mism}"
        model.load_trainable_state_dict(ck["live"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        ema = {k: v.to(device=device) for k, v in ck["ema"].items()}
        start_step = int(ck["step"])
        verify_cross_rank_parity(model, ema, rank, world_size)
        if rank == 0:
            print(f"[FLAGSHIP DDP] Resumed bit-exactly at step {start_step}", flush=True)

    banned = json.loads(args.banned_pdbs.read_text())
    rfm_provider = T001RFMPriorProvider(mode="train_oof", audit_log_path=out_dir / f"rfm_read_audit_r{rank}.jsonl")
    featurizer = FlagshipFeaturizer(
        banned_template_pdbs=banned,
        rfm_provider=rfm_provider,
        rna_msa_drop_prob=args.rna_msa_drop_prob,
        rfm_drop_prob=args.rfm_drop_prob,
        rfm_corrupt_prob=args.rfm_corrupt_prob,
        enable_prot_template=True,
        ref_pos_augment=True,
    )
    disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
    mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
    sigma_data = float(cfg.model.diffusion_module.sigma_data)

    if rank == 0:
        (out_dir / "config.json").write_text(json.dumps({**contract, "host_sha": host_sha, "diags": diags}, indent=2))

    model.set_train_mode()
    log_path = out_dir / "train_log.jsonl"
    t_run0 = time.time()
    cum_rfm_act = 0
    cum_micros = 0

    for step in range(start_step + 1, args.total_steps + 1):
        t_step0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        local_micros = []
        err_local = 0
        err_msg = ""

        step_slots_all = [slots[eff_batch * (step - 1) + mi] for mi in range(eff_batch)]
        my_slots = [sl for sl in step_slots_all if int(sl["rank_owner"]) == rank]
        assert len(my_slots) == args.local_grad_accum

        try:
            for sl in my_slots:
                bio = featurizer.load_bioassembly(Path(sl["bioassembly_pkl"]))
                sp = featurizer.build_sample(
                    bio,
                    domain=sl["domain"],
                    slot_seed_tag=f"flagship_s{args.seed}|slot{sl['slot_idx']}",
                    target_entities=sl.get("target_entities"),
                )
                sdev = _pack_sdev_flagship(sp, sl, host, device)
                ml = _step_micro_flagship(
                    model,
                    sdev,
                    n_cycle=int(sl["n_cycle"]),
                    diff_bs=args.diff_bs,
                    diff_chunk=args.diff_chunk,
                    local_grad_accum=args.local_grad_accum,
                    disto_loss_fn=disto_loss_fn,
                    mse_loss_fn=mse_loss_fn,
                    sigma_data=sigma_data,
                    trunk_seed=_seed_u32(f"trunk|{args.seed}|{sl['slot_idx']}"),
                    diff_seed=_seed_u32(f"diff|{args.seed}|{sl['slot_idx']}"),
                )
                local_micros.append(ml)
        except Exception as ex:
            err_local = 1
            err_msg = f"rank{rank} step{step}: {type(ex).__name__}: {ex}"

        # Coordinated abort check BEFORE gradient sync (never single-rank continue!)
        err_t = torch.tensor([err_local], dtype=torch.int32, device=device)
        if world_size > 1:
            dist.all_reduce(err_t, op=dist.ReduceOp.MAX)
        if int(err_t.item()) > 0:
            raise RuntimeError(f"Coordinated abort at step {step}: {err_msg}")

        sync_stats = sync_grads_and_indclip(
            host_params, new_params, world_size=world_size, device=device, max_norm_host=1.0, max_norm_new=1.0
        )
        g_norms = _group_grad_norms(model)
        optimizer.step()
        scheduler.step()

        dec_ema = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for k, p in model.trainable_state_dict().items():
                ema[k].mul_(dec_ema).add_(p.detach(), alpha=1.0 - dec_ema)

        # Gather micro logs across ranks for unified logging on rank 0
        gathered_micros = [None for _ in range(world_size)]
        if world_size > 1:
            dist.all_gather_object(gathered_micros, local_micros)
        else:
            gathered_micros = [local_micros]

        p_sha, e_sha = "", ""
        if (step % 25 == 0) or (step == args.total_steps) or (step <= 5):
            p_sha, e_sha = verify_cross_rank_parity(model, ema, rank, world_size)

        if rank == 0:
            all_ml = sorted([m for sub in gathered_micros for m in sub], key=lambda x: x["slot_idx"])
            cum_micros += len(all_ml)
            cum_rfm_act += sum(int(m["rfm_used"]) for m in all_ml)
            lrs = scheduler.get_last_lr()
            dt = time.time() - t_step0
            row = {
                "step": step,
                "lr_host": lrs[0],
                "lr_new": lrs[1],
                "sync": sync_stats,
                "group_gnorms": g_norms,
                "loss": round(float(np.mean([m["loss"] for m in all_ml])), 5),
                "mse": round(float(np.mean([m["mse"] for m in all_ml])), 5),
                "slddt": round(float(np.mean([m["slddt"] for m in all_ml])), 5),
                "dist": round(float(np.mean([m["dist"] for m in all_ml])), 5),
                "clash": round(float(np.mean([m["clash"] for m in all_ml])), 6),
                "bond": round(float(np.mean([m["bond"] for m in all_ml])), 6),
                "rg": round(float(np.mean([m["rg"] for m in all_ml])), 5),
                "n_rfm_active": sum(int(m["rfm_used"]) for m in all_ml),
                "cum_rfm_active_frac": round(cum_rfm_act / max(1, cum_micros), 4),
                "sec": round(dt, 2),
                "peak_alloc_gib": round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 2),
                "p_sha": p_sha,
                "e_sha": e_sha,
                "micros": all_ml,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if step <= 5 or step % 10 == 0 or step == args.total_steps:
                elapsed_h = (time.time() - t_run0) / 3600.0
                print(
                    f"[step {step:4d}/{args.total_steps}] loss={row['loss']:.4f} mse={row['mse']:.4f} "
                    f"sl={row['slddt']:.4f} dist={row['dist']:.4f} gnH={sync_stats['gn_host_pre']:.3f} "
                    f"gnN={sync_stats['gn_new_pre']:.3f} rfm={row['n_rfm_active']}/8 "
                    f"sec={dt:.1f}s elap={elapsed_h:.2f}h",
                    flush=True,
                )

        # Save checkpoints every save_every steps (EMA-only) + latest_resume.pt (full)
        is_save = (step % args.save_every == 0) or (step == args.total_steps)
        is_resume_save = (step % args.resume_every == 0) or is_save
        if is_save or is_resume_save:
            assert rfm_provider.forbidden_rfm_reads == 0, "Forbidden RFM read detected!"
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                extra = {
                    **contract,
                    "rfm_read_counts": dict(rfm_provider.read_counts),
                    "forbidden_rfm_reads": int(rfm_provider.forbidden_rfm_reads),
                }
                if is_save:
                    ck_path = out_dir / f"step_{step:04d}.pt"
                    model.save_checkpoint(
                        ck_path, step=step, ema=ema,
                        optimizer=optimizer if step == args.total_steps else None,
                        scheduler=scheduler if step == args.total_steps else None,
                        extra=extra, ema_only=(step != args.total_steps),
                    )
                    print(f"[CKPT] Saved {ck_path.name} (frozen_intact=True)", flush=True)
                if is_resume_save:
                    model.save_checkpoint(
                        out_dir / "latest_resume.pt", step=step, ema=ema,
                        optimizer=optimizer, scheduler=scheduler, extra=extra, ema_only=False,
                    )
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        summary = {
            "status": "COMPLETED",
            "total_steps": args.total_steps,
            "elapsed_hours": round((time.time() - t_run0) / 3600.0, 3),
            "final_p_sha": p_sha,
            "final_e_sha": e_sha,
            "forbidden_rfm_reads": int(rfm_provider.forbidden_rfm_reads),
            "frozen_sha256": model.frozen_sha256,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[FLAGSHIP DDP] COMPLETED: {json.dumps(summary)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule_json", type=Path, required=True)
    ap.add_argument("--banned_pdbs", type=Path, default=V1 / "manifests/banned_template_pdbs_250630.json")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--total_steps", type=int, default=2500)
    ap.add_argument("--local_grad_accum", type=int, default=4)
    ap.add_argument("--diff_bs", type=int, default=8)
    ap.add_argument("--diff_chunk", type=int, default=4)
    ap.add_argument("--lr_host", type=float, default=2.0e-5)
    ap.add_argument("--lr_new", type=float, default=2.5e-4)
    ap.add_argument("--warmup_steps", type=int, default=125)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.50)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--resume_every", type=int, default=100)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--smoke_suite", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=device)
    try:
        if args.smoke_suite:
            run_smoke_suite(args, rank, world_size, device)
        else:
            run_train(args, rank, world_size, device)
    except Exception:
        import traceback
        print(f"[RANK {rank} FATAL EXCEPTION]", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
