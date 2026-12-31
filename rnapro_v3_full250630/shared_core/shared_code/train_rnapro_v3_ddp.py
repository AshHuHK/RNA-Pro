#!/usr/bin/env python3
"""Unified RNA-Pro V3 Dual-H800 (2x80GB) Deterministic Prefetch DDP Trainer.

Shared across ALL 3 H800 nodes (Node C = 1a-Ctrl, Node D = 1a-V2A, Node A = 1a-V2A + RibonanzaNet2):
  - Protenix_v3 pinned FIRST on sys.path (asserted on every rank & worker).
  - Frozen RAW Protenix V1-0630 host (`e850a6b1...`), `confidence_head` strictly frozen.
  - 1,692-PDB template ban union (`5c735cfe...`) + global cutoff 2025-06-30 + Q-60d;
    verifies `selected_templates[*]["pdb"]`, `release_date`, and `len == n_selected` on EVERY sample.
  - Exact matched 1,050 x 8 (= 8,400 slots) schedule (`schedule_1050x8_v3.json`), `crop_size=512`,
    `rnp_interface_safe_crop=True`, `diff_bs=8` (NEVER halved!), `diff_chunk=2`, BF16 trunk + FP32 diff/loss.
  - Physically zero-MSA RFMcoFold-v3 OOF prior (`--use_rfm 1`, `drop=0.25`, `corrupt=0.20`, zero split-chain fallback).
  - Optional Option-A RibonanzaNet2 (0..46 weighted cache) L308 residual branch (`--use_rnet2 1`, `drop=0.15`).
  - Independent 3-group DDP FP32 gradient sync + per-parameter participation bit + IndClip (`host`, `new_2d`, `rnet2`).
  - Bounded CPU spawn prefetch pool (`--workers 3`, zero CUDA init in workers, verified `fast_msa_v3`).
  - Atomic cross-node resumable checkpoints (`ddp_resume_state.py`) + `--parity_smoke 2` + coordinated `--hard_stop_utc`.
"""
from __future__ import annotations

import os
import sys

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}, not {P3}!"

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import gc
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import norm as sp_norm
import torch
import torch.distributed as dist
import protenix.model.utils as _ptx_utils

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
SHARED = HUB / "shared_code"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"

for _p in (str(SHARED), str(HUB / "nodeA/code"), str(FLAGSHIP_DIR), str(T001_CODE), str(V1 / "v1_core"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from ddp_resume_state import (  # noqa: E402
    file_sha256,
    load_full_ddp_checkpoint,
    save_full_ddp_checkpoint,
)
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
import prefetch_worker_v3 as pworker  # noqa: E402
from rnet2_wrapper import UnifiedRNAProV3Model  # noqa: E402
from train_flagship_ddp import _safe_state_digest, broadcast_model_and_verify, verify_cross_rank_parity  # noqa: E402
from train_t001 import _chunked_interface_atom_mask, _move_to_dev  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402

EXPECTED_HOST_SHA = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
EXPECTED_INNER_TRAIN_SHA = "910eeea9eb852fef3a2c4478fc40a5941030981fde9cd53a58b7b28bb117b74f"
EXPECTED_BAN1692_SHA = "5c735cfeba49211b547d13dd47ccfe786fe4df2b02f6ce0ac0f7363d3d7c0f81"
GLOBAL_CUTOFF_DATE = "2025-06-30"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> datetime.datetime:
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)


def atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return file_sha256(path)


def audit_template_records(audit_list: Sequence[Mapping[str, Any]], query_pdb: str, ban_set: Set[str]) -> Dict[str, Any]:
    """Strict template audit: selected_templates[*]['pdb'], release_date <= min(cutoff, 2025-06-30), len == n_selected."""
    q = query_pdb.lower()
    chains = 0
    n_sel_tot = 0
    violations: List[str] = []
    max_rd = ""
    for rec in audit_list:
        chains += 1
        stpls = rec.get("selected_templates", [])
        n_sel = int(rec.get("n_selected", -1))
        if len(stpls) != n_sel:
            violations.append(f"len_mismatch:{q}:{len(stpls)}!={n_sel}")
        cutoff = str(rec.get("cutoff", ""))
        for t in stpls:
            n_sel_tot += 1
            tp = str(t.get("pdb", "")).lower()
            trd = str(t.get("release_date", ""))
            if not tp or tp in ban_set or tp == q:
                violations.append(f"banned_or_self:{q}:{tp}")
            if (not trd) or trd > cutoff or trd > GLOBAL_CUTOFF_DATE:
                violations.append(f"date_violation:{q}:{tp}:{trd}>{cutoff}")
            if trd > max_rd:
                max_rd = trd
    return {
        "chains_audited": chains,
        "selected_templates_verified": n_sel_tot,
        "violations": violations,
        "max_selected_release_date": max_rd,
    }


def sync_grads_and_indclip_multi(
    named_groups: List[Tuple[str, List[torch.nn.Parameter], float]],
    *,
    world_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact multi-group DDP FP32 gradient sync + participation bit + independent per-group IndClip."""
    all_params: List[torch.nn.Parameter] = []
    group_slices: List[Tuple[str, int, int, float]] = []
    for gname, plist, max_norm in named_groups:
        s0 = len(all_params)
        all_params.extend(plist)
        group_slices.append((gname, s0, len(all_params), float(max_norm)))
    n_all = len(all_params)

    nonfinite = 0
    part_local = torch.zeros(n_all, dtype=torch.int32, device=device)
    for i, p in enumerate(all_params):
        if p.grad is not None:
            part_local[i] = 1
            if not bool(torch.isfinite(p.grad).all().item()):
                nonfinite = 1

    if world_size > 1:
        nf_t = torch.tensor([nonfinite], dtype=torch.int32, device=device)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        nonfinite = int(nf_t.item())
    if nonfinite > 0:
        raise FloatingPointError("Coordinated abort: non-finite gradient detected on at least one rank!")

    part_global = part_local.clone()
    if world_size > 1:
        dist.all_reduce(part_global, op=dist.ReduceOp.SUM)
        active_indices = torch.nonzero(part_global > 0, as_tuple=False).flatten().tolist()
        BUCKET_ELEMS = 32 * 1024 * 1024
        cur_bucket: List[int] = []
        cur_elems = 0

        def _flush(idxs: List[int]) -> None:
            if not idxs:
                return
            total = sum(all_params[i].numel() for i in idxs)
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
                _flush(cur_bucket)
                cur_bucket = []
                cur_elems = 0
            cur_bucket.append(i)
            cur_elems += n
        _flush(cur_bucket)

        for i in range(n_all):
            if int(part_global[i].item()) == 0:
                all_params[i].grad = None

    stats: Dict[str, Any] = {}
    for gname, s0, s1, max_norm in group_slices:
        g_ps = all_params[s0:s1]
        active = [p for p in g_ps if p.grad is not None]
        gn_pre = (
            float(torch.nn.utils.clip_grad_norm_(active, max_norm, error_if_nonfinite=True).item())
            if active
            else 0.0
        )
        stats[f"gn_{gname}_pre"] = round(gn_pre, 5)
        stats[f"{gname}_clipped"] = bool(gn_pre > max_norm)
        stats[f"n_{gname}_part"] = int((part_global[s0:s1] > 0).sum().item())
        stats[f"n_{gname}_total"] = s1 - s0
    return stats


def _pack_sdev(
    samp: Dict[str, Any],
    rnet2_cond_cpu: Optional[Dict[str, Any]],
    slot: Dict[str, Any],
    host: Any,
    device: torch.device,
) -> Dict[str, Any]:
    ifd_dev = _move_to_dev(samp["input_feature_dict"], device)
    ifd_dev = update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd_dev))
    cond_dev = {
        "rfm_pair": samp["cond_2d"]["rfm_pair"].to(device, non_blocking=True) if samp["cond_2d"]["rfm_pair"] is not None else None,
        "rfm_valid": samp["cond_2d"]["rfm_valid"].to(device, non_blocking=True) if samp["cond_2d"]["rfm_valid"] is not None else None,
        "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
        "prior_source": str(samp["cond_2d"]["prior_source"]),
        "rfm_used": bool(samp["cond_2d"].get("rfm_used", False)),
        "corrupted": bool(samp["cond_2d"].get("corrupted", False)),
        "swap_frac": float(samp["cond_2d"].get("swap_frac", 0.0)),
    }
    rnet2_dev: Optional[Dict[str, Any]] = None
    if rnet2_cond_cpu is not None:
        rnet2_dev = {
            "has_rnet2": bool(rnet2_cond_cpu["has_rnet2"]),
            "s_rnet": rnet2_cond_cpu["s_rnet"].to(device, non_blocking=True) if rnet2_cond_cpu["s_rnet"] is not None else None,
            "z_rnet": rnet2_cond_cpu["z_rnet"].to(device, non_blocking=True) if rnet2_cond_cpu["z_rnet"] is not None else None,
            "s_mask": rnet2_cond_cpu["s_mask"].to(device, non_blocking=True),
            "z_mask": rnet2_cond_cpu["z_mask"].to(device, non_blocking=True),
        }
    return {
        "slot_idx": int(slot["slot_idx"]),
        "pdb_id": str(samp["pdb_id"]),
        "domain": str(slot["domain"]),
        "ifd": ifd_dev,
        "gt_coords": samp["gt_coords"].to(device, non_blocking=True),
        "gt_atom_mask": samp["gt_atom_mask"].to(device, non_blocking=True),
        "train_o3p_pairs": samp["train_o3p_pairs"].to(device, non_blocking=True),
        "token_orig_res_id": samp["token_orig_res_id"].to(device, non_blocking=True),
        "atom_ref_uid": samp["atom_ref_uid"].to(device, non_blocking=True),
        "cond": cond_dev,
        "rnet2_cond": rnet2_dev,
        "req_rna_msa": bool(samp["req_rna_msa"]),
        "rna_nonq_depth": int(samp["rna_nonq_depth"]),
        "depth_feat": float(samp["depth_feat"]),
        "is_cropped": bool(samp["is_cropped"]),
        "crop_method": str(samp["crop_method"]),
        "orig_has_protein": bool(samp["orig_has_protein"]),
        "input_sha256": str(samp["input_sha256"]),
    }


class StratifiedPermutedNoiseSampler:
    """Exact marginal LogNormal(p_mean, p_std) quantile-stratified noise sampler with per-crop random permutation."""

    def __init__(self, base_sampler: Any, seed: int) -> None:
        self.p_mean = float(getattr(base_sampler, "p_mean", -1.2))
        self.p_std = float(getattr(base_sampler, "p_std", 1.5))
        self.sigma_data = float(getattr(base_sampler, "sigma_data", 16.0))
        self.rng = np.random.default_rng(int(seed))

    def __call__(self, size: Any, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        if isinstance(size, int):
            n = size
            shape = (size,)
        else:
            shape = tuple(size)
            n = int(np.prod(shape))
        u = (np.arange(n, dtype=np.float64) + self.rng.uniform(1e-6, 1.0 - 1e-6, size=n)) / float(n)
        self.rng.shuffle(u)
        z = sp_norm.ppf(u)
        sig = self.sigma_data * np.exp(self.p_mean + self.p_std * z)
        return torch.from_numpy(sig.astype(np.float32)).reshape(shape).to(device)


def _step_micro(
    model: UnifiedRNAProV3Model,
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
    w_clash: float,
    w_bond: float,
    w_rg: float,
    noise_sampler_mode: str = "stratified_permuted",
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
            rnet2_cond=sdev["rnet2_cond"],
        )
        z_diff = model.refine_pair(z_st, rna_tok, ctx)

        with torch.autocast(device_type="cuda", enabled=False):
            disto_logits = host.distogram_head(z_diff.float())
            l_dist = disto_loss_fn(logits=disto_logits, true_coordinate=gt_c, coordinate_mask=gt_m, rep_atom_mask=rep)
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

            eff_bs = int(diff_bs)  # NEVER halve!
            eff_chunk = min(int(diff_chunk), eff_bs)

            _rot_rng = np.random.default_rng(int(diff_seed) ^ 0x5A5A5A5A)
            _orig_urr = _ptx_utils.uniform_random_rotation

            def _det_urr(N_sample: int = 1) -> torch.Tensor:
                r = Rotation.random(num=N_sample, random_state=_rot_rng)
                return torch.from_numpy(r.as_matrix()).float()

            if noise_sampler_mode == "stratified_permuted":
                active_noise_sampler = StratifiedPermutedNoiseSampler(host.train_noise_sampler, seed=int(diff_seed) ^ 0xA5A5A5A5)
            elif noise_sampler_mode == "iid":
                active_noise_sampler = host.train_noise_sampler
            else:
                raise ValueError(f"Unknown noise_sampler_mode: {noise_sampler_mode}")

            _ptx_utils.uniform_random_rotation = _det_urr
            try:
                _, x_den_f, sig_f = sample_diffusion_training(
                    noise_sampler=active_noise_sampler,
                    denoise_net=host.diffusion_module,
                    label_dict={"coordinate": gt_c, "coordinate_mask": gt_m},
                    input_feature_dict=ifd,
                    s_inputs=s_in.float(), s_trunk=s_st.float(), z_trunk=None,
                    pair_z=pair_z, p_lm=p_lm, c_l=c_l,
                    N_sample=eff_bs, diffusion_chunk_size=eff_chunk,
                    use_conditioning=True, enable_efficient_fusion=False,
                )
            finally:
                _ptx_utils.uniform_random_rotation = _orig_urr

            with torch.no_grad():
                true_aligned, _ = mse_loss_fn.weighted_rigid_align(
                    pred_coordinate=x_den_f.float(), true_coordinate=gt_c, coordinate_mask=gt_m,
                    is_dna=ifd["is_dna"], is_rna=ifd["is_rna"], is_ligand=ifd["is_ligand"],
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
            l_sl = smooth_lddt(x_den_f.float(), gt_c, valid_a, is_nuc_a, chunk=256, rna=is_rna_a, protein=is_prot_a)
            reg = compute_low_noise_geom_reg_p2(
                x_den_f.float(), sig_f.float(), gt_m, a2t, chain,
                sdev["token_orig_res_id"], sdev["train_o3p_pairs"],
                atom_ref_uid=sdev["atom_ref_uid"],
                clash_cut=2.0, bond_lo=1.52, bond_hi=1.70, sigma_gate=2.0, block_size=256,
            )
            rgs = rg_losses(x_den_f.float(), gt_c, valid_a, is_rna_a, is_cropped=sdev["is_cropped"], low_noise=(sig_f < 2.0))
            l_rg = rgs["rna"] if (sdev["is_cropped"] or not sdev["orig_has_protein"]) else 0.5 * (rgs["rna"] + rgs["whole"])

            loss = (
                4.0 * (l_mse + l_sl)
                + 1.0 * l_dist
                + float(w_clash) * reg["loss_clash"]
                + float(w_bond) * reg["loss_bond"]
                + float(w_rg) * l_rg
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {sdev['pdb_id']}!")
            (loss / float(local_grad_accum)).backward()
    finally:
        torch.set_rng_state(cpu_st)
        torch.cuda.set_rng_state(cuda_st)
        np.random.set_state(np_st)
        random.setstate(py_st)

    has_rnet2 = bool(sdev["rnet2_cond"] is not None and sdev["rnet2_cond"].get("has_rnet2", False))
    return {
        "slot_idx": int(sdev["slot_idx"]),
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "n_atoms": int(gt_c.shape[0]),
        "msa_rows": int(ifd["msa"].shape[0]),
        "n_cycle": int(n_cycle),
        "eff_bs": int(eff_bs),
        "is_cropped": bool(sdev["is_cropped"]),
        "crop_method": str(sdev["crop_method"]),
        "input_sha256": str(sdev["input_sha256"]),
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "rnet2_used": has_rnet2,
        "noise_sampler_mode": str(noise_sampler_mode),
        "n_low_sigma": int((sig_f < 2.0).sum().item()),
        "sig_min": round(float(sig_f.min().item()), 4),
        "sig_max": round(float(sig_f.max().item()), 4),
        "loss": round(float(loss.detach().item()), 5),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(reg["loss_bond"].detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
        "g": round(float(ctx["g"].detach().item()), 4),
    }


class SlotPrefetcher:
    """Bounded deterministic CPU spawn prefetcher preserving exact consumption order."""

    def __init__(self, slots: List[Dict[str, Any]], worker_cfg: Dict[str, Any], workers: int):
        self.slots = slots
        self.workers = int(workers)
        self.idx = 0
        self.pending: Dict[int, Any] = {}
        self.pool: Optional[ProcessPoolExecutor] = None
        self.window = max(2, 2 * self.workers) if self.workers > 0 else 0
        if self.workers > 0:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=mp.get_context("spawn"),
                initializer=pworker.start_worker,
                initargs=(worker_cfg,),
            )
            for j in range(min(self.window, len(self.slots))):
                self.pending[j] = self.pool.submit(pworker.fetch_slot, self.slots[j])
        else:
            # Synchronous in-process fallback (only for debugging!)
            raise ValueError("--workers must be >= 1 to keep fast_msa CPU isolation strict")

    def pop_next(self, expected_slot_idx: int) -> Tuple[Dict[str, Any], list, Optional[Dict[str, Any]], Dict[str, Any], float, float]:
        j = self.idx
        sl = self.slots[j]
        assert int(sl["slot_idx"]) == int(expected_slot_idx), f"Prefetch slot drift: {sl['slot_idx']} != {expected_slot_idx}"
        t0 = time.perf_counter()
        raw, tpl_audit, rnet2_bytes, audit_meta, cpu_s, _ = self.pending.pop(j).result(timeout=900)
        wait_s = time.perf_counter() - t0
        nxt = j + self.window
        if nxt < len(self.slots):
            self.pending[nxt] = self.pool.submit(pworker.fetch_slot, self.slots[nxt])
        self.idx += 1
        samp = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        rnet2_cpu = torch.load(io.BytesIO(rnet2_bytes), map_location="cpu", weights_only=False) if rnet2_bytes is not None else None
        return samp, tpl_audit, rnet2_cpu, audit_meta, wait_s, cpu_s

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def main() -> None:
    ap = argparse.ArgumentParser(description="RNA-Pro V3 Unified Dual-H800 DDP Trainer")
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--schedule_json", type=Path, default=SHARED / "schedule_1050x8_v3.json")
    ap.add_argument("--rfm_v3_manifest", type=Path, default=ROOT_LEGACY / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_train_run/oof_v3_nomsa_export/oof_v3_chain_sha256_manifest.json")
    ap.add_argument("--routes_tsv", type=Path, default=ROOT_LEGACY / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa/routes.tsv")
    ap.add_argument("--rfm_v3_asm_json", type=Path, default=None)
    ap.add_argument("--rnet2_cache_dir", type=Path, default=HUB / "nodeA/rnet2_cache_w0_46")
    ap.add_argument("--use_rfm", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_rnet2", type=int, default=0, choices=[0, 1])
    ap.add_argument("--enable_rna_msa", type=int, default=0, choices=[0, 1])
    ap.add_argument("--w_clash", type=float, required=True)
    ap.add_argument("--w_bond", type=float, default=0.10)
    ap.add_argument("--w_rg", type=float, default=0.10)
    ap.add_argument("--crop_size", type=int, default=512)
    ap.add_argument("--full_max_tokens", type=int, default=512)
    ap.add_argument("--rnp_interface_safe_crop", type=int, default=1, choices=[0, 1])
    ap.add_argument("--diff_bs", type=int, default=8)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--noise_sampler", type=str, default="stratified_permuted", choices=["stratified_permuted", "iid"])
    ap.add_argument("--lr_host", type=float, default=2.0e-5)
    ap.add_argument("--lr_new", type=float, default=1.0e-4)
    ap.add_argument("--lr_rnet2", type=float, default=1.0e-4)
    ap.add_argument("--weight_decay", type=float, default=1.0e-4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--total_steps", type=int, default=1050)
    ap.add_argument("--max_steps_this_run", type=int, default=0, help="Optional cap for this invocation (0 = total_steps)")
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--rnet2_drop_prob", type=float, default=0.15)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--deterministic", type=int, default=1, choices=[0, 1])
    ap.add_argument("--parity_smoke", type=int, default=0, help="If >0 (e.g. 2), run N steps + reload step 1 + exact replay check!")
    ap.add_argument("--resume", type=Path, default=None, help="Full DDP checkpoint directory to resume from")
    ap.add_argument("--resume_expected_sums_sha", type=str, default=None)
    ap.add_argument("--hard_stop_utc", type=str, default="", help="ISO UTC hard stop (e.g. 2026-12-29T23:40:00Z)")
    ap.add_argument("--hard_stop_margin_s", type=int, default=600, help="Seconds before hard_stop_utc to save & exit cleanly")
    args = ap.parse_args()

    # Initialize DDP
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 2, f"Expected 2x H800 DDP (world_size=2), got {world_size}"

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    try:
        enforce_fp32_no_tf32()
        torch.use_deterministic_algorithms(bool(args.deterministic))
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        # Verify immutable inputs
        sched_sha = file_sha256(args.schedule_json)
        sched_obj = json.loads(args.schedule_json.read_text(encoding="utf-8"))
        slots: List[Dict[str, Any]] = sched_obj["slots"]
        sched_stats = sched_obj["stats"]
        assert sched_stats["inner_train_sha256"] == EXPECTED_INNER_TRAIN_SHA
        assert len(slots) == int(args.total_steps) * 8

        ban_list, ban_sha = pworker.load_ban_1692()
        ban_set = set(ban_list)
        assert ban_sha == EXPECTED_BAN1692_SHA

        manifest_contract = {
            "schedule_sha256": sched_sha,
            "plan_sha256": str(sched_stats["plan_sha256"]),
            "inner_train_sha256": EXPECTED_INNER_TRAIN_SHA,
            "ban1692_sha256": ban_sha,
            "rfm_v3_manifest_sha256": file_sha256(args.rfm_v3_manifest) if args.use_rfm else "NONE",
            "rfm_v3_asm_sha256": file_sha256(args.rfm_v3_asm_json) if (args.use_rfm and args.rfm_v3_asm_json is not None) else "NONE",
            "routes_tsv_sha256": file_sha256(args.routes_tsv) if args.use_rfm else "NONE",
            "rnet2_manifest_sha256": file_sha256(args.rnet2_cache_dir / "rnet2_cache_manifest.json") if args.use_rnet2 else "NONE",
        }
        config_contract = {
            "arm": str(args.arm),
            "seed": int(args.seed),
            "deterministic": bool(args.deterministic),
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "w_clash": float(args.w_clash),
            "w_bond": float(args.w_bond),
            "w_rg": float(args.w_rg),
            "crop_size": int(args.crop_size),
            "full_max_tokens": int(args.full_max_tokens),
            "rnp_interface_safe_crop": bool(args.rnp_interface_safe_crop),
            "diff_bs": int(args.diff_bs),
            "diff_chunk": int(args.diff_chunk),
            "noise_sampler": str(args.noise_sampler),
            "lr_host": float(args.lr_host),
            "lr_new": float(args.lr_new),
            "lr_rnet2": float(args.lr_rnet2),
            "weight_decay": float(args.weight_decay),
            "warmup_steps": int(args.warmup_steps),
            "total_steps": int(args.total_steps),
            "ema_decay": float(args.ema_decay),
            "rfm_drop_prob": float(args.rfm_drop_prob) if args.use_rfm else 0.0,
            "rfm_corrupt_prob": float(args.rfm_corrupt_prob) if args.use_rfm else 0.0,
            "rnet2_drop_prob": float(args.rnet2_drop_prob) if args.use_rnet2 else 0.0,
        }

        # Load frozen Protenix V1-0630 host & unified model
        host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
        assert host_sha == EXPECTED_HOST_SHA, f"Host SHA mismatch: {host_sha}"
        cfg.use_msa = True
        cfg.use_rna_msa = bool(args.enable_rna_msa)
        cfg.use_template = True

        model = UnifiedRNAProV3Model(
            host,
            use_rfm_branch=bool(args.use_rfm),
            use_rnet2_branch=bool(args.use_rnet2),
            prediff_blocks=2,
            init_seed=args.seed,
        )
        init_sha = broadcast_model_and_verify(model, rank, world_size, device)
        model.set_train_mode()
        diags = model.checkpoint_diagnostics()

        param_groups = model.trainable_param_groups(
            lr_host=args.lr_host, lr_new=args.lr_new, lr_rnet2=args.lr_rnet2, weight_decay=args.weight_decay
        )
        named_clip_groups = [(g["name"], g["params"], 1.0) for g in param_groups]
        rnet2_params = model.rnet2_parameters()
        optimizer = torch.optim.AdamW(param_groups)

        def lr_lambda(step_idx: int) -> float:
            if step_idx < args.warmup_steps:
                return float(step_idx + 1) / float(max(1, args.warmup_steps))
            prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

        disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
        mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
        sigma_data = float(cfg.model.diffusion_module.sigma_data)

        start_step = 0
        cum_stats = Counter()
        if args.resume is not None:
            rc = load_full_ddp_checkpoint(
                args.resume,
                model=model,
                ema=ema,
                optimizer=optimizer,
                scheduler=scheduler,
                manifest=manifest_contract,
                config=config_contract,
                device=device,
                expected_sha256sums=args.resume_expected_sums_sha,
            )
            start_step = int(rc["step"])
            cum_stats.update(rc["cursor"].get("cum_stats", {}))
            if rank == 0:
                print(f"[{args.arm}] RESUMED verified DDP checkpoint {args.resume} at step={start_step} (shared_sha={rc['shared_sha256'][:16]})", flush=True)

        if rank == 0:
            atomic_write_json(
                args.out_dir / "run_config.json",
                {
                    "started_utc": utc_now(),
                    "host_sha256": host_sha,
                    "init_trainable_sha16": init_sha,
                    "diagnostics": diags,
                    "manifest_contract": manifest_contract,
                    "config_contract": config_contract,
                    "hard_stop_utc": args.hard_stop_utc,
                    "resumed_from": str(args.resume) if args.resume else None,
                    "start_step": start_step,
                },
            )
            print(f"[{args.arm}] READY | host={host_sha[:12]} init={init_sha} use_rfm={args.use_rfm} use_rnet2={args.use_rnet2} w_clash={args.w_clash} start_step={start_step}", flush=True)

        target_end_step = args.parity_smoke if args.parity_smoke > 0 else (args.max_steps_this_run if args.max_steps_this_run > 0 else args.total_steps)
        target_end_step = min(int(target_end_step), int(args.total_steps))
        assert target_end_step > start_step, f"Nothing to run: start_step={start_step} >= target_end_step={target_end_step}"

        # Slice this rank's future slots cleanly for prefetching
        my_slots = [sl for sl in slots[8 * start_step : 8 * target_end_step] if int(sl["rank_owner"]) == rank]
        if args.parity_smoke > 0:
            # Append step 2 slots again for post-reload exact replay verification!
            replay_step = start_step + 2
            my_slots = my_slots + [sl for sl in slots[8 * (replay_step - 1) : 8 * replay_step] if int(sl["rank_owner"]) == rank]

        worker_cfg = {
            "scratch_dir": str(args.out_dir / f"worker_scratch_r{rank}"),
            "seed": int(args.seed) + 1000 * rank,
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "rfm_v3_manifest": str(args.rfm_v3_manifest),
            "routes_tsv": str(args.routes_tsv),
            "rfm_v3_asm_json": str(args.rfm_v3_asm_json) if args.rfm_v3_asm_json else None,
            "rnet2_cache_dir": str(args.rnet2_cache_dir),
            "crop_size": int(args.crop_size),
            "full_max_tokens": int(args.full_max_tokens),
            "rnp_interface_safe_crop": bool(args.rnp_interface_safe_crop),
            "rfm_drop_prob": float(args.rfm_drop_prob),
            "rfm_corrupt_prob": float(args.rfm_corrupt_prob),
            "rnet2_drop_prob": float(args.rnet2_drop_prob),
        }

        hard_stop_dt = parse_utc(args.hard_stop_utc) if args.hard_stop_utc else None
        prefetcher = SlotPrefetcher(my_slots, worker_cfg, workers=args.workers)
        log_path = args.out_dir / "train_log.jsonl"
        tpl_max_rd = ""
        last_completed_step = start_step
        stopped_by_hard_stop = False
        smoke_records: List[Dict[str, Any]] = []
        smoke_ckpt_dir = args.out_dir / "smoke_ckpt_step_0001"
        smoke_ckpt_receipt: Optional[Dict[str, Any]] = None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()

        def _execute_step(step_num: int) -> Dict[str, Any]:
            nonlocal tpl_max_rd
            t_s0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            step_slots = slots[8 * (step_num - 1) : 8 * step_num]
            rank_slots = [sl for sl in step_slots if int(sl["rank_owner"]) == rank]
            assert len(rank_slots) == 4

            local_ml: List[Dict[str, Any]] = []
            local_wait = 0.0
            local_cpu = 0.0
            local_tpl_chains = 0
            local_tpl_sel = 0
            local_err = ""

            try:
                for sl in rank_slots:
                    samp, tpl_audit, rnet2_cpu, audit_meta, wait_s, cpu_s = prefetcher.pop_next(int(sl["slot_idx"]))
                    local_wait += wait_s
                    local_cpu += cpu_s
                    assert int(audit_meta["forbidden_rfm_reads"]) == 0, "Forbidden RFM read detected!"
                    assert int(audit_meta["verification_failures"]) == 0, "RFM verification failure!"
                    taud = audit_template_records(tpl_audit, str(sl["pdb_id"]), ban_set)
                    assert not taud["violations"], f"Template ban/date violation: {taud['violations']}"
                    local_tpl_chains += taud["chains_audited"]
                    local_tpl_sel += taud["selected_templates_verified"]
                    if taud["max_selected_release_date"] > tpl_max_rd:
                        tpl_max_rd = taud["max_selected_release_date"]

                    sdev = _pack_sdev(samp, rnet2_cpu, sl, model.host, device)
                    ml = _step_micro(
                        model,
                        sdev,
                        n_cycle=int(sl["n_cycle"]),
                        diff_bs=int(args.diff_bs),
                        diff_chunk=int(args.diff_chunk),
                        local_grad_accum=4,
                        disto_loss_fn=disto_loss_fn,
                        mse_loss_fn=mse_loss_fn,
                        sigma_data=sigma_data,
                        trunk_seed=int(sl["trunk_seed"]),
                        diff_seed=int(sl["diff_seed"]),
                        w_clash=float(args.w_clash),
                        w_bond=float(args.w_bond),
                        w_rg=float(args.w_rg),
                        noise_sampler_mode=str(args.noise_sampler),
                    )
                    ml["rnet2_stats"] = audit_meta.get("rnet2_stats", {})
                    local_ml.append(ml)
                    del sdev, samp, rnet2_cpu
            except Exception as exc:
                local_err = f"rank{rank}:{type(exc).__name__}:{exc}"
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

            errs_all = [None, None]
            dist.all_gather_object(errs_all, local_err)
            if any(errs_all):
                raise RuntimeError(" | ".join(e for e in errs_all if e))

            # If ALL 8 slots across both ranks had rnet2 OFF, zero out anchor grads cleanly so AdamW skips rnet2!
            if args.use_rnet2:
                loc_rnet_on = sum(int(m["rnet2_used"]) for m in local_ml)
                rt_t = torch.tensor([loc_rnet_on], dtype=torch.int32, device=device)
                dist.all_reduce(rt_t, op=dist.ReduceOp.SUM)
                if int(rt_t.item()) == 0:
                    for p in rnet2_params:
                        p.grad = None

            gstats = sync_grads_and_indclip_multi(named_clip_groups, world_size=world_size, device=device)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                sd = model.trainable_state_dict()
                dec_ema = min(float(args.ema_decay), (1.0 + step_num) / (10.0 + step_num))
                for k, v in ema.items():
                    v.mul_(dec_ema).add_(sd[k], alpha=1.0 - dec_ema)

            live_sha, ema_sha = verify_cross_rank_parity(model, ema, rank, world_size)
            dt = time.perf_counter() - t_s0

            gathered_ml = [None, None]
            dist.all_gather_object(
                gathered_ml,
                {
                    "rank": rank,
                    "ml": local_ml,
                    "wait_s": round(local_wait, 3),
                    "cpu_s": round(local_cpu, 3),
                    "tpl_chains": local_tpl_chains,
                    "tpl_sel": local_tpl_sel,
                    "tpl_max_rd": tpl_max_rd,
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
                    "peak_resv_gib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2),
                },
            )
            all_ml = sorted(gathered_ml[0]["ml"] + gathered_ml[1]["ml"], key=lambda x: x["slot_idx"])
            lrs = scheduler.get_last_lr()
            rec = {
                "step": int(step_num),
                "utc": utc_now(),
                "n_cycle": int(all_ml[0]["n_cycle"]),
                "loss": round(float(np.mean([m["loss"] for m in all_ml])), 5),
                "mse": round(float(np.mean([m["mse"] for m in all_ml])), 5),
                "slddt": round(float(np.mean([m["slddt"] for m in all_ml])), 5),
                "dist": round(float(np.mean([m["dist"] for m in all_ml])), 5),
                "clash": round(float(np.mean([m["clash"] for m in all_ml])), 6),
                "bond": round(float(np.mean([m["bond"] for m in all_ml])), 6),
                "rg": round(float(np.mean([m["rg"] for m in all_ml])), 5),
                "g": round(float(np.mean([m["g"] for m in all_ml])), 4),
                "rfm_on_in_step": sum(int(m["rfm_used"]) for m in all_ml),
                "rnet2_on_in_step": sum(int(m["rnet2_used"]) for m in all_ml),
                "gstats": gstats,
                "lrs": [float(x) for x in lrs],
                "live_sha16": live_sha,
                "ema_sha16": ema_sha,
                "sec": round(dt, 2),
                "wait_s_by_rank": [gathered_ml[0]["wait_s"], gathered_ml[1]["wait_s"]],
                "peak_alloc_gib_by_rank": [gathered_ml[0]["peak_alloc_gib"], gathered_ml[1]["peak_alloc_gib"]],
                "peak_resv_gib_by_rank": [gathered_ml[0]["peak_resv_gib"], gathered_ml[1]["peak_resv_gib"]],
                "tpl_chains": gathered_ml[0]["tpl_chains"] + gathered_ml[1]["tpl_chains"],
                "tpl_sel": gathered_ml[0]["tpl_sel"] + gathered_ml[1]["tpl_sel"],
                "tpl_max_rd": max(gathered_ml[0]["tpl_max_rd"], gathered_ml[1]["tpl_max_rd"]),
                "micros": all_ml,
            }
            return rec

        try:
            for step in range(start_step + 1, target_end_step + 1):
                # Coordinated hard-stop check BEFORE starting the next step!
                if hard_stop_dt is not None and args.parity_smoke == 0:
                    rem_s = (hard_stop_dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
                    should_stop = 1 if (rank == 0 and rem_s <= float(args.hard_stop_margin_s)) else 0
                    st_t = torch.tensor([should_stop], dtype=torch.int32, device=device)
                    dist.all_reduce(st_t, op=dist.ReduceOp.MAX)
                    if int(st_t.item()) > 0:
                        stopped_by_hard_stop = True
                        break

                rec = _execute_step(step)
                last_completed_step = step
                cum_stats["slots"] += 8
                cum_stats["rfm_on"] += rec["rfm_on_in_step"]
                cum_stats["rnet2_on"] += rec["rnet2_on_in_step"]
                cum_stats["tpl_chains"] += rec["tpl_chains"]
                cum_stats["tpl_sel"] += rec["tpl_sel"]

                if rank == 0:
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                    if step == start_step + 1 or step % 10 == 0 or step == target_end_step or args.parity_smoke > 0:
                        gs = rec["gstats"]
                        extra_r = f" gn_rnet={gs.get('gn_rnet2_pre', 0.0):.2f} rn_on={rec['rnet2_on_in_step']}/8" if args.use_rnet2 else ""
                        extra_f = f" gn_2d={gs.get('gn_new_2d_pre', 0.0):.2f} rfm_on={rec['rfm_on_in_step']}/8" if args.use_rfm else ""
                        print(
                            f"[{args.arm}] step {step:4d}/{args.total_steps} | loss={rec['loss']:.4f} "
                            f"mse={rec['mse']:.3f} sl={rec['slddt']:.3f} cl={rec['clash']:.5f} "
                            f"gn_h={gs['gn_host_pre']:.2f}{extra_f}{extra_r} | {rec['sec']:.1f}s "
                            f"wait={rec['wait_s_by_rank']} alloc={rec['peak_alloc_gib_by_rank']} "
                            f"live={rec['live_sha16'][:10]} ema={rec['ema_sha16'][:10]}",
                            flush=True,
                        )

                if args.parity_smoke > 0:
                    smoke_records.append(rec)
                    if step == start_step + 1:
                        cursor = {
                            "next_step": step + 1,
                            "next_global_slot_idx": step * 8,
                            "cum_stats": dict(cum_stats),
                        }
                        smoke_ckpt_receipt = save_full_ddp_checkpoint(
                            smoke_ckpt_dir,
                            model=model,
                            ema=ema,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            cursor=cursor,
                            manifest=manifest_contract,
                            config=config_contract,
                            device=device,
                            write_ema_eval=True,
                        )
                else:
                    if (args.save_every > 0 and step % args.save_every == 0) or step == target_end_step:
                        ck_dir = args.out_dir / f"ckpt_step_{step:04d}"
                        cursor = {
                            "next_step": step + 1,
                            "next_global_slot_idx": step * 8,
                            "cum_stats": dict(cum_stats),
                        }
                        rc = save_full_ddp_checkpoint(
                            ck_dir,
                            model=model,
                            ema=ema,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            cursor=cursor,
                            manifest=manifest_contract,
                            config=config_contract,
                            device=device,
                            write_ema_eval=True,
                        )
                        if rank == 0:
                            print(f"[{args.arm}] SAVED FULL DDP CKPT {ck_dir.name} | sums_sha={rc['sha256sums_sha256'][:16]}", flush=True)

            # If parity_smoke mode: reload step 1 checkpoint & verify bitwise-exact step 2 replay!
            if args.parity_smoke > 0:
                assert len(smoke_records) >= 2 and smoke_ckpt_receipt is not None
                load_full_ddp_checkpoint(
                    smoke_ckpt_dir,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    manifest=manifest_contract,
                    config=config_contract,
                    device=device,
                    expected_sha256sums=smoke_ckpt_receipt["sha256sums_sha256"],
                )
                replay_rec = _execute_step(start_step + 2)
                orig_rec = smoke_records[1]
                loss_diff = abs(float(replay_rec["loss"]) - float(orig_rec["loss"]))
                live_exact = replay_rec["live_sha16"] == orig_rec["live_sha16"]
                ema_exact = replay_rec["ema_sha16"] == orig_rec["ema_sha16"]
                if rank == 0:
                    smoke_rep = {
                        "arm": args.arm,
                        "status": "PASS" if (loss_diff == 0.0 and live_exact and ema_exact) else "FAIL",
                        "host_sha256": host_sha,
                        "init_trainable_sha16": init_sha,
                        "manifest_contract": manifest_contract,
                        "config_contract": config_contract,
                        "step1": smoke_records[0],
                        "step2_orig": orig_rec,
                        "step2_replay": replay_rec,
                        "replay_loss_abs_diff": loss_diff,
                        "replay_live_sha_exact": live_exact,
                        "replay_ema_sha_exact": ema_exact,
                        "smoke_ckpt_receipt": smoke_ckpt_receipt,
                    }
                    atomic_write_json(args.out_dir / "parity_smoke_report.json", smoke_rep)
                    print(f"[{args.arm}] PARITY SMOKE {smoke_rep['status']} | loss_diff={loss_diff} live_exact={live_exact} ema_exact={ema_exact}", flush=True)
                assert loss_diff == 0.0 and live_exact and ema_exact, (
                    f"Parity smoke replay failed: loss_diff={loss_diff} live={live_exact} ema={ema_exact}"
                )
                return

            # Graceful hard-stop handoff checkpoint if stopped early!
            handoff_receipt = None
            if stopped_by_hard_stop:
                ck_dir = args.out_dir / f"ckpt_step_{last_completed_step:04d}_handoff"
                cursor = {
                    "next_step": last_completed_step + 1,
                    "next_global_slot_idx": last_completed_step * 8,
                    "cum_stats": dict(cum_stats),
                }
                handoff_receipt = save_full_ddp_checkpoint(
                    ck_dir,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=last_completed_step,
                    cursor=cursor,
                    manifest=manifest_contract,
                    config=config_contract,
                    device=device,
                    write_ema_eval=True,
                )

            if rank == 0:
                summary = {
                    "arm": args.arm,
                    "status": "HANDOFF_HARD_STOP" if stopped_by_hard_stop else "COMPLETED",
                    "finished_utc": utc_now(),
                    "start_step": start_step,
                    "last_completed_step": last_completed_step,
                    "total_steps": args.total_steps,
                    "cum_stats": dict(cum_stats),
                    "handoff_receipt": handoff_receipt,
                    "manifest_contract": manifest_contract,
                    "config_contract": config_contract,
                }
                atomic_write_json(args.out_dir / "train_summary.json", summary)
                print(f"[{args.arm}] FINISHED ({summary['status']}) at step {last_completed_step}/{args.total_steps}", flush=True)
        finally:
            prefetcher.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
