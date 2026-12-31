#!/usr/bin/env python3
"""Phase 5 Card #2B Stage-1c — Exploratory Tail-Window Extension Runner v2 (90..160 even vs 90..120 even).

Revisions over v1 (`03947988`, retained untouched at 0444) per Codex #1 §85:
  1. Restores `@torch.no_grad()` on `_run_diffusion_step` and `run_forked_stage1c_tailwindow`, keeping ONLY
     `torch.enable_grad()` on the VJP `y = predict_fn(z, level)` backward call (matching Stage-1b `4f0c8f67`
     so `DiffusionModule` / `DiffusionTransformer` `torch.is_grad_enabled()` checkpointing paths match 100%).
     CPU smoke test explicitly verifies 315 False / 36 True grad-enabled calls across the 351 forked calls,
     and executes `W_EXT` `TFG_Zero` through `_run_diffusion_step` itself.
  2. Uses strict recursive `compare_prefix_strict` (checking ALL 2,240 non-timing leaves per packet / 35,840
     across 16 packets, strict key/len/type/finite/<=1e-5 checks + `gamma == 0.8` on all 16 prefix steps) AND
     saves full `prefix_vjp_logs` (`vjp_logs_90_120`) inside the lock JSON. CPU smoke test verifies all 5
     negative tamper cases (modified `pre_grad_loss`, truncated `g_rms`, NaN `applied_dx_rms`, modified
     `n_fallback`, modified `t_hat`) are rejected.
  3. Explicitly separates `prefix_wall_s`, `orig_tail_wall_s`, `ext_tail_wall_s`, and actual non-double-counted
     `combined_shared_wall_s`, and separates `orig_tail_extra_forward_calls = 0` from prefix `32`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import subprocess
import sys
import time
from math import isfinite
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("LAYERNORM_TYPE", "torch")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
for p in (str(P3D), str(P4D), str(P5D), str(C2A), str(C2B)):
    if p not in sys.path:
        sys.path.insert(0, p)

from local_em_ops import same_type_nonlocal_pair_set
from run_phase5_card2b_stage1 import (
    HUBER_DELTA_A,
    SEALED_DIRS_MUST_BLOCK,
    TARGET_SEED_ID,
    VJP_ATOM_CAP_MULT,
    VJP_BUDGET,
    W_EARLY,
    _stock_step,
    build_chunk5_noise_tape,
    build_protenix_noise_schedule,
    resolve_opaque_packet_to_potential,
    select_huber_rerank_idx,
    sha256_file,
    sha256_tensor_dict,
)
from run_phase5_card2b_stage1b_diag import (
    STAGE1B_RMS_FLOOR,
    STAGE1B_TARGETS,
    extract_stage1b_oids_from_stage1_report,
    run_intact_0_to_199_sparse_vjp_diag,
)
from sparse_dist_ops import batch_atom_rms, smooth_trust_region_step

STAGE1C_TARGETS = tuple(STAGE1B_TARGETS)  # ("9N9C", "8CBO")
STAGE1C_RMS_FLOOR = float(STAGE1B_RMS_FLOOR)  # 0.003
W_TAIL = tuple(range(122, 161, 2))  # 20 even steps: 122, 124, ..., 160
W_EXT = tuple(W_EARLY) + W_TAIL  # 36 even steps: 90, 92, ..., 160

EXPECTED_SHAS = {
    "stage1_runner_sha256": "334a8266d1cdb0727021f814c9f36cffd7b29fefceae5d86684455308dc61952",
    "stage1b_runner_sha256": "4f0c8f67f3c019a48c832cfd15341203af223e4763b3dd388e45d818bb907aa2",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "base_ckpt_sha256": "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "stage1_blind_lock_sha256": "f7ebe4d6b42d6ae3b9ed9dd39a11ac06b59e3dc787c413e34759d1c8d87bd867",
    "stage1_eval_report_sha256": "0d80ced6a19f85e0d896c4cbb7d5fa7a906765d5c87b190bba4003a11f968aeb",
    "stage1b_blind_lock_sha256": "53320ce1ff87696c91d312e746f5b9751e1592357105d62ff85220ce913db025",
    "stage1b_eval_report_sha256": "85be3acd7a65f9b6196b5aef92270e72c7460ba5aeeba136a6f54f8578ec259f",
    "prelock_stage1c_v1_sha256": "de220e0fb2f1752dec22f3736ded693773855741698e7b60fdcc3266d9876c50",
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is forbidden for Stage-1c v2 runner.")


def compare_prefix_strict(current: List[Dict[str, Any]], previous: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Strict recursive comparison of all 16 prefix logs (Codex #1 §85, 2,240 non-timing leaves/packet)."""
    def require(ok: bool, where: str) -> None:
        if not ok:
            raise ValueError("prefix mismatch: " + where)

    stats: Dict[str, Any] = {"n_steps_checked": 16, "max_comparable_field_diff": 0.0, "non_timer_leaves": 0}

    def compare(a: Any, b: Any, where: str) -> None:
        require(type(a) is type(b), where)
        if type(a) is dict:
            require(a.keys() == b.keys(), where)
            for k in b:
                if k != "vjp_s":
                    compare(a[k], b[k], where + "." + k)
        elif type(a) is list:
            require(len(a) == len(b), where)
            for i in range(len(a)):
                compare(a[i], b[i], f"{where}[{i}]")
        else:
            if type(a) is float:
                require(isfinite(a) and isfinite(b) and abs(a - b) <= 1e-5, where)
                stats["max_comparable_field_diff"] = max(stats["max_comparable_field_diff"], abs(a - b))
            else:
                require(type(a) in (int, bool) and a == b, where)
            stats["non_timer_leaves"] += 1

    require(len(current) == len(previous) == 16, "length")
    for i, s in enumerate(range(90, 121, 2)):
        require(current[i].get("step") == previous[i].get("step") == s, f"step {i}")
    normalized = []
    for row in current:
        entry = dict(row)
        if "gamma" in entry:
            require(type(entry["gamma"]) is float and entry.pop("gamma") == 0.8, "prefix gamma")
        normalized.append(entry)
    compare(normalized, previous, "prefix")
    return dict(stats, passed=True)


@torch.no_grad()
def _eval_loss_and_sat_nograd(
    coords: torch.Tensor,
    potential: Any,
    n_restraints: int,
) -> Tuple[List[Optional[float]], List[Optional[int]]]:
    """Evaluate per-sample Huber loss & satisfaction count safely (None for non-finite samples)."""
    b = coords.shape[0]
    losses: List[Optional[float]] = []
    sats: List[Optional[int]] = []
    for si in range(b):
        xi = coords[si]
        if not bool(torch.isfinite(xi).all().item()):
            losses.append(None)
            sats.append(None)
        else:
            ev = potential.evaluate(xi.to(torch.float32))
            losses.append(float(ev["loss_per_sample"].item()))
            sats.append(int(n_restraints - int(ev["n_active"].item())))
    return losses, sats


@torch.no_grad()
def _run_diffusion_step(
    i: int,
    x: torch.Tensor,
    predict_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tape: Dict[str, torch.Tensor],
    v_noise: List[float],
    potential: Any,
    *,
    mode: str,
    guide_set: set,
    vjp_budget: float,
    rms_floor: float,
    atom_cap_mult: float,
    record_tail_diag: bool,
    n_restraints: int,
    return_pre_tensors: bool = False,
) -> Dict[str, Any]:
    """Execute one exact Protenix diffusion step `i` under `@torch.no_grad()` (parity-identical to Stage-1b)."""
    noise = tape["schedule"]
    batch = x.shape[0]
    device = x.device

    R_mat = tape["rotation"][i]
    t_vec = tape["translation"][i]
    c_vec = x.mean(dim=-2, keepdim=True)
    x = torch.einsum("bij,bnj->bni", R_mat, x - c_vec) + t_vec

    prev, nxt = noise[i], noise[i + 1]
    gamma = 0.8 if v_noise[i + 1] > 1.0 else 0.0
    th = prev * (1.8 if v_noise[i + 1] > 1.0 else 1.0)
    x = x + 1.003 * (th.square() - prev.square()).clamp_min(0.0).sqrt() * tape["eps"][i]
    level = th.expand(batch)

    # Normal prediction b strictly under no_grad()
    b = predict_fn(x, level)
    u = _stock_step(x, b, th, nxt)

    vjp_log = None
    extra_fwds = 0
    is_guided = (mode in ("tfg_zero", "tfg")) and (i in guide_set)

    if is_guided:
        _require(potential is not None, "Potential required in tfg/tfg_zero mode")
        ts = time.perf_counter()
        fork_devs = [device.index or 0] if device.type == "cuda" else []
        # ONLY the VJP grad recomputation enables grad!
        with torch.random.fork_rng(devices=fork_devs), torch.enable_grad():
            z = x.detach().clone().requires_grad_(True)
            y = predict_fn(z, level)
            extra_fwds += 1
            ev_pre_grad = potential.evaluate(y)
            loss_sum = ev_pre_grad["loss_per_sample"].sum()
            (g_z_raw,) = torch.autograd.grad(loss_sum, z)
            pre_nonfin_grad_count = int((~torch.isfinite(g_z_raw)).sum().item())
            g_z = torch.nan_to_num(g_z_raw.detach(), nan=0.0, posinf=0.0, neginf=0.0)

        ev_pre_nograd = potential.evaluate(b.detach())
        max_abs_y_minus_b = float((y.detach() - b.detach()).abs().max().item())

        dx_prop, prop_meta = smooth_trust_region_step(
            g_z, th=float(th), vjp_budget=vjp_budget, rms_floor=rms_floor, atom_cap_mult=atom_cap_mult
        )
        dx = torch.zeros_like(dx_prop) if mode == "tfg_zero" else dx_prop

        ok = torch.isfinite(dx).flatten(1).all(1)
        use = ok & dx.ne(0).flatten(1).any(1)
        n_nonfinite_cand = n_fb = 0
        if use.any():
            xp = torch.where(use[:, None, None], x + dx, x)
            # Candidate prediction bp strictly under no_grad()!
            bp = predict_fn(xp, level)
            extra_fwds += 1
            cand = _stock_step(xp, bp, th, nxt)
            good = torch.isfinite(cand).flatten(1).all(1)
            upd_mask = use & good
            fb_mask = use & (~good)
            n_nonfinite_cand = n_fb = int(fb_mask.sum().item())
            x_next = torch.where(upd_mask[:, None, None], cand, u)
            dx_applied = torch.where(upd_mask[:, None, None], dx, torch.zeros_like(dx))
            y_post = torch.where(upd_mask[:, None, None], bp, b)
            ev_post_nograd = potential.evaluate(y_post.detach())
        else:
            upd_mask = torch.zeros((batch,), dtype=torch.bool, device=device)
            fb_mask = torch.zeros((batch,), dtype=torch.bool, device=device)
            x_next = u
            dx_applied = torch.zeros_like(dx)
            y_post = b
            ev_post_nograd = ev_pre_nograd

        vjp_s = time.perf_counter() - ts
        applied_rms = batch_atom_rms(dx_applied).detach().cpu().tolist()
        applied_peak = dx_applied.norm(dim=-1).amax(dim=-1).detach().cpu().tolist()
        atom_cap = float(atom_cap_mult * float(th))
        cap_ratios = [float(pk) / atom_cap if atom_cap > 0 else 0.0 for pk in applied_peak]
        sd_rms = batch_atom_rms(x_next - u).detach().cpu().tolist()

        pre_g_act = [int(q) for q in ev_pre_grad["n_active"].detach().cpu().tolist()]
        pre_ng_act = [int(q) for q in ev_pre_nograd["n_active"].detach().cpu().tolist()]
        post_ng_act = [int(q) for q in ev_post_nograd["n_active"].detach().cpu().tolist()]

        vjp_log = {
            "step": int(i),
            "sigma": float(prev),
            "t_hat": float(th),
            "gamma": float(gamma),
            "pre_grad_loss_per_sample": [float(q) for q in ev_pre_grad["loss_per_sample"].detach().cpu().tolist()],
            "pre_nograd_loss_per_sample": [float(q) for q in ev_pre_nograd["loss_per_sample"].detach().cpu().tolist()],
            "post_nograd_loss_per_sample": [float(q) for q in ev_post_nograd["loss_per_sample"].detach().cpu().tolist()],
            "max_abs_y_minus_b": max_abs_y_minus_b,
            "pre_grad_n_active": pre_g_act,
            "pre_nograd_n_active": pre_ng_act,
            "post_nograd_n_active": post_ng_act,
            "pre_nograd_sat_count": [n_restraints - a for a in pre_ng_act],
            "post_nograd_sat_count": [n_restraints - a for a in post_ng_act],
            "pre_nograd_per_restraint_loss": [[float(c) for c in row] for row in ev_pre_nograd["per_restraint_loss"].detach().cpu().tolist()],
            "post_nograd_per_restraint_loss": [[float(c) for c in row] for row in ev_post_nograd["per_restraint_loss"].detach().cpu().tolist()],
            "updated_mask": [bool(m) for m in upd_mask.detach().cpu().tolist()],
            "fallback_mask": [bool(m) for m in fb_mask.detach().cpu().tolist()],
            "pre_nan_to_num_nonfinite_grad_count": pre_nonfin_grad_count,
            "g_rms": prop_meta["g_rms"],
            "proposed_dx_rms": prop_meta["dx_rms"],
            "applied_dx_rms": [float(q) for q in applied_rms],
            "applied_dx_peak": [float(q) for q in applied_peak],
            "atom_cap_A": atom_cap,
            "atom_cap_ratio": cap_ratios,
            "step_delta_rms": [float(q) for q in sd_rms],
            "saturated_frac": prop_meta["saturated_frac"],
            "n_fallback": n_fb,
            "n_nonfinite_cand": n_nonfinite_cand,
            "n_nonfinite_after_fallback": int((~torch.isfinite(x_next).flatten(1).all(1)).sum().item()),
            "vjp_s": round(vjp_s, 3),
        }
    else:
        x_next = u
        y_post = b

    tail_diag = None
    if record_tail_diag and potential is not None:
        l_pre, s_pre = _eval_loss_and_sat_nograd(b.detach(), potential, n_restraints)
        if is_guided:
            l_ad, s_ad = _eval_loss_and_sat_nograd(y_post.detach(), potential, n_restraints)
        else:
            l_ad, s_ad = list(l_pre), list(s_pre)
        l_xn, s_xn = _eval_loss_and_sat_nograd(x_next.detach(), potential, n_restraints)
        tail_diag = {
            "step": int(i),
            "sigma": float(prev),
            "sigma_next": float(nxt),
            "gamma": float(gamma),
            "t_hat": float(th),
            "is_guided_step": bool(is_guided),
            "L_b_pre": l_pre,
            "L_b_adopted": l_ad,
            "L_x_next": l_xn,
            "sat_b_pre": s_pre,
            "sat_b_adopted": s_ad,
            "sat_x_next": s_xn,
        }

    res: Dict[str, Any] = {
        "x_next": x_next,
        "vjp_log": vjp_log,
        "tail_diag": tail_diag,
        "extra_fwds": extra_fwds,
    }
    if return_pre_tensors:
        res["pre_x_noisy"] = x.detach().clone()
        res["pre_b"] = b.detach().clone()
    return res


@torch.no_grad()
def run_intact_via_step(
    predict_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tape: Dict[str, torch.Tensor],
    potential: Any,
    *,
    mode: str = "base",
    guide_steps: Sequence[int] = W_EXT,
    vjp_budget: float = VJP_BUDGET,
    rms_floor: float = STAGE1C_RMS_FLOOR,
    atom_cap_mult: float = VJP_ATOM_CAP_MULT,
    n_steps: int = 200,
    record_step_trace: bool = False,
    compare_trace: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Run intact 0..199 trajectory through `_run_diffusion_step` (covers new step path for Base & TFG_Zero!)."""
    _require(mode in ("base", "tfg_zero", "tfg"), f"Invalid mode: {mode}")
    noise = tape["schedule"]
    device = noise.device
    v_noise = noise.tolist()
    guide_set = set(int(s) for s in guide_steps)
    n_restraints = len(potential.restraints) if potential is not None else 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    x = (tape["eps0"] * noise[0]).clone().to(torch.float32)
    step_trace: List[torch.Tensor] = []
    max_diff = 0.0
    max_at = -1
    extra_fwds = 0
    for i in range(n_steps):
        sr = _run_diffusion_step(
            i, x, predict_fn, tape, v_noise, potential,
            mode=mode, guide_set=guide_set,
            vjp_budget=vjp_budget, rms_floor=rms_floor, atom_cap_mult=atom_cap_mult,
            record_tail_diag=False, n_restraints=n_restraints,
        )
        x = sr["x_next"]
        extra_fwds += sr["extra_fwds"]
        if record_step_trace:
            step_trace.append(x.detach().cpu().clone())
        if compare_trace is not None:
            d_i = float((x.detach().cpu() - compare_trace[i]).abs().max().item())
            if not math.isfinite(d_i):
                raise FloatingPointError(f"Nonfinite parity at step {i}")
            if d_i > max_diff:
                max_diff = d_i
                max_at = i
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    out: Dict[str, Any] = {
        "x_final": x.detach().cpu().clone(),
        "extra_forward_calls": int(extra_fwds),
        "wall_s": float(wall_s),
    }
    if record_step_trace:
        out["step_trace"] = step_trace
    if compare_trace is not None:
        out["max_step_parity_diff_all_200"] = max_diff
        out["max_step_parity_at_step"] = max_at
    return out


@torch.no_grad()
def run_forked_stage1c_tailwindow(
    predict_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tape: Dict[str, torch.Tensor],
    potential: Any,
    *,
    prefix_guide_steps: Sequence[int] = W_EARLY,
    tail_guide_steps: Sequence[int] = W_TAIL,
    fork_after_step: int = 120,
    vjp_budget: float = VJP_BUDGET,
    rms_floor: float = STAGE1C_RMS_FLOOR,
    atom_cap_mult: float = VJP_ATOM_CAP_MULT,
    n_steps: int = 200,
) -> Dict[str, Any]:
    """Run shared `0..fork_after_step` prefix ONCE under `@torch.no_grad()`, then fork Orig & Ext."""
    _require(0 <= fork_after_step < n_steps - 1, f"Bad fork_after_step={fork_after_step}")
    noise = tape["schedule"]
    device = noise.device
    v_noise = noise.tolist()
    n_restraints = len(potential.restraints)

    prefix_set = set(int(s) for s in prefix_guide_steps)
    tail_set = set(int(s) for s in tail_guide_steps)
    _require(all(s <= fork_after_step for s in prefix_set), "prefix_guide_steps must be <= fork_after_step")
    _require(all(s > fork_after_step for s in tail_set), "tail_guide_steps must be > fork_after_step")

    # 1) Shared prefix 0..fork_after_step
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_pre = time.perf_counter()
    x = (tape["eps0"] * noise[0]).clone().to(torch.float32)
    prefix_vjp_logs: List[Dict[str, Any]] = []
    prefix_extra_fwds = 0
    for i in range(fork_after_step + 1):
        sr = _run_diffusion_step(
            i, x, predict_fn, tape, v_noise, potential,
            mode="tfg", guide_set=prefix_set,
            vjp_budget=vjp_budget, rms_floor=rms_floor, atom_cap_mult=atom_cap_mult,
            record_tail_diag=False, n_restraints=n_restraints,
        )
        x = sr["x_next"]
        prefix_extra_fwds += sr["extra_fwds"]
        if sr["vjp_log"] is not None:
            prefix_vjp_logs.append(sr["vjp_log"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefix_wall_s = time.perf_counter() - t0_pre
    x_fork = x.detach().clone()

    # 2) Branch A: Orig_90_120_Replay (unguided fork_after_step+1 .. n_steps-1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_orig = time.perf_counter()
    x_o = x_fork.clone()
    orig_tail_logs: List[Dict[str, Any]] = []
    orig_step121_x: Optional[torch.Tensor] = None
    orig_step122_pre_x: Optional[torch.Tensor] = None
    orig_step122_pre_b: Optional[torch.Tensor] = None
    orig_tail_extra_fwds = 0
    for i in range(fork_after_step + 1, n_steps):
        need_pre = (i == fork_after_step + 2)
        sr = _run_diffusion_step(
            i, x_o, predict_fn, tape, v_noise, potential,
            mode="base", guide_set=set(),
            vjp_budget=vjp_budget, rms_floor=rms_floor, atom_cap_mult=atom_cap_mult,
            record_tail_diag=True, n_restraints=n_restraints,
            return_pre_tensors=need_pre,
        )
        x_o = sr["x_next"]
        orig_tail_extra_fwds += sr["extra_fwds"]
        orig_tail_logs.append(sr["tail_diag"])
        if i == fork_after_step + 1:
            orig_step121_x = x_o.detach().clone()
        elif need_pre:
            orig_step122_pre_x = sr["pre_x_noisy"]
            orig_step122_pre_b = sr["pre_b"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    orig_tail_wall_s = time.perf_counter() - t0_orig
    _require(orig_tail_extra_fwds == 0, f"Orig tail replay must use 0 extra fwds, got {orig_tail_extra_fwds}")

    # 3) Branch B: Ext_90_160_Tail (guided on tail_guide_steps during fork_after_step+1 .. n_steps-1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_ext = time.perf_counter()
    x_e = x_fork.clone()
    ext_tail_logs: List[Dict[str, Any]] = []
    ext_tail_vjp_logs: List[Dict[str, Any]] = []
    ext_tail_extra_fwds = 0
    step121_exact_equal = False
    step121_max_diff = float("nan")
    step122_pre_x_exact_equal = False
    step122_pre_x_max_diff = float("nan")
    step122_pre_b_exact_equal = False
    step122_pre_b_max_diff = float("nan")

    for i in range(fork_after_step + 1, n_steps):
        need_pre = (i == fork_after_step + 2)
        sr = _run_diffusion_step(
            i, x_e, predict_fn, tape, v_noise, potential,
            mode="tfg", guide_set=tail_set,
            vjp_budget=vjp_budget, rms_floor=rms_floor, atom_cap_mult=atom_cap_mult,
            record_tail_diag=True, n_restraints=n_restraints,
            return_pre_tensors=need_pre,
        )
        x_e = sr["x_next"]
        ext_tail_extra_fwds += sr["extra_fwds"]
        ext_tail_logs.append(sr["tail_diag"])
        if sr["vjp_log"] is not None:
            ext_tail_vjp_logs.append(sr["vjp_log"])
        if i == fork_after_step + 1:
            _require(orig_step121_x is not None, "Missing orig_step121_x")
            step121_max_diff = float((x_e - orig_step121_x).abs().max().item())
            step121_exact_equal = bool(torch.equal(x_e, orig_step121_x))
            _require(step121_exact_equal, f"Fork parity failed at step {i}: max_diff={step121_max_diff}")
        elif need_pre:
            _require(orig_step122_pre_x is not None and orig_step122_pre_b is not None, "Missing orig_step122 pre tensors")
            step122_pre_x_max_diff = float((sr["pre_x_noisy"] - orig_step122_pre_x).abs().max().item())
            step122_pre_x_exact_equal = bool(torch.equal(sr["pre_x_noisy"], orig_step122_pre_x))
            step122_pre_b_max_diff = float((sr["pre_b"] - orig_step122_pre_b).abs().max().item())
            step122_pre_b_exact_equal = bool(torch.equal(sr["pre_b"], orig_step122_pre_b))
            _require(step122_pre_x_exact_equal and step122_pre_b_exact_equal,
                     f"Step {i} pre-update fork parity failed: x={step122_pre_x_max_diff} b={step122_pre_b_max_diff}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    ext_tail_wall_s = time.perf_counter() - t0_ext

    orig_x_final = x_o.detach().cpu().clone()
    ext_x_final = x_e.detach().cpu().clone()
    return {
        "prefix_wall_s": float(prefix_wall_s),
        "prefix_extra_fwds": int(prefix_extra_fwds),
        "prefix_vjp_logs": prefix_vjp_logs,
        "combined_shared_wall_s": float(prefix_wall_s + orig_tail_wall_s + ext_tail_wall_s),
        "fork_parity": {
            "fork_after_step": int(fork_after_step),
            "step121_exact_equal": step121_exact_equal,
            "step121_max_diff": step121_max_diff,
            "step122_pre_x_exact_equal": step122_pre_x_exact_equal,
            "step122_pre_x_max_diff": step122_pre_x_max_diff,
            "step122_pre_b_exact_equal": step122_pre_b_exact_equal,
            "step122_pre_b_max_diff": step122_pre_b_max_diff,
        },
        "orig": {
            "x_final": orig_x_final,
            "finite_per_sample": [bool(torch.isfinite(orig_x_final[si]).all().item()) for si in range(orig_x_final.shape[0])],
            "tail_wall_s": float(orig_tail_wall_s),
            "total_equiv_wall_s_incl_shared_prefix": float(prefix_wall_s + orig_tail_wall_s),
            "tail_extra_forward_calls": int(orig_tail_extra_fwds),
            "total_extra_forward_calls_incl_prefix": int(prefix_extra_fwds + orig_tail_extra_fwds),
            "tail_step_logs_121_199": orig_tail_logs,
        },
        "ext": {
            "x_final": ext_x_final,
            "finite_per_sample": [bool(torch.isfinite(ext_x_final[si]).all().item()) for si in range(ext_x_final.shape[0])],
            "n_nonfinite": sum(not bool(torch.isfinite(ext_x_final[si]).all().item()) for si in range(ext_x_final.shape[0])),
            "tail_wall_s": float(ext_tail_wall_s),
            "total_equiv_wall_s_incl_shared_prefix": float(prefix_wall_s + ext_tail_wall_s),
            "tail_extra_forward_calls": int(ext_tail_extra_fwds),
            "total_extra_forward_calls_incl_prefix": int(prefix_extra_fwds + ext_tail_extra_fwds),
            "tail_vjp_logs_122_160": ext_tail_vjp_logs,
            "tail_step_logs_121_199": ext_tail_logs,
        },
    }


def compute_blind_pairset_diffs(
    base_raw_5: torch.Tensor,
    orig_raw_5: torch.Tensor,
    orig_rel_5: torch.Tensor,
    ext_raw_5: torch.Tensor,
    ext_rel_5: torch.Tensor,
    is_p_np: np.ndarray,
    is_r_np: np.ndarray,
    asym_a_np: np.ndarray,
    res_a_np: np.ndarray,
    atom_names: List[str],
    cutoff_A: float = 1.5,
) -> List[Dict[str, Any]]:
    """Compute exact blind-safe same-atom-pair `<1.5 A` added/removed counts across Base/Orig/Ext (raw & RelV2)."""
    def _pset(t: torch.Tensor) -> Optional[set]:
        arr = t.numpy()
        if not np.isfinite(arr).all():
            return None
        return same_type_nonlocal_pair_set(arr, is_p_np, is_r_np, asym_a_np, res_a_np, atom_names, cutoff_A)

    def _diff(sa: Optional[set], sb: Optional[set]) -> Dict[str, Optional[int]]:
        if sa is None or sb is None:
            return {"added": None, "removed": None}
        return {"added": len(sa - sb), "removed": len(sb - sa)}

    out: List[Dict[str, Any]] = []
    for si in range(5):
        sb = _pset(base_raw_5[si])
        sor = _pset(orig_raw_5[si])
        sol = _pset(orig_rel_5[si])
        ser = _pset(ext_raw_5[si])
        sel = _pset(ext_rel_5[si])
        out.append({
            "si": si,
            "total_lt15": {
                "base_raw": (None if sb is None else len(sb)),
                "orig_raw": (None if sor is None else len(sor)),
                "orig_rel": (None if sol is None else len(sol)),
                "ext_raw": (None if ser is None else len(ser)),
                "ext_rel": (None if sel is None else len(sel)),
            },
            "ext_raw_vs_orig_raw": _diff(ser, sor),
            "ext_rel_vs_orig_rel": _diff(sel, sol),
            "ext_raw_vs_base_raw": _diff(ser, sb),
            "ext_rel_vs_base_raw": _diff(sel, sb),
            "ext_rel_vs_ext_raw": _diff(sel, ser),
            "orig_rel_vs_base_raw": _diff(sol, sb),
        })
    return out


def run_cpu_smoke_test(smoke_out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Zero-GPU comprehensive regression test as `nobody` (UID 65534), including grad-context & 5 prefix tamper tests."""
    _reject_optimized_mode()
    device = torch.device("cpu")
    torch.manual_seed(20261229)

    acl_blocked = None
    if os.getuid() == 65534:
        acl_blocked = {
            p.name: (not os.access(str(p), os.R_OK)) and (not os.access(str(p), os.X_OK))
            for p in SEALED_DIRS_MUST_BLOCK
        }
        _require(all(acl_blocked.values()), f"ACL leak: {acl_blocked}")

    dep_paths = {
        "stage1_runner_sha256": C2B / "run_phase5_card2b_stage1.py",
        "stage1b_runner_sha256": C2B / "run_phase5_card2b_stage1b_diag.py",
        "ops_sha256": C2B / "sparse_dist_ops.py",
        "local_em_ops_sha256": C2A / "local_em_ops.py",
        "public_summary_sha256": C2B / "stage1_public_packet_summary.json",
        "stage1_blind_lock_sha256": C2B / "stage1_run_locked" / "stage1_blind_lock.json",
        "stage1_eval_report_sha256": C2B / "stage1_run_locked" / "stage1_eval_report.json",
        "stage1b_blind_lock_sha256": C2B / "stage1b_diag_f003_locked" / "stage1b_diag_blind_lock.json",
        "stage1b_eval_report_sha256": C2B / "stage1b_diag_f003_locked" / "stage1b_eval_report.json",
        "prelock_stage1c_v1_sha256": C2B / "PHASE5_CARD2B_STAGE1C_TAILWINDOW_PRELOCK_v1.md",
    }
    for k, fp in dep_paths.items():
        _require(fp.exists() and sha256_file(fp) == EXPECTED_SHAS[k], f"Dependency SHA mismatch: {k} ({fp})")

    sched = build_protenix_noise_schedule(200, device=device)
    t5 = build_chunk5_noise_tape(sched, 5, 24, 99902, device, use_stock_tape=True)

    ent_tok = np.array([0] * 16 + [1] * 8)
    res_tok = np.array(list(range(1, 9)) * 2 + list(range(1, 9)))
    a2t = np.arange(24)
    atom_names = ["CA"] * 16 + ["C1'"] * 8
    fake_pkt = {
        "opaque_id": "pkt_smoke_1c_v2", "denom_k": 5.0,
        "restraints": [
            {"entity_a": 0, "res_a": 2, "atom_a": "CA", "entity_b": 1, "res_b": 3, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 5, "atom_a": "CA", "entity_b": 1, "res_b": 6, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
        ],
    }
    pot = resolve_opaque_packet_to_potential(fake_pkt, ent_tok, res_tok, a2t, atom_names, {0: 2, 1: 1})
    target_far = torch.zeros((1, 24, 3), dtype=torch.float32)
    target_far[0, :8, 0] = -25.0; target_far[0, 8:16, 0] = 25.0; target_far[0, 16:, 1] = 35.0
    target_far += torch.linspace(-2.0, 2.0, 24).view(1, 24, 1)

    # Track torch.is_grad_enabled() on EVERY call to verify 315 False / 36 True on forked run!
    grad_flags: List[bool] = []

    def synth_predict(x_in: torch.Tensor, lvl: torch.Tensor) -> torch.Tensor:
        grad_flags.append(bool(torch.is_grad_enabled()))
        w = (lvl / (lvl + 16.0)).view(-1, 1, 1)
        return (1.0 - 0.15 * w) * x_in + (0.15 * w) * target_far

    # 1) Full 200-step Base & TFG_Zero parity under W_EXT (36 steps) USING NEW `_run_diffusion_step`!
    grad_flags.clear()
    r_base = run_intact_via_step(synth_predict, t5, None, mode="base", n_steps=200, record_step_trace=True)
    _require(len(grad_flags) == 200 and not any(grad_flags), f"Base must be 200/200 no_grad, got True={sum(grad_flags)}")

    grad_flags.clear()
    r_zero_ext = run_intact_via_step(
        synth_predict, t5, pot, mode="tfg_zero", guide_steps=W_EXT, rms_floor=STAGE1C_RMS_FLOOR, n_steps=200, compare_trace=r_base["step_trace"]
    )
    _require(r_zero_ext["max_step_parity_diff_all_200"] == 0.0,
             f"W_EXT TFG_Zero parity non-zero: {r_zero_ext['max_step_parity_diff_all_200']}")
    _require(sum(grad_flags) == 36 and len(grad_flags) - sum(grad_flags) == 200,
             f"TFG_Zero grad counts mismatch: total={len(grad_flags)} true={sum(grad_flags)}")

    # 2) Intact Stage-1b reference vs Forked Stage-1c + Grad-context check (315 False / 36 True!)
    r_s1b_ref = run_intact_0_to_199_sparse_vjp_diag(
        synth_predict, t5, pot, mode="tfg", guide_steps=W_EARLY, rms_floor=STAGE1C_RMS_FLOOR, n_steps=200
    )
    r_ext_intact = run_intact_0_to_199_sparse_vjp_diag(
        synth_predict, t5, pot, mode="tfg", guide_steps=W_EXT, rms_floor=STAGE1C_RMS_FLOOR, n_steps=200
    )
    grad_flags.clear()
    r_fork = run_forked_stage1c_tailwindow(
        synth_predict, t5, pot, prefix_guide_steps=W_EARLY, tail_guide_steps=W_TAIL, fork_after_step=120, rms_floor=STAGE1C_RMS_FLOOR, n_steps=200
    )
    n_grad_true = sum(grad_flags)
    n_grad_false = len(grad_flags) - n_grad_true
    _require(len(grad_flags) == 351 and n_grad_false == 315 and n_grad_true == 36,
             f"Forked grad-context mismatch: total={len(grad_flags)} false={n_grad_false} true={n_grad_true} (expected 351 / 315 / 36)")

    _require(torch.equal(r_fork["orig"]["x_final"], r_s1b_ref["x_final"]),
             "Forked Orig_90_120_Replay NOT torch.equal to standalone intact Stage-1b!")
    _require(torch.equal(r_fork["ext"]["x_final"], r_ext_intact["x_final"]),
             "Forked Ext_90_160_Tail NOT torch.equal to standalone intact W_EXT!")

    # 3) Strict recursive prefix comparator + ALL FIVE Codex #1 §85 negative tamper tests!
    #    (Synthetic K=2 packet has 1,760 non-timing leaves; real K=5 Stage-1b lock has 2,240/pkt = 35,840 total!)
    prefix_cmp = compare_prefix_strict(r_fork["prefix_vjp_logs"], r_s1b_ref["vjp_logs"])
    _require(prefix_cmp["max_comparable_field_diff"] == 0.0 and prefix_cmp["non_timer_leaves"] == 1760,
             f"Unexpected strict prefix cmp stats: {prefix_cmp}")

    # Also verify compare_prefix_strict schema & leaf count (35,840) directly on real frozen Stage-1b lock `53320ce1`!
    s1b_real = json.loads((C2B / "stage1b_diag_f003_locked" / "stage1b_diag_blind_lock.json").read_text())
    real_leaves_tot = 0
    for pdb_r in STAGE1C_TARGETS:
        for st_r in ("u", "v"):
            for oid_r, pw_r in s1b_real["targets"][pdb_r]["sets"][st_r]["packets"].items():
                logs_r = pw_r["W_early_f003"]["vjp_logs"]
                with_gamma = [dict(row, gamma=0.8) for row in logs_r]
                c_r = compare_prefix_strict(with_gamma, logs_r)
                _require(c_r["non_timer_leaves"] == 2240 and c_r["max_comparable_field_diff"] == 0.0,
                         f"Real lock leaf mismatch on {pdb_r} {st_r} {oid_r}: {c_r}")
                real_leaves_tot += c_r["non_timer_leaves"]
    _require(real_leaves_tot == 35840, f"Expected 35,840 real non-timing leaves, got {real_leaves_tot}")

    tamper_results: Dict[str, bool] = {}
    for t_name, mutator in [
        ("pre_grad_loss", lambda p: p[0]["pre_grad_loss_per_sample"].__setitem__(0, p[0]["pre_grad_loss_per_sample"][0] + 1.0)),
        ("trunc_g_rms", lambda p: p[0]["g_rms"].pop()),
        ("nan_applied_dx", lambda p: p[0]["applied_dx_rms"].__setitem__(0, float("nan"))),
        ("mod_n_fallback", lambda p: p[0].__setitem__("n_fallback", 1)),
        ("mod_t_hat", lambda p: p[0].__setitem__("t_hat", p[0]["t_hat"] + 0.5)),
    ]:
        bad = copy.deepcopy(r_fork["prefix_vjp_logs"])
        mutator(bad)
        caught = False
        try:
            compare_prefix_strict(bad, r_s1b_ref["vjp_logs"])
        except ValueError:
            caught = True
        _require(caught, f"compare_prefix_strict failed to reject tamper: {t_name}")
        tamper_results[t_name] = True

    # Verify step 159 (gamma=0.8) -> step 160 (gamma=0.0) & step 199 L_x_next == final raw loss!
    st159 = r_fork["ext"]["tail_step_logs_121_199"][159 - 121]
    st160 = r_fork["ext"]["tail_step_logs_121_199"][160 - 121]
    st199 = r_fork["ext"]["tail_step_logs_121_199"][199 - 121]
    _require(st159["step"] == 159 and st159["gamma"] == 0.8 and st159["is_guided_step"] is False, f"Bad step 159: {st159}")
    _require(st160["step"] == 160 and st160["gamma"] == 0.0 and st160["is_guided_step"] is True, f"Bad step 160: {st160}")
    ext_final_l = [float(pot.evaluate(r_fork["ext"]["x_final"][si])["loss_per_sample"].item()) for si in range(5)]
    _require(all(abs(a - b) <= 1e-6 for a, b in zip(st199["L_x_next"], ext_final_l)),
             f"Step 199 L_x_next != final raw loss: {st199['L_x_next']} vs {ext_final_l}")

    l_orig_m = float(pot.evaluate(r_fork["orig"]["x_final"])["loss_per_sample"].mean().item())
    l_ext_m = float(pot.evaluate(r_fork["ext"]["x_final"])["loss_per_sample"].mean().item())
    _require(l_ext_m < l_orig_m, f"Expected Ext loss < Orig loss, got ext={l_ext_m} orig={l_orig_m}")

    # 4) Mixed-batch exception / anomaly regression + explicit grad-mode check on b (False), y (True), bp (False)!
    x_mix = torch.zeros((5, 24, 3), dtype=torch.float32)
    x_mix[0] = torch.linspace(-1.0, 1.0, 24).view(24, 1).expand(24, 3)
    for si in (1, 2, 3, 4):
        x_mix[si] = target_far[0].clone()
    t5_mix = build_chunk5_noise_tape(sched, 5, 24, 99903, device, use_stock_tape=True)
    t5_mix["rotation"][122] = torch.eye(3).unsqueeze(0).expand(5, 3, 3)
    t5_mix["translation"][122] = torch.zeros((5, 1, 3))
    t5_mix["eps"][122] = torch.zeros((5, 24, 3))

    mix_grad_seq: List[bool] = []

    def anomaly_predict(x_in: torch.Tensor, lvl: torch.Tensor) -> torch.Tensor:
        mix_grad_seq.append(bool(torch.is_grad_enabled()))
        c = len(mix_grad_seq)
        out = x_in.clone()
        if c == 1:
            return out
        if c == 2:
            out = out + torch.tensor([0.0, 1e-3, 0.0, 0.0, 0.0]).view(5, 1, 1)
            def _inject_nan_grad(g):
                g2 = g.clone()
                g2[3, 0, 0] = float("nan")
                return g2
            out.register_hook(_inject_nan_grad)
            return out
        out[2, 0, 0] = float("nan")
        return out

    sr_mix = _run_diffusion_step(
        122, x_mix, anomaly_predict, t5_mix, sched.tolist(), pot,
        mode="tfg", guide_set={122},
        vjp_budget=VJP_BUDGET, rms_floor=STAGE1C_RMS_FLOOR, atom_cap_mult=VJP_ATOM_CAP_MULT,
        record_tail_diag=True, n_restraints=len(pot.restraints),
    )
    _require(mix_grad_seq == [False, True, False], f"Expected [False, True, False] for (b, y, bp), got {mix_grad_seq}")
    vl = sr_mix["vjp_log"]
    td = sr_mix["tail_diag"]
    _require(vl["updated_mask"] == [False, True, False, True, True], f"Bad mixed updated_mask: {vl['updated_mask']}")
    _require(vl["fallback_mask"] == [False, False, True, False, False], f"Bad mixed fallback_mask: {vl['fallback_mask']}")
    _require(vl["n_fallback"] == 1 and vl["n_nonfinite_after_fallback"] == 0, f"Bad fallback counts: {vl}")
    _require(vl["pre_nan_to_num_nonfinite_grad_count"] >= 1, f"Failed to count bad grad: {vl['pre_nan_to_num_nonfinite_grad_count']}")
    _require(vl["max_abs_y_minus_b"] > 5e-4, f"Failed to detect y-b diff: {vl['max_abs_y_minus_b']}")
    _require(vl["applied_dx_rms"][0] == 0.0 and vl["applied_dx_rms"][2] == 0.0, f"Unmodified/fallback dx != 0: {vl['applied_dx_rms']}")
    _require(td["L_b_adopted"][2] == td["L_b_pre"][2], "Fallback sample must retain L(b) in L_b_adopted!")
    _require(td["L_b_adopted"][1] < td["L_b_pre"][1], "Updated valid sample s=1 must improve L_b_adopted < L_b_pre!")

    # 5) Blind same-atom-pair `<1.5 A` set-diff unit test
    is_p = np.array([True] * 16 + [False] * 8)
    is_r = ~is_p
    asym_a = np.array([0] * 8 + [1] * 8 + [2] * 8)
    res_a = res_tok.copy()
    x_clean = torch.arange(24 * 3, dtype=torch.float32).view(24, 3) * 2.0
    x_p1 = x_clean.clone(); x_p1[0] = x_p1[5] + 0.5
    x_p2 = x_clean.clone(); x_p2[1] = x_p2[6] + 0.5
    pdiffs = compute_blind_pairset_diffs(
        x_clean.unsqueeze(0).expand(5, -1, -1),
        x_p1.unsqueeze(0).expand(5, -1, -1),
        x_p1.unsqueeze(0).expand(5, -1, -1),
        x_p2.unsqueeze(0).expand(5, -1, -1),
        x_p2.unsqueeze(0).expand(5, -1, -1),
        is_p, is_r, asym_a, res_a, atom_names,
    )
    _require(pdiffs[0]["ext_raw_vs_orig_raw"] == {"added": 1, "removed": 1}, f"Bad pair diff: {pdiffs[0]}")

    # 6) `-O` optimization mode rejection
    r_opt = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--cpu_smoke_test"], capture_output=True, text=True)
    _require(r_opt.returncode != 0 and "optimization" in (r_opt.stderr + r_opt.stdout).lower(),
             f"Failed to reject python -O: rc={r_opt.returncode}")

    oids_map = extract_stage1b_oids_from_stage1_report(C2B / "stage1_run_locked" / "stage1_eval_report.json")
    summary = {
        "uid": os.getuid(),
        "acl_all_3_sealed_dirs_blocked": acl_blocked,
        "all_10_dep_shas_verified": True,
        "w_ext_tfg_zero_via_new_step_max_parity_all_200": r_zero_ext["max_step_parity_diff_all_200"],
        "fork_grad_context_counts": {"total_calls": len(grad_flags), "no_grad_false": n_grad_false, "vjp_grad_true": n_grad_true},
        "fork_orig_vs_intact_stage1b_torch_equal": True,
        "fork_ext_vs_intact_w_ext_torch_equal": True,
        "fork_step121_and_122_pre_parity": r_fork["fork_parity"],
        "strict_prefix_cmp": prefix_cmp,
        "real_stage1b_lock_strict_leaves_checked": real_leaves_tot,
        "strict_prefix_5_tampers_rejected": tamper_results,
        "tail_step_logs_count": [len(r_fork["orig"]["tail_step_logs_121_199"]), len(r_fork["ext"]["tail_step_logs_121_199"])],
        "extra_fwds_prefix_origtail_exttail": [r_fork["prefix_extra_fwds"], r_fork["orig"]["tail_extra_forward_calls"], r_fork["ext"]["tail_extra_forward_calls"]],
        "synth_final_loss_orig_vs_ext": [round(l_orig_m, 4), round(l_ext_m, 4)],
        "mixed_batch_anomaly_test": {
            "b_y_bp_grad_enabled_seq": mix_grad_seq,
            "updated_mask": vl["updated_mask"],
            "fallback_mask": vl["fallback_mask"],
            "pre_nan_to_num_nonfinite_grad_count": vl["pre_nan_to_num_nonfinite_grad_count"],
            "max_abs_y_minus_b": round(vl["max_abs_y_minus_b"], 6),
            "passed": True,
        },
        "blind_pairset_diff_unit_test": "PASS",
        "python_dash_O_rejected": {"rc": r_opt.returncode, "passed": True},
        "selected_4_opaque_ids_per_target": oids_map,
        "ALL_PASS": True,
    }
    if smoke_out_path is not None:
        smoke_out_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #2B Stage-1c Tail-Window Extension Runner v2")
    ap.add_argument("--cpu_smoke_test", action="store_true")
    ap.add_argument("--smoke_out", type=Path, default=None)
    ap.add_argument("--out_dir", default=str(C2B / "stage1c_tail_w160_locked"))
    args = ap.parse_args()

    if args.cpu_smoke_test:
        res = run_cpu_smoke_test(args.smoke_out)
        print(json.dumps(res, indent=2))
        return

    _require(os.getuid() == 65534, f"Must run as nobody (UID 65534), got uid={os.getuid()}")
    for sd in SEALED_DIRS_MUST_BLOCK:
        _require((not os.access(str(sd), os.R_OK)) and (not os.access(str(sd), os.X_OK)), f"ACL violation: {sd}")

    out_dir = Path(args.out_dir)
    fl_p = out_dir / "stage1c_tail_blind_lock.json"
    _require(not fl_p.exists() and not fl_p.is_symlink(), f"Refusing to overwrite existing lock: {fl_p}")

    for k, fp in [
        ("stage1_runner_sha256", C2B / "run_phase5_card2b_stage1.py"),
        ("stage1b_runner_sha256", C2B / "run_phase5_card2b_stage1b_diag.py"),
        ("ops_sha256", C2B / "sparse_dist_ops.py"),
        ("local_em_ops_sha256", C2A / "local_em_ops.py"),
        ("public_summary_sha256", C2B / "stage1_public_packet_summary.json"),
        ("stage1_blind_lock_sha256", C2B / "stage1_run_locked" / "stage1_blind_lock.json"),
        ("stage1_eval_report_sha256", C2B / "stage1_run_locked" / "stage1_eval_report.json"),
        ("stage1b_blind_lock_sha256", C2B / "stage1b_diag_f003_locked" / "stage1b_diag_blind_lock.json"),
        ("stage1b_eval_report_sha256", C2B / "stage1b_diag_f003_locked" / "stage1b_eval_report.json"),
        ("prelock_stage1c_v1_sha256", C2B / "PHASE5_CARD2B_STAGE1C_TAILWINDOW_PRELOCK_v1.md"),
    ]:
        _require(fp.exists() and sha256_file(fp) == EXPECTED_SHAS[k], f"Dependency SHA mismatch: {k} ({fp})")

    from local_em_ops import blind_local_clash_relief_v2
    from phase4_regression_tests import select_blind_top1_strict
    from protenix_card2_engine import build_raw_protenix_host, check_vram_guard, lock_fp32_deterministic, run_shared_trunk
    from run_phase5_card1_multifam import featurize_phase5_target

    s1_lock = json.loads((C2B / "stage1_run_locked" / "stage1_blind_lock.json").read_text())
    s1b_lock = json.loads((C2B / "stage1b_diag_f003_locked" / "stage1b_diag_blind_lock.json").read_text())
    pub = json.loads((C2B / "stage1_public_packet_summary.json").read_text())["targets"]
    oids_by_pdb = extract_stage1b_oids_from_stage1_report(C2B / "stage1_run_locked" / "stage1_eval_report.json")

    lock_fp32_deterministic()
    device = torch.device("cuda:0")
    host = build_raw_protenix_host(device=device)
    _require(host.base_sha == EXPECTED_SHAS["base_ckpt_sha256"], f"Base ckpt SHA mismatch: {host.base_sha}")

    m_d0 = json.loads((ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json").read_text())["targets"]
    m_p5 = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())["targets"]
    all_recs = {**m_d0, **m_p5}

    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "schema": "phase5_card2b_stage1c_tail_lock_v2",
        "evidentiary_label": (
            "Exploratory Attempt #2 (Stage-1c): Tail-Window Extension (90..160 even, 36 steps, f=0.003) vs "
            "Step-120 Fork Replay (90..120 even, 16 steps) on Exposed Dev Targets (9N9C, 8CBO). Non-Equal-Cost Total Effect."
        ),
        "runner_sha256": sha256_file(Path(__file__)),
        **EXPECTED_SHAS,
        "W_EARLY": list(W_EARLY),
        "W_TAIL": list(W_TAIL),
        "W_EXT": list(W_EXT),
        "fork_after_step": 120,
        "vjp_budget": VJP_BUDGET,
        "vjp_rms_floor": STAGE1C_RMS_FLOOR,
        "vjp_atom_cap_mult": VJP_ATOM_CAP_MULT,
        "huber_delta_A": HUBER_DELTA_A,
        "nominal_rms_budget_sum_A": {"orig_90_120_16steps": 109.7815, "tail_122_160_20steps": 17.7236, "ext_90_160_36steps": 127.5051},
    }

    target_locks: Dict[str, Any] = {}
    for pdb in STAGE1C_TARGETS:
        t_dir = out_dir / pdb
        tl_p = t_dir / f"{pdb}_stage1c_lock.json"
        _require(not tl_p.exists() and not tl_p.is_symlink(), f"Refusing to overwrite target lock: {tl_p}")
        t0_pdb = time.perf_counter()
        t_sid = TARGET_SEED_ID[pdb]
        rec = all_recs[pdb]
        bp_p = C2B / "blind_packets" / f"{pdb}_blind_packets.json"
        _require(sha256_file(bp_p) == pub[pdb]["blind_packets_sha256"], f"{pdb}: blind packet SHA mismatch!")
        blind_pkts = json.loads(bp_p.read_text())["packets"]
        sel_oids = oids_by_pdb[pdb]
        _require(sel_oids == s1b_lock["targets"][pdb]["selected_opaque_ids"], f"{pdb}: oids mismatch vs Stage-1b")

        feat, atom_array, feat_info = featurize_phase5_target(rec, rna_msa_mode=None)
        _require(feat_info["unified_feature_sha256"] == s1_lock["targets"][pdb]["unified_feature_sha256"],
                 f"{pdb}: feature SHA diverged from Stage-1!")
        torch.cuda.reset_peak_memory_stats(device)
        trunk_key = f"c2b_s1_{pdb}_off"
        msa_seed_tag = "s=20261228"
        ctx = run_shared_trunk(host, feat, trunk_key, msa_seed_tag=msa_seed_tag)
        _require(getattr(ctx, "msa_tape_sha", None) == s1b_lock["targets"][pdb]["msa_tape_sha"],
                 f"{pdb}: msa_tape_sha diverged from Stage-1b!")
        vram_trunk = check_vram_guard()
        n_atoms = int(ctx.n_atoms)
        ent_tok = feat["entity_id"].cpu().numpy()
        res_tok = feat["residue_index"].cpu().numpy()
        asym_tok = feat["asym_id"].cpu().numpy()
        a2t = feat["atom_to_token_idx"].cpu().numpy()
        asym_a_np = asym_tok[a2t]
        res_a_np = res_tok[a2t]
        atom_names = [str(x) for x in atom_array.atom_name.tolist()]
        copy_counts = {i: int(s["count"]) for i, s in enumerate(rec["sequences"])}
        is_p_np = atom_array.is_protein.astype(bool)
        is_r_np = atom_array.is_rna.astype(bool)

        t_dir.mkdir(parents=True, exist_ok=True)
        topo_p = t_dir / f"{pdb}_topology.pt"
        _require(not topo_p.exists() and not topo_p.is_symlink(), f"Refusing to overwrite {topo_p}")
        torch.save(
            {
                "atom_to_token_idx": feat["atom_to_token_idx"].cpu(),
                "asym_id": feat["asym_id"].cpu(),
                "entity_id": feat["entity_id"].cpu(),
                "residue_index": feat["residue_index"].cpu(),
                "restype": feat["restype"].cpu(),
                "elec_weights": ctx.elec_weights.detach().cpu(),
                "is_prot_atom": torch.tensor(is_p_np, dtype=torch.bool),
                "is_rna_atom": torch.tensor(is_r_np, dtype=torch.bool),
                "atom_names": atom_names,
                "res_names": [str(x) for x in atom_array.res_name.tolist()],
                "chain_ids": [str(x) for x in atom_array.chain_id.tolist()],
                "elements": [str(x) for x in atom_array.element.tolist()],
            },
            topo_p,
        )
        _require(sha256_file(topo_p) == s1b_lock["targets"][pdb]["topology_sha256"],
                 f"{pdb}: topology SHA diverged from Stage-1/1b!")

        def _score_and_relax(x_raw_cpu: torch.Tensor):
            ts = time.perf_counter()
            n_b = x_raw_cpu.shape[0]
            fin_in = [bool(torch.isfinite(x_raw_cpu[bi]).all().item()) for bi in range(n_b)]
            r_scores: List[Optional[float]] = [None] * n_b
            valid_idx = [bi for bi, f in enumerate(fin_in) if f]
            if valid_idx:
                conf_sub = ctx.native_rank(x_raw_cpu[valid_idx])
                for loc_i, orig_i in enumerate(valid_idx):
                    sv = float(conf_sub[loc_i]["ranking_score"])
                    r_scores[orig_i] = sv if math.isfinite(sv) else None
            cands = [{"s": (r_scores[bi] if r_scores[bi] is not None else -float("inf")), "feasible": (fin_in[bi] and r_scores[bi] is not None)} for bi in range(n_b)]
            t1_nat = int(select_blind_top1_strict(cands, key="s")[0]) if any(c["feasible"] for c in cands) else None
            rel_list, fin_out = [], []
            for bi in range(n_b):
                if not fin_in[bi]:
                    rel_list.append(x_raw_cpu[bi].clone())
                    fin_out.append(False)
                    continue
                xr_np, _ = blind_local_clash_relief_v2(x_raw_cpu[bi].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=atom_names)
                xr_t = torch.from_numpy(xr_np).float()
                rel_list.append(xr_t)
                fin_out.append(bool(torch.isfinite(xr_t).all().item()))
            torch.cuda.synchronize()
            return torch.stack(rel_list, dim=0), r_scores, t1_nat, fin_out, time.perf_counter() - ts

        t_rec: Dict[str, Any] = {
            "pdb": pdb, "target_seed_id": t_sid, "selected_opaque_ids": sel_oids,
            "trunk_target_key": trunk_key, "msa_seed_tag": msa_seed_tag,
            "msa_tape_sha": getattr(ctx, "msa_tape_sha", None),
            "blind_packets_sha256": sha256_file(bp_p), "topology_sha256": sha256_file(topo_p),
            "unified_feature_sha256": feat_info["unified_feature_sha256"],
            "n_tokens": int(feat_info["n_tokens"]), "n_atoms": n_atoms,
            "trunk_s": float(ctx.trunk_s), "vram_trunk": vram_trunk, "sets": {},
        }

        for s_tag, s_off in (("u", 1), ("v", 2)):
            pt_p = t_dir / f"{pdb}_{s_tag}_ext160_coords.pt"
            _require(not pt_p.exists() and not pt_p.is_symlink(), f"Refusing to overwrite {pt_p}")

            s1_set_lock = s1_lock["targets"][pdb]["sets"][s_tag]
            s1b_set_lock = s1b_lock["targets"][pdb]["sets"][s_tag]
            s1_pt_p = C2B / "stage1_run_locked" / pdb / f"{pdb}_{s_tag}_coords.pt"
            s1b_pt_p = C2B / "stage1b_diag_f003_locked" / pdb / f"{pdb}_{s_tag}_f003_coords.pt"
            _require(sha256_file(s1_pt_p) == s1_set_lock["coords_pt_sha256"], f"{pdb} {s_tag}: Stage-1 coords SHA mismatch")
            _require(sha256_file(s1b_pt_p) == s1b_set_lock["coords_pt_sha256"], f"{pdb} {s_tag}: Stage-1b coords SHA mismatch")
            s1_pt = torch.load(s1_pt_p, map_location="cpu", weights_only=True)
            s1b_pt = torch.load(s1b_pt_p, map_location="cpu", weights_only=True)
            s1_base_raw = s1_pt["Base_U_raw"]

            base_seed = 202628000 + t_sid * 1000 + s_off * 100
            tape5 = build_chunk5_noise_tape(ctx.noise_sched, 5, n_atoms, base_seed, device, use_stock_tape=True)
            tape5_sha = sha256_tensor_dict({"eps0": tape5["eps0"], "rotation": tape5["rotation"], "translation": tape5["translation"], "eps": tape5["eps"]})
            _require(tape5_sha == s1_set_lock["tape5_sha256"] == s1b_set_lock["tape5_sha256"], f"{pdb} {s_tag}: tape5 SHA mismatch")

            # 1) Exact Base_U reproduction + 200-step W_EXT TFG_Zero THROUGH NEW `_run_diffusion_step`!
            r_base = run_intact_via_step(ctx.predict, tape5, None, mode="base", record_step_trace=True)
            base_repro_max_diff = float((r_base["x_final"] - s1_base_raw).abs().max().item())
            _require(torch.equal(r_base["x_final"], s1_base_raw), f"{pdb} {s_tag}: Base_U_raw not torch.equal (diff={base_repro_max_diff})")

            first_pot = resolve_opaque_packet_to_potential(blind_pkts[sel_oids[0]], ent_tok, res_tok, a2t, atom_names, copy_counts)
            r_zero_ext = run_intact_via_step(
                ctx.predict, tape5, first_pot, mode="tfg_zero", guide_steps=W_EXT, rms_floor=STAGE1C_RMS_FLOOR, compare_trace=r_base["step_trace"]
            )
            del r_base["step_trace"]
            zp = float(r_zero_ext["max_step_parity_diff_all_200"])
            _require(math.isfinite(zp) and 0.0 <= zp <= 1e-5, f"{pdb} {s_tag}: W_EXT TFG_Zero parity failed: {zp}")

            saved_coords: Dict[str, torch.Tensor] = {"Base_U_raw_repro": r_base["x_final"]}
            pkt_meta: Dict[str, Any] = {}
            for oid in sel_oids:
                pot = resolve_opaque_packet_to_potential(blind_pkts[oid], ent_tok, res_tok, a2t, atom_names, copy_counts)
                n_rest = len(pot.restraints)

                r_fork = run_forked_stage1c_tailwindow(
                    ctx.predict, tape5, pot,
                    prefix_guide_steps=W_EARLY, tail_guide_steps=W_TAIL, fork_after_step=120,
                    rms_floor=STAGE1C_RMS_FLOOR,
                )

                # Strict recursive comparison of ALL 2,240 non-timing leaves vs Stage-1b `53320ce1` + exact Orig raw repro!
                s1b_pm = s1b_set_lock["packets"][oid]["W_early_f003"]
                prefix_cmp = compare_prefix_strict(r_fork["prefix_vjp_logs"], s1b_pm["vjp_logs"])
                s1b_orig_raw = s1b_pt[f"{oid}__W_early_f003_raw"]
                s1b_orig_rel = s1b_pt[f"{oid}__W_early_f003_RelV2"]
                orig_raw_repro_diff = float((r_fork["orig"]["x_final"] - s1b_orig_raw).abs().max().item())
                _require(torch.equal(r_fork["orig"]["x_final"], s1b_orig_raw),
                         f"{pdb} {s_tag} {oid}: Orig_90_120_Replay_raw != Stage-1b raw (max_diff={orig_raw_repro_diff})!")

                # Score & LocalRel v2 on Ext_90_160_Tail_raw
                x_ext_raw = r_fork["ext"]["x_final"]
                x_ext_rel, rsc_ext, top1_ext, fin_ext_rel, post_ext_s = _score_and_relax(x_ext_raw)

                t0_rr = time.perf_counter()
                ext_raw_losses, ext_raw_sats = _eval_loss_and_sat_nograd(x_ext_raw, pot, n_rest)
                ext_rel_losses_opt, ext_rel_sats = _eval_loss_and_sat_nograd(x_ext_rel, pot, n_rest)
                rel_raw_losses = [float("nan") if v is None else float(v) for v in ext_rel_losses_opt]
                tie_sc = [(-float("inf") if s is None else float(s)) for s in rsc_ext]
                rr_idx, rr_losses, rr_inv = select_huber_rerank_idx(rel_raw_losses, tie_sc, finite_mask=fin_ext_rel)
                rerank_ext_s = time.perf_counter() - t0_rr

                pair_diffs = compute_blind_pairset_diffs(
                    s1_base_raw, r_fork["orig"]["x_final"], s1b_orig_rel, x_ext_raw, x_ext_rel,
                    is_p_np, is_r_np, asym_a_np, res_a_np, atom_names, cutoff_A=1.5,
                )

                saved_coords[f"{oid}__Orig_90_120_raw_repro"] = r_fork["orig"]["x_final"]
                saved_coords[f"{oid}__Ext_90_160_raw"] = x_ext_raw
                saved_coords[f"{oid}__Ext_90_160_RelV2"] = x_ext_rel

                pkt_meta[oid] = {
                    "combined_shared_wall_s": r_fork["combined_shared_wall_s"],
                    "prefix_0_120": {
                        "wall_s": r_fork["prefix_wall_s"],
                        "extra_forward_calls": r_fork["prefix_extra_fwds"],
                        "cmp_vs_stage1b_53320ce1": prefix_cmp,
                        "vjp_logs_90_120": r_fork["prefix_vjp_logs"],
                    },
                    "fork_parity": r_fork["fork_parity"],
                    "Orig_90_120_Replay": {
                        "tail_wall_s": r_fork["orig"]["tail_wall_s"],
                        "total_equiv_wall_s_incl_shared_prefix": r_fork["orig"]["total_equiv_wall_s_incl_shared_prefix"],
                        "tail_extra_forward_calls": r_fork["orig"]["tail_extra_forward_calls"],
                        "total_extra_forward_calls_incl_prefix": r_fork["orig"]["total_extra_forward_calls_incl_prefix"],
                        "stage1b_raw_repro_exact_equal": True,
                        "stage1b_raw_repro_max_diff": orig_raw_repro_diff,
                        "tail_step_logs_121_199": r_fork["orig"]["tail_step_logs_121_199"],
                    },
                    "Ext_90_160_Tail": {
                        "tail_wall_s": r_fork["ext"]["tail_wall_s"],
                        "total_equiv_wall_s_incl_shared_prefix": r_fork["ext"]["total_equiv_wall_s_incl_shared_prefix"],
                        "post_s": post_ext_s,
                        "rerank_s": rerank_ext_s,
                        "marginal_equiv_s_incl_shared_prefix": float(r_fork["ext"]["total_equiv_wall_s_incl_shared_prefix"] + post_ext_s + rerank_ext_s),
                        "tail_extra_forward_calls": r_fork["ext"]["tail_extra_forward_calls"],
                        "total_extra_forward_calls_incl_prefix": r_fork["ext"]["total_extra_forward_calls_incl_prefix"],
                        "finite_raw": r_fork["ext"]["finite_per_sample"],
                        "finite_rel": fin_ext_rel,
                        "n_nonfinite_raw": r_fork["ext"]["n_nonfinite"],
                        "native_top1_idx": top1_ext,
                        "huber_rerank_idx": rr_idx,
                        "huber_invalid": rr_inv,
                        "raw_final_huber_losses": ext_raw_losses,
                        "raw_final_sat_counts": ext_raw_sats,
                        "huber_losses_rel": rr_losses,
                        "rel_final_sat_counts": ext_rel_sats,
                        "ranking_scores": rsc_ext,
                        "tail_vjp_logs_122_160": r_fork["ext"]["tail_vjp_logs_122_160"],
                        "tail_step_logs_121_199": r_fork["ext"]["tail_step_logs_121_199"],
                    },
                    "blind_same_nonlocal_lt15_pair_diffs": pair_diffs,
                }

            torch.save(saved_coords, pt_p)
            t_rec["sets"][s_tag] = {
                "base_seed": base_seed, "tape5_sha256": tape5_sha,
                "stage1_coords_pt_sha256": s1_set_lock["coords_pt_sha256"],
                "stage1b_coords_pt_sha256": s1b_set_lock["coords_pt_sha256"],
                "stage1_base_u_raw_repro_exact_equal": True,
                "stage1_base_u_raw_repro_max_diff": base_repro_max_diff,
                "stage1_fixed_top1_idx": s1_set_lock["base5_native_top1_idx"],
                "w_ext_tfg_zero_max_step_parity_all_200": zp,
                "base_wall_s": r_base["wall_s"], "zero_ext_wall_s": r_zero_ext["wall_s"],
                "packets": pkt_meta, "coords_pt": str(pt_p), "coords_pt_sha256": sha256_file(pt_p),
                "vram": check_vram_guard(),
            }

        t_rec["target_wall_s"] = round(time.perf_counter() - t0_pdb, 2)
        tl_tmp = t_dir / f"{pdb}_stage1c_lock.json.tmp"
        tl_tmp.write_text(json.dumps(t_rec, indent=2))
        os.replace(tl_tmp, tl_p)
        target_locks[pdb] = t_rec
        print(f"[STAGE 1C TAIL V2 TARGET DONE] {pdb} wall={t_rec['target_wall_s']}s lock={tl_p}", flush=True)
        del ctx, feat
        gc.collect()
        torch.cuda.empty_cache()

    full_lock = {**run_meta, "targets_order": list(STAGE1C_TARGETS), "targets": target_locks}
    fl_tmp = out_dir / "stage1c_tail_blind_lock.json.tmp"
    fl_tmp.write_text(json.dumps(full_lock, indent=2))
    os.replace(fl_tmp, fl_p)
    print(f"[STAGE 1C V2 FULL LOCK WRITTEN] {fl_p} sha={sha256_file(fl_p)}", flush=True)


if __name__ == "__main__":
    main()
