#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-1 Sub-Stage 1A-Synth v2:
Isolated Zero-Data CPU Synthetic Gate for Minimal B (B_atom Primary + B_rigid Exploratory).

Governing Documents (Errata v1.2 > Addendum v1.1 > Pre-Lock v1 on any conflict):
- PHASE5_CARD4_STAGE0_CLOSURE_NOTE_v1.md (56ff0c313b822e662af2ad151307ab3ebb36fb44db9445abe208c9c1222d3ed9)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md (a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md (185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md (2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473)

Strict Boundaries:
- Network hard-blocked, CUDA_VISIBLE_DEVICES=='', and UID/GID==65534 (nobody) enforced BEFORE importing torch/numpy/scipy/protenix.
- ZERO real targets, ZERO real sequences/MSAs, ZERO real weights, ZERO manifests, ZERO refs opened (`data_whitelist = []`).
- ZERO modifications to installed `Protenix/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# === PRE-IMPORT HARD GUARDS (Codex #1 §172.4) ===
if not __debug__:
    raise RuntimeError("STAGE1A_SYNTH_V2_ASSERTION_FAILED: Running with python -O is forbidden")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"STAGE1A_SYNTH_V2_ASSERTION_FAILED: Must run as 65534:65534, got {os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("STAGE1A_SYNTH_V2_ASSERTION_FAILED: CUDA_VISIBLE_DEVICES must be empty string '' before import")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE1A_SYNTH_V2")


socket.socket = _deny_net  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import scipy
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C4_DIR = ROOT / "RFM_rnp_exec" / "phase5_card4_zero_vjp_guidance"
PROTENIX_ROOT = ROOT / "Protenix"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

from protenix.model import generator as ptx_gen
from protenix.model import utils as ptx_utils


STAGE0_CLOSURE_SHA = "56ff0c313b822e662af2ad151307ab3ebb36fb44db9445abe208c9c1222d3ed9"
STAGE1_PRELOCK_V1_SHA = "a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2"
STAGE1_ADDENDUM_V11_SHA = "185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7"
STAGE1_ERRATA_V12_SHA = "2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473"

LOCKED_D_MAX_A = 12.0
LOCKED_CAUCHY_K = 2.0
LOCKED_CAUCHY_DELTA_A = 4.0
LOCKED_UNION_LAMBDA = 2.0
LOCKED_T_STOP_A = 2.0
LOCKED_T_MAX_A = 165.0
LOCKED_TINY_LAM_THRESH = 1e-4
LOCKED_RIGID_REL_SVD_TOL = 1e-6


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"STAGE1A_SYNTH_V2_ASSERTION_FAILED: {msg}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_local_protenix_deps() -> Dict[str, Any]:
    ptx_dir = PROTENIX_ROOT.resolve()
    imported: Dict[str, Dict[str, Any]] = {}
    for mname in sorted(sys.modules.keys()):
        mod = sys.modules.get(mname)
        mfile = getattr(mod, "__file__", None)
        if not mfile:
            continue
        p = Path(mfile).resolve()
        if (p == ptx_dir or ptx_dir in p.parents) and p.is_file():
            imported[mname] = {
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
                "sha256": _sha256_file(p),
            }
    return {
        "n_imported_local_protenix_modules": len(imported),
        "imported_local_protenix_modules": imported,
    }


def is_guidance_step_active(t_hat: float, t_stop: float = LOCKED_T_STOP_A, t_max: float = LOCKED_T_MAX_A) -> bool:
    """Strict boundary: active iff t_stop < t_hat <= t_max (t_hat == t_stop is OFF)."""
    return bool((t_hat > t_stop) and (t_hat <= t_max))


# =============================================================================
# Part 1A-1: Upgraded Residue-Centroid Weighted LSE + Matched-Slope Cauchy
# =============================================================================

def _cauchy_excess_and_deriv_f64(dists: torch.Tensor, upper: torch.Tensor, k: float = LOCKED_CAUCHY_K, delta: float = LOCKED_CAUCHY_DELTA_A) -> Tuple[torch.Tensor, torch.Tensor]:
    r = torch.clamp(dists - upper, min=0.0)
    active = dists > upper
    u = r / float(delta)
    e = torch.where(active, 0.5 * float(k) * float(delta) * torch.log1p(u ** 2), torch.zeros_like(r))
    de_dr = torch.where(active, float(k) * u / (1.0 + u ** 2), torch.zeros_like(r))
    return e, de_dr


def _linear_excess_and_deriv_f64(dists: torch.Tensor, upper: torch.Tensor, k: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    r = torch.clamp(dists - upper, min=0.0)
    active = dists > upper
    e = torch.where(active, float(k) * r, torch.zeros_like(r))
    de_dr = torch.where(active, torch.full_like(r, float(k)), torch.zeros_like(r))
    return e, de_dr


def stage1_weighted_lse_group_f64(
    eg_f64: torch.Tensor,
    pw_f64: torch.Tensor,
    union_lambda: float,
    tiny_lam_thresh: float = LOCKED_TINY_LAM_THRESH,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    if not torch.isfinite(eg_f64).all().item():
        raise ValueError("Non-finite pair energies in group")
    if not torch.isfinite(pw_f64).all().item() or (pw_f64 < 0.0).any().item():
        raise ValueError("Non-finite or negative pair_weights in group")
    if not math.isfinite(union_lambda) or union_lambda < 0.0:
        raise ValueError(f"Invalid union_lambda={union_lambda}")

    pos_mask = pw_f64 > 0.0
    if not pos_mask.any().item():
        raise ValueError("Empty positive-weight support in required restraint group")

    e_pos = eg_f64[pos_mask]
    w_pos_raw = pw_f64[pos_mask]
    log_w_raw = torch.log(w_pos_raw)
    log_p = log_w_raw - torch.logsumexp(log_w_raw, dim=0)
    p = torch.exp(log_p)

    w_full = torch.zeros_like(eg_f64)
    if union_lambda == 0.0:
        Eg = (p * e_pos).sum()
        w_pos = p
        branch = "lambda_zero"
    else:
        lam = float(union_lambda)
        m_min = e_pos.min()
        e_max = e_pos.max()
        spread = float((e_max - m_min).item())
        if spread == 0.0:
            Eg = m_min
            w_pos = p
            branch = "equal_energy"
        elif lam * spread < tiny_lam_thresh:
            shifted = -lam * (e_pos - m_min)
            w_expm1 = (p * torch.expm1(shifted)).sum()
            Eg = m_min - torch.log1p(w_expm1) / lam
            w_pos = torch.softmax(log_p + shifted, dim=0)
            branch = "tiny_lambda_expm1"
        else:
            z = log_p - lam * (e_pos - m_min)
            Eg = m_min - torch.logsumexp(z, dim=0) / lam
            w_pos = torch.softmax(z, dim=0)
            branch = "regular_logsumexp"

    if not (torch.isfinite(Eg).item() and torch.isfinite(w_pos).all().item()):
        raise RuntimeError(f"Non-finite LSE output in branch={branch}")
    w_full[pos_mask] = w_pos
    return Eg, w_full, branch


def stage1_residue_lse_potential(
    coords: torch.Tensor,
    res_atom_indices: Sequence[torch.Tensor],
    pair_res_index: torch.Tensor,
    union_index: torch.Tensor,
    upper_bounds: torch.Tensor,
    union_lambda: float = LOCKED_UNION_LAMBDA,
    penalty: str = "cauchy",
    k: float = LOCKED_CAUCHY_K,
    delta: float = LOCKED_CAUCHY_DELTA_A,
    active_mask: Optional[torch.Tensor] = None,
    pair_weights: Optional[torch.Tensor] = None,
    require_nonempty_groups: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Arbitrary-K per-sample sum E(x_0) = sum_g E_g(x_0) using unweighted residue heavy-atom centroids.
    Internal group weight normalization and LSE reduction run strictly in FP64, then cast to coords.dtype
    with post-cast finiteness verified. Caller is responsible for verifying complete required group-ID sets.
    """
    orig_dtype = coords.dtype
    device = coords.device
    if not torch.isfinite(coords).all().item():
        raise ValueError("Non-finite coords rejected")
    if not torch.isfinite(upper_bounds).all().item():
        raise ValueError("Non-finite upper_bounds rejected")
    if not math.isfinite(union_lambda) or union_lambda < 0.0:
        raise ValueError(f"Invalid union_lambda={union_lambda}")

    lead_shape = coords.shape[:-2]
    n_atoms = coords.shape[-2]
    n_pairs = int(pair_res_index.shape[1])

    if n_pairs == 0:
        if require_nonempty_groups:
            raise ValueError("Empty restraint list rejected")
        return torch.zeros(lead_shape, dtype=orig_dtype, device=device), torch.zeros_like(coords), {"n_groups_total": 0}

    pw_base = torch.ones((n_pairs,), dtype=torch.float64, device=device) if pair_weights is None else pair_weights.to(dtype=torch.float64, device=device)
    if not torch.isfinite(pw_base).all().item() or (pw_base < 0.0).any().item():
        raise ValueError("Non-finite or negative pair_weights rejected")

    flat_c = coords.reshape(-1, n_atoms, 3).to(torch.float64)
    B = flat_c.shape[0]
    res_sizes = []
    centroids_list = []
    for r_idx, a_idx in enumerate(res_atom_indices):
        _require(a_idx.numel() > 0, f"Empty heavy-atom set for residue {r_idx}")
        res_sizes.append(int(a_idx.numel()))
        centroids_list.append(flat_c[:, a_idx, :].mean(dim=1))
    centroids = torch.stack(centroids_list, dim=1)

    ri_idx, rj_idx = pair_res_index[0], pair_res_index[1]
    diff = centroids[:, ri_idx, :] - centroids[:, rj_idx, :]
    dists = torch.sqrt((diff ** 2).sum(dim=-1))
    nonzero_d = dists > 0.0
    safe_d = torch.where(nonzero_d, dists, torch.ones_like(dists))
    unit_vec = torch.where(nonzero_d.unsqueeze(-1), diff / safe_d.unsqueeze(-1), torch.zeros_like(diff))

    ub_f64 = upper_bounds.to(dtype=torch.float64, device=device).unsqueeze(0)
    if penalty == "cauchy":
        e_pair, de_dr = _cauchy_excess_and_deriv_f64(dists, ub_f64, k=k, delta=delta)
    elif penalty == "linear":
        e_pair, de_dr = _linear_excess_and_deriv_f64(dists, ub_f64, k=k)
    else:
        raise ValueError(f"Unknown penalty={penalty}")

    if active_mask is None:
        am_flat = torch.ones((B, n_pairs), dtype=torch.bool, device=device)
    else:
        am_t = active_mask.to(dtype=torch.bool, device=device)
        am_flat = am_t.unsqueeze(0).expand(B, n_pairs) if am_t.ndim == 1 else am_t.reshape(B, n_pairs)

    uniq_groups = torch.unique(union_index, sorted=True).tolist()
    total_E_f64 = torch.zeros((B,), dtype=torch.float64, device=device)
    weights_f64 = torch.zeros((B, n_pairs), dtype=torch.float64, device=device)
    branches_used: List[str] = []

    for b_i in range(B):
        for g_val in uniq_groups:
            g_act = (union_index == g_val) & am_flat[b_i]
            if not g_act.any().item():
                if require_nonempty_groups:
                    raise ValueError(f"Required group {g_val} has zero active entries on sample {b_i}")
                continue
            eg = e_pair[b_i, g_act]
            pw_g = pw_base[g_act]
            if not (pw_g > 0.0).any().item():
                if require_nonempty_groups:
                    raise ValueError(f"Required group {g_val} has zero positive-weight support on sample {b_i}")
                continue
            Eg, wg, br = stage1_weighted_lse_group_f64(eg, pw_g, union_lambda=union_lambda)
            total_E_f64[b_i] = total_E_f64[b_i] + Eg
            weights_f64[b_i, g_act] = wg
            branches_used.append(br)

    coeff_pair = (weights_f64 * de_dr).unsqueeze(-1) * unit_vec
    grad_cent = torch.zeros_like(centroids)
    for b_i in range(B):
        grad_cent[b_i].index_add_(0, ri_idx, coeff_pair[b_i])
        grad_cent[b_i].index_add_(0, rj_idx, -coeff_pair[b_i])

    grad_atoms_f64 = torch.zeros_like(flat_c)
    for r_idx, a_idx in enumerate(res_atom_indices):
        per_atom_g = grad_cent[:, r_idx, :].unsqueeze(1) / float(res_sizes[r_idx])
        grad_atoms_f64.index_add_(1, a_idx, per_atom_g.expand(B, res_sizes[r_idx], 3))

    out_E = total_E_f64.to(orig_dtype).reshape(lead_shape)
    out_G = grad_atoms_f64.to(orig_dtype).reshape(coords.shape)
    if not (torch.isfinite(out_E).all().item() and torch.isfinite(out_G).all().item()):
        raise RuntimeError(f"Non-finite output after casting to {orig_dtype}")
    return out_E, out_G, {
        "internal_reduction_dtype": "torch.float64",
        "prior_weights_dtype": "torch.float64",
        "output_dtype": str(orig_dtype),
        "n_groups_total": len(uniq_groups),
        "weights_b0": [float(x) for x in weights_f64[0].tolist()],
        "branches_used": sorted(set(branches_used)),
    }


# =============================================================================
# Part 1A-2: B_rigid 6-DOF Group-Rigid Update (Validated Groups + Safe Zero/Cap)
# =============================================================================

def _cap_vector_norm(vec: torch.Tensor, max_norm: float) -> Tuple[torch.Tensor, bool]:
    if not math.isfinite(max_norm) or max_norm < 0.0:
        raise ValueError(f"Invalid cap max_norm={max_norm}")
    if max_norm == 0.0:
        nrm0 = float(torch.linalg.norm(vec).item())
        return torch.zeros_like(vec), bool(nrm0 > 0.0)
    nrm = float(torch.linalg.norm(vec).item())
    if nrm == 0.0 or nrm <= max_norm:
        return vec, False
    return vec * (float(max_norm) / nrm), True


def _rodrigues_so3_f64(omega: torch.Tensor) -> torch.Tensor:
    theta = float(torch.linalg.norm(omega).item())
    I3 = torch.eye(3, dtype=torch.float64, device=omega.device)
    if theta == 0.0:
        return I3
    u = omega / theta
    ux, uy, uz = float(u[0].item()), float(u[1].item()), float(u[2].item())
    K = torch.tensor([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=torch.float64, device=omega.device)
    if theta < 1e-7:
        s_t = 1.0 - (theta ** 2) / 6.0
        c_t = 0.5 - (theta ** 2) / 24.0
        return I3 + (theta * s_t) * K + ((theta ** 2) * c_t) * (K @ K)
    return I3 + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _validate_rigid_groups(rigid_groups: Sequence[torch.Tensor], n_atoms: int, require_full_coverage: bool = True) -> None:
    if len(rigid_groups) == 0:
        raise ValueError("Empty rigid_groups")
    seen = set()
    for g_idx, atom_idx in enumerate(rigid_groups):
        if atom_idx.ndim != 1 or atom_idx.numel() == 0:
            raise ValueError(f"Rigid group {g_idx} must be non-empty 1D LongTensor")
        vals = [int(v) for v in atom_idx.tolist()]
        if len(set(vals)) != len(vals):
            raise ValueError(f"Duplicate atom index inside rigid group {g_idx}")
        for v in vals:
            if v < 0 or v >= n_atoms:
                raise ValueError(f"Atom index {v} out of range [0, {n_atoms}) in group {g_idx}")
            if v in seen:
                raise ValueError(f"Atom index {v} overlaps across rigid groups")
            seen.add(v)
    if require_full_coverage and len(seen) != n_atoms:
        raise ValueError(f"Rigid groups cover {len(seen)} != {n_atoms} atoms")


def stage1_b_rigid_x0_update(
    x0: torch.Tensor,
    grad_e: torch.Tensor,
    rigid_groups: Sequence[torch.Tensor],
    alpha_t: float,
    alpha_w: float,
    cap_t: float = 1.5,
    cap_rad: float = 0.08,
    rel_svd_tol: float = LOCKED_RIGID_REL_SVD_TOL,
    require_full_coverage: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if not (math.isfinite(cap_t) and cap_t >= 0.0 and math.isfinite(cap_rad) and cap_rad >= 0.0):
        raise ValueError(f"Invalid caps: cap_t={cap_t}, cap_rad={cap_rad}")
    if alpha_t == 0.0 and alpha_w == 0.0:
        return x0, {"bypassed": True}

    orig_dtype = x0.dtype
    n_atoms = x0.shape[-2]
    _validate_rigid_groups(rigid_groups, n_atoms, require_full_coverage=require_full_coverage)

    flat_x = x0.reshape(-1, n_atoms, 3).to(torch.float64).clone()
    flat_f = (-grad_e).reshape(-1, n_atoms, 3).to(torch.float64)
    B = flat_x.shape[0]
    I3 = torch.eye(3, dtype=torch.float64, device=x0.device)

    diag_groups: List[Dict[str, Any]] = []
    for b_i in range(B):
        for g_idx, atom_idx in enumerate(rigid_groups):
            n_g = int(atom_idx.numel())
            xg = flat_x[b_i, atom_idx, :]
            fg = flat_f[b_i, atom_idx, :]
            xbar = xg.mean(dim=0)
            r = xg - xbar

            v_c = fg.mean(dim=0)
            tau_c = torch.linalg.cross(r, fg, dim=-1).sum(dim=0)
            r_sq = (r ** 2).sum(dim=-1)
            J_c = r_sq.sum() * I3 - (r.T @ r)
            U, S, Vh = torch.linalg.svd(J_c)
            s1 = float(S[0].item())
            if s1 == 0.0:
                retained_rank = 0
                w_c = torch.zeros(3, dtype=torch.float64, device=x0.device)
            else:
                keep = S > (float(rel_svd_tol) * s1)
                retained_rank = int(keep.sum().item())
                inv_s = torch.where(keep, 1.0 / torch.where(keep, S, torch.ones_like(S)), torch.zeros_like(S))
                w_c = Vh.T @ (inv_s * (U.T @ tau_c))

            dt, dt_clipped = _cap_vector_norm(float(alpha_t) * v_c, cap_t)
            dw, dw_clipped = _cap_vector_norm(float(alpha_w) * w_c, cap_rad)
            dt_nrm = float(torch.linalg.norm(dt).item())
            dw_nrm = float(torch.linalg.norm(dw).item())
            # Preserve exact input coordinates without xbar+(x-xbar) rounding when dt==dw==0! (Codex #1 §172.3)
            if dt_nrm == 0.0 and dw_nrm == 0.0:
                det_R = 1.0
                xg_new = xg
            else:
                R = _rodrigues_so3_f64(dw)
                det_R = float(torch.linalg.det(R).item())
                _require(abs(det_R - 1.0) <= 1e-12, f"Non-proper Rodrigues det={det_R}")
                xg_new = xbar + dt + (r @ R.T)
                flat_x[b_i, atom_idx, :] = xg_new

            if b_i == 0:
                diag_groups.append({
                    "group_idx": g_idx, "n_atoms": n_g, "J_sigma1": s1, "J_retained_rank": retained_rank,
                    "dt_norm_A": dt_nrm, "dw_norm_rad": dw_nrm, "dt_clipped": dt_clipped, "dw_clipped": dw_clipped,
                    "det_R": det_R, "w_c_vec": [float(v) for v in w_c.tolist()],
                    "analytic_quad_form": float((n_g * (v_c ** 2).sum() + torch.dot(tau_c, w_c)).item()),
                })

    return flat_x.to(orig_dtype).reshape(x0.shape), {"bypassed": False, "groups_b0": diag_groups}


# =============================================================================
# Part 1A-3: Production Protenix-v2 Zero-VJP Sampler
# =============================================================================

def stage1_minimal_b_sample_diffusion(
    denoise_net: Callable,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: Optional[torch.Tensor],
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_schedule: torch.Tensor,
    N_sample: int,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    step_scale_eta: float = 1.5,
    diffusion_chunk_size: Optional[int] = None,
    mode: str = "Base",
    mu_atom: float = 0.0,
    alpha_t: float = 0.0,
    alpha_w: float = 0.0,
    t_stop: float = LOCKED_T_STOP_A,
    t_max: float = LOCKED_T_MAX_A,
    potential_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    rigid_groups: Optional[Sequence[torch.Tensor]] = None,
    recorded_tape: Optional[Dict[str, Any]] = None,
    trace_out: Optional[List[Dict[str, Any]]] = None,
    store_step_tensors: bool = True,
) -> torch.Tensor:
    N_atom = input_feature_dict["atom_to_token_idx"].size(-1)
    batch_shape = s_inputs.shape[:-2]
    device = s_inputs.device
    dtype = s_inputs.dtype

    is_zero_arm = (
        mode == "Base"
        or (mode == "B_atom" and mu_atom == 0.0)
        or (mode == "B_rigid" and alpha_t == 0.0 and alpha_w == 0.0)
    )

    def _apply_native_aug(x_l: torch.Tensor, chunk_idx: int, step_i: int) -> torch.Tensor:
        if recorded_tape is None:
            return ptx_utils.centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
        xc = x_l - torch.mean(input=x_l, dim=-2, keepdim=True)
        xc_exp = ptx_utils.expand_at_dim(xc, dim=-3, n=1)
        rot_r = recorded_tape["chunks"][chunk_idx]["steps"][step_i]["rot"].to(device)
        tr_r = recorded_tape["chunks"][chunk_idx]["steps"][step_i]["trans"].to(device)
        x_aug = ptx_utils.rot_vec_mul(r=ptx_utils.expand_at_dim(rot_r, dim=-3, n=N_atom), t=xc_exp) + tr_r[..., None, :]
        return x_aug.squeeze(dim=-3).to(dtype)

    def _chunk_rollout(chunk_idx: int, chunk_n_sample: int) -> torch.Tensor:
        if recorded_tape is None:
            init_z = torch.randn(size=(*batch_shape, chunk_n_sample, N_atom, 3), device=device, dtype=dtype)
        else:
            init_z = recorded_tape["chunks"][chunk_idx]["init_z"].to(device=device, dtype=dtype)
        x_l = noise_schedule[0] * init_z

        if trace_out is not None:
            trace_out.append({"chunk_idx": chunk_idx, "init_x": x_l.detach().clone() if store_step_tensors else None, "steps": []})

        for step_i, (c_tau_last, c_tau) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
            pre_aug_x = x_l
            x_aug = _apply_native_aug(x_l, chunk_idx, step_i)

            gamma = float(gamma0) if c_tau > gamma_min else 0.0
            t_hat_scalar = c_tau_last * (gamma + 1.0)
            delta_noise_level = torch.sqrt(t_hat_scalar ** 2 - c_tau_last ** 2)
            if recorded_tape is None:
                churn_z = torch.randn(size=x_aug.shape, device=device, dtype=dtype)
            else:
                churn_z = recorded_tape["chunks"][chunk_idx]["steps"][step_i]["churn_z"].to(device=device, dtype=dtype)
            x_noisy = x_aug + noise_scale_lambda * delta_noise_level * churn_z

            t_hat = t_hat_scalar.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, chunk_n_sample).to(dtype)

            with torch.no_grad():
                _require(not torch.is_grad_enabled(), "Denoiser MUST execute under torch.no_grad()")
                x_denoised = denoise_net(
                    x_noisy=x_noisy, t_hat_noise_level=t_hat, input_feature_dict=input_feature_dict,
                    s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=z_trunk, pair_z=pair_z, p_lm=p_lm, c_l=c_l,
                    chunk_size=None, inplace_safe=False, enable_efficient_fusion=False,
                )

            x0_used = x_denoised
            step_active = False
            delta_norm = 0.0
            if (not is_zero_arm) and is_guidance_step_active(float(t_hat_scalar.item()), t_stop=t_stop, t_max=t_max):
                step_active = True
                _require(potential_fn is not None, "potential_fn required for active guidance")
                _, grad_e = potential_fn(x_denoised)
                if mode == "B_atom":
                    x0_used = x_denoised - float(mu_atom) * grad_e
                elif mode == "B_rigid":
                    _require(rigid_groups is not None, "rigid_groups required for B_rigid")
                    x0_used, _ = stage1_b_rigid_x0_update(x_denoised, grad_e, rigid_groups, alpha_t=alpha_t, alpha_w=alpha_w)
                else:
                    raise ValueError(f"Unknown mode={mode}")
                delta_norm = float((x0_used - x_denoised).norm().item())

            delta = (x_noisy - x0_used) / t_hat[..., None, None]
            dt = c_tau - t_hat
            x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

            if trace_out is not None:
                rec: Dict[str, Any] = {
                    "step_i": step_i, "t_hat_val": float(t_hat_scalar.item()),
                    "step_active": step_active, "delta_x0_norm": delta_norm,
                }
                if store_step_tensors:
                    rec.update({
                        "pre_aug_x": pre_aug_x.detach().clone(),
                        "x_aug": x_aug.detach().clone(),
                        "x_noisy": x_noisy.detach().clone(),
                        "t_hat": t_hat.detach().clone(),
                        "x0": x_denoised.detach().clone(),
                        "x_next": x_l.detach().clone(),
                    })
                trace_out[-1]["steps"].append(rec)
        return x_l

    if diffusion_chunk_size is None:
        return _chunk_rollout(0, N_sample)
    outs = []
    no_chunks = N_sample // diffusion_chunk_size + (N_sample % diffusion_chunk_size != 0)
    for c_i in range(no_chunks):
        c_n = diffusion_chunk_size if c_i < no_chunks - 1 else N_sample - c_i * diffusion_chunk_size
        outs.append(_chunk_rollout(c_i, c_n))
    return torch.cat(outs, dim=-3)


# =============================================================================
# Test Runners (1A-1, 1A-2, 1A-3)
# =============================================================================

def _central_fd_grad_1a(e_fn: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor, h: float) -> torch.Tensor:
    g = torch.zeros_like(coords)
    for idx in np.ndindex(coords.shape):
        cp = coords.clone(); cm = coords.clone()
        cp[idx] += h; cm[idx] -= h
        g[idx] = (e_fn(cp) - e_fn(cm)) / (2.0 * h)
    return g


def run_part_1a1_upgraded_lse_tests() -> Dict[str, Any]:
    res_single = [torch.tensor([i], dtype=torch.long) for i in range(3)]
    p_2 = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    u_2 = torch.tensor([0, 0], dtype=torch.long)
    ub_12 = torch.tensor([12.0, 12.0], dtype=torch.float64)

    # 1. Skewed priors on (0, 100)@lam=1: exact E, exact weights/support, AND exact x-grad (-1, 0, +1) in BOTH FP64 & FP32!
    c_0_100 = torch.tensor([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [112.0, 0.0, 0.0]], dtype=torch.float64)
    exp_g_01 = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    skewed_results = {}
    for pname, pw_list, exp_E, exp_w_pair in (
        ("prior_0_1", [0.0, 1.0], 100.0, [0.0, 1.0]),
        ("prior_1e-19_1", [1e-19, 1.0], 43.74911676688687, [1.0, 0.0]),  # second weight ~ 3.72e-25
    ):
        pw_t = torch.tensor(pw_list, dtype=torch.float64)
        e64, g64, m64 = stage1_residue_lse_potential(c_0_100, res_single, p_2, u_2, ub_12, union_lambda=1.0, penalty="linear", k=1.0, pair_weights=pw_t)
        e32, g32, m32 = stage1_residue_lse_potential(c_0_100.float(), res_single, p_2, u_2, ub_12.float(), union_lambda=1.0, penalty="linear", k=1.0, pair_weights=pw_t)
        err64 = abs(float(e64.item()) - exp_E)
        err32 = abs(float(e32.item()) - exp_E)
        _require(err64 <= 1e-12 and err32 <= 1e-5, f"Skewed prior {pname} E fail")
        # Explicitly assert weights and support!
        _require(abs(m64["weights_b0"][0] - exp_w_pair[0]) <= 1e-12 and abs(m64["weights_b0"][1] - exp_w_pair[1]) <= 1e-12, f"Skewed prior {pname} weights={m64['weights_b0']}")
        if pname == "prior_0_1":
            g64_err = float((g64 - exp_g_01).abs().max().item())
            g32_err = float((g32 - exp_g_01.float()).abs().max().item())
            _require(m64["weights_b0"][0] == 0.0 and g64_err <= 1e-12 and g32_err <= 1e-6, f"prior_0_1 grad vec fail: {g64}, {g32}")
        else:
            # prior (1e-19, 1) puts weight 1 on pair 0 (d=12, e=0, slope=0) and ~3.72e-25 on pair 1
            _require(float(g64.abs().max().item()) <= 1e-20 and float(g32.abs().max().item()) <= 1e-20, "prior_1e-19_1 grad fail")
        skewed_results[pname] = {
            "expected_E": exp_E, "E_fp64": float(e64.item()), "abs_err_fp64": err64,
            "E_fp32": float(e32.item()), "abs_err_fp32": err32,
            "weights_fp64": m64["weights_b0"], "grad_fp64": g64.tolist(), "grad_fp32": g32.tolist(),
            "internal_and_prior_dtype": "torch.float64",
        }

    # Explicit zero-weight candidate WITH non-zero excess slope (d1=20 > 12, d2=30 > 12, prior=(0, 1)):
    # Proves zero-weight truly zeroes out an active non-zero-slope pair (not merely d=12 where de/dr=0)!
    c_nz_zw = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]], dtype=torch.float64)
    ezw64, gzw64, mzw64 = stage1_residue_lse_potential(c_nz_zw, res_single, p_2, u_2, ub_12, union_lambda=1.0, penalty="linear", k=1.0, pair_weights=torch.tensor([0.0, 1.0], dtype=torch.float64))
    ezw32, gzw32, _ = stage1_residue_lse_potential(c_nz_zw.float(), res_single, p_2, u_2, ub_12.float(), union_lambda=1.0, penalty="linear", k=1.0, pair_weights=torch.tensor([0.0, 1.0], dtype=torch.float64))
    _require(abs(float(ezw64.item()) - 18.0) <= 1e-12 and mzw64["weights_b0"] == [0.0, 1.0], "Zero-weight active-slope E/w fail")
    _require(float((gzw64 - exp_g_01).abs().max().item()) <= 1e-12 and float((gzw32 - exp_g_01.float()).abs().max().item()) <= 1e-6, "Zero-weight active-slope grad (-1,0,+1) fail")

    # 2. Cancellation-free truth for (1, 2)@lam=0.000101 (Codex #1 §172.2): 1 - log1p(0.5*expm1(-lam))/lam
    c_1_2 = torch.tensor([[0.0, 0.0, 0.0], [13.0, 0.0, 0.0], [-14.0, 0.0, 0.0]], dtype=torch.float64)
    lam_101 = 0.000101
    exp_1_2 = 1.0 - math.log1p(0.5 * math.expm1(-lam_101)) / lam_101
    e12_64, _, _ = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=lam_101, penalty="linear", k=1.0)
    e12_32, _, _ = stage1_residue_lse_potential(c_1_2.float(), res_single, p_2, u_2, ub_12.float(), union_lambda=lam_101, penalty="linear", k=1.0)
    _require(abs(float(e12_64.item()) - exp_1_2) <= 1e-12 and abs(float(e12_32.item()) - exp_1_2) <= 1e-6, "Precision (1,2)@1.01e-4 fail")

    # 3. Switching boundary continuity & FD
    switch_checks = {}
    for lv in (0.0, 1e-8, 0.99e-4, 1e-4, 1.01e-4, 2.0):
        ev, gv, mv = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=lv, penalty="linear", k=1.0)
        fdv = _central_fd_grad_1a(lambda c: stage1_residue_lse_potential(c, res_single, p_2, u_2, ub_12, union_lambda=lv, penalty="linear", k=1.0)[0], c_1_2, h=1e-6)
        fd_err = float((gv - fdv).abs().max().item())
        _require(fd_err <= 1e-6, f"Switch FD fail lam={lv}: err={fd_err}")
        switch_checks[f"lam_{lv}"] = {"E": float(ev.item()), "fd_err_fp64": fd_err, "branches": mv["branches_used"], "weights": mv["weights_b0"]}
    _require(abs(switch_checks["lam_9.9e-05"]["E"] - switch_checks["lam_0.0001"]["E"]) < 1e-5, "Jump at boundary")

    # 4. Equal-energy distinct-gradient branch
    c_eq = torch.tensor([[0.0, 0.0, 0.0], [16.0, 0.0, 0.0], [0.0, 16.0, 0.0]], dtype=torch.float64)
    pw_eq = torch.tensor([0.3, 0.7], dtype=torch.float64)
    e_eq, g_eq, m_eq = stage1_residue_lse_potential(c_eq, res_single, p_2, u_2, ub_12, union_lambda=2.0, penalty="cauchy", k=2.0, delta=4.0, pair_weights=pw_eq)
    exp_e_eq = 4.0 * math.log(2.0)
    _require(m_eq["branches_used"] == ["equal_energy"] and abs(float(e_eq.item()) - exp_e_eq) <= 1e-12, "Equal-energy fail")
    _require(abs(float(g_eq[1].norm().item()) - 0.3) <= 1e-12 and abs(float(g_eq[2].norm().item()) - 0.7) <= 1e-12, "Equal-energy grad dist fail")

    # 5. True FP64 raw-sum overflow test ([1e308, 1e308] where 1e308+1e308 == +Inf!) + |g|=1 + d==0 + rejections
    _require(math.isinf(1e308 + 1e308), "Expected 1e308+1e308 to overflow FP64 raw sum")
    e_ov, g_ov, _ = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=2.0, penalty="linear", k=1.0, pair_weights=torch.tensor([1e308, 1e308], dtype=torch.float64))
    e_u1, g_u1, _ = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=2.0, penalty="linear", k=1.0, pair_weights=torch.tensor([1.0, 1.0], dtype=torch.float64))
    _require(abs(float(e_ov.item()) - float(e_u1.item())) <= 1e-12 and float((g_ov - g_u1).abs().max().item()) <= 1e-12, "Raw-sum 1e308 overflow log-norm fail")

    e_s1, g_s1, m_s1 = stage1_residue_lse_potential(c_eq[:2], res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), union_lambda=2.0)
    _require(m_s1["branches_used"] == ["equal_energy"] and abs(float(e_s1.item()) - exp_e_eq) <= 1e-12 and abs(float(g_s1[1, 0].item()) - 1.0) <= 1e-12, "|g|=1 fail")
    c_d0 = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    e_d0, g_d0, _ = stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), union_lambda=2.0)
    _require(float(e_d0.item()) == 0.0 and float(g_d0.abs().max().item()) == 0.0, "d==0 fail")

    rejections = {}
    for rname, fn_bad in [
        ("nan_coords", lambda: stage1_residue_lse_potential(torch.tensor([[float("nan"), 0, 0], [1, 0, 0]], dtype=torch.float64), res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64))),
        ("inf_upper", lambda: stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([float("inf")], dtype=torch.float64))),
        ("inf_lambda", lambda: stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), union_lambda=float("inf"))),
        ("neg_weight", lambda: stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), pair_weights=torch.tensor([-1.0], dtype=torch.float64))),
        ("all_zero_weight_required", lambda: stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), pair_weights=torch.tensor([0.0], dtype=torch.float64), require_nonempty_groups=True)),
        ("all_masked_required", lambda: stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), active_mask=torch.tensor([False]), require_nonempty_groups=True)),
    ]:
        got = False
        try:
            fn_bad()
        except ValueError:
            got = True
        _require(got, f"Rejection {rname} did not raise ValueError")
        rejections[rname] = True

    # 6. Multi-atom K=5 SUM + ALL 6 (batch,sample) independent value & grad match + rep/split-weight GRAD invariance + homomer swap + FP64/FP32 FD!
    rng = np.random.default_rng(170)
    res_lens = [4, 5, 3, 4, 5, 6, 5]
    res_atoms, cur = [], 0
    for rl in res_lens:
        res_atoms.append(torch.arange(cur, cur + rl, dtype=torch.long))
        cur += rl
    c_multi = torch.tensor(rng.normal(scale=18.0, size=(2, 3, cur, 3)), dtype=torch.float64)
    p_m = torch.tensor([[0, 3, 1, 4, 0, 2, 2], [5, 5, 6, 6, 6, 5, 6]], dtype=torch.long)
    u_m = torch.tensor([0, 0, 1, 1, 2, 3, 4], dtype=torch.long)
    ub_m = torch.full((7,), 12.0, dtype=torch.float64)
    am_distinct = torch.ones((2, 3, 7), dtype=torch.bool)
    am_distinct[0, 1, 1] = False
    am_distinct[1, 2, 2] = False

    E_m64, G_m64, _ = stage1_residue_lse_potential(c_multi, res_atoms, p_m, u_m, ub_m, union_lambda=2.0, penalty="cauchy", active_mask=am_distinct)
    # Cross-check ALL 6 (b, s) items against separate single-item calls (value AND gradient!)
    max_per_item_e_err = 0.0
    max_per_item_g_err = 0.0
    for bi in range(2):
        for si in range(3):
            es, gs, _ = stage1_residue_lse_potential(c_multi[bi, si], res_atoms, p_m, u_m, ub_m, union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[bi, si])
            max_per_item_e_err = max(max_per_item_e_err, abs(float(E_m64[bi, si].item()) - float(es.item())))
            max_per_item_g_err = max(max_per_item_g_err, float((G_m64[bi, si] - gs).abs().max().item()))
    _require(max_per_item_e_err <= 1e-12 and max_per_item_g_err <= 1e-12, f"Per-sample match fail: e={max_per_item_e_err}, g={max_per_item_g_err}")

    # K=5 exact sum check
    e_sum_check = sum(float(stage1_residue_lse_potential(c_multi[0, 0], res_atoms, p_m[:, u_m == gv], u_m[u_m == gv], ub_m[u_m == gv], union_lambda=2.0, penalty="cauchy")[0].item()) for gv in range(5))
    sum_err = abs(float(E_m64[0, 0].item()) - e_sum_check)
    _require(sum_err <= 1e-12, f"K=5 sum mismatch: {sum_err}")

    intra_res_spread = max(float((G_m64[0, 1, a_idx] - G_m64[0, 1, a_idx[0:1]]).abs().max().item()) for a_idx in res_atoms)
    _require(intra_res_spread <= 1e-15, "Intra-residue grad not uniform")
    fd_m64 = _central_fd_grad_1a(lambda c: stage1_residue_lse_potential(c, res_atoms, p_m, u_m, ub_m, union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[0, 1])[0], c_multi[0, 1], h=1e-6)
    fd_m64_err = float((G_m64[0, 1] - fd_m64).abs().max().item())
    E_m32, G_m32, _ = stage1_residue_lse_potential(c_multi[0, 1].float(), res_atoms, p_m, u_m, ub_m.float(), union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[0, 1])
    fd_m32 = _central_fd_grad_1a(lambda c: stage1_residue_lse_potential(c, res_atoms, p_m, u_m, ub_m.float(), union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[0, 1])[0], c_multi[0, 1].float(), h=1e-3)
    fd_m32_err = float((G_m32 - fd_m32).abs().max().item())
    _require(fd_m64_err <= 1e-6 and fd_m32_err <= 1e-3, f"Multi-atom FD fail: fp64={fd_m64_err}, fp32={fd_m32_err}")

    # Homomer copy swap equivariance
    c_s0 = c_multi[0, 0].clone(); c_sw = c_s0.clone()
    c_sw[res_atoms[0]] = c_s0[res_atoms[3]]; c_sw[res_atoms[3]] = c_s0[res_atoms[0]]
    c_sw[res_atoms[1]] = c_s0[res_atoms[4]]; c_sw[res_atoms[4]] = c_s0[res_atoms[1]]
    eh0, gh0, _ = stage1_residue_lse_potential(c_s0, res_atoms, p_m[:, :4], u_m[:4], ub_m[:4], union_lambda=2.0)
    ehs, ghs, _ = stage1_residue_lse_potential(c_sw, res_atoms, p_m[:, :4], u_m[:4], ub_m[:4], union_lambda=2.0)
    gh0_sw = gh0.clone()
    gh0_sw[res_atoms[0]] = gh0[res_atoms[3]]; gh0_sw[res_atoms[3]] = gh0[res_atoms[0]]
    gh0_sw[res_atoms[1]] = gh0[res_atoms[4]]; gh0_sw[res_atoms[4]] = gh0[res_atoms[1]]
    swap_e_err = abs(float(ehs.item()) - float(eh0.item()))
    swap_g_err = float((ghs - gh0_sw).abs().max().item())
    _require(swap_e_err <= 1e-12 and swap_g_err <= 1e-12, "Homomer swap fail")

    # Full-group replication & partial split-weight invariance (BOTH Energy AND Gradient!)
    p_rep = torch.cat([p_2, p_2], dim=1)
    e_rep, g_rep, _ = stage1_residue_lse_potential(c_1_2, res_single, p_rep, torch.zeros(4, dtype=torch.long), torch.full((4,), 12.0, dtype=torch.float64), union_lambda=2.0, penalty="linear", k=1.0)
    p_split = torch.tensor([[0, 0, 0], [1, 2, 2]], dtype=torch.long)
    e_split, g_split, _ = stage1_residue_lse_potential(c_1_2, res_single, p_split, torch.zeros(3, dtype=torch.long), torch.full((3,), 12.0, dtype=torch.float64), union_lambda=2.0, penalty="linear", k=1.0, pair_weights=torch.tensor([1.0, 0.5, 0.5], dtype=torch.float64))
    rep_g_err = float((g_rep - g_u1).abs().max().item())
    split_g_err = float((g_split - g_u1).abs().max().item())
    _require(abs(float(e_rep.item()) - float(e_u1.item())) <= 1e-12 and rep_g_err <= 1e-12, "Rep E/G invariance fail")
    _require(abs(float(e_split.item()) - float(e_u1.item())) <= 1e-12 and split_g_err <= 1e-12, "Split-weight E/G invariance fail")

    return {
        "skewed_prior_0_100_lam1": skewed_results,
        "zero_weight_with_nonzero_slope_d20_d30": {
            "E_fp64": float(ezw64.item()), "grad_fp64": gzw64.tolist(), "grad_fp32": gzw32.tolist(), "weights": mzw64["weights_b0"],
        },
        "fp64_internal_reduction_1_2_lam_1p01e4": {
            "cancellation_free_truth": exp_1_2, "E_fp64": float(e12_64.item()), "E_fp32": float(e12_32.item()),
            "abs_err_fp64": abs(float(e12_64.item()) - exp_1_2), "abs_err_fp32": abs(float(e12_32.item()) - exp_1_2),
            "fp32_uses_fp64_internal_reduction_and_priors": True,
        },
        "switching_boundary_checks": switch_checks,
        "equal_energy_distinct_gradient_cauchy": {"E": float(e_eq.item()), "atom1_grad_norm": float(g_eq[1].norm().item()), "atom2_grad_norm": float(g_eq[2].norm().item()), "branches": m_eq["branches_used"]},
        "edge_cases_and_rejections": {
            "true_fp64_raw_sum_overflow_1e308_log_norm_safe": True,
            "single_candidate_pass": True, "d0_zero_grad_pass": True, "rejections": rejections,
            "rep_grad_max_err": rep_g_err, "split_weight_grad_max_err": split_g_err,
        },
        "multi_atom_K5_sum_all6_samples_homomer": {
            "all6_per_item_E_max_err": max_per_item_e_err, "all6_per_item_G_max_err": max_per_item_g_err,
            "K5_sum_abs_err": sum_err, "intra_residue_grad_spread": intra_res_spread,
            "fp64_fd_max_abs_err": fd_m64_err, "fp32_fd_max_abs_err": fd_m32_err,
            "homomer_copy_swap_e_err": swap_e_err, "homomer_copy_swap_g_err": swap_g_err,
            "caller_schema_note": "Helper supports arbitrary K; production callers enforce complete required group-ID set, index bounds, mask shapes, and heavy-atom maps.",
        },
        "part_1a1_pass": True,
    }


def run_part_1a2_b_rigid_tests() -> Dict[str, Any]:
    rng = np.random.default_rng(171)
    x_grp = torch.tensor(rng.normal(scale=6.0, size=(12, 3)), dtype=torch.float64)
    g_all = [torch.arange(12, dtype=torch.long)]

    # 1. Pure translation, pure torque, exact raw-byte zero-force identity (no xbar+(x-xbar) drift!)
    f_trans = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64).unsqueeze(0).expand_as(x_grp)
    x_tr, m_tr = stage1_b_rigid_x0_update(x_grp, -f_trans, g_all, alpha_t=2.0, alpha_w=2.0, cap_t=10.0, cap_rad=1.0)
    tr_err = float(((x_tr - x_grp) - 2.0 * f_trans).abs().max().item())
    _require(tr_err <= 1e-12 and m_tr["groups_b0"][0]["dw_norm_rad"] <= 1e-12, "Pure trans fail")

    f_couple = torch.zeros_like(x_grp); f_couple[0, 1] = 1.0; f_couple[1, 1] = -1.0
    x_tq, m_tq = stage1_b_rigid_x0_update(x_grp, -f_couple, g_all, alpha_t=2.0, alpha_w=2.0, cap_t=10.0, cap_rad=1.0)
    com_shift_tq = float((x_tq.mean(dim=0) - x_grp.mean(dim=0)).norm().item())
    _require(com_shift_tq <= 1e-12 and m_tq["groups_b0"][0]["dw_norm_rad"] > 1e-4, "Pure torque fail")

    x_z, _ = stage1_b_rigid_x0_update(x_grp, torch.zeros_like(x_grp), g_all, alpha_t=5.0, alpha_w=5.0)
    _require(x_z.contiguous().numpy().tobytes() == x_grp.contiguous().numpy().tobytes(), "Zero-force raw-byte identity fail")

    # 2. Group validation (disjoint, unique, full-coverage) & cap==0 / cap<0 rejection!
    val_rejections = {}
    for vname, fn_bad in [
        ("overlapping_groups", lambda: stage1_b_rigid_x0_update(x_grp, torch.zeros_like(x_grp), [torch.arange(0, 7), torch.arange(6, 12)], 1.0, 1.0)),
        ("dup_in_group", lambda: stage1_b_rigid_x0_update(x_grp, torch.zeros_like(x_grp), [torch.tensor([0, 0, 1])], 1.0, 1.0, require_full_coverage=False)),
        ("incomplete_coverage", lambda: stage1_b_rigid_x0_update(x_grp, torch.zeros_like(x_grp), [torch.arange(0, 10)], 1.0, 1.0, require_full_coverage=True)),
        ("negative_cap_t", lambda: stage1_b_rigid_x0_update(x_grp, torch.zeros_like(x_grp), g_all, 1.0, 1.0, cap_t=-1.0)),
    ]:
        got = False
        try:
            fn_bad()
        except ValueError:
            got = True
        _require(got, f"Rigid validation {vname} did not raise ValueError")
        val_rejections[vname] = True
    # cap==0 returns exact zero step (no pass-through!)
    x_c0, m_c0 = stage1_b_rigid_x0_update(x_grp, -f_trans, g_all, alpha_t=2.0, alpha_w=2.0, cap_t=0.0, cap_rad=0.0)
    _require(x_c0.contiguous().numpy().tobytes() == x_grp.contiguous().numpy().tobytes() and m_c0["groups_b0"][0]["dt_clipped"], "cap==0 failed to zero step")

    # 3. Single-point, collinear, AND near-degenerate WITH explicit non-zero torque along truncated axis (Codex #1 §172.3!)
    x_1pt = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    x_1pt_out, m_1pt = stage1_b_rigid_x0_update(x_1pt, -torch.tensor([[0.5, 0.0, 0.0]], dtype=torch.float64), [torch.tensor([0])], 1.0, 1.0)
    _require(m_1pt["groups_b0"][0]["J_retained_rank"] == 0 and abs(float((x_1pt_out[0, 0] - 1.5).item())) <= 1e-12, "Single-point fail")

    x_ndeg = torch.tensor([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, -1e-5, 0.0]], dtype=torch.float64)
    # Apply torque purely along the truncated x-axis: r=(0, +-1e-5, 0), f=(0, 0, +-1.0) -> tau = (+2e-5, 0, 0)!
    f_trunc_axis = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=torch.float64)
    _, m_trunc_zero = stage1_b_rigid_x0_update(x_ndeg, -f_trunc_axis, [torch.arange(4)], 1.0, 1.0)
    # Apply torque along retained y-axis: r=(+-2, 0, 0), f=(0, 0, -+1) -> tau = (0, +4, 0)
    f_ret_axis = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    _, m_ret_nz = stage1_b_rigid_x0_update(x_ndeg, -f_ret_axis, [torch.arange(4)], 1.0, 0.1)
    _require(m_trunc_zero["groups_b0"][0]["J_retained_rank"] == 2 and m_trunc_zero["groups_b0"][0]["dw_norm_rad"] == 0.0, f"Truncated-axis torque NOT discarded: {m_trunc_zero}")
    _require(m_ret_nz["groups_b0"][0]["J_retained_rank"] == 2 and m_ret_nz["groups_b0"][0]["dw_norm_rad"] > 0.01, f"Retained-axis torque failed: {m_ret_nz}")

    # 4. Homodimer 2-group INDEPENDENT PER-GROUP 6-AXIS directional derivatives (3 trans + 3 rot per group!)
    c_hd = torch.tensor(rng.normal(scale=8.0, size=(20, 3)), dtype=torch.float64)
    c_hd[12:] += torch.tensor([25.0, 4.0, -3.0], dtype=torch.float64)
    res_hd = [torch.arange(0, 3), torch.arange(3, 6), torch.arange(6, 9), torch.arange(9, 12), torch.arange(12, 16), torch.arange(16, 20)]
    p_hd = torch.tensor([[0, 2, 1, 3], [4, 4, 5, 5]], dtype=torch.long)
    u_hd = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    ub_hd = torch.full((4,), 12.0, dtype=torch.float64)
    groups_hd = [torch.arange(0, 12, dtype=torch.long), torch.arange(12, 20, dtype=torch.long)]

    E0, G0, _ = stage1_residue_lse_potential(c_hd, res_hd, p_hd, u_hd, ub_hd, union_lambda=2.0)
    per_group_6axis = {}
    h_ax = 1e-6
    for g_idx, atom_idx in enumerate(groups_hd):
        xg = c_hd[atom_idx]; xbar = xg.mean(dim=0); r = xg - xbar
        gg = G0[atom_idx]
        sum_g = gg.sum(dim=0)
        sum_r_cross_g = torch.linalg.cross(r, gg, dim=-1).sum(dim=0)
        axis_rows = {}
        for a_i, ax_name in enumerate(("x", "y", "z")):
            e_a = torch.zeros(3, dtype=torch.float64); e_a[a_i] = 1.0
            # Translation along e_a (other group strictly fixed!)
            tangent_t = e_a.unsqueeze(0).expand_as(xg)
            inner_t = float((gg * tangent_t).sum().item())
            ana_t = float(sum_g[a_i].item())
            cp = c_hd.clone(); cm = c_hd.clone()
            cp[atom_idx] = xg + h_ax * e_a; cm[atom_idx] = xg - h_ax * e_a
            fd_t = float((stage1_residue_lse_potential(cp, res_hd, p_hd, u_hd, ub_hd, 2.0)[0] - stage1_residue_lse_potential(cm, res_hd, p_hd, u_hd, ub_hd, 2.0)[0]).item()) / (2.0 * h_ax)
            ana_t_err = abs(inner_t - ana_t); fd_t_err = abs(fd_t - ana_t)
            _require(ana_t_err <= 1e-12 and fd_t_err <= 1e-6, f"Group {g_idx} trans_{ax_name} fail: ana={ana_t_err}, fd={fd_t_err}")

            # Rotation about xbar along e_a: tangent vector at atom i is e_a x r_i
            tangent_r = torch.linalg.cross(e_a.unsqueeze(0).expand_as(r), r, dim=-1)
            inner_r = float((gg * tangent_r).sum().item())
            ana_r = float(sum_r_cross_g[a_i].item())  # gg . (e_a x r) = e_a . (r x gg)!
            Rp = _rodrigues_so3_f64(+h_ax * e_a); Rm = _rodrigues_so3_f64(-h_ax * e_a)
            cp = c_hd.clone(); cm = c_hd.clone()
            cp[atom_idx] = xbar + (r @ Rp.T); cm[atom_idx] = xbar + (r @ Rm.T)
            fd_r = float((stage1_residue_lse_potential(cp, res_hd, p_hd, u_hd, ub_hd, 2.0)[0] - stage1_residue_lse_potential(cm, res_hd, p_hd, u_hd, ub_hd, 2.0)[0]).item()) / (2.0 * h_ax)
            ana_r_err = abs(inner_r - ana_r); fd_r_err = abs(fd_r - ana_r)
            _require(ana_r_err <= 1e-12 and fd_r_err <= 1e-6, f"Group {g_idx} rot_{ax_name} fail: ana={ana_r_err}, fd={fd_r_err}")
            axis_rows[ax_name] = {"trans_ana_err": ana_t_err, "trans_fd_err": fd_t_err, "rot_ana_err": ana_r_err, "rot_fd_err": fd_r_err}
        per_group_6axis[f"group_{g_idx}"] = axis_rows

    # Merged direction, finite descent, intra-group distance invariance, SE(3) equivariance, cap bounds, zero bypass
    x_plus, m_plus = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=h_ax, alpha_w=h_ax, cap_t=1e9, cap_rad=1e9)
    x_minus, _ = stage1_b_rigid_x0_update(c_hd, -G0, groups_hd, alpha_t=h_ax, alpha_w=h_ax, cap_t=1e9, cap_rad=1e9)
    dE_merged_fd = float((stage1_residue_lse_potential(x_plus, res_hd, p_hd, u_hd, ub_hd, 2.0)[0] - stage1_residue_lse_potential(x_minus, res_hd, p_hd, u_hd, ub_hd, 2.0)[0]).item()) / (2.0 * h_ax)
    dE_merged_ana = -sum(gd["analytic_quad_form"] for gd in m_plus["groups_b0"])
    _require(dE_merged_ana < -1e-4 and abs(dE_merged_fd - dE_merged_ana) <= 1e-6, "Merged direction fail")

    x_step, _ = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=4.0, alpha_w=4.0, cap_t=1.5, cap_rad=0.08)
    E_step = float(stage1_residue_lse_potential(x_step, res_hd, p_hd, u_hd, ub_hd, 2.0)[0].item())
    intra_pp_err = float((torch.cdist(x_step[:12], x_step[:12]) - torch.cdist(c_hd[:12], c_hd[:12])).abs().max().item())
    intra_rna_err = float((torch.cdist(x_step[12:], x_step[12:]) - torch.cdist(c_hd[12:], c_hd[12:])).abs().max().item())
    _require(E_step < float(E0.item()) and intra_pp_err <= 1e-12 and intra_rna_err <= 1e-12, "Descent / intra-group dist fail")

    R_se3 = _rodrigues_so3_f64(torch.tensor([0.4, -0.7, 0.5], dtype=torch.float64)); t_se3 = torch.tensor([11.0, -5.0, 3.0], dtype=torch.float64)
    c_se3 = (c_hd @ R_se3.T) + t_se3
    _, G_se3, _ = stage1_residue_lse_potential(c_se3, res_hd, p_hd, u_hd, ub_hd, 2.0)
    x_step_se3, _ = stage1_b_rigid_x0_update(c_se3, G_se3, groups_hd, alpha_t=4.0, alpha_w=4.0, cap_t=1.5, cap_rad=0.08)
    se3_err = float((x_step_se3 - ((x_step @ R_se3.T) + t_se3)).abs().max().item())
    _require(se3_err <= 1e-12, "SE(3) equiv fail")

    _, m_big = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, 1e4, 1e4, cap_t=1.5, cap_rad=0.08)
    _, m_sml = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, 1e-4, 1e-4, cap_t=1.5, cap_rad=0.08)
    _require(all(g["dt_clipped"] and abs(g["dt_norm_A"] - 1.5) <= 1e-12 and g["dw_clipped"] and abs(g["dw_norm_rad"] - 0.08) <= 1e-12 for g in m_big["groups_b0"]), "Upper cap fail")
    _require(all((not g["dt_clipped"]) and (not g["dw_clipped"]) for g in m_sml["groups_b0"]), "Lower cap fail")
    x_byp, m_byp = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, 0.0, 0.0)
    _require(m_byp["bypassed"] and x_byp.contiguous().numpy().tobytes() == c_hd.contiguous().numpy().tobytes(), "Zero bypass fail")

    return {
        "pure_translation_err": tr_err, "pure_torque_com_shift": com_shift_tq, "zero_force_raw_bytes_identical": True,
        "validation_and_cap0_checks": {"rejections": val_rejections, "cap0_zeroes_step_pass": True},
        "truncated_axis_torque_discarded": {"truncated_axis_dw_rad": m_trunc_zero["groups_b0"][0]["dw_norm_rad"], "retained_axis_dw_rad": m_ret_nz["groups_b0"][0]["dw_norm_rad"]},
        "per_group_independent_6axis_derivatives": per_group_6axis,
        "merged_descent_direction": {"dE_ana": dE_merged_ana, "dE_fd": dE_merged_fd, "abs_err": abs(dE_merged_fd - dE_merged_ana)},
        "homodimer_step_descent": {"E_before": float(E0.item()), "E_after": E_step, "intra_PP_max_err": intra_pp_err, "intra_RNA_max_err": intra_rna_err},
        "se3_equivariance_max_abs_err": se3_err, "cap_boundaries_pass": True, "zero_coeff_bypass_bytes_identical": True,
        "part_1a2_pass": True,
    }


def _check_tensor_bytes(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    _require(a.shape == b.shape and a.dtype == b.dtype and bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item()), f"Meta/finite mismatch on {label}")
    _require(a.contiguous().numpy().tobytes() == b.contiguous().numpy().tobytes(), f"Raw bytes mismatch on {label}")


def _run_native_parity_case(sched: torch.Tensor, ch_sz: Optional[int], seed: int, check_active: bool) -> Dict[str, Any]:
    N_atom, N_tok = 6, 6
    feat_dummy = {"atom_to_token_idx": torch.arange(N_atom, dtype=torch.long)}
    s_in_dummy = torch.zeros((2, N_tok, 4), dtype=torch.float32)  # batch_shape = (2,)
    n_steps = int(sched.shape[0] - 1)
    n_chunks = 1 if ch_sz is None else (5 // ch_sz + (5 % ch_sz != 0))

    def _dummy_denoise(x_noisy, t_hat_noise_level, **kwargs):
        return 0.75 * x_noisy + 0.05 * t_hat_noise_level[..., None, None]

    # Directly capture REAL native centre_random_augmentation inputs/outputs, denoise inputs/outputs, and draw order!
    native_calls = 0
    native_pre_aug: List[torch.Tensor] = []
    native_x_aug: List[torch.Tensor] = []
    native_xnoisy: List[torch.Tensor] = []
    native_that: List[torch.Tensor] = []
    native_x0: List[torch.Tensor] = []
    draw_events: List[str] = []
    raw_randns: List[torch.Tensor] = []
    raw_rots: List[torch.Tensor] = []

    def _counting_denoise(x_noisy, t_hat_noise_level, **kwargs):
        nonlocal native_calls
        native_calls += 1
        native_xnoisy.append(x_noisy.detach().clone())
        native_that.append(t_hat_noise_level.detach().clone())
        out = _dummy_denoise(x_noisy, t_hat_noise_level, **kwargs)
        native_x0.append(out.detach().clone())
        return out

    orig_randn = torch.randn
    orig_urot = ptx_utils.uniform_random_rotation
    orig_gen_aug = ptx_gen.centre_random_augmentation

    def _rec_randn(*args, **kwargs):
        t = orig_randn(*args, **kwargs)
        raw_randns.append(t.detach().clone())
        draw_events.append(f"randn:{tuple(t.shape)}")
        return t

    def _rec_urot(N_sample=1):
        r = orig_urot(N_sample=N_sample)
        raw_rots.append(r.detach().clone())
        draw_events.append(f"rot:{N_sample}")
        return r

    def _rec_gen_aug(x_input_coords, N_sample=1, **kwargs):
        native_pre_aug.append(x_input_coords.detach().clone())
        out = orig_gen_aug(x_input_coords=x_input_coords, N_sample=N_sample, **kwargs)
        native_x_aug.append(out.squeeze(dim=-3).to(s_in_dummy.dtype).detach().clone())
        return out

    torch.randn = _rec_randn
    ptx_utils.uniform_random_rotation = _rec_urot
    ptx_gen.centre_random_augmentation = _rec_gen_aug
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        native_final = ptx_gen.sample_diffusion(
            denoise_net=_counting_denoise, input_feature_dict=feat_dummy,
            s_inputs=s_in_dummy, s_trunk=s_in_dummy, z_trunk=s_in_dummy, pair_z=s_in_dummy, p_lm=s_in_dummy, c_l=s_in_dummy,
            noise_schedule=sched, N_sample=5, gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5,
            diffusion_chunk_size=ch_sz, guidance_configs={"enable": False},
        )
    finally:
        torch.randn = orig_randn
        ptx_utils.uniform_random_rotation = orig_urot
        ptx_gen.centre_random_augmentation = orig_gen_aug

    _require(native_calls == n_steps * n_chunks, f"Native call count {native_calls} != {n_steps * n_chunks}")
    _require(len(raw_rots) == n_chunks * n_steps and len(raw_randns) == n_chunks * (1 + 2 * n_steps), "Draw count mismatch")

    # Verify interleaved order per chunk: init_randn, then per step: rot, trans_randn, churn_randn (even when gamma==0!)
    tape: Dict[str, Any] = {"chunks": []}
    r_ptr, rot_ptr, ev_ptr = 0, 0, 0
    for c_i in range(n_chunks):
        c_n = 5 if ch_sz is None else (ch_sz if c_i < n_chunks - 1 else 5 - c_i * ch_sz)
        _require(draw_events[ev_ptr] == f"randn:(2, {c_n}, 6, 3)", f"Init event mismatch: {draw_events[ev_ptr]}")
        ev_ptr += 1
        init_z = raw_randns[r_ptr]; r_ptr += 1
        st_list = []
        for _ in range(n_steps):
            _require(draw_events[ev_ptr] == f"rot:{2 * c_n}", f"Rot event mismatch: {draw_events[ev_ptr]}")
            _require(draw_events[ev_ptr + 1] == f"randn:(2, {c_n}, 1, 3)", f"Trans event mismatch: {draw_events[ev_ptr + 1]}")
            _require(draw_events[ev_ptr + 2] == f"randn:(2, {c_n}, 6, 3)", f"Churn event mismatch: {draw_events[ev_ptr + 2]}")
            ev_ptr += 3
            rot_m = raw_rots[rot_ptr].reshape(2, c_n, 1, 3, 3); rot_ptr += 1
            tr_v = raw_randns[r_ptr]; r_ptr += 1
            ch_z = raw_randns[r_ptr]; r_ptr += 1
            st_list.append({"rot": rot_m, "trans": tr_v, "churn_z": ch_z})
        tape["chunks"].append({"init_z": init_z, "steps": st_list})
    _require(ev_ptr == len(draw_events), "Unconsumed draw events")

    # Replay all 3 zero arms verifying torch RNG, numpy RNG, 0 rot calls, and exact step-by-step bytes vs native!
    for arm_lbl, mode_arg in (("Base", "Base"), ("B_atom_mu0", "B_atom"), ("B_rigid_alpha0", "B_rigid")):
        tr_arm: List[Dict[str, Any]] = []
        arm_calls = 0
        rot_calls_replay = 0

        def _arm_denoise(x_noisy, t_hat_noise_level, **kwargs):
            nonlocal arm_calls
            arm_calls += 1
            return _dummy_denoise(x_noisy, t_hat_noise_level, **kwargs)

        def _count_urot(N_sample=1):
            nonlocal rot_calls_replay
            rot_calls_replay += 1
            return orig_urot(N_sample=N_sample)

        ptx_utils.uniform_random_rotation = _count_urot
        try:
            torch.manual_seed(9999); np.random.seed(9999)
            t_rng_before = torch.get_rng_state().clone()
            np_rng_before = np.random.get_state()[1].tobytes()
            arm_final = stage1_minimal_b_sample_diffusion(
                denoise_net=_arm_denoise, input_feature_dict=feat_dummy,
                s_inputs=s_in_dummy, s_trunk=s_in_dummy, z_trunk=s_in_dummy, pair_z=s_in_dummy, p_lm=s_in_dummy, c_l=s_in_dummy,
                noise_schedule=sched, N_sample=5, diffusion_chunk_size=ch_sz,
                mode=mode_arg, mu_atom=0.0, alpha_t=0.0, alpha_w=0.0, recorded_tape=tape, trace_out=tr_arm,
            )
            t_rng_after = torch.get_rng_state().clone()
            np_rng_after = np.random.get_state()[1].tobytes()
        finally:
            ptx_utils.uniform_random_rotation = orig_urot

        _require(t_rng_before.numpy().tobytes() == t_rng_after.numpy().tobytes(), f"Torch RNG changed in {arm_lbl}")
        _require(np_rng_before == np_rng_after and rot_calls_replay == 0, f"NumPy RNG or rot calls changed in {arm_lbl}")
        _require(arm_calls == native_calls, f"Call count mismatch in {arm_lbl}")
        _check_tensor_bytes(arm_final, native_final, f"{arm_lbl}/final")

        idx_call = 0
        for c_rec in tr_arm:
            _require(len(c_rec["steps"]) == n_steps, "Step count mismatch")
            for st_rec in c_rec["steps"]:
                _check_tensor_bytes(st_rec["pre_aug_x"], native_pre_aug[idx_call], f"{arm_lbl}/pre_aug/{idx_call}")
                _check_tensor_bytes(st_rec["x_aug"], native_x_aug[idx_call], f"{arm_lbl}/x_aug/{idx_call}")
                _check_tensor_bytes(st_rec["x_noisy"], native_xnoisy[idx_call], f"{arm_lbl}/x_noisy/{idx_call}")
                _check_tensor_bytes(st_rec["t_hat"], native_that[idx_call], f"{arm_lbl}/t_hat/{idx_call}")
                _check_tensor_bytes(st_rec["x0"], native_x0[idx_call], f"{arm_lbl}/x0/{idx_call}")
                idx_call += 1
        _require(idx_call == native_calls, "Step trace index mismatch")

    active_summary = None
    if check_active:
        res_6 = [torch.tensor([i], dtype=torch.long) for i in range(6)]
        p_6 = torch.tensor([[0, 1], [3, 4]], dtype=torch.long)
        u_6 = torch.tensor([0, 1], dtype=torch.long)
        ub_6 = torch.tensor([12.0, 12.0], dtype=torch.float32)
        groups_6 = [torch.tensor([0, 1, 2], dtype=torch.long), torch.tensor([3, 4, 5], dtype=torch.long)]

        def _pot6(x0_t):
            e, g, _ = stage1_residue_lse_potential(x0_t, res_6, p_6, u_6, ub_6, union_lambda=2.0)
            return e, g

        expected_flags = [is_guidance_step_active(float((sched[i] * (1.8 if sched[i + 1] > 1.0 else 1.0)).item())) for i in range(n_steps)]
        for m_act in ("B_atom", "B_rigid"):
            tr_a: List[Dict[str, Any]] = []
            _ = stage1_minimal_b_sample_diffusion(
                _dummy_denoise, feat_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy,
                sched, N_sample=5, diffusion_chunk_size=ch_sz, mode=m_act, mu_atom=2.0, alpha_t=2.0, alpha_w=2.0,
                potential_fn=_pot6, rigid_groups=groups_6, recorded_tape=tape, trace_out=tr_a, store_step_tensors=False,
            )
            # Check ALL chunks (not just chunk 0!)
            _require(len(tr_a) == n_chunks, "Chunk trace len mismatch")
            for c_rec in tr_a:
                flags = [s["step_active"] for s in c_rec["steps"]]
                _require(flags == expected_flags, f"Active window mismatch in {m_act} chunk {c_rec['chunk_idx']}")
                _require(all(s["delta_x0_norm"] == 0.0 for s in c_rec["steps"] if not s["step_active"]), f"Non-zero delta on inactive step in {m_act}")
                _require(any(s["delta_x0_norm"] > 0.0 for s in c_rec["steps"] if s["step_active"]), f"Zero delta on active steps in {m_act}")
        active_summary = {"all_chunks_verified": True, "n_active_steps": sum(expected_flags), "n_inactive_steps": n_steps - sum(expected_flags)}

    return {
        "n_steps": n_steps, "n_chunks": n_chunks, "batch_shape": [2], "n_samples": 5,
        "native_batch_calls": native_calls,
        "sample_steps_per_batch_element": n_steps * 5,
        "total_sample_steps_across_batch2": 2 * n_steps * 5,
        "interleaved_rot_trans_churn_order_and_gamma0_churn_verified": True,
        "torch_and_numpy_rng_unchanged_and_0_rot_calls_on_replay": True,
        "all_3_zero_arms_all_steps_preaug_xaug_xnoisy_that_x0_final_bytes_identical": True,
        "active_window_all_chunks": active_summary,
    }


def run_part_1a3_schedule_and_native_sample_diffusion_parity() -> Dict[str, Any]:
    # 1. Exact FP32 tensor arithmetic for default 200-step Protenix schedule (matching generator.py!)
    ns200 = ptx_gen.InferenceNoiseScheduler()(N_step=200, device=torch.device("cpu"), dtype=torch.float32)
    _require(tuple(ns200.shape) == (201,) and float(ns200[-1].item()) == 0.0, "200-step schedule mismatch")
    active_steps, tail_zero_churn, t_hat_fp32 = [], [], []
    for i in range(200):
        c_last, c_now = ns200[i], ns200[i + 1]
        gamma = float(0.8) if c_now > 1.0 else 0.0
        th_t = c_last * (gamma + 1.0)
        th_v = float(th_t.item())
        t_hat_fp32.append(th_v)
        if is_guidance_step_active(th_v, LOCKED_T_STOP_A, LOCKED_T_MAX_A):
            active_steps.append(i)
        if i >= 160 and gamma == 0.0:
            tail_zero_churn.append(i)
    _require(active_steps == list(range(90, 160)) and len(active_steps) == 70, "Expected 90..159 (70)")
    _require(tail_zero_churn == list(range(160, 200)) and len(tail_zero_churn) == 40, "Expected 160..199 (40)")

    f32_2_up = float(np.nextafter(np.float32(2.0), np.float32(np.inf)))
    f32_165_up = float(np.nextafter(np.float32(165.0), np.float32(np.inf)))
    boundary_tests = {
        "t_2p0_exact_off": not is_guidance_step_active(2.0),
        "t_nextafter_2p0_on": is_guidance_step_active(f32_2_up),
        "t_165p0_exact_on": is_guidance_step_active(165.0),
        "t_nextafter_165p0_off": not is_guidance_step_active(f32_165_up),
    }
    _require(all(boundary_tests.values()), "Boundary tests failed")

    # 2. Native sample_diffusion parity on BOTH 6-step AND FULL 200-step (ns200) across chunk=None (6 / 200 calls) & chunk=2 (18 / 600 calls)!
    sched6 = torch.tensor([150.0, 80.0, 20.0, 5.0, 1.5, 0.4, 0.0], dtype=torch.float32)
    res_6_full = _run_native_parity_case(sched6, ch_sz=None, seed=1701, check_active=True)
    res_6_ch2 = _run_native_parity_case(sched6, ch_sz=2, seed=1702, check_active=True)
    res_200_full = _run_native_parity_case(ns200, ch_sz=None, seed=1703, check_active=True)
    res_200_ch2 = _run_native_parity_case(ns200, ch_sz=2, seed=1704, check_active=True)
    _require(res_6_full["native_batch_calls"] == 6 and res_6_ch2["native_batch_calls"] == 18, "6-step call counts mismatch")
    _require(res_200_full["native_batch_calls"] == 200 and res_200_ch2["native_batch_calls"] == 600, "200-step call counts mismatch")

    return {
        "default_200step_fp32_tensor_schedule": {
            "t_hat_89": t_hat_fp32[89], "t_hat_90": t_hat_fp32[90],
            "t_hat_159": t_hat_fp32[159], "t_hat_160": t_hat_fp32[160],
            "active_step_indices": [90, 159], "n_active_steps": 70,
            "tail_zero_churn_indices": [160, 199], "n_tail_steps": 40,
            "boundary_float_tests": boundary_tests,
        },
        "native_sample_diffusion_parity": {
            "sched6_chunk_None": res_6_full,
            "sched6_chunk_2": res_6_ch2,
            "full_ns200_chunk_None": res_200_full,
            "full_ns200_chunk_2": res_200_ch2,
        },
        "scope_note": "CPU FP32 dummy-denoiser parity only; real model weights and H800 GPU byte parity remain unverified until Sub-Stage 1C.",
        "part_1a3_pass": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Stage-1 Sub-Stage 1A-Synth v2 (Zero-Data CPU Synthetic Gate)")
    ap.add_argument("--out_json", type=str, required=True, help="Output deterministic JSON path")
    args = ap.parse_args()

    s0_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_CLOSURE_NOTE_v1.md")
    p1_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md")
    a11_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md")
    e12_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md")
    _require(s0_sha == STAGE0_CLOSURE_SHA and p1_sha == STAGE1_PRELOCK_V1_SHA and a11_sha == STAGE1_ADDENDUM_V11_SHA and e12_sha == STAGE1_ERRATA_V12_SHA, "Governing SHA mismatch")

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE1A_SYNTH_V2" in str(exc)
    _require(net_blocked, "Network block self-check failed")

    p1 = run_part_1a1_upgraded_lse_tests()
    p2 = run_part_1a2_b_rigid_tests()
    p3 = run_part_1a3_schedule_and_native_sample_diffusion_parity()

    report = {
        "schema": "phase5_card4_stage1a_synth_audit_v2",
        "evidentiary_upper_bound": (
            "Synthetic CPU checks describe ONLY the listed constructed inputs, library versions, dtypes, and tolerances. "
            "Passing finite synthetic checks does NOT prove universal correctness, real-target gains, H800 GPU parity, or cross-target robustness."
        ),
        "governing_documents": {
            "stage0_closure_note_v1_sha256": s0_sha,
            "stage1_prelock_v1_sha256": p1_sha,
            "stage1_addendum_v1_1_sha256": a11_sha,
            "stage1_errata_v1_2_sha256": e12_sha,
            "precedence": "errata_v1.2 > addendum_v1.1 > prelock_v1",
        },
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__)),
            "uid": os.getuid(), "gid": os.getgid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "network_hard_blocked_before_import": net_blocked,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "gpu_used": False,
            "real_weights_or_data_loaded": False,
            "external_wallclock_note": "External whole-process wallclock is recorded separately in stage1a_synth_v2_external_timing.json.",
        },
        "data_whitelist": [],
        "code_dependencies": _collect_local_protenix_deps(),
        "part_1a_1_upgraded_lse_residue_potential": p1,
        "part_1a_2_b_rigid_6dof_gate": p2,
        "part_1a_3_schedule_and_native_sample_diffusion_parity": p3,
        "STAGE1A_SYNTH_V2_PASS": True,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"STAGE1A_SYNTH_V2_PASS=TRUE uid={os.getuid()} n_ptx_deps={report['code_dependencies']['n_imported_local_protenix_modules']} out_sha={out_sha}")


if __name__ == "__main__":
    main()
