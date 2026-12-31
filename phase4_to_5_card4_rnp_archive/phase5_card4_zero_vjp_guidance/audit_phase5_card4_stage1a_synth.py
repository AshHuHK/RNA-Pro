#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-1 Sub-Stage 1A-Synth:
Isolated Zero-Data CPU Synthetic Gate for Minimal B (B_atom Primary + B_rigid Exploratory).

Governing Documents:
- PHASE5_CARD4_STAGE0_CLOSURE_NOTE_v1.md (56ff0c313b822e662af2ad151307ab3ebb36fb44db9445abe208c9c1222d3ed9)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md (a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md (185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7)

Strict Boundaries:
- Runs ONLY in the `protenix` conda env as UID/GID 65534 (nobody), CUDA_VISIBLE_DEVICES='', network hard-blocked.
- ZERO real targets, ZERO real sequences/MSAs, ZERO real weights, ZERO manifests, ZERO refs opened (`data_whitelist = []`).
- ZERO modifications to installed `Protenix/`.
- Purely synthetic math/tensor/dummy-denoiser checks; finite checks prove ONLY listed inputs, versions, dtypes, and tolerances.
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

import numpy as np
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

# Pre-locked Stage-1 Minimal B constants
LOCKED_D_MAX_A = 12.0
LOCKED_CAUCHY_K = 2.0
LOCKED_CAUCHY_DELTA_A = 4.0
LOCKED_UNION_LAMBDA = 2.0
LOCKED_T_STOP_A = 2.0
LOCKED_T_MAX_A = 165.0
LOCKED_TINY_LAM_THRESH = 1e-4
LOCKED_RIGID_REL_SVD_TOL = 1e-6


def _block_network() -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE1A_SYNTH")
    socket.socket = _deny  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"STAGE1A_SYNTH_ASSERTION_FAILED: {msg}")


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

def _cauchy_excess_and_deriv_f64(
    dists: torch.Tensor,
    upper: torch.Tensor,
    k: float = LOCKED_CAUCHY_K,
    delta: float = LOCKED_CAUCHY_DELTA_A,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Matched-slope Cauchy excess penalty in FP64:
      r = max(0, d - upper)
      phi(r) = (k * delta / 2) * log1p((r/delta)^2)
      phi'(r) = k * (r/delta) / (1 + (r/delta)^2) for d > upper, else 0.
    """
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
    """Single-group weighted LogSumExp reduction strictly in FP64 on active positive-weight support.
    Inputs:
      eg_f64: [M_g] non-negative finite FP64 energies for group g
      pw_f64: [M_g] finite >= 0 FP64 raw weights (zero-support dropped BEFORE taking m = min e!)
    Returns:
      (E_g scalar FP64, full_weights [M_g] FP64 with 0 on zero-support entries, branch_tag)
    """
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
    # High-precision log normalization immune to raw sum overflow (e.g. weights ~ 1e300)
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
            # Explicit equal-energy branch (covers |g|=1 like 9ZIF, single positive weight, and all-satisfied e==0)
            Eg = m_min
            w_pos = p
            branch = "equal_energy"
        elif lam * spread < tiny_lam_thresh:
            # Tiny-lambda regime: |sum p_k expm1(-lam*(e_k - m))| < 1e-4 << 1 -> cancellation-free & safe from rounding to -1!
            shifted = -lam * (e_pos - m_min)
            w_expm1 = (p * torch.expm1(shifted)).sum()
            Eg = m_min - torch.log1p(w_expm1) / lam
            w_pos = torch.softmax(log_p + shifted, dim=0)
            branch = "tiny_lambda_expm1"
        else:
            # Regular / large regime: stabilized log-weighted LSE (handles skewed priors like (1e-19, 1) cleanly!)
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
    """Stage-1 Minimal B scalar potential E(x_0) = sum_{g=1..K} E_g(x_0) (EXACT SUM across groups; NEVER averaged across g or batch/sample!).
    Uses unweighted heavy-atom residue centroids xbar_r = mean_{a in A_r} x_a, exact chain rule dE/dx_a = (1/|A_r|) dE/dxbar_r.
    Internal group normalization & LSE reduction run strictly in FP64, then cast back to caller dtype.
    Returns `(E [lead_shape], +grad_E [lead_shape, N_atom, 3], meta)`.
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

    # Compute residue heavy-atom centroids in FP64: [B, N_res, 3]
    flat_c = coords.reshape(-1, n_atoms, 3).to(torch.float64)
    B = flat_c.shape[0]
    n_res = len(res_atom_indices)
    res_sizes = []
    centroids_list = []
    for r_idx, a_idx in enumerate(res_atom_indices):
        _require(a_idx.numel() > 0, f"Empty heavy-atom set for residue {r_idx}")
        res_sizes.append(int(a_idx.numel()))
        centroids_list.append(flat_c[:, a_idx, :].mean(dim=1))  # [B, 3]
    centroids = torch.stack(centroids_list, dim=1)  # [B, N_res, 3]

    # Pairwise residue-centroid distances in FP64: [B, M]
    ri_idx, rj_idx = pair_res_index[0], pair_res_index[1]
    diff = centroids[:, ri_idx, :] - centroids[:, rj_idx, :]  # [B, M, 3]
    dists = torch.sqrt((diff ** 2).sum(dim=-1))               # [B, M]
    # Safe unit vector: d == 0 -> exact zero unit_vec (prevents 0/0!)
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

    # Broadcast active_mask to [B, M]
    if active_mask is None:
        am_flat = torch.ones((B, n_pairs), dtype=torch.bool, device=device)
    else:
        am_t = active_mask.to(dtype=torch.bool, device=device)
        if am_t.ndim == 1:
            am_flat = am_t.unsqueeze(0).expand(B, n_pairs)
        else:
            am_flat = am_t.reshape(B, n_pairs)

    uniq_groups = torch.unique(union_index, sorted=True).tolist()
    total_E_f64 = torch.zeros((B,), dtype=torch.float64, device=device)
    weights_f64 = torch.zeros((B, n_pairs), dtype=torch.float64, device=device)
    branches_used: List[str] = []

    for b_i in range(B):
        for g_val in uniq_groups:
            g_sel = (union_index == g_val)
            g_act = g_sel & am_flat[b_i]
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

    # Exact chain rule: dE/dxbar_r via index_add_ (accumulates duplicate endpoints cleanly!), then dE/dx_a = (1/|A_r|) dE/dxbar_r
    coeff_pair = (weights_f64 * de_dr).unsqueeze(-1) * unit_vec  # [B, M, 3]
    grad_cent = torch.zeros_like(centroids)                      # [B, N_res, 3]
    for b_i in range(B):
        grad_cent[b_i].index_add_(0, ri_idx, coeff_pair[b_i])
        grad_cent[b_i].index_add_(0, rj_idx, -coeff_pair[b_i])

    grad_atoms_f64 = torch.zeros_like(flat_c)
    for r_idx, a_idx in enumerate(res_atom_indices):
        per_atom_g = grad_cent[:, r_idx, :].unsqueeze(1) / float(res_sizes[r_idx])  # [B, 1, 3]
        # Accumulate in case of overlapping/duplicate atom definitions across groups
        grad_atoms_f64.index_add_(1, a_idx, per_atom_g.expand(B, res_sizes[r_idx], 3))

    out_E = total_E_f64.to(orig_dtype).reshape(lead_shape)
    out_G = grad_atoms_f64.to(orig_dtype).reshape(coords.shape)
    return out_E, out_G, {
        "internal_reduction_dtype": "torch.float64",
        "output_dtype": str(orig_dtype),
        "n_groups_total": len(uniq_groups),
        "weights_b0": [float(x) for x in weights_f64[0].tolist()],
        "branches_used": sorted(set(branches_used)),
    }


# =============================================================================
# Part 1A-2: B_rigid 6-DOF Group-Rigid Update (Exact J^+ & Rodrigues SO(3))
# =============================================================================

def _cap_vector_norm(vec: torch.Tensor, max_norm: float) -> Tuple[torch.Tensor, bool]:
    """Proportional vector norm cap with safe zero-vector bypass."""
    nrm = float(torch.linalg.norm(vec).item())
    if nrm == 0.0 or max_norm <= 0.0 or nrm <= max_norm:
        return vec, False
    return vec * (float(max_norm) / nrm), True


def _rodrigues_so3_f64(omega: torch.Tensor) -> torch.Tensor:
    """Exact proper SO(3) rotation matrix exp([omega]_x) in FP64 (det = +1)."""
    theta = float(torch.linalg.norm(omega).item())
    I3 = torch.eye(3, dtype=torch.float64, device=omega.device)
    if theta == 0.0:
        return I3
    u = omega / theta
    ux, uy, uz = float(u[0].item()), float(u[1].item()), float(u[2].item())
    K = torch.tensor([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=torch.float64, device=omega.device)
    # Use small-angle Taylor when theta < 1e-7 for full FP64 accuracy
    if theta < 1e-7:
        s_t = 1.0 - (theta ** 2) / 6.0
        c_t = 0.5 - (theta ** 2) / 24.0
        return I3 + (theta * s_t) * K + ((theta ** 2) * c_t) * (K @ K)
    return I3 + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def stage1_b_rigid_x0_update(
    x0: torch.Tensor,
    grad_e: torch.Tensor,
    rigid_groups: Sequence[torch.Tensor],
    alpha_t: float,
    alpha_w: float,
    cap_t: float = 1.5,
    cap_rad: float = 0.08,
    rel_svd_tol: float = LOCKED_RIGID_REL_SVD_TOL,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Apply exact 6-DOF group-rigid update driven by f = -grad_e on each group G_c (in FP64, cast back to x0.dtype).
    Strictly bypasses when alpha_t == 0 and alpha_w == 0 (bit-identical return).
    NOTE: Due to SVD truncation, proportional capping, and finite Rodrigues rotation, the composite step is
    NOT an exact linear orthogonal projection; exact intra-group rigidity holds ONLY for this single x0 update.
    """
    if alpha_t == 0.0 and alpha_w == 0.0:
        return x0, {"bypassed": True}

    orig_dtype = x0.dtype
    lead_shape = x0.shape[:-2]
    n_atoms = x0.shape[-2]
    flat_x = x0.reshape(-1, n_atoms, 3).to(torch.float64).clone()
    flat_f = (-grad_e).reshape(-1, n_atoms, 3).to(torch.float64)
    B = flat_x.shape[0]
    I3 = torch.eye(3, dtype=torch.float64, device=x0.device)

    diag_groups: List[Dict[str, Any]] = []
    for b_i in range(B):
        for g_idx, atom_idx in enumerate(rigid_groups):
            n_g = int(atom_idx.numel())
            _require(n_g > 0, f"Empty rigid group {g_idx}")
            xg = flat_x[b_i, atom_idx, :]  # [n_g, 3]
            fg = flat_f[b_i, atom_idx, :]  # [n_g, 3]
            xbar = xg.mean(dim=0)          # [3]
            r = xg - xbar                  # [n_g, 3]

            # Translation direction v_c = mean(f) (units: energy/A)
            v_c = fg.mean(dim=0)
            # Net torque tau_c = sum(r_i x f_i) (units: energy)
            tau_c = torch.linalg.cross(r, fg, dim=-1).sum(dim=0)
            # Rigid inertia tensor J_c = sum(||r_i||^2 I - r_i r_i^T) (units: A^2)
            r_sq = (r ** 2).sum(dim=-1)
            J_c = r_sq.sum() * I3 - (r.T @ r)
            # Symmetric eigendecomposition / SVD in FP64
            U, S, Vh = torch.linalg.svd(J_c)
            s1 = float(S[0].item())
            if s1 == 0.0:
                retained_rank = 0
                w_c = torch.zeros(3, dtype=torch.float64, device=x0.device)
            else:
                keep = S > (float(rel_svd_tol) * s1)
                retained_rank = int(keep.sum().item())
                inv_s = torch.where(keep, 1.0 / torch.where(keep, S, torch.ones_like(S)), torch.zeros_like(S))
                # J^+ tau = V diag(inv_s) U^T tau (strictly in retained singular subspace!)
                w_c = Vh.T @ (inv_s * (U.T @ tau_c))

            dt_raw = float(alpha_t) * v_c
            dw_raw = float(alpha_w) * w_c
            dt, dt_clipped = _cap_vector_norm(dt_raw, cap_t)
            dw, dw_clipped = _cap_vector_norm(dw_raw, cap_rad)
            R = _rodrigues_so3_f64(dw)
            det_R = float(torch.linalg.det(R).item())
            _require(abs(det_R - 1.0) <= 1e-12, f"Non-proper Rodrigues det={det_R}")

            xg_new = xbar + dt + (r @ R.T)
            flat_x[b_i, atom_idx, :] = xg_new
            if b_i == 0:
                diag_groups.append({
                    "group_idx": g_idx, "n_atoms": n_g, "J_sigma1": s1, "J_retained_rank": retained_rank,
                    "dt_norm_A": float(torch.linalg.norm(dt).item()), "dw_norm_rad": float(torch.linalg.norm(dw).item()),
                    "dt_clipped": dt_clipped, "dw_clipped": dw_clipped, "det_R": det_R,
                    "analytic_quad_form": float((n_g * (v_c ** 2).sum() + torch.dot(tau_c, w_c)).item()),
                })

    return flat_x.to(orig_dtype).reshape(x0.shape), {"bypassed": False, "groups_b0": diag_groups}


# =============================================================================
# Part 1A-3: Production Protenix-v2 Zero-VJP Sampler Matching Native sample_diffusion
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
    mode: str = "Base",  # "Base", "B_atom", "B_rigid"
    mu_atom: float = 0.0,
    alpha_t: float = 0.0,
    alpha_w: float = 0.0,
    t_stop: float = LOCKED_T_STOP_A,
    t_max: float = LOCKED_T_MAX_A,
    potential_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    rigid_groups: Optional[Sequence[torch.Tensor]] = None,
    recorded_tape: Optional[Dict[str, Any]] = None,
    trace_out: Optional[List[Dict[str, Any]]] = None,
) -> torch.Tensor:
    """Production Stage-1 Minimal B sampler matching unmodified Protenix/protenix/model/generator.py
    (outer chunk, inner step, utils.py unmasked centering + rot_vec_mul FP32 + churn draw even when gamma=0).
    - Zero-arm bypass (`mode=='Base'`, or `mu_atom==0` for B_atom, or `alpha_t==alpha_w==0` for B_rigid):
      executes exact native Euler with zero extra RNG calls and bit-for-bit identical tensors!
    - Denoiser runs strictly under `torch.no_grad()` (ZERO neural VJP).
    """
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
        # Exact reproduction of protenix/model/utils.py L55-90 using recorded native (rot, trans)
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
            trace_out.append({"chunk_idx": chunk_idx, "init_x": x_l.detach().clone(), "steps": []})

        for step_i, (c_tau_last, c_tau) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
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
                    x_noisy=x_noisy,
                    t_hat_noise_level=t_hat,
                    input_feature_dict=input_feature_dict,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    pair_z=pair_z,
                    p_lm=p_lm,
                    c_l=c_l,
                    chunk_size=None,
                    inplace_safe=False,
                    enable_efficient_fusion=False,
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
                trace_out[-1]["steps"].append({
                    "step_i": step_i,
                    "t_hat_val": float(t_hat_scalar.item()),
                    "step_active": step_active,
                    "delta_x0_norm": delta_norm,
                    "x_aug": x_aug.detach().clone(),
                    "x_noisy": x_noisy.detach().clone(),
                    "t_hat": t_hat.detach().clone(),
                    "x0": x_denoised.detach().clone(),
                    "x_next": x_l.detach().clone(),
                })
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

    # 1. Codex #1 §168.3.4 / §170.3.3 skewed-prior exact truth on (0, 100)@lam=1 (linear penalty so e=(0,100)!)
    # d1 = 12.0 -> e1 = 0.0; d2 = 112.0 -> e2 = 100.0
    c_0_100 = torch.tensor([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [112.0, 0.0, 0.0]], dtype=torch.float64)
    skewed_results = {}
    for pname, pw_list, exp_E, exp_w0 in (
        ("prior_0_1", [0.0, 1.0], 100.0, 0.0),
        ("prior_1e-19_1", [1e-19, 1.0], 43.74911676688687, 1.0),  # exp(-100) << 1e-19 -> p0 dominates softmax!
    ):
        pw_t = torch.tensor(pw_list, dtype=torch.float64)
        e64, g64, m64 = stage1_residue_lse_potential(c_0_100, res_single, p_2, u_2, ub_12, union_lambda=1.0, penalty="linear", k=1.0, pair_weights=pw_t)
        e32, g32, m32 = stage1_residue_lse_potential(c_0_100.float(), res_single, p_2, u_2, ub_12.float(), union_lambda=1.0, penalty="linear", k=1.0, pair_weights=pw_t)
        err64 = abs(float(e64.item()) - exp_E)
        err32 = abs(float(e32.item()) - exp_E)
        _require(err64 <= 1e-12 and err32 <= 1e-5, f"Skewed prior {pname} mismatch: e64={e64.item()}, e32={e32.item()}, exp={exp_E}")
        if pname == "prior_0_1":
            # Zero-support entry MUST get exact 0.0 weight and exact 0.0 gradient!
            _require(m64["weights_b0"][0] == 0.0 and float(g64[1].abs().max().item()) == 0.0, "Zero-support non-zero weight/grad")
            _require(abs(float(g64[2, 0].item()) - (-1.0)) <= 1e-12, "Active unit grad mismatch on prior_0_1")
        skewed_results[pname] = {
            "expected_E": exp_E, "E_fp64": float(e64.item()), "abs_err_fp64": err64,
            "E_fp32": float(e32.item()), "abs_err_fp32": err32,
            "weights_fp64": m64["weights_b0"], "atom1_grad_norm_fp64": float(g64[1].norm().item()),
            "atom2_grad_norm_fp64": float(g64[2].norm().item()), "branches": m64["branches_used"],
        }

    # 2. Codex #1 §170.3.3 precision test: (1, 2) equal prior at lam=0.000101 (internal FP64 vs naive FP32 1.50014865)
    c_1_2 = torch.tensor([[0.0, 0.0, 0.0], [13.0, 0.0, 0.0], [-14.0, 0.0, 0.0]], dtype=torch.float64)
    lam_101 = 0.000101
    exp_1_2 = 1.0 - math.log(0.5 * (1.0 + math.exp(-lam_101))) / lam_101
    e12_64, g12_64, m12_64 = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=lam_101, penalty="linear", k=1.0)
    e12_32, g12_32, m12_32 = stage1_residue_lse_potential(c_1_2.float(), res_single, p_2, u_2, ub_12.float(), union_lambda=lam_101, penalty="linear", k=1.0)
    _require(abs(float(e12_64.item()) - exp_1_2) <= 1e-12 and abs(float(e12_32.item()) - exp_1_2) <= 1e-6, f"Precision test (1,2)@1.01e-4 fail: {e12_64.item()}, {e12_32.item()}")

    # 3. Switching boundary continuity & FD across lam in {0, 1e-8, 0.99e-4, 1e-4, 1.01e-4, 2.0} on (1,2) (spread=1)
    switch_checks = {}
    for lv in (0.0, 1e-8, 0.99e-4, 1e-4, 1.01e-4, 2.0):
        ev, gv, mv = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=lv, penalty="linear", k=1.0)
        fdv = _central_fd_grad_1a(lambda c: stage1_residue_lse_potential(c, res_single, p_2, u_2, ub_12, union_lambda=lv, penalty="linear", k=1.0)[0], c_1_2, h=1e-6)
        fd_err = float((gv - fdv).abs().max().item())
        _require(fd_err <= 1e-6, f"Switch FD fail lam={lv}: err={fd_err}")
        switch_checks[f"lam_{lv}"] = {"E": float(ev.item()), "fd_err_fp64": fd_err, "branches": mv["branches_used"], "weights": mv["weights_b0"]}
    # Verify smooth continuity across 0.99e-4 -> 1e-4 -> 1.01e-4 (no jump!)
    _require(abs(switch_checks["lam_9.9e-05"]["E"] - switch_checks["lam_0.0001"]["E"]) < 1e-5, "Jump at tiny->regular boundary")
    _require(abs(switch_checks["lam_0.0001"]["E"] - switch_checks["lam_0.000101"]["E"]) < 1e-5, "Jump above boundary")

    # 4. Equal-energy distinct-gradient branch (Codex #1 §170.3.2): e=(4.0, 4.0) at lam=2.0, prior (0.3, 0.7) -> w=(0.3, 0.7)!
    c_eq = torch.tensor([[0.0, 0.0, 0.0], [16.0, 0.0, 0.0], [0.0, 16.0, 0.0]], dtype=torch.float64)
    pw_eq = torch.tensor([0.3, 0.7], dtype=torch.float64)
    e_eq, g_eq, m_eq = stage1_residue_lse_potential(c_eq, res_single, p_2, u_2, ub_12, union_lambda=2.0, penalty="cauchy", k=2.0, delta=4.0, pair_weights=pw_eq)
    exp_e_eq = 4.0 * math.log(2.0)  # r=4, Cauchy k=2, delta=4 -> phi(4)=4*ln(2), phi'(4)=1.0
    _require(m_eq["branches_used"] == ["equal_energy"] and abs(float(e_eq.item()) - exp_e_eq) <= 1e-12, "Equal-energy branch fail")
    _require(abs(float(g_eq[1].norm().item()) - 0.3) <= 1e-12 and abs(float(g_eq[2].norm().item()) - 0.7) <= 1e-12, f"Equal-energy grad distribution fail: g1={g_eq[1]}, g2={g_eq[2]}")

    # 5. Single-candidate |g|=1 (9ZIF case), d<=12 satisfied, d==0 zero-grad, non-finite & empty rejections, raw-weight overflow (1e300)
    e_s1, g_s1, m_s1 = stage1_residue_lse_potential(c_eq[:2], res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), union_lambda=2.0)
    _require(m_s1["branches_used"] == ["equal_energy"] and abs(float(e_s1.item()) - exp_e_eq) <= 1e-12 and abs(float(g_s1[1, 0].item()) - 1.0) <= 1e-12, "|g|=1 fail")
    c_d0 = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    e_d0, g_d0, _ = stage1_residue_lse_potential(c_d0, res_single[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([12.0], dtype=torch.float64), union_lambda=2.0)
    _require(float(e_d0.item()) == 0.0 and float(g_d0.abs().max().item()) == 0.0, "d==0 zero-grad fail")
    # Overflowing raw weights [1e300, 1e300] normalized cleanly in log space!
    e_ov, g_ov, m_ov = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=2.0, penalty="linear", k=1.0, pair_weights=torch.tensor([1e300, 1e300], dtype=torch.float64))
    e_u1, _, _ = stage1_residue_lse_potential(c_1_2, res_single, p_2, u_2, ub_12, union_lambda=2.0, penalty="linear", k=1.0, pair_weights=torch.tensor([1.0, 1.0], dtype=torch.float64))
    _require(abs(float(e_ov.item()) - float(e_u1.item())) <= 1e-12, "Log-weight overflow normalization fail")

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

    # 6. Multi-atom residue centroids + K=5 SUM check + per-sample distinct masks + shared endpoints + homomer copy swap + FP64 & FP32 FD!
    rng = np.random.default_rng(170)
    # 7 residues with varying heavy-atom counts: P0(4), P1(5), P2(3) [copy A], P3(4), P4(5) [copy B], R0(6), R1(5) -> 32 atoms total
    res_lens = [4, 5, 3, 4, 5, 6, 5]
    res_atoms = []
    cur = 0
    for rl in res_lens:
        res_atoms.append(torch.arange(cur, cur + rl, dtype=torch.long))
        cur += rl
    c_multi = torch.tensor(rng.normal(scale=18.0, size=(2, 3, cur, 3)), dtype=torch.float64)
    # 5 restraint groups: g0 (homomer P0/P3 vs R0), g1 (homomer P1/P4 vs R1), g2 (shared endpoint P0 vs R1), g3 (P2 vs R0), g4 (P2 vs R1)
    p_m = torch.tensor([[0, 3, 1, 4, 0, 2, 2], [5, 5, 6, 6, 6, 5, 6]], dtype=torch.long)
    u_m = torch.tensor([0, 0, 1, 1, 2, 3, 4], dtype=torch.long)
    ub_m = torch.full((7,), 12.0, dtype=torch.float64)
    # Per-sample distinct masks across [2, 3, 7] (note: keep >=1 active per group for required check, plus optional test with group dropped)
    am_distinct = torch.ones((2, 3, 7), dtype=torch.bool)
    am_distinct[0, 1, 1] = False  # sample (0,1) masks copy B of g0
    am_distinct[1, 2, 2] = False  # sample (1,2) masks copy A of g1

    E_m64, G_m64, _ = stage1_residue_lse_potential(c_multi, res_atoms, p_m, u_m, ub_m, union_lambda=2.0, penalty="cauchy", active_mask=am_distinct)
    # Verify exact SUM across K=5 groups (not mean!) on sample (0,0)
    e_sum_check = 0.0
    for gv in range(5):
        sel = u_m == gv
        eg_i, _, _ = stage1_residue_lse_potential(c_multi[0, 0], res_atoms, p_m[:, sel], u_m[sel], ub_m[sel], union_lambda=2.0, penalty="cauchy")
        e_sum_check += float(eg_i.item())
    sum_err = abs(float(E_m64[0, 0].item()) - e_sum_check)
    _require(sum_err <= 1e-12, f"Sum across K=5 groups mismatch: {sum_err}")

    # Verify uniform intra-residue gradient (dE/dx_a identical for all atoms in residue r!) & FP64/FP32 FD on sample (0,1)
    intra_res_spread = max(
        float((G_m64[0, 1, a_idx] - G_m64[0, 1, a_idx[0:1]]).abs().max().item()) for a_idx in res_atoms
    )
    _require(intra_res_spread <= 1e-15, f"Intra-residue gradient not uniform: {intra_res_spread}")
    fd_m64 = _central_fd_grad_1a(
        lambda c: stage1_residue_lse_potential(c, res_atoms, p_m, u_m, ub_m, union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[0, 1])[0],
        c_multi[0, 1], h=1e-6,
    )
    fd_m64_err = float((G_m64[0, 1] - fd_m64).abs().max().item())
    E_m32, G_m32, _ = stage1_residue_lse_potential(c_multi[0, 1].float(), res_atoms, p_m, u_m, ub_m.float(), union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[0, 1])
    fd_m32 = _central_fd_grad_1a(
        lambda c: stage1_residue_lse_potential(c, res_atoms, p_m, u_m, ub_m.float(), union_lambda=2.0, penalty="cauchy", active_mask=am_distinct[0, 1])[0],
        c_multi[0, 1].float(), h=1e-3,
    )
    fd_m32_err = float((G_m32 - fd_m32).abs().max().item())
    _require(fd_m64_err <= 1e-6 and fd_m32_err <= 1e-3, f"Multi-atom FD fail: fp64={fd_m64_err}, fp32={fd_m32_err}")

    # Homomer copy swap equivariance (swap P0<->P3 and P1<->P4 on sample (0,0) for g0 & g1)
    c_s0 = c_multi[0, 0].clone()
    c_sw = c_s0.clone()
    c_sw[res_atoms[0]] = c_s0[res_atoms[3]]; c_sw[res_atoms[3]] = c_s0[res_atoms[0]]
    c_sw[res_atoms[1]] = c_s0[res_atoms[4]]; c_sw[res_atoms[4]] = c_s0[res_atoms[1]]
    p_hom = p_m[:, :4]; u_hom = u_m[:4]; ub_hom = ub_m[:4]
    eh0, gh0, _ = stage1_residue_lse_potential(c_s0, res_atoms, p_hom, u_hom, ub_hom, union_lambda=2.0)
    ehs, ghs, _ = stage1_residue_lse_potential(c_sw, res_atoms, p_hom, u_hom, ub_hom, union_lambda=2.0)
    gh0_sw = gh0.clone()
    gh0_sw[res_atoms[0]] = gh0[res_atoms[3]]; gh0_sw[res_atoms[3]] = gh0[res_atoms[0]]
    gh0_sw[res_atoms[1]] = gh0[res_atoms[4]]; gh0_sw[res_atoms[4]] = gh0[res_atoms[1]]
    swap_e_err = abs(float(ehs.item()) - float(eh0.item()))
    swap_g_err = float((ghs - gh0_sw).abs().max().item())
    _require(swap_e_err <= 1e-12 and swap_g_err <= 1e-12, f"Homomer swap fail: e={swap_e_err}, g={swap_g_err}")

    # Full-group replication & partial split-weight invariance
    p_rep = torch.cat([p_2, p_2], dim=1); u_rep = torch.zeros(4, dtype=torch.long); ub_rep = torch.full((4,), 12.0, dtype=torch.float64)
    e_rep, _, _ = stage1_residue_lse_potential(c_1_2, res_single, p_rep, u_rep, ub_rep, union_lambda=2.0, penalty="linear", k=1.0)
    p_split = torch.tensor([[0, 0, 0], [1, 2, 2]], dtype=torch.long)
    e_split, _, _ = stage1_residue_lse_potential(c_1_2, res_single, p_split, torch.zeros(3, dtype=torch.long), torch.full((3,), 12.0, dtype=torch.float64), union_lambda=2.0, penalty="linear", k=1.0, pair_weights=torch.tensor([1.0, 0.5, 0.5], dtype=torch.float64))
    _require(abs(float(e_rep.item()) - float(e_u1.item())) <= 1e-12 and abs(float(e_split.item()) - float(e_u1.item())) <= 1e-12, "Rep/split-weight invariance fail")

    return {
        "skewed_prior_0_100_lam1": skewed_results,
        "fp64_internal_reduction_1_2_lam_1p01e4": {
            "exact_truth": exp_1_2, "E_fp64": float(e12_64.item()), "E_fp32": float(e12_32.item()),
            "abs_err_fp64": abs(float(e12_64.item()) - exp_1_2), "abs_err_fp32": abs(float(e12_32.item()) - exp_1_2),
        },
        "switching_boundary_checks": switch_checks,
        "equal_energy_distinct_gradient_cauchy": {
            "E": float(e_eq.item()), "atom1_grad_norm": float(g_eq[1].norm().item()), "atom2_grad_norm": float(g_eq[2].norm().item()),
            "branches": m_eq["branches_used"],
        },
        "edge_cases_and_rejections": {
            "single_candidate_pass": True, "d0_zero_grad_pass": True, "log_weight_1e300_overflow_safe": True,
            "rejections": rejections, "full_rep_and_split_weight_invariant": True,
        },
        "multi_atom_K5_sum_per_sample_mask_homomer": {
            "K5_sum_abs_err": sum_err, "intra_residue_grad_spread": intra_res_spread,
            "fp64_fd_max_abs_err": fd_m64_err, "fp32_fd_max_abs_err": fd_m32_err,
            "homomer_copy_swap_e_err": swap_e_err, "homomer_copy_swap_g_err": swap_g_err,
        },
        "part_1a1_pass": True,
    }


def run_part_1a2_b_rigid_tests() -> Dict[str, Any]:
    rng = np.random.default_rng(171)
    x_grp = torch.tensor(rng.normal(scale=6.0, size=(12, 3)), dtype=torch.float64)
    g_all = [torch.arange(12, dtype=torch.long)]

    # 1. Pure translation (uniform force -> tau=0, exact translation, R=I)
    f_trans = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64).unsqueeze(0).expand_as(x_grp)
    x_tr, m_tr = stage1_b_rigid_x0_update(x_grp, -f_trans, g_all, alpha_t=2.0, alpha_w=2.0, cap_t=10.0, cap_rad=1.0)
    tr_err = float(((x_tr - x_grp) - 2.0 * f_trans).abs().max().item())
    _require(tr_err <= 1e-12 and m_tr["groups_b0"][0]["dw_norm_rad"] <= 1e-12, f"Pure trans fail: {tr_err}")

    # 2. Pure torque (equal-opposite couple -> v=0, centroid unmoved, dw != 0)
    xc = x_grp - x_grp.mean(dim=0, keepdim=True)
    f_couple = torch.zeros_like(x_grp)
    f_couple[0] = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    f_couple[1] = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)
    x_tq, m_tq = stage1_b_rigid_x0_update(x_grp, -f_couple, g_all, alpha_t=2.0, alpha_w=2.0, cap_t=10.0, cap_rad=1.0)
    com_shift_tq = float((x_tq.mean(dim=0) - x_grp.mean(dim=0)).norm().item())
    _require(com_shift_tq <= 1e-12 and m_tq["groups_b0"][0]["dw_norm_rad"] > 1e-4, f"Pure torque fail: com={com_shift_tq}")

    # 3. Zero force & zero torque -> exact identity (0.0 diff)
    x_z, _ = stage1_b_rigid_x0_update(x_grp, torch.zeros_like(x_grp), g_all, alpha_t=5.0, alpha_w=5.0)
    _require(float((x_z - x_grp).abs().max().item()) == 0.0, "Zero-force identity fail")

    # 4. Single-point (sigma1==0), collinear (rank=2), near-degenerate (sigma3 = 1e-9*sigma1 truncated!)
    x_1pt = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    x_1pt_out, m_1pt = stage1_b_rigid_x0_update(x_1pt, -torch.tensor([[0.5, 0.0, 0.0]], dtype=torch.float64), [torch.tensor([0])], alpha_t=1.0, alpha_w=1.0)
    _require(m_1pt["groups_b0"][0]["J_retained_rank"] == 0 and abs(float((x_1pt_out[0, 0] - 1.5).item())) <= 1e-12, "Single-point fail")

    x_col = torch.tensor([[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    # Force producing torque around z (valid) vs zero inertia around x
    f_col = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    _, m_col = stage1_b_rigid_x0_update(x_col, -f_col, [torch.arange(3)], alpha_t=1.0, alpha_w=0.1)
    _require(m_col["groups_b0"][0]["J_retained_rank"] == 2 and m_col["groups_b0"][0]["dw_norm_rad"] > 1e-3, f"Collinear fail: {m_col}")

    x_ndeg = torch.tensor([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, -1e-5, 0.0]], dtype=torch.float64)
    # J_xx = 2*(1e-10) = 2e-10, J_yy = J_zz = 8 -> ratio ~ 2.5e-11 < 1e-6 -> truncated to rank 2!
    _, m_ndeg = stage1_b_rigid_x0_update(x_ndeg, -torch.tensor([[0, 0, 1], [0, 0, -1], [0, 0, 0], [0, 0, 0]], dtype=torch.float64), [torch.arange(4)], alpha_t=1.0, alpha_w=0.1)
    _require(m_ndeg["groups_b0"][0]["J_retained_rank"] == 2, f"Near-degenerate truncation fail: {m_ndeg}")

    # 5. Homodimer single-group [Prot_A + Prot_B] (12 atoms) vs [RNA] (8 atoms) on real Stage-1 potential:
    # Check 6-DOF directional derivative (analytic vs central FD <= 1e-6), intra-group pairwise distance invariance (<= 1e-12),
    # SE(3) equivariance (<= 1e-12), cap boundaries, small-step descent, and zero-coeff bypass!
    c_hd = torch.tensor(rng.normal(scale=8.0, size=(20, 3)), dtype=torch.float64)
    c_hd[12:] += torch.tensor([25.0, 4.0, -3.0], dtype=torch.float64)  # RNA displaced -> active contacts!
    res_hd = [torch.arange(0, 3), torch.arange(3, 6), torch.arange(6, 9), torch.arange(9, 12), torch.arange(12, 16), torch.arange(16, 20)]
    p_hd = torch.tensor([[0, 2, 1, 3], [4, 4, 5, 5]], dtype=torch.long)  # homodimer A=(0,1), B=(2,3), RNA=(4,5)
    u_hd = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    ub_hd = torch.full((4,), 12.0, dtype=torch.float64)
    groups_hd = [torch.arange(0, 12, dtype=torch.long), torch.arange(12, 20, dtype=torch.long)]

    E0, G0, _ = stage1_residue_lse_potential(c_hd, res_hd, p_hd, u_hd, ub_hd, union_lambda=2.0)
    # Small-step 6-DOF directional derivative dE/deps|_{eps=0} = -sum_c (|G_c| ||v_c||^2 + tau_c^T J_c^+ tau_c)
    eps_fd = 1e-6
    x_plus, m_plus = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=eps_fd, alpha_w=eps_fd, cap_t=1e9, cap_rad=1e9)
    x_minus, _ = stage1_b_rigid_x0_update(c_hd, -G0, groups_hd, alpha_t=eps_fd, alpha_w=eps_fd, cap_t=1e9, cap_rad=1e9)
    Ep = float(stage1_residue_lse_potential(x_plus, res_hd, p_hd, u_hd, ub_hd, union_lambda=2.0)[0].item())
    Em = float(stage1_residue_lse_potential(x_minus, res_hd, p_hd, u_hd, ub_hd, union_lambda=2.0)[0].item())
    dE_fd = (Ep - Em) / (2.0 * eps_fd)
    dE_ana = -sum(gd["analytic_quad_form"] for gd in m_plus["groups_b0"])
    dir6_err = abs(dE_fd - dE_ana)
    _require(dE_ana < -1e-4 and dir6_err <= 1e-6, f"6-DOF directional deriv fail: fd={dE_fd}, ana={dE_ana}, err={dir6_err}")

    # Finite step: energy decreases AND intra-group pairwise distances (including A<->B PP distances!) preserved <= 1e-12!
    x_step, m_step = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=4.0, alpha_w=4.0, cap_t=1.5, cap_rad=0.08)
    E_step = float(stage1_residue_lse_potential(x_step, res_hd, p_hd, u_hd, ub_hd, union_lambda=2.0)[0].item())
    _require(E_step < float(E0.item()), f"Small-step descent fail: {E_step} >= {E0.item()}")
    pd_prot_before = torch.cdist(c_hd[:12], c_hd[:12])
    pd_prot_after = torch.cdist(x_step[:12], x_step[:12])
    pd_rna_before = torch.cdist(c_hd[12:], c_hd[12:])
    pd_rna_after = torch.cdist(x_step[12:], x_step[12:])
    intra_pp_err = float((pd_prot_after - pd_prot_before).abs().max().item())
    intra_rna_err = float((pd_rna_after - pd_rna_before).abs().max().item())
    _require(intra_pp_err <= 1e-12 and intra_rna_err <= 1e-12, f"Intra-group distance distortion: pp={intra_pp_err}, rna={intra_rna_err}")

    # Global SE(3) equivariance of B_rigid update
    R_se3 = _rodrigues_so3_f64(torch.tensor([0.4, -0.7, 0.5], dtype=torch.float64))
    t_se3 = torch.tensor([11.0, -5.0, 3.0], dtype=torch.float64)
    c_hd_se3 = (c_hd @ R_se3.T) + t_se3
    _, G_se3, _ = stage1_residue_lse_potential(c_hd_se3, res_hd, p_hd, u_hd, ub_hd, union_lambda=2.0)
    x_step_se3, _ = stage1_b_rigid_x0_update(c_hd_se3, G_se3, groups_hd, alpha_t=4.0, alpha_w=4.0, cap_t=1.5, cap_rad=0.08)
    se3_equiv_err = float((x_step_se3 - ((x_step @ R_se3.T) + t_se3)).abs().max().item())
    _require(se3_equiv_err <= 1e-12, f"B_rigid SE(3) equivariance fail: {se3_equiv_err}")

    # Cap boundary checks: huge alpha triggers exact caps (1.5 A, 0.08 rad); tiny alpha unclipped!
    _, m_big = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=1e4, alpha_w=1e4, cap_t=1.5, cap_rad=0.08)
    _, m_sml = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=1e-4, alpha_w=1e-4, cap_t=1.5, cap_rad=0.08)
    _require(all(g["dt_clipped"] and abs(g["dt_norm_A"] - 1.5) <= 1e-12 and g["dw_clipped"] and abs(g["dw_norm_rad"] - 0.08) <= 1e-12 for g in m_big["groups_b0"]), "Upper cap fail")
    _require(all((not g["dt_clipped"]) and (not g["dw_clipped"]) for g in m_sml["groups_b0"]), "Below cap fail")

    # Zero-coefficient bypass exact raw bytes
    x_byp, m_byp = stage1_b_rigid_x0_update(c_hd, G0, groups_hd, alpha_t=0.0, alpha_w=0.0)
    _require(m_byp["bypassed"] and x_byp.contiguous().numpy().tobytes() == c_hd.contiguous().numpy().tobytes(), "B_rigid zero bypass fail")

    return {
        "pure_translation_err": tr_err,
        "pure_torque_com_shift": com_shift_tq,
        "zero_force_identity_pass": True,
        "degenerate_ranks": {"single_pt": 0, "collinear": 2, "near_degenerate_truncated": 2},
        "homodimer_6dof_directional_deriv": {"dE_analytic": dE_ana, "dE_fd": dE_fd, "abs_err": dir6_err},
        "homodimer_step_descent": {"E_before": float(E0.item()), "E_after": E_step, "intra_homodimer_PP_dist_max_err": intra_pp_err, "intra_rna_dist_max_err": intra_rna_err},
        "se3_equivariance_max_abs_err": se3_equiv_err,
        "cap_boundaries_pass": True,
        "zero_coeff_bypass_bytes_identical": True,
        "part_1a2_pass": True,
    }


def run_part_1a3_schedule_and_native_sample_diffusion_parity() -> Dict[str, Any]:
    # 1. Default 200-step Protenix InferenceNoiseScheduler verification (exact steps 90..159 = 70 active, 160..199 = 40 tail)
    ns200 = ptx_gen.InferenceNoiseScheduler()(N_step=200, device=torch.device("cpu"), dtype=torch.float32)
    _require(tuple(ns200.shape) == (201,) and float(ns200[-1].item()) == 0.0, "200-step schedule shape mismatch")
    active_steps = []
    tail_zero_churn = []
    t_hat_vals = []
    for i in range(200):
        cl, cn = float(ns200[i].item()), float(ns200[i + 1].item())
        g = 0.8 if cn > 1.0 else 0.0
        th = cl * (1.0 + g)
        t_hat_vals.append(th)
        if is_guidance_step_active(th, LOCKED_T_STOP_A, LOCKED_T_MAX_A):
            active_steps.append(i)
        if i >= 160 and g == 0.0:
            tail_zero_churn.append(i)
    _require(active_steps == list(range(90, 160)) and len(active_steps) == 70, f"Expected active 90..159 (70), got {active_steps[:3]}..{active_steps[-3:]} ({len(active_steps)})")
    _require(tail_zero_churn == list(range(160, 200)) and len(tail_zero_churn) == 40, "Expected tail 160..199 (40)")

    # Exact float32 boundary tests around 2.0 (OFF) and 165.0 (ON)
    f32_2_up = float(np.nextafter(np.float32(2.0), np.float32(np.inf)))
    f32_165_up = float(np.nextafter(np.float32(165.0), np.float32(np.inf)))
    boundary_tests = {
        "t_2p0_exact_off": not is_guidance_step_active(2.0),
        "t_nextafter_2p0_on": is_guidance_step_active(f32_2_up),
        "t_165p0_exact_on": is_guidance_step_active(165.0),
        "t_nextafter_165p0_off": not is_guidance_step_active(f32_165_up),
    }
    _require(all(boundary_tests.values()), f"Boundary tests failed: {boundary_tests}")

    # 2. Direct head-to-head byte parity against REAL unmodified protenix.model.generator.sample_diffusion (TFG disabled)!
    # Use a 6-step schedule spanning high (>165), mid active (2<t<=165), and tail zero-churn (gamma=0, c_tau=0)
    sched6 = torch.tensor([150.0, 80.0, 20.0, 5.0, 1.5, 0.4, 0.0], dtype=torch.float32)  # step0 t_hat=270(OFF), step1=144(ON), step2=36(ON), step3=9(ON), step4=1.5(OFF,gamma=0), step5=0.4(OFF,gamma=0)
    N_atom, N_tok = 6, 6
    feat_dummy = {"atom_to_token_idx": torch.arange(N_atom, dtype=torch.long)}
    s_in_dummy = torch.zeros((2, N_tok, 4), dtype=torch.float32)  # non-square batch_shape=(2,)!

    def _dummy_denoise_net(x_noisy, t_hat_noise_level, **kwargs):
        return 0.75 * x_noisy + 0.05 * t_hat_noise_level[..., None, None]

    parity_by_chunk: Dict[str, Any] = {}
    for ch_label, ch_sz in (("full_batch_chunk_None", None), ("chunk_2", 2)):
        # Capture exact native draws & denoiser inputs/outputs from UNMODIFIED sample_diffusion!
        n_chunks = 1 if ch_sz is None else (5 // ch_sz + (5 % ch_sz != 0))
        native_calls = 0
        native_x0_list: List[torch.Tensor] = []
        native_xnoisy_list: List[torch.Tensor] = []
        native_that_list: List[torch.Tensor] = []
        raw_randns: List[torch.Tensor] = []
        raw_rots: List[torch.Tensor] = []

        def _counting_denoise(x_noisy, t_hat_noise_level, **kwargs):
            nonlocal native_calls
            native_calls += 1
            native_xnoisy_list.append(x_noisy.detach().clone())
            native_that_list.append(t_hat_noise_level.detach().clone())
            out = _dummy_denoise_net(x_noisy, t_hat_noise_level, **kwargs)
            native_x0_list.append(out.detach().clone())
            return out

        orig_randn = torch.randn
        orig_urot = ptx_utils.uniform_random_rotation

        def _rec_randn(*args, **kwargs):
            t = orig_randn(*args, **kwargs)
            raw_randns.append(t.detach().clone())
            return t

        def _rec_urot(N_sample=1):
            r = orig_urot(N_sample=N_sample)
            raw_rots.append(r.detach().clone())
            return r

        torch.randn = _rec_randn
        ptx_utils.uniform_random_rotation = _rec_urot
        try:
            torch.manual_seed(1701)
            np.random.seed(1701)
            native_final = ptx_gen.sample_diffusion(
                denoise_net=_counting_denoise,
                input_feature_dict=feat_dummy,
                s_inputs=s_in_dummy, s_trunk=s_in_dummy, z_trunk=s_in_dummy, pair_z=s_in_dummy, p_lm=s_in_dummy, c_l=s_in_dummy,
                noise_schedule=sched6, N_sample=5, gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5,
                diffusion_chunk_size=ch_sz, guidance_configs={"enable": False},
            )
            rng_after_native = torch.get_rng_state().clone()
        finally:
            torch.randn = orig_randn
            ptx_utils.uniform_random_rotation = orig_urot

        # Unpack native draw stream in exact outer-chunk / inner-step order (init_z, then per step: trans, churn_z; plus rot)
        # Note: each step consumes 1 rot, 1 trans (shape [2, c_n, 1, 3]), 1 churn_z (shape [2, c_n, 6, 3]) EVEN when gamma==0!
        n_steps6 = len(sched6) - 1
        _require(len(raw_rots) == n_chunks * n_steps6, f"Expected {n_chunks * n_steps6} rots, got {len(raw_rots)}")
        _require(len(raw_randns) == n_chunks * (1 + 2 * n_steps6), f"Expected {n_chunks * (1 + 2 * n_steps6)} randns, got {len(raw_randns)}")

        tape: Dict[str, Any] = {"chunks": []}
        r_ptr, rot_ptr = 0, 0
        for c_i in range(n_chunks):
            c_n = 5 if ch_sz is None else (ch_sz if c_i < n_chunks - 1 else 5 - c_i * ch_sz)
            init_z = raw_randns[r_ptr]; r_ptr += 1
            st_list = []
            for _ in range(n_steps6):
                rot_m = raw_rots[rot_ptr].reshape(2, c_n, 1, 3, 3); rot_ptr += 1
                tr_v = raw_randns[r_ptr]; r_ptr += 1
                ch_z = raw_randns[r_ptr]; r_ptr += 1
                st_list.append({"rot": rot_m, "trans": tr_v, "churn_z": ch_z})
            tape["chunks"].append({"init_z": init_z, "steps": st_list})

        # Replay via our Stage-1 sampler in Base, B_atom(mu=0), AND B_rigid(alpha=0) — assert 0 extra RNG draws & EXACT raw byte parity!
        for arm_lbl, mode_arg in (("Base", "Base"), ("B_atom_mu0", "B_atom"), ("B_rigid_alpha0", "B_rigid")):
            tr_arm: List[Dict[str, Any]] = []
            arm_calls = 0

            def _arm_denoise(x_noisy, t_hat_noise_level, **kwargs):
                nonlocal arm_calls
                arm_calls += 1
                return _dummy_denoise_net(x_noisy, t_hat_noise_level, **kwargs)

            torch.manual_seed(9999)
            rng_before_arm = torch.get_rng_state().clone()
            arm_final = stage1_minimal_b_sample_diffusion(
                denoise_net=_arm_denoise, input_feature_dict=feat_dummy,
                s_inputs=s_in_dummy, s_trunk=s_in_dummy, z_trunk=s_in_dummy, pair_z=s_in_dummy, p_lm=s_in_dummy, c_l=s_in_dummy,
                noise_schedule=sched6, N_sample=5, diffusion_chunk_size=ch_sz,
                mode=mode_arg, mu_atom=0.0, alpha_t=0.0, alpha_w=0.0, recorded_tape=tape, trace_out=tr_arm,
            )
            rng_after_arm = torch.get_rng_state().clone()
            _require(rng_before_arm.numpy().tobytes() == rng_after_arm.numpy().tobytes(), f"Extra RNG draw inside {arm_lbl}")
            _require(arm_calls == native_calls, f"Call count mismatch: {arm_calls} != {native_calls}")
            _require(arm_final.contiguous().numpy().tobytes() == native_final.contiguous().numpy().tobytes(), f"Final bytes mismatch on {ch_label}/{arm_lbl}")
            # Step-by-step x_noisy, t_hat, x0 raw byte parity against native sample_diffusion!
            idx_call = 0
            for c_rec in tr_arm:
                for st_rec in c_rec["steps"]:
                    _require(st_rec["x_noisy"].contiguous().numpy().tobytes() == native_xnoisy_list[idx_call].contiguous().numpy().tobytes(), "x_noisy bytes mismatch")
                    _require(st_rec["t_hat"].contiguous().numpy().tobytes() == native_that_list[idx_call].contiguous().numpy().tobytes(), "t_hat bytes mismatch")
                    _require(st_rec["x0"].contiguous().numpy().tobytes() == native_x0_list[idx_call].contiguous().numpy().tobytes(), "x0 bytes mismatch")
                    idx_call += 1

        # Active window verification (B_atom mu>0 and B_rigid alpha>0 on same tape: steps 0,4,5 MUST be OFF; steps 1,2,3 MUST be ON!)
        res_6 = [torch.tensor([i], dtype=torch.long) for i in range(6)]
        p_6 = torch.tensor([[0, 1], [3, 4]], dtype=torch.long)
        u_6 = torch.tensor([0, 1], dtype=torch.long)
        ub_6 = torch.tensor([12.0, 12.0], dtype=torch.float32)
        groups_6 = [torch.tensor([0, 1, 2], dtype=torch.long), torch.tensor([3, 4, 5], dtype=torch.long)]

        def _pot6(x0_t):
            e, g, _ = stage1_residue_lse_potential(x0_t, res_6, p_6, u_6, ub_6, union_lambda=2.0)
            return e, g

        tr_batom: List[Dict[str, Any]] = []
        tr_brigid: List[Dict[str, Any]] = []
        _ = stage1_minimal_b_sample_diffusion(
            _dummy_denoise_net, feat_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy,
            sched6, N_sample=5, diffusion_chunk_size=ch_sz, mode="B_atom", mu_atom=2.0, potential_fn=_pot6, recorded_tape=tape, trace_out=tr_batom,
        )
        _ = stage1_minimal_b_sample_diffusion(
            _dummy_denoise_net, feat_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy, s_in_dummy,
            sched6, N_sample=5, diffusion_chunk_size=ch_sz, mode="B_rigid", alpha_t=2.0, alpha_w=2.0, potential_fn=_pot6, rigid_groups=groups_6, recorded_tape=tape, trace_out=tr_brigid,
        )
        for tr_act in (tr_batom, tr_brigid):
            flags = [s["step_active"] for s in tr_act[0]["steps"]]
            _require(flags == [False, True, True, True, False, False], f"Active window mismatch: {flags}")
            # Inactive steps MUST have exact 0.0 delta_x0_norm
            _require(all(s["delta_x0_norm"] == 0.0 for s in tr_act[0]["steps"] if not s["step_active"]), "Non-zero delta on inactive step!")
            _require(any(s["delta_x0_norm"] > 0.0 for s in tr_act[0]["steps"] if s["step_active"]), "Zero delta on active steps!")

        parity_by_chunk[ch_label] = {
            "n_chunks": n_chunks,
            "native_denoiser_calls_6step": native_calls,
            "projected_200step_batch_calls_N5": 200 * n_chunks,
            "projected_200step_sample_steps_N5": 200 * 5,
            "churn_drawn_on_gamma0_steps_verified": True,
            "Base_vs_native_all_steps_bytes_identical": True,
            "B_atom_mu0_vs_native_all_steps_bytes_identical": True,
            "B_rigid_alpha0_vs_native_all_steps_bytes_identical": True,
            "active_window_flags_6step": [False, True, True, True, False, False],
        }

    return {
        "default_200step_schedule_audit": {
            "n_steps": 200,
            "t_hat_89": t_hat_vals[89], "t_hat_90": t_hat_vals[90],
            "t_hat_159": t_hat_vals[159], "t_hat_160": t_hat_vals[160],
            "active_step_indices_range": [90, 159], "n_active_steps": 70,
            "tail_zero_churn_range": [160, 199], "n_tail_steps": 40,
            "boundary_float_tests": boundary_tests,
        },
        "native_sample_diffusion_cpu_fp32_parity": parity_by_chunk,
        "scope_note": "CPU FP32 dummy-denoiser parity only; real model weights and H800 GPU byte parity remain unverified until Sub-Stage 1C.",
        "part_1a3_pass": True,
    }


def main() -> None:
    _require(__debug__, "Running with python -O is forbidden")
    _block_network()
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Stage-1 Sub-Stage 1A-Synth (Zero-Data CPU Synthetic Gate)")
    ap.add_argument("--out_json", type=str, required=True, help="Output deterministic JSON path")
    args = ap.parse_args()

    uid, gid = os.getuid(), os.getgid()
    _require(uid == 65534 and gid == 65534, f"Must run as UID/GID 65534 (nobody), got {uid}:{gid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CUDA_VISIBLE_DEVICES must be empty string ''")

    s0_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_CLOSURE_NOTE_v1.md")
    p1_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md")
    a11_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md")
    _require(s0_sha == STAGE0_CLOSURE_SHA and p1_sha == STAGE1_PRELOCK_V1_SHA and a11_sha == STAGE1_ADDENDUM_V11_SHA, "Governing document SHA mismatch")

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE1A_SYNTH" in str(exc)
    _require(net_blocked, "Network block self-check failed")

    p1 = run_part_1a1_upgraded_lse_tests()
    p2 = run_part_1a2_b_rigid_tests()
    p3 = run_part_1a3_schedule_and_native_sample_diffusion_parity()

    report = {
        "schema": "phase5_card4_stage1a_synth_audit_v1",
        "evidentiary_upper_bound": (
            "Synthetic CPU checks describe ONLY the listed constructed inputs, library versions, dtypes, and tolerances. "
            "Passing finite synthetic checks does NOT prove universal correctness, real-target gains, H800 GPU parity, or cross-target robustness."
        ),
        "governing_documents": {
            "stage0_closure_note_v1_sha256": s0_sha,
            "stage1_prelock_v1_sha256": p1_sha,
            "stage1_addendum_v1_1_sha256": a11_sha,
            "precedence": "stage1_addendum_v1.1 supersedes stage1_prelock_v1 on any conflict",
        },
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__)),
            "uid": uid, "gid": gid,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "network_hard_blocked": net_blocked,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "gpu_used": False,
            "real_weights_or_data_loaded": False,
            "external_wallclock_note": "External whole-process wallclock is recorded separately in stage1a_synth_external_timing.json.",
        },
        "data_whitelist": [],
        "code_dependencies": _collect_local_protenix_deps(),
        "part_1a_1_upgraded_lse_residue_potential": p1,
        "part_1a_2_b_rigid_6dof_gate": p2,
        "part_1a_3_schedule_and_native_sample_diffusion_parity": p3,
        "STAGE1A_SYNTH_PASS": True,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"STAGE1A_SYNTH_PASS=TRUE uid={uid} n_ptx_deps={report['code_dependencies']['n_imported_local_protenix_modules']} out_sha={out_sha}")


if __name__ == "__main__":
    main()
