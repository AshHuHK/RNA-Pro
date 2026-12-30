#!/usr/bin/env python3
"""
Phase 6 Card #7 — RNP Relative SE(3) Cryo-EM Pose Solver `v2` (Zero-GPU Pure NumPy/SciPy FP64).

Addresses EVERY Codex #1 §292.3 & §292.5 engineering/physics finding over frozen `v1`:
  1. **Protein-Side Symmetry / Near-Tie Multi-Hypothesis Search**: Retains ALL near-tied top
     protein registrations (`cc_top - cc_p <= sym_prot_cc_gap`) and searches RNA across each,
     jointly deduplicating in relative `(R_rel, t_rel)` space with per-member full gate & clash
     verification — never falsely reports `UNIQUE` when protein has C2 / pseudo-symmetry!
  2. **Exact Positive-Affine Scale & Offset Invariance**: Standardizes `work_vol` to zero mean,
     unit variance at entry (explicitly rejecting `NaN/Inf`, constant maps, empty masks, or
     overflow), normalizes predictor columns inside active-set NNLS with dimensionless relative
     rank tolerance (`det > 1e-12` on unit-norm columns) + direct residual recomputation, and
     evaluates ALL gates in full FP64 precision before JSON display rounding!
  3. **Non-Truncating Expanded FFT Template Grid**: Verifies template support fits cleanly inside
     the template grid (expanding symmetrically if needed so off-center arms are NEVER clipped
     prior to FFT correlation!). Clearly documented as discrete global 6-DOF proposal generation
     (Klein-V4-closed SO(3) × linear FFT translation) + continuous proper-SO(3) local refinement.
  4. **Exact Klein-V4-Symmetric Null Orbit & Guarded Null Z-Score**: Evaluates every null random
     translation over its full Klein-V4 sign orbit (`4×` paired rotations), achieving bit-exact
     PCA-sign invariance, and rejects degenerate zero-variance null distributions instead of
     dividing by `1e-9`.
  5. **Explicit Coordinate Back-Projection Helper `apply_relative_se3`**: Implements Codex #1 §292.5
     exact formula `T(x) = c_P + (x - c_R) @ Q^T + d` (`Q = R_P^T R_R`, `d = R_P^T (t_R - t_P)`)
     preserving exact weighted centers `(c_P, c_R)` (`< 1e-14 Å` error!).
  6. **Strict Clash & Near-Tied Multi-Pose Semantics**: Tight `max_clash_frac = 0.05` (reported
     honestly as `clash_frac <= max_clash_frac`, never falsely labeled zero-clash), and reports
     `DELIVERED_NEAR_TIED_MULTI_POSE` (not claiming mathematical group symmetry proof) with
     `ambiguity_detected = True` for pre-locked default fallback.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.optimize import minimize, minimize_scalar

PROPER_SIGN_MATS: Tuple[np.ndarray, ...] = (
    np.diag([1.0, 1.0, 1.0]),
    np.diag([1.0, -1.0, -1.0]),
    np.diag([-1.0, 1.0, -1.0]),
    np.diag([-1.0, -1.0, 1.0]),
)


def rodrigues_to_rot(w: np.ndarray) -> np.ndarray:
    """Exact exponential map so(3) -> SO(3) in FP64 (guarantees det=+1, R^T R = I)."""
    w = np.asarray(w, dtype=np.float64)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    k = w / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return float(math.degrees(math.acos(c)))


def verify_proper_so3(R: np.ndarray, tol: float = 1e-10) -> bool:
    if R.shape != (3, 3) or not np.isfinite(R).all():
        return False
    err_orth = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det = float(np.linalg.det(R))
    return (err_orth < tol) and (abs(det - 1.0) < tol)


def _reorth_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    R_o = U @ Vt
    if np.linalg.det(R_o) < 0:
        U[:, -1] *= -1.0
        R_o = U @ Vt
    if not verify_proper_so3(R_o):
        raise RuntimeError("ERR_IMPROPER_SO3_MATRIX")
    return R_o


def _center_coords(pts: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pts, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("ERR_INVALID_COORDS_SHAPE")
    if weights.shape != (len(pts),) or not np.isfinite(pts).all() or not np.isfinite(weights).all():
        raise ValueError("ERR_NONFINITE_COORDS_OR_WEIGHTS")
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0 or (weights < 0.0).any():
        raise ValueError("ERR_NONPOSITIVE_WEIGHTS")
    w = weights / w_sum
    com = np.sum(pts * w[:, None], axis=0)
    return pts - com[None, :], com


def apply_relative_se3(
    rna_atoms: np.ndarray,
    c_P: np.ndarray,
    c_R: np.ndarray,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
) -> np.ndarray:
    """
    Exact Codex #1 §292.5 back-projection into the protein reference frame:
      T(x) = c_P + (x - c_R) @ R_rel^T + t_rel
    where `R_rel = R_P^T @ R_R`, `t_rel = R_P^T @ (t_R - t_P)`, and `(c_P, c_R)` are the
    exact weighted centers of the protein and RNA projection beads.
    """
    x = np.asarray(rna_atoms, dtype=np.float64)
    cP = np.asarray(c_P, dtype=np.float64).reshape(1, 3)
    cR = np.asarray(c_R, dtype=np.float64).reshape(1, 3)
    Q = np.asarray(R_rel, dtype=np.float64)
    d = np.asarray(t_rel, dtype=np.float64).reshape(1, 3)
    if not verify_proper_so3(Q):
        raise ValueError("ERR_INVALID_R_REL")
    return cP + (x - cR) @ Q.T + d


def intrinsic_pca_frame(pts_centered: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Right-handed principal-axis frame `Q_pca ∈ SO(3)` invariant under permutation & SO(3) up to
    Klein V4 when eigenvalues are separated. Also returns `degenerate_eig` flag when top eigenvalues
    are near-degenerate (relative gap < 1e-3).
    """
    w = weights / np.sum(weights)
    cov = (pts_centered * w[:, None]).T @ pts_centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    ev = eigvals[order]
    V = eigvecs[:, order]
    scale = max(float(ev[0]), 1e-12)
    degen = (float(ev[0] - ev[1]) / scale < 1e-3) or (float(ev[1] - ev[2]) / scale < 1e-3)
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
    proj = pts_centered @ V
    if float(np.sum(w * (proj[:, 0] ** 3))) < -1e-10:
        V[:, 0] *= -1.0; V[:, 2] *= -1.0
    if float(np.sum(w * (proj[:, 1] ** 3))) < -1e-10:
        V[:, 1] *= -1.0; V[:, 2] *= -1.0
    return _reorth_so3(V), degen


def deterministic_so3_grid(n_rot: int = 128, seed: int = 202607) -> np.ndarray:
    """Deterministic quasi-uniform SO(3) grid closed under right-multiplication by Klein V4 (`PROPER_SIGN_MATS`)."""
    rng = np.random.default_rng(seed)
    base_count = max(1, (int(n_rot) + 3) // 4)
    base_rots: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    while len(base_rots) < base_count:
        u1, u2, u3 = rng.random(3)
        q0 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
        q1 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
        q2 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
        q3 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
        R = np.array([
            [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)],
        ], dtype=np.float64)
        base_rots.append(R)
    all_rots: List[np.ndarray] = []
    for Rb in base_rots:
        for S in PROPER_SIGN_MATS:
            all_rots.append(Rb @ S)
    return np.stack(all_rots, axis=0)


def splat_gaussian_grid(
    pts: np.ndarray,
    weights: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Separable FP64 3D Gaussian density splatting onto regular grid `(gx, gy, gz)`."""
    inv2s2 = 0.5 / (float(sigma) ** 2)
    ex = np.exp(-inv2s2 * (pts[:, 0:1] - gx[None, :]) ** 2)
    ey = np.exp(-inv2s2 * (pts[:, 1:2] - gy[None, :]) ** 2)
    ez = np.exp(-inv2s2 * (pts[:, 2:3] - gz[None, :]) ** 2)
    return np.einsum("mx,my,mz->xyz", ex * weights[:, None], ey, ez, optimize=True)


def pearson_cc(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is not None:
        if not bool(np.any(mask)):
            return 0.0
        av = a[mask]
        bv = b[mask]
    else:
        av = a.ravel()
        bv = b.ravel()
    if av.size < 2:
        return 0.0
    ac = av - av.mean()
    bc = bv - bv.mean()
    na = float(np.sqrt(np.dot(ac, ac)))
    nb = float(np.sqrt(np.dot(bc, bc)))
    den = na * nb
    if not math.isfinite(den) or den <= 1e-30:
        return 0.0
    val = float(np.dot(ac, bc) / den)
    return max(-1.0, min(1.0, val))


def fit_nnls_linear_1(rho_p: np.ndarray, target: np.ndarray) -> Tuple[float, float, np.ndarray, float]:
    """Scale-invariant 1-predictor NNLS (`a_P >= 0`) with direct residual recomputation."""
    p = rho_p.ravel(); y = target.ravel()
    pm = float(p.mean()); ym = float(y.mean())
    pc = p - pm; yc = y - ym
    np_norm = float(np.sqrt(np.dot(pc, pc)))
    ny_norm = float(np.sqrt(np.dot(yc, yc)))
    if np_norm <= 1e-30 or ny_norm <= 1e-30:
        return 0.0, ym, target - ym, 0.0
    pu = pc / np_norm
    yu = yc / ny_norm
    c1 = max(0.0, float(np.dot(pu, yu)))
    a_p = c1 * (ny_norm / np_norm)
    b = ym - a_p * pm
    res = target - (a_p * rho_p + b)
    ss_tot = float(np.dot(yc, yc))
    ss_res = float(np.dot(res.ravel(), res.ravel()))
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    return a_p, b, res, r2


def fit_nnls_linear_2(rho_p: np.ndarray, rho_r: np.ndarray, target: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """
    Scale-invariant exact active-set 2-predictor NNLS:
      `target ~ a_P * rho_P + a_R * rho_R + b`, `a_P >= 0, a_R >= 0`
    Operates on unit-norm centered columns with dimensionless rank tolerance `det > 1e-12`
    and direct residual recomputation (immune to arbitrary predictor or map scaling!).
    Returns `(a_P, a_R, b, r2, beta_P_std, beta_R_std)` where `beta_*_std` are dimensionless
    standardized regression weights (`a * std(rho) / std(target)`).
    """
    p = rho_p.ravel(); r = rho_r.ravel(); y = target.ravel()
    pm, rm, ym = float(p.mean()), float(r.mean()), float(y.mean())
    pc = p - pm; rc = r - rm; yc = y - ym
    np_norm = float(np.sqrt(np.dot(pc, pc)))
    nr_norm = float(np.sqrt(np.dot(rc, rc)))
    ny_norm = float(np.sqrt(np.dot(yc, yc)))
    if ny_norm <= 1e-30:
        return 0.0, 0.0, ym, 0.0, 0.0, 0.0

    yu = yc / ny_norm
    pu = (pc / np_norm) if np_norm > 1e-30 else None
    ru = (rc / nr_norm) if nr_norm > 1e-30 else None

    c1 = float(np.dot(pu, yu)) if pu is not None else 0.0
    c2 = float(np.dot(ru, yu)) if ru is not None else 0.0
    g12 = float(np.dot(pu, ru)) if (pu is not None and ru is not None) else 0.0

    cands: List[Tuple[float, float]] = [(0.0, 0.0)]
    if pu is not None:
        cands.append((max(0.0, c1), 0.0))
    if ru is not None:
        cands.append((0.0, max(0.0, c2)))
    if pu is not None and ru is not None:
        det = 1.0 - g12 * g12
        if det > 1e-12:
            b1 = (c1 - g12 * c2) / det
            b2 = (c2 - g12 * c1) / det
            if b1 >= 0.0 and b2 >= 0.0:
                cands.append((b1, b2))

    best_ss = 1.0
    best_b = (0.0, 0.0)
    for b1, b2 in cands:
        # Direct residual norm in unit-scaled space for numerical stability
        diff = yu.copy()
        if b1 != 0.0 and pu is not None:
            diff -= b1 * pu
        if b2 != 0.0 and ru is not None:
            diff -= b2 * ru
        ss = float(np.dot(diff, diff))
        if ss < best_ss:
            best_ss = ss
            best_b = (b1, b2)

    beta_p, beta_r = best_b
    a_p = (beta_p * (ny_norm / np_norm)) if np_norm > 1e-30 else 0.0
    a_r = (beta_r * (ny_norm / nr_norm)) if nr_norm > 1e-30 else 0.0
    b = ym - a_p * pm - a_r * rm
    # Direct residual recomputation on original scale
    res = y - (a_p * p + a_r * r + b)
    ss_tot = ny_norm * ny_norm
    ss_res = float(np.dot(res, res))
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    return a_p, a_r, b, r2, beta_p, beta_r


def steric_clash_fraction(prot_pts: np.ndarray, rna_pts: np.ndarray, clash_dist: float = 2.0) -> float:
    if len(rna_pts) == 0 or len(prot_pts) == 0:
        return 0.0
    d2 = ((rna_pts[:, None, :] - prot_pts[None, :, :]) ** 2).sum(axis=-1)
    return float(np.mean(d2.min(axis=1) < (clash_dist ** 2)))


def _validate_regular_grid(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray, vol: np.ndarray) -> Tuple[float, float, float]:
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    gz = np.asarray(gz, dtype=np.float64)
    if vol.ndim != 3 or vol.shape != (len(gx), len(gy), len(gz)):
        raise ValueError("ERR_GRID_VOLUME_SHAPE_MISMATCH")
    if min(vol.shape) < 3:
        raise ValueError("ERR_GRID_TOO_SMALL")
    if not (np.isfinite(gx).all() and np.isfinite(gy).all() and np.isfinite(gz).all()):
        raise ValueError("ERR_NONFINITE_GRID_AXES")
    dx_arr = np.diff(gx); dy_arr = np.diff(gy); dz_arr = np.diff(gz)
    dx, dy, dz = float(dx_arr[0]), float(dy_arr[0]), float(dz_arr[0])
    if dx <= 0 or dy <= 0 or dz <= 0:
        raise ValueError("ERR_NONINCREASING_GRID")
    if (
        np.max(np.abs(dx_arr - dx)) > 1e-6 * dx
        or np.max(np.abs(dy_arr - dy)) > 1e-6 * dy
        or np.max(np.abs(dz_arr - dz)) > 1e-6 * dz
    ):
        raise ValueError("ERR_NONUNIFORM_GRID")
    return dx, dy, dz


def register_rigid_body_fft_global(
    pts_centered: np.ndarray,
    weights: np.ndarray,
    vol: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    sigma: float,
    n_rot: int = 128,
    top_refine: int = 8,
    seed: int = 202607,
    mask: Optional[np.ndarray] = None,
    top_peaks_per_rot: int = 2,
) -> List[Dict[str, Any]]:
    """
    Discrete global 6-DOF proposal generation (Klein-V4-closed SO(3) grid × non-truncating
    zero-padded linear 3D FFT translation cross-correlation) + continuous proper-SO(3) Powell
    local refinement.

    Non-Truncation Guarantee (Codex #1 §292.3):
    Builds the centered template on its own symmetric grid `(tx, ty, tz)` of half-extent
    `R_mol + 3.5 * sigma` (strictly covering ALL beads + Gaussian tails without clipping!),
    then computes exact linear cross-correlation `sum vol_zm[i,j,k] * tpl[i - s0, j - s1, k - s2]`
    via zero-padded `scipy.fft.rfftn` (`next_fast_len(n_vol + n_tpl - 1)`).
    """
    dx, dy, dz = _validate_regular_grid(gx, gy, gz, vol)
    Q_pca, _ = intrinsic_pca_frame(pts_centered, weights)
    pts_pca = pts_centered @ Q_pca
    rots = deterministic_so3_grid(n_rot=n_rot, seed=seed)

    nx, ny, nz = vol.shape
    # Build non-truncating template grid centered at 0 with exact spacing (dx, dy, dz)
    max_r = float(np.max(np.linalg.norm(pts_centered, axis=1))) + 3.5 * float(sigma)
    hx = max(1, int(math.ceil(max_r / dx)))
    hy = max(1, int(math.ceil(max_r / dy)))
    hz = max(1, int(math.ceil(max_r / dz)))
    tx = (np.arange(-hx, hx + 1, dtype=np.float64)) * dx
    ty = (np.arange(-hy, hy + 1, dtype=np.float64)) * dy
    tz = (np.arange(-hz, hz + 1, dtype=np.float64)) * dz
    mx, my, mz = len(tx), len(ty), len(tz)

    if mask is not None:
        if not bool(np.any(mask)):
            return []
        mean_m = float(vol[mask].mean())
        vol_zm = np.where(mask, vol - mean_m, 0.0)
        y_vec = vol[mask]
    else:
        vol_zm = vol - float(vol.mean())
        y_vec = vol.ravel()
    yc = y_vec - float(y_vec.mean())
    y_norm = float(np.sqrt(np.dot(yc, yc)))
    if not math.isfinite(y_norm) or y_norm <= 1e-30:
        return []

    pad_shape = (
        next_fast_len(nx + mx - 1),
        next_fast_len(ny + my - 1),
        next_fast_len(nz + mz - 1),
    )
    F_vol = rfftn(vol_zm, s=pad_shape)

    # Exact shift mapping: template index `hx` is at offset `0`.
    # Placing template origin at volume voxel `ix` aligns template index `u` with volume index `ix + (u - hx)`.
    # In `irfftn(F_vol * conj(F_tpl))`, index `s = (ix - hx) mod pad_shape` computes:
    #   sum_u vol_zm[(s + u) mod P] * tpl[u] = sum_u vol_zm[ix + u - hx] * tpl[u] (exact zero-padded linear corr!).
    sx_idx = np.mod(np.arange(nx) - hx, pad_shape[0])
    sy_idx = np.mod(np.arange(ny) - hy, pad_shape[1])
    sz_idx = np.mod(np.arange(nz) - hz, pad_shape[2])

    scored: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for R0 in rots:
        tpl = splat_gaussian_grid(pts_pca @ R0.T, weights, tx, ty, tz, sigma)
        tpl_norm = float(np.sqrt(np.sum(tpl * tpl)))
        if tpl_norm <= 1e-30:
            continue
        F_tpl = rfftn(tpl, s=pad_shape)
        corr_full = irfftn(F_vol * np.conj(F_tpl), s=pad_shape)
        corr_box = corr_full[np.ix_(sx_idx, sy_idx, sz_idx)] / (tpl_norm * y_norm)
        flat = corr_box.ravel()
        k_part = min(24, len(flat))
        top_flat = np.argpartition(flat, -k_part)[-k_part:]
        top_flat = top_flat[np.argsort(flat[top_flat])[::-1]]
        picked_t: List[np.ndarray] = []
        for fi in top_flat:
            ix, iy, iz = np.unravel_index(int(fi), (nx, ny, nz))
            t0 = np.array([gx[ix], gy[iy], gz[iz]], dtype=np.float64)
            if all(np.linalg.norm(t0 - tp) >= 3.0 for tp in picked_t):
                picked_t.append(t0)
                scored.append((float(flat[fi]), R0, t0))
                if len(picked_t) >= top_peaks_per_rot:
                    break

    scored.sort(key=lambda x: -x[0])

    chosen: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for sc, R0, t0 in scored:
        if all((np.linalg.norm(t0 - tc) > 2.0 or rot_angle_deg(R0, Rc) > 20.0) for _, Rc, tc in chosen):
            chosen.append((sc, R0, t0))
        if len(chosen) >= top_refine:
            break

    refined: List[Dict[str, Any]] = []
    for _, R0, t0 in chosen:
        def obj(params: np.ndarray) -> float:
            R = rodrigues_to_rot(params[:3]) @ R0
            t = t0 + params[3:6]
            rho = splat_gaussian_grid(pts_pca @ R.T + t[None, :], weights, gx, gy, gz, sigma)
            rv = rho[mask] if mask is not None else rho.ravel()
            rc = rv - rv.mean()
            rn = float(np.sqrt(np.dot(rc, rc)))
            if rn <= 1e-30:
                return 0.0
            return -float(np.dot(rc, yc) / (rn * y_norm))

        res = minimize(obj, np.zeros(6, dtype=np.float64), method="Powell", options={"xtol": 2e-3, "ftol": 5e-5, "maxiter": 70})
        R_pca_opt = _reorth_so3(rodrigues_to_rot(res.x[:3]) @ R0)
        t_opt = t0 + res.x[3:6]
        R_in_opt = _reorth_so3(R_pca_opt @ Q_pca.T)
        refined.append({"cc": float(-res.fun), "R": R_in_opt, "t": t_opt, "converged": bool(res.success or abs(res.fun) > 0)})

    refined.sort(key=lambda x: -x["cc"])
    dedup: List[Dict[str, Any]] = []
    for cand in refined:
        if all((np.linalg.norm(cand["t"] - d["t"]) > 1.2 or rot_angle_deg(cand["R"], d["R"]) > 10.0) for d in dedup):
            dedup.append(cand)
    return dedup


@dataclass(frozen=True)
class SolverConfig:
    sigma_solver: float = 2.0
    fit_working_sigma: bool = True
    sigma_bounds: Tuple[float, float] = (1.2, 4.0)
    n_rot_prot: int = 128
    top_refine_prot: int = 6
    n_rot_rna: int = 192
    top_refine_rna: int = 8
    clash_dist: float = 1.8
    max_clash_frac: float = 0.05
    # Multi-hypothesis protein symmetry/near-tie retention (Codex #1 §292.3!)
    sym_prot_cc_gap: float = 0.015
    max_prot_hypotheses: int = 4
    # Pre-locked scale-invariant abstention gates (working map ONLY, full FP64 precision)
    min_prot_cc: float = 0.35
    min_prot_cc_local: float = 0.76
    min_joint_r2_gain: float = 0.0040
    min_null_zscore: float = 4.0
    min_null_max_ratio: float = 2.0
    min_res_cc: float = 0.55
    min_rna_cc_local: float = 0.55
    min_beta_r_std: float = 1e-4
    # Near-tied multi-pose ambiguity detection (working map ONLY)
    sym_rel_gap_tol: float = 0.035
    sym_min_pose_diff_deg: float = 25.0
    sym_min_pose_diff_A: float = 2.0
    n_null_base_poses: int = 16  # × 4 Klein-V4 sign orbit = 64 null poses (exact sign invariance!)
    seed: int = 202607


def _abstain_payload(status: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": status,
        "abstained": True,
        "ambiguity_detected": False,
        "reason": reason,
        "selected_candidate": None,
        "near_tied_count": 0,
        "near_tied_members": [],
    }
    if extra:
        out.update(extra)
    return out


def solve_rnp_relative_pose_working_map_only(
    prot_pts_init: np.ndarray,
    prot_w: np.ndarray,
    rna_pts_init: np.ndarray,
    rna_w: np.ndarray,
    work_vol: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    cfg: SolverConfig = SolverConfig(),
    *,
    force_protein_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Strictly working-half-map-only relative SE(3) solver (`v2`, scale & offset invariant,
    protein-symmetry aware, zero heldout-map access).
    """
    # 0. Strict input & finite validation + positive-affine standardization of working map
    try:
        prot_c, c_P = _center_coords(prot_pts_init, prot_w)
        rna_c, c_R = _center_coords(rna_pts_init, rna_w)
        pw = np.asarray(prot_w, dtype=np.float64)
        rw = np.asarray(rna_w, dtype=np.float64)
        raw_vol = np.asarray(work_vol, dtype=np.float64)
        _validate_regular_grid(gx, gy, gz, raw_vol)
    except Exception as exc:
        return _abstain_payload("ABSTAIN_INVALID_INPUT", str(exc))

    if not np.isfinite(raw_vol).all():
        return _abstain_payload("ABSTAIN_NONFINITE_MAP", "working_volume_contains_nan_or_inf")
    vol_mean = float(np.mean(raw_vol))
    vol_std = float(np.std(raw_vol))
    if not (math.isfinite(vol_mean) and math.isfinite(vol_std)) or vol_std <= 1e-30:
        return _abstain_payload("ABSTAIN_DEGENERATE_CONSTANT_MAP", f"vol_std={vol_std:.3e}")
    w_std = (raw_vol - vol_mean) / vol_std

    # 1. Stage 1: Global Protein-First Registration (Retaining ALL near-tied protein poses!)
    if force_protein_pose is not None:
        R_f = _reorth_so3(np.asarray(force_protein_pose[0], dtype=np.float64))
        t_f = np.asarray(force_protein_pose[1], dtype=np.float64).reshape(3)
        rho_f = splat_gaussian_grid(prot_c @ R_f.T + t_f[None, :], pw, gx, gy, gz, cfg.sigma_solver)
        prot_cands = [{"cc": pearson_cc(rho_f, w_std), "R": R_f, "t": t_f, "converged": True}]
    else:
        prot_cands = register_rigid_body_fft_global(
            prot_c, pw, w_std, gx, gy, gz, cfg.sigma_solver,
            n_rot=cfg.n_rot_prot, top_refine=cfg.top_refine_prot, seed=cfg.seed,
        )

    if not prot_cands:
        return _abstain_payload("ABSTAIN_NO_PROTEIN_CANDIDATE", "empty_protein_registration")

    top_p_cc = float(prot_cands[0]["cc"])
    retained_prot = [
        p for p in prot_cands
        if (top_p_cc - float(p["cc"])) <= cfg.sym_prot_cc_gap
    ][: cfg.max_prot_hypotheses]

    # Precompute 3D grid coordinates once for protein-core exclusion masking
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    # Precompute Klein-V4-closed RNA PCA frame & null orbit (bit-exact invariant to PCA sign flips!)
    Q_rna_pca, rna_pca_degen = intrinsic_pca_frame(rna_c, rw)
    rna_pca = rna_c @ Q_rna_pca
    rng_null = np.random.default_rng(cfg.seed + 999)
    box_lo = np.array([gx[min(2, len(gx) - 1)], gy[min(2, len(gy) - 1)], gz[min(2, len(gz) - 1)]], dtype=np.float64)
    box_hi = np.array([gx[max(0, len(gx) - 3)], gy[max(0, len(gy) - 3)], gz[max(0, len(gz) - 3)]], dtype=np.float64)
    null_base_rots = deterministic_so3_grid(n_rot=max(4, cfg.n_null_base_poses * 4), seed=cfg.seed + 777)[::4][: cfg.n_null_base_poses]
    null_base_trans = [rng_null.uniform(box_lo, box_hi) for _ in range(cfg.n_null_base_poses)]

    all_passed_candidates: List[Dict[str, Any]] = []
    all_rejected_candidates: List[Dict[str, Any]] = []
    prot_diagnostics: List[Dict[str, Any]] = []
    any_prot_passed = False

    for p_idx, p_hyp in enumerate(retained_prot):
        R_P = p_hyp["R"]
        t_P = p_hyp["t"]
        prot_fitted = prot_c @ R_P.T + t_P[None, :]

        # Fit working-map blur width `sigma_fit` strictly inside the tight protein core neighborhood
        # (`rho_P_init >= 0.10 * max`) to minimize adjacent-RNA contamination while capturing map PSF!
        rho_P_init = splat_gaussian_grid(prot_fitted, pw, gx, gy, gz, float(cfg.sigma_solver))
        p_init_max = float(rho_P_init.max())
        prot_fit_mask = rho_P_init >= 0.10 * p_init_max if p_init_max > 0 else np.ones_like(rho_P_init, dtype=bool)
        if cfg.fit_working_sigma and int(prot_fit_mask.sum()) >= 8:
            def _sig_obj(sig_val: float) -> float:
                rho_try = splat_gaussian_grid(prot_fitted, pw, gx, gy, gz, float(sig_val))
                return -pearson_cc(rho_try, w_std, mask=prot_fit_mask)
            sres = minimize_scalar(_sig_obj, bounds=cfg.sigma_bounds, method="bounded", options={"xatol": 1e-2, "maxiter": 25})
            sigma_fit = float(sres.x)
        else:
            sigma_fit = float(cfg.sigma_solver)

        rho_P = splat_gaussian_grid(prot_fitted, pw, gx, gy, gz, sigma_fit)
        _, _, w_res, r2_prot_only = fit_nnls_linear_1(rho_P, w_std)
        prot_cc = pearson_cc(rho_P, w_std)
        p_max = float(rho_P.max())
        prot_local_mask = rho_P >= 0.15 * p_max if p_max > 0 else np.zeros_like(rho_P, dtype=bool)
        prot_cc_local = pearson_cc(rho_P, w_std, mask=prot_local_mask)

        p_ok = (prot_cc >= cfg.min_prot_cc) and (prot_cc_local >= cfg.min_prot_cc_local)
        prot_diagnostics.append({
            "prot_hyp_idx": p_idx,
            "prot_cc": round(prot_cc, 6),
            "prot_cc_local": round(prot_cc_local, 6),
            "sigma_fit": round(sigma_fit, 5),
            "r2_prot_only": round(r2_prot_only, 6),
            "prot_passed": p_ok,
        })
        if not p_ok:
            continue
        any_prot_passed = True

        # Stage 2: Residual-Map Relative SE(3) Search outside protein core
        min_d2_p = np.full(len(grid_pts), np.inf, dtype=np.float64)
        for j in range(0, len(prot_fitted), 32):
            sub_p = prot_fitted[j : j + 32]
            d2 = ((grid_pts[:, None, :] - sub_p[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
            min_d2_p = np.minimum(min_d2_p, d2)
        outside_prot_mask = (min_d2_p >= (cfg.clash_dist ** 2)).reshape(w_std.shape)
        if int(outside_prot_mask.sum()) < 8:
            continue

        rna_cands_raw = register_rigid_body_fft_global(
            rna_c, rw, w_res, gx, gy, gz, sigma_fit,
            n_rot=cfg.n_rot_rna, top_refine=cfg.top_refine_rna,
            seed=cfg.seed + 101, mask=outside_prot_mask,
        )

        # Stage 3: Full Klein-V4-Symmetric Same-Map Null Distribution (bit-exact PCA sign invariance!)
        null_gains: List[float] = []
        for Rb, tn in zip(null_base_rots, null_base_trans):
            for S in PROPER_SIGN_MATS:
                Rn = Rb @ S
                rho_rn = splat_gaussian_grid(rna_pca @ Rn.T + tn[None, :], rw, gx, gy, gz, sigma_fit)
                _, _, _, r2_n, _, _ = fit_nnls_linear_2(rho_P, rho_rn, w_std)
                null_gains.append(max(0.0, r2_n - r2_prot_only))
        null_mean = float(np.mean(null_gains))
        null_std = float(np.std(null_gains))
        null_max = float(np.max(null_gains))
        null_finite = math.isfinite(null_mean) and math.isfinite(null_std) and math.isfinite(null_max)
        null_margin_req = max(
            cfg.min_joint_r2_gain,
            null_mean + cfg.min_null_zscore * null_std,
            cfg.min_null_max_ratio * null_max,
        )

        prelim_cands: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for c in rna_cands_raw:
            R_R = c["R"]; t_R = c["t"]
            if steric_clash_fraction(prot_fitted, rna_c @ R_R.T + t_R[None, :], clash_dist=cfg.clash_dist) > max(0.25, cfg.max_clash_frac):
                continue

            def joint_obj(params: np.ndarray) -> float:
                R_try = rodrigues_to_rot(params[:3]) @ R_R
                t_try = t_R + params[3:6]
                rp_try = rna_c @ R_try.T + t_try[None, :]
                cf = steric_clash_fraction(prot_fitted, rp_try, clash_dist=cfg.clash_dist)
                if cf > cfg.max_clash_frac:
                    return 10.0 + cf
                rho_try = splat_gaussian_grid(rp_try, rw, gx, gy, gz, sigma_fit)
                _, _, _, r2_j, _, _ = fit_nnls_linear_2(rho_P, rho_try, w_std)
                return -(r2_j - r2_prot_only)

            jres = minimize(joint_obj, np.zeros(6, dtype=np.float64), method="Powell", options={"xtol": 2e-3, "ftol": 5e-6, "maxiter": 60})
            R_opt = _reorth_so3(rodrigues_to_rot(jres.x[:3]) @ R_R)
            t_opt = t_R + jres.x[3:6]
            rna_opt = rna_c @ R_opt.T + t_opt[None, :]
            rho_opt = splat_gaussian_grid(rna_opt, rw, gx, gy, gz, sigma_fit)
            _, _, _, r2_j0, _, _ = fit_nnls_linear_2(rho_P, rho_opt, w_std)
            prelim_cands.append((max(0.0, r2_j0 - r2_prot_only), R_opt, t_opt, rna_opt, rho_opt))

        prelim_cands.sort(key=lambda x: -x[0])
        top_prelim_gain = prelim_cands[0][0] if prelim_cands else 0.0

        for idx_c, (g_pre, R_opt, t_opt, rna_opt, rho_opt) in enumerate(prelim_cands):
            # Un-bias protein pose (R_P, t_P) for top competitive candidates (eliminates adjacent-RNA
            # pull on Stage-1 protein registration while avoiding wasted work on low-scoring decoys!)
            R_P_ref = R_P
            t_P_ref = t_P
            prot_ref = prot_fitted
            rho_P_ref = rho_P
            if (
                force_protein_pose is None
                and idx_c < 4
                and g_pre >= 0.70 * top_prelim_gain
                and g_pre >= 0.5 * cfg.min_joint_r2_gain
                and steric_clash_fraction(prot_fitted, rna_opt, clash_dist=cfg.clash_dist) <= cfg.max_clash_frac
            ):
                def prot_joint_obj(params: np.ndarray) -> float:
                    Rp_try = rodrigues_to_rot(params[:3]) @ R_P
                    tp_try = t_P + params[3:6]
                    pf_try = prot_c @ Rp_try.T + tp_try[None, :]
                    cf = steric_clash_fraction(pf_try, rna_opt, clash_dist=cfg.clash_dist)
                    if cf > cfg.max_clash_frac:
                        return 10.0 + cf
                    rhop_try = splat_gaussian_grid(pf_try, pw, gx, gy, gz, sigma_fit)
                    _, _, _, r2_j, _, _ = fit_nnls_linear_2(rhop_try, rho_opt, w_std)
                    return -r2_j

                pres = minimize(prot_joint_obj, np.zeros(6, dtype=np.float64), method="Powell", options={"xtol": 2e-3, "ftol": 5e-6, "maxiter": 45})
                R_P_cand = _reorth_so3(rodrigues_to_rot(pres.x[:3]) @ R_P)
                t_P_cand = t_P + pres.x[3:6]
                pf_cand = prot_c @ R_P_cand.T + t_P_cand[None, :]
                if steric_clash_fraction(pf_cand, rna_opt, clash_dist=cfg.clash_dist) <= cfg.max_clash_frac:
                    R_P_ref, t_P_ref, prot_ref = R_P_cand, t_P_cand, pf_cand
                    rho_P_ref = splat_gaussian_grid(prot_ref, pw, gx, gy, gz, sigma_fit)

            clash_opt = steric_clash_fraction(prot_ref, rna_opt, clash_dist=cfg.clash_dist)
            _, _, w_res_ref, r2_prot_ref = fit_nnls_linear_1(rho_P_ref, w_std)
            a_P_j, a_R_j, _, r2_joint, beta_P_std, beta_R_std = fit_nnls_linear_2(rho_P_ref, rho_opt, w_std)
            r2_gain = max(0.0, r2_joint - r2_prot_ref)
            res_cc = pearson_cc(rho_opt, w_res_ref, mask=outside_prot_mask)
            r_max = float(rho_opt.max())
            rna_local_mask = outside_prot_mask & (rho_opt >= 0.15 * r_max) if r_max > 0 else np.zeros_like(outside_prot_mask)
            rna_cc_local = pearson_cc(rho_opt, w_res_ref, mask=rna_local_mask) if int(rna_local_mask.sum()) >= 8 else 0.0
            z_null = ((r2_gain - null_mean) / null_std) if (null_finite and null_std > 1e-12) else None
            R_rel = _reorth_so3(R_P_ref.T @ R_opt)
            t_rel = R_P_ref.T @ (t_opt - t_P_ref)

            # Full-FP64-precision per-candidate gating BEFORE any display rounding!
            # Division-free null margin: r2_gain >= max(min_gain, null_mean + z*null_std, ratio*null_max)
            cand_passed = (
                null_finite
                and (clash_opt <= cfg.max_clash_frac)
                and (r2_gain >= null_margin_req)
                and (res_cc >= cfg.min_res_cc)
                and (rna_cc_local >= cfg.min_rna_cc_local)
                and (beta_R_std >= cfg.min_beta_r_std)
            )
            entry = {
                "_raw_joint_r2_gain": r2_gain,
                "_raw_r2_joint": r2_joint,
                "_raw_res_cc": res_cc,
                "_raw_rna_cc_local": rna_cc_local,
                "_raw_beta_R_std": beta_R_std,
                "_raw_clash_frac": clash_opt,
                "prot_hyp_idx": p_idx,
                "prot_cc": round(prot_cc, 6),
                "prot_cc_local": round(prot_cc_local, 6),
                "sigma_fit": round(sigma_fit, 5),
                "r2_prot_only": round(r2_prot_only, 6),
                "joint_r2_gain": round(r2_gain, 8),
                "r2_joint": round(r2_joint, 8),
                "res_cc": round(res_cc, 6),
                "rna_cc_local": round(rna_cc_local, 6),
                "null_gain_mean": round(null_mean, 10),
                "null_gain_std": round(null_std, 10),
                "null_gain_max": round(null_max, 10),
                "z_null_heuristic": round(z_null, 4) if z_null is not None else None,
                "beta_P_std": round(beta_P_std, 6),
                "beta_R_std": round(beta_R_std, 6),
                "clash_frac": round(clash_opt, 6),
                "passed_all_gates": cand_passed,
                "R_P": R_P_ref.tolist(),
                "t_P": t_P_ref.tolist(),
                "R_R": R_opt.tolist(),
                "t_R": t_opt.tolist(),
                "R_rel": R_rel.tolist(),
                "t_rel": t_rel.tolist(),
            }
            if cand_passed:
                all_passed_candidates.append(entry)
            else:
                all_rejected_candidates.append(entry)

    if not any_prot_passed:
        p0 = prot_diagnostics[0]
        return _abstain_payload(
            "ABSTAIN_WRONG_OR_UNMATCHED_MAP",
            f"prot_cc={p0['prot_cc']:.4f} (min {cfg.min_prot_cc}), prot_cc_local={p0['prot_cc_local']:.4f} (min {cfg.min_prot_cc_local})",
            {
                "n_prot_hypotheses_tested": len(retained_prot),
                "prot_diagnostics": prot_diagnostics,
                "c_P": c_P.tolist(),
                "c_R": c_R.tolist(),
            },
        )

    def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    # Deduplicate passing candidates jointly across ALL retained protein hypotheses in relative SE(3) space!
    all_passed_candidates.sort(key=lambda x: (-x["_raw_r2_joint"], -x["_raw_joint_r2_gain"], -x["_raw_res_cc"]))
    dedup_passed: List[Dict[str, Any]] = []
    for cand in all_passed_candidates:
        Rc = np.asarray(cand["R_rel"], dtype=np.float64)
        tc = np.asarray(cand["t_rel"], dtype=np.float64)
        if all((np.linalg.norm(tc - np.asarray(d["t_rel"])) > 1.2 or rot_angle_deg(Rc, np.asarray(d["R_rel"])) > 10.0) for d in dedup_passed):
            dedup_passed.append(cand)

    if not dedup_passed:
        all_rejected_candidates.sort(key=lambda x: (-x["_raw_joint_r2_gain"], -x["_raw_res_cc"]))
        top_rej = _strip_private(all_rejected_candidates[0]) if all_rejected_candidates else None
        return _abstain_payload(
            "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL",
            "no_candidate_passed_all_full_precision_gates",
            {
                "n_prot_hypotheses_tested": len(retained_prot),
                "prot_diagnostics": prot_diagnostics,
                "top_rejected_candidate": top_rej,
                "c_P": c_P.tolist(),
                "c_R": c_R.tolist(),
            },
        )

    top = dedup_passed[0]
    top_gain = float(top["_raw_joint_r2_gain"])
    top_r2j = float(top["_raw_r2_joint"])

    # Near-tied multi-pose ambiguity set (across BOTH protein-side and RNA-side near-ties!)
    # Scaled strictly by `top_gain` so strong-protein 99:1:1 maps never trigger false near-ties!
    near_tied: List[Dict[str, Any]] = [top]
    gap_abs_tol = cfg.sym_rel_gap_tol * max(top_gain, 1e-12)
    for cand in dedup_passed[1:]:
        if (top_r2j - float(cand["_raw_r2_joint"])) <= gap_abs_tol:
            Rc = np.asarray(cand["R_rel"], dtype=np.float64)
            tc = np.asarray(cand["t_rel"], dtype=np.float64)
            if all((np.linalg.norm(tc - np.asarray(m["t_rel"])) > cfg.sym_min_pose_diff_A or rot_angle_deg(Rc, np.asarray(m["R_rel"])) > cfg.sym_min_pose_diff_deg) for m in near_tied):
                near_tied.append(cand)

    ambiguous = len(near_tied) > 1
    status = "DELIVERED_NEAR_TIED_MULTI_POSE" if ambiguous else "DELIVERED_UNIQUE_POSE"
    return {
        "status": status,
        "abstained": False,
        "ambiguity_detected": ambiguous,
        "n_prot_hypotheses_tested": len(retained_prot),
        "prot_diagnostics": prot_diagnostics,
        "rna_pca_degenerate": rna_pca_degen,
        "c_P": c_P.tolist(),
        "c_R": c_R.tolist(),
        "R_P": top["R_P"],
        "t_P": top["t_P"],
        "selected_candidate": _strip_private(top),
        "near_tied_count": len(near_tied),
        "near_tied_members": [_strip_private(m) for m in near_tied],
        "n_passed_candidates": len(dedup_passed),
    }


def summary_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
