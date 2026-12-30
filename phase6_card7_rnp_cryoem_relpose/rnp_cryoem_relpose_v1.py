#!/usr/bin/env python3
"""
Phase 6 Card #7 — RNP Relative SE(3) Cryo-EM Pose Solver `v1` (Zero-GPU Pure NumPy/SciPy FP64).

Directly implements the Codex #1 (§288.3 / §290.3) & Codex #2 (§158 / §160) converged
RNP-specific physics architecture — solving the two fatal failures of naive pure-RNA Cryo-EM TFG:
  1. Protein Density Drowning (`99:1:1` energy ratio gives global RSCC = 0.99 even when RNA is wrong);
  2. Global 6-DOF vs Relative 6-DOF (aligning the whole complex cannot fix RNA pose relative to protein).

Key Mathematical Properties:
  * **Exhaustive Global 6-DOF FFT × Klein-V4-Canonicalized SO(3) Search**:
    Maps centered beads into their intrinsic principal-axis frame `Q_pca` and scans a Klein-V4-closed
    SO(3) grid; for every rotation, computes exact zero-padded 3D FFT cross-correlation across ALL
    grid translations simultaneously (ZERO translation-seed blind spots, whether protein is 99% or
    30% of map mass!), followed by continuous proper-SO(3) Powell refinement!
  * **Exact Input-Frame `SE(3)` Equivariance & Bead-Permutation Invariance (`0.0000 Å` drift)**.
  * **Strictly Working Half-Map ONLY**: NEVER reads held-out `half2` (bit-exact invariant to any
    modification of `half2`).
  * **3-Stage Physics Pipeline**:
    1. Protein-First Global Rigid Registration (`R_P, t_P`) on Working Half-Map `W` -> NNLS linear
       amplitude/offset `(a_P, b)` -> Residual map `W_res = W - (a_P ρ_P + b)`.
    2. Residual-Map Relative `SE(3)` Search for RNA (`R_R, t_R`, zero-masked inside protein core) ->
       spatially & rotationally deduplicated Top-K candidates.
    3. Joint Density Verification (`min_{a_P>=0, a_R>=0, b} ||W - (a_P ρ_P + a_R ρ_R + b)||^2`) +
       Same-Map Null-Distribution Z-Score Abstention Gate + Symmetry Equivalence Class Detection.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    assert verify_proper_so3(R_o)
    return R_o


def intrinsic_pca_frame(pts_centered: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Right-handed principal-axis frame `Q_pca ∈ SO(3)` invariant under permutation & SO(3) up to Klein V4."""
    w = weights / np.sum(weights)
    cov = (pts_centered * w[:, None]).T @ pts_centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    V = eigvecs[:, np.argsort(eigvals)[::-1]]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
    proj = pts_centered @ V
    if float(np.sum(w * (proj[:, 0] ** 3))) < -1e-10:
        V[:, 0] *= -1.0; V[:, 2] *= -1.0
    if float(np.sum(w * (proj[:, 1] ** 3))) < -1e-10:
        V[:, 1] *= -1.0; V[:, 2] *= -1.0
    return _reorth_so3(V)


def deterministic_so3_grid(n_rot: int = 128, seed: int = 202607) -> np.ndarray:
    """Deterministic quasi-uniform SO(3) grid closed under right-multiplication by Klein V4 (`PROPER_SIGN_MATS`)."""
    rng = np.random.default_rng(seed)
    base_count = max(1, (n_rot + 3) // 4)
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
    av = a[mask] if mask is not None else a.ravel()
    bv = b[mask] if mask is not None else b.ravel()
    ac = av - av.mean()
    bc = bv - bv.mean()
    den = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
    return 0.0 if den < 1e-15 else float(np.dot(ac, bc) / den)


def fit_nnls_linear_1(rho_p: np.ndarray, target: np.ndarray) -> Tuple[float, float, np.ndarray, float]:
    p = rho_p.ravel(); y = target.ravel()
    pm = float(p.mean()); ym = float(y.mean())
    pc = p - pm; yc = y - ym
    denom = float(np.dot(pc, pc))
    if denom < 1e-15:
        return 0.0, ym, target - ym, 0.0
    a_p = max(0.0, float(np.dot(pc, yc) / denom))
    b = ym - a_p * pm
    res = target - (a_p * rho_p + b)
    ss_tot = float(np.dot(yc, yc))
    ss_res = float(np.dot(res.ravel(), res.ravel()))
    r2 = 0.0 if ss_tot < 1e-15 else max(0.0, 1.0 - ss_res / ss_tot)
    return a_p, b, res, r2


def fit_nnls_linear_2(rho_p: np.ndarray, rho_r: np.ndarray, target: np.ndarray) -> Tuple[float, float, float, float]:
    """Exact active-set NNLS for `target ~ a_P * rho_P + a_R * rho_R + b` with `a_P >= 0, a_R >= 0`."""
    p = rho_p.ravel(); r = rho_r.ravel(); y = target.ravel()
    pm, rm, ym = float(p.mean()), float(r.mean()), float(y.mean())
    pc = p - pm; rc = r - rm; yc = y - ym
    ss_tot = float(np.dot(yc, yc))
    if ss_tot < 1e-15:
        return 0.0, 0.0, ym, 0.0

    g11 = float(np.dot(pc, pc)); g22 = float(np.dot(rc, rc)); g12 = float(np.dot(pc, rc))
    c1 = float(np.dot(pc, yc)); c2 = float(np.dot(rc, yc))
    cands: List[Tuple[float, float]] = [(0.0, 0.0)]
    if g11 > 1e-15:
        cands.append((max(0.0, c1 / g11), 0.0))
    if g22 > 1e-15:
        cands.append((0.0, max(0.0, c2 / g22)))
    det = g11 * g22 - g12 * g12
    if det > 1e-18:
        a1 = (g22 * c1 - g12 * c2) / det
        a2 = (-g12 * c1 + g11 * c2) / det
        if a1 >= 0.0 and a2 >= 0.0:
            cands.append((a1, a2))

    best_ss = ss_tot; best_a = (0.0, 0.0)
    for a1, a2 in cands:
        ss = ss_tot + a1 * a1 * g11 + a2 * a2 * g22 + 2.0 * a1 * a2 * g12 - 2.0 * a1 * c1 - 2.0 * a2 * c2
        if ss < best_ss:
            best_ss = ss; best_a = (a1, a2)
    a_p, a_r = best_a
    b = ym - a_p * pm - a_r * rm
    r2 = max(0.0, 1.0 - max(0.0, best_ss) / ss_tot)
    return a_p, a_r, b, r2


def steric_clash_fraction(prot_pts: np.ndarray, rna_pts: np.ndarray, clash_dist: float = 2.0) -> float:
    if len(rna_pts) == 0 or len(prot_pts) == 0:
        return 0.0
    d2 = ((rna_pts[:, None, :] - prot_pts[None, :, :]) ** 2).sum(axis=-1)
    return float(np.mean(d2.min(axis=1) < (clash_dist ** 2)))


def _center_coords(pts: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w = weights / np.sum(weights)
    com = np.sum(pts * w[:, None], axis=0)
    return pts - com[None, :], com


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
    Exhaustive global 6-DOF registration: Klein-V4-canonicalized SO(3) grid × zero-padded 3D FFT
    over ALL grid translations simultaneously, followed by continuous proper-SO(3) refinement!
    """
    Q_pca = intrinsic_pca_frame(pts_centered, weights)
    pts_pca = pts_centered @ Q_pca
    rots = deterministic_so3_grid(n_rot=n_rot, seed=seed)

    nx, ny, nz = vol.shape
    dx = float(gx[1] - gx[0]); dy = float(gy[1] - gy[0]); dz = float(gz[1] - gz[0])
    # Reference center of grid (where splatted template sits at zero shift)
    cx_idx, cy_idx, cz_idx = nx // 2, ny // 2, nz // 2
    grid_ctr = np.array([gx[cx_idx], gy[cy_idx], gz[cz_idx]], dtype=np.float64)

    # Prepare zero-mean masked target volume for FFT cross-correlation (zero-padded to 2N-1 -> linear corr, ZERO wraparound!)
    if mask is not None:
        mean_m = float(vol[mask].mean()) if bool(mask.any()) else 0.0
        vol_zm = np.where(mask, vol - mean_m, 0.0)
        y_vec = vol[mask]
    else:
        vol_zm = vol - float(vol.mean())
        y_vec = vol.ravel()
    yc = y_vec - float(y_vec.mean())
    y_norm = float(np.sqrt(np.dot(yc, yc))) + 1e-15

    pad_shape = (
        next_fast_len(2 * nx - 1),
        next_fast_len(2 * ny - 1),
        next_fast_len(2 * nz - 1),
    )
    F_vol = rfftn(vol_zm, s=pad_shape)

    # Valid center-translation index window in correlation array:
    # corr[s0, s1, s2] = sum_{i,j,k} vol_zm[i,j,k] * tpl[i - s0, j - s1, k - s2]
    # Shift of template center from `grid_ctr` to voxel `(ix, iy, iz)` corresponds to:
    # `s = (ix - cx_idx) mod pad_shape`!
    ix_arr = np.arange(nx) - cx_idx
    iy_arr = np.arange(ny) - cy_idx
    iz_arr = np.arange(nz) - cz_idx
    sx_idx = np.mod(ix_arr, pad_shape[0])
    sy_idx = np.mod(iy_arr, pad_shape[1])
    sz_idx = np.mod(iz_arr, pad_shape[2])

    scored: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for R0 in rots:
        tpl = splat_gaussian_grid(pts_pca @ R0.T + grid_ctr[None, :], weights, gx, gy, gz, sigma)
        tpl_norm = float(np.sqrt(np.sum(tpl * tpl))) + 1e-15
        F_tpl = rfftn(tpl, s=pad_shape)
        corr_full = irfftn(F_vol * np.conj(F_tpl), s=pad_shape)
        corr_box = corr_full[np.ix_(sx_idx, sy_idx, sz_idx)] / (tpl_norm * y_norm)
        # Extract top_peaks_per_rot spatially separated translation peaks for this rotation
        flat = corr_box.ravel()
        top_flat = np.argpartition(flat, -min(16, len(flat)))[-min(16, len(flat)):]
        top_flat = top_flat[np.argsort(flat[top_flat])[::-1]]
        picked_t: List[np.ndarray] = []
        for fi in top_flat:
            ix, iy, iz = np.unravel_index(int(fi), (nx, ny, nz))
            t0 = np.array([gx[ix], gy[iy], gz[iz]], dtype=np.float64)
            if all(np.linalg.norm(t0 - tp) >= 3.5 for tp in picked_t):
                picked_t.append(t0)
                scored.append((float(flat[fi]), R0, t0))
                if len(picked_t) >= top_peaks_per_rot:
                    break

    scored.sort(key=lambda x: -x[0])

    # Deduplicate 6-DOF seeds before continuous refinement
    chosen: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for sc, R0, t0 in scored:
        if all((np.linalg.norm(t0 - tc) > 2.2 or rot_angle_deg(R0, Rc) > 22.0) for _, Rc, tc in chosen):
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
            return -float(np.dot(rc, yc) / ((float(np.sqrt(np.dot(rc, rc))) + 1e-15) * y_norm))

        res = minimize(obj, np.zeros(6, dtype=np.float64), method="Powell", options={"xtol": 2e-3, "ftol": 5e-5, "maxiter": 70})
        R_pca_opt = _reorth_so3(rodrigues_to_rot(res.x[:3]) @ R0)
        t_opt = t0 + res.x[3:6]
        R_in_opt = _reorth_so3(R_pca_opt @ Q_pca.T)
        refined.append({"cc": float(-res.fun), "R": R_in_opt, "t": t_opt})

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
    top_refine_prot: int = 4
    n_rot_rna: int = 192
    top_refine_rna: int = 6
    clash_dist: float = 1.8
    max_clash_frac: float = 0.25
    # Pre-locked abstention gates (working map ONLY; local support-mask CC eliminates empty-box inflation!)
    min_prot_cc: float = 0.35
    min_prot_cc_local: float = 0.70
    min_joint_r2_gain: float = 0.0040
    min_null_zscore: float = 4.0
    min_res_cc: float = 0.40
    min_rna_cc_local: float = 0.55
    # Symmetry equivalence detection
    sym_rel_gap_tol: float = 0.035
    sym_min_pose_diff_deg: float = 25.0
    sym_min_pose_diff_A: float = 2.0
    seed: int = 202607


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
) -> Dict[str, Any]:
    prot_c, _ = _center_coords(np.asarray(prot_pts_init, dtype=np.float64), np.asarray(prot_w, dtype=np.float64))
    rna_c, _ = _center_coords(np.asarray(rna_pts_init, dtype=np.float64), np.asarray(rna_w, dtype=np.float64))
    pw = np.asarray(prot_w, dtype=np.float64)
    rw = np.asarray(rna_w, dtype=np.float64)

    # Stage 1: Exhaustive FFT Protein-First Global Rigid Registration on Working Half-Map
    prot_cands = register_rigid_body_fft_global(
        prot_c, pw, work_vol, gx, gy, gz, cfg.sigma_solver,
        n_rot=cfg.n_rot_prot, top_refine=cfg.top_refine_prot, seed=cfg.seed,
    )
    best_p = prot_cands[0]
    R_P = best_p["R"]; t_P = best_p["t"]
    prot_fitted = prot_c @ R_P.T + t_P[None, :]
    # Fit working-map blur width `sigma_fit` strictly inside protein neighborhood on working half-map
    # (Codex #1 §288.3: eliminates PSF-halo artifacts without unmodeled RNA distorting sigma_fit!)
    rho_P_init = splat_gaussian_grid(prot_fitted, pw, gx, gy, gz, float(cfg.sigma_solver))
    prot_fit_mask = rho_P_init >= 0.02 * float(rho_P_init.max() + 1e-15)
    if cfg.fit_working_sigma:
        def _sig_obj(sig_val: float) -> float:
            rho_try = splat_gaussian_grid(prot_fitted, pw, gx, gy, gz, float(sig_val))
            return -pearson_cc(rho_try, work_vol, mask=prot_fit_mask)
        sres = minimize_scalar(_sig_obj, bounds=cfg.sigma_bounds, method="bounded", options={"xatol": 1e-2, "maxiter": 25})
        sigma_fit = float(sres.x)
    else:
        sigma_fit = float(cfg.sigma_solver)

    rho_P = splat_gaussian_grid(prot_fitted, pw, gx, gy, gz, sigma_fit)
    _, _, w_res, r2_prot_only = fit_nnls_linear_1(rho_P, work_vol)
    prot_cc = pearson_cc(rho_P, work_vol)
    prot_local_mask = rho_P >= 0.15 * float(rho_P.max() + 1e-15)
    prot_cc_local = pearson_cc(rho_P, work_vol, mask=prot_local_mask)

    if prot_cc < cfg.min_prot_cc or prot_cc_local < cfg.min_prot_cc_local:
        return {
            "status": "ABSTAIN_WRONG_OR_UNMATCHED_MAP",
            "abstained": True,
            "reason": (
                f"prot_cc={prot_cc:.4f} (min {cfg.min_prot_cc}), "
                f"prot_cc_local={prot_cc_local:.4f} (min {cfg.min_prot_cc_local})"
            ),
            "prot_cc": round(prot_cc, 6),
            "prot_cc_local": round(prot_cc_local, 6),
            "sigma_fit": round(sigma_fit, 5),
            "r2_prot_only": round(r2_prot_only, 6),
            "R_P": R_P.tolist(),
            "t_P": t_P.tolist(),
            "selected_candidate": None,
            "equivalence_class_size": 0,
            "equivalence_members": [],
        }

    # Stage 2: Exhaustive FFT Residual-Map Relative SE(3) Search for RNA outside protein core (using fitted sigma_fit!)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    min_d2_p = np.full(len(grid_pts), np.inf, dtype=np.float64)
    for j in range(0, len(prot_fitted), 32):
        sub_p = prot_fitted[j : j + 32]
        d2 = ((grid_pts[:, None, :] - sub_p[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
        min_d2_p = np.minimum(min_d2_p, d2)
    outside_prot_mask = (min_d2_p >= (cfg.clash_dist ** 2)).reshape(work_vol.shape)

    rna_cands_raw = register_rigid_body_fft_global(
        rna_c, rw, w_res, gx, gy, gz, sigma_fit,
        n_rot=cfg.n_rot_rna, top_refine=cfg.top_refine_rna,
        seed=cfg.seed + 101, mask=outside_prot_mask,
    )

    # Stage 3: Joint Density Verification + Same-Map Intrinsic-Frame Null Z-Score
    Q_rna_pca = intrinsic_pca_frame(rna_c, rw)
    rna_pca = rna_c @ Q_rna_pca
    rng_null = np.random.default_rng(cfg.seed + 999)
    null_gains: List[float] = []
    box_lo = np.array([gx[2], gy[2], gz[2]], dtype=np.float64)
    box_hi = np.array([gx[-3], gy[-3], gz[-3]], dtype=np.float64)
    null_rots = deterministic_so3_grid(n_rot=32, seed=cfg.seed + 777)
    for k in range(24):
        Rn = null_rots[(k + 5) % len(null_rots)]
        tn = rng_null.uniform(box_lo, box_hi)
        rho_rn = splat_gaussian_grid(rna_pca @ Rn.T + tn[None, :], rw, gx, gy, gz, sigma_fit)
        _, _, _, r2_n = fit_nnls_linear_2(rho_P, rho_rn, work_vol)
        null_gains.append(max(0.0, r2_n - r2_prot_only))
    null_mean = float(np.mean(null_gains))
    null_std = float(np.std(null_gains) + 1e-9)

    verified: List[Dict[str, Any]] = []
    for c in rna_cands_raw:
        R_R = c["R"]; t_R = c["t"]
        if steric_clash_fraction(prot_fitted, rna_c @ R_R.T + t_R[None, :], clash_dist=cfg.clash_dist) > cfg.max_clash_frac:
            continue

        def joint_obj(params: np.ndarray) -> float:
            R_try = rodrigues_to_rot(params[:3]) @ R_R
            t_try = t_R + params[3:6]
            rp_try = rna_c @ R_try.T + t_try[None, :]
            cf = steric_clash_fraction(prot_fitted, rp_try, clash_dist=cfg.clash_dist)
            if cf > cfg.max_clash_frac:
                return 10.0 + cf
            rho_try = splat_gaussian_grid(rp_try, rw, gx, gy, gz, sigma_fit)
            _, _, _, r2_j = fit_nnls_linear_2(rho_P, rho_try, work_vol)
            return -(r2_j - r2_prot_only)

        jres = minimize(joint_obj, np.zeros(6, dtype=np.float64), method="Powell", options={"xtol": 2e-3, "ftol": 5e-6, "maxiter": 60})
        R_opt = _reorth_so3(rodrigues_to_rot(jres.x[:3]) @ R_R)
        t_opt = t_R + jres.x[3:6]
        rna_opt = rna_c @ R_opt.T + t_opt[None, :]
        clash_opt = steric_clash_fraction(prot_fitted, rna_opt, clash_dist=cfg.clash_dist)
        rho_opt = splat_gaussian_grid(rna_opt, rw, gx, gy, gz, sigma_fit)
        a_P_j, a_R_j, _, r2_joint = fit_nnls_linear_2(rho_P, rho_opt, work_vol)
        r2_gain = max(0.0, r2_joint - r2_prot_only)
        res_cc = pearson_cc(rho_opt, w_res, mask=outside_prot_mask)
        rna_local_mask = outside_prot_mask & (rho_opt >= 0.15 * float(rho_opt.max() + 1e-15))
        rna_cc_local = pearson_cc(rho_opt, w_res, mask=rna_local_mask) if int(rna_local_mask.sum()) >= 8 else 0.0
        z_null = (r2_gain - null_mean) / null_std
        R_rel = _reorth_so3(R_P.T @ R_opt)
        t_rel = R_P.T @ (t_opt - t_P)
        verified.append({
            "joint_r2_gain": round(r2_gain, 8),
            "r2_joint": round(r2_joint, 8),
            "res_cc": round(res_cc, 6),
            "rna_cc_local": round(rna_cc_local, 6),
            "z_null": round(z_null, 4),
            "a_P_joint": round(a_P_j, 6),
            "a_R_joint": round(a_R_j, 6),
            "clash_frac": round(clash_opt, 6),
            "R_R": R_opt.tolist(),
            "t_R": t_opt.tolist(),
            "R_rel": R_rel.tolist(),
            "t_rel": t_rel.tolist(),
        })

    verified.sort(key=lambda x: (-x["joint_r2_gain"], -x["res_cc"]))
    dedup_v: List[Dict[str, Any]] = []
    for v in verified:
        Rv = np.asarray(v["R_rel"], dtype=np.float64)
        tv = np.asarray(v["t_rel"], dtype=np.float64)
        if all((np.linalg.norm(tv - np.asarray(d["t_rel"])) > 1.2 or rot_angle_deg(Rv, np.asarray(d["R_rel"])) > 10.0) for d in dedup_v):
            dedup_v.append(v)

    if not dedup_v:
        return {
            "status": "ABSTAIN_NO_CLASHFREE_RNA_CANDIDATE",
            "abstained": True,
            "reason": "no_clashfree_candidates",
            "prot_cc": round(prot_cc, 6),
            "r2_prot_only": round(r2_prot_only, 6),
            "R_P": R_P.tolist(),
            "t_P": t_P.tolist(),
            "selected_candidate": None,
            "equivalence_class_size": 0,
            "equivalence_members": [],
        }

    top = dedup_v[0]
    if (
        top["joint_r2_gain"] < cfg.min_joint_r2_gain
        or top["z_null"] < cfg.min_null_zscore
        or top["res_cc"] < cfg.min_res_cc
        or top["rna_cc_local"] < cfg.min_rna_cc_local
        or top["a_R_joint"] <= 1e-6
    ):
        return {
            "status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL",
            "abstained": True,
            "reason": (
                f"gain={top['joint_r2_gain']:.6f} (min {cfg.min_joint_r2_gain}), "
                f"z={top['z_null']:.2f} (min {cfg.min_null_zscore}), "
                f"res_cc={top['res_cc']:.4f} (min {cfg.min_res_cc}), "
                f"rna_cc_local={top['rna_cc_local']:.4f} (min {cfg.min_rna_cc_local})"
            ),
            "prot_cc": round(prot_cc, 6),
            "prot_cc_local": round(prot_cc_local, 6),
            "sigma_fit": round(sigma_fit, 5),
            "r2_prot_only": round(r2_prot_only, 6),
            "null_gain_mean": round(null_mean, 8),
            "null_gain_std": round(null_std, 8),
            "R_P": R_P.tolist(),
            "t_P": t_P.tolist(),
            "selected_candidate": None,
            "top_rejected_candidate": top,
            "equivalence_class_size": 0,
            "equivalence_members": [],
        }

    top_gain = top["joint_r2_gain"]
    eq_members = [top]
    for cand in dedup_v[1:]:
        rel_gap = (top_gain - cand["joint_r2_gain"]) / max(top_gain, 1e-12)
        if rel_gap <= cfg.sym_rel_gap_tol:
            Rc = np.asarray(cand["R_rel"], dtype=np.float64)
            tc = np.asarray(cand["t_rel"], dtype=np.float64)
            if all((np.linalg.norm(tc - np.asarray(m["t_rel"])) > cfg.sym_min_pose_diff_A or rot_angle_deg(Rc, np.asarray(m["R_rel"])) > cfg.sym_min_pose_diff_deg) for m in eq_members):
                eq_members.append(cand)

    status = "DELIVERED_SYMMETRY_EQUIVALENCE_SET" if len(eq_members) > 1 else "DELIVERED_UNIQUE_POSE"
    return {
        "status": status,
        "abstained": False,
        "prot_cc": round(prot_cc, 6),
        "prot_cc_local": round(prot_cc_local, 6),
        "sigma_fit": round(sigma_fit, 5),
        "r2_prot_only": round(r2_prot_only, 6),
        "null_gain_mean": round(null_mean, 8),
        "null_gain_std": round(null_std, 8),
        "R_P": R_P.tolist(),
        "t_P": t_P.tolist(),
        "selected_candidate": top,
        "equivalence_class_size": len(eq_members),
        "equivalence_members": eq_members,
        "n_verified_candidates": len(dedup_v),
    }


def summary_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
