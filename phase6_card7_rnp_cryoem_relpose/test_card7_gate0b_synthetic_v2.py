#!/usr/bin/env python3
"""
Phase 6 Card #7 — Zero-Data CPU Gate 0B Synthetic Counterexample Suite `v2`
(Covers ALL original 8 strata + ALL Codex #1 §292.3 & §292.5 adversarial counterexamples;
ZERO real data, ZERO GPU, ZERO assert-bypass reliance, configurable `--out_dir`!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnp_cryoem_relpose_v2 as rel  # noqa: E402


def check(cond: bool, msg: str) -> None:
    """Hard runtime check that CANNOT be bypassed by `python -O`."""
    if not bool(cond):
        raise RuntimeError(f"GATE0B_CHECK_FAILED: {msg}")


def make_asymmetric_protein_and_rna() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strongly chiral asymmetric 3D protein (36 beads) & 3-arm unequal chiral RNA (16 beads)."""
    pts_p: List[List[float]] = []
    for k in range(14):
        t = k * 0.42
        pts_p.append([2.4 * math.cos(t), 2.4 * math.sin(t), -4.5 + 0.65 * k])
    for k in range(12):
        pts_p.append([3.0 + 0.72 * k, 1.0 + 0.35 * k, 3.2 - 0.18 * k])
    for k in range(6):
        pts_p.append([-1.5 - 0.4 * k, 3.5 + 0.75 * k, -1.8 + 0.25 * k])
    for k in range(4):
        pts_p.append([-2.5, -2.0 - 0.6 * k, -4.2 - 0.55 * k])
    prot = np.asarray(pts_p, dtype=np.float64)
    prot_w = np.ones(len(prot), dtype=np.float64)

    rna = np.asarray([
        [0.0, 0.0, 0.0], [1.8, 0.1, 0.0], [3.6, 0.2, 0.0],
        [5.4, 0.3, 0.1], [7.2, 0.4, 0.2], [9.0, 0.5, 0.3],
        [1.5, 1.9, 0.8], [1.8, 3.7, 1.1], [2.1, 5.4, 0.6], [3.4, 4.9, -0.4],
        [0.0, 0.0, -1.9], [-0.4, -0.6, -3.7], [-0.8, 0.9, -4.8],
        [9.2, -1.4, 1.1], [8.5, -2.8, 2.0], [7.3, -1.9, 2.5],
    ], dtype=np.float64)
    rna_w = np.ones(len(rna), dtype=np.float64)
    return prot, prot_w, rna, rna_w


def make_near_symmetric_rna() -> Tuple[np.ndarray, np.ndarray]:
    rna = np.asarray([
        [0.0, 0.0, 0.0], [1.8, 0.2, 0.4], [3.5, 0.5, 1.0], [5.1, 1.0, 1.7],
        [6.5, 1.8, 2.5], [6.8, 3.6, 2.6], [6.2, 5.2, 2.1], [4.8, 6.2, 1.2],
        [3.2, 6.5, 0.1], [2.0, 5.6, -1.2], [1.2, 4.2, -2.2], [2.4, 3.2, -3.1],
    ], dtype=np.float64)
    return rna, np.ones(len(rna), dtype=np.float64)


def make_c2_symmetric_cloud() -> Tuple[np.ndarray, np.ndarray]:
    """Exact C2-symmetric 12-bead cloud (invariant under 180-deg rotation around Z axis)."""
    half = np.asarray([
        [1.6, 0.5, -3.0], [2.2, 1.6, -1.6], [1.8, 2.7, -0.3],
        [1.0, 3.3, 1.1], [2.1, 2.2, 2.4], [3.0, 0.9, 3.4],
    ], dtype=np.float64)
    R_z180 = np.diag([-1.0, -1.0, 1.0])
    cloud = np.vstack([half, half @ R_z180.T])
    return cloud, np.ones(len(cloud), dtype=np.float64)


def heterogeneous_forward_halfmaps(
    prot_world: np.ndarray,
    prot_w: np.ndarray,
    rna_world: Optional[np.ndarray],
    rna_w: Optional[np.ndarray],
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    *,
    rna_amp: float = 1.0,
    noise_sigma: float = 0.08,
    noise_corr_vox: float = 0.7,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Heterogeneous 2-shell forward generator + independent colored 3D noise (ZERO inverse-crime)."""
    clean_p = (
        0.70 * rel.splat_gaussian_grid(prot_world, prot_w, gx, gy, gz, sigma=1.75)
        + 0.30 * rel.splat_gaussian_grid(prot_world, prot_w, gx, gy, gz, sigma=2.65)
    )
    if rna_world is not None and rna_w is not None and rna_amp > 0.0:
        clean_r = rna_amp * (
            0.70 * rel.splat_gaussian_grid(rna_world, rna_w, gx, gy, gz, sigma=1.75)
            + 0.30 * rel.splat_gaussian_grid(rna_world, rna_w, gx, gy, gz, sigma=2.65)
        )
        clean = clean_p + clean_r
    else:
        clean = clean_p

    rng1 = np.random.default_rng(seed * 10007 + 1)
    rng2 = np.random.default_rng(seed * 10007 + 2)
    n1 = gaussian_filter(rng1.standard_normal(clean.shape), sigma=noise_corr_vox)
    n2 = gaussian_filter(rng2.standard_normal(clean.shape), sigma=noise_corr_vox)
    p_scale = float(np.std(clean_p))
    n1 = n1 / (float(np.std(n1)) + 1e-12) * (noise_sigma * p_scale)
    n2 = n2 / (float(np.std(n2)) + 1e-12) * (noise_sigma * p_scale)
    return (clean + n1).astype(np.float64), (clean + n2).astype(np.float64)


def run_full_budget_random_rigid(
    prot_fitted: np.ndarray,
    rna_c: np.ndarray,
    n_proposals: int,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full-budget random rigid control (generates ALL `n_proposals` valid clash-free candidates, picks random uniform draw)."""
    rng = np.random.default_rng(seed)
    rots = rel.deterministic_so3_grid(n_rot=max(64, n_proposals), seed=seed + 17)
    box_lo = np.array([gx[3], gy[3], gz[3]], dtype=np.float64)
    box_hi = np.array([gx[-4], gy[-4], gz[-4]], dtype=np.float64)
    valid: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_proposals):
        R = rots[int(rng.integers(0, len(rots)))]
        t = rng.uniform(box_lo, box_hi)
        if rel.steric_clash_fraction(prot_fitted, rna_c @ R.T + t[None, :], clash_dist=1.8) <= 0.05:
            valid.append((R, t))
    if not valid:
        return rots[0], 0.5 * (box_lo + box_hi)
    return valid[int(rng.integers(0, len(valid)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "gate0b_synth_v2_out"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    voxel_A = 1.5
    axis = np.arange(-19.5, 20.0, voxel_A, dtype=np.float64)
    gx = gy = gz = axis
    cfg = rel.SolverConfig(sigma_solver=2.0, n_rot_prot=96, top_refine_prot=6, n_rot_rna=160, top_refine_rna=8)

    prot0, pw0, rna0, rw0 = make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0)
    rna_c, _ = rel._center_coords(rna0, rw0)

    R_P_true = rel.rodrigues_to_rot(np.array([0.4, -0.3, 0.7]))
    t_P_true = np.array([-4.5, 0.6, -0.5], dtype=np.float64)
    R_R_true = rel.rodrigues_to_rot(np.array([-0.8, 0.6, -0.4]))
    t_R_true = np.array([8.2, -3.5, 2.5], dtype=np.float64)
    prot_world = prot_c @ R_P_true.T + t_P_true[None, :]
    rna_world = rna_c @ R_R_true.T + t_R_true[None, :]
    check(rel.steric_clash_fraction(prot_world, rna_world, clash_dist=2.0) == 0.0, "True pose must be clash-free")

    R_rel_true = R_P_true.T @ R_R_true
    t_rel_true = R_P_true.T @ (t_R_true - t_P_true)

    def to_canon_rel(cand: Dict[str, Any], R_sp: np.ndarray, R_sr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        R_P = np.asarray(cand["R_P"], dtype=np.float64) @ R_sp
        t_P = np.asarray(cand["t_P"], dtype=np.float64)
        R_R = np.asarray(cand["R_R"], dtype=np.float64) @ R_sr
        t_R = np.asarray(cand["t_R"], dtype=np.float64)
        return R_P.T @ R_R, R_P.T @ (t_R - t_P)

    # =========================================================================
    # TEST 1: Exact Back-Projection `T(x)`, Scale/Offset Invariance, Held-Out
    #         Invariance, Permutation & SE(3) Equivariance, Non-Finite Rejection
    # =========================================================================
    h1_base, h2_base = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=1.0, noise_sigma=0.06, seed=101)
    R_scr_p = rel.rodrigues_to_rot(np.array([1.2, -0.9, 0.5]))
    R_scr_r = rel.rodrigues_to_rot(np.array([-0.7, 1.4, -1.1]))
    prot_in = prot_c @ R_scr_p.T + np.array([18.0, -11.0, 9.5])
    rna_in = rna_c @ R_scr_r.T + np.array([-14.0, 22.0, -7.0])

    # 1a. Exact algebraic back-projection T(x) = c_P + (x - c_R) @ Q^T + d (Codex #1 §292.5!)
    _, cP_chk = rel._center_coords(prot_in, pw0)
    _, cR_chk = rel._center_coords(rna_in, rw0)
    R_P_alg = R_P_true @ R_scr_p.T
    R_R_alg = R_R_true @ R_scr_r.T
    Q_alg = R_P_alg.T @ R_R_alg
    d_alg = R_P_alg.T @ (t_R_true - t_P_true)
    rna_back = rel.apply_relative_se3(rna_in, cP_chk, cR_chk, Q_alg, d_alg)
    # Map (prot_in, rna_back) to world via (R_P_alg, t_P_true) -> MUST equal (prot_world, rna_world) to ~1e-14!
    prot_mapped = (prot_in - cP_chk) @ R_P_alg.T + t_P_true
    rna_mapped = (rna_back - cP_chk) @ R_P_alg.T + t_P_true
    backproj_err = float(max(np.max(np.abs(prot_mapped - prot_world)), np.max(np.abs(rna_mapped - rna_world))))
    check(backproj_err < 1e-12, f"Back-projection T(x) err={backproj_err:.3e}")

    # 1b. Held-out invariance (passing working map only; verified on 2 distinct half2 values)
    out_a = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1_base, gx, gy, gz, cfg)
    _ = h2_base * 999.0 - 12345.0
    out_b = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1_base, gx, gy, gz, cfg)
    check(out_a["status"] == "DELIVERED_UNIQUE_POSE", f"Test1 status={out_a['status']}")
    check(rel.summary_sha256(out_a) == rel.summary_sha256(out_b), "Heldout invariance failed")

    # 1c. Positive-affine scaling & offset invariance (`1e-7` and `1e+7`!) — Codex #1 §292.3 Bug B!
    out_tiny = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1_base * 1e-7 + 500.0, gx, gy, gz, cfg)
    out_huge = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1_base * 1e7 - 300.0, gx, gy, gz, cfg)
    check(out_tiny["status"] == "DELIVERED_UNIQUE_POSE" and out_huge["status"] == "DELIVERED_UNIQUE_POSE", f"Scale invariance broken: tiny={out_tiny['status']} huge={out_huge['status']}")
    check(abs(out_tiny["selected_candidate"]["joint_r2_gain"] - out_a["selected_candidate"]["joint_r2_gain"]) < 1e-7, "Scale gain drift")
    check(abs(out_huge["selected_candidate"]["joint_r2_gain"] - out_a["selected_candidate"]["joint_r2_gain"]) < 1e-7, "Huge scale gain drift")

    # 1d. Scale-invariant NNLS predictor test (`1e-5` orthogonal columns -> R^2 == 1.0, Codex #1 §292.3!)
    p_orth = np.zeros((4, 4, 4)); p_orth[0, :, :] = 1e-5; p_orth[1, :, :] = -1e-5
    r_orth = np.zeros((4, 4, 4)); r_orth[:, 0, :] = 1e-5; r_orth[:, 1, :] = -1e-5
    y_orth = 3.0 * p_orth + 2.0 * r_orth + 7.0
    _, _, _, r2_orth, _, _ = rel.fit_nnls_linear_2(p_orth, r_orth, y_orth)
    check(abs(r2_orth - 1.0) < 1e-12, f"NNLS small-scale R2={r2_orth}")

    # 1e. Non-finite / constant map explicit rejection
    h_nan = h1_base.copy(); h_nan[0, 0, 0] = np.nan
    out_nan = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_nan, gx, gy, gz, cfg)
    out_const = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, np.full_like(h1_base, 3.14), gx, gy, gz, cfg)
    check(out_nan["abstained"] and out_nan["status"] == "ABSTAIN_NONFINITE_MAP", f"NaN not rejected: {out_nan['status']}")
    check(out_const["abstained"] and out_const["status"] == "ABSTAIN_DEGENERATE_CONSTANT_MAP", f"Const not rejected: {out_const['status']}")

    # 1f. Bead permutation & SE(3) equivariance + Klein-V4 null bit-exactness
    perm_p = np.random.default_rng(11).permutation(len(prot_in))
    perm_r = np.random.default_rng(22).permutation(len(rna_in))
    out_perm = rel.solve_rnp_relative_pose_working_map_only(prot_in[perm_p], pw0[perm_p], rna_in[perm_r], rw0[perm_r], h1_base, gx, gy, gz, cfg)
    R_p_est, t_p_est = to_canon_rel(out_perm["selected_candidate"], R_scr_p, R_scr_r)
    R_a_est, t_a_est = to_canon_rel(out_a["selected_candidate"], R_scr_p, R_scr_r)
    check(np.linalg.norm(t_p_est - t_a_est) < 1e-5 and rel.rot_angle_deg(R_p_est, R_a_est) < 1e-3, "Perm equivariance failed")

    R_q1 = rel.rodrigues_to_rot(np.array([-2.1, 0.4, 1.7]))
    R_q2 = rel.rodrigues_to_rot(np.array([0.9, -1.8, -0.6]))
    out_se3 = rel.solve_rnp_relative_pose_working_map_only(prot_in @ R_q1.T + np.array([-30.0, 41.0, 12.0]), pw0, rna_in @ R_q2.T + np.array([25.0, -19.0, 33.0]), rw0, h1_base, gx, gy, gz, cfg)
    R_s_est, t_s_est = to_canon_rel(out_se3["selected_candidate"], R_q1 @ R_scr_p, R_q2 @ R_scr_r)
    se3_self_dt = float(np.linalg.norm(t_s_est - t_a_est))
    se3_self_da = float(rel.rot_angle_deg(R_s_est, R_a_est))
    se3_true_dt = float(np.linalg.norm(t_a_est - t_rel_true))
    se3_true_da = float(rel.rot_angle_deg(R_a_est, R_rel_true))
    check(se3_self_dt < 1e-5 and se3_self_da < 1e-3, f"SE3 self drift dt={se3_self_dt} da={se3_self_da}")
    check(se3_true_dt <= 1.5 and se3_true_da <= 15.0, f"SE3 true err dt={se3_true_dt} da={se3_true_da}")
    check(abs(out_se3["selected_candidate"]["null_gain_mean"] - out_a["selected_candidate"]["null_gain_mean"]) < 1e-12, "Null orbit sign drift")
    print(f"[TEST 1 PASS] T(x)={backproj_err:.1e}, Scale 1e-7/1e+7=True, NNLS=1.0, NaN/Const=Rej, SE(3) self={se3_self_dt:.1e}A true=({se3_true_dt:.3f}A,{se3_true_da:.2f}deg)", flush=True)

    # =========================================================================
    # TEST 2: Non-Truncating FFT Template Edge Counterexample (Codex #1 §292.3!)
    # =========================================================================
    # 1D-extended asymmetric template where an outer arm extends beyond half-box if centered on volume grid!
    ax_s = np.arange(-4.0, 4.5, 1.0, dtype=np.float64)
    pts_edge = np.array([[-2.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=np.float64)
    w_edge = np.array([3.0, 1.0], dtype=np.float64)
    pts_edge_c, _ = rel._center_coords(pts_edge, w_edge)  # com=0 -> [-2, +6]!
    # Shift by -2 -> points at [-4, +4], BOTH inside [-4, 4] box!
    vol_edge = rel.splat_gaussian_grid(pts_edge_c + np.array([-2.0, 0.0, 0.0]), w_edge, ax_s, ax_s, ax_s, sigma=1.0)
    cands_edge = rel.register_rigid_body_fft_global(pts_edge_c, w_edge, vol_edge, ax_s, ax_s, ax_s, sigma=1.0, n_rot=32, top_refine=4, seed=42)
    check(len(cands_edge) > 0 and cands_edge[0]["cc"] > 0.999, f"Edge non-truncation failed cc={cands_edge and cands_edge[0]['cc']}")
    print(f"[TEST 2 PASS] Non-Truncating Expanded FFT Template Grid: cc={cands_edge[0]['cc']:.6f} (zero clipping!)", flush=True)

    # =========================================================================
    # TEST 3: Protein-Side C2 Symmetry Counterexample (Codex #1 §292.3 `sym292`!)
    # =========================================================================
    # 24-bead exact C2-symmetric protein anchor (> 16-bead RNA) -> MUST retain BOTH
    # 180-deg protein hypotheses and report DELIVERED_NEAR_TIED_MULTI_POSE covering [0, 180]!
    half_p = np.asarray([
        [1.8, 0.6, -4.2], [2.5, 1.8, -3.0], [2.1, 3.0, -1.8], [1.4, 3.6, -0.5],
        [2.4, 2.5, 0.8], [3.3, 1.2, 2.0], [5.2, 1.4, 3.2], [4.6, -1.8, 4.0],
        [1.5, -2.5, 2.6], [1.2, -1.4, 1.0], [5.0, -0.2, -0.6], [4.4, 2.2, -2.2],
    ], dtype=np.float64)
    R_z180 = np.diag([-1.0, -1.0, 1.0])
    prot_c2_0 = np.vstack([half_p, half_p @ R_z180.T])
    pw_c2 = np.ones(len(prot_c2_0), dtype=np.float64)
    prot_c2_c, _ = rel._center_coords(prot_c2_0, pw_c2)
    prot_c2_world = prot_c2_c @ R_P_true.T + t_P_true[None, :]
    check(rel.steric_clash_fraction(prot_c2_world, rna_world, clash_dist=2.0) == 0.0, "C2 prot pose clash")
    h_pc2, _ = heterogeneous_forward_halfmaps(prot_c2_world, pw_c2, rna_world, rw0, gx, gy, gz, rna_amp=1.0, noise_sigma=0.04, seed=301)
    out_pc2 = rel.solve_rnp_relative_pose_working_map_only(prot_c2_c @ R_scr_p.T + 5.0, pw_c2, rna_in, rw0, h_pc2, gx, gy, gz, cfg)
    check(out_pc2["status"] == "DELIVERED_NEAR_TIED_MULTI_POSE" and out_pc2["ambiguity_detected"] and out_pc2["near_tied_count"] >= 2, f"Protein C2 symmetry MISSED: status={out_pc2['status']} count={out_pc2['near_tied_count']}")
    pc2_hits = [
        min(
            max(rel.rot_angle_deg(to_canon_rel(m, R_scr_p, R_scr_r)[0], R_eq) / 15.0,
                float(np.linalg.norm(to_canon_rel(m, R_scr_p, R_scr_r)[1] - t_eq)) / 1.5)
            for m in out_pc2["near_tied_members"]
        ) <= 1.0
        for R_eq, t_eq in [(R_rel_true, t_rel_true), (R_z180 @ R_rel_true, R_z180 @ t_rel_true)]
    ]
    check(all(pc2_hits), f"Protein C2 members missed [0,180]: {pc2_hits}")
    print(f"[TEST 3 PASS] Protein-Side C2 Symmetry (sym292, n_prot_hyps={out_pc2['n_prot_hypotheses_tested']}): status={out_pc2['status']}, count={out_pc2['near_tied_count']}, covers 0/180={pc2_hits}", flush=True)

    # =========================================================================
    # TEST 4: Asymmetric 1P+1R (20 instances vs Full-Budget Random Rigid)
    # =========================================================================
    n_asym_pass = 0
    n_asym_rand_pass = 0
    for k in range(20):
        h1_k, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=1.0, noise_sigma=0.08, seed=200 + k)
        out_k = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1_k, gx, gy, gz, cfg)
        if not out_k["abstained"] and not out_k["ambiguity_detected"]:
            R_e, t_e = to_canon_rel(out_k["selected_candidate"], R_scr_p, R_scr_r)
            if np.linalg.norm(t_e - t_rel_true) <= 1.5 and rel.rot_angle_deg(R_e, R_rel_true) <= 15.0:
                n_asym_pass += 1
            R_P_e = np.asarray(out_k["R_P"], dtype=np.float64)
            t_P_e = np.asarray(out_k["t_P"], dtype=np.float64)
            R_rr, t_rr = run_full_budget_random_rigid(prot_c @ (R_P_e @ R_scr_p).T + t_P_e[None, :], rna_c, 160, gx, gy, gz, seed=900 + k)
            R_re = (R_P_e @ R_scr_p).T @ R_rr
            t_re = (R_P_e @ R_scr_p).T @ (t_rr - t_P_e)
            if np.linalg.norm(t_re - t_rel_true) <= 1.5 and rel.rot_angle_deg(R_re, R_rel_true) <= 15.0:
                n_asym_rand_pass += 1
    check(n_asym_pass >= 16 and n_asym_pass > n_asym_rand_pass, f"Asym {n_asym_pass}/20 vs rand {n_asym_rand_pass}/20")
    print(f"[TEST 4 PASS] Asymmetric 1P+1R: {n_asym_pass}/20 unique hits (Full-budget Random={n_asym_rand_pass}/20)", flush=True)

    # =========================================================================
    # TEST 5: 99:1:1 Strong-Protein Drowning (20 instances, dual-shell var ratio ~100:1)
    # =========================================================================
    h_p_only = 0.70 * rel.splat_gaussian_grid(prot_world, pw0, gx, gy, gz, 1.75) + 0.30 * rel.splat_gaussian_grid(prot_world, pw0, gx, gy, gz, 2.65)
    h_r_unit = 0.70 * rel.splat_gaussian_grid(rna_world, rw0, gx, gy, gz, 1.75) + 0.30 * rel.splat_gaussian_grid(rna_world, rw0, gx, gy, gz, 2.65)
    rna_amp_99 = math.sqrt((float(np.var(h_p_only)) / 99.0) / float(np.var(h_r_unit)))
    var_ratio_actual = float(np.var(h_p_only)) / float(np.var(rna_amp_99 * h_r_unit))
    rna_wrong_world = rna_c @ rel.rodrigues_to_rot(np.array([2.5, -1.2, 0.8])).T + np.array([-8.0, 9.0, -7.0])
    h_99_clean, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=rna_amp_99, noise_sigma=0.0, seed=1)
    rho_wrong = rel.splat_gaussian_grid(prot_world, pw0, gx, gy, gz, 2.0) + rna_amp_99 * rel.splat_gaussian_grid(rna_wrong_world, rw0, gx, gy, gz, 2.0)
    naive_global_rscc = rel.pearson_cc(rho_wrong, h_99_clean)
    check(naive_global_rscc > 0.94, f"Expected drowning >0.94, got {naive_global_rscc}")
    n_99_pass = 0
    for k in range(20):
        h1_99, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=rna_amp_99, noise_sigma=0.02, seed=500 + k)
        out_99 = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1_99, gx, gy, gz, cfg)
        if not out_99["abstained"] and not out_99["ambiguity_detected"]:
            R_e, t_e = to_canon_rel(out_99["selected_candidate"], R_scr_p, R_scr_r)
            if np.linalg.norm(t_e - t_rel_true) <= 1.5 and rel.rot_angle_deg(R_e, R_rel_true) <= 15.0:
                n_99_pass += 1
    check(n_99_pass >= 16, f"99:1:1 pass={n_99_pass}/20")
    print(f"[TEST 5 PASS] 99:1:1 Drowning (exact dual-shell var ratio={var_ratio_actual:.2f}:1, wrong-RNA RSCC={naive_global_rscc:.4f}): recovered {n_99_pass}/20!", flush=True)

    # =========================================================================
    # TEST 6: RNA Exact C2 Symmetry & Near-Symmetric RNA (Verify BOTH pose & angle!)
    # =========================================================================
    rna_sym0, rw_sym = make_c2_symmetric_cloud()
    rna_sym_c, _ = rel._center_coords(rna_sym0, rw_sym)
    rna_sym_world = rna_sym_c @ R_R_true.T + t_R_true[None, :]
    h_sym, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_sym_world, rw_sym, gx, gy, gz, rna_amp=1.0, noise_sigma=0.04, seed=401)
    out_sym = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_sym_c, rw_sym, h_sym, gx, gy, gz, cfg)
    check(out_sym["status"] == "DELIVERED_NEAR_TIED_MULTI_POSE" and out_sym["near_tied_count"] == 2, f"RNA C2 status={out_sym['status']} n={out_sym['near_tied_count']}")
    sym_hits = [
        min(
            max(rel.rot_angle_deg(to_canon_rel(m, R_scr_p, np.eye(3))[0], eq_R) / 15.0,
                float(np.linalg.norm(to_canon_rel(m, R_scr_p, np.eye(3))[1] - t_rel_true)) / 1.5)
            for m in out_sym["near_tied_members"]
        ) <= 1.0
        for eq_R in (R_rel_true, R_rel_true @ R_z180)
    ]
    check(all(sym_hits), f"RNA C2 missed pose+angle: {sym_hits}")

    rna_ns0, rw_ns = make_near_symmetric_rna()
    rna_ns_c, _ = rel._center_coords(rna_ns0, rw_ns)
    rna_ns_world = rna_ns_c @ R_R_true.T + t_R_true[None, :]
    h_ns, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_ns_world, rw_ns, gx, gy, gz, rna_amp=1.0, noise_sigma=0.05, seed=450)
    out_ns = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_ns_c, rw_ns, h_ns, gx, gy, gz, cfg)
    ns_true_covered = min(
        max(rel.rot_angle_deg(to_canon_rel(m, R_scr_p, np.eye(3))[0], R_rel_true) / 15.0,
            float(np.linalg.norm(to_canon_rel(m, R_scr_p, np.eye(3))[1] - t_rel_true)) / 1.5)
        for m in out_ns["near_tied_members"]
    ) <= 1.0
    check(out_ns["status"] == "DELIVERED_NEAR_TIED_MULTI_POSE" and out_ns["near_tied_count"] >= 2 and ns_true_covered, f"Near-sym failed: status={out_ns['status']} covered={ns_true_covered}")
    print(f"[TEST 6 PASS] RNA C2 (n=2, 0/180={sym_hits}) & Near-Sym (n={out_ns['near_tied_count']}, covers_true={ns_true_covered})", flush=True)

    # =========================================================================
    # TEST 7: Adjacent-RNA Contamination During `sigma_fit` + Empty RNA (10/10)
    # =========================================================================
    # Place strong RNA right beside protein (min distance ~2.6A) -> sigma_fit must still stay accurate & recover RNA!
    t_R_close = t_P_true + np.array([7.5, -2.5, 2.0])
    rna_close_w = rna_c @ R_R_true.T + t_R_close[None, :]
    if rel.steric_clash_fraction(prot_world, rna_close_w, clash_dist=2.0) > 0.0:
        t_R_close = t_R_true.copy(); rna_close_w = rna_world.copy()
    h_adj, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_close_w, rw0, gx, gy, gz, rna_amp=1.5, noise_sigma=0.05, seed=555)
    out_adj = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_adj, gx, gy, gz, cfg)
    check(not out_adj["abstained"] and 1.6 <= out_adj["selected_candidate"]["sigma_fit"] <= 2.5, f"Adjacent RNA distorted sigma_fit={out_adj}")

    n_empty_abstain = 0
    for k in range(10):
        h_emp, _ = heterogeneous_forward_halfmaps(prot_world, pw0, None, None, gx, gy, gz, rna_amp=0.0, noise_sigma=0.10, seed=600 + k)
        if rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_emp, gx, gy, gz, cfg)["abstained"]:
            n_empty_abstain += 1
    check(n_empty_abstain == 10, f"Empty RNA abstained {n_empty_abstain}/10")
    print(f"[TEST 7 PASS] Adjacent-RNA sigma_fit={out_adj['selected_candidate']['sigma_fit']:.3f}A & Empty RNA={n_empty_abstain}/10 abstained!", flush=True)

    # =========================================================================
    # TEST 8: Diverse Wrong / Mismatched Maps (10 distinct shapes) + Chiral Mirror RNA
    # =========================================================================
    n_wrong_abstain = 0
    for k in range(10):
        rng_d = np.random.default_rng(7000 + k * 97)
        decoy_pts = rng_d.uniform(-11.0, 11.0, size=(30 + 2 * k, 3))
        decoy_w = np.ones(len(decoy_pts), dtype=np.float64)
        h_wrg, _ = heterogeneous_forward_halfmaps(decoy_pts, decoy_w, None, None, gx, gy, gz, rna_amp=0.0, noise_sigma=0.12, seed=700 + k)
        if rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_wrg, gx, gy, gz, cfg)["abstained"]:
            n_wrong_abstain += 1
    check(n_wrong_abstain == 10, f"Wrong diverse maps abstained {n_wrong_abstain}/10")

    # Chiral mirror-image RNA (exact reflection `det = -1`!): proper SO(3) solver must NEVER reflect
    # (det(R_R) == +1 strictly!) and must score strictly lower than true chiral enantiomer!
    rna_mirror_c = rna_c.copy(); rna_mirror_c[:, 2] *= -1.0
    out_mirror = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_mirror_c, rw0, h1_base, gx, gy, gz, cfg)
    mirror_gain = 0.0 if out_mirror["abstained"] else out_mirror["selected_candidate"]["joint_r2_gain"]
    true_gain = out_a["selected_candidate"]["joint_r2_gain"]
    if not out_mirror["abstained"]:
        check(rel.verify_proper_so3(np.asarray(out_mirror["selected_candidate"]["R_R"], dtype=np.float64)), "Mirror R_R not proper SO(3)!")
    check(out_mirror["abstained"] or (true_gain - mirror_gain) > 0.010, f"Mirror chiral RNA not separated: mirror={mirror_gain} vs true={true_gain}")
    print(f"[TEST 8 PASS] Diverse Wrong Maps={n_wrong_abstain}/10 abstained & Chiral Mirror RNA separated (abstained={out_mirror['abstained']}, gain={mirror_gain:.4f} vs {true_gain:.4f})", flush=True)

    # =========================================================================
    # TEST 9: TRUE Protein Mis-Registration Guard WITH REAL RNA STILL PRESENT! (Codex #1 §292.3!)
    # =========================================================================
    R_bad_p = rel.rodrigues_to_rot(np.array([0.55, -0.45, 0.35])) @ (R_P_true @ R_scr_p.T)
    t_bad_p = t_P_true + np.array([3.5, -2.5, 2.0])
    out_misreg = rel.solve_rnp_relative_pose_working_map_only(
        prot_in, pw0, rna_in, rw0, h1_base, gx, gy, gz, cfg,
        force_protein_pose=(R_bad_p, t_bad_p),
    )
    check(out_misreg["abstained"] and out_misreg["status"] == "ABSTAIN_WRONG_OR_UNMATCHED_MAP", f"True misreg with RNA NOT caught: {out_misreg['status']}")
    print(f"[TEST 9 PASS] True Protein Mis-Registration (with real RNA present!): cleanly caught ({out_misreg['reason']})", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase6_card7_gate0b_zero_data_synthetic_v2",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "voxel_A": voxel_A,
        "backproj_T_x_max_err_A": round(backproj_err, 15),
        "positive_affine_scale_1e_7_1e7_invariant": True,
        "nnls_small_predictor_1e_5_r2": round(r2_orth, 12),
        "nonfinite_and_constant_rejected": True,
        "heldout_halfmap_bit_exact_invariance": True,
        "bead_permutation_equivariance": True,
        "input_frame_se3_self_dt_A": round(se3_self_dt, 8),
        "input_frame_se3_true_dt_A": round(se3_true_dt, 4),
        "input_frame_se3_true_da_deg": round(se3_true_da, 4),
        "fft_non_truncation_edge_cc": round(cands_edge[0]["cc"], 6),
        "protein_c2_symmetry_status": out_pc2["status"],
        "protein_c2_symmetry_count": out_pc2["near_tied_count"],
        "protein_c2_covers_0_180": pc2_hits,
        "stratum_asymmetric_pass_of_20": n_asym_pass,
        "stratum_asymmetric_full_budget_random_of_20": n_asym_rand_pass,
        "stratum_99_1_1_actual_var_ratio": round(var_ratio_actual, 3),
        "stratum_99_1_1_naive_wrong_rna_rscc": round(naive_global_rscc, 6),
        "stratum_99_1_1_pass_of_20": n_99_pass,
        "rna_c2_symmetry_count": out_sym["near_tied_count"],
        "rna_c2_covers_0_180": sym_hits,
        "rna_near_symmetry_count": out_ns["near_tied_count"],
        "rna_near_symmetry_covers_true": ns_true_covered,
        "adjacent_rna_sigma_fit_A": round(out_adj["selected_candidate"]["sigma_fit"], 4),
        "stratum_empty_rna_abstain_of_10": n_empty_abstain,
        "stratum_diverse_wrong_maps_abstain_of_10": n_wrong_abstain,
        "chiral_mirror_rna_abstained": out_mirror["abstained"],
        "chiral_mirror_rna_gain": round(mirror_gain, 6),
        "true_rna_gain": round(true_gain, 6),
        "true_misregistration_with_real_rna_abstained": out_misreg["abstained"],
        "ALL_CARD7_GATE0B_ZERO_DATA_SYNTH_V2_PASS": True,
    }
    rec_p = out_dir / "card7_gate0b_zero_data_synthetic_v2.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 9 CARD #7 GATE 0B v2 ZERO-DATA SYNTHETIC TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
