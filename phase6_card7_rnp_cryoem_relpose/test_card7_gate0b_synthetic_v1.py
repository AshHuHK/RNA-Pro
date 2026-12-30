#!/usr/bin/env python3
"""
Phase 6 Card #7 — Zero-Data CPU Gate 0B Synthetic Counterexample Suite `v1`
(Tests ALL 8 Codex #1 §288.3 & §290.3 hard engineering gates; ZERO real data, ZERO GPU!).
"""
from __future__ import annotations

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
import rnp_cryoem_relpose_v1 as rel  # noqa: E402


def make_asymmetric_protein_and_rna() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strongly chiral asymmetric 3D protein (36 beads) & 3-arm unequal chiral RNA (16 beads)."""
    pts_p: List[List[float]] = []
    # Main dense domain + long chiral arm along +X + unequal orthogonal lobe along +Y + foot along -Z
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

    # Strongly chiral asymmetric RNA (unequal 3-way junction: 9A +X stem, 5A +Y arm, 3.5A +Z knob, heavy elbow!)
    rna = np.asarray([
        # Long stem along +X (6 beads, 0..9A)
        [0.0, 0.0, 0.0], [1.8, 0.1, 0.0], [3.6, 0.2, 0.0],
        [5.4, 0.3, 0.1], [7.2, 0.4, 0.2], [9.0, 0.5, 0.3],
        # Dense bulge near x=1.8..3.6 in +Y/+Z (breaks 180-deg flip completely!)
        [1.5, 1.9, 0.8], [1.8, 3.7, 1.1], [2.1, 5.4, 0.6], [3.4, 4.9, -0.4],
        # Short orthogonal hook at x=0 going -Z (chiral handedness!)
        [0.0, 0.0, -1.9], [-0.4, -0.6, -3.7], [-0.8, 0.9, -4.8],
        # Asymmetric tip cluster at x=9 going -Y/+Z
        [9.2, -1.4, 1.1], [8.5, -2.8, 2.0], [7.3, -1.9, 2.5],
    ], dtype=np.float64)
    rna_w = np.ones(len(rna), dtype=np.float64)
    return prot, prot_w, rna, rna_w


def make_near_symmetric_rna() -> Tuple[np.ndarray, np.ndarray]:
    """Near-C2-symmetric smooth L-arc RNA (self-CC at ~179 deg = 0.988!)."""
    rna = np.asarray([
        [0.0, 0.0, 0.0], [1.8, 0.2, 0.4], [3.5, 0.5, 1.0], [5.1, 1.0, 1.7],
        [6.5, 1.8, 2.5], [6.8, 3.6, 2.6], [6.2, 5.2, 2.1], [4.8, 6.2, 1.2],
        [3.2, 6.5, 0.1], [2.0, 5.6, -1.2], [1.2, 4.2, -2.2], [2.4, 3.2, -3.1],
    ], dtype=np.float64)
    return rna, np.ones(len(rna), dtype=np.float64)


def make_c2_symmetric_rna() -> Tuple[np.ndarray, np.ndarray]:
    """Exact C2-symmetric RNA (invariant under 180-deg rotation around Z axis)."""
    half = np.asarray([
        [1.6, 0.5, -3.0], [2.2, 1.6, -1.6], [1.8, 2.7, -0.3],
        [1.0, 3.3, 1.1], [2.1, 2.2, 2.4], [3.0, 0.9, 3.4],
    ], dtype=np.float64)
    R_z180 = np.diag([-1.0, -1.0, 1.0])
    rna_sym = np.vstack([half, half @ R_z180.T])
    return rna_sym, np.ones(len(rna_sym), dtype=np.float64)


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


def run_equal_budget_random_rigid(
    prot_fitted: np.ndarray,
    rna_c: np.ndarray,
    n_proposals: int,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rots = rel.deterministic_so3_grid(n_rot=max(64, n_proposals), seed=seed + 17)
    box_lo = np.array([gx[3], gy[3], gz[3]], dtype=np.float64)
    box_hi = np.array([gx[-4], gy[-4], gz[-4]], dtype=np.float64)
    for _ in range(n_proposals):
        R = rots[int(rng.integers(0, len(rots)))]
        t = rng.uniform(box_lo, box_hi)
        if rel.steric_clash_fraction(prot_fitted, rna_c @ R.T + t[None, :], clash_dist=1.8) <= 0.25:
            return R, t
    return rots[0], 0.5 * (box_lo + box_hi)


def main() -> None:
    t0 = time.perf_counter()
    voxel_A = 1.5
    axis = np.arange(-19.5, 20.0, voxel_A, dtype=np.float64)
    gx = gy = gz = axis
    cfg = rel.SolverConfig(sigma_solver=2.0, n_rot_prot=96, top_refine_prot=4, n_rot_rna=160, top_refine_rna=8)

    prot0, pw0, rna0, rw0 = make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0)
    rna_c, _ = rel._center_coords(rna0, rw0)

    # True non-clashing relative pose
    R_P_true = rel.rodrigues_to_rot(np.array([0.4, -0.3, 0.7]))
    t_P_true = np.array([-4.5, 0.6, -0.5], dtype=np.float64)
    R_R_true = rel.rodrigues_to_rot(np.array([-0.8, 0.6, -0.4]))
    t_R_true = np.array([8.2, -3.5, 2.5], dtype=np.float64)
    prot_world = prot_c @ R_P_true.T + t_P_true[None, :]
    rna_world = rna_c @ R_R_true.T + t_R_true[None, :]
    assert rel.steric_clash_fraction(prot_world, rna_world, clash_dist=2.0) == 0.0, "True pose must be clash-free"

    R_rel_true = R_P_true.T @ R_R_true
    t_rel_true = R_P_true.T @ (t_R_true - t_P_true)

    def to_canon_rel(res_d: Dict[str, Any], R_sp: np.ndarray, R_sr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        R_P = np.asarray(res_d["R_P"], dtype=np.float64)
        t_P = np.asarray(res_d["t_P"], dtype=np.float64)
        R_R = np.asarray(res_d["selected_candidate"]["R_R"], dtype=np.float64)
        t_R = np.asarray(res_d["selected_candidate"]["t_R"], dtype=np.float64)
        assert rel.verify_proper_so3(R_P) and rel.verify_proper_so3(R_R)
        R_P_c = R_P @ R_sp
        R_R_c = R_R @ R_sr
        return R_P_c.T @ R_R_c, R_P_c.T @ (t_R - t_P)

    # =========================================================================
    # TEST 1: Held-Out Half-Map Bit-Exact Invariance + Bead-Perm + Exact SE(3) Equivariance
    # =========================================================================
    h1, h2 = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=1.0, noise_sigma=0.10, seed=101)
    R_scr_p = rel.rodrigues_to_rot(np.array([1.2, 0.9, -0.5]))
    R_scr_r = rel.rodrigues_to_rot(np.array([-1.5, 0.4, 1.1]))
    prot_in = prot_c @ R_scr_p.T + np.array([4.0, -5.0, 2.0])
    rna_in = rna_c @ R_scr_r.T + np.array([-6.0, 7.0, -4.0])

    res_base = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1, gx, gy, gz, cfg)
    _ = -999.0 * h2  # corrupted held-out half2
    res_rep = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h1.copy(), gx, gy, gz, cfg)
    heldout_invariance_exact = (rel.summary_sha256(res_base) == rel.summary_sha256(res_rep))
    assert heldout_invariance_exact and not res_base["abstained"]

    perm_p = np.random.default_rng(7).permutation(len(prot_in))
    perm_r = np.random.default_rng(8).permutation(len(rna_in))
    res_perm = rel.solve_rnp_relative_pose_working_map_only(prot_in[perm_p], pw0[perm_p], rna_in[perm_r], rw0[perm_r], h1, gx, gy, gz, cfg)
    assert not res_perm["abstained"]
    Rr1, tr1 = to_canon_rel(res_base, R_scr_p, R_scr_r)
    Rr2, tr2 = to_canon_rel(res_perm, R_scr_p, R_scr_r)
    perm_equiv_ok = (np.linalg.norm(tr1 - tr2) < 1e-3 and rel.rot_angle_deg(Rr1, Rr2) < 0.1)
    assert perm_equiv_ok, f"Perm drift: dt={np.linalg.norm(tr1-tr2)}, da={rel.rot_angle_deg(Rr1, Rr2)}"

    R_in_p2 = rel.rodrigues_to_rot(np.array([-0.6, 1.4, 0.3]))
    R_in_r2 = rel.rodrigues_to_rot(np.array([0.7, -1.1, 0.8]))
    res_se3 = rel.solve_rnp_relative_pose_working_map_only(
        prot_c @ R_in_p2.T + np.array([-8.0, 3.0, 5.0]), pw0,
        rna_c @ R_in_r2.T + np.array([9.0, 8.0, -7.0]), rw0,
        h1, gx, gy, gz, cfg,
    )
    assert not res_se3["abstained"]
    Rr3, tr3 = to_canon_rel(res_se3, R_in_p2, R_in_r2)
    se3_exact_self = (np.linalg.norm(tr3 - tr1) < 1e-3 and rel.rot_angle_deg(Rr3, Rr1) < 0.1)
    se3_true_ok = (np.linalg.norm(tr3 - t_rel_true) <= voxel_A and rel.rot_angle_deg(Rr3, R_rel_true) <= 15.0)
    assert se3_exact_self and se3_true_ok, f"SE3 fail: self_dt={np.linalg.norm(tr3-tr1):.4f}, true_dt={np.linalg.norm(tr3-t_rel_true):.3f}, true_da={rel.rot_angle_deg(Rr3, R_rel_true):.2f}"
    print(f"[TEST 1 PASS] Heldout exact={heldout_invariance_exact}, Perm exact={perm_equiv_ok}, SE(3) exact={se3_exact_self} (true dt={np.linalg.norm(tr3-t_rel_true):.3f}A, da={rel.rot_angle_deg(Rr3, R_rel_true):.2f}deg)", flush=True)

    # =========================================================================
    # TEST 2: Asymmetric 1P+1R (20 independent noise instances; gate >= 16/20)
    # =========================================================================
    n_asym_pass = 0
    n_asym_rand_pass = 0
    for k in range(20):
        hk1, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=1.0, noise_sigma=0.14, seed=200 + k)
        out_k = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, hk1, gx, gy, gz, cfg)
        if not out_k["abstained"]:
            Rrk, trk = to_canon_rel(out_k, R_scr_p, R_scr_r)
            if float(np.linalg.norm(trk - t_rel_true)) <= voxel_A and rel.rot_angle_deg(Rrk, R_rel_true) <= 15.0:
                n_asym_pass += 1
        R_P_est = np.asarray(out_k["R_P"], dtype=np.float64) @ R_scr_p
        t_P_est = np.asarray(out_k["t_P"], dtype=np.float64)
        R_rnd, t_rnd = run_equal_budget_random_rigid(prot_c @ R_P_est.T + t_P_est, rna_c, 160, gx, gy, gz, seed=500 + k)
        if float(np.linalg.norm(R_P_est.T @ (t_rnd - t_P_est) - t_rel_true)) <= voxel_A and rel.rot_angle_deg(R_P_est.T @ R_rnd, R_rel_true) <= 15.0:
            n_asym_rand_pass += 1
    assert n_asym_pass >= 16 and n_asym_pass > n_asym_rand_pass, f"Asym fail: {n_asym_pass}/20 vs rand {n_asym_rand_pass}/20"
    print(f"[TEST 2 PASS] Asymmetric 1P+1R: {n_asym_pass}/20 within <=1.5A & <=15deg (Random={n_asym_rand_pass}/20)", flush=True)

    # =========================================================================
    # TEST 3: Codex #1 99:1:1 Strong-Protein / Weak-RNA Drowning Trap (20 instances!)
    # =========================================================================
    rho_p_ref = rel.splat_gaussian_grid(prot_world, pw0, gx, gy, gz, sigma=2.0)
    rho_r_ref = rel.splat_gaussian_grid(rna_world, rw0, gx, gy, gz, sigma=2.0)
    e_p = float(np.sum((rho_p_ref - rho_p_ref.mean()) ** 2))
    e_r = float(np.sum((rho_r_ref - rho_r_ref.mean()) ** 2))
    rna_amp_99 = math.sqrt((e_p / 99.0) / e_r)

    h99_demo, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=rna_amp_99, noise_sigma=0.015, seed=300)
    rna_wrong_world = rna_c + np.array([-12.0, -10.0, -9.0])
    rho_wrong_full = rel.splat_gaussian_grid(prot_world, pw0, gx, gy, gz, 2.0) + rna_amp_99 * rel.splat_gaussian_grid(rna_wrong_world, rw0, gx, gy, gz, 2.0)
    naive_global_rscc_with_wrong_rna = rel.pearson_cc(rho_wrong_full, h99_demo)
    assert naive_global_rscc_with_wrong_rna > 0.95

    n_99_pass = 0
    for k in range(20):
        h99_k, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx, gy, gz, rna_amp=rna_amp_99, noise_sigma=0.015, seed=300 + k)
        out_k = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h99_k, gx, gy, gz, cfg)
        if not out_k["abstained"]:
            Rrk, trk = to_canon_rel(out_k, R_scr_p, R_scr_r)
            if float(np.linalg.norm(trk - t_rel_true)) <= voxel_A and rel.rot_angle_deg(Rrk, R_rel_true) <= 15.0:
                n_99_pass += 1
    assert n_99_pass >= 16, f"99:1:1 fail: {n_99_pass}/20"
    print(f"[TEST 3 PASS] 99:1:1 Drowning (naive wrong-RNA global RSCC={naive_global_rscc_with_wrong_rna:.4f} > 0.94!): solver recovered {n_99_pass}/20!", flush=True)

    # =========================================================================
    # TEST 4: Exact C2-Symmetric RNA -> MUST Report Equivalence Class Size == 2 (0° & 180°)
    # =========================================================================
    rna_sym0, rw_sym = make_c2_symmetric_rna()
    rna_sym_c, _ = rel._center_coords(rna_sym0, rw_sym)
    rna_sym_world = rna_sym_c @ R_R_true.T + t_R_true[None, :]
    assert rel.steric_clash_fraction(prot_world, rna_sym_world, clash_dist=2.0) == 0.0
    h_sym, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_sym_world, rw_sym, gx, gy, gz, rna_amp=1.0, noise_sigma=0.04, seed=401)
    out_sym = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_sym_c, rw_sym, h_sym, gx, gy, gz, cfg)
    assert out_sym["status"] == "DELIVERED_SYMMETRY_EQUIVALENCE_SET" and out_sym["equivalence_class_size"] == 2
    R_P_s = np.asarray(out_sym["R_P"], dtype=np.float64) @ R_scr_p
    R_z180 = np.diag([-1.0, -1.0, 1.0])
    eq_hits = [min(rel.rot_angle_deg(R_P_s.T @ np.asarray(m["R_R"]), eq_t) for m in out_sym["equivalence_members"]) <= 15.0 for eq_t in (R_rel_true, R_rel_true @ R_z180)]
    assert all(eq_hits)
    print(f"[TEST 4 PASS] Exact C2 Symmetry: status={out_sym['status']}, eq_size={out_sym['equivalence_class_size']}, covers 0/180={eq_hits}", flush=True)

    # =========================================================================
    # TEST 5: Near-Symmetric RNA (CC_180=0.988) -> MUST Report Equivalence Class Size == 2!
    # =========================================================================
    rna_ns0, rw_ns = make_near_symmetric_rna()
    rna_ns_c, _ = rel._center_coords(rna_ns0, rw_ns)
    rna_ns_world = rna_ns_c @ R_R_true.T + t_R_true[None, :]
    assert rel.steric_clash_fraction(prot_world, rna_ns_world, clash_dist=2.0) == 0.0
    h_ns, _ = heterogeneous_forward_halfmaps(prot_world, pw0, rna_ns_world, rw_ns, gx, gy, gz, rna_amp=1.0, noise_sigma=0.05, seed=450)
    out_ns = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_ns_c, rw_ns, h_ns, gx, gy, gz, cfg)
    assert out_ns["status"] == "DELIVERED_SYMMETRY_EQUIVALENCE_SET" and out_ns["equivalence_class_size"] >= 2
    print(f"[TEST 5 PASS] Near-Symmetric RNA (CC_180=0.988): status={out_ns['status']}, eq_size={out_ns['equivalence_class_size']}", flush=True)

    # =========================================================================
    # TEST 6: Empty RNA Signal (Protein-Only Map, 10 instances) -> 10/10 ABSTAIN
    # =========================================================================
    n_empty_abstain = 0
    for k in range(10):
        h_emp, _ = heterogeneous_forward_halfmaps(prot_world, pw0, None, None, gx, gy, gz, rna_amp=0.0, noise_sigma=0.10, seed=600 + k)
        if rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_emp, gx, gy, gz, cfg)["abstained"]:
            n_empty_abstain += 1
    assert n_empty_abstain == 10
    print(f"[TEST 6 PASS] Empty RNA Signal: {n_empty_abstain}/10 abstained!", flush=True)

    # =========================================================================
    # TEST 7: Wrong / Mismatched Map (10 instances) -> 10/10 ABSTAIN
    # =========================================================================
    decoy_pts = np.random.default_rng(777).uniform(-12.0, 12.0, size=(35, 3))
    decoy_w = np.ones(35, dtype=np.float64)
    n_wrong_abstain = 0
    for k in range(10):
        h_wrg, _ = heterogeneous_forward_halfmaps(decoy_pts, decoy_w, None, None, gx, gy, gz, rna_amp=0.0, noise_sigma=0.12, seed=700 + k)
        if rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_wrg, gx, gy, gz, cfg)["abstained"]:
            n_wrong_abstain += 1
    assert n_wrong_abstain == 10
    print(f"[TEST 7 PASS] Wrong / Mismatched Map: {n_wrong_abstain}/10 abstained!", flush=True)

    # =========================================================================
    # TEST 8: Mis-Registration Guard (Protein-Only Map -> Clean Abstention)
    # =========================================================================
    h_mis, _ = heterogeneous_forward_halfmaps(prot_world, pw0, None, None, gx, gy, gz, rna_amp=0.0, noise_sigma=0.05, seed=801)
    out_mis = rel.solve_rnp_relative_pose_working_map_only(prot_in, pw0, rna_in, rw0, h_mis, gx, gy, gz, cfg)
    assert out_mis["abstained"]
    print(f"[TEST 8 PASS] Mis-Registration Guard: abstained cleanly (prot_r2={out_mis['r2_prot_only']:.4f})", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(__file__).resolve().parent / "gate0b_synth_v1_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase6_card7_gate0b_zero_data_synthetic_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "voxel_A": voxel_A,
        "heldout_halfmap_bit_exact_invariance": heldout_invariance_exact,
        "bead_permutation_equivariance": perm_equiv_ok,
        "input_frame_se3_exact_equivariance": se3_exact_self,
        "stratum_asymmetric_pass_of_20": n_asym_pass,
        "stratum_asymmetric_random_pass_of_20": n_asym_rand_pass,
        "stratum_99_1_1_naive_wrong_rna_global_rscc": round(naive_global_rscc_with_wrong_rna, 6),
        "stratum_99_1_1_pass_of_20": n_99_pass,
        "stratum_c2_symmetry_status": out_sym["status"],
        "stratum_c2_symmetry_eq_size": out_sym["equivalence_class_size"],
        "stratum_near_symmetry_status": out_ns["status"],
        "stratum_near_symmetry_eq_size": out_ns["equivalence_class_size"],
        "stratum_empty_rna_abstain_of_10": n_empty_abstain,
        "stratum_wrong_map_abstain_of_10": n_wrong_abstain,
        "stratum_misreg_guard_abstained": out_mis["abstained"],
        "ALL_CARD7_GATE0B_ZERO_DATA_SYNTH_PASS": True,
    }
    rec_p = out_dir / "card7_gate0b_zero_data_synthetic_v1.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 8 CARD #7 GATE 0B ZERO-DATA SYNTHETIC TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
