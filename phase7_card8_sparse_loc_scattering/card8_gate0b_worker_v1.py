#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Unprivileged Blind Worker / DUT (`card8_gate0b_worker_v1.py`).

STRICT ISOLATION:
  - NEVER imports generator or verifier modules.
  - Receives ONLY strictly whitelisted blind JSON inputs (no paths, seeds, stratum tags,
    arm flags, truth labels, or unchosen query answers).
  - Designed to execute under uid=euid=gid=egid=65534 (nobody), groups=[], -I -B,
    single-thread env, CUDA_VISIBLE_DEVICES="", zero network.
  - Gate 0B-3 commit/decode execute in 100% pure Python stdlib (zero NumPy import overhead)
    while preserving fresh OS-level nobody subprocess isolation per counterfactual branch.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Import only pure math/physics primitives from sibling common module (NO top-level numpy!)
THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from card8_gate0b_common_v1 import (  # noqa: E402
    DUAL_SEP_DEG,
    DUAL_SEP_T,
    EPS_DET,
    EPS_ORTHO,
    POS_TOL_DEG,
    POS_TOL_T,
    SIGMA_WORK_FF,
    apply_pose,
    axis_angle_to_so3,
    canonical_json_bytes,
    compatible_classes_for_y,
    debye_scattering,
    evaluate_restraint_value,
    exact_decoder_decision,
    load_json_strict_no_dup,
    poses_disjoint_under_symmetry,
    project_so3,
    restraint_violation,
    same_transform_pose_match,
    sha256_canonical,
    validate_so3,
    whitened_nuisance_fit,
    worst_case_surviving_classes_blind,
)


def _runtime_env_audit() -> Dict[str, Any]:
    return {
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "groups": sorted(os.getgroups()),
        "sys_flags_isolated": bool(sys.flags.isolated),
        "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "numpy_loaded": ("numpy" in sys.modules),
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
    }


# ============================================================================
# Gate 0B-1 Layer 1: Fixed-Candidate-Library Selector (S0 / S_loc / S_perm)
# ============================================================================

def solve_gate0b1_layer1(pkt: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np

    P = np.asarray(pkt["P_coords"], dtype=np.float64)
    R_local = np.asarray(pkt["R_local_coords"], dtype=np.float64)
    cands = pkt["candidates"]
    restraints = pkt.get("restraints", None)

    # S0 observation-blind baseline: restraints is None -> validate all M candidates equally, select canonical first
    if restraints is None:
        for c in cands:
            v = validate_so3(np.asarray(c["R"], dtype=np.float64), EPS_ORTHO, EPS_DET)
            if not v["ok"]:
                raise RuntimeError(f"ERR_INVALID_CAND_SO3:{v}")
        c0 = cands[0]
        R0 = np.asarray(c0["R"], dtype=np.float64)
        return {
            "status": "UNIQUE_POSE",
            "selected_cid": c0["cid"],
            "selected_class": c0["equiv_class"],
            "R": R0.tolist(),
            "t": [float(x) for x in c0["t"]],
            "compatible_classes": [c0["equiv_class"]],
            "n_candidates_evaluated": len(cands),
        }

    # Evaluate every candidate under working restraints
    compat_by_class: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}
    for c in cands:
        Rc = np.asarray(c["R"], dtype=np.float64)
        tc = np.asarray(c["t"], dtype=np.float64)
        v = validate_so3(Rc, EPS_ORTHO, EPS_DET)
        if not v["ok"]:
            raise RuntimeError(f"ERR_INVALID_CAND_SO3:{v}")
        max_viol = 0.0
        sq_res = 0.0
        for r in restraints:
            viol = restraint_violation(r, P, R_local, Rc, tc)
            if viol > max_viol:
                max_viol = viol
            if r["kind"] in ("dist_exact", "half_sq_dist", "sq_dist"):
                diff = evaluate_restraint_value(r, P, R_local, Rc, tc) - float(r["value"])
                sq_res += diff * diff
            else:
                sq_res += viol * viol
        if max_viol <= 1e-9:
            cls = c["equiv_class"]
            key = (sq_res, c["cid"])
            if cls not in compat_by_class or key < (compat_by_class[cls][0], compat_by_class[cls][1]):
                compat_by_class[cls] = (sq_res, c["cid"], c)

    compat_classes = sorted(compat_by_class.keys())
    if len(compat_classes) == 0:
        return {
            "status": "REFUSED_INFEASIBLE",
            "selected_cid": None,
            "selected_class": None,
            "R": None,
            "t": None,
            "compatible_classes": [],
            "n_candidates_evaluated": len(cands),
        }
    if len(compat_classes) > 1:
        return {
            "status": "AMBIGUOUS_MULTI_CLASS",
            "selected_cid": None,
            "selected_class": None,
            "R": None,
            "t": None,
            "compatible_classes": compat_classes,
            "n_candidates_evaluated": len(cands),
        }
    cls = compat_classes[0]
    _, cid, best_c = compat_by_class[cls]
    return {
        "status": "UNIQUE_POSE",
        "selected_cid": cid,
        "selected_class": cls,
        "R": np.asarray(best_c["R"], dtype=np.float64).tolist(),
        "t": [float(x) for x in best_c["t"]],
        "compatible_classes": [cls],
        "n_candidates_evaluated": len(cands),
    }


# ============================================================================
# Gate 0B-1 Layer 2: Continuous SE(3) Proposer & Multi-Mode Detector (No GT Init)
# ============================================================================

def _deterministic_so3_grid(n_rot: int = 48) -> List[Any]:
    """Deterministic Hopf / Fibonacci rotation grid on SO(3) (strictly truth-independent)."""
    import numpy as np

    rots: List[Any] = [np.eye(3, dtype=np.float64)]
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    n_dir = max(1, n_rot // 4)
    for k in range(n_dir):
        z = 1.0 - 2.0 * (k + 0.5) / n_dir
        r_xy = math.sqrt(max(0.0, 1.0 - z * z))
        az = 2.0 * math.pi * k / phi
        axis = np.array([r_xy * math.cos(az), r_xy * math.sin(az), z], dtype=np.float64)
        for ang in (0.5 * math.pi, math.pi, 1.5 * math.pi, 0.25 * math.pi):
            if len(rots) >= n_rot:
                break
            rots.append(axis_angle_to_so3(axis, ang))
    return rots[:n_rot]


def _kabsch_so3(X_local: Any, Y_world: Any) -> Tuple[Any, Any]:
    """Proper Kabsch SO(3) alignment Y_world ≈ X_local @ R.T + t with det(R) = +1."""
    import numpy as np

    cx = np.mean(X_local, axis=0)
    cy = np.mean(Y_world, axis=0)
    Xc = X_local - cx[None, :]
    Yc = Y_world - cy[None, :]
    H = Yc.T @ Xc
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    t = cy - R @ cx
    return project_so3(R), t


def _trilateration_proposals(
    P: Any,
    R_local: Any,
    restraints: List[Dict[str, Any]],
    scale_L: float,
    t_bound: float,
) -> List[Tuple[Any, Any]]:
    """
    Pure working-data linear trilateration proposals:
      - Full 3D span (>=4 non-coplanar anchors per mobile point): exact linear solve -> proper Kabsch SO(3).
      - Coplanar anchor span (2D plane, e.g. O,X,Y): solves 2D projection + BOTH +/- normal signs,
        explicitly proposing BOTH mirror sides (+h and -h) without hardcoding any coordinate axis!
    """
    import numpy as np

    by_r: Dict[int, List[Tuple[Any, float]]] = {}
    for r in restraints:
        if r["kind"] in ("dist_exact", "half_sq_dist", "sq_dist"):
            a = P[int(r["p_idx"])]
            if r["kind"] == "dist_exact":
                d2 = float(r["value"]) ** 2
            elif r["kind"] == "half_sq_dist":
                d2 = 2.0 * float(r["value"])
            else:
                d2 = float(r["value"])
            if d2 >= 0.0:
                by_r.setdefault(int(r["r_idx"]), []).append((a, d2))

    point_solutions: Dict[int, List[Any]] = {}
    for r_idx, obs in sorted(by_r.items()):
        if len(obs) < 3:
            continue
        A_pts = np.array([o[0] for o in obs], dtype=np.float64)
        d2s = np.array([o[1] for o in obs], dtype=np.float64)
        a0 = A_pts[0]
        M = 2.0 * (A_pts[1:] - a0[None, :])
        rhs = np.sum(A_pts[1:] ** 2, axis=1) - float(np.dot(a0, a0)) - (d2s[1:] - d2s[0])
        U, S, Vt = np.linalg.svd(M, full_matrices=True)
        if len(S) >= 3 and S[2] > 1e-4 * scale_L:
            x_sol, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
            point_solutions[r_idx] = [x_sol]
        elif len(S) >= 2 and S[1] > 1e-4 * scale_L:
            S_inv = np.array([1.0 / S[0], 1.0 / S[1]], dtype=np.float64)
            x_plane = (Vt[:2].T @ (S_inv * (U[:, :2].T @ rhs)))
            n_vec = Vt[2]
            n_vec = n_vec / float(np.linalg.norm(n_vec))
            diff0 = x_plane - a0
            alpha0 = float(np.dot(diff0, n_vec))
            base = x_plane - alpha0 * n_vec
            rem = d2s[0] - float(np.dot(base - a0, base - a0))
            if rem >= -1e-6 * scale_L * scale_L:
                z = math.sqrt(max(0.0, rem))
                if z > 1e-4 * scale_L:
                    point_solutions[r_idx] = [base + z * n_vec, base - z * n_vec]
                else:
                    point_solutions[r_idx] = [base]

    solved_ids = sorted(point_solutions.keys())
    if len(solved_ids) < 3:
        return []

    proposals: List[Tuple[Any, Any]] = []
    use_ids = solved_ids[:3]
    X_loc = R_local[use_ids]
    v1 = X_loc[1] - X_loc[0]
    v2 = X_loc[2] - X_loc[0]
    if float(np.linalg.norm(np.cross(v1, v2))) < 1e-5 * scale_L * scale_L:
        return []

    combos: List[List[Any]] = [[]]
    for rid in use_ids:
        combos = [c + [pt] for c in combos for pt in point_solutions[rid]]
    for pts in combos:
        Y_w = np.array(pts, dtype=np.float64)
        R_hat, t_hat = _kabsch_so3(X_loc, Y_w)
        if np.all(np.abs(t_hat) <= t_bound + 1e-6):
            proposals.append((R_hat, t_hat))
    return proposals


def _restraint_residuals_and_jacobian(
    restraints: List[Dict[str, Any]],
    P: Any,
    R_local: Any,
    R: Any,
    t: Any,
) -> Tuple[Any, Any, float, float]:
    """
    Compute residual vector r_vec, 6-DOF analytical Jacobian J (w.r.t. [dt, domega] around mobile origin),
    max_violation (beyond working tolerance), and min_slack for inequality restraints.
    """
    import numpy as np

    R_mob = apply_pose(R_local, R, t)
    res_list: List[float] = []
    jac_rows: List[Any] = []
    max_viol = 0.0
    min_slack = float("inf")

    for r in restraints:
        kind = r["kind"]
        if kind in ("dist_exact", "half_sq_dist", "sq_dist"):
            a = P[int(r["p_idx"])]
            b_rot = R @ R_local[int(r["r_idx"])]
            d = (t + b_rot) - a
            dist = float(np.linalg.norm(d))
            target = float(r["value"])
            tol = float(r["tol"])
            if kind == "dist_exact":
                val = dist
                err = val - target
                inv_d = 1.0 / max(dist, 1e-12)
                g_t = d * inv_d
                g_w = np.cross(b_rot, d) * inv_d
            elif kind == "half_sq_dist":
                val = 0.5 * float(np.dot(d, d))
                err = val - target
                g_t = d
                g_w = np.cross(b_rot, d)
            else:
                val = float(np.dot(d, d))
                err = val - target
                g_t = 2.0 * d
                g_w = 2.0 * np.cross(b_rot, d)
            viol = max(0.0, abs(err) - tol)
            max_viol = max(max_viol, viol)
            min_slack = 0.0
            res_list.append(err)
            jac_rows.append(np.concatenate([g_t, g_w]))
        elif kind in ("dist_upper", "air_patch"):
            if kind == "dist_upper":
                p_i = int(r["p_idx"])
                r_j = int(r["r_idx"])
                a = P[p_i]
                b_rot = R @ R_local[r_j]
                d = (t + b_rot) - a
                dist = float(np.linalg.norm(d))
            else:
                p_ids = [int(i) for i in r["p_indices"]]
                r_ids = [int(j) for j in r["r_indices"]]
                diffs = R_mob[r_ids][:, None, :] - P[p_ids][None, :, :]
                dists = np.linalg.norm(diffs, axis=-1)
                flat_idx = int(np.argmin(dists))
                ri_loc, pi_loc = divmod(flat_idx, len(p_ids))
                a = P[p_ids[pi_loc]]
                b_rot = R @ R_local[r_ids[ri_loc]]
                d = (t + b_rot) - a
                dist = float(dists[ri_loc, pi_loc])
            ub = float(r["upper_bound"]) + float(r.get("tol", 0.0))
            slack = ub - dist
            min_slack = min(min_slack, slack)
            viol = max(0.0, dist - ub)
            max_viol = max(max_viol, viol)
            if viol > 0.0:
                inv_d = 1.0 / max(dist, 1e-12)
                res_list.append(viol)
                jac_rows.append(np.concatenate([d * inv_d, np.cross(b_rot, d) * inv_d]))
            else:
                res_list.append(0.0)
                jac_rows.append(np.zeros(6, dtype=np.float64))

    r_vec = np.asarray(res_list, dtype=np.float64)
    J = np.vstack(jac_rows) if jac_rows else np.zeros((0, 6), dtype=np.float64)
    return r_vec, J, max_viol, min_slack


def _refine_lm_se3(
    P: Any,
    R_local: Any,
    restraints: List[Dict[str, Any]],
    R0: Any,
    t0: Any,
    t_bound: float,
    scale_L: float,
    max_iter: int = 45,
) -> Tuple[Any, Any, float, float]:
    """Damped Gauss-Newton / Levenberg-Marquardt on SO(3) x [-t_bound, t_bound]^3."""
    import numpy as np

    R = project_so3(R0)
    t = np.clip(np.asarray(t0, dtype=np.float64), -t_bound, t_bound)
    lam = 1e-3
    r_vec, J, max_viol, _ = _restraint_residuals_and_jacobian(restraints, P, R_local, R, t)
    cost = 0.5 * float(np.dot(r_vec, r_vec))
    for _ in range(max_iter):
        if cost < 1e-18:
            break
        Js = J.copy()
        if Js.shape[0] == 0:
            break
        Js[:, 3:] /= scale_L
        H = Js.T @ Js + lam * np.eye(6, dtype=np.float64)
        g = Js.T @ r_vec
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        dt = step[:3]
        dw = step[3:] / scale_L
        dt_norm = float(np.linalg.norm(dt))
        if dt_norm > 0.5 * scale_L:
            dt = dt * (0.5 * scale_L / dt_norm)
        dw_norm = float(np.linalg.norm(dw))
        if dw_norm > 0.5:
            dw = dw * (0.5 / dw_norm)
        t_new = np.clip(t + dt, -t_bound, t_bound)
        R_new = project_so3(axis_angle_to_so3(dw, float(np.linalg.norm(dw))) @ R)
        r_new, J_new, mv_new, _ = _restraint_residuals_and_jacobian(restraints, P, R_local, R_new, t_new)
        c_new = 0.5 * float(np.dot(r_new, r_new))
        if c_new < cost:
            R, t, r_vec, J, max_viol, cost = R_new, t_new, r_new, J_new, mv_new, c_new
            lam = max(1e-7, lam * 0.5)
            if float(np.linalg.norm(dt)) < 1e-9 and float(np.linalg.norm(dw)) < 1e-9:
                break
        else:
            lam = min(1e6, lam * 5.0)
    return R, t, max_viol, cost


def solve_gate0b1_layer2(pkt: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np

    P = np.asarray(pkt["P_coords"], dtype=np.float64)
    R_local = np.asarray(pkt["R_local_coords"], dtype=np.float64)
    scale_L = float(pkt["scale_L"])
    t_bound = float(pkt["domain_t_bound"])
    sym_ops = pkt.get("sym_ops") or [{"name": "identity"}]
    restraints = pkt.get("restraints", None)

    # S0 observation-blind baseline (equal deterministic 48-start grid, zero observations -> canonical pose 0)
    if restraints is None:
        grid_rots = _deterministic_so3_grid(48)
        R0 = grid_rots[0]
        return {
            "status": "UNIQUE_POSE",
            "R": R0.tolist(),
            "t": [0.0, 0.0, 0.0],
            "proposed_modes": [{"R": R0.tolist(), "t": [0.0, 0.0, 0.0]}],
            "n_starts": len(grid_rots),
        }

    # Empty restraint list (K=0): continuous entire domain is feasible -> AMBIGUOUS
    if len(restraints) == 0:
        return {
            "status": "AMBIGUOUS_MULTI_CLASS",
            "R": None,
            "t": None,
            "proposed_modes": [],
            "n_starts": 0,
            "ambiguity_reason": "EMPTY_RESTRAINTS_CONTINUOUS_MANIFOLD",
        }

    p_used = []
    r_used = []
    for r in restraints:
        if "p_idx" in r:
            p_used.append(P[int(r["p_idx"])])
            r_used.append(R_local[int(r["r_idx"])])
        elif "p_indices" in r:
            p_used.append(np.mean(P[[int(i) for i in r["p_indices"]]], axis=0))
            r_used.append(np.mean(R_local[[int(j) for j in r["r_indices"]]], axis=0))
    p_cent = np.mean(np.array(p_used), axis=0) if p_used else np.zeros(3)
    r_cent = np.mean(np.array(r_used), axis=0) if r_used else np.zeros(3)

    # Build deterministic start pool (ZERO ground truth!)
    starts: List[Tuple[Any, Any]] = []
    starts.extend(_trilateration_proposals(P, R_local, restraints, scale_L, t_bound))

    grid_rots = _deterministic_so3_grid(48)
    if len(p_used) >= 3:
        Pc_arr = np.array(p_used) - p_cent[None, :]
        _, _, Vt_p = np.linalg.svd(Pc_arr, full_matrices=True)
        n_minor = Vt_p[-1]
    else:
        n_minor = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for idx, Rg in enumerate(grid_rots):
        t_base = p_cent - Rg @ r_cent
        if idx % 3 == 1:
            t_base = t_base + 0.35 * scale_L * n_minor
        elif idx % 3 == 2:
            t_base = t_base - 0.35 * scale_L * n_minor
        starts.append((Rg, np.clip(t_base, -t_bound, t_bound)))

    feasible_modes: List[Tuple[float, Any, Any]] = []
    for R0, t0 in starts:
        R_ref, t_ref, mv, cost = _refine_lm_se3(P, R_local, restraints, R0, t0, t_bound, scale_L, max_iter=45)
        v = validate_so3(R_ref, EPS_ORTHO, EPS_DET)
        if not v["ok"]:
            raise RuntimeError(f"ERR_REFINED_SO3_INVALID:{v}")
        if mv <= 1e-4 * scale_L:
            feasible_modes.append((cost, R_ref, t_ref))

    if not feasible_modes:
        return {
            "status": "REFUSED_INFEASIBLE",
            "R": None,
            "t": None,
            "proposed_modes": [],
            "n_starts": len(starts),
        }

    # Check continuous nullspace / slack manifold on the best feasible mode!
    feasible_modes.sort(key=lambda x: x[0])
    _, R_best, t_best = feasible_modes[0]
    _, J_best, _, min_slack = _restraint_residuals_and_jacobian(restraints, P, R_local, R_best, t_best)
    Js = J_best.copy()
    if Js.shape[0] > 0:
        Js[:, 3:] /= scale_L
        _, S_j, Vt_j = np.linalg.svd(Js, full_matrices=True)
        rank_j = int(np.sum(S_j > 1e-5 * max(1.0, float(S_j[0])))) if len(S_j) > 0 else 0
    else:
        rank_j = 0
        Vt_j = np.eye(6, dtype=np.float64)

    if rank_j < 6 or min_slack > 0.05 * scale_L:
        null_vecs = Vt_j[rank_j:] if rank_j < 6 else np.eye(6, dtype=np.float64)
        for nv in null_vecs:
            for mag in (0.30 * scale_L, -0.30 * scale_L, 0.70 * scale_L, -0.70 * scale_L):
                dt = nv[:3] * mag
                dw = (nv[3:] / scale_L) * mag
                if float(np.linalg.norm(nv[3:])) > 0.5:
                    ang = 0.75 * (1.0 if mag > 0 else -1.0)
                    dw = (nv[3:] / float(np.linalg.norm(nv[3:]))) * ang
                t_probe = np.clip(t_best + dt, -t_bound, t_bound)
                R_probe = project_so3(axis_angle_to_so3(dw, float(np.linalg.norm(dw))) @ R_best)
                R_ref, t_ref, mv_p, cost_p = _refine_lm_se3(P, R_local, restraints, R_probe, t_probe, t_bound, scale_L, max_iter=20)
                if mv_p <= 1e-4 * scale_L:
                    feasible_modes.append((cost_p, R_ref, t_ref))

    # Cluster feasible modes modulo physical symmetry
    clusters: List[Tuple[float, Any, Any]] = []
    feasible_modes.sort(key=lambda x: x[0])
    for cost, Rm, tm in feasible_modes:
        merged = False
        for _, Rc, tc in clusters:
            m = same_transform_pose_match(Rm, tm, Rc, tc, sym_ops=sym_ops, tol_t=0.08 * scale_L, tol_deg=10.0)
            if m["matched"]:
                merged = True
                break
        if not merged:
            clusters.append((cost, Rm, tm))

    has_disjoint_pair = False
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            if poses_disjoint_under_symmetry(
                clusters[i][1], clusters[i][2], clusters[j][1], clusters[j][2],
                sym_ops=sym_ops, sep_t=0.2 * scale_L, sep_deg=30.0,
            ):
                has_disjoint_pair = True
                break
        if has_disjoint_pair:
            break

    modes_out = [{"R": Rm.tolist(), "t": [float(x) for x in tm], "cost": float(c)} for c, Rm, tm in clusters[:8]]
    if has_disjoint_pair:
        return {
            "status": "AMBIGUOUS_MULTI_CLASS",
            "R": None,
            "t": None,
            "proposed_modes": modes_out,
            "n_starts": len(starts),
            "n_clusters": len(clusters),
        }

    _, R_win, t_win = clusters[0]
    return {
        "status": "UNIQUE_POSE",
        "R": R_win.tolist(),
        "t": [float(x) for x in t_win],
        "proposed_modes": modes_out,
        "n_starts": len(starts),
        "n_clusters": len(clusters),
    }


# ============================================================================
# Gate 0B-2: Conditional Scattering (SAXS/SANS) Worker + Weak-Subspace Jacobian Audit
# ============================================================================

def _audit_weak_subspace_scattering_jacobian(
    P: Any,
    R_local: Any,
    weights_all: Any,
    loc_restraints: List[Dict[str, Any]],
    R_pose: Any,
    t_pose: Any,
    q_work: Any,
    sigma_ff: float,
    scale_L: float,
    alpha_hat: float,
    Linv: Any,
    Qn: Any,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.0 §3.1: Scale translations & rotations to common dimensionless coordinates
    [dt / L, domega], whiten scattering Jacobian by working noise covariance Linv,
    project orthogonal to nuisance subspace Qn, restrict to localization weak/null subspace V_weak,
    and audit singular values!
    """
    import numpy as np

    _, J_loc, _, _ = _restraint_residuals_and_jacobian(loc_restraints, P, R_local, R_pose, t_pose)
    if J_loc.shape[0] > 0:
        # Convert J_loc w.r.t. [dt, domega] -> dimensionless [dt/L, domega] by scaling translation cols by L
        J_loc_dim = J_loc.copy()
        J_loc_dim[:, :3] *= scale_L
        _, s_loc, Vt_loc = np.linalg.svd(J_loc_dim, full_matrices=True)
        rank_loc = int(np.sum(s_loc > 1e-4 * max(1.0, float(s_loc[0])))) if len(s_loc) > 0 else 0
        V_weak = Vt_loc[rank_loc:].T  # (6, k_weak)
    else:
        rank_loc = 0
        V_weak = np.eye(6, dtype=np.float64)

    k_weak = int(V_weak.shape[1])
    if k_weak == 0:
        return {"loc_rank": rank_loc, "weak_dim": 0, "proj_weak_svs": [], "proj_weak_s_min": 0.0, "proj_weak_s_max": 0.0}

    # Central finite-difference Jacobian of alpha_hat * I_model(q_work) w.r.t. dimensionless [dt/L, domega]
    eps = 1e-5
    J_scat = np.zeros((q_work.shape[0], 6), dtype=np.float64)
    for k in range(6):
        if k < 3:
            dt = np.zeros(3, dtype=np.float64)
            dt[k] = eps * scale_L
            Ip = alpha_hat * debye_scattering(np.vstack([P, apply_pose(R_local, R_pose, t_pose + dt)]), weights_all, q_work, sigma_ff)
            Im = alpha_hat * debye_scattering(np.vstack([P, apply_pose(R_local, R_pose, t_pose - dt)]), weights_all, q_work, sigma_ff)
        else:
            axis = np.zeros(3, dtype=np.float64)
            axis[k - 3] = 1.0
            Rp = project_so3(axis_angle_to_so3(axis, eps) @ R_pose)
            Rm = project_so3(axis_angle_to_so3(axis, -eps) @ R_pose)
            Ip = alpha_hat * debye_scattering(np.vstack([P, apply_pose(R_local, Rp, t_pose)]), weights_all, q_work, sigma_ff)
            Im = alpha_hat * debye_scattering(np.vstack([P, apply_pose(R_local, Rm, t_pose)]), weights_all, q_work, sigma_ff)
        J_scat[:, k] = (Ip - Im) / (2.0 * eps)

    # Whiten and project orthogonal to nuisance subspace Nw (orthonormal basis Qn)
    J_w = Linv @ J_scat
    J_perp = J_w - Qn @ (Qn.T @ J_w)
    J_proj_weak = J_perp @ V_weak
    svs = [float(x) for x in np.linalg.svd(J_proj_weak, compute_uv=False)]
    return {
        "loc_rank": rank_loc,
        "weak_dim": k_weak,
        "proj_weak_svs": [round(x, 6) for x in svs],
        "proj_weak_s_min": float(svs[-1]) if svs else 0.0,
        "proj_weak_s_max": float(svs[0]) if svs else 0.0,
    }


def solve_gate0b2_scat(pkt: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np

    P = np.asarray(pkt["P_coords"], dtype=np.float64)
    P_w = np.asarray(pkt["P_weights"], dtype=np.float64)
    R_local = np.asarray(pkt["R_local_coords"], dtype=np.float64)
    R_w = np.asarray(pkt["R_weights"], dtype=np.float64)
    scale_L = float(pkt["scale_L"])
    cands = pkt["candidates"]
    loc_restraints = pkt["loc_restraints"]
    I_work_raw = pkt.get("I_work", None)

    compat_cands: List[Dict[str, Any]] = []
    compat_classes_set = set()
    for c in cands:
        Rc = np.asarray(c["R"], dtype=np.float64)
        tc = np.asarray(c["t"], dtype=np.float64)
        v = validate_so3(Rc, EPS_ORTHO, EPS_DET)
        if not v["ok"]:
            raise RuntimeError(f"ERR_INVALID_CAND_SO3:{v}")
        max_viol = 0.0
        for r in loc_restraints:
            viol = restraint_violation(r, P, R_local, Rc, tc)
            if viol > max_viol:
                max_viol = viol
        if max_viol <= 1e-9:
            compat_cands.append(c)
            compat_classes_set.add(c["equiv_class"])

    compat_classes = sorted(compat_classes_set)
    if len(compat_classes) == 0:
        return {
            "status": "REFUSED_INFEASIBLE",
            "selected_cid": None,
            "selected_class": None,
            "R": None,
            "t": None,
            "compatible_classes": [],
            "reason": "LOC_INFEASIBLE",
        }
    if len(compat_classes) == 1:
        c_win = sorted(compat_cands, key=lambda x: x["cid"])[0]
        return {
            "status": "UNIQUE_POSE",
            "selected_cid": c_win["cid"],
            "selected_class": compat_classes[0],
            "R": np.asarray(c_win["R"], dtype=np.float64).tolist(),
            "t": [float(x) for x in c_win["t"]],
            "compatible_classes": compat_classes,
            "reason": "RESOLVED_BY_LOC_ALONE",
        }

    if I_work_raw is None:
        return {
            "status": "AMBIGUOUS_MULTI_CLASS",
            "selected_cid": None,
            "selected_class": None,
            "R": None,
            "t": None,
            "compatible_classes": compat_classes,
            "reason": "LOC_AMBIGUOUS_NO_SCATTERING",
        }

    q_work = np.asarray(pkt["q_work"], dtype=np.float64)
    I_work = np.asarray(I_work_raw, dtype=np.float64)
    cov_work = np.asarray(pkt["cov_work"], dtype=np.float64)
    tau_infeas = float(pkt["tau_infeas"])
    tau_near_deg = float(pkt["tau_near_deg"])
    tau_chi2_gap = float(pkt["tau_chi2_gap"])
    sigma_ff = float(pkt.get("sigma_work_ff", SIGMA_WORK_FF))

    weights_all = np.concatenate([P_w, R_w])
    best_by_class: Dict[str, Dict[str, Any]] = {}
    for c in compat_cands:
        Rc = np.asarray(c["R"], dtype=np.float64)
        tc = np.asarray(c["t"], dtype=np.float64)
        coords_all = np.vstack([P, apply_pose(R_local, Rc, tc)])
        I_mod = debye_scattering(coords_all, weights_all, q_work, sigma_ff=sigma_ff)
        fit = whitened_nuisance_fit(I_work, I_mod, q_work, cov_work)
        cls = c["equiv_class"]
        if cls not in best_by_class or (fit["chi2"], c["cid"]) < (best_by_class[cls]["chi2"], best_by_class[cls]["cid"]):
            best_by_class[cls] = {
                "chi2": fit["chi2"],
                "cid": c["cid"],
                "cls": cls,
                "R": Rc,
                "t": tc,
                "alpha": fit["alpha"],
                "m_perp": fit["m_perp"],
                "Linv": fit["Linv"],
                "Qn": fit["Qn"],
            }

    ranked = sorted(best_by_class.values(), key=lambda x: (x["chi2"], x["cid"]))
    dof = max(1, len(q_work) - 3)
    best = ranked[0]
    second = ranked[1]
    chi2_per_dof = best["chi2"] / float(dof)
    delta_pair = float(np.linalg.norm(best["m_perp"] - second["m_perp"]))
    chi2_gap = float(second["chi2"] - best["chi2"])
    weak_jac_audit = _audit_weak_subspace_scattering_jacobian(
        P, R_local, weights_all, loc_restraints, best["R"], best["t"],
        q_work, sigma_ff, scale_L, best["alpha"], best["Linv"], best["Qn"],
    )

    if chi2_per_dof > tau_infeas:
        return {
            "status": "REFUSED_INFEASIBLE",
            "selected_cid": None,
            "selected_class": None,
            "R": None,
            "t": None,
            "compatible_classes": [],
            "chi2_per_dof": chi2_per_dof,
            "delta_pair": delta_pair,
            "chi2_gap": chi2_gap,
            "weak_subspace_jacobian_audit": weak_jac_audit,
            "reason": "SCAT_INFEASIBLE_CHI2",
        }

    if delta_pair <= tau_near_deg or chi2_gap <= tau_chi2_gap:
        return {
            "status": "AMBIGUOUS_MULTI_CLASS",
            "selected_cid": None,
            "selected_class": None,
            "R": None,
            "t": None,
            "compatible_classes": [r["cls"] for r in ranked],
            "chi2_per_dof": chi2_per_dof,
            "delta_pair": delta_pair,
            "chi2_gap": chi2_gap,
            "weak_subspace_jacobian_audit": weak_jac_audit,
            "reason": "SCAT_INDISTINGUISHABLE_OR_NEAR_DEGENERATE",
        }

    return {
        "status": "UNIQUE_POSE",
        "selected_cid": best["cid"],
        "selected_class": best["cls"],
        "R": best["R"].tolist(),
        "t": [float(x) for x in best["t"]],
        "compatible_classes": [best["cls"]],
        "chi2_per_dof": chi2_per_dof,
        "delta_pair": delta_pair,
        "chi2_gap": chi2_gap,
        "weak_subspace_jacobian_audit": weak_jac_audit,
        "reason": "SCAT_RESOLVED_UNIQUE",
    }


# ============================================================================
# Gate 0B-3: Pure-Python Active Query Commitment + Mandatory Exact Decoder
# ============================================================================

def solve_gate0b3_commit(pkt: Dict[str, Any]) -> Dict[str, Any]:
    """
    Phase A (Pre-Query): Blindly commit ONE unique catalog probe ID d* minimizing
    worst-case surviving equivalence classes W(d), tie-broken by largest inter-class margin,
    then sorted probe_id. ZERO truth access, ZERO NumPy import.
    """
    cand_to_class = {c["cid"]: c["equiv_class"] for c in pkt["compat_candidates"]}
    catalog = pkt["catalog"]
    scored: List[Tuple[int, float, str]] = []
    probe_scores: Dict[str, Dict[str, Any]] = {}
    for item in catalog:
        pid = str(item["probe_id"])
        ivs = {cid: (float(v[0]), float(v[1])) for cid, v in item["cand_intervals"].items() if cid in cand_to_class}
        w_max, margin = worst_case_surviving_classes_blind(ivs, cand_to_class)
        scored.append((w_max, -margin, pid))
        probe_scores[pid] = {"worst_case_classes": w_max, "min_interclass_margin": margin}
    scored.sort()
    chosen_pid = scored[0][2]
    chosen_item = next(it for it in catalog if str(it["probe_id"]) == chosen_pid)
    frozen_state = {
        "committed_probe_id": chosen_pid,
        "compat_candidates": pkt["compat_candidates"],
        "cand_intervals": chosen_item["cand_intervals"],
    }
    return {
        "committed_probe_id": chosen_pid,
        "frozen_state": frozen_state,
        "commit_sha256": sha256_canonical(frozen_state),
        "probe_scores": probe_scores,
    }


def solve_gate0b3_decode(pkt: Dict[str, Any]) -> Dict[str, Any]:
    """
    Phase B (Post-Query, Mandatory Shared Exact Compatible-Set Decoder):
    Invoked in a fresh isolated process per counterfactual single packet y (zero NumPy).
      |C_d(y)| == 0 -> REFUSED_INFEASIBLE
      |C_d(y)| == 1 -> UNIQUE_CLASS (mandatory; selective abstention FORBIDDEN!)
      |C_d(y)| > 1  -> AMBIGUOUS_MULTI_CLASS
    """
    fs = pkt["frozen_state"]
    y = float(pkt["y_obs"])
    cand_to_class = {c["cid"]: c["equiv_class"] for c in fs["compat_candidates"]}
    ivs = {cid: (float(v[0]), float(v[1])) for cid, v in fs["cand_intervals"].items() if cid in cand_to_class}
    cc = compatible_classes_for_y(ivs, cand_to_class, y)
    dec = exact_decoder_decision(cc)
    dec["committed_probe_id"] = fs["committed_probe_id"]
    dec["y_obs"] = y
    return dec


def dispatch_task(pkt: Dict[str, Any]) -> Dict[str, Any]:
    task = pkt["task"]
    if task == "gate0b1_layer1":
        return solve_gate0b1_layer1(pkt)
    if task == "gate0b1_layer2":
        return solve_gate0b1_layer2(pkt)
    if task == "gate0b2_scat":
        return solve_gate0b2_scat(pkt)
    if task == "gate0b3_commit":
        return solve_gate0b3_commit(pkt)
    if task == "gate0b3_decode":
        return solve_gate0b3_decode(pkt)
    if task == "batch":
        return {"results": [dispatch_task(sub) for sub in pkt["items"]]}
    raise ValueError(f"ERR_UNKNOWN_WORKER_TASK:{task}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Unprivileged Blind Worker for Phase 7 Card #8 Gate 0B")
    ap.add_argument("--in-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    raw_in = Path(args.in_json).read_bytes()
    pkt = load_json_strict_no_dup(raw_in)
    det_res = dispatch_task(pkt)
    out_obj = {
        "deterministic_result": det_res,
        "det_result_sha256": sha256_canonical(det_res),
        "runtime_env_audit": _runtime_env_audit(),
    }
    out_bytes = canonical_json_bytes(out_obj)
    out_path = Path(args.out_json)
    out_path.write_bytes(out_bytes)
    if out_path.read_bytes() != out_bytes:
        raise RuntimeError("ERR_WORKER_READBACK_MISMATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
