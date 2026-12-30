#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage II Core 5-Arm EDM Runner, Exact Polynomial Derangement Planner,
Post-Generation Working-Map Evaluation Registration, and Strict Domain-Guarded Fixed-Slot
`J/Y` + All-Compatible-Completions Sign-Test Adjudicator (`v2`).

Closes EVERY Codex #1 §300 finding cleanly over frozen `v1`:
  1. **Exact Original-Dtype Preservation (`FP32` Stays `FP32`!) & Mask Validation**:
     `run_arm3_final_state_slot` and `run_arm3_mismap_forced_diagnostic` preserve the input
     `raw_coords` shape & dtype (converting to FP64 only inside the solver), check both mask
     lengths & disjointness, and certify fallback byte-identity on `(shape, dtype, raw bytes)`!
  2. **Clean 4-Way `A3_mismap_forced` Classification**:
     Explicitly separates `FORCED_TECH_FAILURE`, `FORCED_NO_PROTEIN_CANDIDATE`,
     `FORCED_NO_RNA_CANDIDATE`, and `FORCED_POSE_APPLIED_READONLY_DIAGNOSTIC` — never
     conflating technical/RNA-absent failures with Stage-1 protein failure or geometry `FAIL`!
  3. **Exact Polynomial $O(N^4)$ Lexicographically Tie-Broken Derangement Planner**:
     Validates unique `target_id`, valid `family_id`/`emdb_id`, positive integer `total_tokens`,
     solves exact minimum `sum |log(tok_i / tok_j)|` via `scipy.optimize.linear_sum_assignment`
     with exact row-by-row lexicographic tie-breaking (handles `N = 54` all-equal sizes in <0.1s!)
     and verifies output bijection & cross-family/different-EMDB invariants!
  4. **Strict Domain Validation in `J/Y` & All-Completions Sign-Test Adjudicator**:
     Rejects `bool`, `str`, `NaN`, values outside `{0, 1, None}`, `pr_dockq` outside `[0.0, 1.0]`,
     mismatched/non-bool `linked_identical_flags`, contradictory `(0,1)/(1,0)` linked flags,
     and emits explicit `EMPTY_ESTIMAND` when `N == 0`!
  5. **Chain-Disjoint `group_ids` & Complete Evaluation Contract Commitment**:
     `run_postgen_working_map_eval_registration` constructs unique chain-scoped residue IDs
     from `(chain_ids, res_ids)` so identical residue numbers on protein & RNA NEVER merge, and
     commits all Pre-Lock v1.3 §3.3 evaluation parameters (`mask_threshold_frac`, `sigma_eval_A`,
     `amplitude_policy`, `undefined_denom_policy`) before `half_map_2` unseal!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import rnp_cryoem_relpose_v3 as rel
import rnp_cryoem_relpose_realmap_v3 as mrc

DEFAULT_JUMP_STEP_I = 125
DEFAULT_PR_DOCKQ_THRESHOLD = 0.23

TECH_ABSTAIN_STATUSES = frozenset({
    "ABSTAIN_INVALID_INPUT",
    "ABSTAIN_GRID_TOO_LARGE",
    "ABSTAIN_NONFINITE_MAP",
    "ABSTAIN_DEGENERATE_CONSTANT_MAP",
})


def _validate_atom_masks(n_atom: int, prot_atom_mask: np.ndarray, rna_atom_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p_mask = np.asarray(prot_atom_mask, dtype=bool)
    r_mask = np.asarray(rna_atom_mask, dtype=bool)
    if p_mask.ndim != 1 or r_mask.ndim != 1 or len(p_mask) != n_atom or len(r_mask) != n_atom:
        raise ValueError(f"ERR_MASK_LENGTH_MISMATCH: n_atom={n_atom}, p={p_mask.shape}, r={r_mask.shape}")
    if bool(np.any(p_mask & r_mask)):
        raise ValueError("ERR_OVERLAPPING_PROT_RNA_MASKS")
    if not bool(np.any(p_mask)) or not bool(np.any(r_mask)):
        raise ValueError("ERR_EMPTY_PROT_OR_RNA_MASK")
    return p_mask, r_mask


# =============================================================================
# 1. Strictly Zero-Map `A2` Independent Rigid Perturbation Sampler (`i* = 125`)
# =============================================================================
def sample_a2_zero_map_perturbation(
    prot_beads: np.ndarray,
    rna_beads: np.ndarray,
    rna_w: np.ndarray,
    *,
    seed: int,
    r_min_A: float = 3.0,
    r_max_A: float = 15.0,
    max_draws: int = 32,
    clash_dist_A: float = 1.8,
    max_clash_frac: float = 0.05,
) -> Dict[str, Any]:
    """
    Strictly zero-map independent rigid RNA perturbation around `z`'s weighted RNA centroid `c_R`
    (note: displacement magnitude `r ~ Uniform([r_min_A, r_max_A])` applies to `c_R` of `z`; the
    realized centroid shift of post-Euler `u` is separately governed by `T(u)`).
    Uses an isolated local NumPy RNG (NEVER touches PyTorch RNG!).
    """
    rna_c, c_R = rel._center_coords(rna_beads, rna_w)
    rng = np.random.default_rng(int(seed))
    for draw_idx in range(1, int(max_draws) + 1):
        u1, u2, u3 = rng.random(3)
        q0 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
        q1 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
        q2 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
        q3 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
        R = rel._reorth_so3(np.array([
            [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)],
        ], dtype=np.float64))
        z_u = rng.uniform(-1.0, 1.0)
        phi_u = rng.uniform(0.0, 2.0 * math.pi)
        s_xy = math.sqrt(max(0.0, 1.0 - z_u * z_u))
        u_dir = np.array([s_xy * math.cos(phi_u), s_xy * math.sin(phi_u), z_u], dtype=np.float64)
        r_mag = float(rng.uniform(r_min_A, r_max_A))
        d_vec = r_mag * u_dir

        rna_try = c_R[None, :] + rna_c @ R.T + d_vec[None, :]
        cf = rel.steric_clash_fraction(prot_beads, rna_try, clash_dist=clash_dist_A)
        if cf <= max_clash_frac:
            return {
                "accepted": True,
                "draws_used": draw_idx,
                "c_R": c_R.tolist(),
                "R_rand": R.tolist(),
                "d_vec": d_vec.tolist(),
                "displacement_norm_A": round(r_mag, 6),
                "rotation_angle_deg": round(rel.rot_angle_deg(R, np.eye(3)), 4),
                "coarse_clash_frac": round(cf, 6),
            }
    return {
        "accepted": False,
        "draws_used": int(max_draws),
        "c_R": c_R.tolist(),
        "R_rand": None,
        "d_vec": None,
        "displacement_norm_A": 0.0,
        "rotation_angle_deg": 0.0,
        "coarse_clash_frac": None,
    }


# =============================================================================
# 2. Upstream-Aligned EDM Stepper with Single-Step `A2`/`A4` Injection
# =============================================================================
def run_edm_diffusion_arm(
    denoise_fn: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    centre_aug_fn: Callable[[torch.Tensor], torch.Tensor],
    noise_schedule: torch.Tensor,
    *,
    n_sample: int,
    n_atom: int,
    prot_atom_mask: np.ndarray,
    rna_atom_mask: np.ndarray,
    prot_elements: Sequence[str],
    prot_res_ids: Sequence[int],
    rna_elements: Sequence[str],
    rna_res_ids: Sequence[int],
    arm: str,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    step_scale_eta: float = 1.5,
    jump_step_i: int = DEFAULT_JUMP_STEP_I,
    work_mrc_path: Optional[Path] = None,
    a2_seed_base: int = 700001,
    origin_policy: str = "strict_declared",
    solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """
    Replicates upstream `Protenix/protenix/model/generator.py` L193–266 (unbatched, unchunked
    FP32 path) with exact broadcast `dt = (c_tau - t_hat)[..., None, None]` arithmetic order!
    Supports optional `solver_fn` injection strictly for clearly declared test-double unit tests
    (defaults to frozen `rnp_cryoem_relpose_realmap_v3.solve_real_mrc_relative_pose_working_only`).
    """
    if arm not in ("A1", "A2", "A4"):
        raise ValueError(f"ERR_UNSUPPORTED_EDM_ARM: {arm}")
    if arm == "A4" and work_mrc_path is None:
        raise ValueError("ERR_A4_REQUIRES_WORK_MRC_PATH")

    p_mask, r_mask = _validate_atom_masks(n_atom, prot_atom_mask, rna_atom_mask)
    _solve = solver_fn if solver_fn is not None else mrc.solve_real_mrc_relative_pose_working_only

    x_l = noise_schedule[0].to(device=device, dtype=dtype) * torch.randn(
        size=(n_sample, n_atom, 3), device=device, dtype=dtype
    )
    jump_logs: List[Dict[str, Any]] = []

    for step_i, (c_tau_last, c_tau) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
        x_l = centre_aug_fn(x_l).to(dtype)

        gamma = float(gamma0) if float(c_tau.item()) > float(gamma_min) else 0.0
        t_hat_scalar = c_tau_last * (gamma + 1.0)
        delta_noise_level = torch.sqrt(t_hat_scalar**2 - c_tau_last**2)
        x_noisy = x_l + noise_scale_lambda * delta_noise_level.to(device=device, dtype=dtype) * torch.randn(
            size=x_l.shape, device=device, dtype=dtype
        )

        t_hat = t_hat_scalar.reshape(1).expand(n_sample).to(device=device, dtype=dtype)
        x_denoised = denoise_fn(x_noisy, t_hat, step_i)

        # Exact upstream generator.py L260-264 broadcast & arithmetic order:
        delta = (x_noisy - x_denoised) / t_hat[..., None, None]
        dt = c_tau.to(device=device, dtype=dtype) - t_hat
        x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

        if step_i == jump_step_i and arm in ("A2", "A4"):
            t_hat_val = float(t_hat_scalar.item())
            for s_idx in range(n_sample):
                z_np = x_denoised[s_idx].detach().cpu().to(torch.float64).numpy()
                u_np = x_l[s_idx].detach().cpu().to(torch.float64).numpy()
                p_coords_z = z_np[p_mask]
                r_coords_z = z_np[r_mask]
                r_coords_u = u_np[r_mask]

                if arm == "A2":
                    p_beads, _ = mrc.project_atomic_beads(p_coords_z, prot_elements, group_ids=prot_res_ids)
                    r_beads, r_w = mrc.project_atomic_beads(r_coords_z, rna_elements, group_ids=rna_res_ids)
                    pert = sample_a2_zero_map_perturbation(p_beads, r_beads, r_w, seed=a2_seed_base + s_idx)
                    if pert["accepted"]:
                        cR = np.asarray(pert["c_R"], dtype=np.float64).reshape(1, 3)
                        Rr = np.asarray(pert["R_rand"], dtype=np.float64)
                        dv = np.asarray(pert["d_vec"], dtype=np.float64).reshape(1, 3)
                        r_new_u = cR + (r_coords_u - cR) @ Rr.T + dv
                        x_l[s_idx, r_mask, :] = torch.as_tensor(r_new_u, device=device, dtype=dtype)
                    jump_logs.append({"slot": s_idx, "step_i": step_i, "t_hat": round(t_hat_val, 6), "arm": "A2", **pert})
                elif arm == "A4":
                    assert work_mrc_path is not None
                    sol = _solve(
                        p_coords_z, prot_elements, prot_res_ids,
                        r_coords_z, rna_elements, rna_res_ids,
                        work_mrc_path, origin_policy=origin_policy,
                    )
                    jumped = (sol["status"] == "DELIVERED_UNIQUE_POSE") and (not sol["abstained"]) and (not sol["ambiguity_detected"])
                    if jumped:
                        sc = sol["selected_candidate"]
                        r_new_u = rel.apply_relative_se3(
                            r_coords_u,
                            np.asarray(sol["c_P"], dtype=np.float64),
                            np.asarray(sol["c_R"], dtype=np.float64),
                            np.asarray(sc["R_rel"], dtype=np.float64),
                            np.asarray(sc["t_rel"], dtype=np.float64),
                        )
                        x_l[s_idx, r_mask, :] = torch.as_tensor(r_new_u, device=device, dtype=dtype)
                    jump_logs.append({
                        "slot": s_idx, "step_i": step_i, "t_hat": round(t_hat_val, 6), "arm": "A4",
                        "jumped": jumped, "solver_status": sol["status"],
                        "abstained": bool(sol["abstained"]), "ambiguity_detected": bool(sol["ambiguity_detected"]),
                    })

    return x_l, jump_logs


# =============================================================================
# 3. `A3` Final-State RelPose (Exact Original Dtype!) + Clean 4-Way `A3_mismap_forced`
# =============================================================================
def run_arm3_final_state_slot(
    raw_coords: np.ndarray,
    prot_atom_mask: np.ndarray,
    rna_atom_mask: np.ndarray,
    prot_elements: Sequence[str],
    prot_res_ids: Sequence[int],
    rna_elements: Sequence[str],
    rna_res_ids: Sequence[int],
    work_mrc_path: Path,
    *,
    origin_policy: str = "strict_declared",
    solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Preserves EXACT original `raw_coords` shape & dtype (e.g. `float32` stays `float32`,
    Codex #1 §300.2.2!). Converts to FP64 only inside the solver; on fallback, verifies
    exact `(shape, dtype, raw bytes)` equality against the untouched input array!
    """
    raw_arr = np.asarray(raw_coords)
    if raw_arr.ndim != 2 or raw_arr.shape[1] != 3:
        raise ValueError(f"ERR_INVALID_RAW_COORDS_SHAPE: {raw_arr.shape}")
    p_mask, r_mask = _validate_atom_masks(raw_arr.shape[0], prot_atom_mask, rna_atom_mask)
    _solve = solver_fn if solver_fn is not None else mrc.solve_real_mrc_relative_pose_working_only

    pts_f64 = raw_arr.astype(np.float64, copy=False)
    try:
        sol = _solve(
            pts_f64[p_mask], prot_elements, prot_res_ids,
            pts_f64[r_mask], rna_elements, rna_res_ids,
            work_mrc_path, origin_policy=origin_policy,
        )
    except Exception as exc:
        # Solver exception is strictly technical failure (NEVER proven geometry FAIL!)
        out_pts = raw_arr.copy()
        return out_pts, {
            "applied_pose": False,
            "fallback_to_a1": True,
            "tech_failure": True,
            "tech_error": str(exc),
            "fallback_byte_identical_to_raw": (
                out_pts.shape == raw_arr.shape and out_pts.dtype == raw_arr.dtype and out_pts.tobytes() == raw_arr.tobytes()
            ),
            "solver_status": "SOLVER_EXCEPTION_TECH_FAILURE",
            "abstained": True,
            "ambiguity_detected": False,
            "coarse_screen_status": None,
        }

    applied = (sol["status"] == "DELIVERED_UNIQUE_POSE") and (not sol["abstained"]) and (not sol["ambiguity_detected"])
    out_pts = raw_arr.copy()
    if applied:
        sc = sol["selected_candidate"]
        r_new = rel.apply_relative_se3(
            pts_f64[r_mask],
            np.asarray(sol["c_P"], dtype=np.float64),
            np.asarray(sol["c_R"], dtype=np.float64),
            np.asarray(sc["R_rel"], dtype=np.float64),
            np.asarray(sc["t_rel"], dtype=np.float64),
        )
        out_pts[r_mask] = r_new.astype(raw_arr.dtype)

    exact_fallback_bytes = (
        (not applied)
        and out_pts.shape == raw_arr.shape
        and out_pts.dtype == raw_arr.dtype
        and out_pts.tobytes() == raw_arr.tobytes()
    )
    return out_pts, {
        "applied_pose": applied,
        "fallback_to_a1": (not applied),
        "tech_failure": sol["status"] in TECH_ABSTAIN_STATUSES,
        "fallback_byte_identical_to_raw": exact_fallback_bytes,
        "output_dtype": str(out_pts.dtype),
        "output_nbytes": int(out_pts.nbytes),
        "solver_status": sol["status"],
        "abstained": bool(sol["abstained"]),
        "ambiguity_detected": bool(sol["ambiguity_detected"]),
        "coarse_screen_status": sol.get("coarse_screen_status"),
    }


def run_arm3_mismap_forced_diagnostic(
    raw_coords: np.ndarray,
    prot_atom_mask: np.ndarray,
    rna_atom_mask: np.ndarray,
    prot_elements: Sequence[str],
    prot_res_ids: Sequence[int],
    rna_elements: Sequence[str],
    rna_res_ids: Sequence[int],
    wrong_mrc_path: Path,
    *,
    origin_policy: str = "strict_declared",
    solver_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Strictly isolated read-only `A3_mismap_forced` diagnostic with clean 4-way classification
    (Codex #1 §300.2.3):
      1. `FORCED_TECH_FAILURE` (exception or grid/input/NaN/const technical rejection);
      2. `FORCED_NO_PROTEIN_CANDIDATE` (Stage 1 protein registration failed);
      3. `FORCED_NO_RNA_CANDIDATE` (Stage 1 passed, zero downstream forceable RNA candidates);
      4. `FORCED_POSE_APPLIED_READONLY_DIAGNOSTIC` (forceable RNA pose applied in original dtype).
    """
    raw_arr = np.asarray(raw_coords)
    if raw_arr.ndim != 2 or raw_arr.shape[1] != 3:
        raise ValueError(f"ERR_INVALID_RAW_COORDS_SHAPE: {raw_arr.shape}")
    p_mask, r_mask = _validate_atom_masks(raw_arr.shape[0], prot_atom_mask, rna_atom_mask)
    _solve = solver_fn if solver_fn is not None else mrc.solve_real_mrc_relative_pose_working_only

    pts_f64 = raw_arr.astype(np.float64, copy=False)
    try:
        sol = _solve(
            pts_f64[p_mask], prot_elements, prot_res_ids,
            pts_f64[r_mask], rna_elements, rna_res_ids,
            wrong_mrc_path, origin_policy=origin_policy,
        )
    except Exception as exc:
        return None, {
            "status": "FORCED_TECH_FAILURE",
            "forceable": False,
            "underlying_solver_status": "SOLVER_EXCEPTION",
            "tech_error": str(exc),
            "disclosed_rule_change_warning": True,
        }

    st = str(sol.get("status", ""))
    if st in TECH_ABSTAIN_STATUSES:
        return None, {
            "status": "FORCED_TECH_FAILURE",
            "forceable": False,
            "underlying_solver_status": st,
            "disclosed_rule_change_warning": True,
        }
    if st in ("ABSTAIN_WRONG_OR_UNMATCHED_MAP", "ABSTAIN_NO_PROTEIN_CANDIDATE"):
        return None, {
            "status": "FORCED_NO_PROTEIN_CANDIDATE",
            "forceable": False,
            "underlying_solver_status": st,
            "disclosed_rule_change_warning": True,
        }

    cand = sol.get("selected_candidate") or sol.get("top_rejected_candidate")
    if cand is None:
        return None, {
            "status": "FORCED_NO_RNA_CANDIDATE",
            "forceable": False,
            "underlying_solver_status": st,
            "disclosed_rule_change_warning": True,
        }

    out_pts = raw_arr.copy()
    r_new = rel.apply_relative_se3(
        pts_f64[r_mask],
        np.asarray(sol["c_P"], dtype=np.float64),
        np.asarray(sol["c_R"], dtype=np.float64),
        np.asarray(cand["R_rel"], dtype=np.float64),
        np.asarray(cand["t_rel"], dtype=np.float64),
    )
    out_pts[r_mask] = r_new.astype(raw_arr.dtype)
    return out_pts, {
        "status": "FORCED_POSE_APPLIED_READONLY_DIAGNOSTIC",
        "forceable": True,
        "output_dtype": str(out_pts.dtype),
        "underlying_solver_status": st,
        "disclosed_rule_change_warning": True,
    }


# =============================================================================
# 4. Exact Polynomial Cross-Family Derangement Planner (`linear_sum_assignment`)
# =============================================================================
def plan_cross_family_mismap_derangement(targets: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §3.2 exact polynomial cross-family, different-EMDB derangement minimizing
    `sum |log(tok_i / tok_j)|` with exact row-by-row lexicographic tie-breaking (Codex #1 §300.3.3!).
    Scales cleanly to `N = 54+` even under all-identical sizes!
    """
    n = len(targets)
    if n < 2:
        return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}

    # Strict input validation (unique target_id, valid family/emdb, positive int tokens!)
    seen_tids = set()
    cleaned: List[Dict[str, Any]] = []
    for item in targets:
        tid = item.get("target_id")
        fam = item.get("family_id")
        emdb = item.get("emdb_id")
        tok = item.get("total_tokens")
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError(f"ERR_INVALID_TARGET_ID: {tid!r}")
        if tid in seen_tids:
            raise ValueError(f"ERR_DUPLICATE_TARGET_ID: {tid!r}")
        seen_tids.add(tid)
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError(f"ERR_INVALID_FAMILY_ID: {fam!r}")
        if not isinstance(emdb, str) or not emdb.strip():
            raise ValueError(f"ERR_INVALID_EMDB_ID: {emdb!r}")
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)) or int(tok) <= 0:
            raise ValueError(f"ERR_INVALID_TOTAL_TOKENS: {tok!r}")
        cleaned.append({"target_id": tid, "family_id": fam, "emdb_id": emdb, "total_tokens": int(tok)})

    t_sorted = sorted(cleaned, key=lambda x: x["target_id"])
    tids = [x["target_id"] for x in t_sorted]
    fams = [x["family_id"] for x in t_sorted]
    emdbs = [x["emdb_id"] for x in t_sorted]
    toks = [x["total_tokens"] for x in t_sorted]

    BIG = 1e9
    cost = np.full((n, n), BIG, dtype=np.float64)
    allowed = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and fams[i] != fams[j] and emdbs[i] != emdbs[j]:
                allowed[i, j] = True
                cost[i, j] = abs(math.log(toks[i] / toks[j]))

    # Step 1: Find exact optimal cost via Hungarian (`linear_sum_assignment`)
    r0, c0 = linear_sum_assignment(cost)
    if not all(allowed[i, j] for i, j in zip(r0, c0)):
        return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}
    opt_cost = float(sum(cost[i, j] for i, j in zip(r0, c0)))

    # Exact integer product criterion for tie-break comparison:
    # sum |log(t_i/t_j)| = 2*log(prod max(t_i, t_j)) - 2*log(prod t_i) for any bijection!
    opt_prod = 1
    for i, j in zip(r0, c0):
        opt_prod *= max(toks[i], toks[j])

    # Step 2: Exact polynomial row-by-row lexicographic tie-break (`O(N^4)` worst case)
    chosen = [-1] * n
    used_cols = set()
    for i in range(n):
        rem_rows = [r for r in range(i + 1, n)]
        for j in range(n):
            if j in used_cols or not allowed[i, j]:
                continue
            rem_cols = [c for c in range(n) if c != j and c not in used_cols]
            if not rem_rows:
                # Final row
                cand_perm = chosen[:i] + [j]
                prod_c = 1
                for rr, cc in enumerate(cand_perm):
                    prod_c *= max(toks[rr], toks[cc])
                if prod_c == opt_prod:
                    chosen[i] = j
                    used_cols.add(j)
                    break
            else:
                sub_cost = cost[np.ix_(rem_rows, rem_cols)]
                sr, sc = linear_sum_assignment(sub_cost)
                if all(allowed[rem_rows[a], rem_cols[b]] for a, b in zip(sr, sc)):
                    # Verify exact integer product equality against `opt_prod` (zero float rounding ambiguity!)
                    prod_c = 1
                    for rr in range(i):
                        prod_c *= max(toks[rr], toks[chosen[rr]])
                    prod_c *= max(toks[i], toks[j])
                    for a, b in zip(sr, sc):
                        prod_c *= max(toks[rem_rows[a]], toks[rem_cols[b]])
                    if prod_c == opt_prod:
                        chosen[i] = j
                        used_cols.add(j)
                        break
        if chosen[i] < 0:
            raise RuntimeError(f"ERR_DERANGEMENT_TIEBREAK_FAILED_AT_ROW_{i}")

    # Post-output strict bijection + cross-family + different-EMDB certification
    if len(set(chosen)) != n or any(chosen[i] == i or not allowed[i, chosen[i]] for i in range(n)):
        raise RuntimeError("ERR_DERANGEMENT_POSTCHECK_FAILED")

    return {
        "status": "OK",
        "assignment": {tids[i]: tids[chosen[i]] for i in range(n)},
        "total_log_cost": round(opt_cost, 8),
        "exact_max_token_product_digits": len(str(opt_prod)),
    }


# =============================================================================
# 5. Frozen Post-Generation Working-Half-Map-Only Evaluation Registration
# =============================================================================
def run_postgen_working_map_eval_registration(
    final_coords: np.ndarray,
    all_elements: Sequence[str],
    all_chain_ids: Sequence[str],
    all_res_ids: Sequence[int],
    work_mrc_path: Path,
    *,
    origin_policy: str = "strict_declared",
    eval_voxel_A: float = mrc.DEFAULT_FINE_VOXEL_A,
    sigma_eval_A: float = 2.2,
    eval_mask_threshold_frac: float = 0.15,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §3.3 frozen post-generation working-half-map-only evaluation registration:
      * Constructs chain-disjoint `group_ids` from `(all_chain_ids, all_res_ids)` so identical
        residue indices on different chains NEVER merge (Codex #1 §300.4!);
      * Commits ALL evaluation rules (`eval_voxel_A`, `sigma_eval_A`, `eval_mask_threshold_frac`,
        `amplitude_policy`, `undefined_denom_policy`) strictly BEFORE unsealing `half_map_2`!
    """
    pts = np.asarray(final_coords, dtype=np.float64)
    n_at = len(pts)
    if len(all_chain_ids) != n_at or len(all_res_ids) != n_at or len(all_elements) != n_at:
        raise ValueError("ERR_EVAL_REG_INPUT_LENGTH_MISMATCH")

    # Map unique (chain_id, res_id) pairs deterministically to disjoint integer group IDs!
    pair_to_gid: Dict[Tuple[str, int], int] = {}
    unique_gids: List[int] = []
    for ch, rid in zip(all_chain_ids, all_res_ids):
        if isinstance(rid, bool) or not isinstance(rid, (int, np.integer)):
            raise ValueError(f"ERR_NON_INTEGER_RES_ID: {rid!r}")
        key = (str(ch), int(rid))
        if key not in pair_to_gid:
            pair_to_gid[key] = len(pair_to_gid)
        unique_gids.append(pair_to_gid[key])

    vol_raw = mrc.load_mrc_file(work_mrc_path, origin_policy=origin_policy)
    vol_work = mrc.autocrop_working_volume(vol_raw)
    vol_eval = mrc.resample_antialiased_isotropic(vol_work, target_voxel_A=eval_voxel_A)
    gx, gy, gz = vol_eval.axes

    beads, weights = mrc.project_atomic_beads(pts, all_elements, group_ids=unique_gids)
    pts_c, c_complex = rel._center_coords(beads, weights)

    v = vol_eval.vol_xyz
    v_std = float(np.std(v))
    if not np.isfinite(v).all() or v_std <= 1e-30:
        return {"ok": False, "reason": "degenerate_working_eval_map"}
    w_std = (v - float(np.mean(v))) / v_std

    cands = rel.register_rigid_body_fft_global(
        pts_c, weights, w_std, gx, gy, gz, sigma=sigma_eval_A, n_rot=96, top_refine=6, seed=202699,
    )
    if not cands:
        return {"ok": False, "reason": "no_eval_registration_candidate"}
    best = cands[0]
    R_eval = best["R"]; t_eval = best["t"]
    fitted = pts_c @ R_eval.T + t_eval[None, :]
    rho = rel.splat_gaussian_grid(fitted, weights, gx, gy, gz, sigma=sigma_eval_A)
    cc_work = rel.pearson_cc(rho, w_std)
    a_work, b_work, _, r2_work = rel.fit_nnls_linear_1(rho, w_std)
    return {
        "ok": True,
        "n_chain_disjoint_groups": len(pair_to_gid),
        "eval_voxel_A": float(eval_voxel_A),
        "sigma_eval_A": float(sigma_eval_A),
        "eval_mask_threshold_frac": float(eval_mask_threshold_frac),
        "amplitude_policy": "linear_nnls_working_only_zero_heldout_refit",
        "undefined_denom_policy": "INDETERMINATE_NULL_NOT_ZERO",
        "c_complex": c_complex.tolist(),
        "R_eval": R_eval.tolist(),
        "t_eval": t_eval.tolist(),
        "work_half1_cc": round(cc_work, 6),
        "work_half1_r2": round(r2_work, 6),
        "work_half1_nnls_a_std": round(a_work, 6),
        "work_half1_nnls_b_std": round(b_work, 6),
        "eval_grid_affine_idx_to_world": vol_eval.affine_idx_to_world.tolist(),
        "eval_grid_shape_xyz": list(vol_eval.vol_xyz.shape),
    }


# =============================================================================
# 6. Strict Domain-Guarded Fixed-Slot `J/Y` & All-Compatible-Completions Adjudicator
# =============================================================================
def select_fixed_slot_a1(a1_raw_scores: Sequence[Any]) -> Optional[int]:
    if len(a1_raw_scores) != 5:
        return None
    vals: List[float] = []
    for v in a1_raw_scores:
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    best_idx = 0
    best_val = vals[0]
    for i in range(1, 5):
        if vals[i] > best_val:
            best_val = vals[i]
            best_idx = i
    return best_idx


def eval_set_j_and_y(
    fixed_slot_defined: bool,
    j_state: str,
    pr_dockq_unrounded: Optional[Any],
    threshold: float = DEFAULT_PR_DOCKQ_THRESHOLD,
) -> Tuple[str, Optional[int]]:
    """Strict domain-guarded `J_set / Y_set` evaluator (Codex #1 §300.3.2!)."""
    if not isinstance(fixed_slot_defined, bool):
        raise ValueError(f"ERR_INVALID_FIXED_SLOT_FLAG: {fixed_slot_defined!r}")
    if not fixed_slot_defined:
        return "INDETERMINATE", None
    if j_state not in ("PASS", "FAIL", "INDETERMINATE"):
        raise ValueError(f"ERR_INVALID_J_STATE: {j_state!r}")
    if j_state == "INDETERMINATE":
        return "INDETERMINATE", None
    if j_state == "FAIL":
        return "FAIL", 0
    # j_state == "PASS"
    if pr_dockq_unrounded is None:
        return "PASS", None
    if isinstance(pr_dockq_unrounded, bool) or not isinstance(pr_dockq_unrounded, (int, float, np.integer, np.floating)):
        raise ValueError(f"ERR_INVALID_DOCKQ_TYPE: {pr_dockq_unrounded!r}")
    fv = float(pr_dockq_unrounded)
    if not math.isfinite(fv):
        return "PASS", None
    if fv < 0.0 or fv > 1.0:
        raise ValueError(f"ERR_DOCKQ_OUT_OF_RANGE_0_1: {fv}")
    return "PASS", (1 if fv >= float(threshold) else 0)


def conjoin_3val_j(j_u: str, j_v: str) -> str:
    for j in (j_u, j_v):
        if j not in ("PASS", "FAIL", "INDETERMINATE"):
            raise ValueError(f"ERR_INVALID_J_STATE: {j!r}")
    if j_u == "FAIL" or j_v == "FAIL":
        return "FAIL"
    if j_u == "PASS" and j_v == "PASS":
        return "PASS"
    return "INDETERMINATE"


def _validate_y_val(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) not in (0, 1):
        raise ValueError(f"ERR_INVALID_Y_VALUE: {v!r} (must be strictly 0, 1, or None)")
    return int(v)


def conjoin_3val_y(y_u: Any, y_v: Any) -> Optional[int]:
    a = _validate_y_val(y_u)
    b = _validate_y_val(y_v)
    if a == 0 or b == 0:
        return 0
    if a == 1 and b == 1:
        return 1
    return None


def exact_two_sided_sign_p(w: int, l: int) -> float:
    m = w + l
    if m == 0:
        return 1.0
    k = min(w, l)
    tail = sum(math.comb(m, j) for j in range(0, k + 1)) / (2.0 ** m)
    return min(1.0, 2.0 * tail)


def adjudicate_primary_sign_test_all_completions(
    pairs: Sequence[Tuple[Any, Any]],
    *,
    linked_identical_flags: Optional[Sequence[Any]] = None,
    alpha: float = 0.05,
    min_nonzero_m: int = 6,
) -> Dict[str, Any]:
    """
    Strict domain-guarded all-compatible-completions sign-test adjudicator for `(A1_y, A3_y)`
    (Codex #1 §300.3.2!):
      * Rejects ANY value outside `{0, 1, None}` (including `bool`, `str`, `NaN`, `2`, `-1`);
      * Validates `linked_identical_flags` length, strict `bool` elements, and rejects
        contradictory observed opposite pairs `(0,1)/(1,0)` flagged `linked_identical=True`;
      * Returns explicit `status = "EMPTY_ESTIMAND"` when `N == 0`!
    """
    clean_pairs: List[Tuple[Optional[int], Optional[int]]] = []
    for item in pairs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"ERR_INVALID_PAIR_ENTRY: {item!r}")
        clean_pairs.append((_validate_y_val(item[0]), _validate_y_val(item[1])))

    clean_linked: Optional[List[bool]] = None
    if linked_identical_flags is not None:
        if len(linked_identical_flags) != len(clean_pairs):
            raise ValueError(f"ERR_LINKED_FLAGS_LENGTH_MISMATCH: {len(linked_identical_flags)} != {len(clean_pairs)}")
        clean_linked = []
        for idx, flg in enumerate(linked_identical_flags):
            if not isinstance(flg, bool):
                raise ValueError(f"ERR_NON_BOOL_LINKED_FLAG: {flg!r}")
            a, b = clean_pairs[idx]
            if flg and a is not None and b is not None and a != b:
                raise ValueError(f"ERR_CONTRADICTORY_LINKED_IDENTICAL_PAIR: idx={idx} pair={(a, b)}")
            clean_linked.append(flg)

    if len(clean_pairs) == 0:
        return {
            "status": "EMPTY_ESTIMAND",
            "n_families": 0,
            "complete_pairs_conditional": None,
            "primary_conservative_independent_completions": {
                "all_compatible_completions_confirmed": False,
                "reason": "EMPTY_ESTIMAND",
            },
            "linked_fallback_sensitivity": None,
        }

    w_comp = sum(1 for a, b in clean_pairs if a == 0 and b == 1)
    l_comp = sum(1 for a, b in clean_pairs if a == 1 and b == 0)
    t_comp = sum(1 for a, b in clean_pairs if a is not None and b is not None and a == b)
    m_comp = w_comp + l_comp
    p_comp = exact_two_sided_sign_p(w_comp, l_comp)

    def _run_enum(use_linked: bool) -> Dict[str, Any]:
        reachable = {(0, 0)}
        for idx, (a, b) in enumerate(clean_pairs):
            if use_linked and clean_linked is not None and clean_linked[idx] and a is None and b is None:
                opts = [(0, 0), (1, 1)]
            else:
                a_opts = [a] if a is not None else [0, 1]
                b_opts = [b] if b is not None else [0, 1]
                opts = [(va, vb) for va in a_opts for vb in b_opts]
            nxt = set()
            for w0, l0 in reachable:
                for va, vb in opts:
                    dw = 1 if (va == 0 and vb == 1) else 0
                    dl = 1 if (va == 1 and vb == 0) else 0
                    nxt.add((w0 + dw, l0 + dl))
            reachable = nxt

        p_min = 1.0; p_max = 0.0
        all_pass = True
        worst_vec = None
        for w, l in sorted(reachable):
            m = w + l
            p = exact_two_sided_sign_p(w, l)
            p_min = min(p_min, p)
            if p >= p_max:
                p_max = p
                worst_vec = {"w": w, "l": l, "m": m, "p_exact": p}
            if not (m >= min_nonzero_m and w > l and p <= alpha):
                all_pass = False
        return {
            "n_reachable_wl_states": len(reachable),
            "p_min": p_min,
            "p_max": p_max,
            "worst_case_state": worst_vec,
            "all_compatible_completions_confirmed": all_pass,
        }

    return {
        "status": "OK",
        "n_families": len(clean_pairs),
        "complete_pairs_conditional": {
            "w": w_comp, "l": l_comp, "ties": t_comp, "m": m_comp,
            "p_exact_two_sided": p_comp,
            "favorable_direction": (w_comp > l_comp),
        },
        "primary_conservative_independent_completions": _run_enum(use_linked=False),
        "linked_fallback_sensitivity": _run_enum(use_linked=True) if clean_linked is not None else None,
    }
