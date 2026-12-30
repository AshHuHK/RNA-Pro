#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage II Core 5-Arm EDM Runner, Derangement Planner,
Post-Generation Working-Map Evaluation Registration, and Fixed-Slot J/Y +
All-Compatible-Completions Sign-Test Adjudicator (`v1`).

Strictly obeys frozen `PHASE6_CARD7_PRELOCK_V1_3.md` (`67a7abb9...`):
  * ZERO edits to `/Protenix/` source tree;
  * Exact upstream `Protenix/protenix/model/generator.py` L193–266 arithmetic order;
  * `A1` unguided, `A2` strictly zero-map independent Haar-SO(3) + `c_R` displacement
    `r ~ Uniform([3.0, 15.0] A)` along `u ~ Uniform(S^2)` @ `i*=125`, `A3` final-state
    working-`half1` relative `SE(3)`, `A3_mismap` + isolated `A3_mismap_forced`,
    `A4` single-step `i*=125` `T(u)` jump with exact zero-jump bit-identical bypass;
  * Post-generation working-`half1`-only evaluation registration isolated from generation/selection;
  * Exact Pre-Lock `v1.3` Section 4 fixed-slot `S-A` `J_set/Y_set` three-valued conjunction &
    independent all-compatible-completions exact binomial sign-test adjudication (+ linked
    fallback sensitivity analysis).
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import rnp_cryoem_relpose_v3 as rel
import rnp_cryoem_relpose_realmap_v3 as mrc

DEFAULT_JUMP_STEP_I = 125
DEFAULT_PR_DOCKQ_THRESHOLD = 0.23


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
    Samples a strictly zero-map rigid RNA perturbation from the pre-frozen independent
    distribution (Pre-Lock v1.3 §3.2):
      * `R ~ Haar(SO(3))` via Shoemake unit quaternion;
      * `r ~ Uniform([r_min_A, r_max_A])`, `u ~ Uniform(S^2)` -> `d_vec = r * u`;
      * Transform around RNA weighted centroid `c_R`: `T_rand(x) = c_R + (x - c_R) @ R^T + d_vec`.
      * Accepts first draw with coarse `clash_frac <= max_clash_frac` within `max_draws`,
        else zero-jump bypass. Uses an isolated local NumPy RNG (NEVER touches PyTorch RNG!).
    """
    rna_c, c_R = rel._center_coords(rna_beads, rna_w)
    rng = np.random.default_rng(int(seed))
    for draw_idx in range(1, int(max_draws) + 1):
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
        R = rel._reorth_so3(R)
        # Isotropic unit direction on S^2 + uniform radius r in [r_min_A, r_max_A]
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
# 2. Exact Upstream Protenix EDM Stepper with Single-Step `A2`/`A4` Injection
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
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """
    Replicates upstream `Protenix/protenix/model/generator.py` L193–266 arithmetic order
    verbatim for arms `A1`, `A2`, and `A4` (ZERO edits to `/Protenix/`!):
      * `A1`: unmodified 200-step EDM loop;
      * `A2`: strictly zero-map independent rigid RNA jump applied ONCE to post-Euler `u` at `jump_step_i`;
      * `A4`: runs `rnp_cryoem_relpose_realmap_v3` on denoised `z` at `jump_step_i`, applies exact
        `T(u) = c_P + (u - c_R) @ R_rel^T + t_rel` ONCE to RNA subset of post-Euler `u` iff
        `status == "DELIVERED_UNIQUE_POSE"` (protein bit-for-bit untouched; abstention/ambiguity =
        bit-exact zero-jump bypass identical to `A1`!).
    """
    if arm not in ("A1", "A2", "A4"):
        raise ValueError(f"ERR_UNSUPPORTED_EDM_ARM: {arm}")
    if arm == "A4" and work_mrc_path is None:
        raise ValueError("ERR_A4_REQUIRES_WORK_MRC_PATH")

    p_mask = np.asarray(prot_atom_mask, dtype=bool)
    r_mask = np.asarray(rna_atom_mask, dtype=bool)
    if p_mask.shape != (n_atom,) or r_mask.shape != (n_atom,) or bool(np.any(p_mask & r_mask)):
        raise ValueError("ERR_INVALID_PROT_RNA_ATOM_MASKS")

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

        # Exact upstream generator.py L260-264 arithmetic order:
        delta = (x_noisy - x_denoised) / t_hat[..., None, None]
        dt = (c_tau - t_hat_scalar).to(device=device, dtype=dtype)
        x_l = x_noisy + step_scale_eta * dt * delta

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
                    sol = mrc.solve_real_mrc_relative_pose_working_only(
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
                        "abstained": sol["abstained"], "ambiguity_detected": sol["ambiguity_detected"],
                    })

    return x_l, jump_logs


# =============================================================================
# 3. `A3` Final-State RelPose + `A3_mismap` Derangement + Isolated `A3_mismap_forced`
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
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies frozen `realmap_v3` on final `A1 RAW` coordinates (`A3` or `A3_mismap`).
    If `DELIVERED_UNIQUE_POSE`, transforms ONLY RNA atoms via exact `T(x)`;
    if abstained or `ambiguity_detected`, returns an exact byte-identical copy of `raw_coords`!
    """
    pts = np.asarray(raw_coords, dtype=np.float64)
    p_mask = np.asarray(prot_atom_mask, dtype=bool)
    r_mask = np.asarray(rna_atom_mask, dtype=bool)
    sol = mrc.solve_real_mrc_relative_pose_working_only(
        pts[p_mask], prot_elements, prot_res_ids,
        pts[r_mask], rna_elements, rna_res_ids,
        work_mrc_path, origin_policy=origin_policy,
    )
    applied = (sol["status"] == "DELIVERED_UNIQUE_POSE") and (not sol["abstained"]) and (not sol["ambiguity_detected"])
    out_pts = pts.copy()
    if applied:
        sc = sol["selected_candidate"]
        out_pts[r_mask] = rel.apply_relative_se3(
            pts[r_mask],
            np.asarray(sol["c_P"], dtype=np.float64),
            np.asarray(sol["c_R"], dtype=np.float64),
            np.asarray(sc["R_rel"], dtype=np.float64),
            np.asarray(sc["t_rel"], dtype=np.float64),
        )
    rec = {
        "applied_pose": applied,
        "fallback_to_a1": (not applied),
        "fallback_byte_identical_to_raw": (not applied) and bool(np.array_equal(out_pts, pts)),
        "solver_status": sol["status"],
        "abstained": sol["abstained"],
        "ambiguity_detected": sol["ambiguity_detected"],
        "coarse_screen_status": sol.get("coarse_screen_status"),
    }
    return out_pts, rec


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
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Strictly isolated read-only `A3_mismap_forced` diagnostic (Pre-Lock v1.3 §3.2 & §4.2):
      * Runs `realmap_v3` on `wrong_mrc_path`.
      * If Stage 1 protein registration fails (`ABSTAIN_WRONG_OR_UNMATCHED_MAP` or no candidate),
        returns `(None, {"status": "FORCED_NO_PROTEIN_CANDIDATE", ...})` — NEVER masquerades as `A1`!
      * If Stage 1 passed and a top rejected/ambiguous RNA candidate exists, applies its exact `T(x)`
        with explicit disclosure that disabling abstention alters the decision rule!
    """
    pts = np.asarray(raw_coords, dtype=np.float64)
    p_mask = np.asarray(prot_atom_mask, dtype=bool)
    r_mask = np.asarray(rna_atom_mask, dtype=bool)
    sol = mrc.solve_real_mrc_relative_pose_working_only(
        pts[p_mask], prot_elements, prot_res_ids,
        pts[r_mask], rna_elements, rna_res_ids,
        wrong_mrc_path, origin_policy=origin_policy,
    )
    cand = sol.get("selected_candidate") or sol.get("top_rejected_candidate")
    if sol["status"] == "ABSTAIN_WRONG_OR_UNMATCHED_MAP" or cand is None:
        return None, {
            "status": "FORCED_NO_PROTEIN_CANDIDATE",
            "forceable": False,
            "underlying_solver_status": sol["status"],
            "disclosed_rule_change_warning": True,
        }
    out_pts = pts.copy()
    out_pts[r_mask] = rel.apply_relative_se3(
        pts[r_mask],
        np.asarray(sol["c_P"], dtype=np.float64),
        np.asarray(sol["c_R"], dtype=np.float64),
        np.asarray(cand["R_rel"], dtype=np.float64),
        np.asarray(cand["t_rel"], dtype=np.float64),
    )
    return out_pts, {
        "status": "FORCED_POSE_APPLIED_READONLY_DIAGNOSTIC",
        "forceable": True,
        "underlying_solver_status": sol["status"],
        "disclosed_rule_change_warning": True,
    }


def plan_cross_family_mismap_derangement(
    targets: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §3.2 exact deterministic cross-family, different-EMDB derangement minimizing
    `sum |log(tok_i / tok_j)|`, tie-broken by lexicographically smallest assignment tuple!
    Each target dict requires `{"target_id", "family_id", "emdb_id", "total_tokens"}`.
    Returns `{"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None}` if infeasible.
    """
    n = len(targets)
    if n < 2:
        return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}

    t_sorted = sorted(targets, key=lambda x: str(x["target_id"]))
    tids = [str(x["target_id"]) for x in t_sorted]
    fams = [str(x["family_id"]) for x in t_sorted]
    emdbs = [str(x["emdb_id"]) for x in t_sorted]
    toks = [float(x["total_tokens"]) for x in t_sorted]

    # Build valid edge costs (exact search for n <= 12 via branch-and-bound; exact Hungarian if larger)
    allowed: List[List[int]] = []
    for i in range(n):
        opts = [j for j in range(n) if j != i and fams[j] != fams[i] and emdbs[j] != emdbs[i]]
        if not opts:
            return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}
        allowed.append(opts)

    best_cost = float("inf")
    best_perm: Optional[Tuple[int, ...]] = None
    used = [False] * n
    cur = [-1] * n

    # Precompute optimistic lower bound per row for fast exact branch-and-bound
    row_min = [min(abs(math.log(toks[i] / toks[j])) for j in allowed[i]) for i in range(n)]
    suffix_lb = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_lb[i] = suffix_lb[i + 1] + row_min[i]

    def dfs(i: int, acc_cost: float) -> None:
        nonlocal best_cost, best_perm
        if acc_cost + suffix_lb[i] > best_cost + 1e-12:
            return
        if i == n:
            perm_t = tuple(cur)
            if acc_cost < best_cost - 1e-12 or (abs(acc_cost - best_cost) <= 1e-12 and (best_perm is None or perm_t < best_perm)):
                best_cost = acc_cost
                best_perm = perm_t
            return
        # Order candidates lexicographically by target index for clean deterministic tie-breaking
        for j in allowed[i]:
            if not used[j]:
                used[j] = True
                cur[i] = j
                dfs(i + 1, acc_cost + abs(math.log(toks[i] / toks[j])))
                used[j] = False

    dfs(0, 0.0)
    if best_perm is None:
        return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}
    return {
        "status": "OK",
        "assignment": {tids[i]: tids[best_perm[i]] for i in range(n)},
        "total_log_cost": round(best_cost, 8),
    }


# =============================================================================
# 4. Frozen Post-Generation Working-Half-Map-Only Evaluation Registration
# =============================================================================
def run_postgen_working_map_eval_registration(
    final_coords: np.ndarray,
    all_elements: Sequence[str],
    all_res_ids: Sequence[int],
    work_mrc_path: Path,
    *,
    origin_policy: str = "strict_declared",
    eval_voxel_A: float = mrc.DEFAULT_FINE_VOXEL_A,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §3.3 frozen post-generation working-half-map-only evaluation registration:
      * Runs identically on any arm's frozen `t = 0` (`LocalRel v3`) final structure,
        strictly isolated from generation & sample selection, reading ONLY `work_mrc_path`
        (ZERO `half_map_2` touch!);
      * Registers the ENTIRE frozen complex rigidly to `work_mrc_path` (preserving internal
        protein–RNA relative geometry verbatim!) to commit `(R_eval, t_eval, c_complex, sigma_eval)`
        BEFORE unsealing `half_map_2`!
    """
    vol_raw = mrc.load_mrc_file(work_mrc_path, origin_policy=origin_policy)
    vol_work = mrc.autocrop_working_volume(vol_raw)
    vol_eval = mrc.resample_antialiased_isotropic(vol_work, target_voxel_A=eval_voxel_A)
    gx, gy, gz = vol_eval.axes

    beads, weights = mrc.project_atomic_beads(final_coords, all_elements, group_ids=all_res_ids)
    pts_c, c_complex = rel._center_coords(beads, weights)

    v = vol_eval.vol_xyz
    v_std = float(np.std(v))
    if not np.isfinite(v).all() or v_std <= 1e-30:
        return {"ok": False, "reason": "degenerate_working_eval_map"}
    w_std = (v - float(np.mean(v))) / v_std

    cands = rel.register_rigid_body_fft_global(
        pts_c, weights, w_std, gx, gy, gz, sigma=2.2, n_rot=96, top_refine=6, seed=202699,
    )
    if not cands:
        return {"ok": False, "reason": "no_eval_registration_candidate"}
    best = cands[0]
    R_eval = best["R"]; t_eval = best["t"]
    fitted = pts_c @ R_eval.T + t_eval[None, :]
    rho = rel.splat_gaussian_grid(fitted, weights, gx, gy, gz, sigma=2.2)
    cc_work = rel.pearson_cc(rho, w_std)
    return {
        "ok": True,
        "eval_voxel_A": float(eval_voxel_A),
        "sigma_eval_A": 2.2,
        "c_complex": c_complex.tolist(),
        "R_eval": R_eval.tolist(),
        "t_eval": t_eval.tolist(),
        "work_half1_cc": round(cc_work, 6),
        "eval_grid_affine_idx_to_world": vol_eval.affine_idx_to_world.tolist(),
        "eval_grid_shape_xyz": list(vol_eval.vol_xyz.shape),
    }


# =============================================================================
# 5. Pre-Lock v1.3 Section 4 Fixed-Slot `J_set`/`Y_set` & Exact All-Completions Sign Test
# =============================================================================
def select_fixed_slot_a1(a1_raw_scores: Sequence[float]) -> Optional[int]:
    """
    Pre-Lock v1.3 §4.1: fixed slot `s*` is defined ONLY when ALL 5 `A1 RAW` ranking scores
    are finite (argmax tie-broken by lowest `sample_idx`). Returns `None` if undefined!
    """
    if len(a1_raw_scores) != 5:
        return None
    vals: List[float] = []
    for v in a1_raw_scores:
        if v is None or isinstance(v, bool):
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
    pr_dockq_unrounded: Optional[float],
    threshold: float = DEFAULT_PR_DOCKQ_THRESHOLD,
) -> Tuple[str, Optional[int]]:
    """
    Pre-Lock v1.3 §4.1 unified operational rule:
      * If `not fixed_slot_defined` -> `J_set = "INDETERMINATE"`, `Y_set = None (?)`.
      * If `j_state == "INDETERMINATE"` -> `Y_set = None (?)` (STRICTLY FORBIDS assigning 0/1
        even if a diagnostic `pr_dockq_unrounded` is supplied!).
      * If `j_state == "FAIL"` -> `Y_set = 0`.
      * If `j_state == "PASS"`:
          - complete finite `pr_dockq_unrounded >= threshold` -> `Y_set = 1`;
          - complete finite `pr_dockq_unrounded < threshold` -> `Y_set = 0`;
          - missing/non-finite `pr_dockq_unrounded` -> `Y_set = None (?)`.
    """
    if not fixed_slot_defined:
        return "INDETERMINATE", None
    if j_state not in ("PASS", "FAIL", "INDETERMINATE"):
        raise ValueError(f"ERR_INVALID_J_STATE: {j_state}")
    if j_state == "INDETERMINATE":
        return "INDETERMINATE", None
    if j_state == "FAIL":
        return "FAIL", 0
    # j_state == "PASS"
    if pr_dockq_unrounded is None or not math.isfinite(float(pr_dockq_unrounded)):
        return "PASS", None
    return "PASS", (1 if float(pr_dockq_unrounded) >= float(threshold) else 0)


def conjoin_3val_j(j_u: str, j_v: str) -> str:
    if j_u == "FAIL" or j_v == "FAIL":
        return "FAIL"
    if j_u == "PASS" and j_v == "PASS":
        return "PASS"
    return "INDETERMINATE"


def conjoin_3val_y(y_u: Optional[int], y_v: Optional[int]) -> Optional[int]:
    if y_u == 0 or y_v == 0:
        return 0
    if y_u == 1 and y_v == 1:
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
    pairs: Sequence[Tuple[Optional[int], Optional[int]]],
    *,
    linked_identical_flags: Optional[Sequence[bool]] = None,
    alpha: float = 0.05,
    min_nonzero_m: int = 6,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §4.1 exact all-compatible-completions sign-test adjudicator for `(A1_y, A3_y)`:
      * `pairs[i] = (y_a1, y_a3)` where each entry is `0`, `1`, or `None` (`?`).
      * Complete-pair p-value is strictly labeled conditional on complete pairs.
      * Primary conservative adjudication enumerates EVERY completion treating each unknown (`?`)
        side **independently** in `{0, 1}`! Robust confirmation requires ALL compatible completions
        to simultaneously satisfy `m >= min_nonzero_m`, `w > l`, AND `p_exact <= alpha`!
      * Also computes optional linked-fallback sensitivity analysis when `linked_identical_flags[i]`
        certifies byte-identical fallback (`y_a1 == y_a3` when both are `?` -> tie!).
    """
    w_comp = sum(1 for a, b in pairs if a == 0 and b == 1)
    l_comp = sum(1 for a, b in pairs if a == 1 and b == 0)
    t_comp = sum(1 for a, b in pairs if a is not None and b is not None and a == b)
    m_comp = w_comp + l_comp
    p_comp = exact_two_sided_sign_p(w_comp, l_comp)

    def _run_enum(use_linked: bool) -> Dict[str, Any]:
        # Dynamic programming over reachable (w, l) pairs -> exact even for large N!
        reachable = {(0, 0)}
        for idx, (a, b) in enumerate(pairs):
            if use_linked and linked_identical_flags is not None and linked_identical_flags[idx] and a is None and b is None:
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

    primary_indep = _run_enum(use_linked=False)
    linked_sens = _run_enum(use_linked=True) if linked_identical_flags is not None else None
    return {
        "n_families": len(pairs),
        "complete_pairs_conditional": {
            "w": w_comp, "l": l_comp, "ties": t_comp, "m": m_comp,
            "p_exact_two_sided": p_comp,
            "favorable_direction": (w_comp > l_comp),
        },
        "primary_conservative_independent_completions": primary_indep,
        "linked_fallback_sensitivity": linked_sens,
    }
