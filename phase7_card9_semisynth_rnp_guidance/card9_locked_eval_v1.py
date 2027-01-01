"""Phase 7 Card #9 (Stage A1) — Post-Freeze Locked Confirmatory Evaluator.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation of:
  1. Primary estimand D_g = sum_{s,r} w_{s,r} (U_a - U_b) with fixed pre-locked
     non-negative weights summing to 1 (NEVER re-normalized on missingness),
     full enrolled denominator G, exact [L, H] compatible missingness bounds
     (U in [0, 1] for UNKNOWN `?`, exact 0.0 for PROVABLY_UNDELIVERED), and
     G == 0 -> NO_ESTIMAND.
  2. Exact 2^G two-sided |mean| paired sign-flip permutation test (including
     exact ties), explicit count `m` of non-zero independent family blocks,
     resolution gate m >= 6 (m >= 7 for alpha=0.025), and worst-case compatible
     completion envelope (p_wc, m_wc).
  3. Strict single-chain 6-step sequential gatekeeping (7 elementary comparisons;
     Step 6 single Intersection-Union Test requiring max(p_fixed, p_rand) <= 0.05
     with separate m_fixed >= 6 and m_rand >= 6).
  4. Separate RAW / fixed-slot LocalRel v3 (PRIMARY) / post-LocalRel re-selection
     decompositions (zero Hpolish), dedicated null-regime family-level FPR
     Clopper-Pearson CI, leave-one-family-out (LOFO) sensitivity, and strictly
     non-selecting `q_hold` diagnostic.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as scipy_beta

from card9_saxs_physics_v1 import compute_inference_coarse_debye

LOCKED_EVAL_SCHEMA_VERSION = "card9_locked_eval_v1"
PRIMARY_TIMEPOINT = "fixed_slot_localrel"
SECONDARY_TIMEPOINTS: Tuple[str, ...] = ("raw_before_localrel", "post_localrel_reselect")

VALID_UTILITY_STATUSES: frozenset = frozenset({"MEASURED", "PROVABLY_UNDELIVERED", "UNKNOWN"})

ZERO_TOL = 1e-12


# ---------------------------------------------------------------------------
# Utility & Missingness Compatible Bounds
# ---------------------------------------------------------------------------
def utility_to_compatible_interval(entry: Dict[str, Any]) -> Tuple[float, float]:
    """Convert a delivery-inclusive utility record to exact compatible [l, h] in [0, 1].

    - MEASURED             -> [u, u] where u in [0, 1]
    - PROVABLY_UNDELIVERED -> [0.0, 0.0]
    - UNKNOWN (`?`)        -> [0.0, 1.0]
    """
    if not isinstance(entry, dict) or "status" not in entry:
        raise ValueError("Utility record must be a dict containing 'status'.")
    status = str(entry["status"])
    if status not in VALID_UTILITY_STATUSES:
        raise ValueError(f"Invalid utility status: {status!r}")
    if status == "PROVABLY_UNDELIVERED":
        return (0.0, 0.0)
    if status == "UNKNOWN":
        return (0.0, 1.0)
    raw = entry.get("pr_dockq")
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.floating, np.integer)):
        raise ValueError(f"MEASURED utility requires numeric pr_dockq, got {raw!r}.")
    u = float(raw)
    if (not math.isfinite(u)) or u < -1e-12 or u > 1.0 + 1e-12:
        raise ValueError(f"MEASURED pr_dockq must be in [0, 1], got {u}.")
    u_clamped = min(1.0, max(0.0, u))
    return (u_clamped, u_clamped)


def compute_family_paired_intervals(
    family_records: Sequence[Dict[str, Any]],
    strategy_a: str,
    strategy_b: str,
    timepoint: str = PRIMARY_TIMEPOINT,
) -> List[Dict[str, Any]]:
    """Compute exact compatible family-block difference intervals [L_g, H_g] for U_a - U_b.

    Validates fixed non-negative weights summing to 1.0 per family and NEVER
    re-normalizes weights when cells are UNKNOWN.
    """
    out: List[Dict[str, Any]] = []
    seen_families = set()
    for fam in family_records:
        fid = str(fam["family_id"])
        if fid in seen_families:
            raise ValueError(f"Duplicate family_id in family_records: {fid!r}")
        seen_families.add(fid)

        cells = fam.get("cells")
        if not isinstance(cells, list) or len(cells) == 0:
            raise ValueError(f"Family {fid!r} must contain a non-empty list of cells.")

        w_sum = 0.0
        L_g = 0.0
        H_g = 0.0
        n_unknown_cells = 0
        for cell in cells:
            w = float(cell["weight"])
            if (not math.isfinite(w)) or w < 0.0:
                raise ValueError(f"Negative or non-finite weight {w!r} in family {fid!r}.")
            w_sum += w
            tp_map = cell["utilities"].get(timepoint)
            if tp_map is None:
                raise ValueError(f"Missing timepoint {timepoint!r} in family {fid!r}.")
            if strategy_a not in tp_map or strategy_b not in tp_map:
                raise ValueError(
                    f"Missing strategy {strategy_a!r} or {strategy_b!r} for timepoint {timepoint!r} in family {fid!r}."
                )
            la, ha = utility_to_compatible_interval(tp_map[strategy_a])
            lb, hb = utility_to_compatible_interval(tp_map[strategy_b])
            if (ha - la) > ZERO_TOL or (hb - lb) > ZERO_TOL:
                n_unknown_cells += 1
            L_g += w * (la - hb)
            H_g += w * (ha - lb)

        if abs(w_sum - 1.0) > 1e-9:
            raise ValueError(
                f"Family {fid!r} fixed weights must sum to 1.0 (never re-normalized); got {w_sum}."
            )
        out.append(
            {
                "family_id": fid,
                "L_g": float(L_g),
                "H_g": float(H_g),
                "is_exact": abs(H_g - L_g) <= ZERO_TOL,
                "n_cells": len(cells),
                "n_unknown_cells": n_unknown_cells,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Exact 2^G Two-Sided |mean| Sign-Flip Permutation Test
# ---------------------------------------------------------------------------
def exact_two_sided_sign_flip_test(
    diffs: Sequence[float],
    zero_tol: float = ZERO_TOL,
    exact_max_m: int = 22,
) -> Dict[str, Any]:
    """Compute exact 2^G two-sided paired sign-flip p-value on |mean(D_g)| (incl. ties).

    Exploits exact sign-inversion symmetry |sum (-s_i) d_i| == |sum s_i d_i|,
    enumerating all 2^(m-1) sign configurations over the m non-zero blocks.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("diffs must be a 1D sequence.")
    if arr.size == 0:
        return {
            "status": "NO_ESTIMAND",
            "G": 0,
            "m": 0,
            "mean_obs": None,
            "T_obs": None,
            "p_value": None,
            "p_min_possible": None,
            "method": "NONE",
        }
    if not np.all(np.isfinite(arr)):
        raise ValueError("diffs contains non-finite values.")

    G = int(arr.size)
    mean_obs = float(np.mean(arr))
    sum_obs = float(np.sum(arr))
    T_obs = abs(sum_obs)

    nz_abs = np.abs(arr[np.abs(arr) > zero_tol])
    m = int(nz_abs.size)
    if m == 0:
        return {
            "status": "OK",
            "G": G,
            "m": 0,
            "mean_obs": 0.0,
            "T_obs": 0.0,
            "p_value": 1.0,
            "p_min_possible": 1.0,
            "method": "EXACT_ENUMERATION",
        }

    p_min_possible = float(2.0 ** (-(m - 1)))
    tie_tol = 1e-12 * max(1.0, T_obs)
    thresh = T_obs - tie_tol

    if m == 1:
        # Only (+1) with s_0 = +1: |d_0| == T_obs -> p = 1.0
        return {
            "status": "OK",
            "G": G,
            "m": 1,
            "mean_obs": mean_obs,
            "T_obs": T_obs,
            "p_value": 1.0,
            "p_min_possible": 1.0,
            "method": "EXACT_ENUMERATION",
        }

    if m > exact_max_m:
        raise ValueError(
            f"Exact 2^m enumeration requested for m={m} > exact_max_m={exact_max_m}."
        )

    # Fix s_0 = +1; enumerate all 2^(m-1) sign assignments for remaining (m-1) blocks in chunks
    n_half = 1 << (m - 1)
    first_val = float(nz_abs[0])
    rest = nz_abs[1:]  # length m-1
    k_bits = m - 1
    chunk_size = min(n_half, 1 << 16)
    bit_positions = np.arange(k_bits, dtype=np.uint64)

    ge_count = 0
    for start in range(0, n_half, chunk_size):
        end = min(start + chunk_size, n_half)
        masks = np.arange(start, end, dtype=np.uint64)[:, None]
        bits = (masks >> bit_positions[None, :]) & np.uint64(1)
        signs = np.where(bits == 1, 1.0, -1.0)
        totals = np.abs(first_val + signs @ rest)
        ge_count += int(np.sum(totals >= thresh))

    p_val = float(ge_count) / float(n_half)
    return {
        "status": "OK",
        "G": G,
        "m": m,
        "mean_obs": mean_obs,
        "T_obs": T_obs,
        "p_value": min(1.0, max(p_min_possible, p_val)),
        "p_min_possible": p_min_possible,
        "method": "EXACT_ENUMERATION",
    }


# ---------------------------------------------------------------------------
# Elementary Paired Comparison with Worst-Case Compatible Completion Envelope
# ---------------------------------------------------------------------------
def evaluate_paired_comparison(
    family_records: Sequence[Dict[str, Any]],
    strategy_a: str,
    strategy_b: str,
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: float = 0.05,
    min_m: int = 6,
) -> Dict[str, Any]:
    """Evaluate elementary paired comparison `strategy_a > strategy_b` on full denominator G.

    Requires simultaneously:
      1. G > 0 (else NO_ESTIMAND),
      2. Positive direction under worst-case compatible completion (mean_L > 0),
      3. Resolution gate m_wc >= min_m (default 6 for alpha=0.05; 7 for alpha=0.025),
      4. Worst-case compatible two-sided sign-flip p_wc <= alpha.
    """
    G = len(family_records)
    if G == 0:
        return {
            "comparison": f"{strategy_a} > {strategy_b}",
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "timepoint": timepoint,
            "elementary_status": "NO_ESTIMAND",
            "G": 0,
            "m_wc": 0,
            "mean_L": None,
            "mean_H": None,
            "direction_ok": False,
            "p_wc": None,
            "p_optimistic": None,
            "all_exact": True,
            "family_intervals": [],
        }

    fam_intervals = compute_family_paired_intervals(
        family_records=family_records,
        strategy_a=strategy_a,
        strategy_b=strategy_b,
        timepoint=timepoint,
    )
    L_vec = np.array([f["L_g"] for f in fam_intervals], dtype=np.float64)
    H_vec = np.array([f["H_g"] for f in fam_intervals], dtype=np.float64)

    mean_L = float(np.mean(L_vec))
    mean_H = float(np.mean(H_vec))
    direction_ok = mean_L > ZERO_TOL

    # Exact minimum compatible number of non-zero independent blocks
    m_wc = int(sum(1 for f in fam_intervals if (f["L_g"] > ZERO_TOL or f["H_g"] < -ZERO_TOL)))
    all_exact = all(f["is_exact"] for f in fam_intervals)

    def _p_for_positive_claim(vec: np.ndarray) -> float:
        if float(np.sum(vec)) <= ZERO_TOL:
            return 1.0
        res = exact_two_sided_sign_flip_test(vec)
        return float(res["p_value"])

    if all_exact:
        exact_res = exact_two_sided_sign_flip_test(L_vec)
        p_wc = float(exact_res["p_value"]) if direction_ok else 1.0
        p_opt = float(exact_res["p_value"])
        m_exact = int(exact_res["m"])
        m_wc = m_exact
    else:
        # Compute optimistic p-value at H_vec (informational only)
        p_opt = _p_for_positive_claim(H_vec)

        if not direction_ok:
            p_wc = 1.0
        else:
            uncertain_idx = [i for i, f in enumerate(fam_intervals) if not f["is_exact"]]
            option_lists: List[List[float]] = []
            total_combos = 1
            for idx in uncertain_idx:
                lo, hi = float(L_vec[idx]), float(H_vec[idx])
                opts = [lo, hi]
                if lo < -ZERO_TOL and hi > ZERO_TOL:
                    opts.append(0.0)
                option_lists.append(opts)
                total_combos *= len(opts)

            p_wc = _p_for_positive_claim(L_vec)
            # Zero-collapsed completion (maximally shrinks m while staying compatible)
            z_vec = L_vec.copy()
            for idx in uncertain_idx:
                if L_vec[idx] <= ZERO_TOL <= H_vec[idx]:
                    z_vec[idx] = 0.0
            p_wc = max(p_wc, _p_for_positive_claim(z_vec))

            if total_combos <= 4096:
                cur = L_vec.copy()
                for combo in itertools.product(*option_lists):
                    for idx, val in zip(uncertain_idx, combo):
                        cur[idx] = val
                    p_cand = _p_for_positive_claim(cur)
                    if p_cand > p_wc:
                        p_wc = p_cand
                    if p_wc >= 1.0 - 1e-15:
                        break
            else:
                # Deterministic multi-start coordinate ascent over extremal compatible values
                for start_vec in (L_vec.copy(), z_vec.copy()):
                    cur = start_vec.copy()
                    cur_p = _p_for_positive_claim(cur)
                    improved = True
                    while improved and cur_p < 1.0 - 1e-15:
                        improved = False
                        for pos, idx in enumerate(uncertain_idx):
                            best_val = cur[idx]
                            for opt_val in option_lists[pos]:
                                cur[idx] = opt_val
                                p_try = _p_for_positive_claim(cur)
                                if p_try > cur_p + 1e-15:
                                    cur_p = p_try
                                    best_val = opt_val
                                    improved = True
                            cur[idx] = best_val
                    if cur_p > p_wc:
                        p_wc = cur_p

    if m_wc < min_m:
        elem_status = "UNTESTABLE_INSUFFICIENT_M"
    elif not direction_ok:
        elem_status = "FAIL_DIRECTION"
    elif p_wc <= alpha + 1e-15:
        elem_status = "PASS"
    else:
        elem_status = "FAIL_ALPHA"

    return {
        "comparison": f"{strategy_a} > {strategy_b}",
        "strategy_a": strategy_a,
        "strategy_b": strategy_b,
        "timepoint": timepoint,
        "elementary_status": elem_status,
        "G": G,
        "m_wc": m_wc,
        "min_m_required": min_m,
        "mean_L": mean_L,
        "mean_H": mean_H,
        "direction_ok": direction_ok,
        "p_wc": p_wc,
        "p_optimistic": p_opt,
        "alpha": alpha,
        "all_exact": all_exact,
        "family_intervals": fam_intervals,
    }


# ---------------------------------------------------------------------------
# Strict Single-Chain 6-Step Sequential Gatekeeping (7 Elementary Comparisons)
# ---------------------------------------------------------------------------
def run_single_chain_6step_gatekeeping(
    family_records: Sequence[Dict[str, Any]],
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: float = 0.05,
    min_m: int = 6,
) -> Dict[str, Any]:
    """Execute the pre-locked single-chain 6-step sequential gatekeeping sequence.

    Steps (every step two-sided alpha=0.05, positive direction, worst-case completion, m>=6):
      Step 1: Arm 3 > Arm 1
      Step 2: Arm 3 > Arm 2                 (Joint SAXS specificity requires Step 1 & 2)
      Step 3: Arm 1 > Arm 0
      Step 4: Arm 1 > Arm 1c                (Loc specificity & Gate 4 entry require Step 3 & 4)
      Step 5: Arm 4 (K=1) > Arm 3           (Additional-reading package gain ONLY)
      Step 6 (Single IUT):
              Arm 4 (K=1) > Arm 4_fixed (K=1) AND Arm 4 (K=1) > Arm 4_rand (K=1)
              (both positive direction, separate m >= 6 reported, max(p_fixed, p_rand) <= 0.05)
    """
    G = len(family_records)
    if G == 0:
        return {
            "status": "NO_ESTIMAND",
            "timepoint": timepoint,
            "G": 0,
            "steps": [],
            "claims": {
                "joint_saxs_specificity_confirmed": False,
                "loc_specificity_and_gate4_entry_confirmed": False,
                "query_package_gain_k1_confirmed": False,
                "active_selection_attribution_k1_confirmed": False,
            },
        }

    single_steps = [
        (1, "Gate 1a", "Arm 3", "Arm 1"),
        (2, "Gate 1b", "Arm 3", "Arm 2"),
        (3, "Gate 2a", "Arm 1", "Arm 0"),
        (4, "Gate 2b", "Arm 1", "Arm 1c"),
        (5, "Gate 4a", "Arm 4 (K=1)", "Arm 3"),
    ]

    steps_out: List[Dict[str, Any]] = []
    chain_active = True

    for step_num, gate_id, arm_a, arm_b in single_steps:
        comp = evaluate_paired_comparison(
            family_records=family_records,
            strategy_a=arm_a,
            strategy_b=arm_b,
            timepoint=timepoint,
            alpha=alpha,
            min_m=min_m,
        )
        raw_pass = comp["elementary_status"] == "PASS"
        if not chain_active:
            conf_status = "HALTED_BY_PRIOR_GATE"
        elif raw_pass:
            conf_status = "PASS"
        else:
            conf_status = comp["elementary_status"]
            chain_active = False

        steps_out.append(
            {
                "step": step_num,
                "gate_id": gate_id,
                "type": "ELEMENTARY",
                "confirmatory_status": conf_status,
                "raw_pass": raw_pass,
                "comparison": comp,
            }
        )

    # Step 6: Single Intersection-Union Test (IUT)
    comp_fixed = evaluate_paired_comparison(
        family_records=family_records,
        strategy_a="Arm 4 (K=1)",
        strategy_b="Arm 4_fixed (K=1)",
        timepoint=timepoint,
        alpha=alpha,
        min_m=min_m,
    )
    comp_rand = evaluate_paired_comparison(
        family_records=family_records,
        strategy_a="Arm 4 (K=1)",
        strategy_b="Arm 4_rand (K=1)",
        timepoint=timepoint,
        alpha=alpha,
        min_m=min_m,
    )

    p_fixed = float(comp_fixed["p_wc"])
    p_rand = float(comp_rand["p_wc"])
    p_iut = max(p_fixed, p_rand)
    m_fixed = int(comp_fixed["m_wc"])
    m_rand = int(comp_rand["m_wc"])
    both_dir_ok = bool(comp_fixed["direction_ok"] and comp_rand["direction_ok"])
    both_m_ok = (m_fixed >= min_m) and (m_rand >= min_m)
    raw_iut_pass = (
        both_dir_ok
        and both_m_ok
        and (p_iut <= alpha + 1e-15)
        and comp_fixed["elementary_status"] == "PASS"
        and comp_rand["elementary_status"] == "PASS"
    )

    if not chain_active:
        step6_status = "HALTED_BY_PRIOR_GATE"
    elif raw_iut_pass:
        step6_status = "PASS"
    elif not both_m_ok:
        step6_status = "UNTESTABLE_INSUFFICIENT_M"
        chain_active = False
    elif not both_dir_ok:
        step6_status = "FAIL_DIRECTION"
        chain_active = False
    else:
        step6_status = "FAIL_IUT_ALPHA"
        chain_active = False

    steps_out.append(
        {
            "step": 6,
            "gate_id": "Gate 4b (Single IUT)",
            "type": "INTERSECTION_UNION_TEST",
            "confirmatory_status": step6_status,
            "raw_pass": raw_iut_pass,
            "p_iut": p_iut,
            "m_fixed": m_fixed,
            "m_rand": m_rand,
            "both_direction_ok": both_dir_ok,
            "comparison_fixed": comp_fixed,
            "comparison_rand": comp_rand,
        }
    )

    by_step = {s["step"]: s["confirmatory_status"] == "PASS" for s in steps_out}
    claims = {
        "joint_saxs_specificity_confirmed": bool(by_step[1] and by_step[2]),
        "loc_specificity_and_gate4_entry_confirmed": bool(
            by_step[1] and by_step[2] and by_step[3] and by_step[4]
        ),
        "query_package_gain_k1_confirmed": bool(
            by_step[1] and by_step[2] and by_step[3] and by_step[4] and by_step[5]
        ),
        "active_selection_attribution_k1_confirmed": bool(
            by_step[1] and by_step[2] and by_step[3] and by_step[4] and by_step[5] and by_step[6]
        ),
    }

    return {
        "status": "EVALUATED",
        "timepoint": timepoint,
        "G": G,
        "alpha": alpha,
        "min_m": min_m,
        "steps": steps_out,
        "claims": claims,
    }


# ---------------------------------------------------------------------------
# Dedicated Null-Regime Family-Level FPR Clopper-Pearson CI
# ---------------------------------------------------------------------------
def compute_null_regime_fpr_ci(
    null_family_fp_flags: Dict[str, bool],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute exact two-sided Clopper-Pearson (1-alpha) CI for family-level null FPR."""
    n = len(null_family_fp_flags)
    if n == 0:
        return {
            "status": "NO_ESTIMAND",
            "n_null_families": 0,
            "n_false_positive_families": 0,
            "fpr_point": None,
            "ci_lower": None,
            "ci_upper": None,
            "alpha": alpha,
        }
    k = sum(1 for v in null_family_fp_flags.values() if bool(v))
    lo = 0.0 if k == 0 else float(scipy_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return {
        "status": "EVALUATED",
        "n_null_families": n,
        "n_false_positive_families": k,
        "fpr_point": float(k) / float(n),
        "ci_lower": lo,
        "ci_upper": hi,
        "alpha": alpha,
        "per_family_fp": {str(fid): bool(flag) for fid, flag in sorted(null_family_fp_flags.items())},
    }


# ---------------------------------------------------------------------------
# Leave-One-Family-Out (LOFO) Sensitivity Analysis
# ---------------------------------------------------------------------------
def compute_lofo_sensitivity(
    family_records: Sequence[Dict[str, Any]],
    comparisons: Sequence[Tuple[str, str]],
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: float = 0.05,
    min_m: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run leave-one-family-out sensitivity across all elementary comparisons."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for arm_a, arm_b in comparisons:
        key = f"{arm_a} > {arm_b}"
        rows: List[Dict[str, Any]] = []
        for idx, excluded in enumerate(family_records):
            subset = [f for j, f in enumerate(family_records) if j != idx]
            res = evaluate_paired_comparison(
                family_records=subset,
                strategy_a=arm_a,
                strategy_b=arm_b,
                timepoint=timepoint,
                alpha=alpha,
                min_m=min_m,
            )
            rows.append(
                {
                    "excluded_family_id": str(excluded["family_id"]),
                    "G_lofo": res["G"],
                    "m_wc": res["m_wc"],
                    "mean_L": res["mean_L"],
                    "mean_H": res["mean_H"],
                    "p_wc": res["p_wc"],
                    "elementary_status": res["elementary_status"],
                }
            )
        out[key] = rows
    return out


# ---------------------------------------------------------------------------
# Strictly Non-Selecting Out-of-Band `q_hold` Diagnostic
# ---------------------------------------------------------------------------
def evaluate_q_hold_diagnostic_non_selecting(
    selected_atoms: Sequence[Dict[str, Any]],
    q_work_grid: Sequence[float],
    I_work: Sequence[float],
    sigma_work: Sequence[float],
    q_hold_grid: Sequence[float],
    I_hold_obs: Sequence[float],
    sigma_hold: Sequence[float],
) -> Dict[str, Any]:
    """Evaluate frozen candidate's coarse Debye curve on sealed `q_hold` (STRICTLY NON-SELECTING).

    Fits (scale, bg) strictly on `q_work`, freezes those nuisance parameters, and
    computes out-of-band reduced chi2 on `q_hold`. NEVER used for model selection.
    """
    qw = np.asarray(q_work_grid, dtype=np.float64)
    Iw = np.asarray(I_work, dtype=np.float64)
    sw = np.asarray(sigma_work, dtype=np.float64)
    qh = np.asarray(q_hold_grid, dtype=np.float64)
    Ih = np.asarray(I_hold_obs, dtype=np.float64)
    sh = np.asarray(sigma_hold, dtype=np.float64)

    m_work, _ = compute_inference_coarse_debye(selected_atoms, qw)
    m_hold, _ = compute_inference_coarse_debye(selected_atoms, qh)

    # Fit (scale, bg) strictly on q_work
    w = 1.0 / sw
    design = np.column_stack([m_work, np.ones_like(qw)])
    coef, _, _, _ = np.linalg.lstsq(design * w[:, None], Iw * w, rcond=None)
    c_work, b_work = float(coef[0]), float(coef[1])

    pred_hold = c_work * m_hold + b_work
    resid_hold = (Ih - pred_hold) / sh
    chi2_hold = float(resid_hold @ resid_hold)
    red_chi2_hold = chi2_hold / float(max(1, qh.size))

    return {
        "diagnostic_only_non_selecting": True,
        "fitted_scale_from_q_work_only": c_work,
        "fitted_bg_from_q_work_only": b_work,
        "q_hold_chi2": chi2_hold,
        "q_hold_reduced_chi2": red_chi2_hold,
        "n_q_hold": int(qh.size),
    }


# ---------------------------------------------------------------------------
# End-to-End Post-Freeze Evaluator Joining `solver_decisions` + `sealed_bundles`
# ---------------------------------------------------------------------------
def evaluate_frozen_study(
    solver_decisions: Dict[str, Any],
    sealed_bundles: Sequence[Dict[str, Any]],
    cell_weights_by_family: Dict[str, Dict[Tuple[str, int], float]],
    working_obs_by_target: Optional[Dict[str, Dict[str, Any]]] = None,
    pool_candidates_by_target: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    alpha: float = 0.05,
    min_m: int = 6,
) -> Dict[str, Any]:
    """Post-freeze evaluator joining frozen solver decisions with sealed oracle truth."""
    det_payload = solver_decisions["deterministic_payload"]
    targets_by_id = {
        str(t["anon_target_id"]): t for t in det_payload["targets"]
    }

    non_null_by_family: Dict[str, List[Dict[str, Any]]] = {}
    null_family_fp: Dict[str, bool] = {}
    q_hold_diagnostics: List[Dict[str, Any]] = []

    for bundle in sealed_bundles:
        tid = str(bundle["anon_target_id"])
        if tid not in targets_by_id:
            raise ValueError(f"Frozen solver_decisions missing enrolled target {tid!r}.")
        t_dec = targets_by_id[tid]

        # Cryptographic provenance integrity check on public working_obs
        if t_dec["working_obs_sha256"] != bundle["working_obs_sha256"]:
            raise ValueError(
                f"working_obs_sha256 mismatch for target {tid!r}: possible tampering or split mismatch."
            )

        fid = str(bundle["family_id"])
        sid = str(bundle["scenario_id"])
        rid = int(bundle["rep_id"])
        is_null = bool(bundle["hidden_params"]["is_null_regime"])

        if is_null:
            # Family is false positive if Arm 3 claims SAXS applied on any null scenario
            arm3_fp = bool(t_dec["budget_results"]["Arm 3"]["saxs_applied"])
            null_family_fp[fid] = bool(null_family_fp.get(fid, False) or arm3_fp)
            continue

        if fid not in cell_weights_by_family or (sid, rid) not in cell_weights_by_family[fid]:
            raise ValueError(f"Missing pre-locked cell weight for ({fid}, {sid}, {rid}).")
        weight = float(cell_weights_by_family[fid][(sid, rid)])

        gt_eval = bundle["ground_truth_eval"]
        cell_utils: Dict[str, Dict[str, Dict[str, Any]]] = {
            PRIMARY_TIMEPOINT: {},
            "raw_before_localrel": {},
            "post_localrel_reselect": {},
        }

        for bkey, bres in t_dec["budget_results"].items():
            sel_cid = str(bres["selected_candidate_id"])
            # Primary fixed-slot LocalRel v3 utility of RAW-selected Top-1 slot
            lr_map = gt_eval[PRIMARY_TIMEPOINT]
            cell_utils[PRIMARY_TIMEPOINT][bkey] = (
                dict(lr_map[sel_cid])
                if sel_cid in lr_map
                else {"status": "PROVABLY_UNDELIVERED", "pr_dockq": None}
            )
            # Secondary RAW-before-LocalRel utility
            raw_map = gt_eval["raw_before_localrel"]
            cell_utils["raw_before_localrel"][bkey] = (
                dict(raw_map[sel_cid])
                if sel_cid in raw_map
                else {"status": "PROVABLY_UNDELIVERED", "pr_dockq": None}
            )
            # Secondary post-LocalRel re-selection utility (falls back to fixed-slot if omitted)
            post_map = gt_eval.get("post_localrel_reselect", {})
            if bkey in post_map:
                cell_utils["post_localrel_reselect"][bkey] = dict(post_map[bkey])
            else:
                cell_utils["post_localrel_reselect"][bkey] = dict(cell_utils[PRIMARY_TIMEPOINT][bkey])

        non_null_by_family.setdefault(fid, []).append(
            {
                "scenario_id": sid,
                "rep_id": rid,
                "weight": weight,
                "utilities": cell_utils,
            }
        )

        # Optional strictly non-selecting q_hold diagnostic on Arm 3 Top-1
        if (
            working_obs_by_target is not None
            and pool_candidates_by_target is not None
            and tid in working_obs_by_target
            and tid in pool_candidates_by_target
        ):
            arm3_sel = str(t_dec["budget_results"]["Arm 3"]["selected_candidate_id"])
            cand_map = {str(c["candidate_id"]): c for c in pool_candidates_by_target[tid]}
            if arm3_sel in cand_map:
                wobs = working_obs_by_target[tid]
                diag = evaluate_q_hold_diagnostic_non_selecting(
                    selected_atoms=cand_map[arm3_sel]["atoms"],
                    q_work_grid=wobs["q_work_grid"],
                    I_work=wobs["I_work"],
                    sigma_work=wobs["sigma_work"],
                    q_hold_grid=bundle["q_hold_grid"],
                    I_hold_obs=bundle["I_hold_obs"],
                    sigma_hold=bundle["sigma_hold"],
                )
                diag["anon_target_id"] = tid
                diag["family_id"] = fid
                diag["strategy"] = "Arm 3"
                diag["selected_candidate_id"] = arm3_sel
                q_hold_diagnostics.append(diag)

    family_records = [
        {"family_id": fid, "cells": non_null_by_family[fid]}
        for fid in sorted(non_null_by_family.keys())
    ]

    primary_gatekeeping = run_single_chain_6step_gatekeeping(
        family_records=family_records,
        timepoint=PRIMARY_TIMEPOINT,
        alpha=alpha,
        min_m=min_m,
    )

    primary_elementary_pairs = [
        ("Arm 3", "Arm 1"),
        ("Arm 3", "Arm 2"),
        ("Arm 1", "Arm 0"),
        ("Arm 1", "Arm 1c"),
        ("Arm 4 (K=1)", "Arm 3"),
        ("Arm 4 (K=1)", "Arm 4_fixed (K=1)"),
        ("Arm 4 (K=1)", "Arm 4_rand (K=1)"),
    ]

    # Strictly secondary decompositions (RAW, post-LocalRel, Arm 0p, K=2 budgets)
    secondary_decompositions: Dict[str, Any] = {
        "descriptive_only": True,
        "hpolish_used": False,
        "raw_before_localrel": {
            f"{a} > {b}": evaluate_paired_comparison(
                family_records, a, b, timepoint="raw_before_localrel", alpha=alpha, min_m=min_m
            )
            for a, b in primary_elementary_pairs
        },
        "post_localrel_reselect": {
            f"{a} > {b}": evaluate_paired_comparison(
                family_records, a, b, timepoint="post_localrel_reselect", alpha=alpha, min_m=min_m
            )
            for a, b in primary_elementary_pairs
        },
        "arm0p_descriptive": evaluate_paired_comparison(
            family_records, "Arm 0p", "Arm 0", timepoint=PRIMARY_TIMEPOINT, alpha=alpha, min_m=min_m
        ),
        "secondary_k2_budgets": {
            "Arm 4 (K=2) > Arm 3": evaluate_paired_comparison(
                family_records, "Arm 4 (K=2)", "Arm 3", timepoint=PRIMARY_TIMEPOINT, alpha=alpha, min_m=min_m
            ),
            "Arm 4 (K=2) > Arm 4_fixed (K=2)": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 4_fixed (K=2)",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=alpha,
                min_m=min_m,
            ),
            "Arm 4 (K=2) > Arm 4_rand (K=2)": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 4_rand (K=2)",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=alpha,
                min_m=min_m,
            ),
        },
    }

    lofo = compute_lofo_sensitivity(
        family_records=family_records,
        comparisons=primary_elementary_pairs,
        timepoint=PRIMARY_TIMEPOINT,
        alpha=alpha,
        min_m=min_m,
    )

    null_fpr = compute_null_regime_fpr_ci(null_family_fp, alpha=alpha)

    return {
        "schema_version": LOCKED_EVAL_SCHEMA_VERSION,
        "epistemic_label": "Real-Geometry Reference-Derived Semi-Synthetic Forward-Model Stress Benchmark",
        "primary_timepoint": PRIMARY_TIMEPOINT,
        "hpolish_used": False,
        "solver_deterministic_payload_sha256": solver_decisions["operational_metadata"][
            "deterministic_payload_sha256"
        ],
        "primary_confirmatory_6step": primary_gatekeeping,
        "secondary_decompositions": secondary_decompositions,
        "lofo_sensitivity": lofo,
        "null_regime_fpr": null_fpr,
        "q_hold_diagnostic": {
            "diagnostic_only_non_selecting": True,
            "n_records": len(q_hold_diagnostics),
            "records": q_hold_diagnostics,
        },
    }
