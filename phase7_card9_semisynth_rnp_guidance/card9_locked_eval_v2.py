"""Phase 7 Card #9 (Stage A1) V2 — Post-Freeze Locked Confirmatory Evaluator.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation closing all V1 audit findings:
  1. External Pre-Locked Roster & Full 5-Hash Cryptographic Binding (A1.1):
     - Requires explicit external `enrolled_roster` specifying exact families, targets,
       scenarios, replicates, non-negative weights summing to 1 per family, null-regime
       targets, and all 12 budget keys.
     - Recomputes from canonical JSON (NEVER trusting claimed digests!) and cross-verifies:
       `blind_pool_sha256`, `working_obs_sha256`, `potential_response_table_sha256`,
       `solver_decisions_deterministic_payload_sha256`, and `evaluator_lock_sha256`.
     - Rejects duplicate/extra/missing targets or hash mismatches (fail closed), or (ONLY
       for explicit pre-locked runtime fault records) preserves the FULL planned
       denominator `G` with explicit `UNKNOWN_UNMEASURED` (`? -> [0, 1]`) bounds.
  2. Missing Slot Keys, Shared-Event Joint Completion & Re-Selection Honesty (A1.2):
     - Missing utility keys raise `ValueError` (NEVER silently treated as `0.0`!).
     - Exact shared-scoring-event joint completion keyed by
       `(target_id, scenario_id, replicate_id, candidate_id, scoring_timepoint, delivery_event_id)`:
       aggregates signed weights FIRST (`+w - w = 0`) so shared `?` cancels cleanly to `[0, 0]`.
     - Labels bounds explicitly as `CONSERVATIVE_OUTER_BOUND` whenever joint attainability
       across families is not proven (never falsely calling unverified outer bounds "exact").
     - NEVER copies fixed-slot results into `post_localrel_reselect`: emits
       `status = "NOT_COMPUTED"` whenever post-LocalRel re-selection was not provided.
  3. Unidentifiable-Control Gate Halting & Exact §282 Gate IDs (A1.3, A1.8):
     - Gate IDs: `Gate 1`, `Gate 2`, `Gate 3a`, `Gate 3b`, `Gate 4a`, `Gate 4b (Single IUT)`.
     - If ANY enrolled family has `control_status == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"` on
       `Arm 2` (Gate 2) or `Arm 1c` (Gate 3b), records `CONTROL_UNIDENTIFIABLE` (preserving
       full denominator `G`, NEVER scoring the control as `0.0`) and HALTS confirmatory
       propagation immediately.
     - Explicit Inference-Validity Gate fallback to finite-panel descriptive-only if unmet.
  4. Exact Zero-Tolerance Fixed-Point Integer/Fraction Sign-Flip Test (A1.7):
     - Exact `Fraction` / arbitrary-precision integer arithmetic (`tau0 = 0`, `tau_tie = 0`),
       ZERO dropping of near-zero terms, ZERO adaptive tolerance.
     - On any positive product box (`sum(L) > 0`), exact worst-case p-value is PROVABLY at
       `d^L` and best-case at `d^H` (`p_best <= p_worst` ALWAYS, zero local-search heuristic).
     - Enforces `m_max = 22` exact enumeration cap (`m > 22` -> `EXACT_ENUM_CAP_EXCEEDED`,
       never dropping families).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import beta as scipy_beta

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card9_oracle_and_ipc_v2 import (
    ENROLLED_ROSTER_SCHEMA_VERSION,
    canonical_json_bytes,
    compute_blind_pool_sha256,
    sha256_canonical,
    validate_working_obs_strict,
)
from card9_saxs_physics_v2 import compute_inference_coarse_debye

LOCKED_EVAL_SCHEMA_VERSION = "card9_locked_eval_v2"
PRIMARY_TIMEPOINT = "fixed_slot_localrel"
SECONDARY_TIMEPOINTS: Tuple[str, ...] = ("raw_before_localrel", "post_localrel_reselect")

ALL_12_BUDGET_KEYS: Tuple[str, ...] = (
    "Arm 0",
    "Arm 0p",
    "Arm 1",
    "Arm 1c",
    "Arm 2",
    "Arm 3",
    "Arm 4 (K=1)",
    "Arm 4 (K=2)",
    "Arm 4_fixed (K=1)",
    "Arm 4_fixed (K=2)",
    "Arm 4_rand (K=1)",
    "Arm 4_rand (K=2)",
)

VALID_UTILITY_STATUSES: frozenset = frozenset(
    {
        "MEASURED",
        "PROVABLY_UNDELIVERED",
        "UNKNOWN",
        "UNKNOWN_UNMEASURED",
        "CONTROL_UNIDENTIFIABLE",
    }
)

VALID_RUNTIME_FAULT_TYPES: frozenset = frozenset(
    {"EVALUATOR_OR_RUNTIME_UNKNOWN", "SOLVER_CRASH_UNDELIVERED"}
)

UTILITY_FIXED_POINT_SCALE: int = 10**12
EXACT_SIGN_FLIP_MAX_M: int = 22


# ---------------------------------------------------------------------------
# Exact Rational / Fixed-Point Helpers (tau0 = 0, tau_tie = 0)
# ---------------------------------------------------------------------------
def to_exact_fraction(val: Any, name: str = "value") -> Fraction:
    """Convert numeric or string value to exact `fractions.Fraction` without binary-float drift."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} must be numeric, got {val!r}.")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, np.integer):
        return Fraction(int(val), 1)
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{name} must be finite Decimal, got {val!r}.")
        return Fraction(val)
    if isinstance(val, str):
        try:
            dec = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{name} string is not a valid decimal: {val!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"{name} string must be finite, got {val!r}.")
        return Fraction(dec)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite float, got {fval!r}.")
        return Fraction(Decimal(str(fval)))
    raise ValueError(f"Unsupported type for {name}: {type(val).__name__}.")


def quantize_fixed_point(val: Any, scale: int = UTILITY_FIXED_POINT_SCALE, name: str = "value") -> Fraction:
    """Quantize value to exact fixed-point integer multiple of 1 / scale."""
    f = to_exact_fraction(val, name=name)
    dec_val = Decimal(f.numerator) / Decimal(f.denominator)
    q_int = int((dec_val * Decimal(scale)).to_integral_value(rounding=ROUND_HALF_EVEN))
    return Fraction(q_int, scale)


def _normalize_event_key(raw_key: Any) -> Optional[Tuple[str, str, int, str, str, str]]:
    """Normalize explicit 6-part scoring event key if provided."""
    if raw_key is None:
        return None
    if isinstance(raw_key, dict):
        req = (
            "target_id",
            "scenario_id",
            "replicate_id",
            "candidate_id",
            "scoring_timepoint",
            "delivery_event_id",
        )
        if any(k not in raw_key for k in req):
            raise ValueError(f"event_key dict missing required fields: {req}")
        return (
            str(raw_key["target_id"]),
            str(raw_key["scenario_id"]),
            int(raw_key["replicate_id"]),
            str(raw_key["candidate_id"]),
            str(raw_key["scoring_timepoint"]),
            str(raw_key["delivery_event_id"]),
        )
    if isinstance(raw_key, (list, tuple)) and len(raw_key) == 6:
        return (
            str(raw_key[0]),
            str(raw_key[1]),
            int(raw_key[2]),
            str(raw_key[3]),
            str(raw_key[4]),
            str(raw_key[5]),
        )
    raise ValueError(f"Invalid event_key format: {raw_key!r}")


# ---------------------------------------------------------------------------
# Utility Interval Conversion & Exact Shared-Event Joint Completion (A1.2)
# ---------------------------------------------------------------------------
def utility_to_compatible_interval_exact(entry: Dict[str, Any]) -> Tuple[Fraction, Fraction, str]:
    """Convert delivery-inclusive utility record to exact Fraction [l, h] in [0, 1].

    Returns `(l_frac, h_frac, normalized_status)`.
    """
    if not isinstance(entry, dict) or "status" not in entry:
        raise ValueError("Utility record must be a dict containing 'status'.")
    status = str(entry["status"])
    if status not in VALID_UTILITY_STATUSES:
        raise ValueError(f"Invalid utility status: {status!r}")
    if status == "PROVABLY_UNDELIVERED":
        return Fraction(0, 1), Fraction(0, 1), "PROVABLY_UNDELIVERED"
    if status in ("UNKNOWN", "UNKNOWN_UNMEASURED"):
        return Fraction(0, 1), Fraction(1, 1), "UNKNOWN_UNMEASURED"
    if status == "CONTROL_UNIDENTIFIABLE":
        return Fraction(0, 1), Fraction(1, 1), "CONTROL_UNIDENTIFIABLE"
    raw = entry.get("pr_dockq")
    u_frac = to_exact_fraction(raw, name="pr_dockq")
    if u_frac < 0 or u_frac > 1:
        raise ValueError(f"MEASURED pr_dockq must be in [0, 1], got {u_frac}.")
    return u_frac, u_frac, "MEASURED"


def compute_family_paired_intervals(
    family_records: Sequence[Dict[str, Any]],
    strategy_a: str,
    strategy_b: str,
    timepoint: str = PRIMARY_TIMEPOINT,
) -> Dict[str, Any]:
    """Compute exact compatible family intervals [L_g, H_g] with shared-scoring-event cancellation.

    Aggregates signed weights (+w for strategy_a, -w for strategy_b) by canonical
    `event_key = (target_id, scenario_id, replicate_id, candidate_id, scoring_timepoint, delivery_event_id)`
    FIRST so identical delivered scoring events (e.g. non-triggered Arm 4 == Arm 3 or
    both arms selecting the same unknown `?` slot) cancel cleanly (+w - w = 0 -> [0, 0]).

    Explicitly tracks cross-family shared unknown events and event provenance so
    unverified coordinate-wise bounds are labeled `CONSERVATIVE_OUTER_BOUND` (NEVER
    falsely called "exact").
    """
    fam_out: List[Dict[str, Any]] = []
    seen_families: Set[str] = set()
    unidentifiable_control_families: List[str] = []

    has_full_event_provenance = True
    global_event_intervals: Dict[Tuple[Any, ...], Tuple[Fraction, Fraction]] = {}
    unknown_event_to_families: Dict[Tuple[Any, ...], Set[str]] = {}
    total_cancelled_shared_events = 0

    for fam in family_records:
        fid = str(fam["family_id"])
        if fid in seen_families:
            raise ValueError(f"Duplicate family_id in family_records: {fid!r}")
        seen_families.add(fid)

        cells = fam.get("cells")
        if not isinstance(cells, list) or len(cells) == 0:
            raise ValueError(f"Family {fid!r} must contain a non-empty list of cells.")

        w_sum = Fraction(0, 1)
        net_weight_by_event: Dict[Tuple[Any, ...], Fraction] = {}
        local_interval_by_event: Dict[Tuple[Any, ...], Tuple[Fraction, Fraction]] = {}
        saw_both_arms_on_event: Set[Tuple[Any, ...]] = set()
        fam_control_unidentifiable = False

        for c_idx, cell in enumerate(cells):
            w_frac = to_exact_fraction(cell["weight"], name=f"weight[{fid}:{c_idx}]")
            if w_frac < 0:
                raise ValueError(f"Negative weight {w_frac} in family {fid!r}.")
            w_sum += w_frac

            tp_map = cell["utilities"].get(timepoint)
            if tp_map is None:
                raise ValueError(f"Missing timepoint {timepoint!r} in family {fid!r}.")
            if strategy_a not in tp_map or strategy_b not in tp_map:
                raise ValueError(
                    f"Missing strategy {strategy_a!r} or {strategy_b!r} for timepoint {timepoint!r} in family {fid!r}."
                )

            rec_a = tp_map[strategy_a]
            rec_b = tp_map[strategy_b]

            if (
                str(rec_a.get("control_status", "")) == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"
                or str(rec_b.get("control_status", "")) == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"
                or str(rec_a.get("status", "")) == "CONTROL_UNIDENTIFIABLE"
                or str(rec_b.get("status", "")) == "CONTROL_UNIDENTIFIABLE"
            ):
                fam_control_unidentifiable = True

            la, ha, _ = utility_to_compatible_interval_exact(rec_a)
            lb, hb, _ = utility_to_compatible_interval_exact(rec_b)

            ev_a = _normalize_event_key(rec_a.get("event_key"))
            ev_b = _normalize_event_key(rec_b.get("event_key"))
            if ev_a is None:
                has_full_event_provenance = False
                ev_a_key: Tuple[Any, ...] = ("__UNPROVENANCED__", fid, c_idx, "A", strategy_a)
            else:
                ev_a_key = ev_a
            if ev_b is None:
                has_full_event_provenance = False
                ev_b_key: Tuple[Any, ...] = ("__UNPROVENANCED__", fid, c_idx, "B", strategy_b)
            else:
                ev_b_key = ev_b

            # Verify identical event keys always carry identical utility intervals
            for ev_k, iv in ((ev_a_key, (la, ha)), (ev_b_key, (lb, hb))):
                if ev_k in global_event_intervals and global_event_intervals[ev_k] != iv:
                    raise ValueError(
                        f"Inconsistent utility interval for shared event_key {ev_k!r}: "
                        f"{global_event_intervals[ev_k]} vs {iv}."
                    )
                global_event_intervals[ev_k] = iv
                local_interval_by_event[ev_k] = iv

            if ev_a_key == ev_b_key:
                saw_both_arms_on_event.add(ev_a_key)

            net_weight_by_event[ev_a_key] = net_weight_by_event.get(ev_a_key, Fraction(0, 1)) + w_frac
            net_weight_by_event[ev_b_key] = net_weight_by_event.get(ev_b_key, Fraction(0, 1)) - w_frac

        # Fixed pre-locked weights must sum to 1 (never re-normalized on missingness)
        if abs(float(w_sum) - 1.0) > 1e-9:
            raise ValueError(
                f"Family {fid!r} fixed weights must sum to 1.0 (never re-normalized); got {float(w_sum)}."
            )

        if fam_control_unidentifiable:
            unidentifiable_control_families.append(fid)

        L_g = Fraction(0, 1)
        H_g = Fraction(0, 1)
        n_unknown_active_events = 0
        n_cancelled_fam = 0
        for ev_k, net_w in net_weight_by_event.items():
            l_e, h_e = local_interval_by_event[ev_k]
            is_unk = h_e > l_e
            if net_w == 0:
                if ev_k in saw_both_arms_on_event and is_unk:
                    n_cancelled_fam += 1
                continue
            if is_unk:
                n_unknown_active_events += 1
                unknown_event_to_families.setdefault(ev_k, set()).add(fid)
            if net_w > 0:
                L_g += net_w * l_e
                H_g += net_w * h_e
            else:
                L_g += net_w * h_e
                H_g += net_w * l_e

        total_cancelled_shared_events += n_cancelled_fam
        fam_out.append(
            {
                "family_id": fid,
                "L_g_frac": L_g,
                "H_g_frac": H_g,
                "L_g": float(L_g),
                "H_g": float(H_g),
                "is_exact": (L_g == H_g),
                "n_cells": len(cells),
                "n_unknown_active_events": n_unknown_active_events,
                "n_cancelled_shared_unknown_events": n_cancelled_fam,
                "control_unidentifiable": fam_control_unidentifiable,
            }
        )

    cross_family_shared_unknowns = sorted(
        str(ev_k) for ev_k, fset in unknown_event_to_families.items() if len(fset) > 1
    )
    all_exact = all(f["is_exact"] for f in fam_out)

    if all_exact:
        joint_attainability_proven = True
        bound_classification = "EXACT_POINT"
    elif has_full_event_provenance and len(cross_family_shared_unknowns) == 0:
        joint_attainability_proven = True
        bound_classification = "EXACT_JOINT_PRODUCT_BOX"
    else:
        joint_attainability_proven = False
        bound_classification = "CONSERVATIVE_OUTER_BOUND"

    return {
        "family_intervals": fam_out,
        "all_exact": all_exact,
        "has_full_event_provenance": has_full_event_provenance,
        "n_cancelled_shared_unknown_events": total_cancelled_shared_events,
        "cross_family_shared_unknown_events": cross_family_shared_unknowns,
        "joint_attainability_proven": joint_attainability_proven,
        "bound_classification": bound_classification,
        "unidentifiable_control_families": sorted(unidentifiable_control_families),
    }


# ---------------------------------------------------------------------------
# A1.7 Exact Zero-Tolerance Fixed-Point Integer/Fraction Sign-Flip Test (tau0 = tau_tie = 0)
# ---------------------------------------------------------------------------
def _count_extreme_sign_flips_exact_int(nz_int: Sequence[int], T_obs_int: int) -> int:
    """Count sign vectors (with s_0 = +1 fixed) satisfying |sum s_i d_i| >= T_obs_int EXACTLY."""
    m = len(nz_int)
    k_bits = m - 1
    n_half = 1 << k_bits
    first_val = int(nz_int[0])
    rest = [int(v) for v in nz_int[1:]]
    max_possible_sum = sum(nz_int)

    # Fast exact int64 vectorized path when guaranteed overflow-free (< 2^62)
    if max_possible_sum < (1 << 62):
        rest_arr = np.asarray(rest, dtype=np.int64)
        first_i64 = np.int64(first_val)
        t_i64 = np.int64(T_obs_int)
        chunk_size = min(n_half, 1 << 16)
        bit_positions = np.arange(k_bits, dtype=np.uint64)
        ge_count = 0
        for start in range(0, n_half, chunk_size):
            end = min(start + chunk_size, n_half)
            masks = np.arange(start, end, dtype=np.uint64)[:, None]
            bits = (masks >> bit_positions[None, :]) & np.uint64(1)
            signs = np.where(bits == 1, np.int64(1), np.int64(-1))
            totals = np.abs(first_i64 + signs @ rest_arr)
            ge_count += int(np.sum(totals >= t_i64))
        return ge_count

    # Arbitrary-precision exact Python integer Gray-code fallback (ZERO overflow, ZERO rounding)
    signs_list = [1] * k_bits
    cur_sum = first_val + sum(rest)
    ge_count = 1 if abs(cur_sum) >= T_obs_int else 0
    for step in range(1, n_half):
        bit = (step & -step).bit_length() - 1
        if signs_list[bit] == 1:
            signs_list[bit] = -1
            cur_sum -= 2 * rest[bit]
        else:
            signs_list[bit] = 1
            cur_sum += 2 * rest[bit]
        if abs(cur_sum) >= T_obs_int:
            ge_count += 1
    return ge_count


def exact_two_sided_sign_flip_test(
    diffs: Sequence[Any],
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
) -> Dict[str, Any]:
    """Compute exact 2^G two-sided |mean| paired sign-flip p-value with tau0 = 0, tau_tie = 0.

    - Converts every input to exact `Fraction` and scales by exact common denominator LCM
      into exact integers (ZERO dropping of near-zero terms, ZERO tolerance drift).
    - Enforces `m_max = exact_max_m` (default 22): if `m > exact_max_m`, fails closed with
      `status = "EXACT_ENUM_CAP_EXCEEDED"` (NEVER dropping families).
    """
    if not isinstance(exact_max_m, int) or exact_max_m < 1:
        raise ValueError("exact_max_m must be a positive integer.")

    raw_list = list(diffs)
    G = len(raw_list)
    if G == 0:
        return {
            "status": "NO_ESTIMAND",
            "G": 0,
            "m": 0,
            "exact_max_m": exact_max_m,
            "tau0": 0,
            "tau_tie": 0,
            "mean_obs": None,
            "T_obs": None,
            "p_value": None,
            "p_value_fraction": None,
            "p_min_possible": None,
            "method": "NONE",
        }

    fracs = [to_exact_fraction(x, name=f"diffs[{i}]") for i, x in enumerate(raw_list)]
    sum_obs_frac = sum(fracs, Fraction(0, 1))
    mean_obs_frac = sum_obs_frac / G
    T_obs_frac = abs(sum_obs_frac)

    lcm_den = 1
    for f in fracs:
        lcm_den = math.lcm(lcm_den, f.denominator)

    int_vals = [int(f.numerator * (lcm_den // f.denominator)) for f in fracs]
    T_obs_int = abs(sum(int_vals))
    # EXACT tau0 = 0: keep EVERY strictly non-zero integer term!
    nz_int = [abs(v) for v in int_vals if v != 0]
    m = len(nz_int)

    if m == 0:
        return {
            "status": "OK",
            "G": G,
            "m": 0,
            "exact_max_m": exact_max_m,
            "tau0": 0,
            "tau_tie": 0,
            "mean_obs": 0.0,
            "T_obs": 0.0,
            "p_value": 1.0,
            "p_value_fraction": "1/1",
            "p_min_possible": 1.0,
            "method": "EXACT_INTEGER_ENUMERATION",
        }

    n_half = 1 << (m - 1)
    p_min_frac = Fraction(1, n_half)

    if m == 1:
        return {
            "status": "OK",
            "G": G,
            "m": 1,
            "exact_max_m": exact_max_m,
            "tau0": 0,
            "tau_tie": 0,
            "mean_obs": float(mean_obs_frac),
            "T_obs": float(T_obs_frac),
            "p_value": 1.0,
            "p_value_fraction": "1/1",
            "p_min_possible": 1.0,
            "method": "EXACT_INTEGER_ENUMERATION",
        }

    if m > exact_max_m:
        return {
            "status": "EXACT_ENUM_CAP_EXCEEDED",
            "G": G,
            "m": m,
            "exact_max_m": exact_max_m,
            "tau0": 0,
            "tau_tie": 0,
            "mean_obs": float(mean_obs_frac),
            "T_obs": float(T_obs_frac),
            "p_value": None,
            "p_value_fraction": None,
            "p_min_possible": float(p_min_frac),
            "method": "CAP_EXCEEDED_FAIL_CLOSED",
        }

    ge_count = _count_extreme_sign_flips_exact_int(nz_int, T_obs_int)
    p_frac = Fraction(ge_count, n_half)

    return {
        "status": "OK",
        "G": G,
        "m": m,
        "exact_max_m": exact_max_m,
        "tau0": 0,
        "tau_tie": 0,
        "mean_obs": float(mean_obs_frac),
        "T_obs": float(T_obs_frac),
        "p_value": float(p_frac),
        "p_value_fraction": f"{p_frac.numerator}/{p_frac.denominator}",
        "p_min_possible": float(p_min_frac),
        "method": "EXACT_INTEGER_ENUMERATION",
    }


# ---------------------------------------------------------------------------
# Elementary Paired Comparison (Provable Box Extrema at d^L & d^H, Zero Heuristics)
# ---------------------------------------------------------------------------
def _serialize_family_intervals(fam_intervals: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip internal Fraction objects for clean canonical JSON serialization."""
    out: List[Dict[str, Any]] = []
    for f in fam_intervals:
        out.append(
            {
                "family_id": f["family_id"],
                "L_g": f["L_g"],
                "H_g": f["H_g"],
                "L_g_fraction": f"{f['L_g_frac'].numerator}/{f['L_g_frac'].denominator}",
                "H_g_fraction": f"{f['H_g_frac'].numerator}/{f['H_g_frac'].denominator}",
                "is_exact": f["is_exact"],
                "n_cells": f["n_cells"],
                "n_unknown_active_events": f["n_unknown_active_events"],
                "n_cancelled_shared_unknown_events": f["n_cancelled_shared_unknown_events"],
                "control_unidentifiable": f["control_unidentifiable"],
            }
        )
    return out


def evaluate_paired_comparison(
    family_records: Sequence[Dict[str, Any]],
    strategy_a: str,
    strategy_b: str,
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: float = 0.05,
    min_m: int = 6,
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
) -> Dict[str, Any]:
    """Evaluate elementary paired comparison `strategy_a > strategy_b` on full denominator G.

    Uses exact zero-tolerance (`tau0 = tau_tie = 0`) integer/Fraction sign-flip arithmetic
    and the provable box-extrema theorem:
      On any positive product box (`sum(L) > 0`), p(d) is coordinatewise monotone
      non-increasing on `prod [L_g, H_g]`, so the EXACT worst-case p-value is attained
      at `d^L` and the EXACT best-case p-value is attained at `d^H` (`p_best <= p_wc` ALWAYS).
    """
    G = len(family_records)
    alpha_frac = to_exact_fraction(alpha, name="alpha")
    if G == 0:
        return {
            "comparison": f"{strategy_a} > {strategy_b}",
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "timepoint": timepoint,
            "elementary_status": "NO_ESTIMAND",
            "control_identifiable": True,
            "unidentifiable_control_families": [],
            "G": 0,
            "m_wc": 0,
            "min_m_required": min_m,
            "exact_max_m": exact_max_m,
            "mean_L": None,
            "mean_H": None,
            "direction_ok": False,
            "p_wc": None,
            "p_wc_fraction": None,
            "p_best": None,
            "p_best_fraction": None,
            "alpha": float(alpha_frac),
            "all_exact": True,
            "bound_classification": "NONE",
            "joint_attainability_proven": True,
            "n_cancelled_shared_unknown_events": 0,
            "family_intervals": [],
        }

    iv_bundle = compute_family_paired_intervals(
        family_records=family_records,
        strategy_a=strategy_a,
        strategy_b=strategy_b,
        timepoint=timepoint,
    )
    fam_intervals = iv_bundle["family_intervals"]
    unident_fams = iv_bundle["unidentifiable_control_families"]

    # A1.3: If ANY enrolled family has UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE on either arm,
    # record CONTROL_UNIDENTIFIABLE preserving full G (NEVER falling back or scoring 0.0!).
    if unident_fams:
        return {
            "comparison": f"{strategy_a} > {strategy_b}",
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "timepoint": timepoint,
            "elementary_status": "CONTROL_UNIDENTIFIABLE",
            "control_identifiable": False,
            "unidentifiable_control_families": unident_fams,
            "G": G,
            "m_wc": 0,
            "min_m_required": min_m,
            "exact_max_m": exact_max_m,
            "mean_L": None,
            "mean_H": None,
            "direction_ok": False,
            "p_wc": None,
            "p_wc_fraction": None,
            "p_best": None,
            "p_best_fraction": None,
            "alpha": float(alpha_frac),
            "all_exact": False,
            "bound_classification": "CONTROL_UNIDENTIFIABLE",
            "joint_attainability_proven": False,
            "n_cancelled_shared_unknown_events": iv_bundle["n_cancelled_shared_unknown_events"],
            "family_intervals": _serialize_family_intervals(fam_intervals),
        }

    L_fracs = [f["L_g_frac"] for f in fam_intervals]
    H_fracs = [f["H_g_frac"] for f in fam_intervals]
    sum_L = sum(L_fracs, Fraction(0, 1))
    sum_H = sum(H_fracs, Fraction(0, 1))
    mean_L_frac = sum_L / G
    mean_H_frac = sum_H / G

    direction_ok = sum_L > 0
    # Exact zero-tolerance count of blocks guaranteed non-zero across the entire box
    m_wc = int(sum(1 for l_f, h_f in zip(L_fracs, H_fracs) if (l_f > 0 or h_f < 0)))
    all_exact = iv_bundle["all_exact"]

    cap_exceeded = False
    p_wc_frac: Optional[Fraction] = None
    p_best_frac: Optional[Fraction] = None

    if direction_ok:
        # Positive product box (sum(L) > 0):
        # EXACT worst-case p-value is provably at d^L; EXACT best-case is provably at d^H!
        res_L = exact_two_sided_sign_flip_test(L_fracs, exact_max_m=exact_max_m)
        res_H = (
            res_L
            if all_exact
            else exact_two_sided_sign_flip_test(H_fracs, exact_max_m=exact_max_m)
        )
        if res_L["status"] == "EXACT_ENUM_CAP_EXCEEDED" or res_H["status"] == "EXACT_ENUM_CAP_EXCEEDED":
            cap_exceeded = True
        else:
            p_wc_frac = Fraction(res_L["p_value_fraction"])
            p_best_frac = Fraction(res_H["p_value_fraction"])
            if all_exact:
                m_wc = int(res_L["m"])
    else:
        # sum(L) <= 0: either crosses sum(d)=0 (exact p=1.0 on interior) or fails direction everywhere
        p_wc_frac = Fraction(1, 1)
        if sum_H > 0:
            res_H = exact_two_sided_sign_flip_test(H_fracs, exact_max_m=exact_max_m)
            if res_H["status"] == "EXACT_ENUM_CAP_EXCEEDED":
                cap_exceeded = True
            else:
                p_best_frac = Fraction(res_H["p_value_fraction"])
        else:
            p_best_frac = Fraction(1, 1)

    if cap_exceeded:
        elem_status = "EXACT_ENUM_CAP_EXCEEDED"
    elif m_wc < min_m:
        elem_status = "UNTESTABLE_INSUFFICIENT_M"
    elif not direction_ok:
        elem_status = "FAIL_DIRECTION"
    elif p_wc_frac is not None and p_wc_frac <= alpha_frac:
        elem_status = "PASS"
    else:
        elem_status = "FAIL_ALPHA"

    return {
        "comparison": f"{strategy_a} > {strategy_b}",
        "strategy_a": strategy_a,
        "strategy_b": strategy_b,
        "timepoint": timepoint,
        "elementary_status": elem_status,
        "control_identifiable": True,
        "unidentifiable_control_families": [],
        "G": G,
        "m_wc": m_wc,
        "min_m_required": min_m,
        "exact_max_m": exact_max_m,
        "mean_L": float(mean_L_frac),
        "mean_H": float(mean_H_frac),
        "mean_L_fraction": f"{mean_L_frac.numerator}/{mean_L_frac.denominator}",
        "mean_H_fraction": f"{mean_H_frac.numerator}/{mean_H_frac.denominator}",
        "direction_ok": direction_ok,
        "p_wc": float(p_wc_frac) if p_wc_frac is not None else None,
        "p_wc_fraction": (
            f"{p_wc_frac.numerator}/{p_wc_frac.denominator}" if p_wc_frac is not None else None
        ),
        "p_best": float(p_best_frac) if p_best_frac is not None else None,
        "p_best_fraction": (
            f"{p_best_frac.numerator}/{p_best_frac.denominator}" if p_best_frac is not None else None
        ),
        "alpha": float(alpha_frac),
        "all_exact": all_exact,
        "bound_classification": iv_bundle["bound_classification"],
        "joint_attainability_proven": iv_bundle["joint_attainability_proven"],
        "n_cancelled_shared_unknown_events": iv_bundle["n_cancelled_shared_unknown_events"],
        "cross_family_shared_unknown_events": iv_bundle["cross_family_shared_unknown_events"],
        "family_intervals": _serialize_family_intervals(fam_intervals),
    }


# ---------------------------------------------------------------------------
# Strict Single-Chain 6-Step Sequential Gatekeeping (Exact §282 Gate IDs)
# ---------------------------------------------------------------------------
def run_single_chain_6step_gatekeeping(
    family_records: Sequence[Dict[str, Any]],
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: float = 0.05,
    min_m: int = 6,
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
    inference_validity_passed: bool = True,
) -> Dict[str, Any]:
    """Execute pre-locked single-chain 6-step sequential gatekeeping with exact §282 Gate IDs.

    Steps:
      Step 1 -> Gate 1            : Arm 3 > Arm 1
      Step 2 -> Gate 2            : Arm 3 > Arm 2                 (halts on CONTROL_UNIDENTIFIABLE)
      Step 3 -> Gate 3a           : Arm 1 > Arm 0
      Step 4 -> Gate 3b           : Arm 1 > Arm 1c                (halts on CONTROL_UNIDENTIFIABLE)
      Step 5 -> Gate 4a           : Arm 4 (K=1) > Arm 3           (additional-reading package gain ONLY)
      Step 6 -> Gate 4b (Single IUT):
                Arm 4 (K=1) > Arm 4_fixed (K=1) AND Arm 4 (K=1) > Arm 4_rand (K=1)
    """
    G = len(family_records)
    alpha_frac = to_exact_fraction(alpha, name="alpha")
    if G == 0:
        return {
            "status": "NO_ESTIMAND",
            "inference_validity_passed": bool(inference_validity_passed),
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
        (1, "Gate 1", "Arm 3", "Arm 1"),
        (2, "Gate 2", "Arm 3", "Arm 2"),
        (3, "Gate 3a", "Arm 1", "Arm 0"),
        (4, "Gate 3b", "Arm 1", "Arm 1c"),
        (5, "Gate 4a", "Arm 4 (K=1)", "Arm 3"),
    ]

    steps_out: List[Dict[str, Any]] = []
    chain_active = bool(inference_validity_passed)

    for step_num, gate_id, arm_a, arm_b in single_steps:
        comp = evaluate_paired_comparison(
            family_records=family_records,
            strategy_a=arm_a,
            strategy_b=arm_b,
            timepoint=timepoint,
            alpha=alpha,
            min_m=min_m,
            exact_max_m=exact_max_m,
        )
        raw_pass = comp["elementary_status"] == "PASS"
        if not inference_validity_passed:
            conf_status = "DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY"
        elif not chain_active:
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

    comp_fixed = evaluate_paired_comparison(
        family_records=family_records,
        strategy_a="Arm 4 (K=1)",
        strategy_b="Arm 4_fixed (K=1)",
        timepoint=timepoint,
        alpha=alpha,
        min_m=min_m,
        exact_max_m=exact_max_m,
    )
    comp_rand = evaluate_paired_comparison(
        family_records=family_records,
        strategy_a="Arm 4 (K=1)",
        strategy_b="Arm 4_rand (K=1)",
        timepoint=timepoint,
        alpha=alpha,
        min_m=min_m,
        exact_max_m=exact_max_m,
    )

    m_fixed = int(comp_fixed["m_wc"])
    m_rand = int(comp_rand["m_wc"])
    both_dir_ok = bool(comp_fixed["direction_ok"] and comp_rand["direction_ok"])
    both_m_ok = (m_fixed >= min_m) and (m_rand >= min_m)
    any_cap = (
        comp_fixed["elementary_status"] == "EXACT_ENUM_CAP_EXCEEDED"
        or comp_rand["elementary_status"] == "EXACT_ENUM_CAP_EXCEEDED"
    )
    any_unident = (
        comp_fixed["elementary_status"] == "CONTROL_UNIDENTIFIABLE"
        or comp_rand["elementary_status"] == "CONTROL_UNIDENTIFIABLE"
    )

    if comp_fixed["p_wc_fraction"] is not None and comp_rand["p_wc_fraction"] is not None:
        pf_frac = Fraction(comp_fixed["p_wc_fraction"])
        pr_frac = Fraction(comp_rand["p_wc_fraction"])
        p_iut_frac: Optional[Fraction] = max(pf_frac, pr_frac)
        p_iut: Optional[float] = float(p_iut_frac)
    else:
        p_iut_frac = None
        p_iut = None

    raw_iut_pass = (
        (not any_cap)
        and (not any_unident)
        and both_dir_ok
        and both_m_ok
        and (p_iut_frac is not None and p_iut_frac <= alpha_frac)
        and comp_fixed["elementary_status"] == "PASS"
        and comp_rand["elementary_status"] == "PASS"
    )

    if not inference_validity_passed:
        step6_status = "DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY"
    elif not chain_active:
        step6_status = "HALTED_BY_PRIOR_GATE"
    elif raw_iut_pass:
        step6_status = "PASS"
    elif any_unident:
        step6_status = "CONTROL_UNIDENTIFIABLE"
        chain_active = False
    elif any_cap:
        step6_status = "EXACT_ENUM_CAP_EXCEEDED"
        chain_active = False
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
            "p_iut_fraction": (
                f"{p_iut_frac.numerator}/{p_iut_frac.denominator}" if p_iut_frac is not None else None
            ),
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
        "status": "EVALUATED" if inference_validity_passed else "DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY",
        "inference_validity_passed": bool(inference_validity_passed),
        "timepoint": timepoint,
        "G": G,
        "alpha": float(alpha_frac),
        "min_m": min_m,
        "exact_max_m": exact_max_m,
        "steps": steps_out,
        "claims": claims,
    }


# ---------------------------------------------------------------------------
# Proven-Uninformative Null-Regime Family-Level FPR Clopper-Pearson CI
# ---------------------------------------------------------------------------
def compute_null_regime_fpr_ci(
    null_family_fp_flags: Dict[str, bool],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute exact two-sided Clopper-Pearson (1-alpha) CI for proven-uninformative null FPR.

    Explicitly discloses i.i.d. Bernoulli family assumption and NEVER claims FPR is
    'controlled' at small finite n (e.g., 0/11 -> 28.49% upper bound; 0/22 -> 15.44%).
    """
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
            "assumes_iid_bernoulli_families": True,
            "fpr_control_claimed": False,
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
        "assumes_iid_bernoulli_families": True,
        "fpr_control_claimed": False,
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
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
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
                exact_max_m=exact_max_m,
            )
            rows.append(
                {
                    "excluded_family_id": str(excluded["family_id"]),
                    "G_lofo": res["G"],
                    "m_wc": res["m_wc"],
                    "mean_L": res["mean_L"],
                    "mean_H": res["mean_H"],
                    "p_wc": res["p_wc"],
                    "p_best": res["p_best"],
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
    """Evaluate frozen candidate's coarse Debye curve on sealed `q_hold` (STRICTLY NON-SELECTING)."""
    qw = np.asarray(q_work_grid, dtype=np.float64)
    Iw = np.asarray(I_work, dtype=np.float64)
    sw = np.asarray(sigma_work, dtype=np.float64)
    qh = np.asarray(q_hold_grid, dtype=np.float64)
    Ih = np.asarray(I_hold_obs, dtype=np.float64)
    sh = np.asarray(sigma_hold, dtype=np.float64)

    m_work, _ = compute_inference_coarse_debye(selected_atoms, qw)
    m_hold, _ = compute_inference_coarse_debye(selected_atoms, qh)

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
# A1.1 External Pre-Locked Roster Validation & Evaluator Lock Digest
# ---------------------------------------------------------------------------
def compute_evaluator_lock_sha256(enrolled_roster: Dict[str, Any]) -> str:
    """Compute canonical cryptographic digest binding evaluator rules + external roster."""
    roster_copy = copy.deepcopy(enrolled_roster)
    roster_copy.pop("expected_evaluator_lock_sha256", None)
    lock_payload = {
        "locked_eval_schema_version": LOCKED_EVAL_SCHEMA_VERSION,
        "primary_timepoint": PRIMARY_TIMEPOINT,
        "utility_fixed_point_scale": UTILITY_FIXED_POINT_SCALE,
        "exact_sign_flip_max_m": EXACT_SIGN_FLIP_MAX_M,
        "enrolled_roster": roster_copy,
    }
    return sha256_canonical(lock_payload)


def validate_enrolled_roster(enrolled_roster: Any) -> Dict[str, Any]:
    """Strictly validate external pre-locked `enrolled_roster` contract (A1.1)."""
    if not isinstance(enrolled_roster, dict):
        raise ValueError("enrolled_roster must be a dict.")
    if enrolled_roster.get("schema_version") != ENROLLED_ROSTER_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported enrolled_roster schema_version: {enrolled_roster.get('schema_version')!r}"
        )
    if enrolled_roster.get("primary_timepoint", PRIMARY_TIMEPOINT) != PRIMARY_TIMEPOINT:
        raise ValueError(f"enrolled_roster primary_timepoint must be {PRIMARY_TIMEPOINT!r}.")

    req_keys = enrolled_roster.get("required_budget_keys")
    if (
        not isinstance(req_keys, list)
        or len(req_keys) != len(ALL_12_BUDGET_KEYS)
        or set(req_keys) != set(ALL_12_BUDGET_KEYS)
    ):
        raise ValueError("enrolled_roster.required_budget_keys must contain all 12 exact budget keys.")

    non_null_fams = enrolled_roster.get("non_null_families")
    null_targets = enrolled_roster.get("null_regime_targets")
    if not isinstance(non_null_fams, list) or not isinstance(null_targets, list):
        raise ValueError("enrolled_roster must contain list fields 'non_null_families' and 'null_regime_targets'.")

    seen_non_null_fams: Set[str] = set()
    seen_target_ids: Set[str] = set()
    seen_cells: Set[Tuple[str, str, int]] = set()
    expected_non_null: Dict[str, Dict[str, Any]] = {}
    expected_null: Dict[str, Dict[str, Any]] = {}

    for fam in non_null_fams:
        fid = str(fam["family_id"])
        if fid in seen_non_null_fams:
            raise ValueError(f"Duplicate non-null family_id in enrolled_roster: {fid!r}")
        seen_non_null_fams.add(fid)
        cells = fam.get("cells")
        if not isinstance(cells, list) or len(cells) == 0:
            raise ValueError(f"Enrolled family {fid!r} must have a non-empty list of cells.")
        w_sum = Fraction(0, 1)
        for cell in cells:
            tid = str(cell["anon_target_id"])
            sid = str(cell["scenario_id"])
            rid = int(cell["rep_id"])
            if tid in seen_target_ids:
                raise ValueError(f"Duplicate anon_target_id in enrolled_roster: {tid!r}")
            seen_target_ids.add(tid)
            ckey = (fid, sid, rid)
            if ckey in seen_cells:
                raise ValueError(f"Duplicate cell (family, scenario, rep) in enrolled_roster: {ckey!r}")
            seen_cells.add(ckey)
            w_frac = to_exact_fraction(cell["weight"], name=f"roster weight {tid}")
            if w_frac < 0:
                raise ValueError(f"Negative roster weight for {tid!r}: {w_frac}")
            w_sum += w_frac
            for hfield in (
                "expected_blind_pool_sha256",
                "expected_working_obs_sha256",
                "expected_potential_response_table_sha256",
            ):
                hv = cell.get(hfield)
                if not isinstance(hv, str) or len(hv) != 64:
                    raise ValueError(f"Missing/invalid 64-hex {hfield} for enrolled target {tid!r}.")
            expected_non_null[tid] = {
                "family_id": fid,
                "scenario_id": sid,
                "rep_id": rid,
                "weight_frac": w_frac,
                "weight": float(w_frac),
                "expected_blind_pool_sha256": str(cell["expected_blind_pool_sha256"]),
                "expected_working_obs_sha256": str(cell["expected_working_obs_sha256"]),
                "expected_potential_response_table_sha256": str(
                    cell["expected_potential_response_table_sha256"]
                ),
            }
        if abs(float(w_sum) - 1.0) > 1e-9:
            raise ValueError(
                f"Enrolled family {fid!r} weights must sum to 1.0; got {float(w_sum)}."
            )

    for nrec in null_targets:
        tid = str(nrec["anon_target_id"])
        fid = str(nrec["family_id"])
        sid = str(nrec["scenario_id"])
        rid = int(nrec["rep_id"])
        if tid in seen_target_ids:
            raise ValueError(f"Duplicate anon_target_id in enrolled_roster (null): {tid!r}")
        seen_target_ids.add(tid)
        if fid in seen_non_null_fams:
            raise ValueError(f"Null target family_id {fid!r} collides with non-null family_id.")
        ckey = (fid, sid, rid)
        if ckey in seen_cells:
            raise ValueError(f"Duplicate null cell (family, scenario, rep) in enrolled_roster: {ckey!r}")
        seen_cells.add(ckey)
        for hfield in (
            "expected_blind_pool_sha256",
            "expected_working_obs_sha256",
            "expected_potential_response_table_sha256",
        ):
            hv = nrec.get(hfield)
            if not isinstance(hv, str) or len(hv) != 64:
                raise ValueError(f"Missing/invalid 64-hex {hfield} for null target {tid!r}.")
        expected_null[tid] = {
            "family_id": fid,
            "scenario_id": sid,
            "rep_id": rid,
            "null_regime_classification": str(
                nrec.get("null_regime_classification", "PROVEN_UNINFORMATIVE_NULL")
            ),
            "null_regime_type": nrec.get("null_regime_type"),
            "expected_blind_pool_sha256": str(nrec["expected_blind_pool_sha256"]),
            "expected_working_obs_sha256": str(nrec["expected_working_obs_sha256"]),
            "expected_potential_response_table_sha256": str(
                nrec["expected_potential_response_table_sha256"]
            ),
        }

    return {
        "non_null_by_target": expected_non_null,
        "null_by_target": expected_null,
        "all_target_ids": seen_target_ids,
        "non_null_family_ids": sorted(seen_non_null_fams),
    }


# ---------------------------------------------------------------------------
# End-to-End Post-Freeze Evaluator Joining Roster + Frozen Decisions + Sealed Bundles
# ---------------------------------------------------------------------------
def evaluate_frozen_study(
    enrolled_roster: Dict[str, Any],
    solver_decisions: Dict[str, Any],
    sealed_bundles: Sequence[Dict[str, Any]],
    working_obs_by_target: Dict[str, Dict[str, Any]],
    pool_candidates_by_target: Dict[str, Sequence[Dict[str, Any]]],
    runtime_fault_records: Optional[Dict[str, Dict[str, Any]]] = None,
    proxy_audit_log: Optional[Dict[str, Any]] = None,
    expected_solver_decisions_sha256: Optional[str] = None,
    expected_evaluator_lock_sha256: Optional[str] = None,
    alpha: Optional[float] = None,
    min_m: Optional[int] = None,
    exact_max_m: Optional[int] = None,
    inference_validity_passed: bool = True,
) -> Dict[str, Any]:
    """Post-freeze locked evaluator enforcing A1.1, A1.2, A1.3, A1.7, and A1.8."""
    parsed_roster = validate_enrolled_roster(enrolled_roster)
    eff_alpha = float(alpha if alpha is not None else enrolled_roster.get("alpha", 0.05))
    eff_min_m = int(min_m if min_m is not None else enrolled_roster.get("min_m", 6))
    eff_max_m = int(
        exact_max_m
        if exact_max_m is not None
        else enrolled_roster.get("exact_max_m", EXACT_SIGN_FLIP_MAX_M)
    )

    # 1. Recompute & cross-verify evaluator_lock_sha256 (NEVER trust claimed digest!)
    recomputed_eval_lock_sha = compute_evaluator_lock_sha256(enrolled_roster)
    roster_claimed_lock = enrolled_roster.get("expected_evaluator_lock_sha256")
    if roster_claimed_lock is not None and str(roster_claimed_lock) != recomputed_eval_lock_sha:
        raise ValueError(
            f"Evaluator lock hash mismatch vs roster claim: "
            f"recomputed={recomputed_eval_lock_sha} != claimed={roster_claimed_lock}"
        )
    if (
        expected_evaluator_lock_sha256 is not None
        and str(expected_evaluator_lock_sha256) != recomputed_eval_lock_sha
    ):
        raise ValueError(
            f"Evaluator lock hash mismatch vs expected lock: "
            f"recomputed={recomputed_eval_lock_sha} != expected={expected_evaluator_lock_sha256}"
        )

    # 2. Recompute & cross-verify solver_decisions_deterministic_payload_sha256
    if not isinstance(solver_decisions, dict) or "deterministic_payload" not in solver_decisions:
        raise ValueError("solver_decisions must contain 'deterministic_payload'.")
    det_payload = solver_decisions["deterministic_payload"]
    recomputed_solver_sha = sha256_canonical(det_payload)
    claimed_solver_sha = (solver_decisions.get("operational_metadata") or {}).get(
        "deterministic_payload_sha256"
    )
    if claimed_solver_sha is not None and str(claimed_solver_sha) != recomputed_solver_sha:
        raise ValueError(
            f"solver_decisions deterministic_payload_sha256 mismatch: "
            f"recomputed={recomputed_solver_sha} != claimed={claimed_solver_sha}"
        )
    if (
        expected_solver_decisions_sha256 is not None
        and str(expected_solver_decisions_sha256) != recomputed_solver_sha
    ):
        raise ValueError(
            f"solver_decisions hash mismatch vs expected freeze digest: "
            f"recomputed={recomputed_solver_sha} != expected={expected_solver_decisions_sha256}"
        )

    # 3. Index & reject duplicate or unexpected targets in sealed_bundles and solver_decisions
    all_enrolled_ids: Set[str] = parsed_roster["all_target_ids"]
    bundles_by_id: Dict[str, Dict[str, Any]] = {}
    for b in sealed_bundles:
        tid = str(b["anon_target_id"])
        if tid in bundles_by_id:
            raise ValueError(f"Duplicate sealed_oracle_bundle for target {tid!r}.")
        if tid not in all_enrolled_ids:
            raise ValueError(f"Extra unexpected target in sealed_bundles not in enrolled_roster: {tid!r}")
        bundles_by_id[tid] = b

    missing_bundles = sorted(all_enrolled_ids - set(bundles_by_id.keys()))
    if missing_bundles:
        raise ValueError(f"Missing sealed_oracle_bundle(s) for enrolled targets: {missing_bundles}")

    targets_by_id: Dict[str, Dict[str, Any]] = {}
    for t in det_payload["targets"]:
        tid = str(t["anon_target_id"])
        if tid in targets_by_id:
            raise ValueError(f"Duplicate target in solver_decisions: {tid!r}")
        if tid not in all_enrolled_ids:
            raise ValueError(f"Extra unexpected target in solver_decisions not in enrolled_roster: {tid!r}")
        targets_by_id[tid] = t

    faults = dict(runtime_fault_records) if runtime_fault_records is not None else {}
    for ftid in faults:
        if ftid not in all_enrolled_ids:
            raise ValueError(f"runtime_fault_records contains unknown target {ftid!r}.")
        ftype = str(faults[ftid].get("fault_type", ""))
        if ftype not in VALID_RUNTIME_FAULT_TYPES:
            raise ValueError(f"Invalid runtime fault_type for {ftid!r}: {ftype!r}")

    missing_solver_targets = sorted(all_enrolled_ids - set(targets_by_id.keys()))
    unexplained_missing = [tid for tid in missing_solver_targets if tid not in faults]
    if unexplained_missing:
        raise ValueError(
            f"Missing solver_decisions for enrolled target(s) without pre-locked runtime fault record: "
            f"{unexplained_missing}"
        )

    # 4. Cross-verify all cryptographic digests for EVERY enrolled target (recomputed from canonical JSON!)
    verified_digests_by_target: Dict[str, Dict[str, str]] = {}
    for tid in sorted(all_enrolled_ids):
        roster_meta = (
            parsed_roster["non_null_by_target"][tid]
            if tid in parsed_roster["non_null_by_target"]
            else parsed_roster["null_by_target"][tid]
        )
        bundle = bundles_by_id[tid]

        # Check family/scenario/rep alignment between roster and sealed bundle
        if (
            str(bundle["family_id"]) != roster_meta["family_id"]
            or str(bundle["scenario_id"]) != roster_meta["scenario_id"]
            or int(bundle["rep_id"]) != roster_meta["rep_id"]
        ):
            raise ValueError(f"Roster vs sealed_bundle metadata mismatch for target {tid!r}.")

        if tid not in working_obs_by_target:
            raise ValueError(f"Missing public working_obs payload for cryptographic verification of {tid!r}.")
        if tid not in pool_candidates_by_target:
            raise ValueError(f"Missing blind pool payload for cryptographic verification of {tid!r}.")

        wobs = working_obs_by_target[tid]
        validate_working_obs_strict(wobs)
        recomp_wobs_sha = sha256_canonical(wobs)
        if recomp_wobs_sha != roster_meta["expected_working_obs_sha256"]:
            raise ValueError(
                f"working_obs_sha256 mismatch vs roster for {tid!r}: "
                f"{recomp_wobs_sha} != {roster_meta['expected_working_obs_sha256']}"
            )
        if recomp_wobs_sha != str(bundle["working_obs_sha256"]):
            raise ValueError(
                f"working_obs_sha256 mismatch vs sealed bundle for {tid!r}: "
                f"{recomp_wobs_sha} != {bundle['working_obs_sha256']}"
            )

        recomp_pool_sha = compute_blind_pool_sha256(pool_candidates_by_target[tid])
        if recomp_pool_sha != roster_meta["expected_blind_pool_sha256"]:
            raise ValueError(
                f"blind_pool_sha256 mismatch vs roster for {tid!r}: "
                f"{recomp_pool_sha} != {roster_meta['expected_blind_pool_sha256']}"
            )
        if bundle.get("blind_pool_sha256") is not None and recomp_pool_sha != str(bundle["blind_pool_sha256"]):
            raise ValueError(
                f"blind_pool_sha256 mismatch vs sealed bundle for {tid!r}: "
                f"{recomp_pool_sha} != {bundle['blind_pool_sha256']}"
            )

        recomp_prt_sha = sha256_canonical(bundle["potential_response_table"])
        if recomp_prt_sha != roster_meta["expected_potential_response_table_sha256"]:
            raise ValueError(
                f"potential_response_table_sha256 mismatch vs roster for {tid!r}: "
                f"{recomp_prt_sha} != {roster_meta['expected_potential_response_table_sha256']}"
            )
        if (
            bundle.get("potential_response_table_sha256") is not None
            and recomp_prt_sha != str(bundle["potential_response_table_sha256"])
        ):
            raise ValueError(
                f"potential_response_table_sha256 mismatch vs sealed bundle claim for {tid!r}."
            )

        if tid in targets_by_id:
            t_dec = targets_by_id[tid]
            if str(t_dec.get("working_obs_sha256")) != recomp_wobs_sha:
                raise ValueError(f"solver_decisions working_obs_sha256 mismatch for {tid!r}.")
            if str(t_dec.get("blind_pool_sha256")) != recomp_pool_sha:
                raise ValueError(f"solver_decisions blind_pool_sha256 mismatch for {tid!r}.")

            bmap = t_dec.get("budget_results")
            if not isinstance(bmap, dict) or set(bmap.keys()) != set(ALL_12_BUDGET_KEYS):
                raise ValueError(
                    f"solver_decisions missing or extra budget keys for {tid!r}: "
                    f"{sorted(bmap.keys()) if isinstance(bmap, dict) else type(bmap).__name__}"
                )

            # Audit every query transcript against sealed potential_response_table (+ proxy audit log)
            prt = bundle["potential_response_table"]
            for bkey in ALL_12_BUDGET_KEYS:
                bres = bmap[bkey]
                transcript = bres.get("query_transcript", [])
                budget_k = int(bres.get("budget_K", 0))
                if len(transcript) > budget_k:
                    raise ValueError(
                        f"Transcript length {len(transcript)} exceeds budget_K={budget_k} for {tid}:{bkey}."
                    )
                seen_qks: Set[str] = set()
                for step in transcript:
                    qk = str(step["query_key"])
                    if qk in seen_qks:
                        raise ValueError(f"Duplicate queried key {qk!r} in transcript for {tid}:{bkey}.")
                    seen_qks.add(qk)
                    if qk not in prt:
                        raise ValueError(f"Unknown queried key {qk!r} in transcript for {tid}:{bkey}.")
                    if step["response"] != prt[qk]:
                        raise ValueError(
                            f"Transcript response tampering detected for {tid}:{bkey}:{qk}."
                        )
                if proxy_audit_log is not None and budget_k > 0:
                    sess_key = f"{tid}::{bkey}::K={budget_k}"
                    srv_transcripts = proxy_audit_log.get("session_transcripts", {})
                    if sess_key not in srv_transcripts:
                        raise ValueError(
                            f"Missing trusted proxy audit session {sess_key!r} in proxy_audit_log."
                        )
                    if srv_transcripts[sess_key] != transcript:
                        raise ValueError(
                            f"Solver transcript disagrees with trusted proxy audit log for {sess_key!r}."
                        )

        verified_digests_by_target[tid] = {
            "working_obs_sha256": recomp_wobs_sha,
            "blind_pool_sha256": recomp_pool_sha,
            "potential_response_table_sha256": recomp_prt_sha,
        }

    # 5. Assemble family records (FULL planned denominator G, ZERO missing-key -> 0.0 fabrication!)
    non_null_by_family: Dict[str, List[Dict[str, Any]]] = {
        fid: [] for fid in parsed_roster["non_null_family_ids"]
    }
    proven_null_family_fp: Dict[str, bool] = {}
    hard_alias_family_abstained: Dict[str, bool] = {}
    q_hold_diagnostics: List[Dict[str, Any]] = []

    post_reselect_present_flags: List[bool] = []

    for tid, rmeta in sorted(parsed_roster["non_null_by_target"].items()):
        fid = rmeta["family_id"]
        sid = rmeta["scenario_id"]
        rid = rmeta["rep_id"]
        bundle = bundles_by_id[tid]
        gt_eval = bundle["ground_truth_eval"]

        if PRIMARY_TIMEPOINT not in gt_eval or "raw_before_localrel" not in gt_eval:
            raise ValueError(
                f"Sealed bundle for {tid!r} missing required utility tables "
                f"({PRIMARY_TIMEPOINT!r}, 'raw_before_localrel')."
            )

        post_map = gt_eval.get("post_localrel_reselect")
        has_post = isinstance(post_map, dict) and len(post_map) > 0
        post_reselect_present_flags.append(has_post)

        cell_utils: Dict[str, Dict[str, Dict[str, Any]]] = {
            PRIMARY_TIMEPOINT: {},
            "raw_before_localrel": {},
        }
        if has_post:
            cell_utils["post_localrel_reselect"] = {}

        if tid not in targets_by_id:
            # Explicit pre-locked runtime fault record -> preserve full G with explicit UNKNOWN/UNDELIVERED
            fault_type = str(faults[tid]["fault_type"])
            fault_status = (
                "UNKNOWN_UNMEASURED"
                if fault_type == "EVALUATOR_OR_RUNTIME_UNKNOWN"
                else "PROVABLY_UNDELIVERED"
            )
            for bkey in ALL_12_BUDGET_KEYS:
                for tp in (PRIMARY_TIMEPOINT, "raw_before_localrel"):
                    cell_utils[tp][bkey] = {
                        "status": fault_status,
                        "pr_dockq": None,
                        "event_key": (tid, sid, rid, f"FAULT::{bkey}", tp, f"FAULT_EVENT::{bkey}"),
                    }
                if has_post:
                    cell_utils["post_localrel_reselect"][bkey] = {
                        "status": fault_status,
                        "pr_dockq": None,
                        "event_key": (
                            tid,
                            sid,
                            rid,
                            f"FAULT::{bkey}",
                            "post_localrel_reselect",
                            f"FAULT_EVENT::{bkey}",
                        ),
                    }
        else:
            t_dec = targets_by_id[tid]
            for bkey in ALL_12_BUDGET_KEYS:
                bres = t_dec["budget_results"][bkey]
                ctrl_status = str(bres.get("control_status", "NOT_APPLICABLE"))

                if ctrl_status == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE":
                    # A1.3: NEVER score unidentifiable control as 0.0 delivery failure!
                    for tp in (PRIMARY_TIMEPOINT, "raw_before_localrel"):
                        cell_utils[tp][bkey] = {
                            "status": "CONTROL_UNIDENTIFIABLE",
                            "control_status": "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE",
                            "pr_dockq": None,
                            "event_key": (tid, sid, rid, "CONTROL_UNIDENTIFIABLE", tp, f"CTRL::{bkey}"),
                        }
                    if has_post:
                        cell_utils["post_localrel_reselect"][bkey] = {
                            "status": "CONTROL_UNIDENTIFIABLE",
                            "control_status": "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE",
                            "pr_dockq": None,
                            "event_key": (
                                tid,
                                sid,
                                rid,
                                "CONTROL_UNIDENTIFIABLE",
                                "post_localrel_reselect",
                                f"CTRL::{bkey}",
                            ),
                        }
                    continue

                sel_cid = bres.get("selected_candidate_id")
                if sel_cid is None:
                    if str(bres.get("delivery_status", "")) == "PROVABLY_UNDELIVERED":
                        for tp in (PRIMARY_TIMEPOINT, "raw_before_localrel"):
                            cell_utils[tp][bkey] = {
                                "status": "PROVABLY_UNDELIVERED",
                                "pr_dockq": None,
                                "event_key": (tid, sid, rid, "NONE_UNDELIVERED", tp, f"UNDELIV::{bkey}"),
                            }
                        if has_post:
                            cell_utils["post_localrel_reselect"][bkey] = {
                                "status": "PROVABLY_UNDELIVERED",
                                "pr_dockq": None,
                                "event_key": (
                                    tid,
                                    sid,
                                    rid,
                                    "NONE_UNDELIVERED",
                                    "post_localrel_reselect",
                                    f"UNDELIV::{bkey}",
                                ),
                            }
                        continue
                    raise ValueError(
                        f"Budget {bkey!r} on target {tid!r} has selected_candidate_id=None "
                        f"without UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE or explicit PROVABLY_UNDELIVERED."
                    )

                sel_cid_str = str(sel_cid)
                for tp in (PRIMARY_TIMEPOINT, "raw_before_localrel"):
                    tp_table = gt_eval[tp]
                    # A1.2: Missing slot key MUST raise ValueError (NEVER silently 0.0!)
                    if sel_cid_str not in tp_table:
                        raise ValueError(
                            f"Missing utility slot key {sel_cid_str!r} in ground_truth_eval[{tp!r}] "
                            f"for target {tid!r} budget {bkey!r} (refusing silent 0.0 fabrication)."
                        )
                    raw_u = dict(tp_table[sel_cid_str])
                    ev_id = str(raw_u.get("delivery_event_id", f"FIXED_SLOT::{tp}::{sel_cid_str}"))
                    raw_u["event_key"] = (tid, sid, rid, sel_cid_str, tp, ev_id)
                    raw_u["control_status"] = ctrl_status
                    cell_utils[tp][bkey] = raw_u

                if has_post:
                    if bkey not in post_map:
                        raise ValueError(
                            f"Partial post_localrel_reselect missing budget key {bkey!r} for {tid!r} "
                            f"(refusing silent fixed-slot copy)."
                        )
                    post_u = dict(post_map[bkey])
                    post_cid = str(post_u.get("selected_candidate_id", f"POST::{bkey}"))
                    ev_id = str(post_u.get("delivery_event_id", f"POST_RESELECT::{bkey}::{post_cid}"))
                    post_u["event_key"] = (tid, sid, rid, post_cid, "post_localrel_reselect", ev_id)
                    post_u["control_status"] = ctrl_status
                    cell_utils["post_localrel_reselect"][bkey] = post_u

            # Strictly non-selecting q_hold diagnostic on Arm 3 Top-1
            arm3_sel = t_dec["budget_results"]["Arm 3"].get("selected_candidate_id")
            if arm3_sel is not None:
                cand_map = {str(c["candidate_id"]): c for c in pool_candidates_by_target[tid]}
                if str(arm3_sel) in cand_map:
                    wobs = working_obs_by_target[tid]
                    diag = evaluate_q_hold_diagnostic_non_selecting(
                        selected_atoms=cand_map[str(arm3_sel)]["atoms"],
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
                    diag["selected_candidate_id"] = str(arm3_sel)
                    q_hold_diagnostics.append(diag)

        non_null_by_family[fid].append(
            {
                "anon_target_id": tid,
                "scenario_id": sid,
                "rep_id": rid,
                "weight": rmeta["weight_frac"],
                "utilities": cell_utils,
            }
        )

    # Reject partial post_localrel_reselect across targets (must be ALL or NONE -> NOT_COMPUTED)
    if any(post_reselect_present_flags) and not all(post_reselect_present_flags):
        raise ValueError(
            "Inconsistent post_localrel_reselect availability across targets (refusing partial copy)."
        )
    post_reselect_available = len(post_reselect_present_flags) > 0 and all(post_reselect_present_flags)

    # Evaluate null-regime targets (separating PROVEN_UNINFORMATIVE_NULL vs HARD_ALIAS_STRESS!)
    for tid, nmeta in sorted(parsed_roster["null_by_target"].items()):
        fid = nmeta["family_id"]
        ncls = nmeta["null_regime_classification"]
        if tid in targets_by_id:
            arm3_saxs_applied = bool(targets_by_id[tid]["budget_results"]["Arm 3"]["saxs_applied"])
        else:
            # Conservative: unmeasured null fault counts as false positive / non-abstention
            arm3_saxs_applied = True

        if ncls == "HARD_ALIAS_STRESS":
            prev = hard_alias_family_abstained.get(fid, True)
            hard_alias_family_abstained[fid] = bool(prev and (not arm3_saxs_applied))
        else:
            proven_null_family_fp[fid] = bool(proven_null_family_fp.get(fid, False) or arm3_saxs_applied)

    family_records = [
        {"family_id": fid, "cells": non_null_by_family[fid]}
        for fid in parsed_roster["non_null_family_ids"]
    ]

    primary_gatekeeping = run_single_chain_6step_gatekeeping(
        family_records=family_records,
        timepoint=PRIMARY_TIMEPOINT,
        alpha=eff_alpha,
        min_m=eff_min_m,
        exact_max_m=eff_max_m,
        inference_validity_passed=inference_validity_passed,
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

    # A1.2: NEVER copy fixed-slot into post_localrel_reselect!
    if post_reselect_available:
        post_reselect_report: Dict[str, Any] = {
            "status": "EVALUATED",
            "comparisons": {
                f"{a} > {b}": evaluate_paired_comparison(
                    family_records,
                    a,
                    b,
                    timepoint="post_localrel_reselect",
                    alpha=eff_alpha,
                    min_m=eff_min_m,
                    exact_max_m=eff_max_m,
                )
                for a, b in primary_elementary_pairs
            },
        }
    else:
        post_reselect_report = {
            "status": "NOT_COMPUTED",
            "reason": "POST_LOCALREL_RESELECTION_NOT_PROVIDED",
            "comparisons": None,
        }

    secondary_decompositions: Dict[str, Any] = {
        "descriptive_only": True,
        "hpolish_used": False,
        "raw_before_localrel": {
            f"{a} > {b}": evaluate_paired_comparison(
                family_records,
                a,
                b,
                timepoint="raw_before_localrel",
                alpha=eff_alpha,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            )
            for a, b in primary_elementary_pairs
        },
        "post_localrel_reselect": post_reselect_report,
        "arm0p_descriptive": evaluate_paired_comparison(
            family_records,
            "Arm 0p",
            "Arm 0",
            timepoint=PRIMARY_TIMEPOINT,
            alpha=eff_alpha,
            min_m=eff_min_m,
            exact_max_m=eff_max_m,
        ),
        "secondary_k2_budgets": {
            "Arm 4 (K=2) > Arm 3": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 3",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=eff_alpha,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            ),
            "Arm 4 (K=2) > Arm 4_fixed (K=2)": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 4_fixed (K=2)",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=eff_alpha,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            ),
            "Arm 4 (K=2) > Arm 4_rand (K=2)": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 4_rand (K=2)",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=eff_alpha,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            ),
        },
    }

    lofo = compute_lofo_sensitivity(
        family_records=family_records,
        comparisons=primary_elementary_pairs,
        timepoint=PRIMARY_TIMEPOINT,
        alpha=eff_alpha,
        min_m=eff_min_m,
        exact_max_m=eff_max_m,
    )

    null_fpr = compute_null_regime_fpr_ci(proven_null_family_fp, alpha=eff_alpha)
    hard_alias_summary: Dict[str, Any] = {
        "equal_rg_is_uninformative": False,
        "n_hard_alias_families": len(hard_alias_family_abstained),
        "n_abstained_families": sum(1 for v in hard_alias_family_abstained.values() if v),
        "per_family_abstained": {
            fid: bool(flag) for fid, flag in sorted(hard_alias_family_abstained.items())
        },
    }

    return {
        "schema_version": LOCKED_EVAL_SCHEMA_VERSION,
        "epistemic_label": "Real-Geometry Reference-Derived Semi-Synthetic Forward-Model Stress Benchmark",
        "primary_timepoint": PRIMARY_TIMEPOINT,
        "hpolish_used": False,
        "cryptographic_bindings": {
            "recomputed_from_canonical_json": True,
            "evaluator_lock_sha256": recomputed_eval_lock_sha,
            "solver_decisions_deterministic_payload_sha256": recomputed_solver_sha,
            "per_target_verified_digests": verified_digests_by_target,
            "proxy_audit_cross_verified": proxy_audit_log is not None,
        },
        "planned_non_null_denominator_G": len(family_records),
        "runtime_fault_targets": sorted(faults.keys()),
        "primary_confirmatory_6step": primary_gatekeeping,
        "secondary_decompositions": secondary_decompositions,
        "lofo_sensitivity": lofo,
        "proven_uninformative_null_fpr": null_fpr,
        "hard_alias_stress_abstention": hard_alias_summary,
        "q_hold_diagnostic": {
            "diagnostic_only_non_selecting": True,
            "n_records": len(q_hold_diagnostics),
            "records": q_hold_diagnostics,
        },
    }


# ---------------------------------------------------------------------------
# Standalone Trusted Evaluator CLI Entrypoint (Multi-Process Isolation, A1.6)
# ---------------------------------------------------------------------------
def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Card #9 Stage A1 V2 Post-Freeze Locked Confirmatory Evaluator CLI"
    )
    parser.add_argument("--roster", required=True, help="Path to external enrolled_roster.json.")
    parser.add_argument("--sealed-bundles", required=True, help="Path to sealed_bundles.json.")
    parser.add_argument("--solver-decisions", required=True, help="Path to frozen solver_decisions.json.")
    parser.add_argument("--working-obs", required=True, help="Path to public working_obs_list.json.")
    parser.add_argument("--blind-pools", required=True, help="Path to public blind_pools.json.")
    parser.add_argument("--proxy-audit-log", default=None, help="Optional trusted proxy_audit_log.json.")
    parser.add_argument("--expected-solver-sha256", default=None)
    parser.add_argument(
        "--expected-eval-lock-sha256",
        "--expected-evaluator-lock-sha256",
        dest="expected_evaluator_lock_sha256",
        default=None,
    )
    parser.add_argument("--output-file", required=True, help="Output path for locked_eval_report.json.")
    args = parser.parse_args(argv)

    roster = json.loads(Path(args.roster).read_text(encoding="utf-8"))
    sealed_bundles = json.loads(Path(args.sealed_bundles).read_text(encoding="utf-8"))
    solver_decisions = json.loads(Path(args.solver_decisions).read_text(encoding="utf-8"))
    wobs_list = json.loads(Path(args.working_obs).read_text(encoding="utf-8"))
    pools_by_tid = json.loads(Path(args.blind_pools).read_text(encoding="utf-8"))
    wobs_by_tid = {str(w["anon_target_id"]): w for w in wobs_list}
    proxy_audit = (
        json.loads(Path(args.proxy_audit_log).read_text(encoding="utf-8"))
        if args.proxy_audit_log
        else None
    )

    report = evaluate_frozen_study(
        enrolled_roster=roster,
        solver_decisions=solver_decisions,
        sealed_bundles=sealed_bundles,
        working_obs_by_target=wobs_by_tid,
        pool_candidates_by_target=pools_by_tid,
        proxy_audit_log=proxy_audit,
        expected_solver_decisions_sha256=args.expected_solver_sha256,
        expected_evaluator_lock_sha256=args.expected_evaluator_lock_sha256,
    )

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(canonical_json_bytes(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
