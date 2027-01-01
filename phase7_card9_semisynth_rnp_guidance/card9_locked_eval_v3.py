"""Phase 7 Card #9 (Stage A1) V3 — Post-Freeze Locked Confirmatory Evaluator.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation closing ALL V1 + V2 audit
findings (`Codex #1 §457.2 / §457.3 / §457.4` and `Codex #2 §287 #2 / #3`):
  1. `protocol_lock` & Inference-Validity Attestation Bound Into `EnrolledRoster` (A1.V3-1):
     - `enrolled_roster["protocol_lock"]` binds `alpha`, `min_m`, `exact_max_m = 22`,
       `quantization_mode = "FIXED_POINT_1E12_ROUND_HALF_EVEN"`, and
       `evaluation_mode in {"CONFIRMATORY", "DESCRIPTIVE_SENSITIVITY"}`.
     - Full `protocol_lock` AND `inference_validity_attestation` are hashed inside
       `enrolled_roster_sha256` AND `evaluator_lock_sha256`, and included in the
       report's `deterministic_payload`.
     - Fail-closed on ANY caller parameter override conflicting with `protocol_lock`
       (`ValueError`). Only `evaluation_mode == "DESCRIPTIVE_SENSITIVITY"` allows
       non-primary sensitivity parameters, and it ALWAYS sets `confirmatory_allowed = False`
       and NEVER emits confirmatory `PASS`.
  2. Default-False Inference-Validity Gate (A1.V3-1):
     - Defaults strictly to `False` (NEVER `True`!).
     - Confirmatory unlock REQUIRES an explicit verified `inference_validity_attestation`
       object (`null_hypothesis`, `exchangeability_symmetry_basis`,
       `composite_nonpositive_null_condition`, `family_independence_verified: True`,
       `h80_partial_coverage_disclosed: True`, `pretest_power_review_passed: True`,
       `attestation_sha256`). If omitted or `False` -> confirmatory gates are blocked
       (`DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION`).
  3. Mandatory Confirmatory Receipts (A1.V3-1, `#1 §457.4`):
     - In `CONFIRMATORY` mode, `expected_solver_decisions_sha256`, `proxy_audit_log`
       (with deep cross-verification `proxy_audit_cross_verified == True` verifying all
       strategy/budget/trigger/query/precommit/control statuses and zero violations),
       `expected_utility_table_sha256`, and `expected_fault_receipt_sha256` MUST ALL be
       present and verified. Gate 4a/4b CANNOT pass unless `proxy_audit_cross_verified` is `True`.
  4. Single Unambiguous Fixed-Point Quantization Rule (`#1 §457.2`):
     - Exact fixed-point integer quantization `UTILITY_FIXED_POINT_SCALE = 10**12`
       (`ROUND_HALF_EVEN`) is applied ONCE to every `MEASURED` locked utility before ALL
       family sums, interval bounds, and exact integer sign-flip tests (`tau0 = 0`, `tau_tie = 0`).
  5. Exact 3-Regime Box Extrema (`POSITIVE_BOX`, `NEGATIVE_BOX`, `ZERO_CROSSING_BOX`),
     `m = 0` `p_min`, & `m_endpoint_actual` Enumeration Cap (`#2 §287 #2`):
     - Positive box (`sum(L) > 0`): `p_wc = p(d^L)`, `p_best = p(d^H)`, `direction_pass = True`.
     - Negative box (`sum(H) < 0`): `p_wc = p(d^H)`, `p_best = p(d^L)`, `direction_pass = False`
       (e.g., six `-1`s -> `p_wc = 1/32` AND `direction_pass = False`, NEVER sentinel `1.0`).
     - Zero-crossing box (`sum(L) <= 0 <= sum(H)`): `p_wc = 1/1`, `direction_pass = False`.
     - `p_min(0) = 1/1`, else `min(1/1, 1 / 2^(m-1))`.
     - Computes BOTH `m_wc = count(L_g > 0 or H_g < 0)` AND `m_endpoint_actual` (actual
       non-zero blocks at evaluated endpoints `d^L`, `d^H`) and enforces `m_max = 22`
       strictly against `m_endpoint_actual`.
  6. Objective Tri-State (`0`/`1`/`?`) Null-Regime Family Aggregation & Exact
     `[known_fp, known_fp + unknown] / G_null` Interval (`G_null == 0 -> NO_ESTIMAND`).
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

from card9_oracle_and_ipc_v3 import (
    AUTHORITATIVE_STRATEGY_QUOTA,
    ENROLLED_ROSTER_SCHEMA_VERSION,
    PRECOMMIT_REQUIRED_STRATEGIES,
    PROVEN_UNINFORMATIVE_NULL_TYPES,
    PROXY_AUDIT_SCHEMA_VERSION,
    VALID_NULL_CLASSIFICATIONS,
    canonical_json_bytes,
    compute_blind_pool_sha256,
    compute_proxy_audit_deterministic_sha256,
    sha256_canonical,
    validate_working_obs_strict,
)
from card9_saxs_physics_v3 import compute_inference_coarse_debye

LOCKED_EVAL_SCHEMA_VERSION = "card9_locked_eval_v3"
ATTESTATION_SCHEMA_VERSION = "card9_inference_validity_attestation_v3"
FAULT_RECEIPT_SCHEMA_VERSION = "card9_fault_receipt_v3"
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

NON_QUERY_BUDGET_KEYS: frozenset = frozenset(
    {"Arm 0", "Arm 0p", "Arm 1", "Arm 1c", "Arm 2", "Arm 3"}
)
CONTROL_SCRAMBLE_BUDGET_KEYS: frozenset = frozenset({"Arm 1c", "Arm 2"})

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

VALID_EVALUATION_MODES: frozenset = frozenset({"CONFIRMATORY", "DESCRIPTIVE_SENSITIVITY"})

# Single locked deterministic quantization rule (ZERO dual-path ambiguity!)
UTILITY_FIXED_POINT_SCALE: int = 10**12
LOCKED_QUANTIZATION_MODE: str = "FIXED_POINT_1E12_ROUND_HALF_EVEN"
PRIMARY_LOCKED_ALPHA: Fraction = Fraction(5, 100)
PRIMARY_LOCKED_MIN_M: int = 6
EXACT_SIGN_FLIP_MAX_M: int = 22

ALLOWED_PROTOCOL_LOCK_KEYS: frozenset = frozenset(
    {"alpha", "min_m", "exact_max_m", "quantization_mode", "evaluation_mode"}
)

ALLOWED_ENROLLED_ROSTER_KEYS: frozenset = frozenset(
    {
        "schema_version",
        "evaluator_lock_id",
        "protocol_lock",
        "primary_timepoint",
        "required_budget_keys",
        "non_null_families",
        "null_regime_targets",
        "inference_validity_attestation",
        "expected_enrolled_roster_sha256",
        "expected_evaluator_lock_sha256",
    }
)

ALLOWED_ATTESTATION_KEYS: frozenset = frozenset(
    {
        "schema_version",
        "null_hypothesis",
        "exchangeability_symmetry_basis",
        "composite_nonpositive_null_condition",
        "family_independence_verified",
        "h80_partial_coverage_disclosed",
        "pretest_power_review_passed",
        "attestation_sha256",
    }
)


# ---------------------------------------------------------------------------
# Exact Rational & Single-Path Fixed-Point Quantization Helpers (tau0 = 0, tau_tie = 0)
# ---------------------------------------------------------------------------
def _require_hex64(val: Any, name: str) -> str:
    if not isinstance(val, str) or len(val) != 64:
        raise ValueError(f"{name} must be a 64-character lowercase hex SHA-256 string, got {val!r}.")
    try:
        int(val, 16)
    except ValueError as exc:
        raise ValueError(f"{name} is not valid hex: {val!r}") from exc
    return val.lower()


def to_exact_fraction(val: Any, name: str = "value") -> Fraction:
    """Convert numeric or string value (including 'p/q' or decimal) to exact `fractions.Fraction`."""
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
        s = val.strip()
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                raise ValueError(f"{name} fraction string invalid: {val!r}")
            try:
                num = int(parts[0].strip())
                den = int(parts[1].strip())
            except ValueError as exc:
                raise ValueError(f"{name} fraction string invalid: {val!r}") from exc
            if den <= 0:
                raise ValueError(f"{name} fraction denominator must be positive: {val!r}")
            return Fraction(num, den)
        try:
            dec = Decimal(s)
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


def quantize_utility_fixed_point(
    val: Any,
    scale: int = UTILITY_FIXED_POINT_SCALE,
    name: str = "pr_dockq",
) -> Fraction:
    """Single locked quantization rule: apply fixed-point `SCALE = 10**12` (`ROUND_HALF_EVEN`) ONCE.

    Every locked `MEASURED` utility passes through this function ONCE before ALL family
    sums, interval bounds, and exact integer sign-flip tests.
    """
    f = to_exact_fraction(val, name=name)
    if f < 0 or f > 1:
        raise ValueError(f"MEASURED {name} must be in [0, 1], got {f}.")
    # Exact round-half-even of (f.numerator * scale) / f.denominator using exact integer arithmetic!
    scaled_num = f.numerator * scale
    den = f.denominator
    q_floor, rem = divmod(scaled_num, den)
    twice_rem = 2 * rem
    if twice_rem > den:
        q_int = q_floor + 1
    elif twice_rem < den:
        q_int = q_floor
    else:
        # Exact tie: round to even
        q_int = q_floor + (q_floor & 1)
    if q_int < 0 or q_int > scale:
        raise ValueError(f"Quantized utility out of [0, {scale}] range: {q_int}")
    return Fraction(q_int, scale)


def sign_flip_p_min_fraction(m: int) -> Fraction:
    """Exact minimum achievable two-sided sign-flip p-value: 1/1 if m==0 else min(1/1, 1/2^(m-1))."""
    if isinstance(m, bool) or not isinstance(m, int) or m < 0:
        raise ValueError(f"m must be a non-negative integer, got {m!r}.")
    if m == 0:
        return Fraction(1, 1)
    return min(Fraction(1, 1), Fraction(1, 1 << (m - 1)))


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
# Inference-Validity Attestation Builder & Verifier (Default = False!)
# ---------------------------------------------------------------------------
def build_inference_validity_attestation(
    null_hypothesis: str,
    exchangeability_symmetry_basis: str,
    composite_nonpositive_null_condition: str,
    pretest_power_review_passed: bool,
    family_independence_verified: bool = True,
    h80_partial_coverage_disclosed: bool = True,
) -> Dict[str, Any]:
    """Construct a cryptographically self-hashed inference-validity attestation object."""
    for fname, fval in (
        ("null_hypothesis", null_hypothesis),
        ("exchangeability_symmetry_basis", exchangeability_symmetry_basis),
        ("composite_nonpositive_null_condition", composite_nonpositive_null_condition),
    ):
        if not isinstance(fval, str) or len(fval.strip()) < 10:
            raise ValueError(f"{fname} must be a substantive non-empty string (>= 10 chars).")
    for bname, bval in (
        ("pretest_power_review_passed", pretest_power_review_passed),
        ("family_independence_verified", family_independence_verified),
        ("h80_partial_coverage_disclosed", h80_partial_coverage_disclosed),
    ):
        if not isinstance(bval, bool):
            raise ValueError(f"{bname} must be a strict bool, got {type(bval).__name__}.")

    body: Dict[str, Any] = {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "null_hypothesis": null_hypothesis.strip(),
        "exchangeability_symmetry_basis": exchangeability_symmetry_basis.strip(),
        "composite_nonpositive_null_condition": composite_nonpositive_null_condition.strip(),
        "family_independence_verified": family_independence_verified,
        "h80_partial_coverage_disclosed": h80_partial_coverage_disclosed,
        "pretest_power_review_passed": pretest_power_review_passed,
    }
    att_sha = sha256_canonical(body)
    return {**body, "attestation_sha256": att_sha}


def verify_inference_validity_attestation(attestation: Any) -> Tuple[bool, Dict[str, Any]]:
    """Verify inference-validity attestation; defaults strictly to False when omitted or False."""
    if attestation is None or attestation is False:
        return False, {
            "status": "DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION",
            "passed": False,
            "reason": "ATTESTATION_OMITTED_OR_FALSE",
            "attestation_sha256": None,
            "pretest_power_review_passed": False,
            "family_independence_verified": False,
            "h80_partial_coverage_disclosed": False,
        }
    if not isinstance(attestation, dict):
        raise ValueError(
            f"inference_validity_attestation must be None, False, or a dict, got {type(attestation).__name__}."
        )
    keys = set(attestation.keys())
    if keys != ALLOWED_ATTESTATION_KEYS:
        raise ValueError(
            f"inference_validity_attestation keys mismatch: "
            f"extra={sorted(keys - ALLOWED_ATTESTATION_KEYS)}, "
            f"missing={sorted(ALLOWED_ATTESTATION_KEYS - keys)}"
        )
    if attestation["schema_version"] != ATTESTATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported attestation schema_version: {attestation['schema_version']!r}"
        )
    for fname in (
        "null_hypothesis",
        "exchangeability_symmetry_basis",
        "composite_nonpositive_null_condition",
    ):
        val = attestation[fname]
        if not isinstance(val, str) or len(val.strip()) < 10:
            raise ValueError(f"Attestation field {fname!r} must be a substantive non-empty string.")
    for bname in (
        "family_independence_verified",
        "h80_partial_coverage_disclosed",
        "pretest_power_review_passed",
    ):
        if not isinstance(attestation[bname], bool):
            raise ValueError(f"Attestation field {bname!r} must be a strict bool.")

    claimed_sha = _require_hex64(attestation["attestation_sha256"], "attestation_sha256")
    body = {k: attestation[k] for k in sorted(ALLOWED_ATTESTATION_KEYS - {"attestation_sha256"})}
    recomp_sha = sha256_canonical(body)
    if recomp_sha != claimed_sha:
        raise ValueError(
            f"inference_validity_attestation SHA-256 mismatch: "
            f"recomputed={recomp_sha} != claimed={claimed_sha}"
        )

    passed = bool(
        attestation["pretest_power_review_passed"]
        and attestation["family_independence_verified"]
        and attestation["h80_partial_coverage_disclosed"]
    )
    reasons: List[str] = []
    if not attestation["pretest_power_review_passed"]:
        reasons.append("PRETEST_POWER_REVIEW_NOT_PASSED")
    if not attestation["family_independence_verified"]:
        reasons.append("FAMILY_INDEPENDENCE_NOT_VERIFIED")
    if not attestation["h80_partial_coverage_disclosed"]:
        reasons.append("H80_PARTIAL_COVERAGE_NOT_DISCLOSED")

    return passed, {
        "status": "VERIFIED_PASS" if passed else "DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION",
        "passed": passed,
        "reason": "OK" if passed else ";".join(reasons),
        "attestation_sha256": recomp_sha,
        "null_hypothesis": attestation["null_hypothesis"],
        "exchangeability_symmetry_basis": attestation["exchangeability_symmetry_basis"],
        "composite_nonpositive_null_condition": attestation["composite_nonpositive_null_condition"],
        "family_independence_verified": attestation["family_independence_verified"],
        "h80_partial_coverage_disclosed": attestation["h80_partial_coverage_disclosed"],
        "pretest_power_review_passed": attestation["pretest_power_review_passed"],
    }


# ---------------------------------------------------------------------------
# Utility Interval Conversion & Exact Shared-Event Joint Completion (A1.2 + A1.V3-1)
# ---------------------------------------------------------------------------
def utility_to_compatible_interval_exact(entry: Dict[str, Any]) -> Tuple[Fraction, Fraction, str]:
    """Convert delivery-inclusive utility record to exact ONCE-quantized fixed-point [l, h].

    Applies exact `SCALE = 10**12` (`ROUND_HALF_EVEN`) quantization ONCE to every `MEASURED`
    utility before ALL sums and exact sign-flip tests.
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
    u_frac = quantize_utility_fixed_point(raw, scale=UTILITY_FIXED_POINT_SCALE, name="pr_dockq")
    return u_frac, u_frac, "MEASURED"


def compute_family_paired_intervals(
    family_records: Sequence[Dict[str, Any]],
    strategy_a: str,
    strategy_b: str,
    timepoint: str = PRIMARY_TIMEPOINT,
) -> Dict[str, Any]:
    """Compute exact compatible family intervals [L_g, H_g] with shared-scoring-event cancellation."""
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

        if w_sum != Fraction(1, 1):
            raise ValueError(
                f"Family {fid!r} fixed weights must sum to exact 1 (never re-normalized); got {w_sum}."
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
# A1.7 + A1.V3-1 Exact Zero-Tolerance Integer/Fraction Sign-Flip Test (tau0 = tau_tie = 0)
# ---------------------------------------------------------------------------
def _count_extreme_sign_flips_exact_int(nz_int: Sequence[int], T_obs_int: int) -> int:
    """Count sign vectors (with s_0 = +1 fixed) satisfying |sum s_i d_i| >= T_obs_int EXACTLY."""
    m = len(nz_int)
    k_bits = m - 1
    n_half = 1 << k_bits
    first_val = int(nz_int[0])
    rest = [int(v) for v in nz_int[1:]]
    max_possible_sum = sum(nz_int)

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
    """Compute exact 2^G two-sided |mean| paired sign-flip p-value with tau0 = 0, tau_tie = 0."""
    if isinstance(exact_max_m, bool) or not isinstance(exact_max_m, int) or exact_max_m < 1:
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
            "p_min_possible_fraction": None,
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
    nz_int = [abs(v) for v in int_vals if v != 0]
    m = len(nz_int)

    p_min_frac = sign_flip_p_min_fraction(m)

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
            "p_min_possible": float(p_min_frac),
            "p_min_possible_fraction": f"{p_min_frac.numerator}/{p_min_frac.denominator}",
            "method": "EXACT_INTEGER_ENUMERATION",
        }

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
            "p_min_possible": float(p_min_frac),
            "p_min_possible_fraction": f"{p_min_frac.numerator}/{p_min_frac.denominator}",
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
            "p_min_possible_fraction": f"{p_min_frac.numerator}/{p_min_frac.denominator}",
            "method": "CAP_EXCEEDED_FAIL_CLOSED",
        }

    n_half = 1 << (m - 1)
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
        "p_min_possible_fraction": f"{p_min_frac.numerator}/{p_min_frac.denominator}",
        "method": "EXACT_INTEGER_ENUMERATION",
    }


# ---------------------------------------------------------------------------
# Elementary Paired Comparison (3-Regime Exact Box Extrema + m_endpoint_actual Cap)
# ---------------------------------------------------------------------------
def _serialize_family_intervals(fam_intervals: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
    alpha: Any = PRIMARY_LOCKED_ALPHA,
    min_m: int = PRIMARY_LOCKED_MIN_M,
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
) -> Dict[str, Any]:
    """Evaluate elementary paired comparison `strategy_a > strategy_b` on full denominator G.

    Distinguishes ALL 3 box regimes accurately (A1.V3-1 / #2 §287 #2):
      - Positive box (`sum(L) > 0`): `p_wc = p(d^L)`, `p_best = p(d^H)` (`p_best <= p_wc`),
        `direction_pass = True`.
      - Negative box (`sum(H) < 0`): `p_wc = p(d^H)`, `p_best = p(d^L)` (`p_best <= p_wc`),
        `direction_pass = False` (NEVER sentinel 1.0!).
      - Zero-crossing box (`sum(L) <= 0 <= sum(H)`): zero-sum completion feasible ->
        `p_wc = 1/1`, `p_best = min(p(d^H) if sum(H)>0, p(d^L) if sum(L)<0, 1/1)`,
        `direction_pass = False`.

    Computes BOTH `m_wc = count(L_g > 0 or H_g < 0)` AND `m_endpoint_actual = max(m_endpoint_L, m_endpoint_H)`
    and enforces `exact_max_m` strictly against `m_endpoint_actual`.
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
            "box_regime": "NONE",
            "G": 0,
            "m_wc": 0,
            "m_endpoint_L": 0,
            "m_endpoint_H": 0,
            "m_endpoint_wc": None,
            "m_endpoint_actual": 0,
            "min_m_required": min_m,
            "exact_max_m": exact_max_m,
            "mean_L": None,
            "mean_H": None,
            "direction_pass": False,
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

    if unident_fams:
        return {
            "comparison": f"{strategy_a} > {strategy_b}",
            "strategy_a": strategy_a,
            "strategy_b": strategy_b,
            "timepoint": timepoint,
            "elementary_status": "CONTROL_UNIDENTIFIABLE",
            "control_identifiable": False,
            "unidentifiable_control_families": unident_fams,
            "box_regime": "CONTROL_UNIDENTIFIABLE",
            "G": G,
            "m_wc": 0,
            "m_endpoint_L": 0,
            "m_endpoint_H": 0,
            "m_endpoint_wc": None,
            "m_endpoint_actual": 0,
            "min_m_required": min_m,
            "exact_max_m": exact_max_m,
            "mean_L": None,
            "mean_H": None,
            "direction_pass": False,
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

    # Guaranteed non-zero blocks across the entire box vs actual non-zero blocks at endpoints
    m_wc = int(sum(1 for l_f, h_f in zip(L_fracs, H_fracs) if (l_f > 0 or h_f < 0)))
    m_endpoint_L = int(sum(1 for l_f in L_fracs if l_f != 0))
    m_endpoint_H = int(sum(1 for h_f in H_fracs if h_f != 0))
    m_endpoint_actual = max(m_endpoint_L, m_endpoint_H)
    all_exact = iv_bundle["all_exact"]

    if sum_L > 0:
        box_regime = "POSITIVE_BOX"
        direction_pass = True
        m_endpoint_wc: Optional[int] = m_endpoint_L
    elif sum_H < 0:
        box_regime = "NEGATIVE_BOX"
        direction_pass = False
        m_endpoint_wc = m_endpoint_H
    else:
        box_regime = "ZERO_CROSSING_BOX"
        direction_pass = False
        m_endpoint_wc = None

    cap_exceeded = m_endpoint_actual > exact_max_m
    p_wc_frac: Optional[Fraction] = None
    p_best_frac: Optional[Fraction] = None

    if not cap_exceeded:
        if box_regime == "POSITIVE_BOX":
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
        elif box_regime == "NEGATIVE_BOX":
            # Exact negative box: by symmetry p(d) = p(-d) is coordinatewise non-decreasing
            # on B, so p_wc = p(d^H) and p_best = p(d^L) with p_best <= p_wc!
            res_H = exact_two_sided_sign_flip_test(H_fracs, exact_max_m=exact_max_m)
            res_L = (
                res_H
                if all_exact
                else exact_two_sided_sign_flip_test(L_fracs, exact_max_m=exact_max_m)
            )
            if res_H["status"] == "EXACT_ENUM_CAP_EXCEEDED" or res_L["status"] == "EXACT_ENUM_CAP_EXCEEDED":
                cap_exceeded = True
            else:
                p_wc_frac = Fraction(res_H["p_value_fraction"])
                p_best_frac = Fraction(res_L["p_value_fraction"])
        else:
            # Zero-crossing box (sum(L) <= 0 <= sum(H)): zero-sum completion feasible -> p_wc = 1/1
            p_wc_frac = Fraction(1, 1)
            candidates_best: List[Fraction] = [Fraction(1, 1)]
            if sum_H > 0:
                res_H = exact_two_sided_sign_flip_test(H_fracs, exact_max_m=exact_max_m)
                if res_H["status"] == "EXACT_ENUM_CAP_EXCEEDED":
                    cap_exceeded = True
                else:
                    candidates_best.append(Fraction(res_H["p_value_fraction"]))
            if not cap_exceeded and sum_L < 0:
                res_L = exact_two_sided_sign_flip_test(L_fracs, exact_max_m=exact_max_m)
                if res_L["status"] == "EXACT_ENUM_CAP_EXCEEDED":
                    cap_exceeded = True
                else:
                    candidates_best.append(Fraction(res_L["p_value_fraction"]))
            if not cap_exceeded:
                p_best_frac = min(candidates_best)
            else:
                p_wc_frac = None
                p_best_frac = None

    if cap_exceeded:
        elem_status = "EXACT_ENUM_CAP_EXCEEDED"
    elif m_wc < min_m:
        elem_status = "UNTESTABLE_INSUFFICIENT_M"
    elif not direction_pass:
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
        "box_regime": box_regime,
        "G": G,
        "m_wc": m_wc,
        "m_endpoint_L": m_endpoint_L,
        "m_endpoint_H": m_endpoint_H,
        "m_endpoint_wc": m_endpoint_wc,
        "m_endpoint_actual": m_endpoint_actual,
        "min_m_required": min_m,
        "exact_max_m": exact_max_m,
        "mean_L": float(mean_L_frac),
        "mean_H": float(mean_H_frac),
        "mean_L_fraction": f"{mean_L_frac.numerator}/{mean_L_frac.denominator}",
        "mean_H_fraction": f"{mean_H_frac.numerator}/{mean_H_frac.denominator}",
        "direction_pass": direction_pass,
        "direction_ok": direction_pass,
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
# Strict Single-Chain 6-Step Sequential Gatekeeping (Default inference_validity = False!)
# ---------------------------------------------------------------------------
def run_single_chain_6step_gatekeeping(
    family_records: Sequence[Dict[str, Any]],
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: Any = PRIMARY_LOCKED_ALPHA,
    min_m: int = PRIMARY_LOCKED_MIN_M,
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
    inference_validity_passed: bool = False,
    proxy_audit_cross_verified: bool = False,
    evaluation_mode: str = "CONFIRMATORY",
) -> Dict[str, Any]:
    """Execute pre-locked single-chain 6-step sequential gatekeeping with exact §282 Gate IDs.

    Safety Defaults (A1.V3-1):
      - `inference_validity_passed` defaults strictly to `False` (NEVER `True`!).
      - `proxy_audit_cross_verified` defaults strictly to `False`; Gate 4a and Gate 4b
        CANNOT pass unless `proxy_audit_cross_verified is True`.
      - When `evaluation_mode == "DESCRIPTIVE_SENSITIVITY"`, `confirmatory_allowed = False`
        and confirmatory `PASS` is NEVER emitted.
    """
    if evaluation_mode not in VALID_EVALUATION_MODES:
        raise ValueError(f"Invalid evaluation_mode: {evaluation_mode!r}")

    G = len(family_records)
    alpha_frac = to_exact_fraction(alpha, name="alpha")
    confirmatory_mode = evaluation_mode == "CONFIRMATORY"
    confirmatory_allowed = bool(confirmatory_mode and inference_validity_passed)

    if not confirmatory_mode:
        blocked_status = "DESCRIPTIVE_SENSITIVITY_ONLY"
    elif not inference_validity_passed:
        blocked_status = "DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION"
    else:
        blocked_status = "EVALUATED"

    if G == 0:
        return {
            "status": "NO_ESTIMAND",
            "evaluation_mode": evaluation_mode,
            "confirmatory_allowed": False,
            "inference_validity_passed": bool(inference_validity_passed),
            "proxy_audit_cross_verified": bool(proxy_audit_cross_verified),
            "timepoint": timepoint,
            "G": 0,
            "steps": [],
            "claims": {
                "joint_saxs_specificity_confirmed": False,
                "combined_physgate_loc_gain_over_native_confirmed": False,
                "loc_specificity_and_gate4_entry_confirmed": False,
                "query_package_gain_k1_confirmed": False,
                "active_selection_attribution_k1_confirmed": False,
            },
        }

    single_steps = [
        (1, "Gate 1", "Arm 3", "Arm 1", "SAXS incremental utility over localization alone"),
        (2, "Gate 2", "Arm 3", "Arm 2", "Joint SAXS specificity (requires Gate 1 AND Gate 2)"),
        (
            3,
            "Gate 3a",
            "Arm 1",
            "Arm 0",
            "Combined physical-gate + localization gain over unfiltered native",
        ),
        (
            4,
            "Gate 3b",
            "Arm 1",
            "Arm 1c",
            "Localization specificity (isolating localization) & entry to Gate 4",
        ),
        (
            5,
            "Gate 4a",
            "Arm 4 (K=1)",
            "Arm 3",
            "Additional-reading package gain at K=1 ONLY (does not attribute active selection)",
        ),
    ]

    steps_out: List[Dict[str, Any]] = []
    chain_active = bool(confirmatory_allowed)

    for step_num, gate_id, arm_a, arm_b, scope_label in single_steps:
        comp = evaluate_paired_comparison(
            family_records=family_records,
            strategy_a=arm_a,
            strategy_b=arm_b,
            timepoint=timepoint,
            alpha=alpha_frac,
            min_m=min_m,
            exact_max_m=exact_max_m,
        )
        raw_pass = comp["elementary_status"] == "PASS"
        if not confirmatory_allowed:
            conf_status = blocked_status
        elif not chain_active:
            conf_status = "HALTED_BY_PRIOR_GATE"
        elif step_num == 5 and not proxy_audit_cross_verified:
            conf_status = "BLOCKED_NO_PROXY_AUDIT_VERIFICATION"
            chain_active = False
        elif raw_pass:
            conf_status = "PASS"
        else:
            conf_status = comp["elementary_status"]
            chain_active = False

        steps_out.append(
            {
                "step": step_num,
                "gate_id": gate_id,
                "attribution_scope": scope_label,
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
        alpha=alpha_frac,
        min_m=min_m,
        exact_max_m=exact_max_m,
    )
    comp_rand = evaluate_paired_comparison(
        family_records=family_records,
        strategy_a="Arm 4 (K=1)",
        strategy_b="Arm 4_rand (K=1)",
        timepoint=timepoint,
        alpha=alpha_frac,
        min_m=min_m,
        exact_max_m=exact_max_m,
    )

    m_fixed = int(comp_fixed["m_wc"])
    m_rand = int(comp_rand["m_wc"])
    both_dir_ok = bool(comp_fixed["direction_pass"] and comp_rand["direction_pass"])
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

    if not confirmatory_allowed:
        step6_status = blocked_status
    elif not chain_active:
        step6_status = "HALTED_BY_PRIOR_GATE"
    elif not proxy_audit_cross_verified:
        step6_status = "BLOCKED_NO_PROXY_AUDIT_VERIFICATION"
        chain_active = False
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
            "attribution_scope": "Active-selection attribution at K=1 over BOTH Arm 4_fixed and Arm 4_rand",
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
        "joint_saxs_specificity_confirmed": bool(confirmatory_allowed and by_step[1] and by_step[2]),
        "combined_physgate_loc_gain_over_native_confirmed": bool(
            confirmatory_allowed and by_step[1] and by_step[2] and by_step[3]
        ),
        "loc_specificity_and_gate4_entry_confirmed": bool(
            confirmatory_allowed and by_step[1] and by_step[2] and by_step[3] and by_step[4]
        ),
        "query_package_gain_k1_confirmed": bool(
            confirmatory_allowed
            and proxy_audit_cross_verified
            and by_step[1]
            and by_step[2]
            and by_step[3]
            and by_step[4]
            and by_step[5]
        ),
        "active_selection_attribution_k1_confirmed": bool(
            confirmatory_allowed
            and proxy_audit_cross_verified
            and by_step[1]
            and by_step[2]
            and by_step[3]
            and by_step[4]
            and by_step[5]
            and by_step[6]
        ),
    }

    return {
        "status": blocked_status,
        "evaluation_mode": evaluation_mode,
        "confirmatory_allowed": confirmatory_allowed,
        "inference_validity_passed": bool(inference_validity_passed),
        "proxy_audit_cross_verified": bool(proxy_audit_cross_verified),
        "timepoint": timepoint,
        "G": G,
        "alpha": float(alpha_frac),
        "min_m": min_m,
        "exact_max_m": exact_max_m,
        "steps": steps_out,
        "claims": claims,
    }


# ---------------------------------------------------------------------------
# Proven-Uninformative Null-Regime Tri-State (0/1/?) Family FP & Clopper-Pearson CI
# ---------------------------------------------------------------------------
def aggregate_null_family_fp_states(
    per_family_cell_flags: Dict[str, Sequence[Any]],
) -> Dict[str, Any]:
    """Aggregate cell-level null FP flags (0, 1, or '?') into exact family-level 0 / 1 / '?'.

    Rules (`#2 §287 #3`):
      - Any known FP (`1` / `True`) in family -> `1`
      - All cells decidable and zero FP (`0` / `False`) -> `0`
      - Otherwise (no known `1` and at least one `'?'`) -> `'?'`
    """
    out: Dict[str, Any] = {}
    for fid in sorted(per_family_cell_flags.keys()):
        cells = list(per_family_cell_flags[fid])
        if not cells:
            raise ValueError(f"Null family {fid!r} has zero cells.")
        has_one = False
        has_unknown = False
        for c in cells:
            if c == "?" or c is None:
                has_unknown = True
            elif c is True or c == 1:
                has_one = True
            elif c is False or c == 0:
                continue
            else:
                raise ValueError(f"Invalid null cell FP state for family {fid!r}: {c!r}")
        if has_one:
            out[str(fid)] = 1
        elif has_unknown:
            out[str(fid)] = "?"
        else:
            out[str(fid)] = 0
    return out


def compute_null_regime_fpr_ci(
    null_family_fp_states: Dict[str, Any],
    alpha: Any = PRIMARY_LOCKED_ALPHA,
) -> Dict[str, Any]:
    """Compute exact `[known_fp, known_fp + unknown] / G_null` interval & Clopper-Pearson CI.

    Accepts family-level states in `{0, 1, "?"}` (or legacy `bool` `{False, True}`).
    Emits `status = "NO_ESTIMAND"` when `G_null == 0`.
    NEVER claims FPR is "controlled" at small finite `G_null`.
    """
    alpha_f = float(to_exact_fraction(alpha, name="alpha"))
    g_null = len(null_family_fp_states)
    if g_null == 0:
        return {
            "status": "NO_ESTIMAND",
            "G_null": 0,
            "n_null_families": 0,
            "known_fp": 0,
            "known_no_fp": 0,
            "unknown_fp": 0,
            "n_false_positive_families": 0,
            "fpr_point": None,
            "fpr_interval_lower": None,
            "fpr_interval_upper": None,
            "fpr_interval_fraction": None,
            "ci_lower": None,
            "ci_upper": None,
            "alpha": alpha_f,
            "assumes_iid_bernoulli_families": True,
            "fpr_control_claimed": False,
            "per_family_fp_state": {},
        }

    known_fp = 0
    known_no_fp = 0
    unknown_fp = 0
    normalized: Dict[str, Any] = {}
    for fid in sorted(null_family_fp_states.keys()):
        st = null_family_fp_states[fid]
        if st == "?" or st is None:
            unknown_fp += 1
            normalized[str(fid)] = "?"
        elif st is True or st == 1:
            known_fp += 1
            normalized[str(fid)] = 1
        elif st is False or st == 0:
            known_no_fp += 1
            normalized[str(fid)] = 0
        else:
            raise ValueError(f"Invalid null family FP state for {fid!r}: {st!r}")

    lo_frac = Fraction(known_fp, g_null)
    hi_frac = Fraction(known_fp + unknown_fp, g_null)

    k_lo = known_fp
    k_hi = known_fp + unknown_fp
    ci_lo = 0.0 if k_lo == 0 else float(scipy_beta.ppf(alpha_f / 2.0, k_lo, g_null - k_lo + 1))
    ci_hi = 1.0 if k_hi == g_null else float(scipy_beta.ppf(1.0 - alpha_f / 2.0, k_hi + 1, g_null - k_hi))

    return {
        "status": "EVALUATED",
        "G_null": g_null,
        "n_null_families": g_null,
        "known_fp": known_fp,
        "known_no_fp": known_no_fp,
        "unknown_fp": unknown_fp,
        "n_false_positive_families": known_fp,
        "fpr_point": float(lo_frac) if unknown_fp == 0 else None,
        "fpr_interval_lower": float(lo_frac),
        "fpr_interval_upper": float(hi_frac),
        "fpr_interval_fraction": [
            f"{lo_frac.numerator}/{lo_frac.denominator}",
            f"{hi_frac.numerator}/{hi_frac.denominator}",
        ],
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "alpha": alpha_f,
        "assumes_iid_bernoulli_families": True,
        "fpr_control_claimed": False,
        "per_family_fp_state": normalized,
    }


# ---------------------------------------------------------------------------
# Leave-One-Family-Out (LOFO) Sensitivity Analysis
# ---------------------------------------------------------------------------
def compute_lofo_sensitivity(
    family_records: Sequence[Dict[str, Any]],
    comparisons: Sequence[Tuple[str, str]],
    timepoint: str = PRIMARY_TIMEPOINT,
    alpha: Any = PRIMARY_LOCKED_ALPHA,
    min_m: int = PRIMARY_LOCKED_MIN_M,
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
                    "m_endpoint_actual": res["m_endpoint_actual"],
                    "box_regime": res["box_regime"],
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
# A1.V3-1 Cryptographic Receipt Helpers (Roster, Evaluator Lock, Utility Table, Fault Receipt)
# ---------------------------------------------------------------------------
def _canonical_roster_for_hash(enrolled_roster: Dict[str, Any]) -> Dict[str, Any]:
    roster_copy = copy.deepcopy(enrolled_roster)
    roster_copy.pop("expected_enrolled_roster_sha256", None)
    roster_copy.pop("expected_evaluator_lock_sha256", None)
    return roster_copy


def compute_enrolled_roster_sha256(enrolled_roster: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 over `enrolled_roster` INCLUDING full `protocol_lock` & attestation."""
    return sha256_canonical(_canonical_roster_for_hash(enrolled_roster))


def compute_evaluator_lock_sha256(enrolled_roster: Dict[str, Any]) -> str:
    """Compute canonical cryptographic digest binding evaluator rules + full `enrolled_roster`."""
    roster_clean = _canonical_roster_for_hash(enrolled_roster)
    roster_sha = sha256_canonical(roster_clean)
    lock_payload = {
        "locked_eval_schema_version": LOCKED_EVAL_SCHEMA_VERSION,
        "primary_timepoint": PRIMARY_TIMEPOINT,
        "quantization_mode": LOCKED_QUANTIZATION_MODE,
        "utility_fixed_point_scale": UTILITY_FIXED_POINT_SCALE,
        "exact_sign_flip_max_m": EXACT_SIGN_FLIP_MAX_M,
        "enrolled_roster_sha256": roster_sha,
        "enrolled_roster": roster_clean,
    }
    return sha256_canonical(lock_payload)


def compute_utility_table_sha256(sealed_bundles_or_map: Any) -> str:
    """Compute canonical SHA-256 over locked `ground_truth_eval` utility tables for all targets."""
    if isinstance(sealed_bundles_or_map, dict):
        items = sorted(sealed_bundles_or_map.items(), key=lambda kv: str(kv[0]))
        table_map = {str(tid): b["ground_truth_eval"] for tid, b in items}
    else:
        seen: Set[str] = set()
        table_map = {}
        for b in sorted(sealed_bundles_or_map, key=lambda x: str(x["anon_target_id"])):
            tid = str(b["anon_target_id"])
            if tid in seen:
                raise ValueError(f"Duplicate target in utility table hash: {tid!r}")
            seen.add(tid)
            table_map[tid] = b["ground_truth_eval"]
    return sha256_canonical(table_map)


def compute_fault_receipt_sha256(
    runtime_fault_records: Optional[Dict[str, Dict[str, Any]]],
) -> str:
    """Compute canonical SHA-256 receipt binding exact pre-authorized runtime fault records."""
    faults = dict(runtime_fault_records) if runtime_fault_records is not None else {}
    norm: Dict[str, Dict[str, Any]] = {}
    for tid in sorted(faults.keys()):
        rec = faults[tid]
        if not isinstance(rec, dict):
            raise ValueError(f"Runtime fault record for {tid!r} must be a dict.")
        ftype = str(rec.get("fault_type", ""))
        if ftype not in VALID_RUNTIME_FAULT_TYPES:
            raise ValueError(f"Invalid fault_type for {tid!r}: {ftype!r}")
        norm[str(tid)] = copy.deepcopy(rec)
    payload = {
        "schema_version": FAULT_RECEIPT_SCHEMA_VERSION,
        "runtime_fault_records": norm,
    }
    return sha256_canonical(payload)


def validate_protocol_lock(protocol_lock: Any) -> Dict[str, Any]:
    """Validate `enrolled_roster['protocol_lock']` strictly against V3 confirmatory contract."""
    if not isinstance(protocol_lock, dict):
        raise ValueError("enrolled_roster must contain a dict 'protocol_lock'.")
    pkeys = set(protocol_lock.keys())
    if pkeys != ALLOWED_PROTOCOL_LOCK_KEYS:
        raise ValueError(
            f"protocol_lock keys mismatch: extra={sorted(pkeys - ALLOWED_PROTOCOL_LOCK_KEYS)}, "
            f"missing={sorted(ALLOWED_PROTOCOL_LOCK_KEYS - pkeys)}"
        )

    eval_mode = str(protocol_lock["evaluation_mode"])
    if eval_mode not in VALID_EVALUATION_MODES:
        raise ValueError(
            f"protocol_lock.evaluation_mode must be in {sorted(VALID_EVALUATION_MODES)}, got {eval_mode!r}."
        )

    q_mode = str(protocol_lock["quantization_mode"])
    if q_mode != LOCKED_QUANTIZATION_MODE:
        raise ValueError(
            f"protocol_lock.quantization_mode must be {LOCKED_QUANTIZATION_MODE!r}, got {q_mode!r}."
        )

    alpha_frac = to_exact_fraction(protocol_lock["alpha"], name="protocol_lock.alpha")
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise ValueError(f"protocol_lock.alpha must lie in (0, 1), got {alpha_frac}.")

    raw_min_m = protocol_lock["min_m"]
    if isinstance(raw_min_m, bool) or not isinstance(raw_min_m, int) or raw_min_m < 1:
        raise ValueError(f"protocol_lock.min_m must be an integer >= 1, got {raw_min_m!r}.")

    raw_max_m = protocol_lock["exact_max_m"]
    if (
        isinstance(raw_max_m, bool)
        or not isinstance(raw_max_m, int)
        or raw_max_m < 1
        or raw_max_m > EXACT_SIGN_FLIP_MAX_M
    ):
        raise ValueError(
            f"protocol_lock.exact_max_m must be an integer in [1, {EXACT_SIGN_FLIP_MAX_M}], got {raw_max_m!r}."
        )

    if eval_mode == "CONFIRMATORY":
        if alpha_frac != PRIMARY_LOCKED_ALPHA:
            raise ValueError(
                f"CONFIRMATORY mode requires primary alpha={PRIMARY_LOCKED_ALPHA}, got {alpha_frac}. "
                f"Use evaluation_mode='DESCRIPTIVE_SENSITIVITY' for non-primary parameters."
            )
        if raw_min_m != PRIMARY_LOCKED_MIN_M:
            raise ValueError(
                f"CONFIRMATORY mode requires primary min_m={PRIMARY_LOCKED_MIN_M}, got {raw_min_m}. "
                f"Use evaluation_mode='DESCRIPTIVE_SENSITIVITY' for non-primary parameters."
            )
        if raw_max_m != EXACT_SIGN_FLIP_MAX_M:
            raise ValueError(
                f"CONFIRMATORY mode requires exact_max_m={EXACT_SIGN_FLIP_MAX_M}, got {raw_max_m}."
            )

    return {
        "alpha_frac": alpha_frac,
        "alpha": float(alpha_frac),
        "min_m": int(raw_min_m),
        "exact_max_m": int(raw_max_m),
        "quantization_mode": q_mode,
        "evaluation_mode": eval_mode,
        "canonical_dict": {
            "alpha": float(alpha_frac),
            "min_m": int(raw_min_m),
            "exact_max_m": int(raw_max_m),
            "quantization_mode": q_mode,
            "evaluation_mode": eval_mode,
        },
    }


def validate_enrolled_roster(enrolled_roster: Any) -> Dict[str, Any]:
    """Strictly validate external pre-locked V3 `enrolled_roster` including `protocol_lock` & attestation."""
    if not isinstance(enrolled_roster, dict):
        raise ValueError("enrolled_roster must be a dict.")
    extra_top = set(enrolled_roster.keys()) - ALLOWED_ENROLLED_ROSTER_KEYS
    if extra_top:
        raise ValueError(
            f"Unexpected/smuggled top-level keys in enrolled_roster: {sorted(extra_top)} "
            f"(all protocol parameters must live inside 'protocol_lock')."
        )
    if enrolled_roster.get("schema_version") != ENROLLED_ROSTER_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported enrolled_roster schema_version: {enrolled_roster.get('schema_version')!r}"
        )
    if not isinstance(enrolled_roster.get("evaluator_lock_id"), str) or not enrolled_roster["evaluator_lock_id"].strip():
        raise ValueError("enrolled_roster.evaluator_lock_id must be a non-empty string.")
    if enrolled_roster.get("primary_timepoint") != PRIMARY_TIMEPOINT:
        raise ValueError(f"enrolled_roster primary_timepoint must be {PRIMARY_TIMEPOINT!r}.")

    parsed_lock = validate_protocol_lock(enrolled_roster.get("protocol_lock"))

    # Verify attestation format/hash if embedded (None or False -> valid blocked state)
    att_passed, att_summary = verify_inference_validity_attestation(
        enrolled_roster.get("inference_validity_attestation")
    )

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
                _require_hex64(cell.get(hfield), f"{hfield}[{tid}]")
            expected_non_null[tid] = {
                "family_id": fid,
                "scenario_id": sid,
                "rep_id": rid,
                "weight_frac": w_frac,
                "weight": float(w_frac),
                "expected_blind_pool_sha256": str(cell["expected_blind_pool_sha256"]).lower(),
                "expected_working_obs_sha256": str(cell["expected_working_obs_sha256"]).lower(),
                "expected_potential_response_table_sha256": str(
                    cell["expected_potential_response_table_sha256"]
                ).lower(),
            }
        if w_sum != Fraction(1, 1):
            raise ValueError(
                f"Enrolled family {fid!r} weights must sum to exact 1; got {w_sum}."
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

        ncls = str(nrec.get("null_regime_classification", "PROVEN_UNINFORMATIVE_NULL"))
        if ncls not in VALID_NULL_CLASSIFICATIONS or ncls == "NON_NULL":
            raise ValueError(f"Invalid null_regime_classification for null target {tid!r}: {ncls!r}")
        ntype = nrec.get("null_regime_type")
        if ncls == "PROVEN_UNINFORMATIVE_NULL" and str(ntype) not in PROVEN_UNINFORMATIVE_NULL_TYPES:
            raise ValueError(
                f"Null target {tid!r} marked PROVEN_UNINFORMATIVE_NULL requires null_regime_type in "
                f"{sorted(PROVEN_UNINFORMATIVE_NULL_TYPES)}; got {ntype!r}."
            )

        for hfield in (
            "expected_blind_pool_sha256",
            "expected_working_obs_sha256",
            "expected_potential_response_table_sha256",
        ):
            _require_hex64(nrec.get(hfield), f"{hfield}[{tid}]")
        expected_null[tid] = {
            "family_id": fid,
            "scenario_id": sid,
            "rep_id": rid,
            "null_regime_classification": ncls,
            "null_regime_type": ntype,
            "expected_blind_pool_sha256": str(nrec["expected_blind_pool_sha256"]).lower(),
            "expected_working_obs_sha256": str(nrec["expected_working_obs_sha256"]).lower(),
            "expected_potential_response_table_sha256": str(
                nrec["expected_potential_response_table_sha256"]
            ).lower(),
        }

    return {
        "protocol_lock": parsed_lock,
        "inference_validity_passed": att_passed,
        "inference_validity_summary": att_summary,
        "non_null_by_target": expected_non_null,
        "null_by_target": expected_null,
        "all_target_ids": seen_target_ids,
        "non_null_family_ids": sorted(seen_non_null_fams),
    }


# ---------------------------------------------------------------------------
# Deep Trusted Proxy Audit Cross-Verification (Strategy/Budget/Trigger/Query/Control)
# ---------------------------------------------------------------------------
def _verify_proxy_audit_log_deep(
    proxy_audit_log: Dict[str, Any],
    all_enrolled_ids: Set[str],
    targets_by_id: Dict[str, Dict[str, Any]],
    bundles_by_id: Dict[str, Dict[str, Any]],
    expected_proxy_audit_sha256: Optional[str] = None,
) -> str:
    """Exhaustively cross-verify trusted `proxy_audit_log` against solver decisions & sealed tables."""
    if not isinstance(proxy_audit_log, dict):
        raise ValueError("proxy_audit_log must be a dict.")
    if proxy_audit_log.get("schema_version") != PROXY_AUDIT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported proxy_audit_log schema_version: {proxy_audit_log.get('schema_version')!r}"
        )

    recomp_audit_sha = compute_proxy_audit_deterministic_sha256(proxy_audit_log)
    claimed_audit_sha = proxy_audit_log.get("proxy_audit_deterministic_sha256")
    if claimed_audit_sha is None or str(claimed_audit_sha).lower() != recomp_audit_sha:
        raise ValueError(
            f"proxy_audit_log deterministic SHA-256 mismatch: "
            f"recomputed={recomp_audit_sha} != claimed={claimed_audit_sha}"
        )
    if expected_proxy_audit_sha256 is not None:
        exp_sha = _require_hex64(expected_proxy_audit_sha256, "expected_proxy_audit_sha256")
        if exp_sha != recomp_audit_sha:
            raise ValueError(
                f"proxy_audit_log SHA-256 mismatch vs expected: {recomp_audit_sha} != {exp_sha}"
            )

    policy_violations = proxy_audit_log.get("policy_violation_events")
    if not isinstance(policy_violations, list) or len(policy_violations) > 0:
        raise ValueError(
            f"Trusted proxy audit log recorded policy violation events: {policy_violations}"
        )

    srv_transcripts = proxy_audit_log.get("session_transcripts")
    srv_meta = proxy_audit_log.get("session_metadata")
    if not isinstance(srv_transcripts, dict) or not isinstance(srv_meta, dict):
        raise ValueError("proxy_audit_log missing dict 'session_transcripts' or 'session_metadata'.")
    if set(srv_transcripts.keys()) != set(srv_meta.keys()):
        raise ValueError("proxy_audit_log session_transcripts and session_metadata keys mismatch.")

    expected_session_keys: Set[str] = set()

    for tid in sorted(targets_by_id.keys()):
        t_dec = targets_by_id[tid]
        bmap = t_dec["budget_results"]
        prt = bundles_by_id[tid]["potential_response_table"]
        target_triggered = bool(t_dec.get("ambiguity_triggered", False))
        arm3_sel = bmap["Arm 3"].get("selected_candidate_id")

        for bkey in ALL_12_BUDGET_KEYS:
            bres = bmap[bkey]
            if str(bres.get("strategy")) != bkey:
                raise ValueError(f"Strategy field mismatch for {tid}:{bkey}: {bres.get('strategy')!r}")

            ctrl_status = str(bres.get("control_status", ""))
            if bkey in CONTROL_SCRAMBLE_BUDGET_KEYS:
                if ctrl_status not in ("LEGAL_SCRAMBLE", "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"):
                    raise ValueError(
                        f"Invalid control_status for {tid}:{bkey}: {ctrl_status!r}"
                    )
                if str(bres.get("scramble_status", "")) != ctrl_status:
                    raise ValueError(
                        f"control_status vs scramble_status mismatch for {tid}:{bkey}."
                    )
                if ctrl_status == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE":
                    if bres.get("selected_candidate_id") is not None:
                        raise ValueError(
                            f"Unidentifiable control {tid}:{bkey} must have selected_candidate_id=None."
                        )
            else:
                if ctrl_status != "NOT_APPLICABLE":
                    raise ValueError(
                        f"Non-control strategy {tid}:{bkey} must have control_status='NOT_APPLICABLE'."
                    )

            transcript = bres.get("query_transcript", [])
            q_used = int(bres.get("queries_used", -1))
            if q_used != len(transcript):
                raise ValueError(
                    f"queries_used ({q_used}) != len(query_transcript) ({len(transcript)}) for {tid}:{bkey}."
                )

            if bkey in NON_QUERY_BUDGET_KEYS:
                if int(bres.get("budget_K", -1)) != 0 or bres.get("triggered") is not False or q_used != 0:
                    raise ValueError(
                        f"Non-query strategy {tid}:{bkey} violated zero-query contract."
                    )
                continue

            auth_k = AUTHORITATIVE_STRATEGY_QUOTA[bkey]
            if int(bres.get("budget_K", -1)) != auth_k:
                raise ValueError(
                    f"Query strategy {tid}:{bkey} budget_K={bres.get('budget_K')} != authoritative {auth_k}."
                )
            if q_used > auth_k:
                raise ValueError(f"Query count {q_used} exceeds authoritative K={auth_k} for {tid}:{bkey}.")

            sess_key = f"{tid}::{bkey}::K={auth_k}"
            expected_session_keys.add(sess_key)
            if sess_key not in srv_transcripts:
                raise ValueError(
                    f"Missing trusted proxy audit session {sess_key!r} in proxy_audit_log."
                )
            if srv_transcripts[sess_key] != transcript:
                raise ValueError(
                    f"Solver transcript disagrees with trusted proxy audit log for {sess_key!r}."
                )

            meta = srv_meta[sess_key]
            if (
                str(meta.get("anon_target_id")) != tid
                or str(meta.get("strategy_budget_key")) != bkey
                or int(meta.get("authoritative_quota_K", -1)) != auth_k
                or int(meta.get("queries_delivered", -1)) != len(transcript)
            ):
                raise ValueError(f"Proxy session metadata mismatch for {sess_key!r}: {meta}")

            arm_triggered = bool(bres.get("triggered", False))
            if not target_triggered:
                if (
                    arm_triggered
                    or q_used != 0
                    or str(bres.get("status")) != "NOT_TRIGGERED_PARENT_ARM3"
                    or bres.get("selected_candidate_id") != arm3_sel
                ):
                    raise ValueError(
                        f"Non-triggered parent fallback violated for {tid}:{bkey}."
                    )
            else:
                if not arm_triggered:
                    raise ValueError(
                        f"Triggered target {tid} had triggered=False on query arm {bkey}."
                    )

            queried_order = [str(step["query_key"]) for step in transcript]
            if bkey in PRECOMMIT_REQUIRED_STRATEGIES:
                srv_pre = meta.get("precommitted_keys")
                sol_pre = bres.get("committed_keys_before_query")
                if not isinstance(srv_pre, list) or srv_pre != sol_pre or srv_pre != queried_order:
                    raise ValueError(
                        f"Arm 4_fixed pre-commitment audit failed for {sess_key!r}: "
                        f"proxy={srv_pre}, solver={sol_pre}, queried={queried_order}"
                    )

            for step in transcript:
                qk = str(step["query_key"])
                if qk not in prt or step["response"] != prt[qk]:
                    raise ValueError(f"Proxy transcript disagrees with sealed table for {sess_key}:{qk}.")

    extra_sessions = sorted(set(srv_transcripts.keys()) - expected_session_keys)
    if extra_sessions:
        raise ValueError(
            f"Unexpected/unauthorized extra sessions in proxy_audit_log: {extra_sessions}"
        )

    for sid, meta in srv_meta.items():
        if str(meta.get("anon_target_id")) not in all_enrolled_ids:
            raise ValueError(f"Proxy audit log contains non-enrolled target session {sid!r}.")

    return recomp_audit_sha


# ---------------------------------------------------------------------------
# End-to-End Post-Freeze Locked Evaluator (`evaluate_card9_locked`)
# ---------------------------------------------------------------------------
def evaluate_card9_locked(
    enrolled_roster: Dict[str, Any],
    solver_decisions: Dict[str, Any],
    sealed_bundles: Sequence[Dict[str, Any]],
    working_obs_by_target: Dict[str, Dict[str, Any]],
    pool_candidates_by_target: Dict[str, Sequence[Dict[str, Any]]],
    runtime_fault_records: Optional[Dict[str, Dict[str, Any]]] = None,
    proxy_audit_log: Optional[Dict[str, Any]] = None,
    expected_solver_decisions_sha256: Optional[str] = None,
    expected_evaluator_lock_sha256: Optional[str] = None,
    expected_enrolled_roster_sha256: Optional[str] = None,
    expected_utility_table_sha256: Optional[str] = None,
    expected_fault_receipt_sha256: Optional[str] = None,
    expected_proxy_audit_sha256: Optional[str] = None,
    alpha: Optional[Any] = None,
    min_m: Optional[int] = None,
    exact_max_m: Optional[int] = None,
    quantization_mode: Optional[str] = None,
    evaluation_mode: Optional[str] = None,
    inference_validity_attestation: Optional[Any] = None,
) -> Dict[str, Any]:
    """Post-freeze locked evaluator enforcing ALL A1.V3-1 / A1.V3-2 / A1.V3-4 invariants."""
    parsed_roster = validate_enrolled_roster(enrolled_roster)
    plock = parsed_roster["protocol_lock"]
    eff_alpha_frac: Fraction = plock["alpha_frac"]
    eff_min_m: int = plock["min_m"]
    eff_max_m: int = plock["exact_max_m"]
    eff_q_mode: str = plock["quantization_mode"]
    eff_eval_mode: str = plock["evaluation_mode"]

    # 1. FAIL-CLOSED on ANY caller parameter override conflicting with enrolled_roster["protocol_lock"]!
    if alpha is not None and to_exact_fraction(alpha, name="caller alpha") != eff_alpha_frac:
        raise ValueError(
            f"Caller alpha={alpha!r} conflicts with enrolled_roster.protocol_lock.alpha={eff_alpha_frac}."
        )
    if min_m is not None:
        if isinstance(min_m, bool) or not isinstance(min_m, int) or min_m != eff_min_m:
            raise ValueError(
                f"Caller min_m={min_m!r} conflicts with enrolled_roster.protocol_lock.min_m={eff_min_m}."
            )
    if exact_max_m is not None:
        if isinstance(exact_max_m, bool) or not isinstance(exact_max_m, int) or exact_max_m != eff_max_m:
            raise ValueError(
                f"Caller exact_max_m={exact_max_m!r} conflicts with enrolled_roster.protocol_lock.exact_max_m={eff_max_m}."
            )
    if quantization_mode is not None and str(quantization_mode) != eff_q_mode:
        raise ValueError(
            f"Caller quantization_mode={quantization_mode!r} conflicts with protocol_lock={eff_q_mode!r}."
        )
    if evaluation_mode is not None and str(evaluation_mode) != eff_eval_mode:
        raise ValueError(
            f"Caller evaluation_mode={evaluation_mode!r} conflicts with protocol_lock={eff_eval_mode!r}."
        )

    # Reject post-hoc caller override/injection of inference_validity_attestation
    roster_att = enrolled_roster.get("inference_validity_attestation")
    if inference_validity_attestation is not None:
        if roster_att is None:
            if inference_validity_attestation is not False:
                raise ValueError(
                    "Caller passed inference_validity_attestation not pre-bound in enrolled_roster."
                )
        elif inference_validity_attestation != roster_att:
            raise ValueError(
                "Caller-passed inference_validity_attestation conflicts with enrolled_roster."
            )

    validity_passed: bool = bool(parsed_roster["inference_validity_passed"])
    validity_summary: Dict[str, Any] = copy.deepcopy(parsed_roster["inference_validity_summary"])

    # 2. Recompute & cross-verify enrolled_roster_sha256 & evaluator_lock_sha256
    recomputed_roster_sha = compute_enrolled_roster_sha256(enrolled_roster)
    roster_claimed_sha = enrolled_roster.get("expected_enrolled_roster_sha256")
    if roster_claimed_sha is not None and str(roster_claimed_sha).lower() != recomputed_roster_sha:
        raise ValueError(
            f"enrolled_roster_sha256 mismatch vs roster claim: "
            f"recomputed={recomputed_roster_sha} != claimed={roster_claimed_sha}"
        )
    if expected_enrolled_roster_sha256 is not None:
        exp_r_sha = _require_hex64(expected_enrolled_roster_sha256, "expected_enrolled_roster_sha256")
        if exp_r_sha != recomputed_roster_sha:
            raise ValueError(
                f"enrolled_roster_sha256 mismatch vs expected: {recomputed_roster_sha} != {exp_r_sha}"
            )

    recomputed_eval_lock_sha = compute_evaluator_lock_sha256(enrolled_roster)
    roster_claimed_lock = enrolled_roster.get("expected_evaluator_lock_sha256")
    if roster_claimed_lock is not None and str(roster_claimed_lock).lower() != recomputed_eval_lock_sha:
        raise ValueError(
            f"Evaluator lock hash mismatch vs roster claim: "
            f"recomputed={recomputed_eval_lock_sha} != claimed={roster_claimed_lock}"
        )
    if expected_evaluator_lock_sha256 is not None:
        exp_el_sha = _require_hex64(expected_evaluator_lock_sha256, "expected_evaluator_lock_sha256")
        if exp_el_sha != recomputed_eval_lock_sha:
            raise ValueError(
                f"Evaluator lock hash mismatch vs expected lock: "
                f"recomputed={recomputed_eval_lock_sha} != expected={exp_el_sha}"
            )

    # 3. Enforce MANDATORY receipts in CONFIRMATORY mode (#1 §457.4)
    if eff_eval_mode == "CONFIRMATORY":
        if expected_solver_decisions_sha256 is None:
            raise ValueError("CONFIRMATORY mode requires expected_solver_decisions_sha256 receipt.")
        if proxy_audit_log is None:
            raise ValueError("CONFIRMATORY mode requires trusted proxy_audit_log.")
        if expected_utility_table_sha256 is None:
            raise ValueError("CONFIRMATORY mode requires expected_utility_table_sha256 receipt.")
        if expected_fault_receipt_sha256 is None:
            raise ValueError("CONFIRMATORY mode requires expected_fault_receipt_sha256 receipt.")

    # 4. Recompute & cross-verify solver_decisions_deterministic_payload_sha256
    if not isinstance(solver_decisions, dict) or "deterministic_payload" not in solver_decisions:
        raise ValueError("solver_decisions must contain 'deterministic_payload'.")
    det_payload = solver_decisions["deterministic_payload"]
    recomputed_solver_sha = sha256_canonical(det_payload)
    claimed_solver_sha = (solver_decisions.get("operational_metadata") or {}).get(
        "deterministic_payload_sha256"
    )
    if claimed_solver_sha is not None and str(claimed_solver_sha).lower() != recomputed_solver_sha:
        raise ValueError(
            f"solver_decisions deterministic_payload_sha256 mismatch: "
            f"recomputed={recomputed_solver_sha} != claimed={claimed_solver_sha}"
        )
    if expected_solver_decisions_sha256 is not None:
        exp_sol_sha = _require_hex64(
            expected_solver_decisions_sha256, "expected_solver_decisions_sha256"
        )
        if exp_sol_sha != recomputed_solver_sha:
            raise ValueError(
                f"solver_decisions hash mismatch vs expected freeze digest: "
                f"recomputed={recomputed_solver_sha} != expected={exp_sol_sha}"
            )

    # 5. Index & reject duplicate or unexpected targets in sealed_bundles, solver_decisions, & faults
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

    recomputed_fault_receipt_sha = compute_fault_receipt_sha256(faults)
    if expected_fault_receipt_sha256 is not None:
        exp_fault_sha = _require_hex64(expected_fault_receipt_sha256, "expected_fault_receipt_sha256")
        if exp_fault_sha != recomputed_fault_receipt_sha:
            raise ValueError(
                f"fault_receipt_sha256 mismatch: recomputed={recomputed_fault_receipt_sha} != expected={exp_fault_sha}"
            )

    recomputed_utility_table_sha = compute_utility_table_sha256(bundles_by_id)
    if expected_utility_table_sha256 is not None:
        exp_util_sha = _require_hex64(expected_utility_table_sha256, "expected_utility_table_sha256")
        if exp_util_sha != recomputed_utility_table_sha:
            raise ValueError(
                f"utility_table_sha256 mismatch: recomputed={recomputed_utility_table_sha} != expected={exp_util_sha}"
            )

    missing_solver_targets = sorted(all_enrolled_ids - set(targets_by_id.keys()))
    unexplained_missing = [tid for tid in missing_solver_targets if tid not in faults]
    if unexplained_missing:
        raise ValueError(
            f"Missing solver_decisions for enrolled target(s) without pre-locked runtime fault record: "
            f"{unexplained_missing}"
        )

    # 6. Cross-verify all cryptographic digests for EVERY enrolled target (recomputed from canonical JSON!)
    verified_digests_by_target: Dict[str, Dict[str, str]] = {}
    for tid in sorted(all_enrolled_ids):
        roster_meta = (
            parsed_roster["non_null_by_target"][tid]
            if tid in parsed_roster["non_null_by_target"]
            else parsed_roster["null_by_target"][tid]
        )
        bundle = bundles_by_id[tid]

        if (
            str(bundle["family_id"]) != roster_meta["family_id"]
            or str(bundle["scenario_id"]) != roster_meta["scenario_id"]
            or int(bundle["rep_id"]) != roster_meta["rep_id"]
        ):
            raise ValueError(f"Roster vs sealed_bundle metadata mismatch for target {tid!r}.")

        if bundle.get("ground_truth_eval_sha256") is not None:
            recomp_gt_sha = sha256_canonical(bundle["ground_truth_eval"])
            if recomp_gt_sha != str(bundle["ground_truth_eval_sha256"]).lower():
                raise ValueError(f"Per-target ground_truth_eval_sha256 mismatch for {tid!r}.")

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
        if recomp_wobs_sha != str(bundle["working_obs_sha256"]).lower():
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
        if bundle.get("blind_pool_sha256") is not None and recomp_pool_sha != str(bundle["blind_pool_sha256"]).lower():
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
            and recomp_prt_sha != str(bundle["potential_response_table_sha256"]).lower()
        ):
            raise ValueError(
                f"potential_response_table_sha256 mismatch vs sealed bundle claim for {tid!r}."
            )

        if tid in targets_by_id:
            t_dec = targets_by_id[tid]
            if str(t_dec.get("working_obs_sha256")).lower() != recomp_wobs_sha:
                raise ValueError(f"solver_decisions working_obs_sha256 mismatch for {tid!r}.")
            if str(t_dec.get("blind_pool_sha256")).lower() != recomp_pool_sha:
                raise ValueError(f"solver_decisions blind_pool_sha256 mismatch for {tid!r}.")

            bmap = t_dec.get("budget_results")
            if not isinstance(bmap, dict) or set(bmap.keys()) != set(ALL_12_BUDGET_KEYS):
                raise ValueError(
                    f"solver_decisions missing or extra budget keys for {tid!r}: "
                    f"{sorted(bmap.keys()) if isinstance(bmap, dict) else type(bmap).__name__}"
                )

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

        verified_digests_by_target[tid] = {
            "working_obs_sha256": recomp_wobs_sha,
            "blind_pool_sha256": recomp_pool_sha,
            "potential_response_table_sha256": recomp_prt_sha,
        }

    # 7. Deep cross-verification of trusted proxy_audit_log
    proxy_audit_cross_verified = False
    proxy_audit_det_sha: Optional[str] = None
    if proxy_audit_log is not None:
        proxy_audit_det_sha = _verify_proxy_audit_log_deep(
            proxy_audit_log=proxy_audit_log,
            all_enrolled_ids=all_enrolled_ids,
            targets_by_id=targets_by_id,
            bundles_by_id=bundles_by_id,
            expected_proxy_audit_sha256=expected_proxy_audit_sha256,
        )
        proxy_audit_cross_verified = True

    if eff_eval_mode == "CONFIRMATORY" and not proxy_audit_cross_verified:
        raise ValueError("CONFIRMATORY mode requires proxy_audit_cross_verified == True.")

    # 8. Assemble family records (FULL planned denominator G, ZERO missing-key -> 0.0 fabrication!)
    non_null_by_family: Dict[str, List[Dict[str, Any]]] = {
        fid: [] for fid in parsed_roster["non_null_family_ids"]
    }
    proven_null_cells_by_family: Dict[str, List[Any]] = {}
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

    if any(post_reselect_present_flags) and not all(post_reselect_present_flags):
        raise ValueError(
            "Inconsistent post_localrel_reselect availability across targets (refusing partial copy)."
        )
    post_reselect_available = len(post_reselect_present_flags) > 0 and all(post_reselect_present_flags)

    # 9. Objective tri-state (0/1/?) null-regime evaluation (proven-uninformative vs hard-alias)
    for tid, nmeta in sorted(parsed_roster["null_by_target"].items()):
        fid = nmeta["family_id"]
        ncls = nmeta["null_regime_classification"]
        if ncls == "HARD_ALIAS_STRESS":
            if tid in targets_by_id:
                arm3_abstained = not bool(targets_by_id[tid]["budget_results"]["Arm 3"]["saxs_applied"])
            else:
                arm3_abstained = False
            prev = hard_alias_family_abstained.get(fid, True)
            hard_alias_family_abstained[fid] = bool(prev and arm3_abstained)
        else:
            if tid in targets_by_id:
                fp_state: Any = 1 if bool(targets_by_id[tid]["budget_results"]["Arm 3"]["saxs_applied"]) else 0
            else:
                fp_state = "?"
            proven_null_cells_by_family.setdefault(fid, []).append(fp_state)

    proven_null_family_states = aggregate_null_family_fp_states(proven_null_cells_by_family)

    family_records = [
        {"family_id": fid, "cells": non_null_by_family[fid]}
        for fid in parsed_roster["non_null_family_ids"]
    ]

    confirmatory_allowed = bool(
        eff_eval_mode == "CONFIRMATORY" and validity_passed and proxy_audit_cross_verified
    )

    primary_gatekeeping = run_single_chain_6step_gatekeeping(
        family_records=family_records,
        timepoint=PRIMARY_TIMEPOINT,
        alpha=eff_alpha_frac,
        min_m=eff_min_m,
        exact_max_m=eff_max_m,
        inference_validity_passed=validity_passed,
        proxy_audit_cross_verified=proxy_audit_cross_verified,
        evaluation_mode=eff_eval_mode,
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

    if post_reselect_available:
        post_reselect_report: Dict[str, Any] = {
            "status": "EVALUATED",
            "comparisons": {
                f"{a} > {b}": evaluate_paired_comparison(
                    family_records,
                    a,
                    b,
                    timepoint="post_localrel_reselect",
                    alpha=eff_alpha_frac,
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
                alpha=eff_alpha_frac,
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
            alpha=eff_alpha_frac,
            min_m=eff_min_m,
            exact_max_m=eff_max_m,
        ),
        "secondary_k2_budgets": {
            "Arm 4 (K=2) > Arm 3": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 3",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=eff_alpha_frac,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            ),
            "Arm 4 (K=2) > Arm 4_fixed (K=2)": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 4_fixed (K=2)",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=eff_alpha_frac,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            ),
            "Arm 4 (K=2) > Arm 4_rand (K=2)": evaluate_paired_comparison(
                family_records,
                "Arm 4 (K=2)",
                "Arm 4_rand (K=2)",
                timepoint=PRIMARY_TIMEPOINT,
                alpha=eff_alpha_frac,
                min_m=eff_min_m,
                exact_max_m=eff_max_m,
            ),
        },
    }

    lofo = compute_lofo_sensitivity(
        family_records=family_records,
        comparisons=primary_elementary_pairs,
        timepoint=PRIMARY_TIMEPOINT,
        alpha=eff_alpha_frac,
        min_m=eff_min_m,
        exact_max_m=eff_max_m,
    )

    null_fpr = compute_null_regime_fpr_ci(proven_null_family_states, alpha=eff_alpha_frac)
    hard_alias_summary: Dict[str, Any] = {
        "equal_rg_is_uninformative": False,
        "n_hard_alias_families": len(hard_alias_family_abstained),
        "n_abstained_families": sum(1 for v in hard_alias_family_abstained.values() if v),
        "per_family_abstained": {
            fid: bool(flag) for fid, flag in sorted(hard_alias_family_abstained.items())
        },
    }

    deterministic_payload: Dict[str, Any] = {
        "schema_version": LOCKED_EVAL_SCHEMA_VERSION,
        "epistemic_label": "Real-Geometry Reference-Derived Semi-Synthetic Forward-Model Stress Benchmark",
        "primary_timepoint": PRIMARY_TIMEPOINT,
        "hpolish_used": False,
        "protocol_lock": copy.deepcopy(plock["canonical_dict"]),
        "evaluation_mode": eff_eval_mode,
        "confirmatory_allowed": confirmatory_allowed,
        "inference_validity": validity_summary,
        "enrolled_roster_sha256": recomputed_roster_sha,
        "cryptographic_bindings": {
            "recomputed_from_canonical_json": True,
            "enrolled_roster_sha256": recomputed_roster_sha,
            "evaluator_lock_sha256": recomputed_eval_lock_sha,
            "solver_decisions_deterministic_payload_sha256": recomputed_solver_sha,
            "utility_table_sha256": recomputed_utility_table_sha,
            "fault_receipt_sha256": recomputed_fault_receipt_sha,
            "proxy_audit_cross_verified": proxy_audit_cross_verified,
            "proxy_audit_deterministic_sha256": proxy_audit_det_sha,
            "per_target_verified_digests": verified_digests_by_target,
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

    det_sha = sha256_canonical(deterministic_payload)
    return {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": det_sha,
    }


# Canonical alias preserving V2 import name compatibility
evaluate_frozen_study = evaluate_card9_locked


# ---------------------------------------------------------------------------
# Standalone Trusted Evaluator CLI Entrypoint (Multi-Process Isolation, A1.6 + A1.V3-1)
# ---------------------------------------------------------------------------
def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Card #9 Stage A1 V3 Post-Freeze Locked Confirmatory Evaluator CLI"
    )
    parser.add_argument("--roster", required=True, help="Path to external enrolled_roster.json.")
    parser.add_argument("--sealed-bundles", required=True, help="Path to sealed_bundles.json.")
    parser.add_argument("--solver-decisions", required=True, help="Path to frozen solver_decisions.json.")
    parser.add_argument("--working-obs", required=True, help="Path to public working_obs_list.json.")
    parser.add_argument("--blind-pools", required=True, help="Path to public blind_pools.json.")
    parser.add_argument("--proxy-audit-log", default=None, help="Trusted proxy_audit_log.json (MANDATORY in CONFIRMATORY).")
    parser.add_argument("--runtime-fault-records", default=None, help="Optional pre-locked runtime fault records JSON.")
    parser.add_argument("--expected-solver-sha256", default=None)
    parser.add_argument("--expected-roster-sha256", default=None)
    parser.add_argument(
        "--expected-eval-lock-sha256",
        "--expected-evaluator-lock-sha256",
        dest="expected_evaluator_lock_sha256",
        default=None,
    )
    parser.add_argument("--expected-utility-table-sha256", default=None)
    parser.add_argument("--expected-fault-receipt-sha256", default=None)
    parser.add_argument("--expected-proxy-audit-sha256", default=None)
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
    faults = (
        json.loads(Path(args.runtime_fault_records).read_text(encoding="utf-8"))
        if args.runtime_fault_records
        else None
    )

    report = evaluate_card9_locked(
        enrolled_roster=roster,
        solver_decisions=solver_decisions,
        sealed_bundles=sealed_bundles,
        working_obs_by_target=wobs_by_tid,
        pool_candidates_by_target=pools_by_tid,
        runtime_fault_records=faults,
        proxy_audit_log=proxy_audit,
        expected_solver_decisions_sha256=args.expected_solver_sha256,
        expected_evaluator_lock_sha256=args.expected_evaluator_lock_sha256,
        expected_enrolled_roster_sha256=args.expected_roster_sha256,
        expected_utility_table_sha256=args.expected_utility_table_sha256,
        expected_fault_receipt_sha256=args.expected_fault_receipt_sha256,
        expected_proxy_audit_sha256=args.expected_proxy_audit_sha256,
    )

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(canonical_json_bytes(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
