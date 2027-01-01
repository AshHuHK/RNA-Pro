"""Phase 7 Track B1 V3 Hardened Post-Freeze Evaluator, Confirmatory Precondition Binding, & Exact Envelope.

Hardening upgrades over V2 (Codex #1 §457.3 #2 & Codex #2 §287 #1/#2/#4):
  1. B1.V3-1 (Locked Protocol + Full Confirmatory Precondition Binding):
       - Locked protocol fields (`alpha`, `alpha_exact`, `min_m`, `exact_max_m = 36`,
         `low_power_review_max_G = 9`) are bound INSIDE `EnrolledRoster` and included in BOTH
         `enrolled_roster_sha256` AND `report.deterministic_payload` (`0.05` vs `0.10` NEVER
         produce the same `report_sha256`; conflicting caller overrides raise `ValueError`!).
       - NEVER defaults `exposure_count=1` or `exchangeability_valid=True`!
       - Confirmatory `sole_primary_pass = True` on `TEST_SINGLE_SHOT_LOCKED_EVAL` strictly
         requires ALL 6 verified receipts/conditions (if ANY is missing, invalid, or False ->
         `sole_primary_pass = False`, `status = DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS`):
           (1) Verified `AdapterPrecheckReceipt` (`precheck_status == "PASS"`, `G_test >= 6`,
               nested-CV every-fit `>= 2` active training families),
           (2) Verified `ExposureReceipt` (`exposure_count == 1`, bound to roster/supervision/arms;
               idempotent on offline replay; `exposure_count != 1` on TEST fails closed!),
           (3) Verified `ExchangeabilityAttestation` (`valid == True`, `registry_disjointness_verified`,
               `composite_nonpositive_null_justified`, documented model premise),
           (4) Verified `LowPowerReviewReceipt` (mandatory when `6 <= G_test <= 9`: must record
               pre-unblinding `PROCEED_CONFIRMATORY`; missing or `DOWNGRADE_DESCRIPTIVE` -> False!),
           (5) Frozen Model / Signed Whole-Arm Provenance (`ArmProvenanceReceipt` + `DevRefitReceipt`
               for learned arms; signed deterministic baseline manifest + exact native-score binding
               for `B0_native`/`B0_phys` — blocking unlinked synthetic score injections!),
           (6) Exact statistical pass: `L > 0`, `m_wc >= min_m (6)`,
               `m_endpoint_actual <= exact_max_m (36)`, `p_wc <= alpha (0.05)`.
  2. B1.V3-3 (`AttestedFailureRecord` Integration):
       - Enrolled targets in `roster.attested_failures` preserve planned `G` with `U = 0.0`
         (`ATTESTED_POOL_GEN_FAILURE` / `ATTESTED_UNDELIVERED_FAILURE` -> `delta = [0, 0]`) or
         `?` (`ATTESTED_INFRA_UNKNOWN` -> `delta = [-1, +1]`, NEVER cancels!) WITHOUT requiring
         fake 10-slot pools or fake rankings. Unattested missing pools / corruption fail closed!
  3. B1.V3-5 Exact Endpoint-Actual `m` & `CONSERVATIVE_OUTER_BOUND` Semantics:
       - Explicitly tracks `m_lower_endpoint`, `m_upper_endpoint`, `m_endpoint_actual`, and
         `envelope_bound_semantics` (`EXACT_ON_PRODUCT_BOX_CONSERVATIVE_OUTER_BOUND_ON_NON_PRODUCT_JOINT_SET`).

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import bisect
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from trackb1_contract_v3 import (  # noqa: E402
    BASELINE_MODEL_IDS,
    EVAL_MODE_TEST,
    EXACT_EVAL_TAU_TIE,
    EXACT_EVAL_TAU_ZERO,
    FAILURE_CLASS_INFRA_UNKNOWN,
    FAILURE_CLASS_POOL_GEN,
    FAILURE_CLASS_UNDELIVERED,
    FIXED_POINT_SCALE,
    LEARNED_MODEL_IDS,
    LOCKED_PRIMARY_ALPHA,
    LOCKED_PRIMARY_ALPHA_FRAC,
    LOW_POWER_DECISION_DOWNGRADE,
    LOW_POWER_DECISION_PROCEED,
    LOW_POWER_REVIEW_MAX_G,
    MAX_EXACT_SIGNFLIP_M,
    MIN_ACTIVE_TRAIN_FAMILIES,
    MIN_NONZERO_BLOCKS_ALPHA_005,
    PRECHECK_STATUS_PASS,
    PRIMARY_MODEL_ID,
    PROVENANCE_FROZEN_LEARNED_MODEL,
    PROVENANCE_SIGNED_DETERMINISTIC_BASELINE,
    SCHEMA_VERSION,
    STATUS_DELIVERED,
    STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
    STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND,
    STATUS_NO_ESTIMAND,
    STATUS_RESOLVED,
    STATUS_UNDELIVERED_PHYSICAL_FAILURE,
    STATUS_UNKNOWN_UNMEASURED,
    STRICT_POOL_SIZE,
    TIE_EPSILON,
    TIMEPOINT_LOCALREL_V3,
    TIMEPOINT_RAW,
    AdapterPrecheckReceipt,
    ArmProvenanceReceipt,
    BlindTargetPool,
    DevRefitReceipt,
    EnrolledRoster,
    ExchangeabilityAttestation,
    ExposureReceipt,
    LowPowerReviewReceipt,
    NumericExactInput,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    TrackB1LeakageError,
    compute_roster_pools_digest_sha256,
    fraction_to_str,
    min_blocks_for_alpha_exact,
    parse_exact_fraction_str,
    sha256_hex_json,
    to_exact_fixed_point,
    validate_timepoint,
    verify_adapter_precheck_receipt_integrity,
    verify_arm_provenance_receipt_integrity,
    verify_dev_refit_receipt_integrity,
    verify_enrolled_roster_integrity,
    verify_exchangeability_attestation_integrity,
    verify_exposure_receipt_integrity,
    verify_low_power_review_receipt_integrity,
    verify_supervision_table_integrity,
)
from trackb1_reranker_v3 import (  # noqa: E402
    ModelPoolPrediction,
    ModelPredictionBundle,
    build_baseline_arm_provenance,
    compute_predictions_bundle_sha256,
    verify_prediction_bundle_integrity,
    verify_prediction_integrity,
)

ArmPredictionsInput = Union[ModelPredictionBundle, Sequence[ModelPoolPrediction]]

ENVELOPE_BOUND_SEMANTICS: str = (
    "EXACT_ON_PRODUCT_BOX_CONSERVATIVE_OUTER_BOUND_ON_NON_PRODUCT_JOINT_SET"
)


def _all_signed_sums_int64(vals: Sequence[int]) -> np.ndarray:
    """Enumerate all 2^k exact int64 signed sums of `vals` (caller verified overflow-free)."""
    sums = np.array([0], dtype=np.int64)
    for v in vals:
        vi = np.int64(v)
        sums = np.concatenate([sums - vi, sums + vi])
    return sums


def _all_signed_sums_pyint(vals: Sequence[int]) -> List[int]:
    """Enumerate all 2^k exact arbitrary-precision Python int signed sums of `vals`."""
    sums: List[int] = [0]
    for v in vals:
        neg = [s - v for s in sums]
        pos = [s + v for s in sums]
        sums = neg + pos
    return sums


# ---------------------------------------------------------------------------
# Exact 2^G Family Sign-Flip Permutation Test (Zero Tolerance: tau_0 = tau_tie = 0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignFlipTestResult:
    """Exact 2^G family sign-flip permutation test output (exact tau_0 = tau_tie = 0)."""

    status: str
    G_planned: int
    m_nonzero_blocks: int
    alpha: float
    alpha_exact: str
    tau_zero: int
    tau_tie: int
    fixed_point_scale: int
    max_exact_m_cap: int
    min_blocks_required: int
    p_min_two_sided: float
    p_min_one_sided: float
    resolution_pass: bool
    observed_mean_diff: Optional[float]
    observed_mean_diff_exact: Optional[str]
    p_two_sided: Optional[float]
    p_two_sided_exact: Optional[str]
    p_two_sided_frac: Optional[Fraction]
    p_one_sided_upper: Optional[float]
    p_one_sided_upper_exact: Optional[str]
    p_one_sided_upper_frac: Optional[Fraction]
    p_one_sided_lower: Optional[float]
    p_one_sided_lower_exact: Optional[str]
    p_one_sided_lower_frac: Optional[Fraction]
    n_sign_configs_evaluated: int


def exact_sign_flip_test(
    family_diffs: Sequence[NumericExactInput],
    *,
    alpha: NumericExactInput = LOCKED_PRIMARY_ALPHA,
    min_m: Optional[int] = None,
    exact_max_m: int = MAX_EXACT_SIGNFLIP_M,
) -> SignFlipTestResult:
    """Exact 2^G family sign-flip test using exact fixed-point integer arithmetic.

    ZERO adaptive tolerance (`tau_0 = 0`, `tau_tie = 0`) identically across the
    observed statistic, non-zero block count `m`, and all `2^m` sign-flip sums.
    Enforces `m <= exact_max_m <= MAX_EXACT_SIGNFLIP_M (36)` fail-closed.
    """
    if isinstance(exact_max_m, bool) or not isinstance(exact_max_m, int) or exact_max_m < 1 or exact_max_m > MAX_EXACT_SIGNFLIP_M:
        raise TrackB1ContractError(
            f"exact_max_m must be int in [1, {MAX_EXACT_SIGNFLIP_M}]; got {exact_max_m!r}"
        )
    alpha_frac = to_exact_fixed_point(alpha, field_name="alpha")
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise TrackB1ContractError(f"alpha must lie strictly in (0, 1); got {alpha!r}")
    alpha_f = float(alpha_frac)
    min_blocks_auto = min_blocks_for_alpha_exact(alpha_frac)
    if min_m is not None:
        if isinstance(min_m, bool) or not isinstance(min_m, int) or min_m < min_blocks_auto:
            raise TrackB1ContractError(
                f"min_m={min_m!r} invalid for alpha={fraction_to_str(alpha_frac)} (requires >= {min_blocks_auto})"
            )
        min_blocks_req = int(min_m)
    else:
        min_blocks_req = min_blocks_auto

    G = len(family_diffs)
    if G == 0:
        return SignFlipTestResult(
            status=STATUS_NO_ESTIMAND,
            G_planned=0,
            m_nonzero_blocks=0,
            alpha=alpha_f,
            alpha_exact=fraction_to_str(alpha_frac) or "",
            tau_zero=EXACT_EVAL_TAU_ZERO,
            tau_tie=EXACT_EVAL_TAU_TIE,
            fixed_point_scale=FIXED_POINT_SCALE,
            max_exact_m_cap=exact_max_m,
            min_blocks_required=min_blocks_req,
            p_min_two_sided=1.0,
            p_min_one_sided=1.0,
            resolution_pass=False,
            observed_mean_diff=None,
            observed_mean_diff_exact=None,
            p_two_sided=None,
            p_two_sided_exact=None,
            p_two_sided_frac=None,
            p_one_sided_upper=None,
            p_one_sided_upper_exact=None,
            p_one_sided_upper_frac=None,
            p_one_sided_lower=None,
            p_one_sided_lower_exact=None,
            p_one_sided_lower_frac=None,
            n_sign_configs_evaluated=0,
        )

    fracs = [to_exact_fixed_point(v, field_name=f"family_diffs[{i}]") for i, v in enumerate(family_diffs)]
    obs_mean_frac = sum(fracs, Fraction(0, 1)) / G
    obs_mean_f = float(obs_mean_frac)
    obs_mean_clean = 0.0 if obs_mean_f == 0.0 else obs_mean_f

    denom_lcm = 1
    for fr in fracs:
        denom_lcm = math.lcm(denom_lcm, fr.denominator)
    ints = [int(fr * denom_lcm) for fr in fracs]

    nonzero = [x for x in ints if x != 0]
    m = len(nonzero)

    if m == 0:
        one = Fraction(1, 1)
        return SignFlipTestResult(
            status=STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND,
            G_planned=G,
            m_nonzero_blocks=0,
            alpha=alpha_f,
            alpha_exact=fraction_to_str(alpha_frac) or "",
            tau_zero=EXACT_EVAL_TAU_ZERO,
            tau_tie=EXACT_EVAL_TAU_TIE,
            fixed_point_scale=FIXED_POINT_SCALE,
            max_exact_m_cap=exact_max_m,
            min_blocks_required=min_blocks_req,
            p_min_two_sided=1.0,
            p_min_one_sided=1.0,
            resolution_pass=False,
            observed_mean_diff=0.0,
            observed_mean_diff_exact="0/1",
            p_two_sided=1.0,
            p_two_sided_exact="1/1",
            p_two_sided_frac=one,
            p_one_sided_upper=1.0,
            p_one_sided_upper_exact="1/1",
            p_one_sided_upper_frac=one,
            p_one_sided_lower=1.0,
            p_one_sided_lower_exact="1/1",
            p_one_sided_lower_frac=one,
            n_sign_configs_evaluated=1,
        )

    if m > exact_max_m:
        raise TrackB1ContractError(
            f"m={m} exceeds exact sign-flip enumeration cap exact_max_m={exact_max_m} "
            "(fail closed; never silently drop families)"
        )

    total_configs = 1 << m
    p_min_two_frac = min(Fraction(1, 1), Fraction(2, total_configs))
    p_min_one_frac = Fraction(1, total_configs)
    resolution_pass = (m >= min_blocks_req) and (p_min_two_frac <= alpha_frac)

    t_obs = sum(nonzero)
    abs_sum = sum(abs(v) for v in nonzero)
    m1 = m // 2
    left = nonzero[:m1]
    right = nonzero[m1:]

    if abs_sum < (1 << 61):
        A_arr = np.sort(_all_signed_sums_int64(left))
        B_arr = _all_signed_sums_int64(right)
        len_A = int(A_arr.shape[0])
        t_obs_64 = np.int64(t_obs)

        idx_u = np.searchsorted(A_arr, t_obs_64 - B_arr, side="left")
        cnt_upper = int(np.sum(len_A - idx_u))

        idx_l = np.searchsorted(A_arr, t_obs_64 - B_arr, side="right")
        cnt_lower = int(np.sum(idx_l))

        if t_obs == 0:
            cnt_two = total_configs
        else:
            theta_64 = np.int64(abs(t_obs))
            idx_hi = np.searchsorted(A_arr, theta_64 - B_arr, side="left")
            idx_lo = np.searchsorted(A_arr, -theta_64 - B_arr, side="right")
            cnt_two = int(np.sum(len_A - idx_hi)) + int(np.sum(idx_lo))
    else:
        A_list = _all_signed_sums_pyint(left)
        A_list.sort()
        B_list = _all_signed_sums_pyint(right)
        len_A = len(A_list)

        cnt_upper = 0
        cnt_lower = 0
        for b in B_list:
            target = t_obs - b
            cnt_upper += len_A - bisect.bisect_left(A_list, target)
            cnt_lower += bisect.bisect_right(A_list, target)

        if t_obs == 0:
            cnt_two = total_configs
        else:
            theta = abs(t_obs)
            cnt_two = 0
            for b in B_list:
                cnt_two += len_A - bisect.bisect_left(A_list, theta - b)
                cnt_two += bisect.bisect_right(A_list, -theta - b)

    if cnt_two > total_configs or cnt_upper > total_configs or cnt_lower > total_configs:
        raise TrackB1IntegrityError("Internal exact sign-flip count exceeded 2^m")

    p_two_frac = Fraction(cnt_two, total_configs)
    p_up_frac = Fraction(cnt_upper, total_configs)
    p_lo_frac = Fraction(cnt_lower, total_configs)

    status = STATUS_RESOLVED if resolution_pass else STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND
    return SignFlipTestResult(
        status=status,
        G_planned=G,
        m_nonzero_blocks=m,
        alpha=alpha_f,
        alpha_exact=fraction_to_str(alpha_frac) or "",
        tau_zero=EXACT_EVAL_TAU_ZERO,
        tau_tie=EXACT_EVAL_TAU_TIE,
        fixed_point_scale=FIXED_POINT_SCALE,
        max_exact_m_cap=exact_max_m,
        min_blocks_required=min_blocks_req,
        p_min_two_sided=float(p_min_two_frac),
        p_min_one_sided=float(p_min_one_frac),
        resolution_pass=resolution_pass,
        observed_mean_diff=obs_mean_clean,
        observed_mean_diff_exact=fraction_to_str(obs_mean_frac),
        p_two_sided=float(p_two_frac),
        p_two_sided_exact=fraction_to_str(p_two_frac),
        p_two_sided_frac=p_two_frac,
        p_one_sided_upper=float(p_up_frac),
        p_one_sided_upper_exact=fraction_to_str(p_up_frac),
        p_one_sided_upper_frac=p_up_frac,
        p_one_sided_lower=float(p_lo_frac),
        p_one_sided_lower_exact=fraction_to_str(p_lo_frac),
        p_one_sided_lower_frac=p_lo_frac,
        n_sign_configs_evaluated=total_configs,
    )


@dataclass(frozen=True)
class CompatibleSignFlipEnvelope:
    """Exact p-value envelope over product box (and CONSERVATIVE_OUTER_BOUND on non-product sets)."""

    status: str
    envelope_bound_semantics: str
    G_planned: int
    alpha: float
    alpha_exact: str
    tau_zero: int
    tau_tie: int
    fixed_point_scale: int
    exact_max_m_cap: int
    min_blocks_required: int
    m_guaranteed_nonzero: int
    m_at_worst_case: int
    m_lower_endpoint: int
    m_upper_endpoint: int
    m_endpoint_actual: int
    endpoint_m_within_cap: bool
    resolution_pass_worst_case: bool
    p_two_sided_best: Optional[float]
    p_two_sided_worst: Optional[float]
    p_two_sided_best_exact: Optional[str]
    p_two_sided_worst_exact: Optional[str]
    p_two_sided_best_frac: Optional[Fraction]
    p_two_sided_worst_frac: Optional[Fraction]
    p_one_sided_upper_best: Optional[float]
    p_one_sided_upper_worst: Optional[float]
    p_one_sided_upper_best_exact: Optional[str]
    p_one_sided_upper_worst_exact: Optional[str]
    zero_is_compatible: bool
    lower_corner_test: SignFlipTestResult
    upper_corner_test: SignFlipTestResult


def evaluate_compatible_sign_flip_envelope(
    fam_L: Sequence[NumericExactInput],
    fam_H: Sequence[NumericExactInput],
    *,
    alpha: NumericExactInput = LOCKED_PRIMARY_ALPHA,
    min_m: Optional[int] = None,
    exact_max_m: int = MAX_EXACT_SIGNFLIP_M,
) -> CompatibleSignFlipEnvelope:
    """Compute exact product-box sign-flip p-value envelope (`tau_0 = tau_tie = 0`).

    - Exact over product box `prod_f [fam_L[f], fam_H[f]]`; `CONSERVATIVE_OUTER_BOUND`
      for any non-product joint compatible set or discrete subset of `[0, 1]`.
    - Non-strict `p_two_sided_best <= p_two_sided_worst` always (equal on e.g. 6 equal
      positive vectors where both equal `1/32`).
    - Checks `m_endpoint_actual = max(m_lower_endpoint, m_upper_endpoint) <= exact_max_m`.
    """
    if len(fam_L) != len(fam_H):
        raise TrackB1ContractError(
            f"Length mismatch: len(fam_L)={len(fam_L)} != len(fam_H)={len(fam_H)}"
        )

    alpha_frac = to_exact_fixed_point(alpha, field_name="alpha")
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise TrackB1ContractError(f"alpha must lie strictly in (0, 1); got {alpha!r}")

    G = len(fam_L)
    if G == 0:
        res_empty = exact_sign_flip_test([], alpha=alpha_frac, min_m=min_m, exact_max_m=exact_max_m)
        return CompatibleSignFlipEnvelope(
            status=STATUS_NO_ESTIMAND,
            envelope_bound_semantics=ENVELOPE_BOUND_SEMANTICS,
            G_planned=0,
            alpha=float(alpha_frac),
            alpha_exact=fraction_to_str(alpha_frac) or "",
            tau_zero=EXACT_EVAL_TAU_ZERO,
            tau_tie=EXACT_EVAL_TAU_TIE,
            fixed_point_scale=FIXED_POINT_SCALE,
            exact_max_m_cap=exact_max_m,
            min_blocks_required=res_empty.min_blocks_required,
            m_guaranteed_nonzero=0,
            m_at_worst_case=0,
            m_lower_endpoint=0,
            m_upper_endpoint=0,
            m_endpoint_actual=0,
            endpoint_m_within_cap=True,
            resolution_pass_worst_case=False,
            p_two_sided_best=None,
            p_two_sided_worst=None,
            p_two_sided_best_exact=None,
            p_two_sided_worst_exact=None,
            p_two_sided_best_frac=None,
            p_two_sided_worst_frac=None,
            p_one_sided_upper_best=None,
            p_one_sided_upper_worst=None,
            p_one_sided_upper_best_exact=None,
            p_one_sided_upper_worst_exact=None,
            zero_is_compatible=False,
            lower_corner_test=res_empty,
            upper_corner_test=res_empty,
        )

    L_q = [to_exact_fixed_point(v, field_name=f"fam_L[{i}]") for i, v in enumerate(fam_L)]
    H_q = [to_exact_fixed_point(v, field_name=f"fam_H[{i}]") for i, v in enumerate(fam_H)]
    for idx, (lo, hi) in enumerate(zip(L_q, H_q)):
        if lo > hi:
            raise TrackB1IntegrityError(
                f"Invalid bound order on family {idx}: fam_L={lo} > fam_H={hi}"
            )

    res_L = exact_sign_flip_test(L_q, alpha=alpha_frac, min_m=min_m, exact_max_m=exact_max_m)
    res_H = exact_sign_flip_test(H_q, alpha=alpha_frac, min_m=min_m, exact_max_m=exact_max_m)

    sum_L = sum(L_q, Fraction(0, 1))
    sum_H = sum(H_q, Fraction(0, 1))

    m_guaranteed = sum(1 for lo, hi in zip(L_q, H_q) if (lo > 0 or hi < 0))
    m_lo_ep = int(res_L.m_nonzero_blocks)
    m_hi_ep = int(res_H.m_nonzero_blocks)
    m_ep_actual = max(m_lo_ep, m_hi_ep)
    ep_within_cap = m_ep_actual <= exact_max_m

    p_up_best_frac = res_H.p_one_sided_upper_frac
    p_up_worst_frac = res_L.p_one_sided_upper_frac
    if p_up_best_frac is None or p_up_worst_frac is None:
        raise TrackB1IntegrityError("Non-empty envelope unexpectedly produced None upper p-value")
    if p_up_best_frac > p_up_worst_frac:
        raise TrackB1IntegrityError(
            f"Upper-tail monotonicity invariant violated: best={p_up_best_frac} > worst={p_up_worst_frac}"
        )

    if res_L.p_two_sided_frac is None or res_H.p_two_sided_frac is None:
        raise TrackB1IntegrityError("Non-empty envelope unexpectedly produced None two-sided p-value")

    if sum_L > 0:
        zero_compat = False
        p_two_best_frac = res_H.p_two_sided_frac
        p_two_worst_frac = res_L.p_two_sided_frac
    elif sum_H < 0:
        zero_compat = False
        p_two_best_frac = res_L.p_two_sided_frac
        p_two_worst_frac = res_H.p_two_sided_frac
    else:
        zero_compat = True
        p_two_worst_frac = Fraction(1, 1)
        p_two_best_frac = min(res_L.p_two_sided_frac, res_H.p_two_sided_frac)

    if p_two_best_frac > p_two_worst_frac:
        raise TrackB1IntegrityError(
            f"Two-sided monotonicity invariant violated: best={p_two_best_frac} > worst={p_two_worst_frac}"
        )

    m_worst = int(m_guaranteed)
    res_pass_worst = m_worst >= res_L.min_blocks_required
    status = STATUS_RESOLVED if res_pass_worst else STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND

    return CompatibleSignFlipEnvelope(
        status=status,
        envelope_bound_semantics=ENVELOPE_BOUND_SEMANTICS,
        G_planned=G,
        alpha=float(alpha_frac),
        alpha_exact=fraction_to_str(alpha_frac) or "",
        tau_zero=EXACT_EVAL_TAU_ZERO,
        tau_tie=EXACT_EVAL_TAU_TIE,
        fixed_point_scale=FIXED_POINT_SCALE,
        exact_max_m_cap=exact_max_m,
        min_blocks_required=res_L.min_blocks_required,
        m_guaranteed_nonzero=m_worst,
        m_at_worst_case=m_worst,
        m_lower_endpoint=m_lo_ep,
        m_upper_endpoint=m_hi_ep,
        m_endpoint_actual=m_ep_actual,
        endpoint_m_within_cap=ep_within_cap,
        resolution_pass_worst_case=bool(res_pass_worst),
        p_two_sided_best=float(p_two_best_frac),
        p_two_sided_worst=float(p_two_worst_frac),
        p_two_sided_best_exact=fraction_to_str(p_two_best_frac),
        p_two_sided_worst_exact=fraction_to_str(p_two_worst_frac),
        p_two_sided_best_frac=p_two_best_frac,
        p_two_sided_worst_frac=p_two_worst_frac,
        p_one_sided_upper_best=float(p_up_best_frac),
        p_one_sided_upper_worst=float(p_up_worst_frac),
        p_one_sided_upper_best_exact=fraction_to_str(p_up_best_frac),
        p_one_sided_upper_worst_exact=fraction_to_str(p_up_worst_frac),
        zero_is_compatible=zero_compat,
        lower_corner_test=res_L,
        upper_corner_test=res_H,
    )


# ---------------------------------------------------------------------------
# Hardened Post-Freeze Shared-Pool Evaluator (B1.V3-1 & B1.V3-3)
# ---------------------------------------------------------------------------


def _slot_supervision_at_timepoint(
    sup: TargetSupervisionRecord,
    slot_id: int,
    *,
    timepoint: str,
) -> Tuple[str, Optional[float], Optional[str]]:
    rec = sup.slots[slot_id]
    if timepoint == TIMEPOINT_RAW:
        return rec.raw_status, rec.raw_pr_dockq, rec.raw_delivery_event_id
    if timepoint == TIMEPOINT_LOCALREL_V3:
        if rec.localrel_status is None:
            return STATUS_UNKNOWN_UNMEASURED, None, None
        return rec.localrel_status, rec.localrel_pr_dockq, rec.localrel_delivery_event_id
    raise TrackB1ContractError(f"Invalid timepoint `{timepoint}`")


def _effective_arm_slot_status_and_utility(
    pred: ModelPoolPrediction,
    sup: TargetSupervisionRecord,
    slot_id: int,
    *,
    timepoint: str,
) -> Tuple[str, Optional[float], bool]:
    """Resolve effective status & utility for one arm at `slot_id`, flagging arm-specific override."""
    sup_st, sup_u, _ = _slot_supervision_at_timepoint(sup, slot_id, timepoint=timepoint)
    if pred.arm_slot_status_overrides is not None and pred.arm_slot_status_overrides[slot_id] is not None:
        ov = pred.arm_slot_status_overrides[slot_id]
        if ov == STATUS_UNDELIVERED_PHYSICAL_FAILURE:
            return STATUS_UNDELIVERED_PHYSICAL_FAILURE, 0.0, True
        if ov == STATUS_UNKNOWN_UNMEASURED:
            return STATUS_UNKNOWN_UNMEASURED, None, True
        if ov == STATUS_DELIVERED:
            if sup_st != STATUS_DELIVERED or sup_u is None:
                raise TrackB1IntegrityError(
                    f"Arm override cannot fabricate DELIVERED utility on `{pred.target_id}` slot {slot_id}"
                )
            return sup_st, sup_u, True
    return sup_st, sup_u, False


def _utility_bounds_exact(status: str, value: Optional[float]) -> Tuple[Fraction, Fraction]:
    if status == STATUS_DELIVERED:
        if value is None:
            raise TrackB1IntegrityError("DELIVERED slot missing numeric utility")
        q = to_exact_fixed_point(float(value), field_name="utility")
        if q < 0 or q > 1:
            raise TrackB1IntegrityError(f"DELIVERED utility out of [0, 1]: {q}")
        return q, q
    if status == STATUS_UNDELIVERED_PHYSICAL_FAILURE:
        return Fraction(0, 1), Fraction(0, 1)
    if status == STATUS_UNKNOWN_UNMEASURED:
        return Fraction(0, 1), Fraction(1, 1)
    raise TrackB1ContractError(f"Unknown delivery status `{status}`")


def _oracle_bounds_for_target_exact(
    sup: TargetSupervisionRecord,
    *,
    timepoint: str,
) -> Tuple[Fraction, Fraction]:
    lo_max = Fraction(0, 1)
    hi_max = Fraction(0, 1)
    for s in range(STRICT_POOL_SIZE):
        st, val, _ = _slot_supervision_at_timepoint(sup, s, timepoint=timepoint)
        lo, hi = _utility_bounds_exact(st, val)
        if lo > lo_max:
            lo_max = lo
        if hi > hi_max:
            hi_max = hi
    return lo_max, hi_max


def _target_valid_pair_count(
    sup: TargetSupervisionRecord,
    *,
    timepoint: str,
    tie_eps: float = TIE_EPSILON,
) -> int:
    vals: List[float] = []
    for s in range(STRICT_POOL_SIZE):
        _, u, _ = _slot_supervision_at_timepoint(sup, s, timepoint=timepoint)
        if u is not None:
            vals.append(float(u))
    cnt = 0
    for i in range(len(vals)):
        for j in range(len(vals)):
            if i != j and vals[i] - vals[j] > tie_eps:
                cnt += 1
    return cnt


def _unpack_and_verify_arm_predictions(
    arm_input: ArmPredictionsInput,
    *,
    arm_label: str,
    enrolled_roster: EnrolledRoster,
    timepoint: str,
    expected_predictions_sha256: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, ModelPoolPrediction], str]:
    """Verify every prediction in an arm (bundle or sequence) and recompute arm predictions_sha256."""
    if isinstance(arm_input, ModelPredictionBundle):
        verify_prediction_bundle_integrity(arm_input)
        if arm_input.roster_sha256 != enrolled_roster.roster_sha256:
            raise TrackB1IntegrityError(
                f"{arm_label} bundle roster_sha256 `{arm_input.roster_sha256}` != "
                f"enrolled_roster `{enrolled_roster.roster_sha256}`"
            )
        if arm_input.partition != enrolled_roster.partition:
            raise TrackB1IntegrityError(
                f"{arm_label} bundle partition `{arm_input.partition}` != "
                f"enrolled_roster `{enrolled_roster.partition}`"
            )
        if arm_input.scoring_timepoint != timepoint:
            raise TrackB1IntegrityError(
                f"{arm_label} bundle timepoint `{arm_input.scoring_timepoint}` != expected `{timepoint}`"
            )
        preds_list = list(arm_input.predictions)
        declared_model_id: Optional[str] = arm_input.model_id
        bundle_sha: Optional[str] = arm_input.predictions_sha256
    else:
        if not isinstance(arm_input, (list, tuple)):
            raise TrackB1ContractError(
                f"{arm_label} predictions must be ModelPredictionBundle or sequence; got {type(arm_input).__name__}"
            )
        preds_list = list(arm_input)
        declared_model_id = None
        bundle_sha = None

    pred_map: Dict[str, ModelPoolPrediction] = {}
    seen_models: set[str] = set()
    for pr in preds_list:
        verify_prediction_integrity(pr)
        if pr.partition != enrolled_roster.partition:
            raise TrackB1IntegrityError(
                f"{arm_label} prediction `{pr.target_id}` partition `{pr.partition}` != "
                f"roster `{enrolled_roster.partition}`"
            )
        if pr.scoring_timepoint != timepoint:
            raise TrackB1IntegrityError(
                f"{arm_label} prediction `{pr.target_id}` timepoint `{pr.scoring_timepoint}` != `{timepoint}`"
            )
        if pr.target_id in pred_map:
            raise TrackB1ContractError(f"Duplicate {arm_label} prediction for `{pr.target_id}`")
        pred_map[pr.target_id] = pr
        seen_models.add(pr.model_id)

    if len(seen_models) > 1:
        raise TrackB1ContractError(f"Mixed {arm_label} model_ids: {sorted(seen_models)}")
    model_id = next(iter(seen_models)) if seen_models else declared_model_id

    recomputed_sha = compute_predictions_bundle_sha256(
        schema_version=SCHEMA_VERSION,
        model_id=model_id or "EMPTY",
        partition=enrolled_roster.partition,
        scoring_timepoint=timepoint,
        roster_sha256=enrolled_roster.roster_sha256,
        predictions=preds_list,
    )
    if bundle_sha is not None and recomputed_sha != bundle_sha:
        raise TrackB1IntegrityError(
            f"{arm_label} recomputed predictions_sha256 `{recomputed_sha}` != bundle `{bundle_sha}`"
        )
    if expected_predictions_sha256 is not None and recomputed_sha != expected_predictions_sha256:
        raise TrackB1IntegrityError(
            f"{arm_label} recomputed predictions_sha256 `{recomputed_sha}` != "
            f"expected `{expected_predictions_sha256}`"
        )
    return model_id, pred_map, recomputed_sha


def _verify_single_arm_provenance(
    *,
    arm_label: str,
    model_id: str,
    pred_map: Mapping[str, ModelPoolPrediction],
    bundle_sha: str,
    enrolled_roster: EnrolledRoster,
    roster_pools_digest: str,
    timepoint: str,
    arm_provenance: Optional[ArmProvenanceReceipt],
    dev_refit_receipt: Optional[DevRefitReceipt],
    blind_pools_for_baseline_recheck: Optional[Sequence[BlindTargetPool]],
) -> Tuple[bool, Optional[str], List[str]]:
    """Verify frozen model / signed baseline provenance for one evaluated arm."""
    unmet: List[str] = []
    if arm_provenance is None:
        unmet.append(f"{arm_label.upper()}_PROVENANCE_RECEIPT_MISSING")
        return False, None, unmet

    verify_arm_provenance_receipt_integrity(arm_provenance)
    if arm_provenance.enrolled_roster_sha256 != enrolled_roster.roster_sha256:
        raise TrackB1IntegrityError(
            f"{arm_label} ArmProvenanceReceipt enrolled_roster_sha256 mismatch"
        )
    if arm_provenance.model_id != model_id:
        raise TrackB1IntegrityError(
            f"{arm_label} ArmProvenanceReceipt model_id `{arm_provenance.model_id}` != `{model_id}`"
        )
    if arm_provenance.scoring_timepoint != timepoint:
        raise TrackB1IntegrityError(
            f"{arm_label} ArmProvenanceReceipt scoring_timepoint `{arm_provenance.scoring_timepoint}` != `{timepoint}`"
        )
    if arm_provenance.blind_pools_digest_sha256 != roster_pools_digest:
        raise TrackB1IntegrityError(
            f"{arm_label} ArmProvenanceReceipt blind_pools_digest_sha256 disagrees with enrolled roster"
        )
    if arm_provenance.predictions_sha256 != bundle_sha:
        raise TrackB1IntegrityError(
            f"{arm_label} ArmProvenanceReceipt predictions_sha256 disagrees with evaluated predictions"
        )

    if model_id in LEARNED_MODEL_IDS:
        if arm_provenance.provenance_kind != PROVENANCE_FROZEN_LEARNED_MODEL:
            unmet.append(f"{arm_label.upper()}_LEARNED_ARM_WRONG_PROVENANCE_KIND")
            return False, arm_provenance.receipt_sha256, unmet
        if dev_refit_receipt is None:
            unmet.append(f"{arm_label.upper()}_DEV_REFIT_RECEIPT_MISSING")
            return False, arm_provenance.receipt_sha256, unmet
        verify_dev_refit_receipt_integrity(dev_refit_receipt)
        if dev_refit_receipt.model_id != model_id:
            raise TrackB1IntegrityError(
                f"{arm_label} DevRefitReceipt model_id `{dev_refit_receipt.model_id}` != `{model_id}`"
            )
        if dev_refit_receipt.model_sha256 != arm_provenance.model_sha256:
            raise TrackB1IntegrityError(
                f"{arm_label} DevRefitReceipt model_sha256 != ArmProvenanceReceipt.model_sha256"
            )
        if dev_refit_receipt.receipt_sha256 != arm_provenance.dev_refit_receipt_sha256:
            raise TrackB1IntegrityError(
                f"{arm_label} DevRefitReceipt receipt_sha256 != ArmProvenanceReceipt.dev_refit_receipt_sha256"
            )
        if dev_refit_receipt.dev_roster_sha256 != arm_provenance.dev_roster_sha256:
            raise TrackB1IntegrityError(
                f"{arm_label} DevRefitReceipt dev_roster_sha256 != ArmProvenanceReceipt.dev_roster_sha256"
            )
        if not dev_refit_receipt.single_refit_verified:
            unmet.append(f"{arm_label.upper()}_SINGLE_REFIT_NOT_VERIFIED")
        if dev_refit_receipt.min_inner_train_fit_active_families < MIN_ACTIVE_TRAIN_FAMILIES:
            unmet.append(f"{arm_label.upper()}_DEV_REFIT_INNER_FIT_LT_2_FAMILIES")
        for tid, pr in pred_map.items():
            if pr.source_model_sha256 is None:
                unmet.append(f"{arm_label.upper()}_UNLINKED_PREDICTION_MISSING_MODEL_SHA:{tid}")
                break
            if pr.source_model_sha256 != dev_refit_receipt.model_sha256:
                raise TrackB1IntegrityError(
                    f"{arm_label} prediction `{tid}` source_model_sha256 != DevRefitReceipt.model_sha256"
                )
        return (len(unmet) == 0), arm_provenance.receipt_sha256, unmet

    if model_id in BASELINE_MODEL_IDS:
        if arm_provenance.provenance_kind != PROVENANCE_SIGNED_DETERMINISTIC_BASELINE:
            unmet.append(f"{arm_label.upper()}_BASELINE_WRONG_PROVENANCE_KIND")
            return False, arm_provenance.receipt_sha256, unmet
        for tid, pr in pred_map.items():
            if pr.source_model_sha256 is not None:
                raise TrackB1IntegrityError(
                    f"{arm_label} baseline prediction `{tid}` illegally carries source_model_sha256"
                )
            if model_id == "B0_native" and pr.scores != pr.native_ranking_scores:
                raise TrackB1IntegrityError(
                    f"{arm_label} B0_native prediction `{tid}` scores != native_ranking_scores "
                    "(unlinked synthetic score injection blocked!)"
                )
        if blind_pools_for_baseline_recheck is not None:
            recomp_bundle, _ = build_baseline_arm_provenance(
                model_id=model_id,
                blind_pools=blind_pools_for_baseline_recheck,
                enrolled_roster=enrolled_roster,
                scoring_timepoint=timepoint,
            )
            if recomp_bundle.predictions_sha256 != bundle_sha:
                raise TrackB1IntegrityError(
                    f"{arm_label} `{model_id}` live recomputation SHA `{recomp_bundle.predictions_sha256}` "
                    f"!= evaluated bundle SHA `{bundle_sha}`"
                )
        return (len(unmet) == 0), arm_provenance.receipt_sha256, unmet

    unmet.append(f"{arm_label.upper()}_UNKNOWN_MODEL_ID:{model_id}")
    return False, arm_provenance.receipt_sha256, unmet


@dataclass(frozen=True)
class PairwiseComparisonReport:
    """Complete post-freeze comparison `candidate_model - baseline_model` on shared S=10 pool."""

    schema_version: str
    status: str
    eval_mode: str
    confirmatory_test_claim_allowed: bool
    exposure_count: Optional[int]
    roster_sha256: str
    supervision_table_sha256: str
    candidate_predictions_sha256: str
    baseline_predictions_sha256: str
    candidate_model_id: str
    baseline_model_id: str
    timepoint: str
    is_primary_comparison: bool
    is_primary_timepoint: bool
    regret_equivalence_note: str
    locked_protocol: Mapping[str, Any]
    G_planned_families: int
    N_planned_targets: int
    n_attested_failure_targets_preserved: int
    n_zero_valid_pair_targets_preserved: int
    n_zero_valid_pair_families_preserved: int
    delta_utility_point: Optional[float]
    delta_utility_L: Optional[float]
    delta_utility_H: Optional[float]
    delta_utility_L_exact: Optional[str]
    delta_utility_H_exact: Optional[str]
    candidate_utility_L: Optional[float]
    candidate_utility_H: Optional[float]
    baseline_utility_L: Optional[float]
    baseline_utility_H: Optional[float]
    oracle_utility_L: Optional[float]
    oracle_utility_H: Optional[float]
    regret_reduction_L: Optional[float]
    regret_reduction_H: Optional[float]
    status_counts_candidate: Mapping[str, int]
    status_counts_baseline: Mapping[str, int]
    n_shared_slot_ties: int
    n_shared_unknown_slot_cancellations: int
    attested_failures_summary: Tuple[Dict[str, Any], ...]
    family_breakdown: Tuple[Dict[str, Any], ...]
    sign_flip_envelope: CompatibleSignFlipEnvelope
    preconditions_audit: Mapping[str, Any]
    primary_pass_gate: Mapping[str, Any]
    deterministic_payload: Mapping[str, Any]
    report_sha256: str


def evaluate_model_comparison(
    candidate_preds: ArmPredictionsInput,
    baseline_preds: ArmPredictionsInput,
    supervision: SupervisionTable,
    *,
    enrolled_roster: EnrolledRoster,
    timepoint: str = TIMEPOINT_RAW,
    alpha: Optional[NumericExactInput] = None,
    min_m: Optional[int] = None,
    exact_max_m: Optional[int] = None,
    low_power_review_max_G: Optional[int] = None,
    precheck_receipt: Optional[AdapterPrecheckReceipt] = None,
    exposure_receipt: Optional[ExposureReceipt] = None,
    exchangeability_attestation: Optional[ExchangeabilityAttestation] = None,
    low_power_review_receipt: Optional[LowPowerReviewReceipt] = None,
    candidate_arm_provenance: Optional[ArmProvenanceReceipt] = None,
    baseline_arm_provenance: Optional[ArmProvenanceReceipt] = None,
    candidate_dev_refit_receipt: Optional[DevRefitReceipt] = None,
    baseline_dev_refit_receipt: Optional[DevRefitReceipt] = None,
    blind_pools_for_baseline_recheck: Optional[Sequence[BlindTargetPool]] = None,
    expected_candidate_predictions_sha256: Optional[str] = None,
    expected_baseline_predictions_sha256: Optional[str] = None,
) -> PairwiseComparisonReport:
    """Hardened V3 post-freeze evaluation of `candidate_model - baseline_model` on shared S=10 pool.

    Enforces ALL V2 protections PLUS ALL V3 confirmatory precondition & protocol bindings:
      - Locked protocol (`alpha`, `min_m`, `exact_max_m`, `low_power_review_max_G`) read from
        `EnrolledRoster` and embedded in `deterministic_payload` & `report_sha256`; conflicting
        caller overrides raise `ValueError` (`TrackB1ContractError`) immediately!
      - NEVER defaults `exposure_count=1` or `exchangeability_valid=True`!
      - Confirmatory `sole_primary_pass=True` on `TEST_SINGLE_SHOT_LOCKED_EVAL` requires ALL 6
        verified preconditions/receipts (`precheck_receipt`, `exposure_receipt`,
        `exchangeability_attestation`, `low_power_review_receipt` when `6 <= G <= 9`,
        signed whole-arm provenance + `DevRefitReceipt`, and exact statistical pass).
        Missing/unmet preconditions -> `sole_primary_pass=False` and
        `status = DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS`.
      - Supports `AttestedFailureRecord`s preserving `G` without fake 10-slot pools.
    """
    validate_timepoint(timepoint)
    verify_enrolled_roster_integrity(enrolled_roster)
    verify_supervision_table_integrity(supervision)

    # 1. Enforce Locked Protocol from EnrolledRoster (Reject ANY conflicting caller override!)
    roster_alpha_frac = parse_exact_fraction_str(enrolled_roster.alpha_exact, "enrolled_roster.alpha_exact")
    if alpha is not None:
        caller_alpha_frac = to_exact_fixed_point(alpha, field_name="alpha")
        if caller_alpha_frac != roster_alpha_frac:
            raise TrackB1ContractError(
                f"Conflicting caller alpha override `{fraction_to_str(caller_alpha_frac)}` "
                f"disagrees with EnrolledRoster locked alpha `{enrolled_roster.alpha_exact}`"
            )
    if min_m is not None:
        if isinstance(min_m, bool) or not isinstance(min_m, int) or min_m != enrolled_roster.min_m:
            raise TrackB1ContractError(
                f"Conflicting caller min_m override `{min_m!r}` disagrees with EnrolledRoster locked min_m={enrolled_roster.min_m}"
            )
    if exact_max_m is not None:
        if isinstance(exact_max_m, bool) or not isinstance(exact_max_m, int) or exact_max_m != enrolled_roster.exact_max_m:
            raise TrackB1ContractError(
                f"Conflicting caller exact_max_m override `{exact_max_m!r}` disagrees with "
                f"EnrolledRoster locked exact_max_m={enrolled_roster.exact_max_m}"
            )
    if low_power_review_max_G is not None:
        if (
            isinstance(low_power_review_max_G, bool)
            or not isinstance(low_power_review_max_G, int)
            or low_power_review_max_G != enrolled_roster.low_power_review_max_G
        ):
            raise TrackB1ContractError(
                f"Conflicting caller low_power_review_max_G override `{low_power_review_max_G!r}` "
                f"disagrees with EnrolledRoster locked low_power_review_max_G={enrolled_roster.low_power_review_max_G}"
            )

    locked_proto = enrolled_roster.locked_protocol_dict()

    # 2. Cross-bind SupervisionTable (targets + attested_failures) to EnrolledRoster
    if supervision.partition != enrolled_roster.partition:
        raise TrackB1IntegrityError(
            f"Supervision partition `{supervision.partition}` != roster `{enrolled_roster.partition}`"
        )
    if supervision.registry_id != enrolled_roster.registry_id:
        raise TrackB1IntegrityError(
            f"Supervision registry_id `{supervision.registry_id}` != roster `{enrolled_roster.registry_id}`"
        )
    if supervision.table_sha256 != enrolled_roster.expected_supervision_table_sha256:
        raise TrackB1IntegrityError(
            f"Supervision table_sha256 `{supervision.table_sha256}` != "
            f"roster expected `{enrolled_roster.expected_supervision_table_sha256}`"
        )

    roster_map = enrolled_roster.target_map()
    roster_af_map = enrolled_roster.attested_failure_map()
    roster_pool_ids = set(roster_map.keys())
    roster_af_ids = set(roster_af_map.keys())
    sup_ids = set(supervision.targets.keys())
    sup_af_ids = set(supervision.attested_failures.keys())

    if sup_ids != roster_pool_ids:
        raise TrackB1IntegrityError(
            f"Supervision/roster S=10 target mismatch: missing_in_sup={sorted(roster_pool_ids - sup_ids)}, "
            f"extra_in_sup={sorted(sup_ids - roster_pool_ids)}"
        )
    if sup_af_ids != roster_af_ids:
        raise TrackB1IntegrityError(
            f"Supervision/roster attested_failures mismatch: missing_in_sup={sorted(roster_af_ids - sup_af_ids)}, "
            f"extra_in_sup={sorted(sup_af_ids - roster_af_ids)}"
        )
    for tid, r_frec in roster_af_map.items():
        if supervision.attested_failures[tid].record_sha256 != r_frec.record_sha256:
            raise TrackB1IntegrityError(
                f"AttestedFailureRecord SHA mismatch on `{tid}` between roster and supervision"
            )

    # 3. Unpack & cryptographically re-verify BOTH arms (rejects -1, stale digests, bad order, wrong partition)
    cand_id_opt, cand_map, cand_bundle_sha = _unpack_and_verify_arm_predictions(
        candidate_preds,
        arm_label="candidate",
        enrolled_roster=enrolled_roster,
        timepoint=timepoint,
        expected_predictions_sha256=expected_candidate_predictions_sha256,
    )
    base_id_opt, base_map, base_bundle_sha = _unpack_and_verify_arm_predictions(
        baseline_preds,
        arm_label="baseline",
        enrolled_roster=enrolled_roster,
        timepoint=timepoint,
        expected_predictions_sha256=expected_baseline_predictions_sha256,
    )

    cand_ids = set(cand_map.keys())
    base_ids = set(base_map.keys())

    # Predictions MUST match S=10 pool targets 1-to-1 (never fabricating fake predictions for attested failures!)
    if (cand_ids & roster_af_ids) or (base_ids & roster_af_ids):
        raise TrackB1IntegrityError(
            "Cannot supply pool predictions for targets recorded in enrolled_roster.attested_failures"
        )
    if cand_ids != roster_pool_ids or base_ids != roster_pool_ids:
        raise TrackB1IntegrityError(
            f"Exact 1-to-1 S=10 target alignment violated across roster ({len(roster_pool_ids)}), "
            f"supervision ({len(sup_ids)}), candidate ({len(cand_ids)}), and baseline ({len(base_ids)})"
        )

    is_primary_tp = timepoint == TIMEPOINT_RAW
    regret_note = (
        "ALGEBRAIC_EQUIVALENCE_COUNTED_ONCE: On a fixed shared S=10 pool with fixed oracle "
        "U_max and scale [0,1], utility gain U(cand)-U(base) is identically equal to regret "
        "reduction R(base)-R(cand) where R(pi)=U_max-U(pi). Counted ONCE; never double-counted."
    )

    total_enrolled_targets = len(roster_pool_ids) + len(roster_af_ids)
    G_planned = len(enrolled_roster.planned_family_ids)

    # 4. Mutually empty planned roster (G == 0) -> NO_ESTIMAND
    if total_enrolled_targets == 0:
        cand_id = cand_id_opt or PRIMARY_MODEL_ID
        base_id = base_id_opt or "B0_native"
        empty_env = evaluate_compatible_sign_flip_envelope(
            [],
            [],
            alpha=roster_alpha_frac,
            min_m=enrolled_roster.min_m,
            exact_max_m=enrolled_roster.exact_max_m,
        )
        zero_counts = {
            STATUS_DELIVERED: 0,
            STATUS_UNDELIVERED_PHYSICAL_FAILURE: 0,
            STATUS_UNKNOWN_UNMEASURED: 0,
        }
        is_primary_cmp = is_primary_tp and cand_id == PRIMARY_MODEL_ID and base_id == "B0_native"
        precond_audit: Dict[str, Any] = {
            "all_confirmatory_preconditions_met": False,
            "unmet_preconditions": ["G_TEST_ZERO_NO_ESTIMAND"],
            "precheck_receipt_sha256": None,
            "exposure_receipt_sha256": None,
            "exchangeability_attestation_sha256": None,
            "low_power_review_receipt_sha256": None,
            "candidate_arm_provenance_sha256": None,
            "baseline_arm_provenance_sha256": None,
        }
        pass_gate = {
            "is_primary_comparison": is_primary_cmp,
            "eval_mode_is_locked_test": enrolled_roster.eval_mode == EVAL_MODE_TEST,
            "all_confirmatory_preconditions_met": False,
            "unmet_preconditions": ["G_TEST_ZERO_NO_ESTIMAND"],
            "delta_L_strictly_positive": False,
            "m_wc_passes_resolution": False,
            "m_endpoint_actual_within_cap": True,
            "p_wc_le_alpha": False,
            "power_review_flag": "HALTED_NO_ESTIMAND",
            "sole_primary_pass": False,
        }
        det_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": STATUS_NO_ESTIMAND,
            "eval_mode": enrolled_roster.eval_mode,
            "locked_protocol": locked_proto,
            "roster_sha256": enrolled_roster.roster_sha256,
            "supervision_table_sha256": supervision.table_sha256,
            "candidate_predictions_sha256": cand_bundle_sha,
            "baseline_predictions_sha256": base_bundle_sha,
            "candidate_model_id": cand_id,
            "baseline_model_id": base_id,
            "timepoint": timepoint,
            "G_planned_families": 0,
            "N_planned_targets": 0,
            "n_attested_failure_targets_preserved": 0,
            "preconditions_audit": precond_audit,
            "primary_pass_gate": pass_gate,
        }
        rsha = sha256_hex_json(det_payload)
        return PairwiseComparisonReport(
            schema_version=SCHEMA_VERSION,
            status=STATUS_NO_ESTIMAND,
            eval_mode=enrolled_roster.eval_mode,
            confirmatory_test_claim_allowed=False,
            exposure_count=None,
            roster_sha256=enrolled_roster.roster_sha256,
            supervision_table_sha256=supervision.table_sha256,
            candidate_predictions_sha256=cand_bundle_sha,
            baseline_predictions_sha256=base_bundle_sha,
            candidate_model_id=cand_id,
            baseline_model_id=base_id,
            timepoint=timepoint,
            is_primary_comparison=is_primary_cmp,
            is_primary_timepoint=is_primary_tp,
            regret_equivalence_note=regret_note,
            locked_protocol=locked_proto,
            G_planned_families=0,
            N_planned_targets=0,
            n_attested_failure_targets_preserved=0,
            n_zero_valid_pair_targets_preserved=0,
            n_zero_valid_pair_families_preserved=0,
            delta_utility_point=None,
            delta_utility_L=None,
            delta_utility_H=None,
            delta_utility_L_exact=None,
            delta_utility_H_exact=None,
            candidate_utility_L=None,
            candidate_utility_H=None,
            baseline_utility_L=None,
            baseline_utility_H=None,
            oracle_utility_L=None,
            oracle_utility_H=None,
            regret_reduction_L=None,
            regret_reduction_H=None,
            status_counts_candidate=zero_counts,
            status_counts_baseline=dict(zero_counts),
            n_shared_slot_ties=0,
            n_shared_unknown_slot_cancellations=0,
            attested_failures_summary=(),
            family_breakdown=(),
            sign_flip_envelope=empty_env,
            preconditions_audit=precond_audit,
            primary_pass_gate=pass_gate,
            deterministic_payload=det_payload,
            report_sha256=rsha,
        )

    cand_id = cand_id_opt or (
        candidate_arm_provenance.model_id if candidate_arm_provenance is not None else PRIMARY_MODEL_ID
    )
    base_id = base_id_opt or (
        baseline_arm_provenance.model_id if baseline_arm_provenance is not None else "B0_native"
    )
    if len(roster_pool_ids) > 0 and (cand_id_opt is None or base_id_opt is None):
        raise TrackB1IntegrityError("Non-empty S=10 predictions must carry valid model_id")

    # 5. Cross-bind EVERY S=10 target across roster, supervision, candidate arm, and baseline arm
    fam_pool_targets: Dict[str, List[str]] = {fid: [] for fid in enrolled_roster.planned_family_ids}
    fam_af_targets: Dict[str, List[str]] = {fid: [] for fid in enrolled_roster.planned_family_ids}

    for tid in sorted(roster_pool_ids):
        re_entry = roster_map[tid]
        sup = supervision.targets[tid]
        cp = cand_map[tid]
        bp = base_map[tid]

        if (
            sup.family_id != re_entry.family_id
            or cp.family_id != re_entry.family_id
            or bp.family_id != re_entry.family_id
        ):
            raise TrackB1IntegrityError(f"Family mismatch on `{tid}` during evaluation")
        if (
            sup.release_date != re_entry.release_date
            or cp.release_date != re_entry.release_date
            or bp.release_date != re_entry.release_date
        ):
            raise TrackB1IntegrityError(f"Release date mismatch on `{tid}` during evaluation")
        if (
            sup.pool_manifest_sha256 != re_entry.pool_manifest_sha256
            or cp.pool_manifest_sha256 != re_entry.pool_manifest_sha256
            or bp.pool_manifest_sha256 != re_entry.pool_manifest_sha256
        ):
            raise TrackB1IntegrityError(
                f"pool_manifest_sha256 binding mismatch on `{tid}`: "
                f"roster={re_entry.pool_manifest_sha256}, sup={sup.pool_manifest_sha256}, "
                f"cand={cp.pool_manifest_sha256}, base={bp.pool_manifest_sha256}"
            )
        sup_c_shas = tuple(sl.coords_sha256 for sl in sup.slots)
        if (
            sup_c_shas != re_entry.slot_coords_sha256
            or cp.slot_coords_sha256 != re_entry.slot_coords_sha256
            or bp.slot_coords_sha256 != re_entry.slot_coords_sha256
        ):
            raise TrackB1IntegrityError(
                f"Per-slot coords_sha256 binding mismatch on `{tid}` across roster/supervision/arms"
            )
        fam_pool_targets[re_entry.family_id].append(tid)

    for tid in sorted(roster_af_ids):
        frec = roster_af_map[tid]
        fam_af_targets[frec.family_id].append(tid)

    sorted_fams = list(enrolled_roster.planned_family_ids)
    G = len(sorted_fams)

    # 6. Verify ALL 6 Confirmatory Preconditions (NEVER defaulting exposure_count=1 or exchangeability=True!)
    unmet_preconditions: List[str] = []
    observed_exposure_count: Optional[int] = None

    # 6a. Locked confirmatory protocol constants check
    locked_confirmatory_protocol_ok = (
        roster_alpha_frac == LOCKED_PRIMARY_ALPHA_FRAC
        and enrolled_roster.min_m >= MIN_NONZERO_BLOCKS_ALPHA_005
        and enrolled_roster.exact_max_m <= MAX_EXACT_SIGNFLIP_M
        and enrolled_roster.low_power_review_max_G >= LOW_POWER_REVIEW_MAX_G
        and G >= MIN_NONZERO_BLOCKS_ALPHA_005
    )
    if not locked_confirmatory_protocol_ok:
        if roster_alpha_frac != LOCKED_PRIMARY_ALPHA_FRAC:
            unmet_preconditions.append("NON_LOCKED_CONFIRMATORY_ALPHA")
        if enrolled_roster.min_m < MIN_NONZERO_BLOCKS_ALPHA_005 or G < MIN_NONZERO_BLOCKS_ALPHA_005:
            unmet_preconditions.append("G_OR_MIN_M_BELOW_CONFIRMATORY_FLOOR_6")

    # 6b. Pre-check receipt (B1.V3-1 #1)
    precheck_ok = False
    precheck_sha: Optional[str] = None
    if precheck_receipt is None:
        unmet_preconditions.append("PRECHECK_RECEIPT_MISSING")
    else:
        verify_adapter_precheck_receipt_integrity(precheck_receipt)
        if precheck_receipt.enrolled_roster_sha256 != enrolled_roster.roster_sha256:
            raise TrackB1IntegrityError(
                "AdapterPrecheckReceipt enrolled_roster_sha256 != enrolled_roster.roster_sha256"
            )
        if (
            precheck_receipt.protocol_alpha_exact != enrolled_roster.alpha_exact
            or precheck_receipt.protocol_min_m != enrolled_roster.min_m
            or precheck_receipt.protocol_exact_max_m != enrolled_roster.exact_max_m
            or precheck_receipt.protocol_low_power_review_max_G != enrolled_roster.low_power_review_max_G
        ):
            raise TrackB1IntegrityError(
                "AdapterPrecheckReceipt locked protocol fields disagree with enrolled_roster"
            )
        if (
            precheck_receipt.dev_roster_sha256 is not None
            and candidate_dev_refit_receipt is not None
            and precheck_receipt.dev_roster_sha256 != candidate_dev_refit_receipt.dev_roster_sha256
        ):
            raise TrackB1IntegrityError(
                "AdapterPrecheckReceipt dev_roster_sha256 disagrees with candidate DevRefitReceipt dev_roster_sha256"
            )
        precheck_sha = precheck_receipt.receipt_sha256
        if precheck_receipt.precheck_status != PRECHECK_STATUS_PASS:
            unmet_preconditions.append("PRECHECK_STATUS_NOT_PASS")
        elif precheck_receipt.G_test_planned != G or precheck_receipt.G_test_planned < MIN_NONZERO_BLOCKS_ALPHA_005:
            unmet_preconditions.append("PRECHECK_G_TEST_BELOW_6_OR_MISMATCH")
        elif (
            (not precheck_receipt.nested_cv_every_fit_feasible)
            or precheck_receipt.min_active_families_per_outer_train_fit < MIN_ACTIVE_TRAIN_FAMILIES
            or precheck_receipt.min_active_families_per_inner_train_fit < MIN_ACTIVE_TRAIN_FAMILIES
            or precheck_receipt.min_active_families_per_final_refit_inner_fit < MIN_ACTIVE_TRAIN_FAMILIES
        ):
            unmet_preconditions.append("PRECHECK_NESTED_CV_FIT_LT_2_FAMILIES")
        else:
            precheck_ok = True

    # 6c. Single-exposure receipt (B1.V3-1 #2 — NEVER defaults to 1!)
    exposure_ok = False
    exposure_sha: Optional[str] = None
    if exposure_receipt is None:
        unmet_preconditions.append("EXPOSURE_RECEIPT_MISSING")
    else:
        verify_exposure_receipt_integrity(exposure_receipt)
        if exposure_receipt.enrolled_roster_sha256 != enrolled_roster.roster_sha256:
            raise TrackB1IntegrityError(
                "ExposureReceipt enrolled_roster_sha256 != enrolled_roster.roster_sha256"
            )
        if exposure_receipt.supervision_table_sha256 != supervision.table_sha256:
            raise TrackB1IntegrityError(
                "ExposureReceipt supervision_table_sha256 != supervision.table_sha256"
            )
        observed_exposure_count = int(exposure_receipt.exposure_count)
        exposure_sha = exposure_receipt.receipt_sha256
        if enrolled_roster.eval_mode == EVAL_MODE_TEST and observed_exposure_count != 1:
            raise TrackB1LeakageError(
                f"TEST_SINGLE_SHOT_LOCKED_EVAL permits strictly single unblinding (exposure_count == 1); "
                f"got exposure_count={observed_exposure_count}"
            )
        cand_key = f"{timepoint}:{cand_id}"
        base_key = f"{timepoint}:{base_id}"
        fmap = exposure_receipt.frozen_arm_predictions_sha256
        cand_exp_sha = fmap.get(cand_key, fmap.get(cand_id) if timepoint == TIMEPOINT_RAW else None)
        base_exp_sha = fmap.get(base_key, fmap.get(base_id) if timepoint == TIMEPOINT_RAW else None)
        if cand_exp_sha is None or base_exp_sha is None:
            unmet_preconditions.append("EXPOSURE_RECEIPT_MISSING_EVALUATED_ARM_BINDING")
        else:
            if cand_exp_sha != cand_bundle_sha:
                raise TrackB1IntegrityError(
                    f"ExposureReceipt candidate predictions SHA `{cand_exp_sha}` != evaluated `{cand_bundle_sha}`"
                )
            if base_exp_sha != base_bundle_sha:
                raise TrackB1IntegrityError(
                    f"ExposureReceipt baseline predictions SHA `{base_exp_sha}` != evaluated `{base_bundle_sha}`"
                )
            exposure_ok = observed_exposure_count == 1

    # 6d. Inference-validity / exchangeability attestation (B1.V3-1 #3 — NEVER defaults to True!)
    exchangeability_ok = False
    exchangeability_sha: Optional[str] = None
    if exchangeability_attestation is None:
        unmet_preconditions.append("EXCHANGEABILITY_ATTESTATION_MISSING")
    else:
        verify_exchangeability_attestation_integrity(exchangeability_attestation)
        if exchangeability_attestation.enrolled_roster_sha256 != enrolled_roster.roster_sha256:
            raise TrackB1IntegrityError(
                "ExchangeabilityAttestation enrolled_roster_sha256 != enrolled_roster.roster_sha256"
            )
        exchangeability_sha = exchangeability_attestation.attestation_sha256
        if not exchangeability_attestation.valid:
            unmet_preconditions.append("EXCHANGEABILITY_ATTESTATION_INVALID")
        elif not exchangeability_attestation.registry_disjointness_verified:
            unmet_preconditions.append("EXCHANGEABILITY_REGISTRY_DISJOINTNESS_UNVERIFIED")
        elif not exchangeability_attestation.composite_nonpositive_null_justified:
            unmet_preconditions.append("EXCHANGEABILITY_COMPOSITE_NULL_UNJUSTIFIED")
        else:
            exchangeability_ok = True

    # 6e. Low-power review receipt (B1.V3-1 #4 — mandatory when 6 <= G <= low_power_review_max_G)
    low_power_required = MIN_NONZERO_BLOCKS_ALPHA_005 <= G <= enrolled_roster.low_power_review_max_G
    low_power_review_ok = False
    low_power_sha: Optional[str] = None
    low_power_decision: Optional[str] = None

    if low_power_review_receipt is not None:
        verify_low_power_review_receipt_integrity(low_power_review_receipt)
        if low_power_review_receipt.enrolled_roster_sha256 != enrolled_roster.roster_sha256:
            raise TrackB1IntegrityError(
                "LowPowerReviewReceipt enrolled_roster_sha256 != enrolled_roster.roster_sha256"
            )
        if low_power_review_receipt.G_test_planned != G:
            raise TrackB1IntegrityError(
                f"LowPowerReviewReceipt G_test_planned={low_power_review_receipt.G_test_planned} != G={G}"
            )
        if low_power_review_receipt.low_power_review_max_G != enrolled_roster.low_power_review_max_G:
            raise TrackB1IntegrityError(
                "LowPowerReviewReceipt low_power_review_max_G disagrees with enrolled_roster"
            )
        low_power_sha = low_power_review_receipt.receipt_sha256
        low_power_decision = low_power_review_receipt.decision

    if G < MIN_NONZERO_BLOCKS_ALPHA_005:
        low_power_review_ok = False
        unmet_preconditions.append("LOW_POWER_BELOW_MIN_G_6")
    elif low_power_required:
        if low_power_review_receipt is None:
            unmet_preconditions.append("LOW_POWER_REVIEW_RECEIPT_MISSING")
        elif not low_power_review_receipt.recorded_pre_unblinding:
            unmet_preconditions.append("LOW_POWER_REVIEW_NOT_RECORDED_PRE_UNBLINDING")
        elif low_power_review_receipt.decision == LOW_POWER_DECISION_DOWNGRADE:
            unmet_preconditions.append("LOW_POWER_REVIEW_DOWNGRADED_DESCRIPTIVE")
        elif low_power_review_receipt.decision == LOW_POWER_DECISION_PROCEED:
            low_power_review_ok = True
        else:
            unmet_preconditions.append("LOW_POWER_REVIEW_INVALID_DECISION")
    else:
        # G > low_power_review_max_G (standard power regime); still honor explicit downgrade if provided
        if low_power_review_receipt is not None and (
            low_power_review_receipt.decision == LOW_POWER_DECISION_DOWNGRADE
            or not low_power_review_receipt.recorded_pre_unblinding
        ):
            unmet_preconditions.append("EXPLICIT_DESCRIPTIVE_DOWNGRADE")
        else:
            low_power_review_ok = True

    # 6f. Frozen Model / Signed Whole-Arm Provenance Binding (B1.V3-1 #5)
    roster_pools_digest = compute_roster_pools_digest_sha256(enrolled_roster)
    cand_prov_ok, cand_prov_sha, cand_prov_unmet = _verify_single_arm_provenance(
        arm_label="candidate",
        model_id=cand_id,
        pred_map=cand_map,
        bundle_sha=cand_bundle_sha,
        enrolled_roster=enrolled_roster,
        roster_pools_digest=roster_pools_digest,
        timepoint=timepoint,
        arm_provenance=candidate_arm_provenance,
        dev_refit_receipt=candidate_dev_refit_receipt,
        blind_pools_for_baseline_recheck=(
            blind_pools_for_baseline_recheck if cand_id in BASELINE_MODEL_IDS else None
        ),
    )
    base_prov_ok, base_prov_sha, base_prov_unmet = _verify_single_arm_provenance(
        arm_label="baseline",
        model_id=base_id,
        pred_map=base_map,
        bundle_sha=base_bundle_sha,
        enrolled_roster=enrolled_roster,
        roster_pools_digest=roster_pools_digest,
        timepoint=timepoint,
        arm_provenance=baseline_arm_provenance,
        dev_refit_receipt=baseline_dev_refit_receipt,
        blind_pools_for_baseline_recheck=(
            blind_pools_for_baseline_recheck if base_id in BASELINE_MODEL_IDS else None
        ),
    )
    unmet_preconditions.extend(cand_prov_unmet)
    unmet_preconditions.extend(base_prov_unmet)
    arm_provenance_ok = cand_prov_ok and base_prov_ok

    all_preconditions_met = bool(
        enrolled_roster.eval_mode == EVAL_MODE_TEST
        and locked_confirmatory_protocol_ok
        and precheck_ok
        and exposure_ok
        and exchangeability_ok
        and low_power_review_ok
        and arm_provenance_ok
    )

    # 7. Exact Family-Equal Delivery-Inclusive Utility Aggregation (S=10 Pools + Attested Failures)
    counts_cand = {
        STATUS_DELIVERED: 0,
        STATUS_UNDELIVERED_PHYSICAL_FAILURE: 0,
        STATUS_UNKNOWN_UNMEASURED: 0,
    }
    counts_base = {
        STATUS_DELIVERED: 0,
        STATUS_UNDELIVERED_PHYSICAL_FAILURE: 0,
        STATUS_UNKNOWN_UNMEASURED: 0,
    }

    fam_diff_L: List[Fraction] = []
    fam_diff_H: List[Fraction] = []
    fam_cand_L: List[Fraction] = []
    fam_cand_H: List[Fraction] = []
    fam_base_L: List[Fraction] = []
    fam_base_H: List[Fraction] = []
    fam_orac_L: List[Fraction] = []
    fam_orac_H: List[Fraction] = []
    family_breakdown: List[Dict[str, Any]] = []
    attested_summary: List[Dict[str, Any]] = []

    n_zero_vp_targets = 0
    n_zero_vp_families = 0
    n_shared_ties = 0
    n_shared_unknown_cancels = 0
    n_attested_preserved = 0

    for fid in sorted_fams:
        p_tids = sorted(fam_pool_targets[fid])
        af_tids = sorted(fam_af_targets[fid])
        n_t = len(p_tids) + len(af_tids)
        t_diff_L: List[Fraction] = []
        t_diff_H: List[Fraction] = []
        t_c_L: List[Fraction] = []
        t_c_H: List[Fraction] = []
        t_b_L: List[Fraction] = []
        t_b_H: List[Fraction] = []
        t_o_L: List[Fraction] = []
        t_o_H: List[Fraction] = []
        fam_vp_total = 0

        for tid in p_tids:
            sup = supervision.targets[tid]
            cp = cand_map[tid]
            bp = base_map[tid]
            s_c = cp.top1_slot_id
            s_b = bp.top1_slot_id

            vp_cnt = _target_valid_pair_count(sup, timepoint=timepoint)
            fam_vp_total += vp_cnt
            if vp_cnt == 0:
                n_zero_vp_targets += 1

            st_c, u_c, ov_c = _effective_arm_slot_status_and_utility(cp, sup, s_c, timepoint=timepoint)
            st_b, u_b, ov_b = _effective_arm_slot_status_and_utility(bp, sup, s_b, timepoint=timepoint)
            _, _, sup_ev_c = _slot_supervision_at_timepoint(sup, s_c, timepoint=timepoint)
            counts_cand[st_c] += 1
            counts_base[st_b] += 1

            c_lo, c_hi = _utility_bounds_exact(st_c, u_c)
            b_lo, b_hi = _utility_bounds_exact(st_b, u_b)
            o_lo, o_hi = _oracle_bounds_for_target_exact(sup, timepoint=timepoint)

            ev_c = (tid, s_c, timepoint, cp.slot_delivery_event_ids[s_c])
            ev_b = (tid, s_b, timepoint, bp.slot_delivery_event_ids[s_b])
            same_delivery_event = (
                (s_c == s_b)
                and (ev_c == ev_b)
                and (sup_ev_c is not None and cp.slot_delivery_event_ids[s_c] == sup_ev_c)
                and (not ov_c)
                and (not ov_b)
                and (st_c == st_b)
            )
            if same_delivery_event:
                n_shared_ties += 1
                if st_c == STATUS_UNKNOWN_UNMEASURED:
                    n_shared_unknown_cancels += 1
                d_lo = Fraction(0, 1)
                d_hi = Fraction(0, 1)
            else:
                d_lo = c_lo - b_hi
                d_hi = c_hi - b_lo

            t_diff_L.append(d_lo)
            t_diff_H.append(d_hi)
            t_c_L.append(c_lo)
            t_c_H.append(c_hi)
            t_b_L.append(b_lo)
            t_b_H.append(b_hi)
            t_o_L.append(o_lo)
            t_o_H.append(o_hi)

        # Integrate AttestedFailureRecords preserving planned G WITHOUT fake 10-slot pools!
        for tid in af_tids:
            frec = roster_af_map[tid]
            n_attested_preserved += 1
            n_zero_vp_targets += 1
            if frec.failure_class in (FAILURE_CLASS_POOL_GEN, FAILURE_CLASS_UNDELIVERED):
                counts_cand[STATUS_UNDELIVERED_PHYSICAL_FAILURE] += 1
                counts_base[STATUS_UNDELIVERED_PHYSICAL_FAILURE] += 1
                c_lo = c_hi = Fraction(0, 1)
                b_lo = b_hi = Fraction(0, 1)
                o_lo = o_hi = Fraction(0, 1)
                d_lo = d_hi = Fraction(0, 1)
            elif frec.failure_class == FAILURE_CLASS_INFRA_UNKNOWN:
                counts_cand[STATUS_UNKNOWN_UNMEASURED] += 1
                counts_base[STATUS_UNKNOWN_UNMEASURED] += 1
                c_lo, c_hi = Fraction(0, 1), Fraction(1, 1)
                b_lo, b_hi = Fraction(0, 1), Fraction(1, 1)
                o_lo, o_hi = Fraction(0, 1), Fraction(1, 1)
                # NEVER cancel infra-unknown pool failure (would have picked unknown different slots!)
                d_lo, d_hi = Fraction(-1, 1), Fraction(1, 1)
            else:
                raise TrackB1ContractError(f"Unsupported failure_class `{frec.failure_class}`")

            t_diff_L.append(d_lo)
            t_diff_H.append(d_hi)
            t_c_L.append(c_lo)
            t_c_H.append(c_hi)
            t_b_L.append(b_lo)
            t_b_H.append(b_hi)
            t_o_L.append(o_lo)
            t_o_H.append(o_hi)
            attested_summary.append(
                {
                    "target_id": tid,
                    "family_id": fid,
                    "failure_class": frec.failure_class,
                    "utility_disposition": frec.utility_disposition,
                    "delta_L_exact": fraction_to_str(d_lo),
                    "delta_H_exact": fraction_to_str(d_hi),
                    "record_sha256": frec.record_sha256,
                }
            )

        if fam_vp_total == 0:
            n_zero_vp_families += 1

        f_dL = sum(t_diff_L, Fraction(0, 1)) / n_t
        f_dH = sum(t_diff_H, Fraction(0, 1)) / n_t
        f_cL = sum(t_c_L, Fraction(0, 1)) / n_t
        f_cH = sum(t_c_H, Fraction(0, 1)) / n_t
        f_bL = sum(t_b_L, Fraction(0, 1)) / n_t
        f_bH = sum(t_b_H, Fraction(0, 1)) / n_t
        f_oL = sum(t_o_L, Fraction(0, 1)) / n_t
        f_oH = sum(t_o_H, Fraction(0, 1)) / n_t

        fam_diff_L.append(f_dL)
        fam_diff_H.append(f_dH)
        fam_cand_L.append(f_cL)
        fam_cand_H.append(f_cH)
        fam_base_L.append(f_bL)
        fam_base_H.append(f_bH)
        fam_orac_L.append(f_oL)
        fam_orac_H.append(f_oH)

        family_breakdown.append(
            {
                "family_id": fid,
                "n_targets": n_t,
                "n_attested_failure_targets": len(af_tids),
                "has_zero_valid_pairs": bool(fam_vp_total == 0),
                "delta_L": float(f_dL),
                "delta_H": float(f_dH),
                "delta_L_exact": fraction_to_str(f_dL),
                "delta_H_exact": fraction_to_str(f_dH),
                "cand_L": float(f_cL),
                "cand_H": float(f_cH),
                "base_L": float(f_bL),
                "base_H": float(f_bH),
            }
        )

    delta_L_frac = sum(fam_diff_L, Fraction(0, 1)) / G
    delta_H_frac = sum(fam_diff_H, Fraction(0, 1)) / G
    has_unknown_diff = delta_H_frac > delta_L_frac
    delta_point: Optional[float] = None if has_unknown_diff else float(delta_L_frac)

    cand_u_L = float(sum(fam_cand_L, Fraction(0, 1)) / G)
    cand_u_H = float(sum(fam_cand_H, Fraction(0, 1)) / G)
    base_u_L = float(sum(fam_base_L, Fraction(0, 1)) / G)
    base_u_H = float(sum(fam_base_H, Fraction(0, 1)) / G)
    orac_u_L = float(sum(fam_orac_L, Fraction(0, 1)) / G)
    orac_u_H = float(sum(fam_orac_H, Fraction(0, 1)) / G)

    envelope = evaluate_compatible_sign_flip_envelope(
        fam_diff_L,
        fam_diff_H,
        alpha=roster_alpha_frac,
        min_m=enrolled_roster.min_m,
        exact_max_m=enrolled_roster.exact_max_m,
    )
    is_primary_cmp = is_primary_tp and cand_id == PRIMARY_MODEL_ID and base_id == "B0_native"

    delta_L_pos = delta_L_frac > 0
    m_wc_ok = (
        envelope.resolution_pass_worst_case
        and envelope.m_at_worst_case >= max(MIN_NONZERO_BLOCKS_ALPHA_005, enrolled_roster.min_m)
    )
    m_ep_ok = envelope.m_endpoint_actual <= enrolled_roster.exact_max_m
    p_wc_ok = (
        envelope.p_two_sided_worst_frac is not None
        and envelope.p_two_sided_worst_frac <= roster_alpha_frac
        and envelope.p_two_sided_worst_frac <= LOCKED_PRIMARY_ALPHA_FRAC
    )

    if G < MIN_NONZERO_BLOCKS_ALPHA_005:
        power_flag = "BELOW_MIN_RESOLUTION_FLOOR"
    elif G <= enrolled_roster.low_power_review_max_G:
        power_flag = (
            "LOW_POWER_PROCEED_CONFIRMATORY_ATTESTED"
            if low_power_review_ok
            else "LOW_POWER_DOWNGRADE_REVIEW_REQUIRED"
        )
    else:
        power_flag = "STANDARD_POWER_REGIME"

    if enrolled_roster.eval_mode == EVAL_MODE_TEST:
        if all_preconditions_met:
            report_status = envelope.status
            confirmatory_allowed = True
        else:
            report_status = STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS
            confirmatory_allowed = False
    else:
        report_status = envelope.status
        confirmatory_allowed = False

    sole_primary_pass = bool(
        is_primary_cmp
        and confirmatory_allowed
        and all_preconditions_met
        and delta_L_pos
        and m_wc_ok
        and m_ep_ok
        and p_wc_ok
    )

    precond_audit = {
        "all_confirmatory_preconditions_met": all_preconditions_met,
        "locked_confirmatory_protocol_ok": locked_confirmatory_protocol_ok,
        "precheck_ok": precheck_ok,
        "precheck_receipt_sha256": precheck_sha,
        "exposure_ok": exposure_ok,
        "exposure_count": observed_exposure_count,
        "exposure_receipt_sha256": exposure_sha,
        "exchangeability_ok": exchangeability_ok,
        "exchangeability_attestation_sha256": exchangeability_sha,
        "low_power_review_required": low_power_required,
        "low_power_review_ok": low_power_review_ok,
        "low_power_review_decision": low_power_decision,
        "low_power_review_receipt_sha256": low_power_sha,
        "arm_provenance_ok": arm_provenance_ok,
        "candidate_arm_provenance_ok": cand_prov_ok,
        "candidate_arm_provenance_sha256": cand_prov_sha,
        "baseline_arm_provenance_ok": base_prov_ok,
        "baseline_arm_provenance_sha256": base_prov_sha,
        "unmet_preconditions": list(unmet_preconditions),
    }

    pass_gate = {
        "is_primary_comparison": is_primary_cmp,
        "eval_mode_is_locked_test": enrolled_roster.eval_mode == EVAL_MODE_TEST,
        "all_confirmatory_preconditions_met": all_preconditions_met,
        "unmet_preconditions": list(unmet_preconditions),
        "delta_L_strictly_positive": delta_L_pos,
        "m_wc_passes_resolution": m_wc_ok,
        "m_endpoint_actual_within_cap": m_ep_ok,
        "p_wc_le_alpha": p_wc_ok,
        "power_review_flag": power_flag,
        "sole_primary_pass": sole_primary_pass,
    }

    delta_L_f = float(delta_L_frac)
    delta_H_f = float(delta_H_frac)

    det_payload = {
        "schema_version": SCHEMA_VERSION,
        "status": report_status,
        "envelope_status": envelope.status,
        "envelope_bound_semantics": envelope.envelope_bound_semantics,
        "eval_mode": enrolled_roster.eval_mode,
        "locked_protocol": locked_proto,
        "roster_sha256": enrolled_roster.roster_sha256,
        "supervision_table_sha256": supervision.table_sha256,
        "candidate_predictions_sha256": cand_bundle_sha,
        "baseline_predictions_sha256": base_bundle_sha,
        "candidate_model_id": cand_id,
        "baseline_model_id": base_id,
        "timepoint": timepoint,
        "G_planned_families": G,
        "N_planned_targets": total_enrolled_targets,
        "n_attested_failure_targets_preserved": n_attested_preserved,
        "delta_utility_point": delta_point,
        "delta_utility_L_exact": fraction_to_str(delta_L_frac),
        "delta_utility_H_exact": fraction_to_str(delta_H_frac),
        "m_wc": envelope.m_at_worst_case,
        "m_endpoint_actual": envelope.m_endpoint_actual,
        "p_two_sided_best_exact": envelope.p_two_sided_best_exact,
        "p_two_sided_worst_exact": envelope.p_two_sided_worst_exact,
        "attested_failures_summary": attested_summary,
        "family_breakdown": family_breakdown,
        "preconditions_audit": precond_audit,
        "primary_pass_gate": pass_gate,
    }
    rsha = sha256_hex_json(det_payload)

    return PairwiseComparisonReport(
        schema_version=SCHEMA_VERSION,
        status=report_status,
        eval_mode=enrolled_roster.eval_mode,
        confirmatory_test_claim_allowed=confirmatory_allowed,
        exposure_count=observed_exposure_count,
        roster_sha256=enrolled_roster.roster_sha256,
        supervision_table_sha256=supervision.table_sha256,
        candidate_predictions_sha256=cand_bundle_sha,
        baseline_predictions_sha256=base_bundle_sha,
        candidate_model_id=cand_id,
        baseline_model_id=base_id,
        timepoint=timepoint,
        is_primary_comparison=is_primary_cmp,
        is_primary_timepoint=is_primary_tp,
        regret_equivalence_note=regret_note,
        locked_protocol=locked_proto,
        G_planned_families=G,
        N_planned_targets=total_enrolled_targets,
        n_attested_failure_targets_preserved=n_attested_preserved,
        n_zero_valid_pair_targets_preserved=n_zero_vp_targets,
        n_zero_valid_pair_families_preserved=n_zero_vp_families,
        delta_utility_point=delta_point,
        delta_utility_L=delta_L_f,
        delta_utility_H=delta_H_f,
        delta_utility_L_exact=fraction_to_str(delta_L_frac),
        delta_utility_H_exact=fraction_to_str(delta_H_frac),
        candidate_utility_L=cand_u_L,
        candidate_utility_H=cand_u_H,
        baseline_utility_L=base_u_L,
        baseline_utility_H=base_u_H,
        oracle_utility_L=orac_u_L,
        oracle_utility_H=orac_u_H,
        regret_reduction_L=delta_L_f,
        regret_reduction_H=delta_H_f,
        status_counts_candidate=counts_cand,
        status_counts_baseline=counts_base,
        n_shared_slot_ties=n_shared_ties,
        n_shared_unknown_slot_cancellations=n_shared_unknown_cancels,
        attested_failures_summary=tuple(attested_summary),
        family_breakdown=tuple(family_breakdown),
        sign_flip_envelope=envelope,
        preconditions_audit=precond_audit,
        primary_pass_gate=pass_gate,
        deterministic_payload=det_payload,
        report_sha256=rsha,
    )


def evaluate_full_trackb1_suite(
    predictions_by_model: Mapping[str, ArmPredictionsInput],
    supervision: SupervisionTable,
    *,
    enrolled_roster: EnrolledRoster,
    alpha: Optional[NumericExactInput] = None,
    precheck_receipt: Optional[AdapterPrecheckReceipt] = None,
    exposure_receipt: Optional[ExposureReceipt] = None,
    exchangeability_attestation: Optional[ExchangeabilityAttestation] = None,
    low_power_review_receipt: Optional[LowPowerReviewReceipt] = None,
    arm_provenance_by_model: Optional[Mapping[str, ArmProvenanceReceipt]] = None,
    dev_refit_receipts_by_model: Optional[Mapping[str, DevRefitReceipt]] = None,
    blind_pools_for_baseline_recheck: Optional[Sequence[BlindTargetPool]] = None,
    localrel_predictions_by_model: Optional[Mapping[str, ArmPredictionsInput]] = None,
    localrel_arm_provenance_by_model: Optional[Mapping[str, ArmProvenanceReceipt]] = None,
) -> Dict[str, Any]:
    """Produce complete post-freeze Track B1 V3 evaluation suite (primary RAW + secondary ablations/LocalRel)."""
    if "B0_native" not in predictions_by_model or PRIMARY_MODEL_ID not in predictions_by_model:
        raise TrackB1ContractError(
            f"predictions_by_model must include `B0_native` and `{PRIMARY_MODEL_ID}`"
        )

    prov_map = arm_provenance_by_model or {}
    refit_map = dev_refit_receipts_by_model or {}

    primary_raw = evaluate_model_comparison(
        predictions_by_model[PRIMARY_MODEL_ID],
        predictions_by_model["B0_native"],
        supervision,
        enrolled_roster=enrolled_roster,
        timepoint=TIMEPOINT_RAW,
        alpha=alpha,
        precheck_receipt=precheck_receipt,
        exposure_receipt=exposure_receipt,
        exchangeability_attestation=exchangeability_attestation,
        low_power_review_receipt=low_power_review_receipt,
        candidate_arm_provenance=prov_map.get(PRIMARY_MODEL_ID),
        baseline_arm_provenance=prov_map.get("B0_native"),
        candidate_dev_refit_receipt=refit_map.get(PRIMARY_MODEL_ID),
        blind_pools_for_baseline_recheck=blind_pools_for_baseline_recheck,
    )

    secondary_raw: Dict[str, PairwiseComparisonReport] = {}
    for mid in ("B0_phys", "B1_19", "B1_33"):
        if mid in predictions_by_model:
            secondary_raw[f"{mid}_vs_B0_native"] = evaluate_model_comparison(
                predictions_by_model[mid],
                predictions_by_model["B0_native"],
                supervision,
                enrolled_roster=enrolled_roster,
                timepoint=TIMEPOINT_RAW,
                alpha=alpha,
                precheck_receipt=precheck_receipt,
                exposure_receipt=exposure_receipt,
                exchangeability_attestation=exchangeability_attestation,
                low_power_review_receipt=low_power_review_receipt,
                candidate_arm_provenance=prov_map.get(mid),
                baseline_arm_provenance=prov_map.get("B0_native"),
                candidate_dev_refit_receipt=refit_map.get(mid),
                blind_pools_for_baseline_recheck=blind_pools_for_baseline_recheck,
            )
    if "B0_phys" in predictions_by_model:
        secondary_raw[f"{PRIMARY_MODEL_ID}_vs_B0_phys"] = evaluate_model_comparison(
            predictions_by_model[PRIMARY_MODEL_ID],
            predictions_by_model["B0_phys"],
            supervision,
            enrolled_roster=enrolled_roster,
            timepoint=TIMEPOINT_RAW,
            alpha=alpha,
            precheck_receipt=precheck_receipt,
            exposure_receipt=exposure_receipt,
            exchangeability_attestation=exchangeability_attestation,
            low_power_review_receipt=low_power_review_receipt,
            candidate_arm_provenance=prov_map.get(PRIMARY_MODEL_ID),
            baseline_arm_provenance=prov_map.get("B0_phys"),
            candidate_dev_refit_receipt=refit_map.get(PRIMARY_MODEL_ID),
            blind_pools_for_baseline_recheck=blind_pools_for_baseline_recheck,
        )

    secondary_localrel: Optional[PairwiseComparisonReport] = None
    if localrel_predictions_by_model is not None:
        if (
            PRIMARY_MODEL_ID not in localrel_predictions_by_model
            or "B0_native" not in localrel_predictions_by_model
        ):
            raise TrackB1ContractError(
                f"localrel_predictions_by_model must include `{PRIMARY_MODEL_ID}` and `B0_native`"
            )
        loc_prov = localrel_arm_provenance_by_model or {}
        secondary_localrel = evaluate_model_comparison(
            localrel_predictions_by_model[PRIMARY_MODEL_ID],
            localrel_predictions_by_model["B0_native"],
            supervision,
            enrolled_roster=enrolled_roster,
            timepoint=TIMEPOINT_LOCALREL_V3,
            alpha=alpha,
            precheck_receipt=precheck_receipt,
            exposure_receipt=exposure_receipt,
            exchangeability_attestation=exchangeability_attestation,
            low_power_review_receipt=low_power_review_receipt,
            candidate_arm_provenance=loc_prov.get(PRIMARY_MODEL_ID),
            baseline_arm_provenance=loc_prov.get("B0_native"),
            candidate_dev_refit_receipt=refit_map.get(PRIMARY_MODEL_ID),
            blind_pools_for_baseline_recheck=blind_pools_for_baseline_recheck,
        )

    return {
        "eval_mode": enrolled_roster.eval_mode,
        "roster_sha256": enrolled_roster.roster_sha256,
        "locked_protocol": enrolled_roster.locked_protocol_dict(),
        "primary_endpoint": primary_raw,
        "secondary_raw_comparisons": secondary_raw,
        "secondary_localrel_v3_decomposition": secondary_localrel,
    }
