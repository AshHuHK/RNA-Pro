"""Phase 7 Track B1 V2 Hardened Post-Freeze Evaluator & Exact Fixed-Point Sign-Flip Gate.

Hardening upgrades over V1 (Codex #1 §455.4/§455.5 & Codex #2 §285 #2/#4):
  1. Mandatory pre-locked `EnrolledRoster` enforcing explicit `eval_mode`
     (`DEV_DEVELOPMENT_REPORT` vs `TEST_SINGLE_SHOT_LOCKED_EVAL`), partition window,
     `expected_supervision_table_sha256`, and single-shot unblinding (`exposure_count == 1`).
  2. Re-verifies EVERY arm prediction's exact `[0..9]` slot permutation (rejecting `-1`,
     out-of-range, duplicates, or missing slots), deterministic score ordering,
     `top1_slot_id == ranked_slot_ids[0]`, per-target `prediction_sha256`, and arm-level
     `predictions_sha256`.
  3. Cross-binds BOTH arms' `pool_manifest_sha256` & per-slot `coords_sha256` (0..9)
     directly to `SupervisionTable` AND `EnrolledRoster` (defeating same-pool swap across
     both arms simultaneously, stale digests, shifted Top-1, wrong partition, and
     empty/non-empty mismatches).
  4. Shared `?` cancellation ONLY when both arms match the EXACT
     `(target_id, slot_id, scoring_timepoint, delivery_event_id)` with zero single-side
     arm override (NEVER canceling across independent post-processing or single-side fault).
  5. Exact zero-tolerance fixed-point / `fractions.Fraction` sign-flip test and envelope
     (`FIXED_POINT_SCALE = 10**12`, `tau_0 = 0`, `tau_tie = 0` identically across observed
     statistic, `m`, and all `2^m` sign-flip sums — ZERO completion-dependent adaptive
     tolerance! Guaranteed `p_best <= p_worst` ALWAYS).
  6. Distinct status enums: `NO_ESTIMAND` (`G == 0` mutually empty),
     `INSUFFICIENT_RESOLUTION_POST_UNBLIND` (`m_wc < 6` post-unblinding; NEVER mislabeled
     `STOP_AT_ADAPTER`), and `RESOLVED`, plus explicit sole primary pass gate.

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

from trackb1_contract_v2 import (  # noqa: E402
    EVAL_MODE_TEST,
    EXACT_EVAL_TAU_TIE,
    EXACT_EVAL_TAU_ZERO,
    FIXED_POINT_SCALE,
    LOW_POWER_REVIEW_MAX_G,
    MAX_EXACT_SIGNFLIP_M,
    PRIMARY_MODEL_ID,
    SCHEMA_VERSION,
    STATUS_DELIVERED,
    STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND,
    STATUS_NO_ESTIMAND,
    STATUS_RESOLVED,
    STATUS_UNDELIVERED_PHYSICAL_FAILURE,
    STATUS_UNKNOWN_UNMEASURED,
    STRICT_POOL_SIZE,
    TIE_EPSILON,
    TIMEPOINT_LOCALREL_V3,
    TIMEPOINT_RAW,
    EnrolledRoster,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    TrackB1LeakageError,
    sha256_hex_json,
    validate_timepoint,
    verify_enrolled_roster_integrity,
    verify_supervision_table_integrity,
)
from trackb1_reranker_v2 import (  # noqa: E402
    ModelPoolPrediction,
    ModelPredictionBundle,
    compute_predictions_bundle_sha256,
    verify_prediction_bundle_integrity,
    verify_prediction_integrity,
)

NumericExactInput = Union[int, float, Fraction, np.integer, np.floating]
ArmPredictionsInput = Union[ModelPredictionBundle, Sequence[ModelPoolPrediction]]


# ---------------------------------------------------------------------------
# Exact Zero-Tolerance Fixed-Point / Fraction Helpers (tau_0 = 0, tau_tie = 0)
# ---------------------------------------------------------------------------


def to_exact_fixed_point(value: NumericExactInput, *, field_name: str = "value") -> Fraction:
    """Convert a numeric input to an exact rational at locked `FIXED_POINT_SCALE = 10**12`.

    - `Fraction` inputs are preserved losslessly.
    - Exact integer inputs become `Fraction(int(value), 1)`.
    - Float inputs are quantized monotonically via exact round-half-to-even at
      `FIXED_POINT_SCALE = 10**12` (eliminating IEEE-754 decimal drift while preserving
      exact `1e-12` increments and exact coordinatewise monotonicity).
    """
    if isinstance(value, bool) or value is None:
        raise TrackB1IntegrityError(f"`{field_name}` cannot be bool or None; got {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise TrackB1IntegrityError(f"Non-finite `{field_name}`={fv!r}")
        scaled_int = round(Fraction(fv) * FIXED_POINT_SCALE)
        return Fraction(int(scaled_int), FIXED_POINT_SCALE)
    raise TrackB1ContractError(
        f"`{field_name}` must be int, float, or Fraction; got {type(value).__name__}"
    )


def _min_blocks_for_alpha_exact(alpha_frac: Fraction) -> int:
    """Smallest integer k >= 1 such that 2 / 2^k <= alpha_frac (exact rational)."""
    k = 1
    while Fraction(2, 1 << k) > alpha_frac:
        k += 1
    return k


def _fraction_to_str(fr: Optional[Fraction]) -> Optional[str]:
    if fr is None:
        return None
    return f"{fr.numerator}/{fr.denominator}"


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
    alpha: NumericExactInput = 0.05,
) -> SignFlipTestResult:
    """Exact 2^G family sign-flip test using exact fixed-point integer arithmetic.

    ZERO adaptive tolerance (`tau_0 = 0`, `tau_tie = 0`) identically across the
    observed statistic, non-zero block count `m`, and all `2^m` sign-flip sums.
    Uses exact meet-in-the-middle over the `m` non-zero blocks (mathematically
    identical to exact `2^G` enumeration because zero blocks scale numerator and
    denominator equally by `2^(G - m)`). Enforces `m <= MAX_EXACT_SIGNFLIP_M` (36)
    fail-closed (NEVER silently drops families).
    """
    alpha_frac = to_exact_fixed_point(alpha, field_name="alpha")
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise TrackB1ContractError(f"alpha must lie strictly in (0, 1); got {alpha!r}")
    alpha_f = float(alpha_frac)
    min_blocks_req = _min_blocks_for_alpha_exact(alpha_frac)

    G = len(family_diffs)
    if G == 0:
        return SignFlipTestResult(
            status=STATUS_NO_ESTIMAND,
            G_planned=0,
            m_nonzero_blocks=0,
            alpha=alpha_f,
            alpha_exact=_fraction_to_str(alpha_frac) or "",
            tau_zero=EXACT_EVAL_TAU_ZERO,
            tau_tie=EXACT_EVAL_TAU_TIE,
            fixed_point_scale=FIXED_POINT_SCALE,
            max_exact_m_cap=MAX_EXACT_SIGNFLIP_M,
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

    # Clear all denominators losslessly into exact Python arbitrary-precision integers
    denom_lcm = 1
    for fr in fracs:
        denom_lcm = math.lcm(denom_lcm, fr.denominator)
    ints = [int(fr * denom_lcm) for fr in fracs]

    # Exact zero check: tau_0 = 0
    nonzero = [x for x in ints if x != 0]
    m = len(nonzero)

    if m == 0:
        one = Fraction(1, 1)
        return SignFlipTestResult(
            status=STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND,
            G_planned=G,
            m_nonzero_blocks=0,
            alpha=alpha_f,
            alpha_exact=_fraction_to_str(alpha_frac) or "",
            tau_zero=EXACT_EVAL_TAU_ZERO,
            tau_tie=EXACT_EVAL_TAU_TIE,
            fixed_point_scale=FIXED_POINT_SCALE,
            max_exact_m_cap=MAX_EXACT_SIGNFLIP_M,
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

    if m > MAX_EXACT_SIGNFLIP_M:
        raise TrackB1ContractError(
            f"m={m} exceeds exact sign-flip enumeration cap MAX_EXACT_SIGNFLIP_M={MAX_EXACT_SIGNFLIP_M} "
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

    # Exact integer meet-in-the-middle with tau_tie = 0 (int64 when overflow-free, else Python int)
    if abs_sum < (1 << 61):
        A_arr = np.sort(_all_signed_sums_int64(left))
        B_arr = _all_signed_sums_int64(right)
        len_A = int(A_arr.shape[0])
        t_obs_64 = np.int64(t_obs)

        # Upper tail: a + b >= t_obs <=> a >= t_obs - b
        idx_u = np.searchsorted(A_arr, t_obs_64 - B_arr, side="left")
        cnt_upper = int(np.sum(len_A - idx_u))

        # Lower tail: a + b <= t_obs <=> a <= t_obs - b
        idx_l = np.searchsorted(A_arr, t_obs_64 - B_arr, side="right")
        cnt_lower = int(np.sum(idx_l))

        # Two-sided: |a + b| >= |t_obs|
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
        alpha_exact=_fraction_to_str(alpha_frac) or "",
        tau_zero=EXACT_EVAL_TAU_ZERO,
        tau_tie=EXACT_EVAL_TAU_TIE,
        fixed_point_scale=FIXED_POINT_SCALE,
        max_exact_m_cap=MAX_EXACT_SIGNFLIP_M,
        min_blocks_required=min_blocks_req,
        p_min_two_sided=float(p_min_two_frac),
        p_min_one_sided=float(p_min_one_frac),
        resolution_pass=resolution_pass,
        observed_mean_diff=obs_mean_clean,
        observed_mean_diff_exact=_fraction_to_str(obs_mean_frac),
        p_two_sided=float(p_two_frac),
        p_two_sided_exact=_fraction_to_str(p_two_frac),
        p_two_sided_frac=p_two_frac,
        p_one_sided_upper=float(p_up_frac),
        p_one_sided_upper_exact=_fraction_to_str(p_up_frac),
        p_one_sided_upper_frac=p_up_frac,
        p_one_sided_lower=float(p_lo_frac),
        p_one_sided_lower_exact=_fraction_to_str(p_lo_frac),
        p_one_sided_lower_frac=p_lo_frac,
        n_sign_configs_evaluated=total_configs,
    )


@dataclass(frozen=True)
class CompatibleSignFlipEnvelope:
    """Exact p-value envelope over ALL valid completions in `prod_f [fam_L[f], fam_H[f]]`."""

    status: str
    G_planned: int
    alpha: float
    alpha_exact: str
    tau_zero: int
    tau_tie: int
    fixed_point_scale: int
    min_blocks_required: int
    m_guaranteed_nonzero: int
    m_at_worst_case: int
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
    alpha: NumericExactInput = 0.05,
) -> CompatibleSignFlipEnvelope:
    """Compute EXACT best-case and worst-case compatible sign-flip p-values (tau_0 = tau_tie = 0).

    Exact Monotonicity Theorem (monotone non-increasing, zero tolerance):
      For exact integer/rational `d`, `sum_f s_f d_f >= sum_f d_f  <=>  sum_{f: s_f=-1} d_f <= 0`,
      which is monotone non-increasing in every coordinate `d_f`.
      - Upper-tail p-value is ALWAYS maximized at `d^L` and minimized at `d^H`.
      - When `sum(d^L) > 0` (positive box): `p_two(d) = 2 * p_upper(d)` identically, so exact
        `p_two_best = p_two(d^H) <= p_two(d) <= p_two(d^L) = p_two_worst` for ALL `d in [d^L, d^H]`.
      - When `sum(d^H) < 0` (negative box): `p_two_best = p_two(d^L) <= p_two(d) <= p_two(d^H) = p_two_worst`.
      - When `sum(d^L) <= 0 <= sum(d^H)` (zero-crossing box): zero sum is compatible, so
        exact `p_two_worst = 1` and exact `p_two_best = min(p_two(d^L), p_two(d^H))`.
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
        res_empty = exact_sign_flip_test([], alpha=alpha_frac)
        return CompatibleSignFlipEnvelope(
            status=STATUS_NO_ESTIMAND,
            G_planned=0,
            alpha=float(alpha_frac),
            alpha_exact=_fraction_to_str(alpha_frac) or "",
            tau_zero=EXACT_EVAL_TAU_ZERO,
            tau_tie=EXACT_EVAL_TAU_TIE,
            fixed_point_scale=FIXED_POINT_SCALE,
            min_blocks_required=res_empty.min_blocks_required,
            m_guaranteed_nonzero=0,
            m_at_worst_case=0,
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

    res_L = exact_sign_flip_test(L_q, alpha=alpha_frac)
    res_H = exact_sign_flip_test(H_q, alpha=alpha_frac)

    sum_L = sum(L_q, Fraction(0, 1))
    sum_H = sum(H_q, Fraction(0, 1))

    # Exact minimum non-zero block count over all compatible completions in prod_f [L_q, H_q]
    m_guaranteed = sum(1 for lo, hi in zip(L_q, H_q) if (lo > 0 or hi < 0))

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
        G_planned=G,
        alpha=float(alpha_frac),
        alpha_exact=_fraction_to_str(alpha_frac) or "",
        tau_zero=EXACT_EVAL_TAU_ZERO,
        tau_tie=EXACT_EVAL_TAU_TIE,
        fixed_point_scale=FIXED_POINT_SCALE,
        min_blocks_required=res_L.min_blocks_required,
        m_guaranteed_nonzero=m_worst,
        m_at_worst_case=m_worst,
        resolution_pass_worst_case=bool(res_pass_worst),
        p_two_sided_best=float(p_two_best_frac),
        p_two_sided_worst=float(p_two_worst_frac),
        p_two_sided_best_exact=_fraction_to_str(p_two_best_frac),
        p_two_sided_worst_exact=_fraction_to_str(p_two_worst_frac),
        p_two_sided_best_frac=p_two_best_frac,
        p_two_sided_worst_frac=p_two_worst_frac,
        p_one_sided_upper_best=float(p_up_best_frac),
        p_one_sided_upper_worst=float(p_up_worst_frac),
        p_one_sided_upper_best_exact=_fraction_to_str(p_up_best_frac),
        p_one_sided_upper_worst_exact=_fraction_to_str(p_up_worst_frac),
        zero_is_compatible=zero_compat,
        lower_corner_test=res_L,
        upper_corner_test=res_H,
    )


# ---------------------------------------------------------------------------
# Hardened Post-Freeze Shared-Pool Evaluator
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


@dataclass(frozen=True)
class PairwiseComparisonReport:
    """Complete post-freeze comparison `candidate_model - baseline_model` on shared S=10 pool."""

    schema_version: str
    status: str
    eval_mode: str
    confirmatory_test_claim_allowed: bool
    exposure_count: int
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
    G_planned_families: int
    N_planned_targets: int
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
    family_breakdown: Tuple[Dict[str, Any], ...]
    sign_flip_envelope: CompatibleSignFlipEnvelope
    primary_pass_gate: Mapping[str, Any]
    report_sha256: str


def evaluate_model_comparison(
    candidate_preds: ArmPredictionsInput,
    baseline_preds: ArmPredictionsInput,
    supervision: SupervisionTable,
    *,
    enrolled_roster: EnrolledRoster,
    timepoint: str = TIMEPOINT_RAW,
    alpha: NumericExactInput = 0.05,
    exposure_count: int = 1,
    exchangeability_verified: bool = True,
    expected_candidate_predictions_sha256: Optional[str] = None,
    expected_baseline_predictions_sha256: Optional[str] = None,
) -> PairwiseComparisonReport:
    """Hardened post-freeze evaluation of `candidate_model - baseline_model` on shared S=10 pool.

    Enforces ALL 7 Codex #1 §455.4 & #2 §285 #4 protections fail-closed:
      - Pre-locked `EnrolledRoster` integrity, `eval_mode`, partition window, and supervision receipt SHA.
      - Single-unblinding guard (`exposure_count == 1` on `TEST_SINGLE_SHOT_LOCKED_EVAL`).
      - Full re-verification of every prediction's exact `[0..9]` permutation, deterministic score
        ordering, `top1_slot_id == ranked_slot_ids[0]`, `prediction_sha256`, and `predictions_sha256`.
      - Cross-binding of BOTH arms' `pool_manifest_sha256` & per-slot `coords_sha256` (0..9)
        against BOTH `SupervisionTable` AND `EnrolledRoster`.
      - Strict mutual consistency on `G == 0` (`NO_ESTIMAND` ONLY when roster, supervision,
        candidate_preds, and baseline_preds are ALL mutually empty).
      - Shared `?` cancellation ONLY on identical `(target_id, slot_id, scoring_timepoint,
        delivery_event_id)` with zero single-side arm override.
      - Exact zero-tolerance fixed-point sign-flip envelope (`tau_0 = 0, tau_tie = 0`).
    """
    validate_timepoint(timepoint)
    verify_enrolled_roster_integrity(enrolled_roster)
    verify_supervision_table_integrity(supervision)

    if isinstance(exposure_count, bool) or not isinstance(exposure_count, int) or exposure_count < 1:
        raise TrackB1ContractError(f"exposure_count must be positive int; got {exposure_count!r}")
    if enrolled_roster.eval_mode == EVAL_MODE_TEST and exposure_count != 1:
        raise TrackB1LeakageError(
            f"TEST_SINGLE_SHOT_LOCKED_EVAL permits strictly single unblinding (exposure_count == 1); "
            f"got exposure_count={exposure_count}"
        )

    # Cross-bind SupervisionTable to EnrolledRoster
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
    roster_ids = set(roster_map.keys())
    sup_ids = set(supervision.targets.keys())
    if sup_ids != roster_ids:
        raise TrackB1IntegrityError(
            f"Supervision/roster target mismatch: missing_in_sup={sorted(roster_ids - sup_ids)}, "
            f"extra_in_sup={sorted(sup_ids - roster_ids)}"
        )

    # Unpack & cryptographically re-verify BOTH arms (rejects -1, stale digests, bad order, wrong partition)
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

    # Reject ANY empty/non-empty mismatch (e.g. non-empty predictions with empty supervision or vice versa!)
    if cand_ids != roster_ids or base_ids != roster_ids:
        raise TrackB1IntegrityError(
            f"Exact 1-to-1 target alignment violated across roster ({len(roster_ids)}), "
            f"supervision ({len(sup_ids)}), candidate ({len(cand_ids)}), and baseline ({len(base_ids)})"
        )

    alpha_frac = to_exact_fixed_point(alpha, field_name="alpha")
    is_primary_tp = timepoint == TIMEPOINT_RAW
    regret_note = (
        "ALGEBRAIC_EQUIVALENCE_COUNTED_ONCE: On a fixed shared S=10 pool with fixed oracle "
        "U_max and scale [0,1], utility gain U(cand)-U(base) is identically equal to regret "
        "reduction R(base)-R(cand) where R(pi)=U_max-U(pi). Counted ONCE; never double-counted."
    )
    confirmatory_allowed = bool(
        enrolled_roster.eval_mode == EVAL_MODE_TEST and exposure_count == 1
    )

    # Mutually empty planned roster (G == 0) -> NO_ESTIMAND
    if len(roster_ids) == 0:
        cand_id = cand_id_opt or PRIMARY_MODEL_ID
        base_id = base_id_opt or "B0_native"
        empty_env = evaluate_compatible_sign_flip_envelope([], [], alpha=alpha_frac)
        zero_counts = {
            STATUS_DELIVERED: 0,
            STATUS_UNDELIVERED_PHYSICAL_FAILURE: 0,
            STATUS_UNKNOWN_UNMEASURED: 0,
        }
        is_primary_cmp = is_primary_tp and cand_id == PRIMARY_MODEL_ID and base_id == "B0_native"
        pass_gate = {
            "is_primary_comparison": is_primary_cmp,
            "eval_mode_is_locked_test": enrolled_roster.eval_mode == EVAL_MODE_TEST,
            "exchangeability_and_applicability_pass": bool(exchangeability_verified),
            "delta_L_strictly_positive": False,
            "m_wc_passes_resolution": False,
            "p_wc_le_alpha": False,
            "power_review_flag": "HALTED_NO_ESTIMAND",
            "sole_primary_pass": False,
        }
        rsha = sha256_hex_json(
            {
                "schema_version": SCHEMA_VERSION,
                "status": STATUS_NO_ESTIMAND,
                "eval_mode": enrolled_roster.eval_mode,
                "roster_sha256": enrolled_roster.roster_sha256,
                "supervision_table_sha256": supervision.table_sha256,
                "candidate_predictions_sha256": cand_bundle_sha,
                "baseline_predictions_sha256": base_bundle_sha,
                "candidate_model_id": cand_id,
                "baseline_model_id": base_id,
                "timepoint": timepoint,
                "G_planned_families": 0,
            }
        )
        return PairwiseComparisonReport(
            schema_version=SCHEMA_VERSION,
            status=STATUS_NO_ESTIMAND,
            eval_mode=enrolled_roster.eval_mode,
            confirmatory_test_claim_allowed=confirmatory_allowed,
            exposure_count=exposure_count,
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
            G_planned_families=0,
            N_planned_targets=0,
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
            family_breakdown=(),
            sign_flip_envelope=empty_env,
            primary_pass_gate=pass_gate,
            report_sha256=rsha,
        )

    if cand_id_opt is None or base_id_opt is None:
        raise TrackB1IntegrityError("Non-empty predictions must carry valid model_id")
    cand_id = cand_id_opt
    base_id = base_id_opt

    # Cross-bind EVERY target across roster, supervision, candidate arm, and baseline arm
    fam_targets: Dict[str, List[str]] = {}
    for tid in sorted(roster_ids):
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
        fam_targets.setdefault(re_entry.family_id, []).append(tid)

    sorted_fams = list(enrolled_roster.planned_family_ids)
    if set(sorted_fams) != set(fam_targets.keys()):
        raise TrackB1IntegrityError("Planned family set mismatch against enrolled roster")
    G = len(sorted_fams)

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

    n_zero_vp_targets = 0
    n_zero_vp_families = 0
    n_shared_ties = 0
    n_shared_unknown_cancels = 0

    for fid in sorted_fams:
        tids = sorted(fam_targets[fid])
        n_t = len(tids)
        t_diff_L: List[Fraction] = []
        t_diff_H: List[Fraction] = []
        t_c_L: List[Fraction] = []
        t_c_H: List[Fraction] = []
        t_b_L: List[Fraction] = []
        t_b_H: List[Fraction] = []
        t_o_L: List[Fraction] = []
        t_o_H: List[Fraction] = []
        fam_vp_total = 0

        for tid in tids:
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

            # Shared `?` cancellation ONLY when BOTH arms pick the EXACT SAME
            # (target_id, slot_id, scoring_timepoint, delivery_event_id) matching the
            # bound supervision delivery event with NO single-side override!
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
                "has_zero_valid_pairs": bool(fam_vp_total == 0),
                "delta_L": float(f_dL),
                "delta_H": float(f_dH),
                "delta_L_exact": _fraction_to_str(f_dL),
                "delta_H_exact": _fraction_to_str(f_dH),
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

    envelope = evaluate_compatible_sign_flip_envelope(fam_diff_L, fam_diff_H, alpha=alpha_frac)
    is_primary_cmp = is_primary_tp and cand_id == PRIMARY_MODEL_ID and base_id == "B0_native"

    delta_L_pos = delta_L_frac > 0
    m_wc_ok = envelope.resolution_pass_worst_case
    p_wc_ok = (
        envelope.p_two_sided_worst_frac is not None
        and envelope.p_two_sided_worst_frac <= alpha_frac
    )
    power_flag = (
        "LOW_POWER_DOWNGRADE_REVIEW_REQUIRED"
        if G <= LOW_POWER_REVIEW_MAX_G
        else "STANDARD_POWER_REGIME"
    )
    sole_primary_pass = bool(
        is_primary_cmp
        and confirmatory_allowed
        and bool(exchangeability_verified)
        and delta_L_pos
        and m_wc_ok
        and p_wc_ok
    )
    pass_gate = {
        "is_primary_comparison": is_primary_cmp,
        "eval_mode_is_locked_test": confirmatory_allowed,
        "exchangeability_and_applicability_pass": bool(exchangeability_verified),
        "delta_L_strictly_positive": delta_L_pos,
        "m_wc_passes_resolution": m_wc_ok,
        "p_wc_le_alpha": p_wc_ok,
        "power_review_flag": power_flag,
        "sole_primary_pass": sole_primary_pass,
    }

    delta_L_f = float(delta_L_frac)
    delta_H_f = float(delta_H_frac)

    rsha = sha256_hex_json(
        {
            "schema_version": SCHEMA_VERSION,
            "status": envelope.status,
            "eval_mode": enrolled_roster.eval_mode,
            "roster_sha256": enrolled_roster.roster_sha256,
            "supervision_table_sha256": supervision.table_sha256,
            "candidate_predictions_sha256": cand_bundle_sha,
            "baseline_predictions_sha256": base_bundle_sha,
            "candidate_model_id": cand_id,
            "baseline_model_id": base_id,
            "timepoint": timepoint,
            "G_planned_families": G,
            "N_planned_targets": len(roster_ids),
            "delta_utility_point": delta_point,
            "delta_utility_L_exact": _fraction_to_str(delta_L_frac),
            "delta_utility_H_exact": _fraction_to_str(delta_H_frac),
            "p_two_sided_best_exact": envelope.p_two_sided_best_exact,
            "p_two_sided_worst_exact": envelope.p_two_sided_worst_exact,
            "family_breakdown": family_breakdown,
            "primary_pass_gate": pass_gate,
        }
    )

    return PairwiseComparisonReport(
        schema_version=SCHEMA_VERSION,
        status=envelope.status,
        eval_mode=enrolled_roster.eval_mode,
        confirmatory_test_claim_allowed=confirmatory_allowed,
        exposure_count=exposure_count,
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
        G_planned_families=G,
        N_planned_targets=len(roster_ids),
        n_zero_valid_pair_targets_preserved=n_zero_vp_targets,
        n_zero_valid_pair_families_preserved=n_zero_vp_families,
        delta_utility_point=delta_point,
        delta_utility_L=delta_L_f,
        delta_utility_H=delta_H_f,
        delta_utility_L_exact=_fraction_to_str(delta_L_frac),
        delta_utility_H_exact=_fraction_to_str(delta_H_frac),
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
        family_breakdown=tuple(family_breakdown),
        sign_flip_envelope=envelope,
        primary_pass_gate=pass_gate,
        report_sha256=rsha,
    )


def evaluate_full_trackb1_suite(
    predictions_by_model: Mapping[str, ArmPredictionsInput],
    supervision: SupervisionTable,
    *,
    enrolled_roster: EnrolledRoster,
    alpha: NumericExactInput = 0.05,
    exposure_count: int = 1,
    exchangeability_verified: bool = True,
    localrel_predictions_by_model: Optional[Mapping[str, ArmPredictionsInput]] = None,
) -> Dict[str, Any]:
    """Produce complete post-freeze Track B1 V2 evaluation suite (primary RAW + secondary ablations/LocalRel)."""
    if "B0_native" not in predictions_by_model or PRIMARY_MODEL_ID not in predictions_by_model:
        raise TrackB1ContractError(
            f"predictions_by_model must include `B0_native` and `{PRIMARY_MODEL_ID}`"
        )

    primary_raw = evaluate_model_comparison(
        predictions_by_model[PRIMARY_MODEL_ID],
        predictions_by_model["B0_native"],
        supervision,
        enrolled_roster=enrolled_roster,
        timepoint=TIMEPOINT_RAW,
        alpha=alpha,
        exposure_count=exposure_count,
        exchangeability_verified=exchangeability_verified,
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
                exposure_count=exposure_count,
                exchangeability_verified=exchangeability_verified,
            )
    if "B0_phys" in predictions_by_model:
        secondary_raw[f"{PRIMARY_MODEL_ID}_vs_B0_phys"] = evaluate_model_comparison(
            predictions_by_model[PRIMARY_MODEL_ID],
            predictions_by_model["B0_phys"],
            supervision,
            enrolled_roster=enrolled_roster,
            timepoint=TIMEPOINT_RAW,
            alpha=alpha,
            exposure_count=exposure_count,
            exchangeability_verified=exchangeability_verified,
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
        secondary_localrel = evaluate_model_comparison(
            localrel_predictions_by_model[PRIMARY_MODEL_ID],
            localrel_predictions_by_model["B0_native"],
            supervision,
            enrolled_roster=enrolled_roster,
            timepoint=TIMEPOINT_LOCALREL_V3,
            alpha=alpha,
            exposure_count=exposure_count,
            exchangeability_verified=exchangeability_verified,
        )

    return {
        "eval_mode": enrolled_roster.eval_mode,
        "roster_sha256": enrolled_roster.roster_sha256,
        "primary_endpoint": primary_raw,
        "secondary_raw_comparisons": secondary_raw,
        "secondary_localrel_v3_decomposition": secondary_localrel,
    }
