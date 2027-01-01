"""Phase 7 Track B1 Post-Freeze Evaluator: Delivery-Inclusive Utility, Joint [L, H] Bounds, & Exact 2^G Sign-Flip Gate.

Implements `Codex #1 §451.5/§453.4` and `Codex #2 §283`:
  - Primary scoring timepoint = RAW shared-pool `B1_45` vs `B0_native` Top-1
    delivery-inclusive RNP `PR-DockQ` utility difference (explicitly recording
    algebraic equivalence with regret reduction on fixed shared pool — counted ONCE).
  - Secondary comparators (`B0_phys`, `B1_19`, `B1_33`) and secondary post-`LocalRel v3`
    decomposition strictly labeled `is_primary = False`.
  - Exact separation between `DELIVERED` (`u ∈ [0, 1]`), `UNDELIVERED_PHYSICAL_FAILURE`
    (exact `0.0`), and `UNKNOWN_UNMEASURED` (`?`, ZERO fallback averaging!).
  - Exact joint compatible `[L, H]` bounds on the FULL planned denominator `G`
    (preserving zero-valid-pair targets & families; `G == 0 -> NO_ESTIMAND`).
  - Exact `2^G` family sign-flip permutation test via meet-in-the-middle searchsorted
    with `m >= 6` resolution gate at `alpha = 0.05` (`m >= 7` at `alpha = 0.025`)
    and exact worst-case compatible completion p-value envelope.

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from trackb1_contract_v1 import (
    PRIMARY_MODEL_ID,
    STATUS_DELIVERED,
    STATUS_UNDELIVERED_PHYSICAL_FAILURE,
    STATUS_UNKNOWN_UNMEASURED,
    STRICT_POOL_SIZE,
    TIE_EPSILON,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    sha256_hex_json,
)
from trackb1_reranker_v1 import ModelPoolPrediction

TIMEPOINT_RAW: str = "RAW"
TIMEPOINT_LOCALREL_V3: str = "LOCALREL_V3"
VALID_TIMEPOINTS: Tuple[str, ...] = (TIMEPOINT_RAW, TIMEPOINT_LOCALREL_V3)

_MAX_EXACT_SIGNFLIP_M: int = 36


# ---------------------------------------------------------------------------
# Exact 2^G Family Sign-Flip Permutation Test & Resolution Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignFlipTestResult:
    """Exact 2^G family sign-flip permutation test output."""

    status: str
    G_planned: int
    m_nonzero_blocks: int
    alpha: float
    min_blocks_required: int
    p_min_two_sided: float
    p_min_one_sided: float
    resolution_pass: bool
    observed_mean_diff: Optional[float]
    p_two_sided: Optional[float]
    p_one_sided_upper: Optional[float]
    p_one_sided_lower: Optional[float]
    n_sign_configs_evaluated: int


def _all_signed_sums(vals: np.ndarray) -> np.ndarray:
    """Enumerate all 2^k signed sums of `vals` deterministically in FP64."""
    sums = np.array([0.0], dtype=np.float64)
    for v in vals:
        sums = np.concatenate([sums - v, sums + v])
    return sums


def exact_sign_flip_test(
    family_diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    zero_tol: float = TIE_EPSILON,
) -> SignFlipTestResult:
    """Exact 2^G family sign-flip test with resolution gate (`m >= 6` at alpha=0.05).

    Uses exact meet-in-the-middle `np.searchsorted` over the `m` non-zero blocks
    (mathematically identical to exact 2^G enumeration because zero blocks scale
    numerator and denominator equally by 2^(G - m)).
    """
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0 or float(alpha) >= 1.0:
        raise TrackB1ContractError(f"alpha must lie strictly in (0, 1); got {alpha!r}")
    alpha_f = float(alpha)
    min_blocks_req = int(math.ceil(math.log2(2.0 / alpha_f)))

    G = len(family_diffs)
    if G == 0:
        return SignFlipTestResult(
            status="NO_ESTIMAND",
            G_planned=0,
            m_nonzero_blocks=0,
            alpha=alpha_f,
            min_blocks_required=min_blocks_req,
            p_min_two_sided=1.0,
            p_min_one_sided=1.0,
            resolution_pass=False,
            observed_mean_diff=None,
            p_two_sided=None,
            p_one_sided_upper=None,
            p_one_sided_lower=None,
            n_sign_configs_evaluated=0,
        )

    arr = np.asarray(family_diffs, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise TrackB1IntegrityError("Non-finite family_diffs passed to exact_sign_flip_test")

    obs_mean = float(np.mean(arr))
    nonzero = arr[np.abs(arr) > zero_tol]
    m = int(nonzero.shape[0])

    if m == 0:
        return SignFlipTestResult(
            status="INSUFFICIENT_RESOLUTION",
            G_planned=G,
            m_nonzero_blocks=0,
            alpha=alpha_f,
            min_blocks_required=min_blocks_req,
            p_min_two_sided=1.0,
            p_min_one_sided=1.0,
            resolution_pass=False,
            observed_mean_diff=0.0,
            p_two_sided=1.0,
            p_one_sided_upper=1.0,
            p_one_sided_lower=1.0,
            n_sign_configs_evaluated=1,
        )

    if m > _MAX_EXACT_SIGNFLIP_M:
        raise TrackB1ContractError(
            f"m={m} exceeds exact sign-flip limit {_MAX_EXACT_SIGNFLIP_M}"
        )

    total_configs = 1 << m
    p_min_two = float(min(1.0, 2.0 / float(total_configs)))
    p_min_one = float(1.0 / float(total_configs))
    resolution_pass = (m >= min_blocks_req) and (p_min_two <= alpha_f + 1e-15)

    t_obs = float(np.sum(nonzero))
    scale_ref = max(1.0, float(np.sum(np.abs(nonzero))))
    tol = max(zero_tol, 1e-12 * scale_ref)

    m1 = m // 2
    A = np.sort(_all_signed_sums(nonzero[:m1]))
    B = _all_signed_sums(nonzero[m1:])
    len_A = int(A.shape[0])

    # One-sided upper: sum(sigma * d) >= t_obs - tol
    idx_u = np.searchsorted(A, (t_obs - tol) - B, side="left")
    cnt_upper = int(np.sum(len_A - idx_u))

    # One-sided lower: sum(sigma * d) <= t_obs + tol
    idx_l = np.searchsorted(A, (t_obs + tol) - B, side="right")
    cnt_lower = int(np.sum(idx_l))

    # Two-sided: |sum(sigma * d)| >= |t_obs| - tol
    theta = abs(t_obs) - tol
    if theta <= 0.0:
        cnt_two = total_configs
    else:
        idx_hi = np.searchsorted(A, theta - B, side="left")
        idx_lo = np.searchsorted(A, -theta - B, side="right")
        cnt_two = min(total_configs, int(np.sum(len_A - idx_hi)) + int(np.sum(idx_lo)))

    p_two = float(cnt_two) / float(total_configs)
    p_upper = float(cnt_upper) / float(total_configs)
    p_lower = float(cnt_lower) / float(total_configs)

    status = "RESOLVED" if resolution_pass else "INSUFFICIENT_RESOLUTION"
    return SignFlipTestResult(
        status=status,
        G_planned=G,
        m_nonzero_blocks=m,
        alpha=alpha_f,
        min_blocks_required=min_blocks_req,
        p_min_two_sided=p_min_two,
        p_min_one_sided=p_min_one,
        resolution_pass=resolution_pass,
        observed_mean_diff=0.0 if abs(obs_mean) <= 1e-15 else obs_mean,
        p_two_sided=p_two,
        p_one_sided_upper=p_upper,
        p_one_sided_lower=p_lower,
        n_sign_configs_evaluated=total_configs,
    )


@dataclass(frozen=True)
class CompatibleSignFlipEnvelope:
    """Exact p-value envelope over ALL valid completions in `prod_f [fam_L[f], fam_H[f]]`."""

    status: str
    G_planned: int
    alpha: float
    min_blocks_required: int
    m_guaranteed_nonzero: int
    m_at_worst_case: int
    resolution_pass_worst_case: bool
    p_two_sided_best: Optional[float]
    p_two_sided_worst: Optional[float]
    p_one_sided_upper_best: Optional[float]
    p_one_sided_upper_worst: Optional[float]
    zero_is_compatible: bool
    lower_corner_test: SignFlipTestResult
    upper_corner_test: SignFlipTestResult


def evaluate_compatible_sign_flip_envelope(
    fam_L: Sequence[float],
    fam_H: Sequence[float],
    *,
    alpha: float = 0.05,
    zero_tol: float = TIE_EPSILON,
) -> CompatibleSignFlipEnvelope:
    """Compute EXACT best-case and worst-case compatible sign-flip p-values.

    Uses the exact monotonicity theorem:
      sum_f sigma_f d_f >= sum_f d_f  <=>  sum_{f: sigma_f=-1} d_f <= 0,
    which is monotonically non-increasing in every coordinate d_f.
    Hence over the box prod_f [fam_L[f], fam_H[f]]:
      - Exact upper-tail p-value is maximized at `d^L` and minimized at `d^H`.
      - When mean(d^L) > 0: exact two-sided p-value is maximized at `d^L`, minimized at `d^H`.
      - When mean(d^H) < 0: exact two-sided p-value is maximized at `d^H`, minimized at `d^L`.
      - When mean(d^L) <= 0 <= mean(d^H): zero aggregate diff is compatible, so
        worst-case two-sided p-value is exact `1.0`.
    """
    if len(fam_L) != len(fam_H):
        raise TrackB1ContractError(
            f"Length mismatch: len(fam_L)={len(fam_L)} != len(fam_H)={len(fam_H)}"
        )
    res_L = exact_sign_flip_test(fam_L, alpha=alpha, zero_tol=zero_tol)
    res_H = exact_sign_flip_test(fam_H, alpha=alpha, zero_tol=zero_tol)

    G = len(fam_L)
    if G == 0:
        return CompatibleSignFlipEnvelope(
            status="NO_ESTIMAND",
            G_planned=0,
            alpha=float(alpha),
            min_blocks_required=res_L.min_blocks_required,
            m_guaranteed_nonzero=0,
            m_at_worst_case=0,
            resolution_pass_worst_case=False,
            p_two_sided_best=None,
            p_two_sided_worst=None,
            p_one_sided_upper_best=None,
            p_one_sided_upper_worst=None,
            zero_is_compatible=False,
            lower_corner_test=res_L,
            upper_corner_test=res_H,
        )

    for idx, (lo, hi) in enumerate(zip(fam_L, fam_H)):
        if float(lo) > float(hi) + 1e-12:
            raise TrackB1IntegrityError(
                f"Invalid bound order on family {idx}: lo={lo} > hi={hi}"
            )

    mean_L = float(np.mean(np.asarray(fam_L, dtype=np.float64)))
    mean_H = float(np.mean(np.asarray(fam_H, dtype=np.float64)))
    m_guaranteed = sum(
        1 for lo, hi in zip(fam_L, fam_H) if (float(lo) > zero_tol or float(hi) < -zero_tol)
    )

    p_up_best = res_H.p_one_sided_upper
    p_up_worst = res_L.p_one_sided_upper

    if mean_L > zero_tol:
        zero_compat = False
        p_two_best = res_H.p_two_sided
        p_two_worst = res_L.p_two_sided
    elif mean_H < -zero_tol:
        zero_compat = False
        p_two_best = res_L.p_two_sided
        p_two_worst = res_H.p_two_sided
    else:
        zero_compat = True
        p_two_worst = 1.0
        p_two_best = min(
            1.0 if res_L.p_two_sided is None else res_L.p_two_sided,
            1.0 if res_H.p_two_sided is None else res_H.p_two_sided,
        )

    # Exact minimum non-zero block count over all compatible completions in prod_f [fam_L, fam_H]
    m_worst = int(m_guaranteed)
    res_pass_worst = m_worst >= res_L.min_blocks_required

    status = "RESOLVED" if res_pass_worst else "INSUFFICIENT_RESOLUTION"
    return CompatibleSignFlipEnvelope(
        status=status,
        G_planned=G,
        alpha=float(alpha),
        min_blocks_required=res_L.min_blocks_required,
        m_guaranteed_nonzero=int(m_guaranteed),
        m_at_worst_case=int(m_worst),
        resolution_pass_worst_case=bool(res_pass_worst),
        p_two_sided_best=p_two_best,
        p_two_sided_worst=p_two_worst,
        p_one_sided_upper_best=p_up_best,
        p_one_sided_upper_worst=p_up_worst,
        zero_is_compatible=zero_compat,
        lower_corner_test=res_L,
        upper_corner_test=res_H,
    )


# ---------------------------------------------------------------------------
# Post-Freeze Shared-Pool Utility & Regret Decomposition Evaluator
# ---------------------------------------------------------------------------


def _slot_status_and_utility(
    sup: TargetSupervisionRecord,
    slot_id: int,
    *,
    timepoint: str,
) -> Tuple[str, Optional[float]]:
    rec = sup.slots[slot_id]
    if timepoint == TIMEPOINT_RAW:
        return rec.raw_status, rec.raw_pr_dockq
    if timepoint == TIMEPOINT_LOCALREL_V3:
        if rec.localrel_status is None:
            return STATUS_UNKNOWN_UNMEASURED, None
        return rec.localrel_status, rec.localrel_pr_dockq
    raise TrackB1ContractError(
        f"Invalid timepoint `{timepoint}`; valid={VALID_TIMEPOINTS}"
    )


def _target_valid_pair_count(
    sup: TargetSupervisionRecord,
    *,
    timepoint: str,
    tie_eps: float = TIE_EPSILON,
) -> int:
    vals: List[float] = []
    for s in range(STRICT_POOL_SIZE):
        _, u = _slot_status_and_utility(sup, s, timepoint=timepoint)
        if u is not None:
            vals.append(float(u))
    cnt = 0
    for i in range(len(vals)):
        for j in range(len(vals)):
            if i != j and vals[i] - vals[j] > tie_eps:
                cnt += 1
    return cnt


def _utility_bounds(status: str, value: Optional[float]) -> Tuple[float, float]:
    if status == STATUS_DELIVERED:
        if value is None:
            raise TrackB1IntegrityError("DELIVERED slot missing numeric utility")
        fv = float(value)
        return fv, fv
    if status == STATUS_UNDELIVERED_PHYSICAL_FAILURE:
        return 0.0, 0.0
    if status == STATUS_UNKNOWN_UNMEASURED:
        return 0.0, 1.0
    raise TrackB1ContractError(f"Unknown delivery status `{status}`")


def _oracle_bounds_for_target(
    sup: TargetSupervisionRecord,
    *,
    timepoint: str,
) -> Tuple[float, float]:
    """Exact [L, H] bounds for pool oracle max_s U(s) across the 10 slots."""
    lo_max = 0.0
    hi_max = 0.0
    for s in range(STRICT_POOL_SIZE):
        st, val = _slot_status_and_utility(sup, s, timepoint=timepoint)
        lo, hi = _utility_bounds(st, val)
        if lo > lo_max:
            lo_max = lo
        if hi > hi_max:
            hi_max = hi
    return lo_max, hi_max


@dataclass(frozen=True)
class PairwiseComparisonReport:
    """Complete post-freeze comparison `candidate_model - baseline_model` on shared S=10 pool."""

    status: str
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
    report_sha256: str


def evaluate_model_comparison(
    candidate_preds: Sequence[ModelPoolPrediction],
    baseline_preds: Sequence[ModelPoolPrediction],
    supervision: SupervisionTable,
    *,
    timepoint: str = TIMEPOINT_RAW,
    alpha: float = 0.05,
    planned_family_ids: Optional[Sequence[str]] = None,
) -> PairwiseComparisonReport:
    """Evaluate `candidate_model - baseline_model` on the exact same shared S=10 pool.

    Preserves the full planned family denominator `G` (including zero-valid-pair
    targets/families and unknown-utility targets), computes exact joint compatible
    `[L, H]` bounds (including exact cancellation when `slot_B == slot_A`), and
    runs the exact 2^G family sign-flip envelope test.
    """
    if timepoint not in VALID_TIMEPOINTS:
        raise TrackB1ContractError(
            f"Invalid timepoint `{timepoint}`; valid={VALID_TIMEPOINTS}"
        )
    if not isinstance(supervision, SupervisionTable):
        raise TrackB1ContractError(
            f"Expected SupervisionTable; got {type(supervision).__name__}"
        )

    is_primary_tp = timepoint == TIMEPOINT_RAW
    regret_note = (
        "ALGEBRAIC_EQUIVALENCE_COUNTED_ONCE: On a fixed shared S=10 pool with fixed oracle "
        "U_max and scale [0,1], utility gain U(cand)-U(base) is identically equal to regret "
        "reduction R(base)-R(cand) where R(pi)=U_max-U(pi). Counted ONCE; never double-counted."
    )

    # Handle G == 0 -> NO_ESTIMAND cleanly without division
    if len(supervision.targets) == 0 and (
        planned_family_ids is None or len(planned_family_ids) == 0
    ):
        cand_id = candidate_preds[0].model_id if candidate_preds else PRIMARY_MODEL_ID
        base_id = baseline_preds[0].model_id if baseline_preds else "B0_native"
        empty_env = evaluate_compatible_sign_flip_envelope([], [], alpha=alpha)
        zero_counts = {
            STATUS_DELIVERED: 0,
            STATUS_UNDELIVERED_PHYSICAL_FAILURE: 0,
            STATUS_UNKNOWN_UNMEASURED: 0,
        }
        rsha = sha256_hex_json(
            {
                "status": "NO_ESTIMAND",
                "candidate_model_id": cand_id,
                "baseline_model_id": base_id,
                "timepoint": timepoint,
                "G_planned_families": 0,
            }
        )
        return PairwiseComparisonReport(
            status="NO_ESTIMAND",
            candidate_model_id=cand_id,
            baseline_model_id=base_id,
            timepoint=timepoint,
            is_primary_comparison=(
                is_primary_tp and cand_id == PRIMARY_MODEL_ID and base_id == "B0_native"
            ),
            is_primary_timepoint=is_primary_tp,
            regret_equivalence_note=regret_note,
            G_planned_families=0,
            N_planned_targets=0,
            n_zero_valid_pair_targets_preserved=0,
            n_zero_valid_pair_families_preserved=0,
            delta_utility_point=None,
            delta_utility_L=None,
            delta_utility_H=None,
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
            report_sha256=rsha,
        )

    if len(candidate_preds) == 0 or len(baseline_preds) == 0:
        raise TrackB1ContractError(
            "Non-empty supervision table requires non-empty candidate_preds and baseline_preds"
        )

    cand_map: Dict[str, ModelPoolPrediction] = {}
    cand_model_ids = set()
    for pr in candidate_preds:
        cand_model_ids.add(pr.model_id)
        if pr.target_id in cand_map:
            raise TrackB1ContractError(f"Duplicate candidate prediction for `{pr.target_id}`")
        cand_map[pr.target_id] = pr
    if len(cand_model_ids) != 1:
        raise TrackB1ContractError(f"Mixed candidate model_ids: {sorted(cand_model_ids)}")
    cand_id = next(iter(cand_model_ids))

    base_map: Dict[str, ModelPoolPrediction] = {}
    base_model_ids = set()
    for pr in baseline_preds:
        base_model_ids.add(pr.model_id)
        if pr.target_id in base_map:
            raise TrackB1ContractError(f"Duplicate baseline prediction for `{pr.target_id}`")
        base_map[pr.target_id] = pr
    if len(base_model_ids) != 1:
        raise TrackB1ContractError(f"Mixed baseline model_ids: {sorted(base_model_ids)}")
    base_id = next(iter(base_model_ids))

    sup_ids = set(supervision.targets.keys())
    if set(cand_map.keys()) != sup_ids or set(base_map.keys()) != sup_ids:
        raise TrackB1IntegrityError(
            "Evaluator requires exact 1-to-1 shared target set across candidate, baseline, and supervision"
        )

    # Group planned targets by family_id (preserving ALL planned families!)
    fam_targets: Dict[str, List[str]] = {}
    for tid in sorted(sup_ids):
        sup = supervision.targets[tid]
        cp = cand_map[tid]
        bp = base_map[tid]
        if cp.family_id != sup.family_id or bp.family_id != sup.family_id:
            raise TrackB1IntegrityError(f"Family mismatch on `{tid}` during evaluation")
        if cp.pool_manifest_sha256 != bp.pool_manifest_sha256:
            raise TrackB1IntegrityError(
                f"Shared-pool manifest mismatch on `{tid}`: "
                f"cand={cp.pool_manifest_sha256}, base={bp.pool_manifest_sha256}"
            )
        fam_targets.setdefault(sup.family_id, []).append(tid)

    if planned_family_ids is not None:
        declared_fams = set(planned_family_ids)
        observed_fams = set(fam_targets.keys())
        if declared_fams != observed_fams:
            raise TrackB1IntegrityError(
                f"Planned family denominator mismatch: missing={sorted(declared_fams - observed_fams)}, "
                f"extra={sorted(observed_fams - declared_fams)}"
            )

    sorted_fams = sorted(fam_targets.keys())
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

    fam_diff_L: List[float] = []
    fam_diff_H: List[float] = []
    fam_cand_L: List[float] = []
    fam_cand_H: List[float] = []
    fam_base_L: List[float] = []
    fam_base_H: List[float] = []
    fam_orac_L: List[float] = []
    fam_orac_H: List[float] = []
    family_breakdown: List[Dict[str, Any]] = []

    n_zero_vp_targets = 0
    n_zero_vp_families = 0
    n_shared_ties = 0
    n_shared_unknown_cancels = 0

    for fid in sorted_fams:
        tids = sorted(fam_targets[fid])
        t_diff_L: List[float] = []
        t_diff_H: List[float] = []
        t_c_L: List[float] = []
        t_c_H: List[float] = []
        t_b_L: List[float] = []
        t_b_H: List[float] = []
        t_o_L: List[float] = []
        t_o_H: List[float] = []
        fam_vp_total = 0

        for tid in tids:
            sup = supervision.targets[tid]
            s_c = cand_map[tid].top1_slot_id
            s_b = base_map[tid].top1_slot_id

            vp_cnt = _target_valid_pair_count(sup, timepoint=timepoint)
            fam_vp_total += vp_cnt
            if vp_cnt == 0:
                n_zero_vp_targets += 1

            st_c, u_c = _slot_status_and_utility(sup, s_c, timepoint=timepoint)
            st_b, u_b = _slot_status_and_utility(sup, s_b, timepoint=timepoint)
            counts_cand[st_c] += 1
            counts_base[st_b] += 1

            c_lo, c_hi = _utility_bounds(st_c, u_c)
            b_lo, b_hi = _utility_bounds(st_b, u_b)
            o_lo, o_hi = _oracle_bounds_for_target(sup, timepoint=timepoint)

            # Exact joint compatible target difference bounds:
            # If both methods select the SAME slot, u(s_c) - u(s_b) === 0 even if status is UNKNOWN!
            if s_c == s_b:
                n_shared_ties += 1
                if st_c == STATUS_UNKNOWN_UNMEASURED:
                    n_shared_unknown_cancels += 1
                d_lo, d_hi = 0.0, 0.0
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

        f_dL = float(np.mean(t_diff_L))
        f_dH = float(np.mean(t_diff_H))
        f_cL = float(np.mean(t_c_L))
        f_cH = float(np.mean(t_c_H))
        f_bL = float(np.mean(t_b_L))
        f_bH = float(np.mean(t_b_H))
        f_oL = float(np.mean(t_o_L))
        f_oH = float(np.mean(t_o_H))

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
                "n_targets": len(tids),
                "has_zero_valid_pairs": bool(fam_vp_total == 0),
                "delta_L": 0.0 if abs(f_dL) <= 1e-15 else f_dL,
                "delta_H": 0.0 if abs(f_dH) <= 1e-15 else f_dH,
                "cand_L": 0.0 if abs(f_cL) <= 1e-15 else f_cL,
                "cand_H": 0.0 if abs(f_cH) <= 1e-15 else f_cH,
                "base_L": 0.0 if abs(f_bL) <= 1e-15 else f_bL,
                "base_H": 0.0 if abs(f_bH) <= 1e-15 else f_bH,
            }
        )

    delta_L = float(np.mean(fam_diff_L))
    delta_H = float(np.mean(fam_diff_H))
    has_unknown_diff = (delta_H - delta_L) > 1e-12
    delta_point: Optional[float] = None if has_unknown_diff else (0.0 if abs(delta_L) <= 1e-15 else delta_L)

    cand_u_L = float(np.mean(fam_cand_L))
    cand_u_H = float(np.mean(fam_cand_H))
    base_u_L = float(np.mean(fam_base_L))
    base_u_H = float(np.mean(fam_base_H))
    orac_u_L = float(np.mean(fam_orac_L))
    orac_u_H = float(np.mean(fam_orac_H))

    envelope = evaluate_compatible_sign_flip_envelope(fam_diff_L, fam_diff_H, alpha=alpha)
    is_primary_cmp = (
        is_primary_tp and cand_id == PRIMARY_MODEL_ID and base_id == "B0_native"
    )

    clean_dL = 0.0 if abs(delta_L) <= 1e-15 else delta_L
    clean_dH = 0.0 if abs(delta_H) <= 1e-15 else delta_H

    rsha = sha256_hex_json(
        {
            "status": envelope.status,
            "candidate_model_id": cand_id,
            "baseline_model_id": base_id,
            "timepoint": timepoint,
            "G_planned_families": G,
            "N_planned_targets": len(sup_ids),
            "delta_utility_point": delta_point,
            "delta_utility_L": clean_dL,
            "delta_utility_H": clean_dH,
            "p_two_sided_best": envelope.p_two_sided_best,
            "p_two_sided_worst": envelope.p_two_sided_worst,
            "family_breakdown": family_breakdown,
        }
    )

    return PairwiseComparisonReport(
        status=envelope.status,
        candidate_model_id=cand_id,
        baseline_model_id=base_id,
        timepoint=timepoint,
        is_primary_comparison=is_primary_cmp,
        is_primary_timepoint=is_primary_tp,
        regret_equivalence_note=regret_note,
        G_planned_families=G,
        N_planned_targets=len(sup_ids),
        n_zero_valid_pair_targets_preserved=n_zero_vp_targets,
        n_zero_valid_pair_families_preserved=n_zero_vp_families,
        delta_utility_point=delta_point,
        delta_utility_L=clean_dL,
        delta_utility_H=clean_dH,
        candidate_utility_L=cand_u_L,
        candidate_utility_H=cand_u_H,
        baseline_utility_L=base_u_L,
        baseline_utility_H=base_u_H,
        oracle_utility_L=orac_u_L,
        oracle_utility_H=orac_u_H,
        regret_reduction_L=clean_dL,
        regret_reduction_H=clean_dH,
        status_counts_candidate=counts_cand,
        status_counts_baseline=counts_base,
        n_shared_slot_ties=n_shared_ties,
        n_shared_unknown_slot_cancellations=n_shared_unknown_cancels,
        family_breakdown=tuple(family_breakdown),
        sign_flip_envelope=envelope,
        report_sha256=rsha,
    )


def evaluate_full_trackb1_suite(
    predictions_by_model: Mapping[str, Sequence[ModelPoolPrediction]],
    supervision: SupervisionTable,
    *,
    alpha: float = 0.05,
    include_localrel_secondary: bool = True,
) -> Dict[str, Any]:
    """Produce complete post-freeze Track B1 evaluation suite (primary RAW + secondary ablations/LocalRel)."""
    if "B0_native" not in predictions_by_model or PRIMARY_MODEL_ID not in predictions_by_model:
        raise TrackB1ContractError(
            f"predictions_by_model must include `B0_native` and `{PRIMARY_MODEL_ID}`"
        )

    primary_raw = evaluate_model_comparison(
        predictions_by_model[PRIMARY_MODEL_ID],
        predictions_by_model["B0_native"],
        supervision,
        timepoint=TIMEPOINT_RAW,
        alpha=alpha,
    )

    secondary_raw: Dict[str, PairwiseComparisonReport] = {}
    for mid in ("B0_phys", "B1_19", "B1_33"):
        if mid in predictions_by_model:
            secondary_raw[f"{mid}_vs_B0_native"] = evaluate_model_comparison(
                predictions_by_model[mid],
                predictions_by_model["B0_native"],
                supervision,
                timepoint=TIMEPOINT_RAW,
                alpha=alpha,
            )
    if "B0_phys" in predictions_by_model:
        secondary_raw[f"{PRIMARY_MODEL_ID}_vs_B0_phys"] = evaluate_model_comparison(
            predictions_by_model[PRIMARY_MODEL_ID],
            predictions_by_model["B0_phys"],
            supervision,
            timepoint=TIMEPOINT_RAW,
            alpha=alpha,
        )

    secondary_localrel: Optional[PairwiseComparisonReport] = None
    if include_localrel_secondary:
        has_any_localrel = any(
            slot.localrel_status is not None
            for rec in supervision.targets.values()
            for slot in rec.slots
        )
        if has_any_localrel:
            secondary_localrel = evaluate_model_comparison(
                predictions_by_model[PRIMARY_MODEL_ID],
                predictions_by_model["B0_native"],
                supervision,
                timepoint=TIMEPOINT_LOCALREL_V3,
                alpha=alpha,
            )

    return {
        "primary_endpoint": primary_raw,
        "secondary_raw_comparisons": secondary_raw,
        "secondary_localrel_v3_decomposition": secondary_localrel,
    }
