"""Phase 7 Track B1 V3 Hardened Linear Bradley-Terry Reranker, Every-Fit Nested CV, & Arm Provenance.

Hardening upgrades over V2 (Codex #1 §457.3 #2 & Codex #2 §287 #4):
  - B1.V3-2 (Closes `3 -> 2 -> 1` nested-CV trap):
      * `run_outer_nested_cv` freezes the label-blind outer-fold assignment ONCE before any OOF
        mutation checks AND runs `simulate_nested_cv_feasibility` BEFORE fitting to verify that
        EVERY actual outer training fit, EVERY actual inner training fit, and EVERY full-DEV
        final-refit inner fit has `>= 2` active training families — otherwise fails cleanly with
        `TrackB1InfeasibleTrainingError("STOP_AT_ADAPTER (INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES): ...")`.
      * `fit_linear_bt_with_inner_cv` ALSO enforces `>= min_active_train_families (2)` active
        training families in EVERY actual inner training fold (not merely `> 0`!).
      * Full-DEV final `B1_45` refit uses deterministic inner family-grouped CV with pre-locked
        seed and single refit, emitting a cryptographically signed `DevRefitReceipt`.
  - B1.V3-1 (Frozen Model / Signed Whole-Arm Provenance Binding):
      * `ModelPoolPrediction` binds `source_model_sha256` (exact `FittedLinearBTModel.model_sha256`
        for learned arms; `None` for deterministic baselines).
      * `build_learned_arm_provenance` & `build_baseline_arm_provenance` deterministically score
        blind pools and sign whole-arm `ArmProvenanceReceipt`s bound to `EnrolledRoster`,
        `DevRefitReceipt`, and `blind_pools_digest_sha256`.
  - B1.V3-3 (`AttestedFailureRecord` Compatibility):
      * Enrolled DEV attested-failure targets are verified against `supervision_table` and
        explicitly tracked in `G_dev_enrolled` & zero-valid-pair accounting without fabricating
        fake 10-slot pools.

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from trackb1_contract_v3 import (  # noqa: E402
    B0_PHYS_MAX_O3P_BAD_FRAC,
    BASELINE_MODEL_IDS,
    CLASH_THRESHOLD_PER_ATOM,
    EVAL_MODE_DEV,
    L2_REG_GRID,
    LEARNED_MODEL_IDS,
    LOCKED_MODEL_IDS,
    MIN_ACTIVE_TRAIN_FAMILIES,
    PRIMARY_MODEL_ID,
    PROVENANCE_FROZEN_LEARNED_MODEL,
    PROVENANCE_SIGNED_DETERMINISTIC_BASELINE,
    REQUIRED_SLOT_IDS,
    SCHEMA_VERSION,
    STATUS_STOP_AT_ADAPTER,
    STOP_REASON_INFEASIBLE_NESTED_CV,
    STRICT_POOL_SIZE,
    TIE_EPSILON,
    TIMEPOINT_RAW,
    VALID_DELIVERY_STATUSES,
    ArmProvenanceReceipt,
    BlindTargetPool,
    DevRefitReceipt,
    EnrolledRoster,
    EnrolledTargetEntry,
    FrozenOuterFoldAssignment,
    NestedCVFeasibilityAudit,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1InfeasibleTrainingError,
    TrackB1IntegrityError,
    canonical_json_bytes,
    compute_arm_provenance_receipt_sha256,
    compute_dev_refit_receipt_sha256,
    compute_roster_pools_digest_sha256,
    compute_supervision_table_sha256,
    default_raw_delivery_event_id,
    freeze_outer_fold_assignment,
    make_family_grouped_folds,
    require_valid_sha256_hex,
    sha256_hex_array,
    sha256_hex_json,
    simulate_nested_cv_feasibility,
    validate_iso_date_in_partition,
    validate_nonempty_str,
    validate_timepoint,
    verify_arm_provenance_receipt_integrity,
    verify_blind_target_pool_integrity,
    verify_dev_refit_receipt_integrity,
    verify_enrolled_roster_integrity,
    verify_supervision_table_integrity,
    verify_target_supervision_integrity,
)
from trackb1_features_v3 import (  # noqa: E402
    BINARY_INDICATOR_FEATURE_INDICES,
    FEATURE_NAMES_45,
    TargetFeatureTable,
    extract_features_for_pool,
    get_feature_indices_for_model,
    rank_candidates_deterministic,
    verify_feature_table_integrity,
)

_IQR_TO_STD: float = 1.3489795003921634


# ---------------------------------------------------------------------------
# Central Fail-Closed DEV Training Bundle Validator (Called by ALL Entrypoints!)
# ---------------------------------------------------------------------------


def validate_dev_training_bundle_strict(
    *,
    feature_tables: Sequence[TargetFeatureTable],
    supervisions: Sequence[TargetSupervisionRecord],
    enrolled_roster: EnrolledRoster,
    blind_pools: Optional[Sequence[BlindTargetPool]] = None,
    supervision_table: Optional[SupervisionTable] = None,
    allow_roster_family_subset: bool = False,
) -> Tuple[Tuple[TargetFeatureTable, ...], Tuple[TargetSupervisionRecord, ...]]:
    """Fail-closed gate enforced by EVERY reachable training / inner-CV / fitting entrypoint.

    Verifies:
      1. `enrolled_roster` passes full integrity verification, `eval_mode == DEV_DEVELOPMENT_REPORT`,
         `partition == "DEV"`, and cutoff `<= 2021-09-30`.
      2. Non-empty equal-length inputs with strictly unique `target_id`s (rejects duplicates!).
      3. Every `TargetFeatureTable` and `TargetSupervisionRecord` passes full digest recomputation,
         has `partition == "DEV"`, and verified `release_date <= 2021-09-30`.
      4. Mandatory same-roster cryptographic binding across blind pools (if provided), feature
         tables, supervision records, attested failures, and `enrolled_roster`.
      5. Whole-family fold integrity: every family present in the training subset MUST contain
         ALL enrolled S=10 targets of that family in `enrolled_roster` (zero split families!).
    """
    verify_enrolled_roster_integrity(enrolled_roster)
    if enrolled_roster.partition != "DEV" or enrolled_roster.eval_mode != EVAL_MODE_DEV:
        raise TrackB1ContractError(
            f"Training entrypoints accept ONLY DEV roster (`{EVAL_MODE_DEV}`); "
            f"got partition=`{enrolled_roster.partition}`, eval_mode=`{enrolled_roster.eval_mode}`"
        )

    if len(feature_tables) == 0 or len(supervisions) == 0:
        raise TrackB1ContractError("Training feature_tables and supervisions must be non-empty")
    if len(feature_tables) != len(supervisions):
        raise TrackB1ContractError(
            f"Length mismatch: {len(feature_tables)} feature_tables vs {len(supervisions)} supervisions"
        )

    roster_map: Dict[str, EnrolledTargetEntry] = enrolled_roster.target_map()
    roster_af_map = enrolled_roster.attested_failure_map()
    roster_fam_targets: Dict[str, Tuple[str, ...]] = enrolled_roster.family_to_target_ids()

    ft_by_tid: Dict[str, TargetFeatureTable] = {}
    for ft in feature_tables:
        verify_feature_table_integrity(ft)
        if ft.partition != "DEV":
            raise TrackB1ContractError(
                f"Training rejects non-DEV TargetFeatureTable `{ft.target_id}` (partition=`{ft.partition}`)"
            )
        validate_iso_date_in_partition(ft.release_date, "DEV")
        if ft.target_id in roster_af_map:
            raise TrackB1IntegrityError(
                f"Target `{ft.target_id}` is an AttestedFailureRecord; cannot supply feature table"
            )
        if ft.target_id in ft_by_tid:
            raise TrackB1ContractError(
                f"Duplicate target_id `{ft.target_id}` in training feature_tables"
            )
        ft_by_tid[ft.target_id] = ft

    sup_by_tid: Dict[str, TargetSupervisionRecord] = {}
    for sup in supervisions:
        verify_target_supervision_integrity(sup)
        if sup.partition != "DEV":
            raise TrackB1ContractError(
                f"Training rejects non-DEV TargetSupervisionRecord `{sup.target_id}` (partition=`{sup.partition}`)"
            )
        validate_iso_date_in_partition(sup.release_date, "DEV")
        if sup.target_id in roster_af_map:
            raise TrackB1IntegrityError(
                f"Target `{sup.target_id}` is an AttestedFailureRecord; cannot supply 10-slot supervision"
            )
        if sup.target_id in sup_by_tid:
            raise TrackB1ContractError(
                f"Duplicate target_id `{sup.target_id}` in training supervisions"
            )
        sup_by_tid[sup.target_id] = sup

    ft_ids = set(ft_by_tid.keys())
    sup_ids = set(sup_by_tid.keys())
    if ft_ids != sup_ids:
        raise TrackB1IntegrityError(
            f"Training feature/supervision target mismatch: "
            f"only_in_ft={sorted(ft_ids - sup_ids)}, only_in_sup={sorted(sup_ids - ft_ids)}"
        )

    pool_by_tid: Optional[Dict[str, BlindTargetPool]] = None
    if blind_pools is not None:
        pool_by_tid = {}
        for p in blind_pools:
            verify_blind_target_pool_integrity(p)
            if p.partition != "DEV":
                raise TrackB1ContractError(
                    f"Training rejects non-DEV BlindTargetPool `{p.target_id}` (partition=`{p.partition}`)"
                )
            validate_iso_date_in_partition(p.release_date, "DEV")
            if p.target_id in pool_by_tid:
                raise TrackB1ContractError(
                    f"Duplicate target_id `{p.target_id}` in training blind_pools"
                )
            pool_by_tid[p.target_id] = p
        if set(pool_by_tid.keys()) != ft_ids:
            raise TrackB1IntegrityError(
                f"Training blind_pools/feature_tables target mismatch: "
                f"only_in_pools={sorted(set(pool_by_tid.keys()) - ft_ids)}, "
                f"only_in_ft={sorted(ft_ids - set(pool_by_tid.keys()))}"
            )

    if supervision_table is not None:
        verify_supervision_table_integrity(supervision_table)
        if supervision_table.partition != "DEV":
            raise TrackB1ContractError(
                f"Training rejects non-DEV SupervisionTable (partition=`{supervision_table.partition}`)"
            )
        if supervision_table.registry_id != enrolled_roster.registry_id:
            raise TrackB1IntegrityError(
                f"SupervisionTable registry_id `{supervision_table.registry_id}` != "
                f"roster `{enrolled_roster.registry_id}`"
            )
        if supervision_table.table_sha256 != enrolled_roster.expected_supervision_table_sha256:
            raise TrackB1IntegrityError(
                f"SupervisionTable table_sha256 `{supervision_table.table_sha256}` != "
                f"roster expected `{enrolled_roster.expected_supervision_table_sha256}`"
            )
        if set(supervision_table.attested_failures.keys()) != set(roster_af_map.keys()):
            raise TrackB1IntegrityError(
                "SupervisionTable attested_failures target set disagrees with DEV roster"
            )
        for tid, rf in roster_af_map.items():
            if supervision_table.attested_failures[tid].record_sha256 != rf.record_sha256:
                raise TrackB1IntegrityError(
                    f"SupervisionTable attested failure `{tid}` SHA disagrees with DEV roster"
                )

    unknown_tids = sorted(ft_ids - set(roster_map.keys()))
    if unknown_tids:
        raise TrackB1IntegrityError(
            f"Training targets not enrolled in DEV roster `{enrolled_roster.roster_id}`: {unknown_tids}"
        )

    if not allow_roster_family_subset:
        missing_tids = sorted(set(roster_map.keys()) - ft_ids)
        if missing_tids:
            raise TrackB1IntegrityError(
                f"Full-DEV training missing enrolled roster targets: {missing_tids}"
            )
        recomputed_tbl_sha = compute_supervision_table_sha256(
            schema_version=SCHEMA_VERSION,
            partition="DEV",
            registry_id=enrolled_roster.registry_id,
            targets=sup_by_tid,
            attested_failures=roster_af_map,
        )
        if recomputed_tbl_sha != enrolled_roster.expected_supervision_table_sha256:
            raise TrackB1IntegrityError(
                f"Recomputed DEV supervision table SHA `{recomputed_tbl_sha}` != "
                f"roster expected `{enrolled_roster.expected_supervision_table_sha256}`"
            )
    else:
        if supervision_table is None:
            raise TrackB1ContractError(
                "Subset-fold DEV training requires bound `supervision_table` matching "
                "`enrolled_roster.expected_supervision_table_sha256`"
            )
        present_fams = {roster_map[tid].family_id for tid in ft_ids}
        for fid in sorted(present_fams):
            expected_fam_tids = set(roster_fam_targets[fid])
            observed_fam_tids = {tid for tid in ft_ids if roster_map[tid].family_id == fid}
            if observed_fam_tids != expected_fam_tids:
                raise TrackB1IntegrityError(
                    f"Whole-family fold integrity violation on family `{fid}`: "
                    f"missing={sorted(expected_fam_tids - observed_fam_tids)}"
                )

    paired: List[Tuple[TargetFeatureTable, TargetSupervisionRecord]] = []
    for tid in sorted(ft_ids):
        re_entry = roster_map[tid]
        ft = ft_by_tid[tid]
        sup = sup_by_tid[tid]

        if ft.registry_id != enrolled_roster.registry_id:
            raise TrackB1IntegrityError(
                f"Target `{tid}` feature registry_id `{ft.registry_id}` != roster `{enrolled_roster.registry_id}`"
            )
        if ft.family_id != re_entry.family_id or sup.family_id != re_entry.family_id:
            raise TrackB1IntegrityError(
                f"Family mismatch on `{tid}`: roster=`{re_entry.family_id}`, "
                f"ft=`{ft.family_id}`, sup=`{sup.family_id}`"
            )
        if ft.release_date != re_entry.release_date or sup.release_date != re_entry.release_date:
            raise TrackB1IntegrityError(
                f"Release date mismatch on `{tid}`: roster=`{re_entry.release_date}`, "
                f"ft=`{ft.release_date}`, sup=`{sup.release_date}`"
            )
        if (
            ft.pool_manifest_sha256 != re_entry.pool_manifest_sha256
            or sup.pool_manifest_sha256 != re_entry.pool_manifest_sha256
        ):
            raise TrackB1IntegrityError(
                f"pool_manifest_sha256 mismatch on `{tid}`: roster=`{re_entry.pool_manifest_sha256}`, "
                f"ft=`{ft.pool_manifest_sha256}`, sup=`{sup.pool_manifest_sha256}`"
            )
        sup_c_shas = tuple(sl.coords_sha256 for sl in sup.slots)
        if ft.coords_sha256 != re_entry.slot_coords_sha256 or sup_c_shas != re_entry.slot_coords_sha256:
            raise TrackB1IntegrityError(
                f"Per-slot coords_sha256 mismatch on `{tid}` (mismatched-pool label/feature binding)"
            )
        if supervision_table is not None:
            if tid not in supervision_table.targets:
                raise TrackB1IntegrityError(f"Target `{tid}` absent from bound SupervisionTable")
            if supervision_table.targets[tid].supervision_sha256 != sup.supervision_sha256:
                raise TrackB1IntegrityError(
                    f"Target `{tid}` supervision record does not match bound SupervisionTable"
                )
        if pool_by_tid is not None:
            pool = pool_by_tid[tid]
            if (
                pool.family_id != re_entry.family_id
                or pool.release_date != re_entry.release_date
                or pool.registry_id != enrolled_roster.registry_id
                or pool.pool_manifest_sha256 != re_entry.pool_manifest_sha256
                or tuple(c.coords_sha256 for c in pool.candidates) != re_entry.slot_coords_sha256
            ):
                raise TrackB1IntegrityError(
                    f"BlindTargetPool `{tid}` fails cryptographic binding to DEV roster"
                )
        paired.append((ft, sup))

    paired.sort(key=lambda item: (item[0].family_id, item[0].target_id))
    return tuple(p[0] for p in paired), tuple(p[1] for p in paired)


# ---------------------------------------------------------------------------
# Strictly Fold-Internal Feature Standardization (DEV-Only Enforced)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldStandardizer:
    """Feature standardizer fitted EXCLUSIVELY on DEV training-fold rows."""

    method: str
    feature_indices: Tuple[int, ...]
    loc: np.ndarray               # float64 [p]
    scale: np.ndarray             # float64 [p], strictly > 0
    is_binary_col: Tuple[bool, ...]
    standardizer_sha256: str

    def transform(self, X_full: np.ndarray, X_present_full: np.ndarray) -> np.ndarray:
        """Transform [N, 45] blind features into [N, p] finite standardized matrix."""
        if X_full.ndim != 2 or X_full.shape[1] != len(FEATURE_NAMES_45):
            raise TrackB1IntegrityError(
                f"Expected X_full shape [N, 45]; got {X_full.shape}"
            )
        if X_present_full.shape != X_full.shape:
            raise TrackB1IntegrityError(
                f"Shape mismatch: X_full={X_full.shape}, X_present_full={X_present_full.shape}"
            )
        idx = np.asarray(self.feature_indices, dtype=np.int64)
        X_sub = X_full[:, idx].astype(np.float64, copy=False)
        P_sub = X_present_full[:, idx].astype(np.bool_, copy=False)
        if not np.all(np.isfinite(X_sub)):
            raise TrackB1IntegrityError("Non-finite input passed to FoldStandardizer.transform")

        Z = np.where(P_sub, (X_sub - self.loc[None, :]) / self.scale[None, :], 0.0)
        Z = np.where(Z == 0.0, 0.0, Z).astype(np.float64, copy=True)
        if not np.all(np.isfinite(Z)):
            raise TrackB1IntegrityError("Non-finite output produced by FoldStandardizer.transform")
        return Z


def verify_fold_standardizer_integrity(std: FoldStandardizer) -> FoldStandardizer:
    """Re-verify standardizer invariants and standardizer_sha256."""
    if not isinstance(std, FoldStandardizer):
        raise TrackB1ContractError(
            f"Expected FoldStandardizer; got {type(std).__name__}"
        )
    if std.method not in ("robust_median_iqr", "zscore"):
        raise TrackB1ContractError(f"Unsupported standardizer method `{std.method}`")
    loc = np.asarray(std.loc, dtype=np.float64)
    scale = np.asarray(std.scale, dtype=np.float64)
    p = len(std.feature_indices)
    if p == 0 or loc.shape != (p,) or scale.shape != (p,) or len(std.is_binary_col) != p:
        raise TrackB1IntegrityError("FoldStandardizer dimension mismatch")
    if not np.all(np.isfinite(loc)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise TrackB1IntegrityError("FoldStandardizer contains non-finite or non-positive scale")
    actual_sha = sha256_hex_json(
        {
            "method": std.method,
            "feature_indices": list(std.feature_indices),
            "loc_sha256": sha256_hex_array(loc, dtype=np.float64),
            "scale_sha256": sha256_hex_array(scale, dtype=np.float64),
        }
    )
    if actual_sha != std.standardizer_sha256:
        raise TrackB1IntegrityError(
            f"FoldStandardizer SHA mismatch: declared `{std.standardizer_sha256}`, computed `{actual_sha}`"
        )
    return std


def fit_fold_standardizer(
    train_tables: Sequence[TargetFeatureTable],
    *,
    feature_indices: Sequence[int],
    method: str = "robust_median_iqr",
    enrolled_roster: Optional[EnrolledRoster] = None,
    allow_roster_family_subset: bool = True,
) -> FoldStandardizer:
    """Fit FoldStandardizer strictly on verified DEV `train_tables` (never TEST or duplicates)."""
    if method not in ("robust_median_iqr", "zscore"):
        raise TrackB1ContractError(
            f"Unsupported standardization method `{method}`; valid=('robust_median_iqr', 'zscore')"
        )
    if len(train_tables) == 0:
        raise TrackB1ContractError("Cannot fit FoldStandardizer on empty train_tables")

    roster_map: Optional[Dict[str, EnrolledTargetEntry]] = None
    roster_fam_targets: Optional[Dict[str, Tuple[str, ...]]] = None
    if enrolled_roster is not None:
        verify_enrolled_roster_integrity(enrolled_roster)
        if enrolled_roster.partition != "DEV" or enrolled_roster.eval_mode != EVAL_MODE_DEV:
            raise TrackB1ContractError(
                f"fit_fold_standardizer requires DEV roster; got `{enrolled_roster.partition}`"
            )
        roster_map = enrolled_roster.target_map()
        roster_fam_targets = enrolled_roster.family_to_target_ids()

    seen_tids: set[str] = set()
    ordered_tables: List[TargetFeatureTable] = []
    for ft in train_tables:
        verify_feature_table_integrity(ft)
        if ft.partition != "DEV":
            raise TrackB1ContractError(
                f"fit_fold_standardizer rejects non-DEV target `{ft.target_id}` (partition=`{ft.partition}`)"
            )
        validate_iso_date_in_partition(ft.release_date, "DEV")
        if ft.target_id in seen_tids:
            raise TrackB1ContractError(
                f"Duplicate target_id `{ft.target_id}` in fit_fold_standardizer"
            )
        seen_tids.add(ft.target_id)
        if roster_map is not None:
            if ft.target_id not in roster_map:
                raise TrackB1IntegrityError(
                    f"Target `{ft.target_id}` not enrolled in DEV roster"
                )
            re_entry = roster_map[ft.target_id]
            if (
                ft.family_id != re_entry.family_id
                or ft.release_date != re_entry.release_date
                or ft.pool_manifest_sha256 != re_entry.pool_manifest_sha256
                or ft.coords_sha256 != re_entry.slot_coords_sha256
            ):
                raise TrackB1IntegrityError(
                    f"Target `{ft.target_id}` feature table does not match DEV roster"
                )
        ordered_tables.append(ft)

    if roster_map is not None and roster_fam_targets is not None:
        if not allow_roster_family_subset and seen_tids != set(roster_map.keys()):
            raise TrackB1IntegrityError("fit_fold_standardizer missing enrolled DEV targets")
        for fid in sorted({roster_map[t].family_id for t in seen_tids}):
            expected_tids = set(roster_fam_targets[fid])
            observed_tids = {t for t in seen_tids if roster_map[t].family_id == fid}
            if observed_tids != expected_tids:
                raise TrackB1IntegrityError(
                    f"Whole-family integrity violation in fit_fold_standardizer on family `{fid}`"
                )

    ordered_tables.sort(key=lambda ft: (ft.family_id, ft.target_id))
    idx_tuple = tuple(int(i) for i in feature_indices)
    if len(idx_tuple) == 0:
        raise TrackB1ContractError("feature_indices must be non-empty")
    p = len(idx_tuple)
    X_all = np.vstack([ft.X for ft in ordered_tables])
    P_all = np.vstack([ft.X_present for ft in ordered_tables])

    binary_set = set(BINARY_INDICATOR_FEATURE_INDICES)
    loc = np.zeros(p, dtype=np.float64)
    scale = np.ones(p, dtype=np.float64)
    is_bin: List[bool] = []

    for j, col_idx in enumerate(idx_tuple):
        if col_idx < 0 or col_idx >= len(FEATURE_NAMES_45):
            raise TrackB1ContractError(f"Feature index {col_idx} out of range 0..44")
        if col_idx in binary_set:
            is_bin.append(True)
            loc[j] = 0.0
            scale[j] = 1.0
            continue
        is_bin.append(False)
        present_mask = P_all[:, col_idx]
        if not np.any(present_mask):
            loc[j] = 0.0
            scale[j] = 1.0
            continue
        vals = np.sort(X_all[present_mask, col_idx].astype(np.float64))
        if method == "robust_median_iqr":
            c_loc = float(np.median(vals))
            q25 = float(np.percentile(vals, 25.0))
            q75 = float(np.percentile(vals, 75.0))
            iqr_s = (q75 - q25) / _IQR_TO_STD
            if iqr_s > 1e-9:
                c_scale = iqr_s
            else:
                sd = float(np.std(vals))
                c_scale = sd if sd > 1e-9 else 1.0
        else:
            c_loc = float(np.mean(vals))
            sd = float(np.std(vals))
            c_scale = sd if sd > 1e-9 else 1.0
        loc[j] = 0.0 if c_loc == 0.0 else c_loc
        scale[j] = c_scale

    std_sha = sha256_hex_json(
        {
            "method": method,
            "feature_indices": list(idx_tuple),
            "loc_sha256": sha256_hex_array(loc, dtype=np.float64),
            "scale_sha256": sha256_hex_array(scale, dtype=np.float64),
        }
    )
    return FoldStandardizer(
        method=method,
        feature_indices=idx_tuple,
        loc=loc,
        scale=scale,
        is_binary_col=tuple(is_bin),
        standardizer_sha256=std_sha,
    )


# ---------------------------------------------------------------------------
# Exact §453.4 Hierarchical Pairwise Weighting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairwiseWeightAudit:
    """Complete accounting of §453.4 hierarchical weights and zero-valid-pair units."""

    n_families_total_in_fold: int
    n_families_active: int
    n_families_zero_valid_pairs: int
    zero_valid_pair_families: Tuple[str, ...]
    n_targets_total_in_fold: int
    n_targets_active: int
    n_targets_zero_valid_pairs: int
    zero_valid_pair_targets: Tuple[Dict[str, str], ...]
    family_weights: Mapping[str, float]
    family_pos_weights: Mapping[str, float]
    family_neg_weights: Mapping[str, float]
    target_weights: Mapping[str, float]
    target_pos_weights: Mapping[str, float]
    target_neg_weights: Mapping[str, float]
    target_valid_pair_counts: Mapping[str, int]
    total_weight: float
    total_pos_weight: float
    total_neg_weight: float
    n_ordered_pairs_total: int
    n_antisymmetric_rows: int


def _count_target_raw_valid_pairs(sup: TargetSupervisionRecord, tie_eps: float = TIE_EPSILON) -> int:
    obs = [float(sl.raw_pr_dockq) for sl in sup.slots if sl.raw_pr_dockq is not None]
    cnt = 0
    for i in range(len(obs)):
        for j in range(len(obs)):
            if i != j and obs[i] - obs[j] > tie_eps:
                cnt += 1
    return cnt


def build_hierarchical_pairwise_dataset(
    feature_tables: Sequence[TargetFeatureTable],
    supervisions: Sequence[TargetSupervisionRecord],
    standardizer: FoldStandardizer,
    *,
    enrolled_roster: EnrolledRoster,
    blind_pools: Optional[Sequence[BlindTargetPool]] = None,
    supervision_table: Optional[SupervisionTable] = None,
    allow_roster_family_subset: bool = True,
    tie_eps: float = TIE_EPSILON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, PairwiseWeightAudit]:
    """Construct antisymmetric pairwise Linear-BT arrays with EXACT §453.4 weighting.

    Enforces full DEV-only, unique-target, whole-family, and roster cryptographic binding.
    """
    verify_fold_standardizer_integrity(standardizer)
    ordered_fts, ordered_sups = validate_dev_training_bundle_strict(
        feature_tables=feature_tables,
        supervisions=supervisions,
        enrolled_roster=enrolled_roster,
        blind_pools=blind_pools,
        supervision_table=supervision_table,
        allow_roster_family_subset=allow_roster_family_subset,
    )
    p = len(standardizer.feature_indices)

    fam_to_all_targets: Dict[str, List[str]] = {}
    fam_to_active_items: Dict[str, List[Tuple[TargetFeatureTable, np.ndarray, List[Tuple[int, int]]]]] = {}
    zero_targets: List[Dict[str, str]] = []
    target_pair_counts: Dict[str, int] = {}

    for ft, sup in zip(ordered_fts, ordered_sups):
        fam_to_all_targets.setdefault(ft.family_id, []).append(ft.target_id)
        Z = standardizer.transform(ft.X, ft.X_present)
        utils = [sup.slots[s].raw_pr_dockq for s in range(STRICT_POOL_SIZE)]
        obs_slots = [s for s in range(STRICT_POOL_SIZE) if utils[s] is not None]

        valid_pairs: List[Tuple[int, int]] = []
        for i in obs_slots:
            ui = float(utils[i])
            for j in obs_slots:
                if i == j:
                    continue
                uj = float(utils[j])
                if ui - uj > tie_eps:
                    valid_pairs.append((i, j))

        target_pair_counts[ft.target_id] = len(valid_pairs)
        if len(valid_pairs) == 0:
            if len(obs_slots) == 0:
                reason = "all_unknown"
            elif len(obs_slots) < 2:
                reason = "fewer_than_two_observed"
            else:
                reason = "all_observed_tied"
            zero_targets.append(
                {"target_id": ft.target_id, "family_id": ft.family_id, "reason": reason}
            )
        else:
            fam_to_active_items.setdefault(ft.family_id, []).append((ft, Z, valid_pairs))

    # Account for DEV attested-failure targets on full-DEV calls (0 valid pairs, preserved in G_dev_enrolled)
    if not allow_roster_family_subset:
        for frec in enrolled_roster.attested_failures:
            fam_to_all_targets.setdefault(frec.family_id, []).append(frec.target_id)
            target_pair_counts[frec.target_id] = 0
            zero_targets.append(
                {"target_id": frec.target_id, "family_id": frec.family_id, "reason": frec.failure_class}
            )

    all_families = sorted(fam_to_all_targets.keys())
    active_families = sorted(fam_to_active_items.keys())
    zero_families = tuple(f for f in all_families if f not in fam_to_active_items)

    G_active = len(active_families)
    n_targets_total = sum(len(v) for v in fam_to_all_targets.values())
    if G_active == 0:
        audit = PairwiseWeightAudit(
            n_families_total_in_fold=len(all_families),
            n_families_active=0,
            n_families_zero_valid_pairs=len(zero_families),
            zero_valid_pair_families=zero_families,
            n_targets_total_in_fold=n_targets_total,
            n_targets_active=0,
            n_targets_zero_valid_pairs=len(zero_targets),
            zero_valid_pair_targets=tuple(zero_targets),
            family_weights={},
            family_pos_weights={},
            family_neg_weights={},
            target_weights={},
            target_pos_weights={},
            target_neg_weights={},
            target_valid_pair_counts=target_pair_counts,
            total_weight=0.0,
            total_pos_weight=0.0,
            total_neg_weight=0.0,
            n_ordered_pairs_total=0,
            n_antisymmetric_rows=0,
        )
        return (
            np.zeros((0, p), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            audit,
        )

    D_rows: List[np.ndarray] = []
    y_rows: List[float] = []
    w_rows: List[float] = []

    fam_w_map: Dict[str, float] = {}
    fam_pos_map: Dict[str, float] = {}
    fam_neg_map: Dict[str, float] = {}
    tgt_w_map: Dict[str, float] = {}
    tgt_pos_map: Dict[str, float] = {}
    tgt_neg_map: Dict[str, float] = {}
    n_pairs_total = 0

    for fam_id in active_families:
        act_items = fam_to_active_items[fam_id]
        n_t_fam = len(act_items)
        w_fam_exact = 1.0 / float(G_active)
        fam_pos_acc = 0.0
        fam_neg_acc = 0.0

        for ft, Z, valid_pairs in act_items:
            n_vp = len(valid_pairs)
            w_tgt = w_fam_exact / float(n_t_fam)
            w_half_pair = w_tgt / (2.0 * float(n_vp))

            t_pos_acc = 0.0
            t_neg_acc = 0.0
            for i, j in valid_pairs:
                diff = Z[i] - Z[j]
                D_rows.append(diff)
                y_rows.append(1.0)
                w_rows.append(w_half_pair)
                t_pos_acc += w_half_pair

                D_rows.append(-diff)
                y_rows.append(0.0)
                w_rows.append(w_half_pair)
                t_neg_acc += w_half_pair
                n_pairs_total += 1

            tgt_pos_map[ft.target_id] = t_pos_acc
            tgt_neg_map[ft.target_id] = t_neg_acc
            tgt_w_map[ft.target_id] = t_pos_acc + t_neg_acc
            fam_pos_acc += t_pos_acc
            fam_neg_acc += t_neg_acc

        fam_pos_map[fam_id] = fam_pos_acc
        fam_neg_map[fam_id] = fam_neg_acc
        fam_w_map[fam_id] = fam_pos_acc + fam_neg_acc

    D = np.vstack(D_rows).astype(np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    sample_w = np.asarray(w_rows, dtype=np.float64)

    total_pos = float(np.sum(sample_w[y > 0.5]))
    total_neg = float(np.sum(sample_w[y < 0.5]))
    total_w = float(np.sum(sample_w))

    audit = PairwiseWeightAudit(
        n_families_total_in_fold=len(all_families),
        n_families_active=G_active,
        n_families_zero_valid_pairs=len(zero_families),
        zero_valid_pair_families=zero_families,
        n_targets_total_in_fold=n_targets_total,
        n_targets_active=len(tgt_w_map),
        n_targets_zero_valid_pairs=len(zero_targets),
        zero_valid_pair_targets=tuple(zero_targets),
        family_weights=fam_w_map,
        family_pos_weights=fam_pos_map,
        family_neg_weights=fam_neg_map,
        target_weights=tgt_w_map,
        target_pos_weights=tgt_pos_map,
        target_neg_weights=tgt_neg_map,
        target_valid_pair_counts=target_pair_counts,
        total_weight=total_w,
        total_pos_weight=total_pos,
        total_neg_weight=total_neg,
        n_ordered_pairs_total=n_pairs_total,
        n_antisymmetric_rows=int(D.shape[0]),
    )
    return D, y, sample_w, audit


# ---------------------------------------------------------------------------
# Deterministic FP64 L2-Regularized Antisymmetric Linear Bradley-Terry Solver
# ---------------------------------------------------------------------------


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _weighted_logistic_loss(
    w: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
) -> Optional[float]:
    """Return weighted pairwise logistic loss, or None if D is empty (uncomputable)."""
    if D.shape[0] == 0:
        return None
    z = D @ w
    log1p_exp_z = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
    losses = log1p_exp_z - y * z
    val = float(np.sum(sample_w * losses))
    if not math.isfinite(val):
        raise TrackB1IntegrityError("Non-finite validation logistic loss")
    return val


def fit_linear_bradley_terry_fp64(
    D: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    *,
    l2_reg: float,
    n_features: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Minimize strictly convex L2-regularized pairwise logistic loss via L-BFGS-B (FP64).

    Fail-closed on empty training pairs (`D.shape[0] == 0`): NEVER silently emits zero weights.
    """
    if isinstance(l2_reg, bool) or not math.isfinite(float(l2_reg)) or float(l2_reg) <= 0.0:
        raise TrackB1ContractError(f"l2_reg must be positive finite float; got {l2_reg!r}")
    if D.ndim != 2 or D.shape[0] == 0:
        raise TrackB1InfeasibleTrainingError(
            f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
            "Cannot fit Linear Bradley-Terry model with 0 valid training pairs"
        )
    if D.shape[1] != n_features:
        raise TrackB1IntegrityError(
            f"Pairwise matrix feature dim mismatch: D.shape[1]={D.shape[1]} != {n_features}"
        )
    if y.shape != (D.shape[0],) or sample_w.shape != (D.shape[0],):
        raise TrackB1IntegrityError("Shape mismatch among D, y, sample_w")
    if not (np.all(np.isfinite(D)) and np.all(np.isfinite(y)) and np.all(np.isfinite(sample_w))):
        raise TrackB1IntegrityError("Non-finite values in D, y, or sample_w")
    if np.any(sample_w < 0.0) or float(np.sum(sample_w)) <= 0.0:
        raise TrackB1IntegrityError("sample_w must be non-negative with positive total mass")

    lam = float(l2_reg)
    w0 = np.zeros(n_features, dtype=np.float64)

    def _obj_and_grad(w_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        z = D @ w_vec
        log1p_exp_z = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
        data_loss = float(np.sum(sample_w * (log1p_exp_z - y * z)))
        reg_loss = 0.5 * lam * float(np.dot(w_vec, w_vec))
        probs = _stable_sigmoid(z)
        grad = D.T @ (sample_w * (probs - y)) + lam * w_vec
        return data_loss + reg_loss, grad

    res = minimize(
        _obj_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500},
    )
    w_hat = np.where(res.x == 0.0, 0.0, res.x).astype(np.float64, copy=True)
    if not np.all(np.isfinite(w_hat)):
        raise TrackB1IntegrityError("L-BFGS-B returned non-finite Linear-BT weights")

    return w_hat, {
        "converged": bool(res.success),
        "status": "OK" if res.success else f"LBFGSB_STATUS_{res.status}",
        "nit": int(res.nit),
        "final_loss": float(res.fun),
    }


# ---------------------------------------------------------------------------
# Fitted Model Artifacts, DevRefitReceipt Serialization, & Blind Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FittedLinearBTModel:
    """Frozen fitted Linear Bradley-Terry reranker artifact (`B1_19`, `B1_33`, or `B1_45`)."""

    schema_version: str
    model_id: str
    is_primary_model: bool
    trained_partition: str
    trained_roster_sha256: str
    feature_indices: Tuple[int, ...]
    standardizer: FoldStandardizer
    selected_l2: float
    weights: np.ndarray                     # float64 [p]
    inner_cv_summary: Mapping[str, Any]
    weight_audit: PairwiseWeightAudit
    optimizer_info: Mapping[str, Any]
    model_sha256: str
    dev_refit_receipt: Optional[DevRefitReceipt] = None


def compute_fitted_model_sha256(
    *,
    schema_version: str,
    model_id: str,
    trained_partition: str,
    trained_roster_sha256: str,
    feature_indices: Sequence[int],
    standardizer_sha256: str,
    selected_l2: float,
    weights: np.ndarray,
) -> str:
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "model_id": model_id,
            "trained_partition": trained_partition,
            "trained_roster_sha256": trained_roster_sha256,
            "feature_indices": [int(i) for i in feature_indices],
            "standardizer_sha256": standardizer_sha256,
            "selected_l2": float(selected_l2),
            "weights_sha256": sha256_hex_array(weights, dtype=np.float64),
        }
    )


def verify_fitted_model_integrity(model: FittedLinearBTModel) -> FittedLinearBTModel:
    """Re-verify every digest, DEV training provenance, and optional DevRefitReceipt."""
    if not isinstance(model, FittedLinearBTModel):
        raise TrackB1ContractError(
            f"Expected FittedLinearBTModel; got {type(model).__name__}"
        )
    if model.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"FittedLinearBTModel schema_version `{model.schema_version}` != `{SCHEMA_VERSION}`"
        )
    if model.model_id not in LEARNED_MODEL_IDS:
        raise TrackB1ContractError(f"Unknown learned model_id `{model.model_id}`")
    if model.trained_partition != "DEV":
        raise TrackB1IntegrityError(
            f"FittedLinearBTModel trained_partition must be `DEV`; got `{model.trained_partition}`"
        )
    require_valid_sha256_hex(model.trained_roster_sha256, "trained_roster_sha256")
    verify_fold_standardizer_integrity(model.standardizer)
    expected_idx = get_feature_indices_for_model(model.model_id)
    if tuple(model.feature_indices) != expected_idx or tuple(model.standardizer.feature_indices) != expected_idx:
        raise TrackB1IntegrityError(f"Feature indices mismatch on model `{model.model_id}`")
    w = np.asarray(model.weights, dtype=np.float64)
    if w.shape != (len(expected_idx),) or not np.all(np.isfinite(w)):
        raise TrackB1IntegrityError(f"Corrupted weights on model `{model.model_id}`")
    actual_sha = compute_fitted_model_sha256(
        schema_version=model.schema_version,
        model_id=model.model_id,
        trained_partition=model.trained_partition,
        trained_roster_sha256=model.trained_roster_sha256,
        feature_indices=model.feature_indices,
        standardizer_sha256=model.standardizer.standardizer_sha256,
        selected_l2=model.selected_l2,
        weights=w,
    )
    if actual_sha != model.model_sha256:
        raise TrackB1IntegrityError(
            f"FittedLinearBTModel model_sha256 mismatch: declared `{model.model_sha256}`, "
            f"computed `{actual_sha}`"
        )
    if model.dev_refit_receipt is not None:
        verify_dev_refit_receipt_integrity(model.dev_refit_receipt)
        if model.dev_refit_receipt.model_sha256 != model.model_sha256:
            raise TrackB1IntegrityError("DevRefitReceipt model_sha256 != FittedLinearBTModel.model_sha256")
        if model.dev_refit_receipt.model_id != model.model_id:
            raise TrackB1IntegrityError("DevRefitReceipt model_id != FittedLinearBTModel.model_id")
    return model


def serialize_fitted_model(model: FittedLinearBTModel) -> Dict[str, Any]:
    """Serialize frozen FittedLinearBTModel to pure-JSON blind inference artifact."""
    verify_fitted_model_integrity(model)
    refit_dict: Optional[Dict[str, Any]] = None
    if model.dev_refit_receipt is not None:
        r = model.dev_refit_receipt
        refit_dict = {
            "schema_version": r.schema_version,
            "model_id": r.model_id,
            "dev_roster_sha256": r.dev_roster_sha256,
            "dev_supervision_table_sha256": r.dev_supervision_table_sha256,
            "model_sha256": r.model_sha256,
            "standardizer_sha256": r.standardizer_sha256,
            "selected_l2": float(r.selected_l2),
            "inner_n_folds": int(r.inner_n_folds),
            "inner_seed": int(r.inner_seed),
            "G_dev_enrolled": int(r.G_dev_enrolled),
            "G_dev_active": int(r.G_dev_active),
            "min_inner_train_fit_active_families": int(r.min_inner_train_fit_active_families),
            "single_refit_verified": bool(r.single_refit_verified),
            "receipt_sha256": r.receipt_sha256,
        }
    return {
        "schema_version": model.schema_version,
        "model_id": model.model_id,
        "is_primary_model": bool(model.is_primary_model),
        "trained_partition": model.trained_partition,
        "trained_roster_sha256": model.trained_roster_sha256,
        "feature_indices": list(model.feature_indices),
        "standardizer": {
            "method": model.standardizer.method,
            "feature_indices": list(model.standardizer.feature_indices),
            "loc": model.standardizer.loc.astype(np.float64).tolist(),
            "scale": model.standardizer.scale.astype(np.float64).tolist(),
            "is_binary_col": list(model.standardizer.is_binary_col),
            "standardizer_sha256": model.standardizer.standardizer_sha256,
        },
        "selected_l2": float(model.selected_l2),
        "weights": model.weights.astype(np.float64).tolist(),
        "inner_cv_summary": dict(model.inner_cv_summary),
        "optimizer_info": dict(model.optimizer_info),
        "model_sha256": model.model_sha256,
        "dev_refit_receipt": refit_dict,
    }


def write_fitted_model_json(model: FittedLinearBTModel, path: Path) -> str:
    """Write frozen FittedLinearBTModel to JSON file and return canonical SHA-256."""
    payload = serialize_fitted_model(model)
    path.write_bytes(canonical_json_bytes(payload))
    return sha256_hex_json(payload)


def load_fitted_model_json(path: Path) -> FittedLinearBTModel:
    """Load and cryptographically verify a frozen FittedLinearBTModel from JSON."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, Mapping):
        raise TrackB1ContractError("Model JSON must be an object")
    sd = d.get("standardizer")
    if not isinstance(sd, Mapping):
        raise TrackB1ContractError("Model JSON missing `standardizer` object")
    std = FoldStandardizer(
        method=str(sd["method"]),
        feature_indices=tuple(int(i) for i in sd["feature_indices"]),
        loc=np.asarray(sd["loc"], dtype=np.float64),
        scale=np.asarray(sd["scale"], dtype=np.float64),
        is_binary_col=tuple(bool(b) for b in sd["is_binary_col"]),
        standardizer_sha256=str(sd["standardizer_sha256"]),
    )
    verify_fold_standardizer_integrity(std)

    refit_rec: Optional[DevRefitReceipt] = None
    raw_refit = d.get("dev_refit_receipt", None)
    if raw_refit is not None:
        if not isinstance(raw_refit, Mapping):
            raise TrackB1ContractError("Model JSON dev_refit_receipt must be object or None")
        refit_rec = verify_dev_refit_receipt_integrity(
            DevRefitReceipt(
                schema_version=str(raw_refit["schema_version"]),
                model_id=str(raw_refit["model_id"]),
                dev_roster_sha256=str(raw_refit["dev_roster_sha256"]),
                dev_supervision_table_sha256=str(raw_refit["dev_supervision_table_sha256"]),
                model_sha256=str(raw_refit["model_sha256"]),
                standardizer_sha256=str(raw_refit["standardizer_sha256"]),
                selected_l2=float(raw_refit["selected_l2"]),
                inner_n_folds=int(raw_refit["inner_n_folds"]),
                inner_seed=int(raw_refit["inner_seed"]),
                G_dev_enrolled=int(raw_refit["G_dev_enrolled"]),
                G_dev_active=int(raw_refit["G_dev_active"]),
                min_inner_train_fit_active_families=int(raw_refit["min_inner_train_fit_active_families"]),
                single_refit_verified=bool(raw_refit["single_refit_verified"]),
                receipt_sha256=str(raw_refit["receipt_sha256"]),
            )
        )

    empty_audit = PairwiseWeightAudit(
        n_families_total_in_fold=0,
        n_families_active=0,
        n_families_zero_valid_pairs=0,
        zero_valid_pair_families=(),
        n_targets_total_in_fold=0,
        n_targets_active=0,
        n_targets_zero_valid_pairs=0,
        zero_valid_pair_targets=(),
        family_weights={},
        family_pos_weights={},
        family_neg_weights={},
        target_weights={},
        target_pos_weights={},
        target_neg_weights={},
        target_valid_pair_counts={},
        total_weight=0.0,
        total_pos_weight=0.0,
        total_neg_weight=0.0,
        n_ordered_pairs_total=0,
        n_antisymmetric_rows=0,
    )
    model = FittedLinearBTModel(
        schema_version=str(d["schema_version"]),
        model_id=str(d["model_id"]),
        is_primary_model=bool(d["is_primary_model"]),
        trained_partition=str(d["trained_partition"]),
        trained_roster_sha256=str(d["trained_roster_sha256"]),
        feature_indices=tuple(int(i) for i in d["feature_indices"]),
        standardizer=std,
        selected_l2=float(d["selected_l2"]),
        weights=np.asarray(d["weights"], dtype=np.float64),
        inner_cv_summary=dict(d.get("inner_cv_summary", {})),
        weight_audit=empty_audit,
        optimizer_info=dict(d.get("optimizer_info", {})),
        model_sha256=str(d["model_sha256"]),
        dev_refit_receipt=refit_rec,
    )
    return verify_fitted_model_integrity(model)


# ---------------------------------------------------------------------------
# Hardened Model Predictions, Prediction Bundles, & Signed Arm Provenance (B1.V3-1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPoolPrediction:
    """Blind Top-1 & full-rank prediction cryptographically bound to one S=10 pool & model SHA."""

    schema_version: str
    model_id: str
    target_id: str
    family_id: str
    partition: str
    release_date: str
    pool_manifest_sha256: str
    slot_ids: Tuple[int, ...]
    slot_coords_sha256: Tuple[str, ...]
    native_ranking_scores: Tuple[float, ...]
    scores: Tuple[float, ...]
    ranked_slot_ids: Tuple[int, ...]
    top1_slot_id: int
    scoring_timepoint: str
    slot_delivery_event_ids: Tuple[str, ...]
    arm_slot_status_overrides: Optional[Tuple[Optional[str], ...]]
    source_model_sha256: Optional[str]
    prediction_sha256: str


@dataclass(frozen=True)
class ModelPredictionBundle:
    """Complete arm prediction bundle bound to a pre-locked roster with `predictions_sha256`."""

    schema_version: str
    model_id: str
    partition: str
    scoring_timepoint: str
    roster_sha256: str
    predictions: Tuple[ModelPoolPrediction, ...]
    predictions_sha256: str


def compute_prediction_sha256(
    *,
    schema_version: str,
    model_id: str,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    pool_manifest_sha256: str,
    slot_ids: Sequence[int],
    slot_coords_sha256: Sequence[str],
    native_ranking_scores: Sequence[float],
    scores: Sequence[float],
    ranked_slot_ids: Sequence[int],
    top1_slot_id: int,
    scoring_timepoint: str,
    slot_delivery_event_ids: Sequence[str],
    arm_slot_status_overrides: Optional[Sequence[Optional[str]]],
    source_model_sha256: Optional[str],
) -> str:
    """Compute canonical SHA-256 over ALL fields of a ModelPoolPrediction."""
    payload = {
        "schema_version": schema_version,
        "model_id": model_id,
        "target_id": target_id,
        "family_id": family_id,
        "partition": partition,
        "release_date": release_date,
        "pool_manifest_sha256": pool_manifest_sha256,
        "slot_ids": [int(s) for s in slot_ids],
        "slot_coords_sha256": [str(c) for c in slot_coords_sha256],
        "native_ranking_scores": [float(v) for v in native_ranking_scores],
        "scores": [float(v) for v in scores],
        "ranked_slot_ids": [int(s) for s in ranked_slot_ids],
        "top1_slot_id": int(top1_slot_id),
        "scoring_timepoint": scoring_timepoint,
        "slot_delivery_event_ids": [str(e) for e in slot_delivery_event_ids],
        "arm_slot_status_overrides": (
            None if arm_slot_status_overrides is None else list(arm_slot_status_overrides)
        ),
        "source_model_sha256": source_model_sha256,
    }
    return sha256_hex_json(payload)


def verify_prediction_integrity(pred: ModelPoolPrediction) -> ModelPoolPrediction:
    """Fail-closed verification of ordering, slot permutation 0..9, top1, provenance, and digest."""
    if not isinstance(pred, ModelPoolPrediction):
        raise TrackB1ContractError(
            f"Expected ModelPoolPrediction; got {type(pred).__name__}"
        )
    if pred.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"Prediction schema_version `{pred.schema_version}` != `{SCHEMA_VERSION}`"
        )
    if pred.model_id not in LOCKED_MODEL_IDS:
        raise TrackB1ContractError(
            f"Invalid prediction model_id `{pred.model_id}`; locked={LOCKED_MODEL_IDS}"
        )
    validate_nonempty_str(pred.target_id, "pred.target_id")
    validate_nonempty_str(pred.family_id, "pred.family_id")
    validate_iso_date_in_partition(pred.release_date, pred.partition)
    validate_timepoint(pred.scoring_timepoint)
    require_valid_sha256_hex(pred.pool_manifest_sha256, "pred.pool_manifest_sha256")
    require_valid_sha256_hex(pred.prediction_sha256, "pred.prediction_sha256")

    if pred.model_id in BASELINE_MODEL_IDS:
        if pred.source_model_sha256 is not None:
            raise TrackB1IntegrityError(
                f"Baseline prediction `{pred.model_id}` cannot carry source_model_sha256"
            )
    elif pred.source_model_sha256 is not None:
        require_valid_sha256_hex(pred.source_model_sha256, f"pred[{pred.target_id}].source_model_sha256")

    if len(pred.slot_ids) != STRICT_POOL_SIZE or any(isinstance(s, bool) for s in pred.slot_ids):
        raise TrackB1IntegrityError(f"Prediction `{pred.target_id}` invalid slot_ids")
    if tuple(pred.slot_ids) != REQUIRED_SLOT_IDS:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` slot_ids must be exact 0..9; got {pred.slot_ids!r}"
        )
    if len(pred.slot_coords_sha256) != STRICT_POOL_SIZE:
        raise TrackB1IntegrityError(f"Prediction `{pred.target_id}` must have 10 slot_coords_sha256")
    for s_idx, csha in enumerate(pred.slot_coords_sha256):
        require_valid_sha256_hex(csha, f"pred[{pred.target_id}].slot_coords_sha256[{s_idx}]")

    if len(pred.scores) != STRICT_POOL_SIZE or len(pred.native_ranking_scores) != STRICT_POOL_SIZE:
        raise TrackB1IntegrityError(f"Prediction `{pred.target_id}` scores/native length != 10")
    for arr_name, seq in (("scores", pred.scores), ("native_ranking_scores", pred.native_ranking_scores)):
        for v in seq:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise TrackB1IntegrityError(f"Prediction `{pred.target_id}` non-numeric `{arr_name}`")
            if not math.isfinite(float(v)):
                raise TrackB1IntegrityError(f"Prediction `{pred.target_id}` non-finite `{arr_name}`")

    if len(pred.ranked_slot_ids) != STRICT_POOL_SIZE:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` ranked_slot_ids length={len(pred.ranked_slot_ids)} != 10"
        )
    for rs in pred.ranked_slot_ids:
        if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0 or rs >= STRICT_POOL_SIZE:
            raise TrackB1IntegrityError(
                f"Prediction `{pred.target_id}` illegal ranked slot `{rs!r}` (must be int in 0..9)"
            )
    if tuple(sorted(pred.ranked_slot_ids)) != REQUIRED_SLOT_IDS:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` ranked_slot_ids is not an exact permutation of 0..9: "
            f"{pred.ranked_slot_ids!r}"
        )

    if (
        isinstance(pred.top1_slot_id, bool)
        or not isinstance(pred.top1_slot_id, int)
        or pred.top1_slot_id < 0
        or pred.top1_slot_id >= STRICT_POOL_SIZE
    ):
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` illegal top1_slot_id `{pred.top1_slot_id!r}`"
        )
    if pred.top1_slot_id != pred.ranked_slot_ids[0]:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` top1_slot_id `{pred.top1_slot_id}` != "
            f"ranked_slot_ids[0] `{pred.ranked_slot_ids[0]}`"
        )

    expected_ranked = rank_candidates_deterministic(
        scores=pred.scores,
        native_ranking_scores=pred.native_ranking_scores,
        slot_ids=pred.slot_ids,
    )
    if tuple(pred.ranked_slot_ids) != expected_ranked:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` ranked_slot_ids `{pred.ranked_slot_ids}` disagrees with "
            f"recomputed deterministic score order `{expected_ranked}`"
        )

    if len(pred.slot_delivery_event_ids) != STRICT_POOL_SIZE:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` must carry {STRICT_POOL_SIZE} slot_delivery_event_ids"
        )
    for s_idx, ev_id in enumerate(pred.slot_delivery_event_ids):
        validate_nonempty_str(ev_id, f"pred[{pred.target_id}].slot_delivery_event_ids[{s_idx}]")

    if pred.arm_slot_status_overrides is not None:
        if len(pred.arm_slot_status_overrides) != STRICT_POOL_SIZE:
            raise TrackB1IntegrityError(
                f"Prediction `{pred.target_id}` arm_slot_status_overrides length != 10"
            )
        for ov in pred.arm_slot_status_overrides:
            if ov is not None and ov not in VALID_DELIVERY_STATUSES:
                raise TrackB1ContractError(
                    f"Invalid arm_slot_status_override `{ov!r}` on `{pred.target_id}`"
                )

    actual_sha = compute_prediction_sha256(
        schema_version=pred.schema_version,
        model_id=pred.model_id,
        target_id=pred.target_id,
        family_id=pred.family_id,
        partition=pred.partition,
        release_date=pred.release_date,
        pool_manifest_sha256=pred.pool_manifest_sha256,
        slot_ids=pred.slot_ids,
        slot_coords_sha256=pred.slot_coords_sha256,
        native_ranking_scores=pred.native_ranking_scores,
        scores=pred.scores,
        ranked_slot_ids=pred.ranked_slot_ids,
        top1_slot_id=pred.top1_slot_id,
        scoring_timepoint=pred.scoring_timepoint,
        slot_delivery_event_ids=pred.slot_delivery_event_ids,
        arm_slot_status_overrides=pred.arm_slot_status_overrides,
        source_model_sha256=pred.source_model_sha256,
    )
    if actual_sha != pred.prediction_sha256:
        raise TrackB1IntegrityError(
            f"Prediction `{pred.target_id}` prediction_sha256 mismatch: "
            f"declared `{pred.prediction_sha256}`, computed `{actual_sha}`"
        )
    return pred


def compute_predictions_bundle_sha256(
    *,
    schema_version: str,
    model_id: str,
    partition: str,
    scoring_timepoint: str,
    roster_sha256: str,
    predictions: Sequence[ModelPoolPrediction],
) -> str:
    ordered = sorted(predictions, key=lambda p: (p.family_id, p.target_id))
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "model_id": model_id,
            "partition": partition,
            "scoring_timepoint": scoring_timepoint,
            "roster_sha256": roster_sha256,
            "prediction_shas": [
                {"target_id": p.target_id, "prediction_sha256": p.prediction_sha256}
                for p in ordered
            ],
        }
    )


def build_prediction_bundle(
    *,
    model_id: str,
    enrolled_roster: EnrolledRoster,
    predictions: Sequence[ModelPoolPrediction],
    scoring_timepoint: str = TIMEPOINT_RAW,
) -> ModelPredictionBundle:
    """Wrap verified per-target predictions into a roster-bound ModelPredictionBundle."""
    verify_enrolled_roster_integrity(enrolled_roster)
    validate_timepoint(scoring_timepoint)
    if model_id not in LOCKED_MODEL_IDS:
        raise TrackB1ContractError(f"Unknown model_id `{model_id}`")

    verified: List[ModelPoolPrediction] = []
    seen_tids: set[str] = set()
    for p in predictions:
        verify_prediction_integrity(p)
        if p.model_id != model_id:
            raise TrackB1IntegrityError(
                f"Bundle model_id mismatch: expected `{model_id}`, got `{p.model_id}`"
            )
        if p.partition != enrolled_roster.partition:
            raise TrackB1IntegrityError(
                f"Bundle partition mismatch on `{p.target_id}`: expected `{enrolled_roster.partition}`, got `{p.partition}`"
            )
        if p.scoring_timepoint != scoring_timepoint:
            raise TrackB1IntegrityError(
                f"Bundle timepoint mismatch on `{p.target_id}`: expected `{scoring_timepoint}`, got `{p.scoring_timepoint}`"
            )
        if p.target_id in seen_tids:
            raise TrackB1ContractError(f"Duplicate target_id `{p.target_id}` in prediction bundle")
        seen_tids.add(p.target_id)
        verified.append(p)

    verified.sort(key=lambda p: (p.family_id, p.target_id))
    bsha = compute_predictions_bundle_sha256(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        partition=enrolled_roster.partition,
        scoring_timepoint=scoring_timepoint,
        roster_sha256=enrolled_roster.roster_sha256,
        predictions=verified,
    )
    return ModelPredictionBundle(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        partition=enrolled_roster.partition,
        scoring_timepoint=scoring_timepoint,
        roster_sha256=enrolled_roster.roster_sha256,
        predictions=tuple(verified),
        predictions_sha256=bsha,
    )


def verify_prediction_bundle_integrity(bundle: ModelPredictionBundle) -> ModelPredictionBundle:
    """Re-verify every prediction and bundle-level predictions_sha256."""
    if not isinstance(bundle, ModelPredictionBundle):
        raise TrackB1ContractError(
            f"Expected ModelPredictionBundle; got {type(bundle).__name__}"
        )
    if bundle.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"PredictionBundle schema_version `{bundle.schema_version}` != `{SCHEMA_VERSION}`"
        )
    if bundle.model_id not in LOCKED_MODEL_IDS:
        raise TrackB1ContractError(f"Invalid bundle model_id `{bundle.model_id}`")
    validate_timepoint(bundle.scoring_timepoint)
    require_valid_sha256_hex(bundle.roster_sha256, "bundle.roster_sha256")
    require_valid_sha256_hex(bundle.predictions_sha256, "bundle.predictions_sha256")
    seen_tids: set[str] = set()
    for p in bundle.predictions:
        verify_prediction_integrity(p)
        if p.model_id != bundle.model_id:
            raise TrackB1IntegrityError(f"Prediction model_id `{p.model_id}` != bundle `{bundle.model_id}`")
        if p.partition != bundle.partition:
            raise TrackB1IntegrityError(f"Prediction partition `{p.partition}` != bundle `{bundle.partition}`")
        if p.scoring_timepoint != bundle.scoring_timepoint:
            raise TrackB1IntegrityError(
                f"Prediction timepoint `{p.scoring_timepoint}` != bundle `{bundle.scoring_timepoint}`"
            )
        if p.target_id in seen_tids:
            raise TrackB1IntegrityError(f"Duplicate target_id `{p.target_id}` in bundle")
        seen_tids.add(p.target_id)
    actual_bsha = compute_predictions_bundle_sha256(
        schema_version=bundle.schema_version,
        model_id=bundle.model_id,
        partition=bundle.partition,
        scoring_timepoint=bundle.scoring_timepoint,
        roster_sha256=bundle.roster_sha256,
        predictions=bundle.predictions,
    )
    if actual_bsha != bundle.predictions_sha256:
        raise TrackB1IntegrityError(
            f"PredictionBundle predictions_sha256 mismatch: declared `{bundle.predictions_sha256}`, "
            f"computed `{actual_bsha}`"
        )
    return bundle


def _score_b0_native(ft: TargetFeatureTable) -> np.ndarray:
    return ft.native_ranking_score.astype(np.float64, copy=True)


def _score_b0_phys(ft: TargetFeatureTable) -> np.ndarray:
    scores = np.empty(STRICT_POOL_SIZE, dtype=np.float64)
    for s in range(STRICT_POOL_SIZE):
        clash_v = float(ft.clash_lt2_per_atom[s])
        o3p_p = bool(ft.o3p_present_mask[s])
        o3p_v = float(ft.o3p_bad_frac[s]) if o3p_p else 0.0
        nat_v = float(ft.native_ranking_score[s])

        clash_ok = clash_v <= CLASH_THRESHOLD_PER_ATOM
        o3p_ok = (not o3p_p) or (o3p_v <= B0_PHYS_MAX_O3P_BAD_FRAC)
        if clash_ok and o3p_ok:
            scores[s] = 10.0 + nat_v
        else:
            penalty = max(0.0, clash_v - CLASH_THRESHOLD_PER_ATOM) + (
                max(0.0, o3p_v - B0_PHYS_MAX_O3P_BAD_FRAC) if o3p_p else 0.0
            )
            scores[s] = -penalty
    return np.where(scores == 0.0, 0.0, scores)


def score_feature_table_blind(
    ft: TargetFeatureTable,
    *,
    model_id: str,
    fitted_model: Optional[FittedLinearBTModel] = None,
    scoring_timepoint: str = TIMEPOINT_RAW,
    slot_delivery_event_ids: Optional[Sequence[str]] = None,
    arm_slot_status_overrides: Optional[Sequence[Optional[str]]] = None,
) -> ModelPoolPrediction:
    """Score a verified blind TargetFeatureTable with zero access to supervision or labels."""
    if not isinstance(ft, TargetFeatureTable):
        raise TrackB1ContractError(
            f"score_feature_table_blind requires TargetFeatureTable; got {type(ft).__name__}"
        )
    verify_feature_table_integrity(ft)
    validate_timepoint(scoring_timepoint)
    if model_id not in LOCKED_MODEL_IDS:
        raise TrackB1ContractError(
            f"Unknown model_id `{model_id}`; locked={LOCKED_MODEL_IDS}"
        )

    source_model_sha: Optional[str] = None
    if model_id == "B0_native":
        raw_scores = _score_b0_native(ft)
    elif model_id == "B0_phys":
        raw_scores = _score_b0_phys(ft)
    else:
        if fitted_model is None:
            raise TrackB1ContractError(
                f"Learned model `{model_id}` requires a FittedLinearBTModel instance"
            )
        verify_fitted_model_integrity(fitted_model)
        if fitted_model.model_id != model_id:
            raise TrackB1ContractError(
                f"Model ID mismatch: requested `{model_id}`, got fitted `{fitted_model.model_id}`"
            )
        source_model_sha = fitted_model.model_sha256
        Z = fitted_model.standardizer.transform(ft.X, ft.X_present)
        raw_scores = Z @ fitted_model.weights
        raw_scores = np.where(raw_scores == 0.0, 0.0, raw_scores).astype(np.float64)

    if not np.all(np.isfinite(raw_scores)):
        raise TrackB1IntegrityError(
            f"Non-finite prediction score on `{ft.target_id}` under `{model_id}`"
        )

    nat_tuple = tuple(float(v) for v in ft.native_ranking_score)
    scores_tuple = tuple(float(v) for v in raw_scores)
    ranked = rank_candidates_deterministic(
        scores=scores_tuple,
        native_ranking_scores=nat_tuple,
        slot_ids=ft.slot_ids,
    )

    if slot_delivery_event_ids is None:
        if scoring_timepoint == TIMEPOINT_RAW:
            ev_tuple = tuple(
                default_raw_delivery_event_id(ft.pool_manifest_sha256, s) for s in REQUIRED_SLOT_IDS
            )
        else:
            ev_tuple = tuple(
                f"{scoring_timepoint}:{model_id}:{ft.pool_manifest_sha256}:slot{s}"
                for s in REQUIRED_SLOT_IDS
            )
    else:
        if len(slot_delivery_event_ids) != STRICT_POOL_SIZE:
            raise TrackB1ContractError(
                f"slot_delivery_event_ids must have length {STRICT_POOL_SIZE}"
            )
        ev_tuple = tuple(
            validate_nonempty_str(e, f"slot_delivery_event_ids[{i}]")
            for i, e in enumerate(slot_delivery_event_ids)
        )

    ov_tuple: Optional[Tuple[Optional[str], ...]] = None
    if arm_slot_status_overrides is not None:
        if len(arm_slot_status_overrides) != STRICT_POOL_SIZE:
            raise TrackB1ContractError(
                f"arm_slot_status_overrides must have length {STRICT_POOL_SIZE}"
            )
        for ov in arm_slot_status_overrides:
            if ov is not None and ov not in VALID_DELIVERY_STATUSES:
                raise TrackB1ContractError(f"Invalid arm_slot_status_override `{ov!r}`")
        ov_tuple = tuple(arm_slot_status_overrides)

    pred_sha = compute_prediction_sha256(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        target_id=ft.target_id,
        family_id=ft.family_id,
        partition=ft.partition,
        release_date=ft.release_date,
        pool_manifest_sha256=ft.pool_manifest_sha256,
        slot_ids=ft.slot_ids,
        slot_coords_sha256=ft.coords_sha256,
        native_ranking_scores=nat_tuple,
        scores=scores_tuple,
        ranked_slot_ids=ranked,
        top1_slot_id=int(ranked[0]),
        scoring_timepoint=scoring_timepoint,
        slot_delivery_event_ids=ev_tuple,
        arm_slot_status_overrides=ov_tuple,
        source_model_sha256=source_model_sha,
    )
    pred = ModelPoolPrediction(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        target_id=ft.target_id,
        family_id=ft.family_id,
        partition=ft.partition,
        release_date=ft.release_date,
        pool_manifest_sha256=ft.pool_manifest_sha256,
        slot_ids=ft.slot_ids,
        slot_coords_sha256=ft.coords_sha256,
        native_ranking_scores=nat_tuple,
        scores=scores_tuple,
        ranked_slot_ids=ranked,
        top1_slot_id=int(ranked[0]),
        scoring_timepoint=scoring_timepoint,
        slot_delivery_event_ids=ev_tuple,
        arm_slot_status_overrides=ov_tuple,
        source_model_sha256=source_model_sha,
        prediction_sha256=pred_sha,
    )
    return verify_prediction_integrity(pred)


def _validate_blind_pools_against_roster(
    blind_pools: Sequence[BlindTargetPool],
    enrolled_roster: EnrolledRoster,
) -> Tuple[BlindTargetPool, ...]:
    verify_enrolled_roster_integrity(enrolled_roster)
    roster_map = enrolled_roster.target_map()
    by_tid: Dict[str, BlindTargetPool] = {}
    for p in blind_pools:
        verify_blind_target_pool_integrity(p)
        if p.target_id in by_tid:
            raise TrackB1ContractError(f"Duplicate blind pool `{p.target_id}`")
        by_tid[p.target_id] = p
    if set(by_tid.keys()) != set(roster_map.keys()):
        raise TrackB1IntegrityError(
            f"Blind pools do not match enrolled_roster S=10 targets: "
            f"missing={sorted(set(roster_map.keys()) - set(by_tid.keys()))}, "
            f"extra={sorted(set(by_tid.keys()) - set(roster_map.keys()))}"
        )
    ordered: List[BlindTargetPool] = []
    for tid in sorted(by_tid.keys()):
        p = by_tid[tid]
        re_entry = roster_map[tid]
        if (
            p.partition != enrolled_roster.partition
            or p.registry_id != enrolled_roster.registry_id
            or p.family_id != re_entry.family_id
            or p.release_date != re_entry.release_date
            or p.pool_manifest_sha256 != re_entry.pool_manifest_sha256
            or tuple(c.coords_sha256 for c in p.candidates) != re_entry.slot_coords_sha256
        ):
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{tid}` fails cryptographic match against EnrolledRoster"
            )
        ordered.append(p)
    ordered.sort(key=lambda p: (p.family_id, p.target_id))
    return tuple(ordered)


def build_learned_arm_provenance(
    *,
    fitted_model: FittedLinearBTModel,
    dev_refit_receipt: DevRefitReceipt,
    blind_pools: Sequence[BlindTargetPool],
    enrolled_roster: EnrolledRoster,
    scoring_timepoint: str = TIMEPOINT_RAW,
) -> Tuple[ModelPredictionBundle, ArmProvenanceReceipt]:
    """Deterministically score blind pools with a verified frozen B1_* model and sign whole-arm provenance."""
    verify_fitted_model_integrity(fitted_model)
    verify_dev_refit_receipt_integrity(dev_refit_receipt)
    validate_timepoint(scoring_timepoint)
    if fitted_model.model_id != dev_refit_receipt.model_id:
        raise TrackB1IntegrityError(
            f"Fitted model `{fitted_model.model_id}` != dev_refit_receipt `{dev_refit_receipt.model_id}`"
        )
    if fitted_model.model_sha256 != dev_refit_receipt.model_sha256:
        raise TrackB1IntegrityError("Fitted model_sha256 != dev_refit_receipt.model_sha256")
    if not dev_refit_receipt.single_refit_verified:
        raise TrackB1IntegrityError("dev_refit_receipt.single_refit_verified must be True")
    if dev_refit_receipt.min_inner_train_fit_active_families < MIN_ACTIVE_TRAIN_FAMILIES:
        raise TrackB1InfeasibleTrainingError(
            f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
            "dev_refit_receipt inner fit had < 2 active training families"
        )

    ordered_pools = _validate_blind_pools_against_roster(blind_pools, enrolled_roster)
    fts = [extract_features_for_pool(p) for p in ordered_pools]
    preds = [
        score_feature_table_blind(
            ft,
            model_id=fitted_model.model_id,
            fitted_model=fitted_model,
            scoring_timepoint=scoring_timepoint,
        )
        for ft in fts
    ]
    bundle = build_prediction_bundle(
        model_id=fitted_model.model_id,
        enrolled_roster=enrolled_roster,
        predictions=preds,
        scoring_timepoint=scoring_timepoint,
    )
    pools_digest = compute_roster_pools_digest_sha256(enrolled_roster)
    rsha = compute_arm_provenance_receipt_sha256(
        schema_version=SCHEMA_VERSION,
        provenance_kind=PROVENANCE_FROZEN_LEARNED_MODEL,
        model_id=fitted_model.model_id,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        scoring_timepoint=scoring_timepoint,
        blind_pools_digest_sha256=pools_digest,
        predictions_sha256=bundle.predictions_sha256,
        model_sha256=fitted_model.model_sha256,
        dev_refit_receipt_sha256=dev_refit_receipt.receipt_sha256,
        dev_roster_sha256=dev_refit_receipt.dev_roster_sha256,
    )
    receipt = verify_arm_provenance_receipt_integrity(
        ArmProvenanceReceipt(
            schema_version=SCHEMA_VERSION,
            provenance_kind=PROVENANCE_FROZEN_LEARNED_MODEL,
            model_id=fitted_model.model_id,
            enrolled_roster_sha256=enrolled_roster.roster_sha256,
            scoring_timepoint=scoring_timepoint,
            blind_pools_digest_sha256=pools_digest,
            predictions_sha256=bundle.predictions_sha256,
            model_sha256=fitted_model.model_sha256,
            dev_refit_receipt_sha256=dev_refit_receipt.receipt_sha256,
            dev_roster_sha256=dev_refit_receipt.dev_roster_sha256,
            receipt_sha256=rsha,
        )
    )
    return bundle, receipt


def build_baseline_arm_provenance(
    *,
    model_id: str,
    blind_pools: Sequence[BlindTargetPool],
    enrolled_roster: EnrolledRoster,
    scoring_timepoint: str = TIMEPOINT_RAW,
) -> Tuple[ModelPredictionBundle, ArmProvenanceReceipt]:
    """Deterministically recompute B0_native / B0_phys from blind pools and sign whole-arm provenance."""
    if model_id not in BASELINE_MODEL_IDS:
        raise TrackB1ContractError(
            f"build_baseline_arm_provenance supports ONLY {BASELINE_MODEL_IDS}; got `{model_id}`"
        )
    validate_timepoint(scoring_timepoint)
    ordered_pools = _validate_blind_pools_against_roster(blind_pools, enrolled_roster)
    fts = [extract_features_for_pool(p) for p in ordered_pools]
    preds = [
        score_feature_table_blind(
            ft,
            model_id=model_id,
            fitted_model=None,
            scoring_timepoint=scoring_timepoint,
        )
        for ft in fts
    ]
    bundle = build_prediction_bundle(
        model_id=model_id,
        enrolled_roster=enrolled_roster,
        predictions=preds,
        scoring_timepoint=scoring_timepoint,
    )
    pools_digest = compute_roster_pools_digest_sha256(enrolled_roster)
    rsha = compute_arm_provenance_receipt_sha256(
        schema_version=SCHEMA_VERSION,
        provenance_kind=PROVENANCE_SIGNED_DETERMINISTIC_BASELINE,
        model_id=model_id,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        scoring_timepoint=scoring_timepoint,
        blind_pools_digest_sha256=pools_digest,
        predictions_sha256=bundle.predictions_sha256,
        model_sha256=None,
        dev_refit_receipt_sha256=None,
        dev_roster_sha256=None,
    )
    receipt = verify_arm_provenance_receipt_integrity(
        ArmProvenanceReceipt(
            schema_version=SCHEMA_VERSION,
            provenance_kind=PROVENANCE_SIGNED_DETERMINISTIC_BASELINE,
            model_id=model_id,
            enrolled_roster_sha256=enrolled_roster.roster_sha256,
            scoring_timepoint=scoring_timepoint,
            blind_pools_digest_sha256=pools_digest,
            predictions_sha256=bundle.predictions_sha256,
            model_sha256=None,
            dev_refit_receipt_sha256=None,
            dev_roster_sha256=None,
            receipt_sha256=rsha,
        )
    )
    return bundle, receipt


# ---------------------------------------------------------------------------
# Inner-CV Fitting (Every-Fit >= 2 Active Training Families Enforced!)
# ---------------------------------------------------------------------------


def _inner_val_per_family_top1_utility(
    val_fts: Sequence[TargetFeatureTable],
    val_sups: Sequence[TargetSupervisionRecord],
    w_hat: np.ndarray,
    standardizer: FoldStandardizer,
) -> Dict[str, float]:
    """Conservative Top-1 RAW utility per validation family (`?` -> 0.0 inside inner CV)."""
    fam_vals: Dict[str, List[float]] = {}
    for ft, sup in zip(val_fts, val_sups):
        Z = standardizer.transform(ft.X, ft.X_present)
        sc = Z @ w_hat
        ranked = rank_candidates_deterministic(
            scores=sc.tolist(),
            native_ranking_scores=ft.native_ranking_score.tolist(),
            slot_ids=ft.slot_ids,
        )
        u_top1 = sup.slots[ranked[0]].raw_pr_dockq
        fam_vals.setdefault(ft.family_id, []).append(0.0 if u_top1 is None else float(u_top1))
    return {fid: float(np.mean(vals)) for fid, vals in sorted(fam_vals.items())}


def fit_linear_bt_with_inner_cv(
    train_feature_tables: Sequence[TargetFeatureTable],
    train_supervisions: Sequence[TargetSupervisionRecord],
    *,
    enrolled_roster: EnrolledRoster,
    blind_pools: Optional[Sequence[BlindTargetPool]] = None,
    supervision_table: Optional[SupervisionTable] = None,
    allow_roster_family_subset: bool = False,
    model_id: str = PRIMARY_MODEL_ID,
    l2_grid: Sequence[float] = L2_REG_GRID,
    standardize_method: str = "robust_median_iqr",
    inner_n_folds: int = 5,
    inner_seed: int = 701,
    min_active_train_families: int = MIN_ACTIVE_TRAIN_FAMILIES,
) -> FittedLinearBTModel:
    """Fit a Track B1 Linear-BT model strictly on verified DEV training data via inner family CV.

    Fail-closed on:
      - Any non-DEV partition or release_date > 2021-09-30 (even on direct inner-fit calls!),
      - Duplicate targets or split families,
      - Mismatched pool_manifest_sha256 / per-slot coords_sha256 / recomputed feature_table_sha256,
      - Fewer than `min_active_train_families (2)` active training families in the overall fit
        OR in ANY actual inner training fold (`STOP_AT_ADAPTER (INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES)`!).
    """
    if model_id not in LEARNED_MODEL_IDS:
        raise TrackB1ContractError(
            f"fit_linear_bt_with_inner_cv supports {LEARNED_MODEL_IDS}; got `{model_id}`"
        )
    if isinstance(min_active_train_families, bool) or not isinstance(min_active_train_families, int) or min_active_train_families < 1:
        raise TrackB1ContractError(
            f"min_active_train_families must be int >= 1; got {min_active_train_families!r}"
        )

    tr_fts, tr_sups = validate_dev_training_bundle_strict(
        feature_tables=train_feature_tables,
        supervisions=train_supervisions,
        enrolled_roster=enrolled_roster,
        blind_pools=blind_pools,
        supervision_table=supervision_table,
        allow_roster_family_subset=allow_roster_family_subset,
    )

    feature_indices = get_feature_indices_for_model(model_id)
    l2_tuple = tuple(float(x) for x in l2_grid)
    if len(l2_tuple) == 0 or any((not math.isfinite(x) or x <= 0.0) for x in l2_tuple):
        raise TrackB1ContractError("l2_grid must be non-empty positive finite floats")

    fam_vp_counts: Dict[str, int] = {}
    fam_tgt_counts: Dict[str, int] = {}
    for ft, sup in zip(tr_fts, tr_sups):
        fam_vp_counts[ft.family_id] = fam_vp_counts.get(ft.family_id, 0) + _count_target_raw_valid_pairs(sup)
        fam_tgt_counts[ft.family_id] = fam_tgt_counts.get(ft.family_id, 0) + 1
    unique_fams = sorted(fam_vp_counts.keys())
    active_fams = sorted(f for f, cnt in fam_vp_counts.items() if cnt > 0)

    if len(active_fams) == 0:
        raise TrackB1InfeasibleTrainingError(
            f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
            "0 active training families with valid ordered pairs"
        )
    if len(active_fams) < min_active_train_families:
        raise TrackB1InfeasibleTrainingError(
            f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
            f"Only {len(active_fams)} active training family/families; "
            f"minimum required is {min_active_train_families}"
        )

    pool_by_tid = {p.target_id: p for p in blind_pools} if blind_pools is not None else None
    inner_grid_metrics: List[Dict[str, Any]] = []
    min_inner_fit_active = len(active_fams)

    if len(l2_tuple) > 1:
        # Simulate & enforce EVERY actual inner training fit has >= min_active_train_families (2)!
        sim_inner = simulate_nested_cv_feasibility(
            family_target_counts=fam_tgt_counts,
            active_family_ids=active_fams,
            inner_n_folds=inner_n_folds,
            inner_seed=inner_seed,
            final_refit_inner_n_folds=inner_n_folds,
            final_refit_inner_seed=inner_seed,
            l2_grid_size=len(l2_tuple),
            min_active_train_families=min_active_train_families,
            check_outer_cv=False,
        )
        if not sim_inner.feasible:
            raise TrackB1InfeasibleTrainingError(
                f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
                f"Inner CV infeasible (every actual inner training fit requires >= {min_active_train_families} "
                f"active families; violations={list(sim_inner.violations)})"
            )
        min_inner_fit_active = sim_inner.min_active_final_refit_inner_fit

        inner_fold_map = make_family_grouped_folds(
            [ft.family_id for ft in tr_fts],
            n_folds=inner_n_folds,
            seed=inner_seed,
            active_family_ids=active_fams,
        )
        K_in = max(inner_fold_map.values()) + 1

        # Re-verify every inner fold disjointness & active-family floor directly
        for kf in range(K_in):
            in_tr_fams = {ft.family_id for ft in tr_fts if inner_fold_map[ft.family_id] != kf}
            in_va_fams = {ft.family_id for ft in tr_fts if inner_fold_map[ft.family_id] == kf}
            if in_tr_fams & in_va_fams:
                raise TrackB1IntegrityError(
                    f"Inner CV family leakage detected: overlap={sorted(in_tr_fams & in_va_fams)}"
                )
            n_act_in_tr = sum(1 for f in in_tr_fams if fam_vp_counts[f] > 0)
            if n_act_in_tr < min_active_train_families:
                raise TrackB1InfeasibleTrainingError(
                    f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
                    f"Inner training fold {kf} has G_fit_active={n_act_in_tr} < {min_active_train_families}"
                )

        best_key: Optional[Tuple[float, int, float, float]] = None
        selected_l2 = l2_tuple[0]

        for lam in l2_tuple:
            oof_family_utils: Dict[str, float] = {}
            computable_val_losses: List[float] = []
            n_uncomputable_val_folds = 0

            for kf in range(K_in):
                in_tr_fts = [ft for ft in tr_fts if inner_fold_map[ft.family_id] != kf]
                in_tr_sups = [
                    sup for ft, sup in zip(tr_fts, tr_sups) if inner_fold_map[ft.family_id] != kf
                ]
                in_va_fts = [ft for ft in tr_fts if inner_fold_map[ft.family_id] == kf]
                in_va_sups = [
                    sup for ft, sup in zip(tr_fts, tr_sups) if inner_fold_map[ft.family_id] == kf
                ]
                in_tr_pools = (
                    [pool_by_tid[ft.target_id] for ft in in_tr_fts] if pool_by_tid is not None else None
                )
                in_va_pools = (
                    [pool_by_tid[ft.target_id] for ft in in_va_fts] if pool_by_tid is not None else None
                )

                in_std = fit_fold_standardizer(
                    in_tr_fts,
                    feature_indices=feature_indices,
                    method=standardize_method,
                    enrolled_roster=enrolled_roster,
                    allow_roster_family_subset=True,
                )
                D_in, y_in, sw_in, audit_in = build_hierarchical_pairwise_dataset(
                    in_tr_fts,
                    in_tr_sups,
                    in_std,
                    enrolled_roster=enrolled_roster,
                    blind_pools=in_tr_pools,
                    supervision_table=supervision_table,
                    allow_roster_family_subset=True,
                )
                if audit_in.n_families_active < min_active_train_families:
                    raise TrackB1InfeasibleTrainingError(
                        f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
                        f"Inner training fold {kf} had G_fit_active={audit_in.n_families_active} "
                        f"< {min_active_train_families}"
                    )
                w_in, _ = fit_linear_bradley_terry_fp64(
                    D_in, y_in, sw_in, l2_reg=lam, n_features=len(feature_indices)
                )

                fam_u_map = _inner_val_per_family_top1_utility(in_va_fts, in_va_sups, w_in, in_std)
                for fid, uval in fam_u_map.items():
                    oof_family_utils[fid] = uval

                D_va, y_va, sw_va, _ = build_hierarchical_pairwise_dataset(
                    in_va_fts,
                    in_va_sups,
                    in_std,
                    enrolled_roster=enrolled_roster,
                    blind_pools=in_va_pools,
                    supervision_table=supervision_table,
                    allow_roster_family_subset=True,
                )
                val_loss = _weighted_logistic_loss(w_in, D_va, y_va, sw_va)
                if val_loss is None:
                    n_uncomputable_val_folds += 1
                else:
                    computable_val_losses.append(val_loss)

            mean_u = float(np.mean([oof_family_utils[f] for f in unique_fams]))
            mean_loss: Optional[float] = (
                float(np.mean(computable_val_losses)) if computable_val_losses else None
            )
            inner_grid_metrics.append(
                {
                    "l2_reg": lam,
                    "family_equal_inner_oof_top1_utility_conservative": mean_u,
                    "mean_computable_inner_pairwise_logloss": mean_loss,
                    "n_computable_val_loss_folds": len(computable_val_losses),
                    "n_uncomputable_val_loss_folds": n_uncomputable_val_folds,
                }
            )
            has_loss = 1 if mean_loss is not None else 0
            loss_term = -round(mean_loss, 12) if mean_loss is not None else 0.0
            cand_key = (round(mean_u, 12), has_loss, loss_term, lam)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                selected_l2 = lam

        inner_cv_summary: Dict[str, Any] = {
            "mode": "inner_family_grouped_cv",
            "n_inner_folds": K_in,
            "inner_seed": int(inner_seed),
            "n_train_families_total": len(unique_fams),
            "n_train_families_active": len(active_fams),
            "min_inner_train_fit_active_families": int(min_inner_fit_active),
            "selected_l2": selected_l2,
            "tie_break_rule": "max_family_equal_conservative_top1_then_min_computable_logloss_then_max_l2",
            "grid_metrics": inner_grid_metrics,
        }
    else:
        selected_l2 = l2_tuple[0]
        inner_cv_summary = {
            "mode": "single_l2_locked",
            "n_inner_folds": 0,
            "inner_seed": int(inner_seed),
            "n_train_families_total": len(unique_fams),
            "n_train_families_active": len(active_fams),
            "min_inner_train_fit_active_families": len(active_fams),
            "selected_l2": selected_l2,
            "tie_break_rule": "single_grid_point",
            "grid_metrics": [],
        }

    # Single deterministic refit on provided DEV training set with strictly fold-internal standardizer
    full_std = fit_fold_standardizer(
        tr_fts,
        feature_indices=feature_indices,
        method=standardize_method,
        enrolled_roster=enrolled_roster,
        allow_roster_family_subset=allow_roster_family_subset,
    )
    D_full, y_full, sw_full, audit_full = build_hierarchical_pairwise_dataset(
        tr_fts,
        tr_sups,
        full_std,
        enrolled_roster=enrolled_roster,
        blind_pools=blind_pools,
        supervision_table=supervision_table,
        allow_roster_family_subset=allow_roster_family_subset,
    )
    w_final, opt_info = fit_linear_bradley_terry_fp64(
        D_full, y_full, sw_full, l2_reg=selected_l2, n_features=len(feature_indices)
    )

    trained_binding_sha = sha256_hex_json(
        {
            "schema_version": SCHEMA_VERSION,
            "partition": "DEV",
            "registry_id": enrolled_roster.registry_id,
            "trained_targets": [
                {
                    "target_id": ft.target_id,
                    "family_id": ft.family_id,
                    "release_date": ft.release_date,
                    "pool_manifest_sha256": ft.pool_manifest_sha256,
                    "feature_table_sha256": ft.feature_table_sha256,
                    "supervision_sha256": sup.supervision_sha256,
                }
                for ft, sup in zip(tr_fts, tr_sups)
            ],
        }
    )

    model_sha = compute_fitted_model_sha256(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        trained_partition="DEV",
        trained_roster_sha256=trained_binding_sha,
        feature_indices=feature_indices,
        standardizer_sha256=full_std.standardizer_sha256,
        selected_l2=selected_l2,
        weights=w_final,
    )

    dev_refit_receipt: Optional[DevRefitReceipt] = None
    if not allow_roster_family_subset:
        sup_tbl_sha = (
            supervision_table.table_sha256
            if supervision_table is not None
            else enrolled_roster.expected_supervision_table_sha256
        )
        G_dev_enrolled = len(enrolled_roster.planned_family_ids)
        rsha = compute_dev_refit_receipt_sha256(
            schema_version=SCHEMA_VERSION,
            model_id=model_id,
            dev_roster_sha256=enrolled_roster.roster_sha256,
            dev_supervision_table_sha256=sup_tbl_sha,
            model_sha256=model_sha,
            standardizer_sha256=full_std.standardizer_sha256,
            selected_l2=selected_l2,
            inner_n_folds=int(inner_cv_summary["n_inner_folds"]),
            inner_seed=int(inner_seed),
            G_dev_enrolled=G_dev_enrolled,
            G_dev_active=len(active_fams),
            min_inner_train_fit_active_families=int(min_inner_fit_active),
            single_refit_verified=True,
        )
        dev_refit_receipt = verify_dev_refit_receipt_integrity(
            DevRefitReceipt(
                schema_version=SCHEMA_VERSION,
                model_id=model_id,
                dev_roster_sha256=enrolled_roster.roster_sha256,
                dev_supervision_table_sha256=sup_tbl_sha,
                model_sha256=model_sha,
                standardizer_sha256=full_std.standardizer_sha256,
                selected_l2=selected_l2,
                inner_n_folds=int(inner_cv_summary["n_inner_folds"]),
                inner_seed=int(inner_seed),
                G_dev_enrolled=G_dev_enrolled,
                G_dev_active=len(active_fams),
                min_inner_train_fit_active_families=int(min_inner_fit_active),
                single_refit_verified=True,
                receipt_sha256=rsha,
            )
        )

    model = FittedLinearBTModel(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        is_primary_model=(model_id == PRIMARY_MODEL_ID),
        trained_partition="DEV",
        trained_roster_sha256=trained_binding_sha,
        feature_indices=feature_indices,
        standardizer=full_std,
        selected_l2=selected_l2,
        weights=w_final,
        inner_cv_summary=inner_cv_summary,
        weight_audit=audit_full,
        optimizer_info=opt_info,
        model_sha256=model_sha,
        dev_refit_receipt=dev_refit_receipt,
    )
    return verify_fitted_model_integrity(model)


# ---------------------------------------------------------------------------
# Final Locked B1_45 Fitting Entrypoint (Full DEV Roster, Deterministic Single Refit)
# ---------------------------------------------------------------------------


def fit_final_locked_b1_45(
    dev_pools: Sequence[BlindTargetPool],
    dev_feature_tables: Sequence[TargetFeatureTable],
    dev_supervision_table: SupervisionTable,
    *,
    enrolled_roster: EnrolledRoster,
    inner_n_folds: int = 5,
    inner_seed: int = 701,
    l2_grid: Sequence[float] = L2_REG_GRID,
    standardize_method: str = "robust_median_iqr",
    min_active_train_families: int = MIN_ACTIVE_TRAIN_FAMILIES,
) -> FittedLinearBTModel:
    """Fit the SOLE pre-locked primary model `B1_45` on COMPLETE verified DEV roster (single refit)."""
    verify_supervision_table_integrity(dev_supervision_table)
    dev_sups = [dev_supervision_table.targets[tid] for tid in sorted(dev_supervision_table.targets.keys())]
    return fit_linear_bt_with_inner_cv(
        dev_feature_tables,
        dev_sups,
        enrolled_roster=enrolled_roster,
        blind_pools=dev_pools,
        supervision_table=dev_supervision_table,
        allow_roster_family_subset=False,
        model_id=PRIMARY_MODEL_ID,
        l2_grid=l2_grid,
        standardize_method=standardize_method,
        inner_n_folds=inner_n_folds,
        inner_seed=inner_seed,
        min_active_train_families=min_active_train_families,
    )


# ---------------------------------------------------------------------------
# Outer Family-Grouped Nested CV (DEV Estimate ONLY; Every-Fit Feasibility Pre-Verified!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OuterFoldRecord:
    fold_id: int
    val_families: Tuple[str, ...]
    train_families: Tuple[str, ...]
    fitted_models: Mapping[str, FittedLinearBTModel]


@dataclass(frozen=True)
class OuterCVDevResult:
    """Dev-only outer family-grouped CV output with hard-locked primary model `B1_45`."""

    schema_version: str
    primary_model_id: str
    multi_spec_oof_winner_selection_enabled: bool
    roster_sha256: str
    n_outer_folds: int
    fold_assignment: Mapping[str, int]
    outer_fold_assignment_sha256: str
    feasibility_audit: NestedCVFeasibilityAudit
    folds: Tuple[OuterFoldRecord, ...]
    oof_predictions_by_model: Mapping[str, Tuple[ModelPoolPrediction, ...]]
    oof_bundles_by_model: Mapping[str, ModelPredictionBundle]
    cv_result_sha256: str


def run_outer_nested_cv(
    dev_pools: Sequence[BlindTargetPool],
    dev_feature_tables: Sequence[TargetFeatureTable],
    dev_supervision_table: SupervisionTable,
    *,
    enrolled_roster: EnrolledRoster,
    n_outer_folds: int = 5,
    inner_n_folds: int = 5,
    outer_seed: int = 700,
    inner_seed: int = 701,
    l2_grid: Sequence[float] = L2_REG_GRID,
    standardize_method: str = "robust_median_iqr",
    min_active_train_families: int = MIN_ACTIVE_TRAIN_FAMILIES,
    frozen_outer_folds: Optional[FrozenOuterFoldAssignment] = None,
    frozen_outer_fold_map: Optional[Mapping[str, int]] = None,
) -> OuterCVDevResult:
    """Run outer family-grouped nested CV on the COMPLETE verified DEV roster (DEV estimate ONLY).

    Strictly enforces (B1.V3-2):
      - Label-blind outer-fold assignment frozen ONCE (before any OOF mutation checks).
      - Exact pre-fit simulation verifying EVERY actual outer training fit AND EVERY actual
        inner training fit AND EVERY final-refit inner fit has `>= min_active_train_families (2)`
        active training families (`STOP_AT_ADAPTER (INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES)`).
      - Hard-locked `primary_model_id = "B1_45"` (NO multi-spec OOF winner selection!).
    """
    verify_supervision_table_integrity(dev_supervision_table)
    raw_sups = [dev_supervision_table.targets[tid] for tid in sorted(dev_supervision_table.targets.keys())]
    all_fts, all_sups = validate_dev_training_bundle_strict(
        feature_tables=dev_feature_tables,
        supervisions=raw_sups,
        enrolled_roster=enrolled_roster,
        blind_pools=dev_pools,
        supervision_table=dev_supervision_table,
        allow_roster_family_subset=False,
    )
    pool_by_tid = {p.target_id: p for p in dev_pools}

    fam_to_all = enrolled_roster.family_to_all_target_ids()
    fam_target_counts = {fid: len(tids) for fid, tids in fam_to_all.items()}
    fam_vp_counts: Dict[str, int] = {fid: 0 for fid in fam_target_counts.keys()}
    for ft, sup in zip(all_fts, all_sups):
        fam_vp_counts[ft.family_id] = fam_vp_counts.get(ft.family_id, 0) + _count_target_raw_valid_pairs(sup)
    active_fams = sorted(f for f, cnt in fam_vp_counts.items() if cnt > 0)

    # Freeze outer-fold assignment ONCE (label-blind!)
    if frozen_outer_folds is not None:
        if frozen_outer_folds.enrolled_roster_sha256 != enrolled_roster.roster_sha256:
            raise TrackB1IntegrityError(
                "frozen_outer_folds.enrolled_roster_sha256 != enrolled_roster.roster_sha256"
            )
        fold_map = {f: int(v) for f, v in sorted(frozen_outer_folds.fold_assignment.items())}
        fold_assign_sha = frozen_outer_folds.assignment_sha256
    elif frozen_outer_fold_map is not None:
        fold_map = {str(f): int(v) for f, v in sorted(frozen_outer_fold_map.items())}
        fold_assign_sha = sha256_hex_json({"fold_assignment": fold_map})
    else:
        frozen_obj = freeze_outer_fold_assignment(
            enrolled_roster, n_outer_folds=n_outer_folds, outer_seed=outer_seed
        )
        fold_map = dict(frozen_obj.fold_assignment)
        fold_assign_sha = frozen_obj.assignment_sha256

    # Pre-verify nested-CV EVERY-FIT >= 2 active training families BEFORE fitting!
    feas_audit = simulate_nested_cv_feasibility(
        family_target_counts=fam_target_counts,
        active_family_ids=active_fams,
        n_outer_folds=n_outer_folds,
        inner_n_folds=inner_n_folds,
        outer_seed=outer_seed,
        inner_seed=inner_seed,
        l2_grid_size=len(tuple(l2_grid)),
        min_active_train_families=min_active_train_families,
        check_outer_cv=True,
        frozen_outer_fold_map=fold_map,
    )
    if not feas_audit.feasible:
        raise TrackB1InfeasibleTrainingError(
            f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
            f"Nested CV infeasible before fitting (min_outer={feas_audit.min_active_outer_train_fit}, "
            f"min_inner={feas_audit.min_active_inner_train_fit}, "
            f"min_refit={feas_audit.min_active_final_refit_inner_fit}; "
            f"violations={list(feas_audit.violations)})"
        )

    K_out = max(fold_map.values()) + 1
    preds_acc: Dict[str, List[ModelPoolPrediction]] = {mid: [] for mid in LOCKED_MODEL_IDS}
    fold_records: List[OuterFoldRecord] = []

    for kf in range(K_out):
        tr_fts = [ft for ft in all_fts if fold_map[ft.family_id] != kf]
        tr_sups = [sup for ft, sup in zip(all_fts, all_sups) if fold_map[ft.family_id] != kf]
        tr_pools = [pool_by_tid[ft.target_id] for ft in tr_fts]
        va_fts = [ft for ft in all_fts if fold_map[ft.family_id] == kf]

        tr_fams = tuple(sorted(f for f in fam_target_counts.keys() if fold_map[f] != kf))
        va_fams = tuple(sorted(f for f in fam_target_counts.keys() if fold_map[f] == kf))
        if set(tr_fams) & set(va_fams):
            raise TrackB1IntegrityError(
                f"Outer CV fold {kf} family leakage: overlap={sorted(set(tr_fams) & set(va_fams))}"
            )

        fitted_this_fold: Dict[str, FittedLinearBTModel] = {}
        for mid in LEARNED_MODEL_IDS:
            fitted_this_fold[mid] = fit_linear_bt_with_inner_cv(
                tr_fts,
                tr_sups,
                enrolled_roster=enrolled_roster,
                blind_pools=tr_pools,
                supervision_table=dev_supervision_table,
                allow_roster_family_subset=True,
                model_id=mid,
                l2_grid=l2_grid,
                standardize_method=standardize_method,
                inner_n_folds=inner_n_folds,
                inner_seed=inner_seed + kf * 17,
                min_active_train_families=min_active_train_families,
            )

        for v_ft in va_fts:
            preds_acc["B0_native"].append(
                score_feature_table_blind(v_ft, model_id="B0_native")
            )
            preds_acc["B0_phys"].append(
                score_feature_table_blind(v_ft, model_id="B0_phys")
            )
            for mid in LEARNED_MODEL_IDS:
                preds_acc[mid].append(
                    score_feature_table_blind(
                        v_ft, model_id=mid, fitted_model=fitted_this_fold[mid]
                    )
                )

        fold_records.append(
            OuterFoldRecord(
                fold_id=kf,
                val_families=va_fams,
                train_families=tr_fams,
                fitted_models=fitted_this_fold,
            )
        )

    oof_sorted: Dict[str, Tuple[ModelPoolPrediction, ...]] = {}
    oof_bundles: Dict[str, ModelPredictionBundle] = {}
    for mid in LOCKED_MODEL_IDS:
        sorted_p = tuple(sorted(preds_acc[mid], key=lambda pr: (pr.family_id, pr.target_id)))
        oof_sorted[mid] = sorted_p
        oof_bundles[mid] = build_prediction_bundle(
            model_id=mid,
            enrolled_roster=enrolled_roster,
            predictions=sorted_p,
            scoring_timepoint=TIMEPOINT_RAW,
        )

    cv_sha = sha256_hex_json(
        {
            "schema_version": SCHEMA_VERSION,
            "primary_model_id": PRIMARY_MODEL_ID,
            "roster_sha256": enrolled_roster.roster_sha256,
            "n_outer_folds": K_out,
            "fold_assignment": {f: fold_map[f] for f in sorted(fold_map.keys())},
            "feasibility_audit_sha256": feas_audit.audit_sha256,
            "fold_model_shas": [
                {
                    "fold_id": fr.fold_id,
                    "models": {
                        mid: fr.fitted_models[mid].model_sha256
                        for mid in LEARNED_MODEL_IDS
                    },
                }
                for fr in fold_records
            ],
            "oof_bundle_shas": {
                mid: oof_bundles[mid].predictions_sha256 for mid in LOCKED_MODEL_IDS
            },
        }
    )

    return OuterCVDevResult(
        schema_version=SCHEMA_VERSION,
        primary_model_id=PRIMARY_MODEL_ID,
        multi_spec_oof_winner_selection_enabled=False,
        roster_sha256=enrolled_roster.roster_sha256,
        n_outer_folds=K_out,
        fold_assignment=fold_map,
        outer_fold_assignment_sha256=fold_assign_sha,
        feasibility_audit=feas_audit,
        folds=tuple(fold_records),
        oof_predictions_by_model=oof_sorted,
        oof_bundles_by_model=oof_bundles,
        cv_result_sha256=cv_sha,
    )


run_outer_family_cv_dev = run_outer_nested_cv
