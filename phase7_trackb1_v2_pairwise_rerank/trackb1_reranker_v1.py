"""Phase 7 Track B1 Linear Bradley-Terry Reranker, Exact §453.4 Weighting, & Nested CV.

Implements:
  - Baselines: `B0_native`, `B0_phys` (zero learned parameters).
  - Linear Bradley-Terry models: `B1_19`, `B1_33`, and SOLE pre-locked primary `B1_45`.
  - Strictly fold-internal standardization (`FoldStandardizer`, median/IQR or z-score).
  - Exact hierarchical pairwise weighting (`Codex #1 §453.4`):
      equal weight per active family -> equal weight per active target within family ->
      normalized across valid ordered pairs with exact 50/50 positive/negative half-mass.
  - Explicit logging of zero-valid-pair targets & families (never dropped from eval!).
  - Inner family-grouped CV over pre-locked L2 grid `(0.01, 0.1, 1.0, 10.0)`.
  - Outer family-grouped CV for Dev estimate ONLY (zero multi-spec OOF winner selection!).

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from trackb1_contract_v1 import (
    B0_PHYS_MAX_O3P_BAD_FRAC,
    CLASH_THRESHOLD_PER_ATOM,
    L2_REG_GRID,
    LOCKED_MODEL_IDS,
    PRIMARY_MODEL_ID,
    STRICT_POOL_SIZE,
    TIE_EPSILON,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    sha256_hex_array,
    sha256_hex_bytes,
    sha256_hex_json,
)
from trackb1_features_v1 import (
    BINARY_INDICATOR_FEATURE_INDICES,
    FEATURE_NAMES_45,
    TargetFeatureTable,
    get_feature_indices_for_model,
    rank_candidates_deterministic,
)

_IQR_TO_STD: float = 1.3489795003921634


# ---------------------------------------------------------------------------
# Strictly Fold-Internal Feature Standardization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldStandardizer:
    """Feature standardizer fitted EXCLUSIVELY on training-fold rows."""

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


def fit_fold_standardizer(
    train_tables: Sequence[TargetFeatureTable],
    *,
    feature_indices: Sequence[int],
    method: str = "robust_median_iqr",
) -> FoldStandardizer:
    """Fit FoldStandardizer strictly on `train_tables` (never touches held-out data)."""
    if method not in ("robust_median_iqr", "zscore"):
        raise TrackB1ContractError(
            f"Unsupported standardization method `{method}`; valid=('robust_median_iqr', 'zscore')"
        )
    if len(train_tables) == 0:
        raise TrackB1ContractError("Cannot fit FoldStandardizer on empty train_tables")

    idx_tuple = tuple(int(i) for i in feature_indices)
    p = len(idx_tuple)
    X_all = np.vstack([ft.X for ft in train_tables])
    P_all = np.vstack([ft.X_present for ft in train_tables])

    binary_set = set(BINARY_INDICATOR_FEATURE_INDICES)
    loc = np.zeros(p, dtype=np.float64)
    scale = np.ones(p, dtype=np.float64)
    is_bin: List[bool] = []

    for j, col_idx in enumerate(idx_tuple):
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


def build_hierarchical_pairwise_dataset(
    feature_tables: Sequence[TargetFeatureTable],
    supervisions: Sequence[TargetSupervisionRecord],
    standardizer: FoldStandardizer,
    *,
    tie_eps: float = TIE_EPSILON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, PairwiseWeightAudit]:
    """Construct antisymmetric pairwise Linear-BT arrays with EXACT §453.4 weighting.

    Hierarchy:
      1. Equal weight `1 / G_active` per active family.
      2. Equal weight `1 / (G_active * n_active_targets(f))` per active target in family f.
      3. Normalized across valid ordered pairs within each target with exact 50/50
         positive/negative half-mass: `w_pos = w_neg = W_target / (2 * n_valid_pairs)`.
      4. Zero-valid-pair targets & families are explicitly recorded in `PairwiseWeightAudit`
         and NEVER silently omitted from downstream evaluation denominators.
    """
    if len(feature_tables) != len(supervisions):
        raise TrackB1ContractError(
            f"Length mismatch: {len(feature_tables)} feature_tables vs {len(supervisions)} supervisions"
        )
    p = len(standardizer.feature_indices)

    # Sort deterministically by (family_id, target_id)
    paired = list(zip(feature_tables, supervisions))
    for ft, sup in paired:
        if ft.target_id != sup.target_id or ft.family_id != sup.family_id:
            raise TrackB1IntegrityError(
                f"Mismatched feature table and supervision: "
                f"ft=({ft.family_id},{ft.target_id}), sup=({sup.family_id},{sup.target_id})"
            )
    paired.sort(key=lambda item: (item[0].family_id, item[0].target_id))

    # Collect valid ordered pairs per target
    fam_to_all_targets: Dict[str, List[str]] = {}
    fam_to_active_items: Dict[str, List[Tuple[TargetFeatureTable, np.ndarray, List[Tuple[int, int]]]]] = {}
    zero_targets: List[Dict[str, str]] = []
    target_pair_counts: Dict[str, int] = {}

    for ft, sup in paired:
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

    all_families = sorted(fam_to_all_targets.keys())
    active_families = sorted(fam_to_active_items.keys())
    zero_families = tuple(f for f in all_families if f not in fam_to_active_items)

    G_active = len(active_families)
    if G_active == 0:
        audit = PairwiseWeightAudit(
            n_families_total_in_fold=len(all_families),
            n_families_active=0,
            n_families_zero_valid_pairs=len(zero_families),
            zero_valid_pair_families=zero_families,
            n_targets_total_in_fold=len(paired),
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
                # Positive orientation: x_i - x_j -> y = 1
                D_rows.append(diff)
                y_rows.append(1.0)
                w_rows.append(w_half_pair)
                t_pos_acc += w_half_pair
                # Antisymmetric negative orientation: x_j - x_i -> y = 0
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
        n_targets_total_in_fold=len(paired),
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
) -> float:
    if D.shape[0] == 0:
        return 0.0
    z = D @ w
    # Numerically stable softplus(z) - y * z
    log1p_exp_z = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
    losses = log1p_exp_z - y * z
    return float(np.sum(sample_w * losses))


def fit_linear_bradley_terry_fp64(
    D: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    *,
    l2_reg: float,
    n_features: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Minimize strictly convex L2-regularized pairwise logistic loss via L-BFGS-B (FP64)."""
    if not math.isfinite(float(l2_reg)) or float(l2_reg) <= 0.0:
        raise TrackB1ContractError(f"l2_reg must be positive finite float; got {l2_reg!r}")
    if D.shape[0] == 0:
        return np.zeros(n_features, dtype=np.float64), {
            "converged": True,
            "status": "NO_VALID_TRAINING_PAIRS",
            "nit": 0,
            "final_loss": 0.0,
        }
    if D.shape[1] != n_features:
        raise TrackB1IntegrityError(
            f"Pairwise matrix feature dim mismatch: D.shape[1]={D.shape[1]} != {n_features}"
        )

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
# Fitted Model Artifacts & Strictly Blind Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FittedLinearBTModel:
    """Frozen fitted Linear Bradley-Terry reranker artifact (`B1_19`, `B1_33`, or `B1_45`)."""

    model_id: str
    is_primary_model: bool
    feature_indices: Tuple[int, ...]
    standardizer: FoldStandardizer
    selected_l2: float
    weights: np.ndarray                     # float64 [p]
    inner_cv_summary: Mapping[str, Any]
    weight_audit: PairwiseWeightAudit
    optimizer_info: Mapping[str, Any]
    model_sha256: str


@dataclass(frozen=True)
class ModelPoolPrediction:
    """Blind Top-1 & full-rank prediction for a single S=10 pool."""

    model_id: str
    target_id: str
    family_id: str
    partition: str
    pool_manifest_sha256: str
    slot_ids: Tuple[int, ...]
    scores: Tuple[float, ...]
    ranked_slot_ids: Tuple[int, ...]
    top1_slot_id: int
    prediction_sha256: str


def _score_b0_native(ft: TargetFeatureTable) -> np.ndarray:
    return ft.native_ranking_score.astype(np.float64, copy=True)


def _score_b0_phys(ft: TargetFeatureTable) -> np.ndarray:
    """Fixed physical filter (clash <= 0.005 & O3'-P bad <= 0.05 if present) + native score.

    Zero learned parameters. Candidates passing physical checks receive `10.0 + nat_ranking_score`
    (guaranteed above any failing candidate); failing candidates receive `-excess_penalty` so
    minimal physical violation wins if all 10 fail, with deterministic tie-break by
    `(native_score_desc, slot_id_asc)`.
    """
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
) -> ModelPoolPrediction:
    """Score a blind TargetFeatureTable with zero access to supervision or labels."""
    if not isinstance(ft, TargetFeatureTable):
        raise TrackB1ContractError(
            f"score_feature_table_blind requires TargetFeatureTable; got {type(ft).__name__}"
        )
    if model_id not in LOCKED_MODEL_IDS:
        raise TrackB1ContractError(
            f"Unknown model_id `{model_id}`; locked={LOCKED_MODEL_IDS}"
        )

    if model_id == "B0_native":
        raw_scores = _score_b0_native(ft)
    elif model_id == "B0_phys":
        raw_scores = _score_b0_phys(ft)
    else:
        if fitted_model is None:
            raise TrackB1ContractError(
                f"Learned model `{model_id}` requires a FittedLinearBTModel instance"
            )
        if fitted_model.model_id != model_id:
            raise TrackB1ContractError(
                f"Model ID mismatch: requested `{model_id}`, got fitted `{fitted_model.model_id}`"
            )
        Z = fitted_model.standardizer.transform(ft.X, ft.X_present)
        raw_scores = Z @ fitted_model.weights
        raw_scores = np.where(raw_scores == 0.0, 0.0, raw_scores).astype(np.float64)

    if not np.all(np.isfinite(raw_scores)):
        raise TrackB1IntegrityError(
            f"Non-finite prediction score on `{ft.target_id}` under `{model_id}`"
        )

    ranked = rank_candidates_deterministic(
        scores=raw_scores.tolist(),
        native_ranking_scores=ft.native_ranking_score.tolist(),
        slot_ids=ft.slot_ids,
    )
    scores_tuple = tuple(float(v) for v in raw_scores)
    pred_sha = sha256_hex_json(
        {
            "model_id": model_id,
            "target_id": ft.target_id,
            "family_id": ft.family_id,
            "partition": ft.partition,
            "pool_manifest_sha256": ft.pool_manifest_sha256,
            "scores": list(scores_tuple),
            "ranked_slot_ids": list(ranked),
        }
    )
    return ModelPoolPrediction(
        model_id=model_id,
        target_id=ft.target_id,
        family_id=ft.family_id,
        partition=ft.partition,
        pool_manifest_sha256=ft.pool_manifest_sha256,
        slot_ids=ft.slot_ids,
        scores=scores_tuple,
        ranked_slot_ids=ranked,
        top1_slot_id=int(ranked[0]),
        prediction_sha256=pred_sha,
    )


# ---------------------------------------------------------------------------
# Deterministic Family-Grouped CV Splits & Nested Fold Fitting
# ---------------------------------------------------------------------------


def make_family_grouped_folds(
    family_ids: Sequence[str],
    *,
    n_folds: int,
    seed: int,
) -> Dict[str, int]:
    """Deterministically assign whole families to balanced folds `0..K-1`.

    Uses SHA-256 ordering (zero dependence on Python hash randomization or global RNG).
    """
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise TrackB1ContractError(f"n_folds must be int >= 2; got {n_folds!r}")

    fam_counts: Dict[str, int] = {}
    for fid in family_ids:
        fam_counts[str(fid)] = fam_counts.get(str(fid), 0) + 1

    unique_fams = sorted(fam_counts.keys())
    if len(unique_fams) < 2:
        raise TrackB1ContractError(
            f"Family-grouped CV requires >= 2 distinct families; got {len(unique_fams)}"
        )

    K = min(n_folds, len(unique_fams))
    # Sort descending by family size, breaking ties deterministically via SHA-256(seed|fid)
    ordered_fams = sorted(
        unique_fams,
        key=lambda f: (-fam_counts[f], sha256_hex_bytes(f"{seed}|{f}".encode("utf-8"))),
    )
    fold_loads = [0] * K
    fold_fam_counts = [0] * K
    assignment: Dict[str, int] = {}
    for fid in ordered_fams:
        # Pick least-loaded fold (targets first, then family count, then fold id)
        best_fold = min(
            range(K),
            key=lambda k: (fold_loads[k], fold_fam_counts[k], k),
        )
        assignment[fid] = best_fold
        fold_loads[best_fold] += fam_counts[fid]
        fold_fam_counts[best_fold] += 1
    return assignment


def _inner_val_family_top1_utility(
    val_fts: Sequence[TargetFeatureTable],
    val_sups: Sequence[TargetSupervisionRecord],
    w_hat: np.ndarray,
    standardizer: FoldStandardizer,
) -> float:
    """Conservative family-equal Top-1 RAW utility on inner validation fold (`?` -> 0.0)."""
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
        # Conservative lower bound inside inner CV only: unknown `?` treated as 0.0
        fam_vals.setdefault(ft.family_id, []).append(0.0 if u_top1 is None else float(u_top1))
    if not fam_vals:
        return 0.0
    fam_means = [float(np.mean(fam_vals[f])) for f in sorted(fam_vals.keys())]
    return float(np.mean(fam_means))


def fit_linear_bt_with_inner_cv(
    train_feature_tables: Sequence[TargetFeatureTable],
    train_supervisions: Sequence[TargetSupervisionRecord],
    *,
    model_id: str = PRIMARY_MODEL_ID,
    l2_grid: Sequence[float] = L2_REG_GRID,
    standardize_method: str = "robust_median_iqr",
    inner_n_folds: int = 5,
    inner_seed: int = 701,
) -> FittedLinearBTModel:
    """Fit a Track B1 Linear-BT model strictly on training-fold data using inner family CV.

    NEVER receives or inspects any held-out outer-fold or test-split data.
    """
    if model_id not in ("B1_19", "B1_33", "B1_45"):
        raise TrackB1ContractError(
            f"fit_linear_bt_with_inner_cv supports ('B1_19','B1_33','B1_45'); got `{model_id}`"
        )
    if len(train_feature_tables) != len(train_supervisions) or len(train_feature_tables) == 0:
        raise TrackB1ContractError(
            "train_feature_tables and train_supervisions must be non-empty and equal length"
        )

    feature_indices = get_feature_indices_for_model(model_id)
    l2_tuple = tuple(float(x) for x in l2_grid)
    if len(l2_tuple) == 0:
        raise TrackB1ContractError("l2_grid must be non-empty")

    # Deterministically sort training pairs by (family_id, target_id)
    paired = sorted(
        zip(train_feature_tables, train_supervisions),
        key=lambda pair: (pair[0].family_id, pair[0].target_id),
    )
    tr_fts = [p[0] for p in paired]
    tr_sups = [p[1] for p in paired]

    unique_fams = sorted({ft.family_id for ft in tr_fts})
    inner_grid_metrics: List[Dict[str, Any]] = []

    if len(unique_fams) >= 2 and len(l2_tuple) > 1:
        inner_fold_map = make_family_grouped_folds(
            [ft.family_id for ft in tr_fts],
            n_folds=inner_n_folds,
            seed=inner_seed,
        )
        K_in = max(inner_fold_map.values()) + 1

        best_key: Optional[Tuple[float, float, int]] = None
        selected_l2 = l2_tuple[0]

        for grid_idx, lam in enumerate(l2_tuple):
            fold_top1_utils: List[float] = []
            fold_val_losses: List[float] = []

            for kf in range(K_in):
                in_tr_fts = [ft for ft in tr_fts if inner_fold_map[ft.family_id] != kf]
                in_tr_sups = [
                    sup for ft, sup in zip(tr_fts, tr_sups) if inner_fold_map[ft.family_id] != kf
                ]
                in_va_fts = [ft for ft in tr_fts if inner_fold_map[ft.family_id] == kf]
                in_va_sups = [
                    sup for ft, sup in zip(tr_fts, tr_sups) if inner_fold_map[ft.family_id] == kf
                ]
                # Fail-closed check: zero family overlap between inner train and inner val
                tr_fset = {ft.family_id for ft in in_tr_fts}
                va_fset = {ft.family_id for ft in in_va_fts}
                if tr_fset & va_fset:
                    raise TrackB1IntegrityError(
                        f"Inner CV family leakage detected: overlap={sorted(tr_fset & va_fset)}"
                    )

                in_std = fit_fold_standardizer(
                    in_tr_fts,
                    feature_indices=feature_indices,
                    method=standardize_method,
                )
                D_in, y_in, sw_in, _ = build_hierarchical_pairwise_dataset(
                    in_tr_fts, in_tr_sups, in_std
                )
                w_in, _ = fit_linear_bradley_terry_fp64(
                    D_in, y_in, sw_in, l2_reg=lam, n_features=len(feature_indices)
                )

                val_u = _inner_val_family_top1_utility(in_va_fts, in_va_sups, w_in, in_std)
                D_va, y_va, sw_va, _ = build_hierarchical_pairwise_dataset(
                    in_va_fts, in_va_sups, in_std
                )
                val_loss = _weighted_logistic_loss(w_in, D_va, y_va, sw_va) if D_va.shape[0] > 0 else 0.0
                fold_top1_utils.append(val_u)
                fold_val_losses.append(val_loss)

            mean_u = float(np.mean(fold_top1_utils))
            mean_loss = float(np.mean(fold_val_losses))
            inner_grid_metrics.append(
                {
                    "l2_reg": lam,
                    "mean_inner_top1_utility_conservative": mean_u,
                    "mean_inner_pairwise_logloss": mean_loss,
                }
            )
            # Maximize conservative Top-1 utility, tie-break by lowest logloss, then grid order
            cand_key = (round(mean_u, 12), -round(mean_loss, 12), -grid_idx)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                selected_l2 = lam

        inner_cv_summary: Dict[str, Any] = {
            "mode": "inner_family_grouped_cv",
            "n_inner_folds": K_in,
            "n_train_families": len(unique_fams),
            "selected_l2": selected_l2,
            "grid_metrics": inner_grid_metrics,
        }
    else:
        selected_l2 = 1.0 if 1.0 in l2_tuple else l2_tuple[0]
        inner_cv_summary = {
            "mode": "single_family_default_l2",
            "n_inner_folds": 0,
            "n_train_families": len(unique_fams),
            "selected_l2": selected_l2,
            "grid_metrics": [],
        }

    # Final refit on the full outer training fold with strictly fold-internal standardizer
    full_std = fit_fold_standardizer(
        tr_fts,
        feature_indices=feature_indices,
        method=standardize_method,
    )
    D_full, y_full, sw_full, audit_full = build_hierarchical_pairwise_dataset(
        tr_fts, tr_sups, full_std
    )
    w_final, opt_info = fit_linear_bradley_terry_fp64(
        D_full, y_full, sw_full, l2_reg=selected_l2, n_features=len(feature_indices)
    )

    model_sha = sha256_hex_json(
        {
            "model_id": model_id,
            "feature_indices": list(feature_indices),
            "standardizer_sha256": full_std.standardizer_sha256,
            "selected_l2": selected_l2,
            "weights_sha256": sha256_hex_array(w_final, dtype=np.float64),
        }
    )

    return FittedLinearBTModel(
        model_id=model_id,
        is_primary_model=(model_id == PRIMARY_MODEL_ID),
        feature_indices=feature_indices,
        standardizer=full_std,
        selected_l2=selected_l2,
        weights=w_final,
        inner_cv_summary=inner_cv_summary,
        weight_audit=audit_full,
        optimizer_info=opt_info,
        model_sha256=model_sha,
    )


# ---------------------------------------------------------------------------
# Outer Family-Grouped CV (Dev Estimate ONLY; Zero Multi-Spec Winner Picking!)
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

    primary_model_id: str
    multi_spec_oof_winner_selection_enabled: bool
    n_outer_folds: int
    fold_assignment: Mapping[str, int]
    folds: Tuple[OuterFoldRecord, ...]
    oof_predictions_by_model: Mapping[str, Tuple[ModelPoolPrediction, ...]]
    cv_result_sha256: str


def run_outer_family_cv_dev(
    dev_feature_tables: Sequence[TargetFeatureTable],
    dev_supervisions: Sequence[TargetSupervisionRecord],
    *,
    n_outer_folds: int = 5,
    inner_n_folds: int = 5,
    outer_seed: int = 700,
    inner_seed: int = 701,
    l2_grid: Sequence[float] = L2_REG_GRID,
    standardize_method: str = "robust_median_iqr",
) -> OuterCVDevResult:
    """Run outer family-grouped CV on DEV for all locked models (Dev estimate ONLY).

    Strictly enforces:
      - Partition == "DEV" for all inputs.
      - Zero family overlap between outer train and outer validation folds.
      - Fold-internal standardization & inner CV regularization selection.
      - Hard-locked `primary_model_id = "B1_45"` (NO multi-spec OOF winner selection!).
    """
    if len(dev_feature_tables) != len(dev_supervisions) or len(dev_feature_tables) == 0:
        raise TrackB1ContractError(
            "dev_feature_tables and dev_supervisions must be non-empty and equal length"
        )
    paired = sorted(
        zip(dev_feature_tables, dev_supervisions),
        key=lambda item: (item[0].family_id, item[0].target_id),
    )
    for ft, sup in paired:
        if ft.partition != "DEV" or sup.partition != "DEV":
            raise TrackB1ContractError(
                f"run_outer_family_cv_dev accepts ONLY DEV partition; "
                f"got ft=`{ft.partition}`, sup=`{sup.partition}` on `{ft.target_id}`"
            )
        if ft.target_id != sup.target_id or ft.family_id != sup.family_id:
            raise TrackB1IntegrityError(
                f"Dev feature/supervision alignment mismatch on `{ft.target_id}`"
            )

    all_fts = [p[0] for p in paired]
    all_sups = [p[1] for p in paired]
    fold_map = make_family_grouped_folds(
        [ft.family_id for ft in all_fts],
        n_folds=n_outer_folds,
        seed=outer_seed,
    )
    K_out = max(fold_map.values()) + 1

    preds_acc: Dict[str, List[ModelPoolPrediction]] = {mid: [] for mid in LOCKED_MODEL_IDS}
    fold_records: List[OuterFoldRecord] = []

    for kf in range(K_out):
        tr_fts = [ft for ft in all_fts if fold_map[ft.family_id] != kf]
        tr_sups = [sup for ft, sup in zip(all_fts, all_sups) if fold_map[ft.family_id] != kf]
        va_fts = [ft for ft in all_fts if fold_map[ft.family_id] == kf]

        tr_fams = tuple(sorted({ft.family_id for ft in tr_fts}))
        va_fams = tuple(sorted({ft.family_id for ft in va_fts}))
        if set(tr_fams) & set(va_fams):
            raise TrackB1IntegrityError(
                f"Outer CV fold {kf} family leakage: overlap={sorted(set(tr_fams) & set(va_fams))}"
            )

        fitted_this_fold: Dict[str, FittedLinearBTModel] = {}
        for mid in ("B1_19", "B1_33", "B1_45"):
            fitted_this_fold[mid] = fit_linear_bt_with_inner_cv(
                tr_fts,
                tr_sups,
                model_id=mid,
                l2_grid=l2_grid,
                standardize_method=standardize_method,
                inner_n_folds=inner_n_folds,
                inner_seed=inner_seed + kf * 17,
            )

        for v_ft in va_fts:
            preds_acc["B0_native"].append(
                score_feature_table_blind(v_ft, model_id="B0_native")
            )
            preds_acc["B0_phys"].append(
                score_feature_table_blind(v_ft, model_id="B0_phys")
            )
            for mid in ("B1_19", "B1_33", "B1_45"):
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
    for mid in LOCKED_MODEL_IDS:
        sorted_p = sorted(preds_acc[mid], key=lambda pr: (pr.family_id, pr.target_id))
        oof_sorted[mid] = tuple(sorted_p)

    cv_sha = sha256_hex_json(
        {
            "primary_model_id": PRIMARY_MODEL_ID,
            "n_outer_folds": K_out,
            "fold_assignment": {f: fold_map[f] for f in sorted(fold_map.keys())},
            "fold_model_shas": [
                {
                    "fold_id": fr.fold_id,
                    "models": {
                        mid: fr.fitted_models[mid].model_sha256
                        for mid in ("B1_19", "B1_33", "B1_45")
                    },
                }
                for fr in fold_records
            ],
            "oof_prediction_shas": {
                mid: [pr.prediction_sha256 for pr in oof_sorted[mid]]
                for mid in LOCKED_MODEL_IDS
            },
        }
    )

    return OuterCVDevResult(
        primary_model_id=PRIMARY_MODEL_ID,
        multi_spec_oof_winner_selection_enabled=False,
        n_outer_folds=K_out,
        fold_assignment=fold_map,
        folds=tuple(fold_records),
        oof_predictions_by_model=oof_sorted,
        cv_result_sha256=cv_sha,
    )
