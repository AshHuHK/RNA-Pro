"""Pairwise Ranking Models, Fold-Local Preprocessing & Clash Penalty Post-Processors.

Supports 4 model families under identical fold-local preprocessing & pairwise Bradley-Terry/RankNet loss:
  - `native_baseline`: raw Protenix `ranking_score` (no learned parameters).
  - `linear_bt`: Pairwise Bradley-Terry / RankNet L2 logistic regression on `(x_i - x_j)` (`w^T x`).
  - `mlp_ranknet`: Deterministic 2-layer PyTorch RankNet scorer `s_theta(x)` with pairwise logistic loss.
  - `gbdt_pairwise`: Pairwise `HistGradientBoostingClassifier` on `(x_i - x_j)` with antisymmetric
                     tournament scoring `s(i) = mean_{j != i} [P(i > j) - P(j > i)]`.

And 4 clash penalty ablations (`clash_lt2_per_atom > 0.005`):
  - `none`
  - `soft_linear`: `score - lam * max(0, clash - 0.005)`
  - `soft_step`: `score - beta * I(clash > 0.005)`
  - `hard_lexicographic`: strictly prefer candidates with `clash <= 0.005` whenever >=1 exists.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from contracts import CLASH_THRESHOLD, INFORMATIVE_ABS_MIN, sha256_bytes
from features import FEATURE_NAMES, TargetFeatureTable, feature_indices_for_set
from io_adapters import TargetLabelRecord


def compute_target_utility(
    lbl: TargetLabelRecord,
    domain: str,
    *,
    prefix_draws: int,
    utility_mode: str = "domain_primary",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-draw scalar utility `u [S]` and validity mask `v [S]` from isolated labels.

    `lbl.y` columns are `[rna_lddt, iface_lddt, prot_lddt]`.
    """
    S = min(int(prefix_draws), int(lbl.y.shape[0]))
    y = lbl.y[:S]
    v = lbl.valid[:S]
    u = np.full(S, np.nan, dtype=np.float64)
    ok = np.zeros(S, dtype=bool)
    dom = str(domain).upper()

    for s in range(S):
        rna_ok = bool(v[s, 0]) and np.isfinite(y[s, 0])
        if_ok = bool(v[s, 1]) and np.isfinite(y[s, 1])
        prot_ok = bool(v[s, 2]) and np.isfinite(y[s, 2])
        if utility_mode == "rna_only":
            if rna_ok:
                u[s] = float(y[s, 0])
                ok[s] = True
        elif utility_mode == "domain_primary":
            if dom == "RNA":
                if rna_ok:
                    u[s] = float(y[s, 0])
                    ok[s] = True
            else:
                if rna_ok and if_ok:
                    u[s] = 0.5 * float(y[s, 0]) + 0.5 * float(y[s, 1])
                    ok[s] = True
                elif rna_ok:
                    u[s] = float(y[s, 0])
                    ok[s] = True
                elif if_ok:
                    u[s] = float(y[s, 1])
                    ok[s] = True
        elif utility_mode == "complex_avg":
            vals = []
            if rna_ok:
                vals.append(float(y[s, 0]))
            if if_ok:
                vals.append(float(y[s, 1]))
            if prot_ok:
                vals.append(float(y[s, 2]))
            if vals:
                u[s] = float(np.mean(vals))
                ok[s] = True
        else:
            raise ValueError(f"Unsupported utility_mode: {utility_mode}")
    return u, ok


@dataclass
class FoldLocalPreprocessor:
    """Fold-local median imputer + standardizer fitted STRICTLY on training fold targets."""

    feature_indices: List[int]
    medians: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    means: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    stds: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.float64))
    fitted: bool = False

    def fit(self, train_tables: Sequence[TargetFeatureTable]) -> "FoldLocalPreprocessor":
        idx = self.feature_indices
        X_all = np.vstack([t.X[:, idx] for t in train_tables]).astype(np.float64)
        P_all = np.vstack([t.X_present[:, idx] for t in train_tables]).astype(bool)
        D = len(idx)
        meds = np.zeros(D, dtype=np.float64)
        for d in range(D):
            ok = P_all[:, d] & np.isfinite(X_all[:, d])
            meds[d] = float(np.median(X_all[ok, d])) if ok.any() else 0.0
        X_imp = np.where(P_all, X_all, meds[None, :])
        means = np.mean(X_imp, axis=0)
        stds = np.std(X_imp, axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)
        self.medians = meds
        self.means = means
        self.stds = stds
        self.fitted = True
        return self

    def transform_matrix(self, X: np.ndarray, X_present: np.ndarray) -> np.ndarray:
        assert self.fitted, "FoldLocalPreprocessor must be fitted on training fold first!"
        idx = self.feature_indices
        sub_X = X[:, idx].astype(np.float64)
        sub_P = X_present[:, idx].astype(bool)
        imp = np.where(sub_P, sub_X, self.medians[None, :])
        return (imp - self.means[None, :]) / self.stds[None, :]

    def transform_table(self, tbl: TargetFeatureTable) -> np.ndarray:
        return self.transform_matrix(tbl.X, tbl.X_present)

    def digest(self) -> str:
        payload = {
            "feature_indices": self.feature_indices,
            "medians": np.round(self.medians, 10).tolist(),
            "means": np.round(self.means, 10).tolist(),
            "stds": np.round(self.stds, 10).tolist(),
        }
        return sha256_bytes(json.dumps(payload, sort_keys=True).encode("utf-8"))


def build_pairwise_examples(
    tables: Sequence[TargetFeatureTable],
    labels_by_uid: Dict[str, TargetLabelRecord],
    preprocessor: FoldLocalPreprocessor,
    *,
    utility_mode: str = "domain_primary",
    informative_abs_min: float = INFORMATIVE_ABS_MIN,
    weight_by_margin: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int, float]]]:
    """Build antisymmetric informative pairwise examples `(x_i - x_j, y in {0, 1}, weight)`.

    Each target contributes equal total weight (1.0) across its informative pairs so no single
    target dominates regardless of draw count.
    """
    diffs: List[np.ndarray] = []
    ys: List[int] = []
    ws: List[float] = []
    pair_tuples: List[Tuple[int, int, int, float]] = []  # (target_idx, winner_draw, loser_draw, weight)

    for t_i, tbl in enumerate(tables):
        lbl = labels_by_uid[tbl.target_uid]
        u, u_ok = compute_target_utility(lbl, tbl.domain, prefix_draws=tbl.prefix_draws, utility_mode=utility_mode)
        Z = preprocessor.transform_table(tbl)
        S = tbl.prefix_draws
        local_pairs: List[Tuple[int, int, float]] = []
        for a in range(S):
            if not u_ok[a]:
                continue
            for b in range(a + 1, S):
                if not u_ok[b]:
                    continue
                delta = float(u[a] - u[b])
                if abs(delta) < informative_abs_min:
                    continue
                if delta > 0:
                    local_pairs.append((a, b, delta))
                else:
                    local_pairs.append((b, a, -delta))
        if not local_pairs:
            continue
        raw_w = np.asarray([p[2] if weight_by_margin else 1.0 for p in local_pairs], dtype=np.float64)
        norm_w = raw_w / float(np.sum(raw_w))
        for (win, lose, _), w_val in zip(local_pairs, norm_w):
            # Antisymmetric pair insertion keeps class balance exact 50/50 & zero intercept bias
            d_wl = Z[win] - Z[lose]
            diffs.append(d_wl)
            ys.append(1)
            ws.append(0.5 * float(w_val))
            diffs.append(-d_wl)
            ys.append(0)
            ws.append(0.5 * float(w_val))
            pair_tuples.append((t_i, win, lose, float(w_val)))

    if not diffs:
        D = len(preprocessor.feature_indices)
        return (
            np.zeros((0, D), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            [],
        )
    return (
        np.vstack(diffs).astype(np.float64),
        np.asarray(ys, dtype=np.int64),
        np.asarray(ws, dtype=np.float64),
        pair_tuples,
    )


class _RankNetMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def apply_clash_penalty(
    raw_scores: np.ndarray,
    clash_lt2: np.ndarray,
    *,
    mode: str = "none",
    strength: float = 0.0,
    threshold: float = CLASH_THRESHOLD,
) -> np.ndarray:
    """Apply post-scoring clash penalty ablation (`clash_lt2_per_atom > 0.005`)."""
    s = np.asarray(raw_scores, dtype=np.float64).copy()
    c = np.asarray(clash_lt2, dtype=np.float64)
    if mode == "none":
        return s
    if mode == "soft_linear":
        return s - float(strength) * np.maximum(0.0, c - float(threshold))
    if mode == "soft_step":
        return s - float(strength) * (c > float(threshold)).astype(np.float64)
    if mode == "hard_lexicographic":
        ok = c <= float(threshold)
        if ok.any() and (~ok).any():
            # Strictly push all clashing candidates below the minimum non-clashing score
            span = float(np.max(s) - np.min(s)) + 1.0
            s = np.where(ok, s, s - 10.0 * span - 100.0 * np.maximum(0.0, c - float(threshold)))
        return s
    raise ValueError(f"Unknown clash penalty mode: {mode}")


@dataclass
class Phase1bRanker:
    """Unified wrapper over all 4 ranking model families + fold-local preprocessor + clash penalty."""

    family: str
    feature_set: str = "all_4_families"
    hparams: Dict[str, Any] = field(default_factory=dict)
    clash_mode: str = "none"
    clash_strength: float = 0.0
    utility_mode: str = "domain_primary"
    seed: int = 250630
    preprocessor: Optional[FoldLocalPreprocessor] = None
    model_obj: Any = None
    model_sha256: str = ""

    def fit(
        self,
        train_tables: Sequence[TargetFeatureTable],
        labels_by_uid: Dict[str, TargetLabelRecord],
    ) -> "Phase1bRanker":
        f_idx = feature_indices_for_set(self.feature_set)
        self.preprocessor = FoldLocalPreprocessor(feature_indices=f_idx).fit(train_tables)

        if self.family == "native_baseline":
            self.model_obj = {"kind": "native_baseline"}
            self.model_sha256 = self._compute_sha256()
            return self

        X_pair, y_pair, w_pair, pair_tuples = build_pairwise_examples(
            train_tables,
            labels_by_uid,
            self.preprocessor,
            utility_mode=self.utility_mode,
            weight_by_margin=bool(self.hparams.get("weight_by_margin", False)),
        )
        if len(y_pair) < 2:
            # Degenerate tiny fold fallback
            self.model_obj = {"kind": "fallback_native"}
            self.model_sha256 = self._compute_sha256()
            return self

        if self.family == "linear_bt":
            C = float(self.hparams.get("C", 0.3))
            clf = LogisticRegression(
                C=C,
                fit_intercept=False,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.seed,
            )
            clf.fit(X_pair, y_pair, sample_weight=w_pair)
            self.model_obj = {
                "kind": "linear_bt",
                "coef": clf.coef_.reshape(-1).astype(np.float64),
            }
        elif self.family == "gbdt_pairwise":
            clf = HistGradientBoostingClassifier(
                max_iter=int(self.hparams.get("max_iter", 60)),
                max_depth=int(self.hparams.get("max_depth", 3)),
                learning_rate=float(self.hparams.get("learning_rate", 0.05)),
                min_samples_leaf=int(self.hparams.get("min_samples_leaf", 10)),
                l2_regularization=float(self.hparams.get("l2_regularization", 2.0)),
                early_stopping=False,
                random_state=self.seed,
            )
            clf.fit(X_pair, y_pair, sample_weight=w_pair)
            self.model_obj = {"kind": "gbdt_pairwise", "clf": clf}
        elif self.family == "mlp_ranknet":
            torch.set_num_threads(1)
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            # Train deterministically on CPU (fast: ~0.05s for ~800 pairs!)
            in_dim = len(f_idx)
            hdim = int(self.hparams.get("hidden_dim", 32))
            lr = float(self.hparams.get("lr", 3e-3))
            wd = float(self.hparams.get("weight_decay", 1e-2))
            epochs = int(self.hparams.get("epochs", 120))
            dropout = float(self.hparams.get("dropout", 0.1))

            net = _RankNetMLP(in_dim=in_dim, hidden_dim=hdim, dropout=dropout)
            Z_list = [torch.from_numpy(self.preprocessor.transform_table(t)).float() for t in train_tables]
            win_t = torch.stack([Z_list[ti][wi] for ti, wi, _, _ in pair_tuples], dim=0)
            lose_t = torch.stack([Z_list[ti][li] for ti, _, li, _ in pair_tuples], dim=0)
            wt_t = torch.tensor([w for _, _, _, w in pair_tuples], dtype=torch.float32)
            wt_t = wt_t / wt_t.sum().clamp_min(1e-8)

            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            net.train()
            for _ in range(epochs):
                opt.zero_grad(set_to_none=True)
                s_w = net(win_t)
                s_l = net(lose_t)
                loss = (F.softplus(-(s_w - s_l)) * wt_t).sum()
                loss.backward()
                opt.step()
            net.eval()
            state_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
            self.model_obj = {
                "kind": "mlp_ranknet",
                "in_dim": in_dim,
                "hidden_dim": hdim,
                "dropout": dropout,
                "state_np": state_np,
            }
        else:
            raise ValueError(f"Unknown ranker family: {self.family}")

        self.model_sha256 = self._compute_sha256()
        return self

    def raw_predict_target(self, tbl: TargetFeatureTable) -> np.ndarray:
        assert self.preprocessor is not None and self.model_obj is not None
        kind = self.model_obj["kind"]
        if kind in ("native_baseline", "fallback_native"):
            return tbl.raw_ranking_score.astype(np.float64).copy()

        Z = self.preprocessor.transform_table(tbl)
        S = Z.shape[0]
        if kind == "linear_bt":
            w = self.model_obj["coef"]
            return (Z @ w).astype(np.float64)
        if kind == "mlp_ranknet":
            net = _RankNetMLP(
                in_dim=int(self.model_obj["in_dim"]),
                hidden_dim=int(self.model_obj["hidden_dim"]),
                dropout=float(self.model_obj["dropout"]),
            )
            net.load_state_dict({k: torch.from_numpy(v) for k, v in self.model_obj["state_np"].items()}, strict=True)
            net.eval()
            with torch.no_grad():
                return net(torch.from_numpy(Z).float()).cpu().numpy().astype(np.float64)
        if kind == "gbdt_pairwise":
            if S == 1:
                return np.zeros(1, dtype=np.float64)
            clf = self.model_obj["clf"]
            pair_x = []
            pair_ij = []
            for i in range(S):
                for j in range(S):
                    if i == j:
                        continue
                    pair_x.append(Z[i] - Z[j])
                    pair_ij.append((i, j))
            probs = clf.predict_proba(np.vstack(pair_x))[:, 1]
            mat = np.zeros((S, S), dtype=np.float64)
            for (i, j), pr in zip(pair_ij, probs):
                mat[i, j] = float(pr)
            # Antisymmetric tournament score: mean_{j != i} [P(i>j) - P(j>i)]
            anti = mat - mat.T
            return (np.sum(anti, axis=1) / float(S - 1)).astype(np.float64)
        raise ValueError(f"Unsupported model kind: {kind}")

    def score_target(self, tbl: TargetFeatureTable) -> np.ndarray:
        raw = self.raw_predict_target(tbl)
        return apply_clash_penalty(
            raw,
            tbl.raw_clash_lt2,
            mode=self.clash_mode,
            strength=self.clash_strength,
            threshold=CLASH_THRESHOLD,
        )

    def _compute_sha256(self) -> str:
        buf = io.BytesIO()
        payload = {
            "family": self.family,
            "feature_set": self.feature_set,
            "hparams": self.hparams,
            "clash_mode": self.clash_mode,
            "clash_strength": float(self.clash_strength),
            "utility_mode": self.utility_mode,
            "seed": int(self.seed),
            "preproc_digest": self.preprocessor.digest() if self.preprocessor else "",
        }
        buf.write(json.dumps(payload, sort_keys=True).encode("utf-8"))
        if self.model_obj is not None:
            kind = self.model_obj.get("kind")
            if kind == "linear_bt":
                buf.write(np.ascontiguousarray(self.model_obj["coef"], dtype=np.float64).tobytes())
            elif kind == "mlp_ranknet":
                for k in sorted(self.model_obj["state_np"].keys()):
                    buf.write(k.encode("utf-8"))
                    buf.write(np.ascontiguousarray(self.model_obj["state_np"][k], dtype=np.float32).tobytes())
            else:
                buf.write(pickle.dumps(self.model_obj, protocol=4))
        return sha256_bytes(buf.getvalue())

    def feature_importance_summary(self) -> Optional[List[Dict[str, Any]]]:
        if self.model_obj is None or self.preprocessor is None:
            return None
        if self.model_obj.get("kind") == "linear_bt":
            w = self.model_obj["coef"]
            rows = [
                {"feature": FEATURE_NAMES[fi], "weight": round(float(wv), 6), "abs_weight": round(abs(float(wv)), 6)}
                for fi, wv in zip(self.preprocessor.feature_indices, w)
            ]
            rows.sort(key=lambda r: -r["abs_weight"])
            return rows
        return None
