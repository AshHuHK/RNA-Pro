"""Strict Out-of-Component 5-Fold Nested CV Engine & `interface305.json` Evaluator.

HARD ANTI-LEAKAGE INVARIANTS:
  1. Outer 5-fold and inner 4-fold splits are ALWAYS grouped by `inner_val_v3_comp_id`.
     Every split explicitly asserts `set(train_comps).isdisjoint(set(val_comps))`!
  2. Fold-local imputers, scalers, model weights, hyperparameters, and clash penalty strengths
     are fitted STRICTLY on training fold targets — zero peeking at validation fold!
  3. Supports full evaluation across `fixed_prefixes = [1, 3, 5, 10]`, computing Top-1, Mean-S,
     Oracle-S, Regret, Delta vs Native Top-1, `pairAcc_301` (`|u_i - u_j| >= 0.005`),
     Top-1 `clash > 0.005` fraction, Top-1 `O3'-P` bad fraction, and per-domain breakdowns.
  4. Emits exact `interface305.json` `ranker_output.jsonl` (`key`, `draw_coord_sha256`,
     `fold`, `model_sha256`, `score_full_precision`).
"""
from __future__ import annotations

import hashlib
import json
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import (
    CLASH_THRESHOLD,
    DEFAULT_FOLD_COUNT,
    INFORMATIVE_ABS_MIN,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from features import TargetFeatureTable
from io_adapters import TargetLabelRecord
from models import Phase1bRanker, compute_target_utility


def make_group_folds(
    tables: Sequence[TargetFeatureTable],
    *,
    n_folds: int = DEFAULT_FOLD_COUNT,
    seed: int = 250630,
) -> Dict[str, int]:
    """Deterministic domain-stratified greedy bin-packing of `inner_val_v3_comp_id` into `n_folds`.

    Guarantees:
      - Every target sharing a `comp_id` receives the EXACT same fold ID.
      - Zero component overlap across folds.
      - Balanced target & domain (`RNA` / `RNP` / `MIXED`) distribution across folds.
    """
    comp_to_items: Dict[str, List[TargetFeatureTable]] = defaultdict(list)
    for t in tables:
        cid = str(t.comp_id).strip()
        assert cid, f"Empty comp_id on target {t.target_uid}"
        comp_to_items[cid].append(t)

    n_comps = len(comp_to_items)
    eff_folds = min(int(n_folds), n_comps)
    assert eff_folds >= 2, f"Need at least 2 distinct components for CV, got {n_comps}"

    # Deterministic tie-breaking hash per component
    def _comp_sort_key(cid: str) -> Tuple[int, str, str]:
        items = comp_to_items[cid]
        dom = Counter(it.domain for it in items).most_common(1)[0][0]
        h = hashlib.sha256(f"{seed}|{cid}".encode("utf-8")).hexdigest()
        return (-len(items), dom, h)

    ordered_comps = sorted(comp_to_items.keys(), key=_comp_sort_key)

    fold_tot = [0] * eff_folds
    fold_dom: List[Counter] = [Counter() for _ in range(eff_folds)]
    comp_to_fold: Dict[str, int] = {}

    for cid in ordered_comps:
        items = comp_to_items[cid]
        dom_counts = Counter(it.domain for it in items)
        main_dom = dom_counts.most_common(1)[0][0]
        # Pick fold minimizing (count of this domain, total targets, fold_idx)
        best_f = min(range(eff_folds), key=lambda f: (fold_dom[f][main_dom], fold_tot[f], f))
        comp_to_fold[cid] = best_f
        fold_tot[best_f] += len(items)
        fold_dom[best_f].update(dom_counts)

    # Hard anti-leakage assertion: verify unique fold per comp_id and non-empty folds
    seen_by_fold: List[set] = [set() for _ in range(eff_folds)]
    for t in tables:
        seen_by_fold[comp_to_fold[t.comp_id]].add(t.comp_id)
    for f1 in range(eff_folds):
        assert len(seen_by_fold[f1]) >= 1, f"Empty fold {f1}"
        for f2 in range(f1 + 1, eff_folds):
            assert seen_by_fold[f1].isdisjoint(seen_by_fold[f2]), (
                f"FATAL LEAK: Shared comp_id between fold {f1} and fold {f2}!"
            )
    return comp_to_fold


def evaluate_predictions(
    tables: Sequence[TargetFeatureTable],
    scores_by_uid: Dict[str, np.ndarray],
    labels_by_uid: Dict[str, TargetLabelRecord],
    *,
    utility_mode: str = "domain_primary",
    informative_abs_min: float = INFORMATIVE_ABS_MIN,
) -> Dict[str, Any]:
    """Compute exact ranking metrics (`Top-1`, `Mean-S`, `Oracle-S`, `Regret`, `pairAcc_301`, `clash`, `O3'-P`)."""

    def _eval_subset(sub: Sequence[TargetFeatureTable]) -> Dict[str, Any]:
        if not sub:
            return {"n_targets": 0}
        top1_u: List[float] = []
        nat_top1_u: List[float] = []
        mean_u: List[float] = []
        oracle_u: List[float] = []
        top1_rna: List[float] = []
        top1_if: List[float] = []
        top1_clash: List[float] = []
        top1_clash_gt: List[float] = []
        nat_clash_gt: List[float] = []
        top1_o3p: List[float] = []

        inf_pairs_total = 0
        inf_pairs_correct = 0
        inf_pairs_ties = 0
        per_target_pair_acc: List[float] = []

        for tbl in sub:
            sc = np.asarray(scores_by_uid[tbl.target_uid], dtype=np.float64)
            lbl = labels_by_uid[tbl.target_uid]
            S = tbl.prefix_draws
            assert len(sc) == S, f"Score length mismatch on {tbl.target_uid}: {len(sc)} != {S}"
            u, u_ok = compute_target_utility(lbl, tbl.domain, prefix_draws=S, utility_mode=utility_mode)
            if not u_ok.any():
                continue

            # Deterministic tie-breaking: first index achieving max score
            pick = int(np.argmax(sc))
            nat_pick = int(np.argmax(tbl.raw_ranking_score))

            if u_ok[pick]:
                top1_u.append(float(u[pick]))
            if u_ok[nat_pick]:
                nat_top1_u.append(float(u[nat_pick]))
            valid_u = u[u_ok]
            mean_u.append(float(np.mean(valid_u)))
            oracle_u.append(float(np.max(valid_u)))

            if lbl.valid[pick, 0] and np.isfinite(lbl.y[pick, 0]):
                top1_rna.append(float(lbl.y[pick, 0]))
            if lbl.valid[pick, 1] and np.isfinite(lbl.y[pick, 1]):
                top1_if.append(float(lbl.y[pick, 1]))

            c_pick = float(tbl.raw_clash_lt2[pick])
            c_nat = float(tbl.raw_clash_lt2[nat_pick])
            top1_clash.append(c_pick)
            top1_clash_gt.append(float(c_pick > CLASH_THRESHOLD))
            nat_clash_gt.append(float(c_nat > CLASH_THRESHOLD))
            if np.isfinite(tbl.raw_o3p_bad_frac[pick]):
                top1_o3p.append(float(tbl.raw_o3p_bad_frac[pick]))

            # Exact pairAcc_301 on informative pairs (|u_i - u_j| >= 0.005)
            t_tot = 0
            t_cor = 0
            for i in range(S):
                if not u_ok[i]:
                    continue
                for j in range(i + 1, S):
                    if not u_ok[j]:
                        continue
                    du = float(u[i] - u[j])
                    if abs(du) < informative_abs_min:
                        continue
                    t_tot += 1
                    ds = float(sc[i] - sc[j])
                    if abs(ds) <= 1e-15:
                        inf_pairs_ties += 1
                        t_cor += 0.5  # type: ignore[assignment]
                    elif (du > 0 and ds > 0) or (du < 0 and ds < 0):
                        t_cor += 1
            if t_tot > 0:
                inf_pairs_total += t_tot
                inf_pairs_correct += t_cor
                per_target_pair_acc.append(float(t_cor) / float(t_tot))

        def _m(xs: List[float]) -> Optional[float]:
            return round(float(np.mean(xs)), 6) if xs else None

        t1 = float(np.mean(top1_u)) if top1_u else float("nan")
        nt1 = float(np.mean(nat_top1_u)) if nat_top1_u else float("nan")
        orc = float(np.mean(oracle_u)) if oracle_u else float("nan")

        return {
            "n_targets": len(sub),
            "n_scored": len(top1_u),
            "top1_utility": round(t1, 6) if np.isfinite(t1) else None,
            "native_top1_utility": round(nt1, 6) if np.isfinite(nt1) else None,
            "delta_vs_native_top1": round(t1 - nt1, 6) if (np.isfinite(t1) and np.isfinite(nt1)) else None,
            "meanS_utility": _m(mean_u),
            "oracleS_utility": round(orc, 6) if np.isfinite(orc) else None,
            "regret": round(orc - t1, 6) if (np.isfinite(orc) and np.isfinite(t1)) else None,
            "top1_rna_lddt": _m(top1_rna),
            "top1_iface_lddt": _m(top1_if),
            "pairAcc_301_micro": round(float(inf_pairs_correct) / float(inf_pairs_total), 6) if inf_pairs_total > 0 else None,
            "pairAcc_301_macro": _m(per_target_pair_acc),
            "informative_pairs_total": int(inf_pairs_total),
            "informative_pairs_ties": int(inf_pairs_ties),
            "top1_clash_lt2_mean": _m(top1_clash),
            "top1_clash_gt_0005_frac": _m(top1_clash_gt),
            "native_clash_gt_0005_frac": _m(nat_clash_gt),
            "top1_o3p_bad_frac": _m(top1_o3p),
        }

    return {
        "ALL": _eval_subset(tables),
        "RNA": _eval_subset([t for t in tables if t.domain.upper() == "RNA"]),
        "RNP": _eval_subset([t for t in tables if t.domain.upper() == "RNP"]),
        "MIXED": _eval_subset([t for t in tables if t.domain.upper() == "MIXED"]),
    }


def default_hparam_grid(family: str) -> List[Dict[str, Any]]:
    if family == "native_baseline":
        return [{}]
    if family == "linear_bt":
        return [{"C": c, "weight_by_margin": wm} for c in (0.03, 0.1, 0.3, 1.0, 3.0) for wm in (False, True)]
    if family == "mlp_ranknet":
        return [
            {"hidden_dim": h, "weight_decay": wd, "lr": 3e-3, "epochs": 100, "dropout": 0.1, "weight_by_margin": False}
            for h in (16, 32)
            for wd in (1e-3, 1e-2, 5e-2)
        ]
    if family == "gbdt_pairwise":
        return [
            {"max_iter": mi, "max_depth": md, "learning_rate": 0.05, "min_samples_leaf": 10, "l2_regularization": l2}
            for mi in (40, 80)
            for md in (2, 3)
            for l2 in (1.0, 5.0)
        ]
    raise ValueError(f"Unknown family: {family}")


def default_clash_grid(clash_mode: str) -> List[float]:
    if clash_mode in ("none", "hard_lexicographic"):
        return [0.0]
    if clash_mode == "soft_linear":
        return [5.0, 20.0, 50.0, 150.0]
    if clash_mode == "soft_step":
        return [0.1, 0.3, 1.0, 3.0]
    raise ValueError(f"Unknown clash_mode: {clash_mode}")


def _selection_objective(ev: Dict[str, Any]) -> Tuple[float, float, float]:
    """Composite inner-CV selection objective (higher is better): Top-1 utility, tie-broken by pairAcc_301 & low clash."""
    a = ev["ALL"]
    t1 = float(a["top1_utility"]) if a["top1_utility"] is not None else -1e9
    pa = float(a["pairAcc_301_micro"]) if a["pairAcc_301_micro"] is not None else -1e9
    cl = float(a["top1_clash_gt_0005_frac"]) if a["top1_clash_gt_0005_frac"] is not None else 1.0
    return (t1, pa, -cl)


def run_nested_cv_for_spec(
    tables: Sequence[TargetFeatureTable],
    labels_by_uid: Dict[str, TargetLabelRecord],
    *,
    family: str,
    feature_set: str = "all_4_families",
    clash_mode: str = "none",
    utility_mode: str = "domain_primary",
    n_outer_folds: int = DEFAULT_FOLD_COUNT,
    n_inner_folds: int = 4,
    seed: int = 250630,
    hparam_grid: Optional[List[Dict[str, Any]]] = None,
    clash_grid: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Run strict outer K-fold × inner M-fold out-of-component nested CV for one `(family, feature_set, clash_mode)`."""
    outer_map = make_group_folds(tables, n_folds=n_outer_folds, seed=seed)
    n_outer = len(set(outer_map.values()))
    hp_grid = hparam_grid if hparam_grid is not None else default_hparam_grid(family)
    c_grid = clash_grid if clash_grid is not None else default_clash_grid(clash_mode)

    oof_scores: Dict[str, np.ndarray] = {}
    oof_ranker_rows: List[Dict[str, Any]] = []
    fold_receipts: List[Dict[str, Any]] = []

    for ofold in range(n_outer):
        tr_tables = [t for t in tables if outer_map[t.comp_id] != ofold]
        va_tables = [t for t in tables if outer_map[t.comp_id] == ofold]
        tr_comps = {t.comp_id for t in tr_tables}
        va_comps = {t.comp_id for t in va_tables}
        # HARD ZERO-LEAKAGE GUARD (Outer Fold)
        assert tr_comps.isdisjoint(va_comps), f"OUTER FOLD LEAKAGE on fold {ofold}!"

        # Inner CV strictly inside `tr_tables` (ZERO access to `va_tables`!)
        if len(hp_grid) == 1 and len(c_grid) == 1:
            best_hp, best_cs = hp_grid[0], c_grid[0]
            best_inner_obj = None
        else:
            inner_map = make_group_folds(tr_tables, n_folds=n_inner_folds, seed=seed + 100 * (ofold + 1))
            n_inner = len(set(inner_map.values()))
            # Pre-verify zero component leakage on EVERY inner fold
            for ifold in range(n_inner):
                itr_c = {t.comp_id for t in tr_tables if inner_map[t.comp_id] != ifold}
                iva_c = {t.comp_id for t in tr_tables if inner_map[t.comp_id] == ifold}
                assert itr_c.isdisjoint(iva_c), f"INNER FOLD LEAKAGE on outer={ofold}, inner={ifold}!"

            best_hp, best_cs = hp_grid[0], c_grid[0]
            best_inner_obj = (-1e18, -1e18, -1e18)

            # Fit each hparam once per inner fold, then sweep clash strengths cheaply on cached raw scores!
            for hp in hp_grid:
                raw_inner_oof: Dict[str, np.ndarray] = {}
                for ifold in range(n_inner):
                    itr = [t for t in tr_tables if inner_map[t.comp_id] != ifold]
                    iva = [t for t in tr_tables if inner_map[t.comp_id] == ifold]
                    rk = Phase1bRanker(
                        family=family,
                        feature_set=feature_set,
                        hparams=hp,
                        clash_mode="none",
                        clash_strength=0.0,
                        utility_mode=utility_mode,
                        seed=seed + 10 * ofold + ifold,
                    ).fit(itr, labels_by_uid)
                    for t in iva:
                        raw_inner_oof[t.target_uid] = rk.raw_predict_target(t)

                for cs in c_grid:
                    pen_scores = {}
                    for t in tr_tables:
                        from models import apply_clash_penalty
                        pen_scores[t.target_uid] = apply_clash_penalty(
                            raw_inner_oof[t.target_uid],
                            t.raw_clash_lt2,
                            mode=clash_mode,
                            strength=cs,
                            threshold=CLASH_THRESHOLD,
                        )
                    ev_in = evaluate_predictions(tr_tables, pen_scores, labels_by_uid, utility_mode=utility_mode)
                    obj = _selection_objective(ev_in)
                    if obj > best_inner_obj:
                        best_inner_obj = obj
                        best_hp = hp
                        best_cs = cs

        # Refit on full outer training fold with inner-selected `(best_hp, best_cs)` and score outer val fold
        model = Phase1bRanker(
            family=family,
            feature_set=feature_set,
            hparams=best_hp,
            clash_mode=clash_mode,
            clash_strength=best_cs,
            utility_mode=utility_mode,
            seed=seed + ofold,
        ).fit(tr_tables, labels_by_uid)

        for t in va_tables:
            sc = model.score_target(t)
            oof_scores[t.target_uid] = sc
            for s_i in range(t.prefix_draws):
                key_obj = {**t.key_without_draw, "draw_id": int(t.draw_ids[s_i])}
                oof_ranker_rows.append({
                    "key": key_obj,
                    "draw_coord_sha256": t.draw_coord_sha[s_i],
                    "fold": int(ofold),
                    "model_sha256": model.model_sha256,
                    "score_full_precision": float(sc[s_i]),
                })

        fold_receipts.append({
            "outer_fold": int(ofold),
            "n_train_targets": len(tr_tables),
            "n_val_targets": len(va_tables),
            "n_train_components": len(tr_comps),
            "n_val_components": len(va_comps),
            "component_overlap_count": len(tr_comps & va_comps),
            "selected_hparams": best_hp,
            "selected_clash_strength": float(best_cs),
            "model_sha256": model.model_sha256,
            "preprocessor_digest": model.preprocessor.digest() if model.preprocessor else "",
        })

    oof_eval = evaluate_predictions(tables, oof_scores, labels_by_uid, utility_mode=utility_mode)
    return {
        "spec": {
            "family": family,
            "feature_set": feature_set,
            "clash_mode": clash_mode,
            "utility_mode": utility_mode,
            "n_outer_folds": n_outer,
            "n_inner_folds": n_inner_folds,
            "seed": seed,
        },
        "oof_eval": oof_eval,
        "selection_objective": list(_selection_objective(oof_eval)),
        "fold_receipts": fold_receipts,
        "oof_scores": oof_scores,
        "oof_ranker_rows": oof_ranker_rows,
    }


def run_nested_cv_clash_sweep(
    tables: Sequence[TargetFeatureTable],
    labels_by_uid: Dict[str, TargetLabelRecord],
    *,
    family: str,
    feature_set: str = "all_4_families",
    clash_modes: Sequence[str] = ("none", "soft_linear", "soft_step", "hard_lexicographic"),
    utility_mode: str = "domain_primary",
    n_outer_folds: int = DEFAULT_FOLD_COUNT,
    n_inner_folds: int = 4,
    seed: int = 250630,
    hparam_grid: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run strict outer K-fold × inner M-fold nested CV across ALL `clash_modes` sharing inner raw fits.

    Mathematically identical to calling `run_nested_cv_for_spec` separately for each `clash_mode`,
    while avoiding 4× redundant inner-CV model fits!
    """
    from models import apply_clash_penalty

    outer_map = make_group_folds(tables, n_folds=n_outer_folds, seed=seed)
    n_outer = len(set(outer_map.values()))
    hp_grid = hparam_grid if hparam_grid is not None else default_hparam_grid(family)

    per_cm_oof: Dict[str, Dict[str, np.ndarray]] = {cm: {} for cm in clash_modes}
    per_cm_rows: Dict[str, List[Dict[str, Any]]] = {cm: [] for cm in clash_modes}
    per_cm_receipts: Dict[str, List[Dict[str, Any]]] = {cm: [] for cm in clash_modes}

    for ofold in range(n_outer):
        tr_tables = [t for t in tables if outer_map[t.comp_id] != ofold]
        va_tables = [t for t in tables if outer_map[t.comp_id] == ofold]
        tr_comps = {t.comp_id for t in tr_tables}
        va_comps = {t.comp_id for t in va_tables}
        assert tr_comps.isdisjoint(va_comps), f"OUTER FOLD LEAKAGE on fold {ofold}!"

        # Compute raw inner-CV OOF predictions ONCE per hparam
        inner_raw_by_hp: List[Dict[str, np.ndarray]] = []
        need_inner = (len(hp_grid) > 1) or any(len(default_clash_grid(cm)) > 1 for cm in clash_modes)
        if need_inner:
            inner_map = make_group_folds(tr_tables, n_folds=n_inner_folds, seed=seed + 100 * (ofold + 1))
            n_inner = len(set(inner_map.values()))
            for ifold in range(n_inner):
                itr_c = {t.comp_id for t in tr_tables if inner_map[t.comp_id] != ifold}
                iva_c = {t.comp_id for t in tr_tables if inner_map[t.comp_id] == ifold}
                assert itr_c.isdisjoint(iva_c), f"INNER FOLD LEAKAGE on outer={ofold}, inner={ifold}!"

            for hp in hp_grid:
                raw_inner_oof: Dict[str, np.ndarray] = {}
                for ifold in range(n_inner):
                    itr = [t for t in tr_tables if inner_map[t.comp_id] != ifold]
                    iva = [t for t in tr_tables if inner_map[t.comp_id] == ifold]
                    rk = Phase1bRanker(
                        family=family,
                        feature_set=feature_set,
                        hparams=hp,
                        clash_mode="none",
                        clash_strength=0.0,
                        utility_mode=utility_mode,
                        seed=seed + 10 * ofold + ifold,
                    ).fit(itr, labels_by_uid)
                    for t in iva:
                        raw_inner_oof[t.target_uid] = rk.raw_predict_target(t)
                inner_raw_by_hp.append(raw_inner_oof)

        # Cache refitted outer models keyed by json(best_hp) so shared best_hp fits only once!
        outer_model_cache: Dict[str, Phase1bRanker] = {}

        for cm in clash_modes:
            c_grid = default_clash_grid(cm)
            if len(hp_grid) == 1 and len(c_grid) == 1:
                best_hp, best_cs = hp_grid[0], c_grid[0]
            else:
                best_hp, best_cs = hp_grid[0], c_grid[0]
                best_obj = (-1e18, -1e18, -1e18)
                for hp, raw_in in zip(hp_grid, inner_raw_by_hp):
                    for cs in c_grid:
                        pen_scores = {
                            t.target_uid: apply_clash_penalty(
                                raw_in[t.target_uid], t.raw_clash_lt2, mode=cm, strength=cs, threshold=CLASH_THRESHOLD
                            )
                            for t in tr_tables
                        }
                        obj = _selection_objective(
                            evaluate_predictions(tr_tables, pen_scores, labels_by_uid, utility_mode=utility_mode)
                        )
                        if obj > best_obj:
                            best_obj = obj
                            best_hp = hp
                            best_cs = cs

            hp_key = json.dumps(best_hp, sort_keys=True)
            if hp_key not in outer_model_cache:
                outer_model_cache[hp_key] = Phase1bRanker(
                    family=family,
                    feature_set=feature_set,
                    hparams=best_hp,
                    clash_mode="none",
                    clash_strength=0.0,
                    utility_mode=utility_mode,
                    seed=seed + ofold,
                ).fit(tr_tables, labels_by_uid)
            base_m = outer_model_cache[hp_key]
            # Wrap with this clash_mode & strength to get exact model_sha256
            model = Phase1bRanker(
                family=family,
                feature_set=feature_set,
                hparams=best_hp,
                clash_mode=cm,
                clash_strength=best_cs,
                utility_mode=utility_mode,
                seed=seed + ofold,
                preprocessor=base_m.preprocessor,
                model_obj=base_m.model_obj,
            )
            model.model_sha256 = model._compute_sha256()

            for t in va_tables:
                sc = model.score_target(t)
                per_cm_oof[cm][t.target_uid] = sc
                for s_i in range(t.prefix_draws):
                    per_cm_rows[cm].append({
                        "key": {**t.key_without_draw, "draw_id": int(t.draw_ids[s_i])},
                        "draw_coord_sha256": t.draw_coord_sha[s_i],
                        "fold": int(ofold),
                        "model_sha256": model.model_sha256,
                        "score_full_precision": float(sc[s_i]),
                    })

            per_cm_receipts[cm].append({
                "outer_fold": int(ofold),
                "n_train_targets": len(tr_tables),
                "n_val_targets": len(va_tables),
                "n_train_components": len(tr_comps),
                "n_val_components": len(va_comps),
                "component_overlap_count": len(tr_comps & va_comps),
                "selected_hparams": best_hp,
                "selected_clash_strength": float(best_cs),
                "model_sha256": model.model_sha256,
                "preprocessor_digest": model.preprocessor.digest() if model.preprocessor else "",
            })

    out: Dict[str, Dict[str, Any]] = {}
    for cm in clash_modes:
        ev = evaluate_predictions(tables, per_cm_oof[cm], labels_by_uid, utility_mode=utility_mode)
        out[cm] = {
            "spec": {
                "family": family,
                "feature_set": feature_set,
                "clash_mode": cm,
                "utility_mode": utility_mode,
                "n_outer_folds": n_outer,
                "n_inner_folds": n_inner_folds,
                "seed": seed,
            },
            "oof_eval": ev,
            "selection_objective": list(_selection_objective(ev)),
            "fold_receipts": per_cm_receipts[cm],
            "oof_scores": per_cm_oof[cm],
            "oof_ranker_rows": per_cm_rows[cm],
        }
    return out


def fit_locked_full_model(
    tables: Sequence[TargetFeatureTable],
    labels_by_uid: Dict[str, TargetLabelRecord],
    *,
    family: str,
    feature_set: str = "all_4_families",
    clash_mode: str = "none",
    utility_mode: str = "domain_primary",
    n_inner_folds: int = DEFAULT_FOLD_COUNT,
    seed: int = 250630,
    hparam_grid: Optional[List[Dict[str, Any]]] = None,
    clash_grid: Optional[List[float]] = None,
) -> Tuple[Phase1bRanker, Dict[str, Any]]:
    """Select hyperparameters via strict group CV on `tables` (`f2`) and fit final locked model."""
    hp_grid = hparam_grid if hparam_grid is not None else default_hparam_grid(family)
    c_grid = clash_grid if clash_grid is not None else default_clash_grid(clash_mode)

    if len(hp_grid) == 1 and len(c_grid) == 1:
        best_hp, best_cs = hp_grid[0], c_grid[0]
    else:
        inner_map = make_group_folds(tables, n_folds=n_inner_folds, seed=seed + 999)
        n_inner = len(set(inner_map.values()))
        best_hp, best_cs = hp_grid[0], c_grid[0]
        best_obj = (-1e18, -1e18, -1e18)
        for hp in hp_grid:
            raw_oof: Dict[str, np.ndarray] = {}
            for ifold in range(n_inner):
                itr = [t for t in tables if inner_map[t.comp_id] != ifold]
                iva = [t for t in tables if inner_map[t.comp_id] == ifold]
                assert {t.comp_id for t in itr}.isdisjoint({t.comp_id for t in iva})
                rk = Phase1bRanker(
                    family=family,
                    feature_set=feature_set,
                    hparams=hp,
                    clash_mode="none",
                    clash_strength=0.0,
                    utility_mode=utility_mode,
                    seed=seed + 77 + ifold,
                ).fit(itr, labels_by_uid)
                for t in iva:
                    raw_oof[t.target_uid] = rk.raw_predict_target(t)
            for cs in c_grid:
                from models import apply_clash_penalty
                pen = {
                    t.target_uid: apply_clash_penalty(
                        raw_oof[t.target_uid], t.raw_clash_lt2, mode=clash_mode, strength=cs, threshold=CLASH_THRESHOLD
                    )
                    for t in tables
                }
                obj = _selection_objective(evaluate_predictions(tables, pen, labels_by_uid, utility_mode=utility_mode))
                if obj > best_obj:
                    best_obj = obj
                    best_hp = hp
                    best_cs = cs

    final_model = Phase1bRanker(
        family=family,
        feature_set=feature_set,
        hparams=best_hp,
        clash_mode=clash_mode,
        clash_strength=best_cs,
        utility_mode=utility_mode,
        seed=seed,
    ).fit(tables, labels_by_uid)

    meta = {
        "family": family,
        "feature_set": feature_set,
        "clash_mode": clash_mode,
        "clash_strength": float(best_cs),
        "selected_hparams": best_hp,
        "utility_mode": utility_mode,
        "seed": seed,
        "n_fit_targets": len(tables),
        "n_fit_components": len({t.comp_id for t in tables}),
        "model_sha256": final_model.model_sha256,
        "feature_importance_top15": (final_model.feature_importance_summary() or [])[:15],
    }
    return final_model, meta


def save_ranker_bundle(out_path: Path, model: Phase1bRanker, meta: Dict[str, Any]) -> str:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps({"model": model, "meta": meta}, protocol=4)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(blob)
        fh.flush()
    tmp.replace(out_path)
    return sha256_file(out_path)


def load_ranker_bundle(path: Path) -> Tuple[Phase1bRanker, Dict[str, Any]]:
    data = pickle.loads(Path(path).read_bytes())
    return data["model"], data["meta"]


def write_ranker_output_jsonl(out_path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    lines = [json.dumps(r, sort_keys=True) for r in rows]
    atomic_write_text(out_path, "\n".join(lines) + ("\n" if lines else ""))
    return sha256_file(out_path)


def score_bank_with_locked_model(
    model: Phase1bRanker,
    tables: Sequence[TargetFeatureTable],
    *,
    fold_label: int = -1,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    scores_by_uid: Dict[str, np.ndarray] = {}
    out_rows: List[Dict[str, Any]] = []
    for t in tables:
        sc = model.score_target(t)
        scores_by_uid[t.target_uid] = sc
        for s_i in range(t.prefix_draws):
            out_rows.append({
                "key": {**t.key_without_draw, "draw_id": int(t.draw_ids[s_i])},
                "draw_coord_sha256": t.draw_coord_sha[s_i],
                "fold": int(fold_label),
                "model_sha256": model.model_sha256,
                "score_full_precision": float(sc[s_i]),
            })
    return scores_by_uid, out_rows
