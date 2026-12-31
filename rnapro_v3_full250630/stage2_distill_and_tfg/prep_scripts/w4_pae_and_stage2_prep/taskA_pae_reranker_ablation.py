#!/usr/bin/env python3
"""Task A (`W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP`):
4th Isolated Ablation Arm on Sealed `inner84` 420-Draw Bank (`RANKER_ONLY_EXPLORATORY`, ZERO Re-Inference!).

Honest Bank Audit:
  - Sealed `inner84` NPZs (`a54921d2...`, `eval_f0_v3_safe.py` with `return_full_data=False`) store
    `pred_coords, ranking_scores, ptm, iptm, gpde, plddt_mean_0_100` — full `[L, L]` `pae` matrix was NOT
    serialized to disk (`nat_mean_pae_present == 0`, `nat_iface_pae_present == 0` across all 84 targets).
  - Under §31's strict ZERO-RE-INFERENCE (CPU) budget, we test 3 cleanly isolated 4th-arm variants on top of
    `P1b_IF_Protect` under the EXACT same 7-fold original `train_oof` nested CV (`PYTHONHASHSEED=0`,
    `S1/S3/S5` true-prefix recomputation, 50,000-resample equal-component bootstrap, `A05/B05`, `pairAcc_289`):
      1. `P1b_IF_Protect_PredIface`: `P1b_IF_Protect` + 18 strictly prediction+input-topology-only interface
         features (`pred_coords` C1'-CA contacts, cross-entity clashes, cross-draw interface contact Jaccard &
         distance consensus strictly within prefix `0..S-1`, and `iptm` relative/z-score/interaction features;
         explicitly masked `X_present=False` on Pure RNA; verified 0.0 diff under 5-target GT perturbation!).
      2. `P1b_IF_Protect_IPTM_Anchor`: EXACT locked 55 features of `P1b_IF_Protect` + fold-local inner-CV-selected
         RNP/MIXED-domain `iptm` residual anchor (`(1-lam)*z(p1b_score) + lam*z(iptm)`, `lam=0` on Pure RNA!).
      3. `P1b_IF_Protect_PredIface_IPTM`: Both combined!
  - Also verifies bit-for-bit parity of `Native`, `P1b_Current`, and `P1b_IF_Protect` against locked `§30`!
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

assert os.environ.get("PYTHONHASHSEED") == "0", "HARD BLOCK: Must run with PYTHONHASHSEED=0!"

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W3_DIR = HUB / "node4090/w3_inner84_reranker_topo"
P1B_DIR = HUB / "node4090/phase1b_ranking"
SHARED = HUB / "shared_code"
OUT_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
MC_ASM_JSON = SHARED / "rfm_v3_mc_nomsa/verified_asm_v3_nomsa.json"
TAG = "inner84_D_1a_v2a"

for _p in (str(P1B_DIR), str(SHARED), str(W3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import features as p1b_feat  # noqa: E402
import io_adapters as p1b_io  # noqa: E402
import models as p1b_mod  # noqa: E402
import nested_cv as p1b_cv  # noqa: E402
import step3_nested_cv_three_arms as s3  # noqa: E402
from contracts import INFORMATIVE_ABS_MIN  # noqa: E402
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider  # noqa: E402

FOLDS_7 = s3.FOLDS_7
IF_PROTECT_GRID = s3.IF_PROTECT_GRID
IPTM_ANCHOR_GRID: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)

PRED_IFACE_FEATURE_NAMES: Tuple[str, ...] = (
    "pif_rna_contact_frac_12a",
    "pif_prot_contact_frac_12a",
    "pif_n_contacts_12a_log1p",
    "pif_n_contacts_12a_rel_mean",
    "pif_tight_contact_frac_8a",
    "pif_rna_min_prot_dist_mean",
    "pif_rna_min_prot_dist_rel_mean",
    "pif_iface_clash_lt2_per_rna_atom",
    "pif_iface_clash_rel_mean",
    "pif_iface_jaccard_12a_mean",
    "pif_iface_jaccard_12a_rel_mean",
    "pif_iface_dist_sim_15a_mean",
    "pif_iface_dist_sim_15a_rel_mean",
    "pif_iptm_rel_max",
    "pif_iptm_z",
    "pif_iptm_minus_ptm",
    "pif_iptm_minus_ptm_rel_mean",
    "pif_iptm_x_cons_iface_rel_mean",
)


def _zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if len(v) <= 1:
        return np.zeros_like(v)
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd < 1e-12:
        return np.zeros_like(v)
    return (v - mu) / sd


def _extract_pred_iface_features(
    rec: p1b_io.TargetInferenceRecord,
    base_tbl: p1b_feat.TargetFeatureTable,
    prefix_draws: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 18 strictly prediction+input-topology-only interface features (ZERO GT!).

    Explicitly masked `present=False` on Pure RNA (where no protein tokens exist).
    """
    S = int(prefix_draws)
    D_new = len(PRED_IFACE_FEATURE_NAMES)
    X_new = np.zeros((S, D_new), dtype=np.float64)
    P_new = np.zeros((S, D_new), dtype=bool)

    topo = rec.topology
    assert topo is not None
    rna_c1 = topo.c1p_atom_idx[topo.c1p_atom_idx >= 0]
    prot_ca = topo.prot_ca_atom_idx[topo.prot_ca_atom_idx >= 0]
    has_rp = (len(rna_c1) > 0) and (len(prot_ca) > 0)

    # Atom-level RNA & Protein masks strictly from input topology (ZERO GT!)
    atom_tok = topo.atom_to_token
    atom_is_rna = topo.token_is_rna[atom_tok]
    atom_is_prot = topo.token_is_prot[atom_tok]
    rna_atoms = np.flatnonzero(atom_is_rna)
    prot_atoms = np.flatnonzero(atom_is_prot)

    # Native confidence columns strictly from prefix 0..S-1
    col_map = {nm: idx for idx, nm in enumerate(rec.column_order)}
    iptm_idx = col_map.get("iptm")
    ptm_idx = col_map.get("ptm")
    has_iptm = (
        iptm_idx is not None
        and bool(np.all(rec.present[:S, iptm_idx]))
        and bool(np.all(np.isfinite(rec.score[:S, iptm_idx])))
    )
    has_ptm = (
        ptm_idx is not None
        and bool(np.all(rec.present[:S, ptm_idx]))
        and bool(np.all(np.isfinite(rec.score[:S, ptm_idx])))
    )
    iptm_vals = rec.score[:S, iptm_idx].astype(np.float64) if has_iptm else np.zeros(S, dtype=np.float64)
    ptm_vals = rec.score[:S, ptm_idx].astype(np.float64) if has_ptm else np.zeros(S, dtype=np.float64)

    # Pull `cons_iface_lddt_mean` from locked base table (strictly computed on prefix 0..S-1)
    cons_if_col = p1b_feat.FEATURE_NAMES.index("cons_iface_lddt_mean")
    cons_if_pres_col = p1b_feat.FEATURE_NAMES.index("cons_iface_present")
    cons_if_vals = base_tbl.X[:S, cons_if_col].astype(np.float64)
    cons_if_ok = bool(np.all(base_tbl.X[:S, cons_if_pres_col] > 0.5))

    if not has_rp:
        # Pure RNA: explicitly mark all interface features absent (0.0, present=False)
        return X_new, P_new

    # 1. Per-draw predicted RNA-Protein C1'-CA contact topology & cross-entity heavy clashes
    rna_cfrac_12 = np.zeros(S, dtype=np.float64)
    prot_cfrac_12 = np.zeros(S, dtype=np.float64)
    n_contacts_log = np.zeros(S, dtype=np.float64)
    tight_cfrac_8 = np.zeros(S, dtype=np.float64)
    min_dist_mean = np.zeros(S, dtype=np.float64)
    iface_clash_rate = np.zeros(S, dtype=np.float64)

    contact_sets_12: List[set] = []
    # Also store per-draw C1'-CA pair distances on `<15A` pairs for cross-draw distance similarity
    pair_dist_maps: List[Dict[Tuple[int, int], float]] = []

    for s in range(S):
        xyz = rec.xyz[s].astype(np.float64)
        r_pts = xyz[rna_c1]
        p_pts = xyz[prot_ca]
        tree_p = cKDTree(p_pts)
        # Nearest protein CA per RNA C1'
        d_min, _ = tree_p.query(r_pts, k=1)
        min_dist_mean[s] = float(np.mean(np.minimum(d_min, 25.0)))
        tight_cfrac_8[s] = float(np.mean(d_min <= 8.0))

        # All (rna_idx, prot_idx) contacts within 12A and 15A
        nbrs_15 = tree_p.query_ball_point(r_pts, r=15.0)
        cset12 = set()
        dmap15: Dict[Tuple[int, int], float] = {}
        rna_hit12 = 0
        prot_hit12 = set()
        for ri, p_list in enumerate(nbrs_15):
            if not p_list:
                continue
            p_arr = np.asarray(p_list, dtype=np.int64)
            dists = np.linalg.norm(p_pts[p_arr] - r_pts[ri], axis=1)
            hit_any12 = False
            for pj, dv in zip(p_arr, dists):
                key = (ri, int(pj))
                dv_f = float(dv)
                dmap15[key] = dv_f
                if dv_f <= 12.0:
                    cset12.add(key)
                    prot_hit12.add(int(pj))
                    hit_any12 = True
            if hit_any12:
                rna_hit12 += 1

        rna_cfrac_12[s] = float(rna_hit12) / float(len(rna_c1))
        prot_cfrac_12[s] = float(len(prot_hit12)) / float(len(prot_ca))
        n_contacts_log[s] = float(np.log1p(len(cset12)))
        contact_sets_12.append(cset12)
        pair_dist_maps.append(dmap15)

        # Cross-entity RNA-Protein heavy-atom clashes (<2.0A) via fast cKDTree
        if len(rna_atoms) > 0 and len(prot_atoms) > 0:
            tree_ra = cKDTree(xyz[rna_atoms])
            tree_pa = cKDTree(xyz[prot_atoms])
            n_cl = tree_ra.count_neighbors(tree_pa, r=2.0)
            iface_clash_rate[s] = float(n_cl) / float(len(rna_atoms))

    # 2. Cross-draw interface contact Jaccard & distance similarity strictly within prefix 0..S-1
    jac_mean = np.ones(S, dtype=np.float64)
    dsim_mean = np.ones(S, dtype=np.float64)
    if S > 1:
        for i in range(S):
            j_vals: List[float] = []
            d_vals: List[float] = []
            ci = contact_sets_12[i]
            mi = pair_dist_maps[i]
            for j in range(S):
                if i == j:
                    continue
                cj = contact_sets_12[j]
                union_sz = len(ci | cj)
                j_vals.append(float(len(ci & cj)) / float(union_sz) if union_sz > 0 else 1.0)
                # Symmetric interface distance similarity on union of <15A predicted contacts
                mj = pair_dist_maps[j]
                u_keys = set(mi.keys()) | set(mj.keys())
                if not u_keys:
                    d_vals.append(1.0)
                else:
                    errs = [abs(mi.get(k, 16.0) - mj.get(k, 16.0)) for k in u_keys]
                    # Smooth lDDT-like similarity exp(-mae / 4.0)
                    d_vals.append(float(np.exp(-float(np.mean(errs)) / 4.0)))
            jac_mean[i] = float(np.mean(j_vals))
            dsim_mean[i] = float(np.mean(d_vals))

    # Within-target relative statistics strictly within prefix 0..S-1
    n_contacts_rel, _, _ = p1b_feat._rel_stats(n_contacts_log)
    min_dist_rel, _, _ = p1b_feat._rel_stats(min_dist_mean)
    clash_rel, _, _ = p1b_feat._rel_stats(iface_clash_rate)
    jac_rel, _, _ = p1b_feat._rel_stats(jac_mean)
    dsim_rel, _, _ = p1b_feat._rel_stats(dsim_mean)

    # Native iptm / ptm interface coupling
    _, iptm_rel_max, iptm_z = p1b_feat._rel_stats(iptm_vals, valid=np.full(S, has_iptm, dtype=bool))
    iptm_minus_ptm = (iptm_vals - ptm_vals) if (has_iptm and has_ptm) else np.zeros(S, dtype=np.float64)
    iptm_minus_ptm_rel, _, _ = p1b_feat._rel_stats(
        iptm_minus_ptm, valid=np.full(S, has_iptm and has_ptm, dtype=bool)
    )
    iptm_x_cons = (iptm_vals * cons_if_vals) if (has_iptm and cons_if_ok) else np.zeros(S, dtype=np.float64)
    iptm_x_cons_rel, _, _ = p1b_feat._rel_stats(
        iptm_x_cons, valid=np.full(S, has_iptm and cons_if_ok, dtype=bool)
    )

    cols = [
        (rna_cfrac_12, True),
        (prot_cfrac_12, True),
        (n_contacts_log, True),
        (n_contacts_rel, True),
        (tight_cfrac_8, True),
        (min_dist_mean, True),
        (min_dist_rel, True),
        (iface_clash_rate, True),
        (clash_rel, True),
        (jac_mean, S > 1),
        (jac_rel, S > 1),
        (dsim_mean, S > 1),
        (dsim_rel, S > 1),
        (iptm_rel_max, has_iptm),
        (iptm_z, has_iptm),
        (iptm_minus_ptm, has_iptm and has_ptm),
        (iptm_minus_ptm_rel, has_iptm and has_ptm),
        (iptm_x_cons_rel, has_iptm and cons_if_ok),
    ]
    for ci, (arr, ok) in enumerate(cols):
        X_new[:, ci] = arr
        P_new[:, ci] = bool(ok)
    assert np.isfinite(X_new).all()
    return X_new, P_new


def _augment_table(
    base: p1b_feat.TargetFeatureTable,
    X_extra: np.ndarray,
    P_extra: np.ndarray,
) -> p1b_feat.TargetFeatureTable:
    t = copy.copy(base)
    t.X = np.concatenate([base.X, X_extra], axis=1)
    t.X_present = np.concatenate([base.X_present, P_extra], axis=1)
    return t


def _verify_gt_perturbation_invariance(
    panel_rows: List[Dict[str, Any]],
    recs_by_uid: Dict[str, p1b_io.TargetInferenceRecord],
    base_tables_by_uid: Dict[str, p1b_feat.TargetFeatureTable],
    ext_feats_by_uid: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Perturb GT `atom_array.coord` & `atom_array.is_resolved` on 5 RNP targets -> assert 0.0 feature diff!"""
    rnp_rows = [r for r in panel_rows if str(r["domain"]).upper() == "RNP"][:5]
    p1b_io._ensure_protenix_paths()
    from v2_dataset import V2BioassemblyFeaturizer

    orig_loader = V2BioassemblyFeaturizer.load_bioassembly
    max_diff = 0.0
    tested_pdbs: List[str] = []

    def _corrupted_loader(path: Path):
        bio = orig_loader(path)
        aa = bio["atom_array"]
        rng = np.random.default_rng(999)
        aa.coord = rng.normal(loc=1234.5, scale=500.0, size=aa.coord.shape).astype(np.float32)
        if hasattr(aa, "is_resolved"):
            aa.is_resolved = np.zeros_like(aa.is_resolved, dtype=bool)
        return bio

    try:
        V2BioassemblyFeaturizer.load_bioassembly = staticmethod(_corrupted_loader)
        for row in rnp_rows:
            pdb = str(row["pdb_id"]).lower()
            uid = [u for u in recs_by_uid if u.split(":")[0].lower() == pdb][0]
            rec_orig = recs_by_uid[uid]
            rec_pert = copy.copy(rec_orig)
            rec_pert.topology = p1b_io.load_inference_topology_from_bioassembly(Path(row["bioassembly_pkl"]), pdb)
            x_pert, _ = _extract_pred_iface_features(rec_pert, base_tables_by_uid[uid], prefix_draws=5)
            diff = float(np.max(np.abs(x_pert - ext_feats_by_uid[uid])))
            max_diff = max(max_diff, diff)
            tested_pdbs.append(pdb)
    finally:
        V2BioassemblyFeaturizer.load_bioassembly = orig_loader

    assert max_diff == 0.0, f"GT LEAKAGE DETECTED! max_diff={max_diff}"
    return {"tested_rnp_pdbs": tested_pdbs, "max_abs_diff": max_diff, "passed": max_diff == 0.0}


def _fit_and_score_gbdt_if_protect_custom(
    train_tables: Sequence[p1b_feat.TargetFeatureTable],
    eval_tables: Sequence[p1b_feat.TargetFeatureTable],
    labels_by_uid: Dict[str, p1b_io.TargetLabelRecord],
    *,
    feature_indices: Sequence[int],
    hparams: Dict[str, Any],
    prot_cfg: Dict[str, Any],
    seed: int = 250630,
) -> Dict[str, np.ndarray]:
    """Exact same `gbdt_pairwise` + `FoldLocalPreprocessor` + `P1b_IF_Protect` objective on given `feature_indices`."""
    preproc = p1b_mod.FoldLocalPreprocessor(feature_indices=list(feature_indices)).fit(train_tables)

    w_if = float(prot_cfg["w_if"])
    veto_scale = float(prot_cfg["if_veto_scale"])
    rnp_boost = float(prot_cfg["rnp_pair_boost"])
    if_margin = float(prot_cfg["if_margin"])
    weight_by_margin = bool(hparams.get("weight_by_margin", False))

    diffs: List[np.ndarray] = []
    ys: List[int] = []
    ws: List[float] = []

    for tbl in train_tables:
        lbl = labels_by_uid[tbl.target_uid]
        Z = preproc.transform_table(tbl)
        u, ok, ifc, if_ok = s3._compute_if_protect_utility(lbl, tbl.domain, tbl.prefix_draws, w_if=w_if)
        S = Z.shape[0]
        dom = str(tbl.domain).upper()
        is_rnp_or_mix = dom in ("RNP", "MIXED")

        t_pairs: List[Tuple[int, int, float]] = []
        for i in range(S):
            if not ok[i]:
                continue
            for j in range(i + 1, S):
                if not ok[j]:
                    continue
                du = float(u[i] - u[j])
                if abs(du) < INFORMATIVE_ABS_MIN:
                    continue
                win, lose = (i, j) if du > 0 else (j, i)
                w_pair = abs(du) if weight_by_margin else 1.0
                if is_rnp_or_mix and if_ok[win] and if_ok[lose]:
                    dif = float(ifc[win] - ifc[lose])
                    if dif < -if_margin:
                        if veto_scale <= 0.0:
                            continue
                        w_pair *= veto_scale
                t_pairs.append((win, lose, w_pair))

        if not t_pairs:
            continue
        tot_w = sum(w for _, _, w in t_pairs)
        target_scale = rnp_boost if dom == "RNP" else 1.0
        for win, lose, w in t_pairs:
            nw = target_scale * (w / max(tot_w, 1e-12))
            diffs.append(Z[win] - Z[lose])
            ys.append(1)
            ws.append(nw)
            diffs.append(Z[lose] - Z[win])
            ys.append(0)
            ws.append(nw)

    if not diffs:
        return {t.target_uid: t.raw_ranking_score.astype(np.float64).copy() for t in eval_tables}

    clf = HistGradientBoostingClassifier(
        max_iter=int(hparams.get("max_iter", 60)),
        max_depth=int(hparams.get("max_depth", 3)),
        learning_rate=float(hparams.get("learning_rate", 0.05)),
        min_samples_leaf=int(hparams.get("min_samples_leaf", 10)),
        l2_regularization=float(hparams.get("l2_regularization", 2.0)),
        early_stopping=False,
        random_state=seed,
    )
    clf.fit(np.vstack(diffs), np.asarray(ys, dtype=np.int64), sample_weight=np.asarray(ws, dtype=np.float64))

    scores_out: Dict[str, np.ndarray] = {}
    for tbl in eval_tables:
        Z = preproc.transform_table(tbl)
        S = Z.shape[0]
        if S == 1:
            scores_out[tbl.target_uid] = np.zeros(1, dtype=np.float64)
            continue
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
        anti = mat - mat.T
        scores_out[tbl.target_uid] = (np.sum(anti, axis=1) / float(S - 1)).astype(np.float64)
    return scores_out


def _apply_iptm_anchor(
    tables: Sequence[p1b_feat.TargetFeatureTable],
    raw_scores: Dict[str, np.ndarray],
    iptm_by_uid: Dict[str, Tuple[np.ndarray, bool]],
    lam: float,
) -> Dict[str, np.ndarray]:
    """Residual anchor on RNP/MIXED: `(1-lam)*z(p1b_score) + lam*z(iptm)` (`lam=0` strictly on Pure RNA!)."""
    out: Dict[str, np.ndarray] = {}
    for t in tables:
        sc = raw_scores[t.target_uid][: t.prefix_draws].astype(np.float64)
        if lam <= 0.0 or t.domain.upper() == "RNA":
            out[t.target_uid] = sc.copy()
            continue
        iptm_arr, ok = iptm_by_uid[t.target_uid]
        if not ok or t.prefix_draws <= 1:
            out[t.target_uid] = sc.copy()
            continue
        out[t.target_uid] = (1.0 - lam) * _zscore_1d(sc) + lam * _zscore_1d(iptm_arr[: t.prefix_draws])
    return out


def run_7fold_nested_cv_arm(
    tables: Sequence[p1b_feat.TargetFeatureTable],
    fold_of: Dict[str, str],
    labels_by_uid: Dict[str, p1b_io.TargetLabelRecord],
    iptm_by_uid: Dict[str, Tuple[np.ndarray, bool]],
    *,
    arm_name: str,
    use_pred_iface: bool,
    use_iptm_anchor: bool,
    seed: int = 250630,
) -> Dict[str, Any]:
    """Strict 7-fold original `train_oof` outer x 6-fold inner nested CV, zero outer leakage!"""
    D_total = tables[0].X.shape[1]
    base_idx = p1b_feat.feature_indices_for_set("all_4_families")
    f_idx = list(range(D_total)) if use_pred_iface else base_idx

    hp_grid = p1b_cv.default_hparam_grid("gbdt_pairwise")
    lam_grid = IPTM_ANCHOR_GRID if use_iptm_anchor else (0.0,)

    oof_scores: Dict[str, np.ndarray] = {}
    outer_selections: List[Dict[str, Any]] = []

    for outer_f in FOLDS_7:
        train_outer = [t for t in tables if fold_of[t.target_uid] != outer_f]
        test_outer = [t for t in tables if fold_of[t.target_uid] == outer_f]
        inner_folds = [f for f in FOLDS_7 if f != outer_f]
        assert len(train_outer) == 72 and len(test_outer) == 12

        best_cfg = None
        best_obj = (-1, -1e9, -1e9, -1e9)
        for pcfg in IF_PROTECT_GRID:
            for hp in hp_grid:
                inner_oof_raw: Dict[str, np.ndarray] = {}
                for in_f in inner_folds:
                    tr_in = [t for t in train_outer if fold_of[t.target_uid] != in_f]
                    va_in = [t for t in train_outer if fold_of[t.target_uid] == in_f]
                    inner_oof_raw.update(
                        _fit_and_score_gbdt_if_protect_custom(
                            tr_in, va_in, labels_by_uid, feature_indices=f_idx, hparams=hp, prot_cfg=pcfg, seed=seed
                        )
                    )
                for lam in lam_grid:
                    inner_oof = _apply_iptm_anchor(train_outer, inner_oof_raw, iptm_by_uid, lam)
                    obj = s3._quick_rnp_if_objective(train_outer, inner_oof, labels_by_uid)
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (hp, pcfg, lam)

        assert best_cfg is not None
        best_hp, best_pcfg, best_lam = best_cfg
        fold_raw = _fit_and_score_gbdt_if_protect_custom(
            train_outer, test_outer, labels_by_uid, feature_indices=f_idx, hparams=best_hp, prot_cfg=best_pcfg, seed=seed
        )
        fold_scores = _apply_iptm_anchor(test_outer, fold_raw, iptm_by_uid, best_lam)
        oof_scores.update(fold_scores)
        outer_selections.append({
            "outer_fold": outer_f,
            "selected_hparams": best_hp,
            "selected_if_protect_cfg": best_pcfg,
            "selected_iptm_anchor_lam": best_lam,
            "inner_obj": list(best_obj),
        })

    assert set(oof_scores.keys()) == {t.target_uid for t in tables}
    return {"arm": arm_name, "oof_scores": oof_scores, "outer_fold_selections": outer_selections}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    panel_rows = [json.loads(l) for l in (W3_DIR / "panel_inner84_locked.jsonl").open("r", encoding="utf-8") if l.strip()]
    assert len(panel_rows) == 84
    pred_dir = W3_DIR / "predictions" / TAG
    eval_json = W3_DIR / f"{TAG}_eval.json"
    eval_raw = json.loads(eval_json.read_text(encoding="utf-8"))
    eval_by_pdb = {str(r["pdb_id"]).lower(): r for r in eval_raw["records"]}
    fold_by_pdb = {str(r["pdb_id"]).lower(): str(r["train_oof_fold"]) for r in panel_rows}
    tok_by_pdb = {str(r["pdb_id"]).lower(): int(r["n_tokens"]) for r in panel_rows}

    # 1. Honest audit of sealed inner84 NPZ keys (confirming PAE matrix absence on disk, zero re-inference!)
    npz_key_sets = set()
    for p in sorted(pred_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            npz_key_sets.add(tuple(sorted(z.files)))
    assert len(npz_key_sets) == 1
    sealed_npz_keys = list(next(iter(npz_key_sets)))
    bank_pae_audit = {
        "n_npz_audited": 84,
        "sealed_npz_keys": sealed_npz_keys,
        "pae_matrix_serialized_on_disk": any("pae" in k.lower() for k in sealed_npz_keys),
        "reason": "Locked eval_f0_v3_safe.py runs with return_full_data=False (saving scalar ranking_scores, ptm, iptm, gpde, plddt_mean_0_100 + pred_coords only).",
        "zero_reinference_honored": True,
    }

    oof_rfm_prov = RFMv3PriorProvider(
        mode="train_oof",
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=MC_ASM_JSON if MC_ASM_JSON.is_file() else None,
    )
    recs = p1b_io.load_inference_bank(pred_dir, panel_rows=panel_rows, bank_format="eval_f0_v3", verify_npz_sha=True)
    assert len(recs) == 84
    recs_by_uid = {r.target_uid: r for r in recs}

    # Extract true-prefix base & augmented tables for S=1, 3, 5
    base_tables_by_S: Dict[int, List[p1b_feat.TargetFeatureTable]] = {}
    aug_tables_by_S: Dict[int, List[p1b_feat.TargetFeatureTable]] = {}
    iptm_by_uid: Dict[str, Tuple[np.ndarray, bool]] = {}
    ext_s5_by_uid: Dict[str, np.ndarray] = {}

    for r in recs:
        col_map = {nm: idx for idx, nm in enumerate(r.column_order)}
        ii = col_map.get("iptm")
        ok = (ii is not None) and bool(np.all(r.present[:, ii])) and bool(np.all(np.isfinite(r.score[:, ii])))
        iptm_by_uid[r.target_uid] = (r.score[:, ii].astype(np.float64) if ok else np.zeros(r.score.shape[0]), ok)

    for S in (1, 3, 5):
        b_list: List[p1b_feat.TargetFeatureTable] = []
        a_list: List[p1b_feat.TargetFeatureTable] = []
        for r in sorted(recs, key=lambda x: x.target_uid):
            bt = p1b_feat.extract_features_for_target(r, prefix_draws=S, rfm_provider=oof_rfm_prov)
            xe, pe = _extract_pred_iface_features(r, bt, prefix_draws=S)
            at = _augment_table(bt, xe, pe)
            assert np.isfinite(bt.X).all() and np.isfinite(at.X).all()
            b_list.append(bt)
            a_list.append(at)
            if S == 5:
                ext_s5_by_uid[r.target_uid] = xe
        base_tables_by_S[S] = b_list
        aug_tables_by_S[S] = a_list

    # 2. Explicit 5-RNP-target GT-perturbation invariance check (0.0 diff required!)
    gt_inv = _verify_gt_perturbation_invariance(
        panel_rows, recs_by_uid, {t.target_uid: t for t in base_tables_by_S[5]}, ext_s5_by_uid
    )
    print(f"[Task A GT-Invariance Check] {gt_inv}", flush=True)

    # 3. Verify bit-for-bit parity of base locked 55-feature matrix with §30!
    h_base = hashlib.sha256()
    for t in base_tables_by_S[5]:
        h_base.update(t.target_uid.encode("utf-8"))
        h_base.update(np.ascontiguousarray(t.X, dtype=np.float64).tobytes())
        h_base.update(np.ascontiguousarray(t.X_present, dtype=np.bool_).tobytes())
    base_feat_sha = h_base.hexdigest()
    w3_ref = json.loads((W3_DIR / "step3_nested_cv_results.json").read_text(encoding="utf-8"))
    assert base_feat_sha == w3_ref["shared_locked_feature_matrix_sha256"], "Base 55-feature SHA mismatch vs §30!"

    h_aug = hashlib.sha256()
    for t in aug_tables_by_S[5]:
        h_aug.update(t.target_uid.encode("utf-8"))
        h_aug.update(np.ascontiguousarray(t.X, dtype=np.float64).tobytes())
        h_aug.update(np.ascontiguousarray(t.X_present, dtype=np.bool_).tobytes())
    aug_feat_sha = h_aug.hexdigest()

    fold_of = {t.target_uid: fold_by_pdb[t.target_uid.split(":")[0].lower()] for t in base_tables_by_S[5]}
    labels = p1b_io.load_isolated_labels(
        pred_dir,
        [t.target_uid for t in base_tables_by_S[5]],
        bank_format="eval_f0_v3",
        eval_json_path=eval_json,
        expected_draw_coord_shas={t.target_uid: t.draw_coord_sha for t in base_tables_by_S[5]},
    )

    ARMS = (
        "Native",
        "P1b_Current",
        "P1b_IF_Protect",
        "P1b_IF_Protect_PredIface",
        "P1b_IF_Protect_IPTM_Anchor",
        "P1b_IF_Protect_PredIface_IPTM",
    )

    arm_results_by_S: Dict[int, Dict[str, Any]] = {}
    for S in (1, 3, 5):
        bt_S = base_tables_by_S[S]
        at_S = aug_tables_by_S[S]
        arm_results_by_S[S] = {}
        for arm in ARMS:
            if S == 1:
                arm_res = {"arm": arm, "oof_scores": {t.target_uid: np.zeros(1, dtype=np.float64) for t in bt_S}, "outer_fold_selections": []}
            elif arm in ("Native", "P1b_Current", "P1b_IF_Protect"):
                arm_res = s3.run_7fold_nested_cv(bt_S, fold_of, labels, arm_name=arm, seed=250630)
            elif arm == "P1b_IF_Protect_PredIface":
                arm_res = run_7fold_nested_cv_arm(
                    at_S, fold_of, labels, iptm_by_uid, arm_name=arm, use_pred_iface=True, use_iptm_anchor=False, seed=250630
                )
            elif arm == "P1b_IF_Protect_IPTM_Anchor":
                arm_res = run_7fold_nested_cv_arm(
                    bt_S, fold_of, labels, iptm_by_uid, arm_name=arm, use_pred_iface=False, use_iptm_anchor=True, seed=250630
                )
            elif arm == "P1b_IF_Protect_PredIface_IPTM":
                arm_res = run_7fold_nested_cv_arm(
                    at_S, fold_of, labels, iptm_by_uid, arm_name=arm, use_pred_iface=True, use_iptm_anchor=True, seed=250630
                )
            else:
                raise ValueError(arm)

            ptm = s3._extract_per_target_metrics(bt_S, arm_res["oof_scores"], labels, eval_by_pdb)
            subgroups = {
                "ALL": bt_S,
                "Pure_RNA": [t for t in bt_S if t.domain.upper() == "RNA"],
                "RNP": [t for t in bt_S if t.domain.upper() == "RNP"],
                "MIXED": [t for t in bt_S if t.domain.upper() == "MIXED"],
                "Short_le282": [t for t in bt_S if tok_by_pdb[t.target_uid.split(":")[0].lower()] <= 282],
                "Long_gt282": [t for t in bt_S if tok_by_pdb[t.target_uid.split(":")[0].lower()] > 282],
                "XLong_gt512": [t for t in bt_S if tok_by_pdb[t.target_uid.split(":")[0].lower()] > 512],
            }
            arm_results_by_S[S][arm] = {
                "outer_fold_selections": arm_res["outer_fold_selections"],
                "subgroups": {k: s3._summarize_arm_subgroup(v, arm_res["oof_scores"], labels, ptm) for k, v in subgroups.items()},
                "per_target": ptm,
                "oof_scores": {u: [round(float(x), 8) for x in arr] for u, arr in arm_res["oof_scores"].items()},
            }
            if S == 5:
                sa = arm_results_by_S[5][arm]["subgroups"]["ALL"]
                sp = arm_results_by_S[5][arm]["subgroups"]["Pure_RNA"]
                sr = arm_results_by_S[5][arm]["subgroups"]["RNP"]
                print(
                    f"[Task A S=5 {arm:29s}] ALL={sa['top1_utility']:.4f} PureRNA={sp['top1_rna_lddt']:.4f} "
                    f"RNP_RNA={sr['top1_rna_lddt']:.4f} RNP_IF={sr['top1_iface_lddt']:.4f} "
                    f"RNP_Prot={sr['top1_prot_lddt']:.4f} pairAcc(All/RNP-RNA/RNP-IF)="
                    f"{sa['pairAcc_289_util']['micro']:.4f}/{sr['pairAcc_289_rna']['micro']:.4f}/{sr['pairAcc_289_iface']['micro']:.4f}",
                    flush=True,
                )

    # Confirm exact parity of the 3 baseline arms against §30!
    for arm in ("Native", "P1b_Current", "P1b_IF_Protect"):
        assert arm_results_by_S[5][arm]["oof_scores"] == w3_ref["results_by_S"]["5"][arm]["oof_scores"], (
            f"OOF score parity drift on {arm} vs §30!"
        )

    # 50,000-resample equal-component paired bootstraps on S=5
    ts5 = base_tables_by_S[5]
    sub_uids = {
        "ALL": [t.target_uid for t in ts5],
        "Pure_RNA": [t.target_uid for t in ts5 if t.domain.upper() == "RNA"],
        "RNP": [t.target_uid for t in ts5 if t.domain.upper() == "RNP"],
        "MIXED": [t.target_uid for t in ts5 if t.domain.upper() == "MIXED"],
    }
    contrasts = [
        ("P1b_IF_Protect_vs_Native", "Native", "P1b_IF_Protect"),
        ("P1b_IF_Protect_PredIface_vs_Native", "Native", "P1b_IF_Protect_PredIface"),
        ("P1b_IF_Protect_IPTM_Anchor_vs_Native", "Native", "P1b_IF_Protect_IPTM_Anchor"),
        ("P1b_IF_Protect_PredIface_IPTM_vs_Native", "Native", "P1b_IF_Protect_PredIface_IPTM"),
        ("P1b_IF_Protect_PredIface_vs_IF_Protect", "P1b_IF_Protect", "P1b_IF_Protect_PredIface"),
        ("P1b_IF_Protect_IPTM_Anchor_vs_IF_Protect", "P1b_IF_Protect", "P1b_IF_Protect_IPTM_Anchor"),
        ("P1b_IF_Protect_PredIface_IPTM_vs_IF_Protect", "P1b_IF_Protect", "P1b_IF_Protect_PredIface_IPTM"),
    ]
    boot50k: Dict[str, Any] = {}
    for cname, arm_a, arm_b in contrasts:
        boot50k[cname] = {}
        pa = arm_results_by_S[5][arm_a]["per_target"]
        pb = arm_results_by_S[5][arm_b]["per_target"]
        for sg, uids in sub_uids.items():
            boot50k[cname][sg] = {}
            for mk in ("utility", "rna_lddt", "iface_lddt", "prot_lddt", "complex_lddt"):
                dmap = {u: float(pb[u][mk] - pa[u][mk]) for u in uids if pa[u].get(mk) is not None and pb[u].get(mk) is not None}
                if dmap:
                    boot50k[cname][sg][mk] = s3._equal_comp_bootstrap_50k(dmap, B=50000, seed=250630)

    # Gate checks for every new 4th arm
    native_rnp_if_pa = arm_results_by_S[5]["Native"]["subgroups"]["RNP"]["pairAcc_289_iface"]["micro"]
    gate_summary: Dict[str, Any] = {}
    for arm in ("P1b_IF_Protect", "P1b_IF_Protect_PredIface", "P1b_IF_Protect_IPTM_Anchor", "P1b_IF_Protect_PredIface_IPTM"):
        b_rnp = boot50k[f"{arm}_vs_Native"]["RNP"]
        pa_if = arm_results_by_S[5][arm]["subgroups"]["RNP"]["pairAcc_289_iface"]["micro"]
        gate_summary[arm] = {
            "RNP_dRNA": b_rnp["rna_lddt"]["delta_mean"],
            "RNP_dRNA_ge_0005": bool(b_rnp["rna_lddt"]["delta_mean"] >= 0.005),
            "RNP_dIF": b_rnp["iface_lddt"]["delta_mean"],
            "RNP_dIF_ge_0": bool(b_rnp["iface_lddt"]["delta_mean"] >= 0.0),
            "BOTH_335_PASS": bool(b_rnp["rna_lddt"]["delta_mean"] >= 0.005 and b_rnp["iface_lddt"]["delta_mean"] >= 0.0),
            "RNP_IF_pairAcc_289": pa_if,
            "RNP_IF_pairAcc_gt_Native": bool(pa_if > native_rnp_if_pa),
            "A05_RNP_IF": b_rnp["iface_lddt"],
            "B05_RNP_Prot": b_rnp["prot_lddt"],
            "B05_RNP_Cplx": b_rnp["complex_lddt"],
        }

    res_obj = {
        "ticket": "W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP",
        "scope_label": "RANKER_ONLY_EXPLORATORY",
        "split_scope": "STRICT_INNER_TRAIN_ONLY",
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "bank_pae_audit": bank_pae_audit,
        "gt_perturbation_invariance": gt_inv,
        "parity_vs_sec30_exact": True,
        "base_55_feature_sha256": base_feat_sha,
        "aug_73_feature_sha256": aug_feat_sha,
        "pred_iface_feature_names": list(PRED_IFACE_FEATURE_NAMES),
        "bootstrap_B": 50000,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate_summary_S5": gate_summary,
        "bootstraps_50k_S5": boot50k,
        "results_by_S": {str(S): arm_results_by_S[S] for S in (1, 3, 5)},
    }
    (OUT_DIR / "taskA_pae_ablation_results.json").write_text(json.dumps(res_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Render concise, honest Chinese Markdown report
    lines = [
        "# `§31` 任务 A：`inner84` 预测侧界面特征 & `iptm` 残差锚定第 4 消融臂报告（`RANKER_ONLY_EXPLORATORY`）",
        "",
        "- **严格定位声明**：**`RANKER_ONLY_EXPLORATORY`**（生成器 `D = 1a-V2A step-1050` 覆盖全部 `inner_train`，仅排序器严格 7 折原 `train_oof` 分量折外探索；`PYTHONHASHSEED=0`；零重推，100% 复用已封存 420-draw `bank_seal_manifest.json` `a54921d2...`）。",
        "- **诚实底库审计（零隐瞒）**：已核查全部 `84/84` 个封存 `.npz` 仅包含 `['gpde', 'iptm', 'plddt_mean_0_100', 'pred_coords', 'ptm', 'ranking_scores']`（因锁定版 `eval_f0_v3_safe.py` 以 `return_full_data=False` 落盘，**未落盘 `[L, L]` `pae` 矩阵**，锁定 55 维特征中 `nat_mean_pae_present == 0`、`nat_iface_pae_present == 0`）。",
        f"- **零泄漏 & 复现铁证**：① 基线三臂（`Native / P1b_Current / P1b_IF_Protect`）与 `§30` 逐样本分数 **100% bit-exact 一致**（锁定 55 维特征 `SHA-256 = {base_feat_sha[:16]}...`）；② 18 维新增预测侧界面特征（`pred_coords` C1'-CA 接触拓扑 + 跨实体 `<2Å` 碰撞 + 前缀 `0..S-1` 跨 draw 界面接触 Jaccard/距离共识 + `iptm` 相对/z-score/交互项，Pure RNA 严格 `X_present=False`）经 5 例 RNP **GT 坐标/掩码置乱不变性检验**，`max_abs_diff = {gt_inv['max_abs_diff']}`（PASS）。",
        "",
        "## 一、主表（`S=5`，84 独立分量等权：`35 Pure RNA + 35 RNP + 14 MIXED`）",
        "",
        "| 方案 | ALL 主效用 (Regret) | Pure RNA | RNP RNA | RNP IF | RNP Prot | RNP Cplx | `pairAcc_289` (All / RNP-RNA / RNP-IF) | `§335` 双达标 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for arm in ARMS:
        sg = arm_results_by_S[5][arm]["subgroups"]
        a, pr, rn = sg["ALL"], sg["Pure_RNA"], sg["RNP"]
        gs = gate_summary.get(arm)
        gtxt = "PASS" if (gs and gs["BOTH_335_PASS"]) else ("—" if gs is None else "FAIL")
        lines.append(
            f"| `{arm}` | `{a['top1_utility']:.4f}` (`{a['regret_utility']:.4f}`) | `{pr['top1_rna_lddt']:.4f}` "
            f"| `{rn['top1_rna_lddt']:.4f}` | `{rn['top1_iface_lddt']:.4f}` | `{rn['top1_prot_lddt']:.4f}` "
            f"| `{rn['top1_complex_lddt']:.4f}` "
            f"| `{a['pairAcc_289_util']['micro']:.4f}` / `{rn['pairAcc_289_rna']['micro']:.4f}` / `{rn['pairAcc_289_iface']['micro']:.4f}` | {gtxt} |"
        )

    lines += [
        "",
        "## 二、`S1 / S3 / S5` 真子集前缀缩放（严格按前缀重算全部共识特征）",
        "",
        "| 方案 | `S=1` ALL / RNP RNA / RNP IF | `S=3` ALL / RNP RNA / RNP IF | `S=5` ALL / RNP RNA / RNP IF |",
        "|---|---|---|---|",
    ]
    for arm in ARMS:
        s1a, s1r = arm_results_by_S[1][arm]["subgroups"]["ALL"], arm_results_by_S[1][arm]["subgroups"]["RNP"]
        s3a, s3r = arm_results_by_S[3][arm]["subgroups"]["ALL"], arm_results_by_S[3][arm]["subgroups"]["RNP"]
        s5a, s5r = arm_results_by_S[5][arm]["subgroups"]["ALL"], arm_results_by_S[5][arm]["subgroups"]["RNP"]
        lines.append(
            f"| `{arm}` | `{s1a['top1_utility']:.4f}` / `{s1r['top1_rna_lddt']:.4f}` / `{s1r['top1_iface_lddt']:.4f}` "
            f"| `{s3a['top1_utility']:.4f}` / `{s3r['top1_rna_lddt']:.4f}` / `{s3r['top1_iface_lddt']:.4f}` "
            f"| `{s5a['top1_utility']:.4f}` / `{s5r['top1_rna_lddt']:.4f}` / `{s5r['top1_iface_lddt']:.4f}` |"
        )

    lines += [
        "",
        "## 三、50,000 次分量等权配对 Bootstrap 与 `A05 / B05` 极值体检（`S=5`）",
        "",
        "| 对照 | 领域 | 指标 | `Δ Mean` | `95% CI (50k)` | `P(Δ>0)` | 胜/平/负 | 3rd-Smallest | Worst-LOO | Worst Target |",
        "|---|---|---|---:|---|---:|---|---|---:|---|",
    ]
    for cname, _, _ in contrasts:
        for sg, mks in (("ALL", ("utility", "rna_lddt", "complex_lddt")), ("Pure_RNA", ("rna_lddt",)), ("RNP", ("rna_lddt", "iface_lddt", "prot_lddt", "complex_lddt"))):
            for mk in mks:
                b = boot50k[cname][sg].get(mk)
                if not b:
                    continue
                lines.append(
                    f"| `{cname}` | `{sg}` | `{mk}` | `{b['delta_mean']:+.4f}` | `[{b['ci95_lo']:+.4f}, {b['ci95_hi']:+.4f}]` "
                    f"| `{b['p_gt_0']:.3f}` | `{b['wins']}/{b['ties']}/{b['losses']}` "
                    f"| `{b['third_smallest']['delta']:+.4f}` (`{b['third_smallest']['pdb_id']}`) "
                    f"| `{b['worst_loo_mean']:+.4f}` | `{b['worst_target']['delta']:+.4f}` (`{b['worst_target']['pdb_id']}`) |"
                )

    lines += [
        "",
        "## 四、7 外折内嵌选参记录（零外折窥视）",
        "",
        "| Outer Fold | `PredIface` (`w_if, veto, boost`) | `IPTM_Anchor` (`w_if, veto, boost, lam`) | `PredIface_IPTM` (`w_if, veto, boost, lam`) |",
        "|---|---|---|---|",
    ]
    for i in range(7):
        s_pi = arm_results_by_S[5]["P1b_IF_Protect_PredIface"]["outer_fold_selections"][i]
        s_ia = arm_results_by_S[5]["P1b_IF_Protect_IPTM_Anchor"]["outer_fold_selections"][i]
        s_bo = arm_results_by_S[5]["P1b_IF_Protect_PredIface_IPTM"]["outer_fold_selections"][i]
        lines.append(
            f"| `{s_pi['outer_fold']}` "
            f"| `({s_pi['selected_if_protect_cfg']['w_if']}, {s_pi['selected_if_protect_cfg']['if_veto_scale']}, {s_pi['selected_if_protect_cfg']['rnp_pair_boost']})` "
            f"| `({s_ia['selected_if_protect_cfg']['w_if']}, {s_ia['selected_if_protect_cfg']['if_veto_scale']}, {s_ia['selected_if_protect_cfg']['rnp_pair_boost']}, lam={s_ia['selected_iptm_anchor_lam']})` "
            f"| `({s_bo['selected_if_protect_cfg']['w_if']}, {s_bo['selected_if_protect_cfg']['if_veto_scale']}, {s_bo['selected_if_protect_cfg']['rnp_pair_boost']}, lam={s_bo['selected_iptm_anchor_lam']})` |"
        )

    lines += [
        "",
        "## 五、面向 Stage 1 `eval_f0_v3_safe.py` 的真 `[L, L]` PAE 零成本导出建议（仅建议，未改动任何锁定代码）",
        "- 在 `eval_f0_v3_safe.py` 计算完 `full_data` 后、释放 `pae` 张量前，仅用预测端 `pred_coords`（RNA `C1'` 与蛋白 `CA` `<12 Å` 预测接触掩码，零 GT）额外落盘 4 个 `float64 [S]` 标量列：`pred_iface_mean_pae`, `pred_iface_p25_pae`, `rna_prot_mean_pae`, `rna_mean_plddt`（每靶仅增 `160 B` 磁盘，即可无缝喂入已预留的 `nat_iface_pae` / `nat_rna_plddt` 槽位）。",
    ]
    (OUT_DIR / "REPORT_TASKA_PAE_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Task A DONE] Wrote {OUT_DIR / 'REPORT_TASKA_PAE_ABLATION.md'} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
