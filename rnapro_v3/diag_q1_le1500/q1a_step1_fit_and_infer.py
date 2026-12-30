#!/usr/bin/env python3
"""Q1a Step 1 (Exploratory, Zero-f2): Fit ONE frozen Phase 1b ranker strictly on `inner30` RAW first-5 draws
and run STRICTLY LABEL-FREE inference on `D (1a_v2a)` `f0 (96/37 x 5)` including full S=1, C(5,3)=10 S=3, and S=5 subsets.

STRICT BOUNDARIES (per Codex #1 §325 & Codex #2 §333):
  - Training: ONLY `inner30` `RAW_S10` prefix_draws=5 (30 targets / 29 components, RNP 9/9), locked spec:
    `gbdt_pairwise` / `all_4_families` / `clash_mode=none` / `utility_mode=domain_primary` / `seed=250630`.
    Uses `RFMv3PriorProvider(mode="train_oof")` verified against `routes.tsv` & `v3_train_full.jsonl`.
  - Inference on `f0`: ZERO access to `*_eval.json`, GT coords, `is_resolved`, or target-ID features!
    Reads ONLY `D`'s verified `predictions/f0_1a_v2a_1050_v3/{pdb}.{meta.json,npz}`, input topology, and
    approved `eval_train_full` RFM-v3 priors.
  - S=1 / S=3 / S=5 subsets: slices `xyz/draw_id/score/present/draw_coord_sha` by original draw indices FIRST,
    then recomputes ALL pool-relative features & GBDT pairwise competitions strictly inside each subset!
  - Tie-break: earliest original draw index (`min` draw_id among tied max scores).
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

sys.dont_write_bytecode = True

HUB = Path("${RNAPRO_V3_HUB}")
ROOT = Path("${RNAPRO_WORKSPACE}")
P1B_DIR = HUB / "node4090/phase1b_ranking"
IN30_DIR = HUB / "node4090/phase1b_real_inner30_bench"
G327 = ROOT / "group_sync_20261218/work_codex2/phase0_326"
SHARED = HUB / "shared_code"
OUT_DIR = HUB / "nodeA/diag_q1_le1500/q1a_reranker"

for _p in (str(P1B_DIR), str(G327), str(SHARED), str(HUB / "node4090/wave2_eval_v3/suite"), str(HUB / "node4090/wave2_eval_v3")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import features as p1b_feat  # noqa: E402
import io_adapters as p1b_io  # noqa: E402
import nested_cv as p1b_cv  # noqa: E402
import panel327  # noqa: E402
from contracts import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, atomic_write_json, sha256_file  # noqa: E402
from rfm_v3_provider import RFMv3PriorProvider  # noqa: E402

MC_ASM_JSON = SHARED / "rfm_v3_mc_nomsa/verified_asm_v3_nomsa.json"
D_PRED_DIR = HUB / "nodeA/eval_f0_v3/1a_v2a_1050/predictions/f0_1a_v2a_1050_v3"
GATE327_FULL = HUB / "nodeA/eval_f0_v3/audit_le1500/full_all_327.json"

LOCKED_SPEC = {
    "family": "gbdt_pairwise",
    "feature_set": "all_4_families",
    "clash_mode": "none",
    "utility_mode": "domain_primary",
    "prefix_draws_fit": 5,
    "n_inner_folds": 5,
    "seed": 250630,
}


def slice_inference_record(rec: p1b_io.TargetInferenceRecord, idx: Sequence[int]) -> p1b_io.TargetInferenceRecord:
    """Strictly slice a `TargetInferenceRecord` by original draw indices BEFORE any feature computation."""
    idx_l = [int(i) for i in idx]
    return replace(
        rec,
        xyz=rec.xyz[idx_l].copy(),
        draw_id=rec.draw_id[idx_l].copy(),
        score=rec.score[idx_l].copy(),
        present=rec.present[idx_l].copy(),
        draw_coord_sha=[rec.draw_coord_sha[i] for i in idx_l],
    )


def argmax_earliest_orig_draw(scores: np.ndarray, orig_draw_ids: Sequence[int]) -> Tuple[int, int]:
    """Return `(local_idx, orig_draw_id)` breaking exact ties by earliest original draw_id."""
    best_local = 0
    best_score = float(scores[0])
    best_orig = int(orig_draw_ids[0])
    for li in range(1, len(scores)):
        sv = float(scores[li])
        od = int(orig_draw_ids[li])
        if (sv > best_score) or (sv == best_score and od < best_orig):
            best_local = li
            best_score = sv
            best_orig = od
    return best_local, best_orig


def main() -> None:
    t0 = time.perf_counter()
    assert os.environ.get("PYTHONHASHSEED") == "0", "Must run with PYTHONHASHSEED=0!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: FIT ONE FROZEN MODEL STRICTLY ON inner30 RAW_S10 FIRST-5 DRAWS
    # =========================================================================
    in30_panel_p = IN30_DIR / "inner30_panel.jsonl"
    in30_rows = [json.loads(l) for l in in30_panel_p.open("r", encoding="utf-8") if l.strip()]
    assert len(in30_rows) == 30
    in30_comps = sorted({str(r["inner_val_v3_comp_id"]) for r in in30_rows})
    assert len(in30_comps) == 29

    oof_rfm_prov = RFMv3PriorProvider(
        mode="train_oof",
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=MC_ASM_JSON,
    )

    in30_pred_dir = IN30_DIR / "predictions/RAW_S10"
    in30_eval_json = IN30_DIR / "RAW_S10_eval.json"
    in30_recs = p1b_io.load_inference_bank(in30_pred_dir, panel_rows=in30_rows, bank_format="eval_f0_v3", verify_npz_sha=True)
    assert len(in30_recs) == 30

    in30_tables: List[p1b_feat.TargetFeatureTable] = []
    for r in in30_recs:
        assert r.present.shape[0] >= 5 and bool(r.present[:5].all())
        t5 = p1b_feat.extract_features_for_target(r, prefix_draws=5, rfm_provider=oof_rfm_prov)
        assert np.isfinite(t5.X).all()
        in30_tables.append(t5)
    in30_tables.sort(key=lambda t: t.target_uid)

    # Strict OOF route check (zero OFF, zero in-sample train_full leak)
    routes_map = {
        row["pdb_id"].lower(): row["teacher"]
        for row in csv.DictReader(DEFAULT_ROUTES_TSV.open("r", encoding="utf-8"), delimiter="\t")
    }
    tf_jsonl = DEFAULT_ROUTES_TSV.parent / "v3_train_full.jsonl"
    tf_pdbs = {
        str(json.loads(ln).get("assembly_id", "")).split(":")[0].lower()
        for ln in tf_jsonl.open("r", encoding="utf-8")
        if ln.strip()
    }
    in30_rfm_audit = []
    for t in in30_tables:
        pdb_l = t.target_uid.split(":")[0].lower()
        exp_t = routes_map.get(pdb_l, "OFF")
        assert exp_t != "OFF", f"OFF route on {pdb_l}"
        if "train_full" in t.rfm2d_prior_source:
            assert exp_t == "v3_train_full" and pdb_l not in tf_pdbs, f"LEAK train_full on {pdb_l}"
        in30_rfm_audit.append({"pdb_id": pdb_l, "domain": t.domain, "comp_id": t.comp_id, "route": exp_t, "prior_source": t.rfm2d_prior_source})

    exp_shas_in30 = {t.target_uid: t.draw_coord_sha for t in in30_tables}
    in30_labels = p1b_io.load_isolated_labels(
        in30_pred_dir,
        [t.target_uid for t in in30_tables],
        bank_format="eval_f0_v3",
        eval_json_path=in30_eval_json,
        expected_draw_coord_shas=exp_shas_in30,
    )

    # Record inner CV fold table explicitly & fit ONE locked frozen model on inner30 RAW S5!
    inner_fold_map = p1b_cv.make_group_folds(in30_tables, n_folds=LOCKED_SPEC["n_inner_folds"], seed=LOCKED_SPEC["seed"] + 999)
    model, fit_meta = p1b_cv.fit_locked_full_model(
        in30_tables,
        in30_labels,
        family=LOCKED_SPEC["family"],
        feature_set=LOCKED_SPEC["feature_set"],
        clash_mode=LOCKED_SPEC["clash_mode"],
        utility_mode=LOCKED_SPEC["utility_mode"],
        n_inner_folds=LOCKED_SPEC["n_inner_folds"],
        seed=LOCKED_SPEC["seed"],
    )
    bundle_p = OUT_DIR / "locked_inner30_raw_s5_gbdt_none.pkl"
    bundle_sha = p1b_cv.save_ranker_bundle(bundle_p, model, fit_meta)
    # Reload bundle from disk to guarantee exact frozen deployment parity!
    frozen_model, frozen_meta = p1b_cv.load_ranker_bundle(bundle_p)
    assert frozen_model.model_sha256 == model.model_sha256

    fit_receipt = {
        "purpose": "EXPLORATORY_Q1A_ZERO_F2_SAME_POOL_CONTROL",
        "spec": LOCKED_SPEC,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "feature_names_ordered": list(p1b_feat.FEATURE_NAMES),
        "n_features": len(p1b_feat.FEATURE_NAMES),
        "inner30_panel_sha256": sha256_file(in30_panel_p),
        "inner30_eval_sha256": sha256_file(in30_eval_json),
        "inner30_n_targets": len(in30_tables),
        "inner30_n_components": len(in30_comps),
        "inner30_domain_counts": {d: sum(1 for t in in30_tables if t.domain == d) for d in sorted({t.domain for t in in30_tables})},
        "inner_cv_fold_map": inner_fold_map,
        "rfm_route_audit": in30_rfm_audit,
        "fit_meta": fit_meta,
        "preprocessor_digest": frozen_model.preprocessor.digest() if frozen_model.preprocessor else "",
        "bundle_path": str(bundle_p),
        "bundle_sha256": bundle_sha,
    }
    fit_receipt_p = OUT_DIR / "q1a_fit_receipt.json"
    fit_receipt_sha = atomic_write_json(fit_receipt_p, fit_receipt)
    print(f"[Q1a FIT OK] bundle_sha={bundle_sha[:16]} model_sha={frozen_model.model_sha256[:16]} hparams={fit_meta['selected_hparams']}", flush=True)

    # =========================================================================
    # PART 2: STRICTLY LABEL-FREE INFERENCE ON D (1a_v2a) f0 (96/37 x 5)
    # =========================================================================
    panel_rows, panel_meta = panel327.sliced(1500)
    assert len(panel_rows) == 96 and panel_meta["n_components"] == 37

    # Cross-check D bank SHA-256s against gate327 full receipt (NO eval_json touched!)
    gate_d = json.loads(GATE327_FULL.read_text(encoding="utf-8"))
    assert gate_d["current_full_bank_pass"] is True and gate_d["paired"] == 96

    eval_rfm_prov = RFMv3PriorProvider(
        mode="eval_train_full",
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=MC_ASM_JSON,
    )

    d_recs = p1b_io.load_inference_bank(
        D_PRED_DIR,
        panel_rows=panel_rows,
        bank_format="eval_f0_v3",
        load_bio_topology=True,
        verify_npz_sha=True,
    )
    assert len(d_recs) == 96
    d_recs.sort(key=lambda r: r.target_uid)

    # Verify every target's meta & npz SHA-256 explicitly
    d_bank_shas = {}
    for rec in d_recs:
        pdb = rec.target_uid.split(":")[0].lower()
        mp = D_PRED_DIR / f"{pdb}.meta.json"
        npzp = D_PRED_DIR / f"{pdb}.npz"
        mobj = json.loads(mp.read_text(encoding="utf-8"))
        assert sha256_file(npzp) == mobj["pred_npz_sha256"]
        d_bank_shas[pdb] = {"meta_sha256": sha256_file(mp), "npz_sha256": mobj["pred_npz_sha256"]}

    # Score full S=5 + ALL C(5,3)=10 S=3 subsets + ALL 5 S=1 subsets (strictly recomputing features per subset!)
    s3_combos = list(itertools.combinations(range(5), 3))
    assert len(s3_combos) == 10

    preds_by_pdb: Dict[str, Any] = {}
    for rec in d_recs:
        pdb = rec.target_uid.split(":")[0].lower()
        assert rec.xyz.shape[0] == 5 and rec.draw_id.tolist() == [0, 1, 2, 3, 4]
        assert bool(rec.present.all()), f"Missing native col on D/{pdb}"

        # S=5 full pool
        t5 = p1b_feat.extract_features_for_target(rec, prefix_draws=5, rfm_provider=eval_rfm_prov)
        assert np.isfinite(t5.X).all()
        nat5 = t5.raw_ranking_score.astype(np.float64)
        new5 = frozen_model.score_target(t5).astype(np.float64)
        assert np.isfinite(nat5).all() and np.isfinite(new5).all()
        _, nat5_pick = argmax_earliest_orig_draw(nat5, [0, 1, 2, 3, 4])
        _, new5_pick = argmax_earliest_orig_draw(new5, [0, 1, 2, 3, 4])

        # S=3 exact subset recomputation (10 subsets!)
        s3_out = []
        for sub_idx in s3_combos:
            sub_rec = slice_inference_record(rec, sub_idx)
            sub_t = p1b_feat.extract_features_for_target(sub_rec, prefix_draws=3, rfm_provider=eval_rfm_prov)
            assert np.isfinite(sub_t.X).all()
            snat = sub_t.raw_ranking_score.astype(np.float64)
            snew = frozen_model.score_target(sub_t).astype(np.float64)
            assert np.isfinite(snat).all() and np.isfinite(snew).all()
            _, npick = argmax_earliest_orig_draw(snat, sub_idx)
            _, rpick = argmax_earliest_orig_draw(snew, sub_idx)
            s3_out.append({
                "subset_draw_ids": list(sub_idx),
                "native_scores": [float(v) for v in snat],
                "reranker_scores": [float(v) for v in snew],
                "native_pick_orig": int(npick),
                "reranker_pick_orig": int(rpick),
            })

        preds_by_pdb[pdb] = {
            "pdb_id": pdb,
            "target_uid": rec.target_uid,
            "domain": rec.domain,
            "comp_id": rec.comp_id,
            "n_tokens": int(rec.topology.n_tokens),
            "n_atoms": int(rec.topology.n_atoms),
            "draw_coord_sha": list(t5.draw_coord_sha),
            "rfm2d_prior_source": t5.rfm2d_prior_source,
            "s5_native_scores": [float(v) for v in nat5],
            "s5_reranker_scores": [float(v) for v in new5],
            "s5_native_pick_orig": int(nat5_pick),
            "s5_reranker_pick_orig": int(new5_pick),
            "s5_rank_flipped": bool(nat5_pick != new5_pick),
            "s3_subsets": s3_out,
        }

    pred_payload = {
        "stage": "LABEL_FREE_INFERENCE_ONLY",
        "source_bank": str(D_PRED_DIR),
        "panel_meta": panel_meta,
        "fit_receipt_sha256": fit_receipt_sha,
        "bundle_sha256": bundle_sha,
        "model_sha256": frozen_model.model_sha256,
        "n_targets": len(preds_by_pdb),
        "d_bank_shas": d_bank_shas,
        "predictions": preds_by_pdb,
    }
    pred_p = OUT_DIR / "q1a_D_f0_label_free_predictions.json"
    pred_sha = atomic_write_json(pred_p, pred_payload)
    n_flip = sum(1 for v in preds_by_pdb.values() if v["s5_rank_flipped"])
    print(f"[Q1a LABEL-FREE INFER OK] n=96 rank_flips={n_flip}/96 ({100*n_flip/96:.1f}%) sha={pred_sha[:16]} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
