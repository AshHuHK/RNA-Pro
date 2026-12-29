#!/usr/bin/env python3
"""One-Command CLI for Phase 1b Pairwise Ranking Head (`extract-features` | `fit-cv` | `score`).

Usage examples:
  1. Fit 5-fold out-of-component nested CV on `f2_rank_fit` S5 bank and freeze best ranker:
     python3 cli.py fit-cv \\
       --bank_dir /path/to/l2_s10_f2 \\
       --split f2_rank_fit \\
       --prefix_draws 5 \\
       --out_dir /path/to/phase1b_fit_f2_s5

  2. Score frozen `f0_dev_screen` bank with the locked `f2` ranker (and optionally evaluate):
     python3 cli.py score \\
       --bank_dir /path/to/l2_s10_f0 \\
       --split f0_dev_screen \\
       --prefix_draws 5 \\
       --model_bundle /path/to/phase1b_fit_f2_s5/locked_best_ranker.pkl \\
       --out_dir /path/to/phase1b_score_f0_s5 \\
       --evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from contracts import (
    DEFAULT_NODEA_ASM_JSON,
    DEFAULT_OOF_MANIFEST,
    DEFAULT_ROUTES_TSV,
    FIXED_PREFIXES,
    assert_allowed_split,
    assert_not_forbidden_path,
    atomic_write_json,
    load_verified_panel_manifest,
    write_sha256sums,
)
from features import (
    FEATURE_NAMES,
    FEATURE_SETS,
    TargetFeatureTable,
    build_rfm_v3_provider,
    extract_features_for_target,
)
from io_adapters import load_inference_bank, load_isolated_labels
from nested_cv import (
    evaluate_predictions,
    fit_locked_full_model,
    load_ranker_bundle,
    run_nested_cv_clash_sweep,
    run_nested_cv_for_spec,
    save_ranker_bundle,
    score_bank_with_locked_model,
    write_ranker_output_jsonl,
)


def _save_feature_cache(out_path: Path, tables: List[TargetFeatureTable]) -> str:
    payload: Dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "n_targets": len(tables),
        "targets": [],
    }
    for t in tables:
        payload["targets"].append({
            "target_uid": t.target_uid,
            "split": t.split,
            "domain": t.domain,
            "comp_id": t.comp_id,
            "prefix_draws": int(t.prefix_draws),
            "draw_ids": t.draw_ids.tolist(),
            "draw_coord_sha": list(t.draw_coord_sha),
            "key_without_draw": t.key_without_draw,
            "X": t.X.tolist(),
            "X_present": t.X_present.astype(int).tolist(),
            "raw_ranking_score": t.raw_ranking_score.tolist(),
            "raw_clash_lt2": t.raw_clash_lt2.tolist(),
            "raw_o3p_bad_frac": [None if not np.isfinite(x) else float(x) for x in t.raw_o3p_bad_frac],
            "rfm2d_prior_source": t.rfm2d_prior_source,
        })
    return atomic_write_json(out_path, payload, indent=2)


def _load_feature_cache(path: Path) -> List[TargetFeatureTable]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    assert tuple(d["feature_names"]) == FEATURE_NAMES, "Feature schema mismatch in cache!"
    out: List[TargetFeatureTable] = []
    for r in d["targets"]:
        out.append(
            TargetFeatureTable(
                target_uid=str(r["target_uid"]),
                split=str(r["split"]),
                domain=str(r["domain"]),
                comp_id=str(r["comp_id"]),
                prefix_draws=int(r["prefix_draws"]),
                draw_ids=np.asarray(r["draw_ids"], dtype=np.int64),
                draw_coord_sha=list(r["draw_coord_sha"]),
                key_without_draw=dict(r["key_without_draw"]),
                X=np.asarray(r["X"], dtype=np.float64),
                X_present=np.asarray(r["X_present"], dtype=bool),
                raw_ranking_score=np.asarray(r["raw_ranking_score"], dtype=np.float64),
                raw_clash_lt2=np.asarray(r["raw_clash_lt2"], dtype=np.float64),
                raw_o3p_bad_frac=np.asarray(
                    [np.nan if v is None else float(v) for v in r["raw_o3p_bad_frac"]], dtype=np.float64
                ),
                rfm2d_prior_source=str(r["rfm2d_prior_source"]),
            )
        )
    return out


def _extract_tables(args: argparse.Namespace) -> List[TargetFeatureTable]:
    if getattr(args, "feature_cache", None) is not None and Path(args.feature_cache).is_file():
        return _load_feature_cache(Path(args.feature_cache))

    spec = assert_allowed_split(args.split)
    panel_rows, _ = load_verified_panel_manifest(
        args.split,
        manifest_path=args.panel_manifest,
        verify_sha=(not args.skip_manifest_sha),
    )
    recs = load_inference_bank(
        Path(args.bank_dir),
        panel_rows=panel_rows,
        bank_format=args.bank_format,
        load_bio_topology=(not args.no_bio_topology),
        verify_npz_sha=(not args.skip_npz_sha),
    )
    rfm_provider = (
        None
        if args.disable_rfm2d
        else build_rfm_v3_provider(
            oof_manifest_json=Path(args.rfm_v3_manifest),
            routes_tsv=Path(args.routes_tsv),
            verified_asm_json=Path(args.rfm_v3_asm_json) if args.rfm_v3_asm_json else None,
        )
    )
    tables = [
        extract_features_for_target(r, prefix_draws=int(args.prefix_draws), rfm_provider=rfm_provider)
        for r in recs
    ]
    tables.sort(key=lambda t: t.target_uid)
    return tables


def cmd_extract_features(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = _extract_tables(args)
    fc_p = out_dir / f"features_{args.split}_S{args.prefix_draws}.json"
    fc_sha = _save_feature_cache(fc_p, tables)
    rfm_cov = sum(1 for t in tables if t.rfm2d_prior_source not in ("bypass", "provider_disabled", "multichain_no_split_bypass"))
    summary = {
        "split": args.split,
        "prefix_draws": int(args.prefix_draws),
        "n_targets": len(tables),
        "n_components": len({t.comp_id for t in tables}),
        "n_features": len(FEATURE_NAMES),
        "rfm2d_covered_targets": rfm_cov,
        "feature_cache": fc_p.name,
        "feature_cache_sha256": fc_sha,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_dir / "extract_summary.json", summary)
    write_sha256sums(out_dir, [fc_p.name, "extract_summary.json"])
    print(json.dumps(summary, indent=2), flush=True)


def cmd_fit_cv(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    spec = assert_allowed_split(args.split)
    hide_gt_stdout = (not spec["allow_stdout_gt"]) and (not args.unsafe_allow_f2_stdout)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = _extract_tables(args)
    fc_p = out_dir / f"features_{args.split}_S{args.prefix_draws}.json"
    _save_feature_cache(fc_p, tables)

    exp_shas = {t.target_uid: t.draw_coord_sha for t in tables}
    labels = load_isolated_labels(
        Path(args.bank_dir),
        [t.target_uid for t in tables],
        bank_format=args.bank_format,
        eval_json_path=Path(args.eval_json) if args.eval_json else None,
        expected_draw_coord_shas=exp_shas,
    )

    families = [x.strip() for x in args.families.split(",") if x.strip()]
    clash_modes = [x.strip() for x in args.clash_modes.split(",") if x.strip()]
    feature_sets = [x.strip() for x in args.feature_sets.split(",") if x.strip()]

    results: List[Dict[str, Any]] = []
    best_res: Optional[Dict[str, Any]] = None
    best_obj = (-1e18, -1e18, -1e18)

    for fs in feature_sets:
        for fam in families:
            c_list = ["none"] if (fam == "native_baseline" and "none" not in clash_modes) else clash_modes
            # For native_baseline, run only once on first feature_set
            if fam == "native_baseline" and fs != feature_sets[0]:
                continue
            sweep = run_nested_cv_clash_sweep(
                tables,
                labels,
                family=fam,
                feature_set=fs,
                clash_modes=c_list,
                utility_mode=args.utility_mode,
                n_outer_folds=int(args.n_outer_folds),
                n_inner_folds=int(args.n_inner_folds),
                seed=int(args.seed),
            )
            for cm in c_list:
                res = sweep[cm]
                row_summary = {
                    "spec": res["spec"],
                    "oof_eval": res["oof_eval"],
                    "selection_objective": res["selection_objective"],
                    "fold_receipts": res["fold_receipts"],
                }
                results.append(row_summary)
                obj = tuple(res["selection_objective"])
                if obj > best_obj:
                    best_obj = obj
                    best_res = res

    assert best_res is not None
    oof_jsonl = out_dir / "best_oof_ranker_output.jsonl"
    oof_sha = write_ranker_output_jsonl(oof_jsonl, best_res["oof_ranker_rows"])

    # Fit final locked full model on all targets in this fit split using winning (family, feature_set, clash_mode)
    bs = best_res["spec"]
    locked_model, locked_meta = fit_locked_full_model(
        tables,
        labels,
        family=bs["family"],
        feature_set=bs["feature_set"],
        clash_mode=bs["clash_mode"],
        utility_mode=bs["utility_mode"],
        n_inner_folds=int(args.n_outer_folds),
        seed=int(args.seed),
    )
    bundle_p = out_dir / "locked_best_ranker.pkl"
    bundle_sha = save_ranker_bundle(bundle_p, locked_model, locked_meta)

    report = {
        "split": args.split,
        "prefix_draws": int(args.prefix_draws),
        "n_targets": len(tables),
        "n_components": len({t.comp_id for t in tables}),
        "utility_mode": args.utility_mode,
        "best_spec": bs,
        "locked_model_meta": locked_meta,
        "locked_model_bundle_sha256": bundle_sha,
        "best_oof_ranker_output_sha256": oof_sha,
        "all_cv_results": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_dir / "nested_cv_report.json", report)
    _, sums_sha = write_sha256sums(
        out_dir,
        [fc_p.name, oof_jsonl.name, bundle_p.name, "nested_cv_report.json"],
    )

    if hide_gt_stdout:
        # STRICT f2 STDOUT SECRECY (PLAN_AND_PROTOCOL.md & interface305.json)
        print(
            json.dumps(
                {
                    "status": "FIT_CV_COMPLETE_F2_LABELS_REDACTED_FROM_STDOUT",
                    "split": args.split,
                    "prefix_draws": int(args.prefix_draws),
                    "n_targets": len(tables),
                    "n_components": len({t.comp_id for t in tables}),
                    "best_spec": bs,
                    "locked_model_sha256": locked_meta["model_sha256"],
                    "locked_bundle_sha256": bundle_sha,
                    "sha256sums_sha256": sums_sha,
                    "elapsed_s": report["elapsed_s"],
                },
                indent=2,
            ),
            flush=True,
        )
    else:
        print(
            json.dumps(
                {
                    "status": "FIT_CV_COMPLETE",
                    "best_spec": bs,
                    "best_oof_ALL": best_res["oof_eval"]["ALL"],
                    "locked_model_sha256": locked_meta["model_sha256"],
                    "sha256sums_sha256": sums_sha,
                },
                indent=2,
            ),
            flush=True,
        )


def cmd_score(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    spec = assert_allowed_split(args.split)
    hide_gt_stdout = (not spec["allow_stdout_gt"]) and (not args.unsafe_allow_f2_stdout)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_ranker_bundle(Path(args.model_bundle))
    tables = _extract_tables(args)
    scores_by_uid, out_rows = score_bank_with_locked_model(model, tables, fold_label=-1)
    out_jsonl = out_dir / f"ranker_output_{args.split}_S{args.prefix_draws}.jsonl"
    out_sha = write_ranker_output_jsonl(out_jsonl, out_rows)
    rel_files = [out_jsonl.name]

    eval_payload: Optional[Dict[str, Any]] = None
    if args.evaluate:
        exp_shas = {t.target_uid: t.draw_coord_sha for t in tables}
        labels = load_isolated_labels(
            Path(args.bank_dir),
            [t.target_uid for t in tables],
            bank_format=args.bank_format,
            eval_json_path=Path(args.eval_json) if args.eval_json else None,
            expected_draw_coord_shas=exp_shas,
        )
        eval_payload = evaluate_predictions(tables, scores_by_uid, labels, utility_mode=meta.get("utility_mode", "domain_primary"))
        atomic_write_json(out_dir / f"score_eval_{args.split}_S{args.prefix_draws}.json", eval_payload)
        rel_files.append(f"score_eval_{args.split}_S{args.prefix_draws}.json")

    summary = {
        "split": args.split,
        "prefix_draws": int(args.prefix_draws),
        "n_targets": len(tables),
        "model_sha256": model.model_sha256,
        "ranker_output_jsonl": out_jsonl.name,
        "ranker_output_sha256": out_sha,
        "evaluated": bool(args.evaluate),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_dir / "score_summary.json", summary)
    rel_files.append("score_summary.json")
    _, sums_sha = write_sha256sums(out_dir, rel_files)

    if eval_payload is not None and not hide_gt_stdout:
        summary["eval_ALL"] = eval_payload["ALL"]
    summary["sha256sums_sha256"] = sums_sha
    print(json.dumps(summary, indent=2), flush=True)


def _add_common_io_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bank_dir", type=Path, required=True)
    p.add_argument("--split", type=str, required=True, choices=["f0", "f2", "f0_dev_screen", "f2_rank_fit"])
    p.add_argument("--prefix_draws", type=int, default=5, choices=list(FIXED_PREFIXES))
    p.add_argument("--bank_format", type=str, default="auto", choices=["auto", "interface305", "eval_f0_v3"])
    p.add_argument("--panel_manifest", type=Path, default=None)
    p.add_argument("--feature_cache", type=Path, default=None)
    p.add_argument("--rfm_v3_manifest", type=Path, default=DEFAULT_OOF_MANIFEST)
    p.add_argument("--routes_tsv", type=Path, default=DEFAULT_ROUTES_TSV)
    p.add_argument("--rfm_v3_asm_json", type=Path, default=DEFAULT_NODEA_ASM_JSON)
    p.add_argument("--disable_rfm2d", action="store_true")
    p.add_argument("--no_bio_topology", action="store_true")
    p.add_argument("--skip_manifest_sha", action="store_true")
    p.add_argument("--skip_npz_sha", action="store_true")
    p.add_argument("--out_dir", type=Path, required=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-features", help="Extract inference-only 4-family feature cache.")
    _add_common_io_args(p_ext)

    p_fit = sub.add_parser("fit-cv", help="Run strict out-of-component 5-fold nested CV and lock best ranker.")
    _add_common_io_args(p_fit)
    p_fit.add_argument("--eval_json", type=Path, default=None)
    p_fit.add_argument("--families", type=str, default="native_baseline,linear_bt,mlp_ranknet,gbdt_pairwise")
    p_fit.add_argument("--clash_modes", type=str, default="none,soft_linear,soft_step,hard_lexicographic")
    p_fit.add_argument("--feature_sets", type=str, default="native_only,native_geom,native_geom_cons,all_4_families")
    p_fit.add_argument("--utility_mode", type=str, default="domain_primary", choices=["domain_primary", "rna_only", "complex_avg"])
    p_fit.add_argument("--n_outer_folds", type=int, default=5)
    p_fit.add_argument("--n_inner_folds", type=int, default=4)
    p_fit.add_argument("--seed", type=int, default=250630)
    p_fit.add_argument("--unsafe_allow_f2_stdout", action="store_true")

    p_sc = sub.add_parser("score", help="Score a target bank with a locked Phase 1b model bundle.")
    _add_common_io_args(p_sc)
    p_sc.add_argument("--model_bundle", type=Path, required=True)
    p_sc.add_argument("--evaluate", action="store_true")
    p_sc.add_argument("--eval_json", type=Path, default=None)
    p_sc.add_argument("--unsafe_allow_f2_stdout", action="store_true")

    args = ap.parse_args()
    assert_not_forbidden_path(args.out_dir, context="out_dir")
    if args.cmd == "extract-features":
        cmd_extract_features(args)
    elif args.cmd == "fit-cv":
        cmd_fit_cv(args)
    elif args.cmd == "score":
        cmd_score(args)


if __name__ == "__main__":
    main()
