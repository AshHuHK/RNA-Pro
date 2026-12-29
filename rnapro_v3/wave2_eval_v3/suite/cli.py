#!/usr/bin/env python3
"""Hardened One-Command CLI (`wave2_eval_suite_v3`) for Wave-2 Four-Arm `f0 (99/39/495)` Decision Engine."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bootstrap_and_report import (
    _aggregate_arm_slice,
    build_all_slices,
    paired_cluster_bootstrap,
    render_chinese_markdown_report,
    summarize_target_draws,
)
from contracts_and_gates import (
    F0_MANIFEST,
    assert_not_forbidden,
    atomic_write_json,
    atomic_write_text,
    audit_arm_hard_gates,
    audit_cross_arm_consistency,
    load_ban_1692,
    load_f0_panel_with_slices,
    write_sha256sums,
)
from loaders import load_arm_predictions, load_ranker_overrides


def _parse_kv_list(items: List[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected `NAME=PATH`, got `{raw}`")
        k, v = raw.split("=", 1)
        k = k.strip()
        p = Path(v.strip())
        assert_not_forbidden(p, f"arm:{k}")
        out.append((k, p))
    return out


def run_wave2_decision(
    arm_specs: List[Tuple[str, Path]],
    out_dir: Path,
    *,
    ranker_specs: Optional[List[Tuple[str, Path]]] = None,
    panel_path: Path = F0_MANIFEST,
    prefix_draws: int = 5,
    bootstrap_B: int = 2000,
    seed: int = 250630,
    compute_coord_metrics: bool = True,
    allow_diag_step: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    assert_not_forbidden(out_dir, "out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    ban_set, ban_sha = load_ban_1692()
    panel_rows, panel_meta = load_f0_panel_with_slices(panel_path)
    ranker_map = dict(ranker_specs or [])

    arm_order = [k for k, _ in arm_specs]
    hard_gates: Dict[str, Any] = {}
    arm_records_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    arm_summaries: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for arm_name, arm_path in arm_specs:
        ov = load_ranker_overrides(ranker_map.get(arm_name)) if arm_name in ranker_map else None
        recs = load_arm_predictions(
            arm_path,
            panel_rows,
            prefix_draws=prefix_draws,
            ranker_overrides=ov,
            compute_coord_metrics=compute_coord_metrics,
            strict_raw_check=True,
        )
        arm_records_map[arm_name] = recs
        hard_gates[arm_name] = audit_arm_hard_gates(
            arm_name,
            recs,
            panel_rows,
            ban_set,
            ban_sha,
            expected_draws_per_target=prefix_draws,
            require_coord_metrics=compute_coord_metrics,
            allow_diag_step=allow_diag_step,
            verify_banks=True,
        )
        arm_summaries[arm_name] = {
            r["pdb_id"]: summarize_target_draws(recs[r["pdb_id"]]["draws"])
            for r in panel_rows
            if r["pdb_id"] in recs and isinstance(recs[r["pdb_id"]].get("draws"), list) and len(recs[r["pdb_id"]]["draws"]) >= 1
        }

    cross_arm = audit_cross_arm_consistency(arm_records_map, panel_rows)
    all_gates_pass = all(g["gate_pass"] for g in hard_gates.values()) and bool(cross_arm["cross_arm_pass"])

    common_pdbs = set(r["pdb_id"] for r in panel_rows)
    for arm_name in arm_order:
        common_pdbs &= set(arm_summaries[arm_name].keys())
    matched_rows = [r for r in panel_rows if r["pdb_id"] in common_pdbs]
    slices_def = build_all_slices(matched_rows)

    slices_out: Dict[str, Dict[str, Any]] = {}
    for sname, srows in slices_def.items():
        slices_out[sname] = {
            arm_name: _aggregate_arm_slice(srows, arm_summaries[arm_name])
            for arm_name in arm_order
        }

    pair_boot_top1: Dict[str, Any] = {}
    pair_boot_mean: Dict[str, Any] = {}
    pair_boot_by_domain: Dict[str, Dict[str, Any]] = {}
    for i in range(len(arm_order)):
        for j in range(i + 1, len(arm_order)):
            a, b = arm_order[i], arm_order[j]
            pkey = f"{b} vs {a}"
            pair_boot_top1[pkey] = paired_cluster_bootstrap(
                matched_rows, arm_summaries[a], arm_summaries[b], mode="top1", B=bootstrap_B, seed=seed
            )
            pair_boot_mean[pkey] = paired_cluster_bootstrap(
                matched_rows, arm_summaries[a], arm_summaries[b], mode="mean", B=bootstrap_B, seed=seed
            )
            pair_boot_by_domain[pkey] = {
                dom: paired_cluster_bootstrap(
                    slices_def[f"domain:{dom}"],
                    arm_summaries[a],
                    arm_summaries[b],
                    mode="top1",
                    B=bootstrap_B,
                    seed=seed,
                )
                for dom in ("RNA", "RNP", "MIXED")
                if len(slices_def[f"domain:{dom}"]) > 0
            }

    best_arm = max(
        arm_order,
        key=lambda a: (
            slices_out["ALL"][a]["top1"]["rna_lddt"] if slices_out["ALL"][a]["top1"]["rna_lddt"] is not None else -1.0,
            -(slices_out["ALL"][a]["top1"]["clash_gt_0005"] if slices_out["ALL"][a]["top1"]["clash_gt_0005"] is not None else 1.0),
        ),
    )

    report = {
        "suite_version": "wave2_eval_suite_v3.0",
        "status": "PASS_ALL_HARD_GATES" if all_gates_pass else "HARD_GATE_FAILURE",
        "all_gates_pass": all_gates_pass,
        "panel_meta": panel_meta,
        "ban_1692_sha256": ban_sha,
        "prefix_draws": int(prefix_draws),
        "bootstrap_B": int(bootstrap_B),
        "bootstrap_seed": int(seed),
        "arm_order": arm_order,
        "best_arm_by_top1_rna_lddt": best_arm,
        "hard_gates": hard_gates,
        "cross_arm_consistency": cross_arm,
        "slices": slices_out,
        "pairwise_bootstrap_ALL_top1": pair_boot_top1,
        "pairwise_bootstrap_ALL_mean": pair_boot_mean,
        "pairwise_bootstrap_by_domain_top1": pair_boot_by_domain,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    json_p = out_dir / "wave2_decision_report.json"
    md_p = out_dir / "WAVE2_F0_DECISION_REPORT.md"
    atomic_write_json(json_p, report)
    atomic_write_text(md_p, render_chinese_markdown_report(report))
    _, sha_dig = write_sha256sums(out_dir, [json_p.name, md_p.name])
    report["sha256sums_sha256"] = sha_dig
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="Repeatable `NAME=PATH` arm specification.")
    ap.add_argument("--ranker", action="append", default=[], help="Optional `NAME=RANKER_JSONL` override.")
    ap.add_argument("--panel", type=Path, default=F0_MANIFEST)
    ap.add_argument("--prefix_draws", type=int, default=5)
    ap.add_argument("--bootstrap_B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=250630)
    ap.add_argument("--allow_diag_step", action="store_true")
    ap.add_argument("--skip_coord_metrics", action="store_true")
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    rep = run_wave2_decision(
        _parse_kv_list(args.arm),
        args.out_dir,
        ranker_specs=_parse_kv_list(args.ranker) if args.ranker else None,
        panel_path=args.panel,
        prefix_draws=args.prefix_draws,
        bootstrap_B=args.bootstrap_B,
        seed=args.seed,
        compute_coord_metrics=(not args.skip_coord_metrics),
        allow_diag_step=bool(args.allow_diag_step),
    )
    print(
        json.dumps(
            {
                "status": rep["status"],
                "best_arm_by_top1_rna_lddt": rep["best_arm_by_top1_rna_lddt"],
                "all_gates_pass": rep["all_gates_pass"],
                "cross_arm_pass": rep["cross_arm_consistency"]["cross_arm_pass"],
                "sha256sums_sha256": rep["sha256sums_sha256"],
                "elapsed_s": rep["elapsed_s"],
            },
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
