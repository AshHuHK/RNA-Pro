#!/usr/bin/env python3
"""End-to-End Unit Test for Task B (`wave2_eval_suite/`):
  1. Verifies real `f0_dev_screen.jsonl` (`99/39`) + `1,692`-PDB template ban lock + exact diagnostic slice counts.
  2. Verifies exact geometry metrics (`C1'` lDDT, RNA TM-score, `Rg` ratio, Clash, Covalent O3'-P) on real Node C `4xw7`.
  3. Synthesizes a complete 4-arm (`RAW` [interface305 format], `1a-Ctrl`, `1a-V2A`, `1a-V2A+RNet2` [eval_f0_v3 format])
     `99`-target / `39`-`comp_id` benchmark + `phase1b_ranking` `ranker_output.jsonl` override:
     - Runs `cli.py` end-to-end (`B=2000` paired cluster bootstrap, deterministic seed);
     - Verifies hard-gate PASS on clean arms and hard-gate FAIL detection when a banned template / NaN / missing PDB is injected;
     - Verifies deterministic bootstrap reproducibility (`max_diff == 0.0` across repeats);
     - Verifies both `wave2_decision_report.json` and `WAVE2_F0_DECISION_REPORT.md` + `SHA256SUMS`.
"""
from __future__ import annotations
import os

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from cli import run_wave2_decision
from contracts_and_gates import (
    HUB_ROOT,
    assert_not_forbidden,
    atomic_write_json,
    audit_arm_hard_gates,
    load_ban_1692,
    load_f0_panel_with_slices,
)
from loaders import load_arm_predictions

NODEC_F0_DIR = HUB_ROOT / "nodeC/l2_s10_f0"


def _make_synthetic_eval_json(
    out_p: Path,
    panel_rows: List[Dict[str, Any]],
    arm_tag: str,
    *,
    rna_shift: float,
    if_shift: float,
    clash_scale: float,
    o3p_scale: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    recs = []
    for r in panel_rows:
        pdb = r["pdb_id"]
        dom = r["domain"]
        base_rna = 0.65 + 0.15 * (hash(pdb) % 100) / 100.0
        base_if = 0.55 + 0.15 * (hash(pdb + "_if") % 100) / 100.0
        samples = []
        for s_i in range(5):
            n_r = float(rng.normal(0.0, 0.025))
            rna = float(np.clip(base_rna + rna_shift + n_r, 0.1, 0.99))
            c1 = float(np.clip(rna + 0.02, 0.1, 0.99))
            tm = float(np.clip(rna - 0.05, 0.1, 0.99))
            ifl = float(np.clip(base_if + if_shift + float(rng.normal(0.0, 0.025)), 0.1, 0.99)) if dom != "RNA" else None
            comp = float(np.clip(0.6 * rna + 0.4 * (ifl if ifl is not None else rna), 0.1, 0.99))
            clash = float(max(0.0, clash_scale * rng.uniform(0.001, 0.012)))
            o3p = float(max(0.0, o3p_scale * rng.uniform(0.0, 0.015)))
            rg_r = float(np.clip(1.0 + rng.normal(0.0, 0.04), 0.7, 1.3))
            rk = float(np.clip(rna + rng.normal(0.0, 0.02), 0.05, 0.99))
            samples.append({
                "ranking_score": rk,
                "rna_lddt": rna,
                "c1_lddt": c1,
                "complex_lddt": comp,
                "iface_lddt": ifl,
                "prot_lddt": 0.85 if dom != "RNA" else None,
                "rna_tm_score": tm,
                "clash_lt2_per_atom": clash,
                "o3p_covalent_bad_frac": o3p,
                "rg_ratio": rg_r,
            })
        recs.append({
            "pdb_id": pdb,
            "domain": dom,
            "comp_id": r["inner_val_v3_comp_id"],
            "protenix_file": (os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3") + "/protenix/__init__.py"),
            "tpl_selected": [{"pdb": "1abc", "release_date": "2020-01-01"}],
            "samples": samples,
        })
    atomic_write_json(out_p, {"tag": arm_tag, "records": recs})


def main() -> None:
    t0 = time.perf_counter()
    ban_set, ban_sha = load_ban_1692()
    panel_rows, panel_meta = load_f0_panel_with_slices()

    # 1. Slice inventory verification on real f0_dev_screen (99/39)
    from bootstrap_and_report import build_all_slices
    slices = build_all_slices(panel_rows)
    slice_counts = {k: {"n_targets": len(v), "n_comps": len({r["inner_val_v3_comp_id"] for r in v})} for k, v in slices.items()}
    assert slice_counts["ALL"]["n_targets"] == 99 and slice_counts["ALL"]["n_comps"] == 39

    # 2. Real Node C 4xw7 interface305 geometry enrichment (C1' lDDT, RNA TM-score, Rg ratio, clash, O3'-P)
    real_4xw7 = load_arm_predictions(NODEC_F0_DIR, panel_rows, prefix_draws=5, compute_coord_metrics=True)
    assert "4xw7" in real_4xw7 and len(real_4xw7["4xw7"]["draws"]) == 5
    d0 = real_4xw7["4xw7"]["draws"][0]
    assert d0["c1_lddt"] is not None and d0["c1_lddt"] > 0.90
    assert d0["rna_tm_score"] is not None and d0["rna_tm_score"] > 0.85
    assert d0["rg_ratio"] is not None and 0.90 <= d0["rg_ratio"] <= 1.10
    assert d0["clash_lt2_per_atom"] is not None and d0["o3p_covalent_bad_frac"] == 0.0

    # 3. Hard-gate negative detection test (banned template, post-cutoff date, forbidden path, missing target, NaN)
    try:
        assert_not_forbidden("/tmp/f1_locked_confirm_eval.json")
        raise AssertionError("Failed to block f1!")
    except ValueError:
        pass
    bad_ban_pdb = sorted(ban_set)[0]
    bad_recs = {
        "4xw7": {
            "pdb_id": "4xw7",
            "split": "f0_dev_screen",
            "protenix_file": "/wrong/path/protenix.py",
            "selected_templates": [{"pdb": bad_ban_pdb, "release_date": "2025-09-01"}],
            "draws": [{"ranking_score": float("nan"), "rna_lddt": 0.5}],
        }
    }
    neg_gate = audit_arm_hard_gates("BAD_ARM", bad_recs, panel_rows, ban_set, ban_sha)
    assert not neg_gate["gate_pass"]
    assert neg_gate["n_template_violations"] == 1
    assert neg_gate["n_date_violations"] == 1
    assert neg_gate["n_protenix_path_violations"] == 1
    assert neg_gate["n_nan_inf_hits"] == 1
    assert neg_gate["denominator_found"] == 1

    # 4. Full 4-arm synthetic f0 (99/39) + Phase 1b ranker_output.jsonl override + B=2000 bootstrap + CLI test!
    with tempfile.TemporaryDirectory(prefix="wave2_eval_test_") as td:
        tmp = Path(td)
        p_raw = tmp / "RAW_eval.json"
        p_ctrl = tmp / "1a_Ctrl_eval.json"
        p_v2a = tmp / "1a_V2A_eval.json"
        p_rnet = tmp / "1a_V2A_RNet2_eval.json"
        _make_synthetic_eval_json(p_raw, panel_rows, "RAW", rna_shift=0.00, if_shift=0.00, clash_scale=1.0, o3p_scale=1.0, seed=101)
        _make_synthetic_eval_json(p_ctrl, panel_rows, "1a-Ctrl", rna_shift=0.02, if_shift=0.01, clash_scale=0.8, o3p_scale=0.7, seed=102)
        _make_synthetic_eval_json(p_v2a, panel_rows, "1a-V2A", rna_shift=0.03, if_shift=0.02, clash_scale=0.25, o3p_scale=0.4, seed=103)
        _make_synthetic_eval_json(p_rnet, panel_rows, "1a-V2A+RNet2", rna_shift=0.055, if_shift=0.03, clash_scale=0.20, o3p_scale=0.35, seed=104)

        # Synthesize a Phase 1b ranker_output.jsonl override for 1a-V2A+RNet2
        rk_p = tmp / "phase1b_rnet2_ranker_output.jsonl"
        rnet_ev = json.loads(p_rnet.read_text())
        rk_lines = []
        for rec in rnet_ev["records"]:
            for s_i, sm in enumerate(rec["samples"]):
                rk_lines.append(json.dumps({
                    "key": {"run_config_sha256": "syn", "split": "f0_dev_screen", "target_uid": rec["pdb_id"], "seed": 0, "draw_id": s_i},
                    "draw_coord_sha256": "0" * 64,
                    "fold": -1,
                    "model_sha256": "a" * 64,
                    "score_full_precision": float(sm["rna_lddt"]),  # oracle-aligned ranker test
                }))
        rk_p.write_text("\n".join(rk_lines) + "\n", encoding="utf-8")

        out1 = tmp / "out1"
        out2 = tmp / "out2"
        arms = [("RAW", p_raw), ("1a-Ctrl", p_ctrl), ("1a-V2A", p_v2a), ("1a-V2A+RNet2", p_rnet)]
        rep1 = run_wave2_decision(arms, out1, ranker_specs=[("1a-V2A+RNet2", rk_p)], bootstrap_B=2000, seed=250630, compute_coord_metrics=False)
        rep2 = run_wave2_decision(arms, out2, ranker_specs=[("1a-V2A+RNet2", rk_p)], bootstrap_B=2000, seed=250630, compute_coord_metrics=False)

        assert rep1["all_gates_pass"] is True
        assert rep1["best_arm_by_top1_rna_lddt"] == "1a-V2A+RNet2"
        # Verify exact bootstrap determinism across two runs
        assert rep1["pairwise_bootstrap_ALL_top1"] == rep2["pairwise_bootstrap_ALL_top1"]
        # Verify ranker override drove Regret to exact 0.0 and pairAcc_301 to 1.0 on 1a-V2A+RNet2
        assert rep1["slices"]["ALL"]["1a-V2A+RNet2"]["top1"]["regret_rna_lddt"] == 0.0
        assert rep1["slices"]["ALL"]["1a-V2A+RNet2"]["top1"]["pairAcc_301_rna_lddt"] == 1.0
        # Verify significant positive LCB95 for 1a-V2A+RNet2 vs RAW
        b_rnet_raw = rep1["pairwise_bootstrap_ALL_top1"]["1a-V2A+RNet2 vs RAW"]["metrics"]["rna_lddt"]
        assert b_rnet_raw["lcb95_pooled"] > 0.03 and b_rnet_raw["p_boot_B_gt_A"] == 1.0

        # Verify CLI invocation + SHA256SUMS + Markdown rendering
        out_cli = tmp / "out_cli"
        subprocess.run(
            [
                sys.executable, str(PKG_DIR / "cli.py"),
                "--arm", f"RAW={p_raw}",
                "--arm", f"1a-Ctrl={p_ctrl}",
                "--arm", f"1a-V2A={p_v2a}",
                "--arm", f"1a-V2A+RNet2={p_rnet}",
                "--ranker", f"1a-V2A+RNet2={rk_p}",
                "--bootstrap_B", "2000",
                "--skip_coord_metrics",
                "--out_dir", str(out_cli),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=out_cli, check=True)
        md_text = (out_cli / "WAVE2_F0_DECISION_REPORT.md").read_text(encoding="utf-8")
        assert "1a-V2A+RNet2 vs RAW" in md_text and "PASS" in md_text

        summary = {
            "overall_status": "ALL_WAVE2_EVAL_SUITE_TESTS_PASSED",
            "panel_meta": panel_meta,
            "ban_1692_sha256": ban_sha,
            "f0_slice_counts": slice_counts,
            "real_nodeC_4xw7_draw0_metrics": {
                "rna_lddt": round(d0["rna_lddt"], 5),
                "c1_lddt": round(d0["c1_lddt"], 5),
                "rna_tm_score": round(d0["rna_tm_score"], 5),
                "rg_ratio": round(d0["rg_ratio"], 5),
                "clash_lt2_per_atom": round(d0["clash_lt2_per_atom"], 6),
                "o3p_covalent_bad_frac": round(d0["o3p_covalent_bad_frac"], 6),
            },
            "negative_hard_gate_detection_verified": True,
            "bootstrap_determinism_verified": True,
            "phase1b_ranker_override_verified": True,
            "synthetic_4arm_bootstrap_1aV2ARNet2_vs_RAW": b_rnet_raw,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        atomic_write_json(PKG_DIR / "unit_test_verification_report.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
