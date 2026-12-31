#!/usr/bin/env python3
"""Read-only supplementary diagnostic across ALL 195 non-NMR full PDBs in Fold 0.

Why this exists:
  In `freeze01/folds.jsonl`, Fold 0 is the single giant homology super-component
  (`block_id == '1a34'`), so official `eval_and_calibrate_rfm_v4.py` (which takes 1
  representative per `block_id`) evaluates only `n_eval_blocks == 1` (`1c0a:1:1`).
  This supplement reuses the exact same model, `ZeroMSAGuardV4`, `assemble_v4`,
  `monitored_metrics`, and 1D golden-section NLL diagnostic over ALL 195 non-NMR
  full Fold-0 PDBs (without modifying `diag_eval_fold0.json` or `T=1.0` OOF priors).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
RFM = ROOT / "work_rfmcofold_250630_20261225"
OUT_ROOT = HUB / "node4090/w9_rfm_v4_fold0_oof_export"

sys.path.insert(0, str(PHASE0))
sys.path.insert(0, str(RFM / "src"))

import data_and_sampler_250630 as ds25  # noqa: E402
from eval_and_calibrate_rfm_v4 import f1_set, greedy_pairs_from_p, sha_file  # noqa: E402
from guard351 import check_source, monitored_metrics  # noqa: E402
from losses_250630 import graph_targets, row_logits  # noqa: E402
from model_250630 import RFMcoFold  # noqa: E402
from train_rfm_v4_nomsa import ZeroMSAGuardV4, assemble_v4  # noqa: E402


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    ckpt = PHASE0 / "rfm_v4_runs/fold0/step14000.pt"
    thermo_fit = PHASE0 / "rfm_v4_runs/fold0/thermo_fit.json"
    full_manifest = PHASE0 / "rfm_v4_manifests_8515/v4_full_train.jsonl"
    folds_jsonl = ROOT / "group_sync_20261218/work_codex2/phase0_348/freeze01/folds.jsonl"
    feat_index = PHASE0 / "rfm_v4_features_delta/feature_index_v4_nomsa.json"
    out_path = OUT_ROOT / "diag_eval_fold0_all195_pdb_supplement.json"

    t0 = time.perf_counter()
    guard = ZeroMSAGuardV4()
    guard.install()

    fold_by_pdb = {
        json.loads(ln)["pdb_id"].lower(): int(json.loads(ln)["fold"])
        for ln in folds_jsonl.open()
        if ln.strip()
    }
    eval_rows = []
    for ln in full_manifest.open():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("source") != "PDB" or r.get("is_nmr") or r.get("is_window"):
            continue
        if fold_by_pdb.get(r["pdb_id"].lower()) == 0:
            eval_rows.append(r)
    eval_rows.sort(key=lambda x: x["id"])

    ckpt_sha = sha_file(ckpt)
    fit = json.loads(thermo_fit.read_text())
    device = torch.device("cuda:0")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    check_source("fold0", ck, fit, feat_index, folds_jsonl, full_manifest=full_manifest)
    model = RFMcoFold(thermo_mode="T3")
    model.load_state_dict(ck["ema"], strict=True)
    model.to(device).eval()
    del ck

    cached_logits: List[Tuple[torch.Tensor, torch.Tensor]] = []
    f1_by_cat: Dict[str, List[float]] = defaultdict(list)
    n_empty = 0
    n_no_edges = 0
    tp = npred = ngold = 0

    with torch.no_grad():
        for r in eval_rows:
            tape = ds25.slot(0, 0, 0, eval_mode=True)
            layout, v, m = assemble_v4(r, feat_index, fit, tape, device, shuffle=False)
            guard.audit_batch(v, m)
            pair, single, _, _ = model(layout, v, m, depth=4)
            y = graph_targets(layout, r).to(device)
            rl = row_logits(pair, single, layout.domain, layout=layout, row=r)
            meas = monitored_metrics(y, rl, layout, r, greedy_pairs_from_p)
            if meas is None:
                n_empty += 1
                continue
            rr, yy, pred_s, gold_edges = meas
            cached_logits.append((rr, yy))
            tp += len(pred_s & gold_edges)
            npred += len(pred_s)
            ngold += len(gold_edges)
            if not pred_s and not gold_edges:
                n_no_edges += 1
                continue
            sc = f1_set(pred_s, gold_edges)
            f1_by_cat["all"].append(sc)
            f1_by_cat[f"domain_{r['domain']}"].append(sc)
            if len(r["chains"]) > 1:
                f1_by_cat["multichain"].append(sc)
            else:
                f1_by_cat["singlechain"].append(sc)
            if r.get("has_pk"):
                f1_by_cat["has_pk"].append(sc)
            if r.get("has_long_range"):
                f1_by_cat["has_long_range"].append(sc)

    def mean_nll(T: float) -> float:
        tot_loss = 0.0
        tot_n = 0
        for rl_c, y_c in cached_logits:
            lsm = torch.log_softmax(rl_c / float(T), dim=-1)
            nll = -lsm[torch.arange(len(y_c)), y_c]
            tot_loss += float(nll.sum().item())
            tot_n += int(len(y_c))
        return tot_loss / max(1, tot_n)

    lo, hi = 1.0, 4.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c1 = hi - gr * (hi - lo)
    c2 = lo + gr * (hi - lo)
    f1_v, f2_v = mean_nll(c1), mean_nll(c2)
    for _ in range(30):
        if f1_v < f2_v:
            hi, c2, f2_v = c2, c1, f1_v
            c1 = hi - gr * (hi - lo)
            f1_v = mean_nll(c1)
        else:
            lo, c1, f1_v = c1, c2, f2_v
            c2 = lo + gr * (hi - lo)
            f2_v = mean_nll(c2)
    t_opt = 0.5 * (lo + hi)
    nll_t1 = mean_nll(1.0)
    nll_opt = mean_nll(t_opt)
    if nll_t1 <= nll_opt:
        t_opt, nll_opt = 1.0, nll_t1

    snap = guard.snapshot()
    assert (
        snap["msa_files_opened"] == 0
        and snap["msa_arrays_loaded"] == 0
        and snap["msa_nonzero_mask_count"] == 0
        and snap["msa_nonzero_value_count"] == 0
    )
    rep = {
        "fold": 0,
        "scope": "supplementary per-PDB diagnostic across ALL non-NMR full Fold-0 PDBs (single supercomponent block_id=1a34); official block-dedup output remains diag_eval_fold0.json",
        "ckpt": str(ckpt.resolve()),
        "model_sha256": ckpt_sha,
        "n_eval_pdbs": len(eval_rows),
        "n_unique_blocks": len({r["block_id"] for r in eval_rows}),
        "block_ids": sorted({r["block_id"] for r in eval_rows}),
        "n_pdbs_retained_nll": len(cached_logits),
        "n_label_rows": sum(len(y_c) for _, y_c in cached_logits),
        "n_unscorable_pdbs": n_empty,
        "n_f1_pred_gold_both_empty": n_no_edges,
        "diag_observed_edge_micro_f1": round(2 * tp / (npred + ngold), 6) if npred + ngold else None,
        "diag_observed_edge_counts": [tp, npred, ngold],
        "temperature_scope": "diagnostic only. No automatic OOF temperature decision. OOF remains strictly T=1.0.",
        "temp_T_hat": round(float(t_opt), 6),
        "nll_T1": round(float(nll_t1), 6),
        "nll_Topt": round(float(nll_opt), 6),
        "f1_mean": {k: round(float(np.mean(v)), 4) for k, v in sorted(f1_by_cat.items())},
        "f1_median": {k: round(float(np.median(v)), 4) for k, v in sorted(f1_by_cat.items())},
        "f1_counts": {k: len(v) for k, v in sorted(f1_by_cat.items())},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "nomsa_telemetry": snap,
    }
    out_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
