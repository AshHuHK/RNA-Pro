#!/usr/bin/env python3
"""Evaluate RFMcoFold-v4 2D predictions and estimate diagnostic T_hat[k].

Evaluates fold_k EMA checkpoint strictly on its held-out PDBs (`fold == k` in `folds.jsonl`,
extracted from `v4_full_train.jsonl` with `view_type == 'pdb_full'`).
Reports:
  - Block-averaged & micro cWW F1 (all / pure / RNP / multi-chain / long-range / PK)
  - Held-out NLL at T=1.0 vs optimal scalar T_hat[k] >= 1.0 (1D golden-section search)
  - Zero-MSA guard telemetry (hard-asserts 0/0/0/0)
Known-row micro NLL and joint-known-edge F1 diagnostics only.
Both-empty graphs are omitted from macro F1 and counted separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
RFM = ROOT / "work_rfmcofold_250630_20261225"

sys.path.insert(0, str(PHASE0))
sys.path.insert(0, str(RFM / "src"))

import data_and_sampler_250630 as ds25  # noqa: E402
from losses_250630 import graph_targets, row_logits  # noqa: E402
from model_250630 import RFMcoFold  # noqa: E402
from train_rfm_v4_nomsa import ZeroMSAGuardV4, assemble_v4  # noqa: E402


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def greedy_pairs_from_p(p: np.ndarray, valid_dom: np.ndarray, thr: float = 0.5) -> set:
    n = p.shape[0]
    cands = []
    iu, ju = np.where(np.triu(valid_dom & (p >= thr), k=1))
    for i, j in zip(iu.tolist(), ju.tolist()):
        cands.append((float(p[i, j]), i, j))
    cands.sort(reverse=True)
    used = set()
    out = set()
    for _, i, j in cands:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        out.add((i, j))
    return out


def f1_set(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    return 2.0 * tp / float(len(pred) + len(gold))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--thermo-fit", type=Path, required=True)
    ap.add_argument("--full-manifest", type=Path, default=PHASE0 / "rfm_v4_manifests_8515/v4_full_train.jsonl")
    ap.add_argument("--folds-jsonl", type=Path, required=True)
    ap.add_argument("--feat-index", type=Path, default=PHASE0 / "rfm_v4_features_delta/feature_index_v4_nomsa.json")
    ap.add_argument("--max-eval", type=int, default=400, help="Deterministic subsample of held-out PDBs for fast calibration (0=all)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0 = time.perf_counter()
    guard = ZeroMSAGuardV4()
    guard.install()

    fold_by_pdb = {}
    for ln in args.folds_jsonl.open():
        if not ln.strip():
            continue
        o = json.loads(ln)
        fold_by_pdb[o["pdb_id"].lower()] = int(o["fold"])

    # Select held-out non-NMR full PDB rows (1 per block_id for clean block-balanced calibration!)
    by_block: Dict[str, List[dict]] = defaultdict(list)
    for ln in args.full_manifest.open():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("source") != "PDB" or r.get("is_nmr") or r.get("is_window"):
            continue
        if fold_by_pdb.get(r["pdb_id"].lower()) != args.fold:
            continue
        by_block[r["block_id"]].append(r)

    eval_rows: List[dict] = []
    for blk in sorted(by_block.keys()):
        cands = sorted(by_block[blk], key=lambda x: x["id"])
        eval_rows.append(cands[0])
    if args.max_eval > 0 and len(eval_rows) > args.max_eval:
        # Deterministic hash-sorted subset spanning pure/RNP/multichain
        eval_rows.sort(key=lambda x: hashlib.sha256(f"cal_f{args.fold}|{x['id']}".encode()).hexdigest())
        eval_rows = eval_rows[: args.max_eval]

    ckpt_sha = sha_file(args.ckpt)
    fit = json.loads(args.thermo_fit.read_text())
    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    from guard351 import check_source, monitored_metrics
    check_source(f"fold{args.fold}", ck, fit, args.feat_index, args.folds_jsonl,
                 full_manifest=args.full_manifest)
    model = RFMcoFold(thermo_mode="T3")
    model.load_state_dict(ck["ema"], strict=True)
    model.to(device).eval()
    del ck

    cached_logits: List[Tuple[torch.Tensor, torch.Tensor]] = []
    f1_by_cat: Dict[str, List[float]] = defaultdict(list)

    n_empty = 0
    n_no_edges = 0
    tp, npred, ngold = 0, 0, 0
    with torch.no_grad():
        for idx, r in enumerate(eval_rows, 1):
            tape = ds25.slot(0, 0, 0, eval_mode=True)
            layout, v, m = assemble_v4(r, args.feat_index, fit, tape, device, shuffle=False)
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

    if not cached_logits:
        raise ValueError("No usable calibration targets")
    def mean_nll(T: float) -> float:
        tot_loss = 0.0
        tot_n = 0
        for rl_c, y_c in cached_logits:
            lsm = torch.log_softmax(rl_c / float(T), dim=-1)
            nll = -lsm[torch.arange(len(y_c)), y_c]
            tot_loss += float(nll.sum().item())
            tot_n += int(len(y_c))
        return tot_loss / max(1, tot_n)

    # 1D Golden-Section Search on T in [1.0, 4.0]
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
    assert snap["msa_files_opened"] == 0 and snap["msa_arrays_loaded"] == 0 and snap["msa_nonzero_mask_count"] == 0 and snap["msa_nonzero_value_count"] == 0
    rep = {
        "fold": args.fold,
        "ckpt": str(args.ckpt.resolve()),
        "model_sha256": ckpt_sha,
        "n_eval_blocks": len(eval_rows),
        "n_eligible_blocks": len(by_block),
        "n_blocks_retained_nll": len(cached_logits),
        "n_label_rows": sum(len(y_c) for _, y_c in cached_logits),
        "n_unscorable_blocks": n_empty,
        "n_f1_pred_gold_both_empty": n_no_edges,
        "diag_observed_edge_micro_f1": 2*tp/(npred+ngold) if npred+ngold else None,
        "diag_observed_edge_counts": [tp, npred, ngold],
        "temperature_scope": "diagnostic only. No automatic OOF temperature decision.",
        "temp_T_hat": round(float(t_opt), 6),
        "nll_T1": round(float(nll_t1), 6),
        "nll_Topt": round(float(nll_opt), 6),
        "f1_mean": {k: round(float(np.mean(v)), 4) for k, v in sorted(f1_by_cat.items())},
        "f1_counts": {k: len(v) for k, v in sorted(f1_by_cat.items())},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "nomsa_telemetry": snap,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
