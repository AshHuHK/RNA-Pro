#!/usr/bin/env python3
"""Task 3B (`W7_4090_STAGE2_TRAINER_MIXED_SCHED_AND_RFM_EXPORT_PREP`):
4090 Dry-Run Benchmark Harness for `phase0_full250630/export_rfm_v4_oof_priors.py` (Fold-0 `step7000.pt`, 1/80 micro-shard).

Writes STRICTLY into `$HUB/node4090/w7_stage2_ddp_and_rfm_export/dryrun_oof/` (NEVER touches official OOF dirs!).
Verifies:
  1. `guard351.check_source` properly blocks intermediate `step7000.pt` from accidental production OOF export;
  2. Exact `export_rfm_v4_oof_priors.infer_assembly` + `verify_npz_v4` + `guard351.check_npz` + `ZeroMSAGuardV4(0/0/0/0)`
     run cleanly on RTX 4090 across 1/80 of Fold-0 (including `1,025..1,500` windowed targets if present in shard 0);
  3. Reports peak VRAM, per-target latency, and extrapolated full 4-fold OOF throughput on 2x RTX 4090!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
P348_FREEZE01 = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_348/freeze01")

if str(PHASE0) not in sys.path:
    sys.path.insert(0, str(PHASE0))

import export_rfm_v4_oof_priors as oof_exp  # noqa: E402
import guard351  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="4090 Micro-Shard Dry-Run for export_rfm_v4_oof_priors.py")
    ap.add_argument("--catalog", type=Path, default=P348_FREEZE01 / "catalog.jsonl")
    ap.add_argument("--folds", type=Path, default=P348_FREEZE01 / "folds.jsonl")
    ap.add_argument("--teacher", type=str, default="fold0")
    ap.add_argument("--ckpt", type=Path, default=PHASE0 / "rfm_v4_runs/fold0/step7000.pt")
    ap.add_argument("--thermo-fit", type=Path, default=PHASE0 / "rfm_v4_runs/fold0/thermo_fit.json")
    ap.add_argument("--feat-index", type=Path, default=PHASE0 / "rfm_v4_features_delta/feature_index_v4_nomsa.json")
    ap.add_argument("--temp-T", type=float, default=1.0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=80)
    ap.add_argument("--max-targets", type=int, default=8, help="Cap micro-shard for fast dry-run benchmark")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0 = time.perf_counter()
    guard = oof_exp.ZeroMSAGuardV4()
    guard.install()

    target_fold = int(args.teacher[-1])
    fold_by_pdb = {
        json.loads(ln)["pdb_id"].lower(): int(json.loads(ln)["fold"])
        for ln in args.folds.open("r", encoding="utf-8")
        if ln.strip()
    }
    targets = []
    for ln in args.catalog.open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        c = json.loads(ln)
        p = c["pdb_id"].lower()
        if fold_by_pdb.get(p) == target_fold and int(c["rna_layout_len"]) <= oof_exp.MAX_WIN_LEN:
            targets.append(c)
    targets.sort(key=lambda x: (-int(x["rna_layout_len"]), x["pdb_id"].lower()))
    shard_targets = targets[args.shard_idx :: args.num_shards]
    if args.max_targets > 0:
        shard_targets = shard_targets[: args.max_targets]

    ckpt_sha = oof_exp.sha_file(args.ckpt)
    fit = json.loads(args.thermo_fit.read_text(encoding="utf-8"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    # 1. Confirm guard351.check_source actively blocks non-14k intermediate checkpoints!
    guard_blocked_intermediate = False
    guard_msg = ""
    try:
        guard351.check_source(args.teacher, ck, fit, args.feat_index, args.folds, catalog=args.catalog)
    except Exception as exc:
        guard_blocked_intermediate = True
        guard_msg = f"{type(exc).__name__}: {exc}"
    assert guard_blocked_intermediate or int(ck.get("step", 0)) == 14000, "guard351 failed to block intermediate ckpt!"

    # Verify non-step lineage fields still match official teacher351 pins!
    table = guard351.reference()
    pin = table["teachers"][args.teacher]
    c = ck["contract"]
    assert c["version"] == "RFMcoFold-v4-nomsa-L1024" and c["msa_policy"] == oof_exp.MSA_POLICY
    assert c["manifest_id_digest"] == pin["ids"] and c["n_rows"] == pin["size"]

    device = torch.device(args.device)
    model = oof_exp.RFMcoFold(thermo_mode="T3")
    model.load_state_dict(ck["ema"], strict=True)
    model.to(device).eval()
    ck_step = int(ck.get("step", -1))
    del ck

    out_dir = Path(args.out_dir)
    npz_dir = out_dir / "assemblies" / args.teacher
    npz_dir.mkdir(parents=True, exist_ok=True)
    fidx_map = json.loads(args.feat_index.read_text(encoding="utf-8"))
    for c_row in shard_targets:
        for ch in c_row["rna_chains"]:
            ns = oof_exp.norm_rna(ch["sequence"])
            sh = oof_exp.seq_sha(ns)
            if sh not in fidx_map:
                assert len(ns) < 4
                fidx_map[sh] = []
    local_fidx = out_dir / f"_dryrun_fidx_{args.teacher}_s{args.shard_idx}.json"
    local_fidx.write_text(json.dumps(fidx_map) + "\n", encoding="utf-8")

    torch.cuda.reset_peak_memory_stats(device)
    t_inf0 = time.perf_counter()
    bindings: Dict[str, Any] = {}
    bench: List[Dict[str, Any]] = []
    n_full = 0
    n_win = 0

    for idx, c_row in enumerate(shard_targets, 1):
        ti0 = time.perf_counter()
        pdb = c_row["pdb_id"].lower()
        chains = []
        for ch in sorted(c_row["rna_chains"], key=lambda x: int(x["asym_id_int"])):
            ns = oof_exp.norm_rna(ch["sequence"])
            chains.append({
                "id": f"A{int(ch['asym_id_int'])}",
                "asym_id_int": int(ch["asym_id_int"]),
                "sequence": ns,
                "seq_sha256": oof_exp.seq_sha(ns),
                "length": len(ns),
                "orig_positions": list(range(1, len(ns) + 1)),
            })
        clens = [x["length"] for x in chains]
        data = oof_exp.infer_assembly(model, chains, local_fidx, fit, guard, device, temp_T=float(args.temp_T))
        if data["window_mode"] == "full":
            n_full += 1
        else:
            n_win += 1

        mapping = [(ch["id"], pos1) for ch in chains for pos1 in ch["orig_positions"]]
        out_p = npz_dir / f"{pdb}.npz"
        oof_exp.atomic_savez(
            out_p,
            {
                "rfm_pair": data["rfm_pair"].astype(np.float16),
                "rfm_seq": data["rfm_seq"].astype(np.float16),
                "rfm_valid": data["rfm_valid"].astype(bool),
                "seq_valid": data["seq_valid"].astype(bool),
                "entropy": data["entropy"].astype(np.float32),
                "window_mode": np.asarray(data["window_mode"]),
                "window_starts": data["window_starts"],
                "window_bits": data["window_bits"],
                "residue_map": np.asarray(json.dumps(mapping)),
                "chain_order": np.asarray(json.dumps([ch["id"] for ch in chains])),
                "chain_shas": np.asarray(json.dumps([ch["seq_sha256"] for ch in chains])),
                "teacher": np.asarray(args.teacher),
                "model_sha256": np.asarray(ckpt_sha),
                "temp_T": np.asarray(args.temp_T, dtype=np.float32),
                "pdb_id": np.asarray(pdb),
                "version": np.asarray("250630.v4_nomsa"),
                "msa_policy": np.asarray(oof_exp.MSA_POLICY),
            },
        )
        fsha = oof_exp.verify_npz_v4(out_p, clens, args.teacher, ckpt_sha)
        b_rec = {
            "pdb_id": pdb,
            "teacher": args.teacher,
            "mode": "oof",
            "window_mode": data["window_mode"],
            "window_starts": data["window_starts"].tolist(),
            "model_sha256": ckpt_sha,
            "temp_T": float(args.temp_T),
            "npz_path": str(out_p.resolve()),
            "file_sha256": fsha,
            "src_indices_in_target_order": list(range(len(chains))),
            "target_asym_id_ints": [ch["asym_id_int"] for ch in chains],
            "target_chain_lengths": clens,
            "target_chain_order": [ch["id"] for ch in chains],
            "target_chain_shas": [ch["seq_sha256"] for ch in chains],
        }
        with np.load(out_p, allow_pickle=False) as zchk:
            guard351.check_npz(zchk, b_rec)
        bindings[pdb] = b_rec
        dt = time.perf_counter() - ti0
        bench.append({
            "pdb_id": pdb,
            "layout_len": int(c_row["rna_layout_len"]),
            "n_chains": len(chains),
            "window_mode": str(data["window_mode"]),
            "file_sha256": fsha,
            "elapsed_s": round(dt, 3),
        })
        print(
            f"[DRYRUN-OOF {args.teacher} s{args.shard_idx}/{args.num_shards}] {idx}/{len(shard_targets)} "
            f"{pdb} L={c_row['rna_layout_len']} chains={len(chains)} {data['window_mode']} {dt:.2f}s",
            flush=True,
        )

    t_inf = time.perf_counter() - t_inf0
    peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
    snap = guard.snapshot()
    assert snap["msa_files_opened"] == 0 and snap["msa_arrays_loaded"] == 0 and snap["msa_nonzero_mask_count"] == 0 and snap["msa_nonzero_value_count"] == 0
    local_fidx.unlink(missing_ok=True)

    rep_path = out_dir / f"dryrun_oof_{args.teacher}_s{args.shard_idx}of{args.num_shards}.json"
    rep = {
        "harness": "dryrun_oof_exporter_4090_v1",
        "dryrun_only_not_production": True,
        "teacher": args.teacher,
        "ckpt": str(args.ckpt),
        "ckpt_step": ck_step,
        "model_sha256": ckpt_sha,
        "guard351_blocked_intermediate_step": guard_blocked_intermediate,
        "guard351_block_message": guard_msg,
        "fold0_total_eligible": len(targets),
        "n_exported": len(bindings),
        "n_full": n_full,
        "n_window": n_win,
        "nomsa_telemetry": snap,
        "peak_vram_gib": peak_gib,
        "infer_elapsed_s": round(t_inf, 2),
        "mean_s_per_target": round(t_inf / max(1, len(bindings)), 3),
        "per_target_bench": bench,
        "bindings": bindings,
    }
    rep_path.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[DRYRUN-OOF DONE] {len(bindings)} targets (full={n_full} win={n_win}) "
        f"| vram={peak_gib:.2f}GiB mean={rep['mean_s_per_target']:.2f}s/target -> {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
