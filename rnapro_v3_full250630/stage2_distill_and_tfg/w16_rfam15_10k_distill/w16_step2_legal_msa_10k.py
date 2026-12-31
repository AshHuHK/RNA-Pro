#!/usr/bin/env python3
"""W16 Step 2: Legal <=2025-06-30 Deep RNA MSA Enrichment for all 10,000 Rfam 15.0 Distillation Targets.

Layers (ALL strictly <= 2025-06-30):
  1. `rfam15_seed` (Rfam 15.0 `Rfam.seed.gz`, 2024-09-17, b06ac74d...): already generated for all 10,000 in Step 1.
  2. `rfam_14_9_nhmmer` (AF3/Protenix `rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta`, Nov 2022, 55ef7180...):
     official Protenix `Nhmmer` (`HMMER 3.4`, `-E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>`, `max_sequences=10000`)
     run across ALL 10,000 targets!
  3. `rnacentral_active_nhmmer` (AF3/Protenix `rnacentral_active_seq_id_90_cov_80_linclust.fasta`, Sep 2022, 13.86 GB):
     priority-budgeted enrichment for shallow targets (`nonq < 32` after layers 1+2):
       Priority 0: W4 3,000 prefix with `nonq < 16` (longest & structured first)
       Priority 1: Layer 2/3 long (`L >= 120`) or high-structure (`n_ss_pairs >= 15`) with `nonq < 16`
       Priority 2: W4 3,000 prefix with `16 <= nonq < 32`
       Priority 3: Remaining targets with `nonq < 32`
     Strictly bounded by `--rnacentral_budget_s` (default 7200s = 2.0h) and `--rnacentral_max_targets`
     so total W16 wall-clock cleanly respects the ~4-5h envelope and logs exact budget telemetry!
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Tuple

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PROTENIX_DS = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
DB_DIR = PROTENIX_DS / "search_database"
W16_DIR = HUB / "node4090/w16_rfam15_10k_distill_and_legal_msa"
POOL_JSONL = W16_DIR / "rfam15_distill_10000.jsonl"

sys.path.insert(0, str(HUB / "node4090/w14b_stage2_s2fix369_2"))
sys.path.insert(0, "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
import stage2_s2fix369_core as core  # noqa: E402
from protenix.data.constants import RNA_CHAIN  # noqa: E402
from protenix.data.msa.msa_utils import RawMsa  # noqa: E402
from protenix.data.tools.search import Nhmmer  # noqa: E402

NHMMER_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/nhmmer"
HMMBUILD_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/hmmbuild"
HMMALIGN_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/hmmalign"
RFAM149_FA = DB_DIR / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"
RNACENTRAL_FA = DB_DIR / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"


def _nhmmer_worker(task: Tuple[str, str, str, str]) -> Tuple[str, int, float, str]:
    logging.disable(logging.INFO)
    seq_sha, seq, db_path, out_a3m_str = task
    out_p = Path(out_a3m_str)
    if out_p.is_file() and out_p.stat().st_size > 0:
        raw = out_p.read_bytes()
        ver = core.verify_a3m_bytes_and_query(raw, seq, label=f"cached:{seq_sha[:12]}")
        return seq_sha, ver["n_raw_a3m_seqs"] - 1, 0.0, ver["a3m_sha256"]
    t0 = time.perf_counter()
    tool = Nhmmer(
        binary_path=NHMMER_BIN,
        hmmalign_binary_path=HMMALIGN_BIN,
        hmmbuild_binary_path=HMMBUILD_BIN,
        database_path=db_path,
        n_cpu=1,
        e_value=1e-3,
        alphabet="rna",
        max_sequences=10_000,
    )
    res = tool.query(seq)
    msa = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=res.a3m, depth_limit=None, dedup=True)
    raw = msa.to_a3m().encode("utf-8")
    ver = core.verify_a3m_bytes_and_query(raw, seq, label=f"nhmmer:{seq_sha[:12]}")
    tmp = out_p.with_suffix(".a3m.tmp")
    tmp.write_bytes(raw)
    tmp.replace(out_p)
    return seq_sha, ver["n_raw_a3m_seqs"] - 1, time.perf_counter() - t0, ver["a3m_sha256"]


def run_rfam149_all10k(workers: int) -> None:
    stage_dir = W16_DIR / "_stage_work"
    out_dir = stage_dir / "src_rfam149_nhmmer"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    assert len(rows) == 10_000
    # Shortest-to-medium interleaved or longest-first prevents straggler tail!
    ordered = sorted(rows, key=lambda r: (-int(r["length"]), r["seq_sha256"]))
    tasks = [(r["seq_sha256"], r["sequence"], str(RFAM149_FA), str(out_dir / f"{r['seq_sha256']}.a3m")) for r in ordered]

    t0 = time.perf_counter()
    print(f"[W16-MSA rfam_14_9] Starting {len(tasks)} chains with workers={workers}...", flush=True)
    results: Dict[str, Dict[str, Any]] = {}
    done = 0
    hits = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sh, nonq, dt, a_sha in ex.map(_nhmmer_worker, tasks, chunksize=4):
            results[sh] = {"nonq": nonq, "a3m_sha256": a_sha, "elapsed_s": round(dt, 3)}
            done += 1
            if nonq >= 1:
                hits += 1
            if done % 500 == 0 or done == len(tasks):
                print(f"  [W16 rfam_14_9] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) hits={hits}", flush=True)

    summary = {
        "db": "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta",
        "db_sha256": "55ef718071244ad7433678ba249aaeb67707b499f0189a38edadca8d64972318",
        "n_searched": len(tasks),
        "n_hits_nonq_ge1": hits,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    (stage_dir / "stage2a_rfam149_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[W16-MSA rfam_14_9 DONE] hits={hits}/{len(tasks)} elapsed={summary['elapsed_s']}s", flush=True)


def run_rnacentral_budgeted(workers: int, budget_s: float, max_targets: int) -> None:
    stage_dir = W16_DIR / "_stage_work"
    out_dir = stage_dir / "src_rnacentral_nhmmer"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    r149_res = json.loads((stage_dir / "stage2a_rfam149_summary.json").read_text())["results"]

    # Rank all shallow chains (max(seed_nonq, r149_nonq) < 32) by explicit §57 priority!
    shallow_all: List[Tuple[Tuple[int, int, int, int, str], Dict[str, Any], int]] = []
    for r in rows:
        sh = r["seq_sha256"]
        d_seed = max(0, int(r["n_seed_a3m_seqs"]) - 1)
        d_r149 = int(r149_res.get(sh, {}).get("nonq", 0))
        d_cur = max(d_seed, d_r149)
        if d_cur < 32:
            is_w4 = bool(r.get("w4_prefix_member", False))
            L = int(r["length"])
            nss = int(r["n_ss_pairs"])
            if d_cur == 0:
                bucket = 0
            elif is_w4 and d_cur < 16:
                bucket = 1
            elif (L >= 120 or nss >= 15) and d_cur < 16:
                bucket = 2
            elif d_cur < 16:
                bucket = 3
            elif is_w4:
                bucket = 4
            else:
                bucket = 5
            # Avoid ultra-slow L<50 (--F3 0.02) starving normal chains until after higher priority, still include all buckets!
            prio = (bucket, d_cur, 0 if L >= 50 else 1, -nss, sh)
            shallow_all.append((prio, r, d_cur))

    shallow_all.sort(key=lambda x: x[0])
    total_shallow_lt32 = len(shallow_all)
    total_shallow_lt16 = sum(1 for _, _, d in shallow_all if d < 16)
    selected_batch = shallow_all[:max_targets] if max_targets > 0 else shallow_all
    print(
        f"[W16-MSA rnacentral] Total shallow (<32)={total_shallow_lt32} (<16={total_shallow_lt16}); "
        f"capped candidate queue={len(selected_batch)}, budget={budget_s:.0f}s, workers={workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    results: Dict[str, Dict[str, Any]] = {}
    hits = 0
    done = 0
    budget_stopped = False

    # Continuous rolling worker queue (ZERO straggler bubble) with strict budget guard!
    idx_ptr = 0
    in_flight: Dict[Any, Tuple[str, int]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while idx_ptr < len(selected_batch) and len(in_flight) < workers:
            _, r, d_cur = selected_batch[idx_ptr]
            idx_ptr += 1
            fut = ex.submit(_nhmmer_worker, (r["seq_sha256"], r["sequence"], str(RNACENTRAL_FA), str(out_dir / f"{r['seq_sha256']}.a3m")))
            in_flight[fut] = (r["seq_sha256"], d_cur)

        while in_flight:
            done_set, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done_set:
                sh, d_prev = in_flight.pop(fut)
                sh_ret, nonq, dt, a_sha = fut.result()
                assert sh_ret == sh
                results[sh] = {"nonq": nonq, "prev_max_nonq": d_prev, "a3m_sha256": a_sha, "elapsed_s": round(dt, 3)}
                done += 1
                if nonq >= 1:
                    hits += 1
                if done % 16 == 0 or done == len(selected_batch):
                    print(f"  [W16 rnacentral] {done}/{len(selected_batch)} ({time.perf_counter()-t0:.1f}s / {budget_s:.0f}s) hits={hits} active={len(in_flight)}", flush=True)
            elapsed_now = time.perf_counter() - t0
            if elapsed_now < budget_s:
                while idx_ptr < len(selected_batch) and len(in_flight) < workers:
                    _, r, d_cur = selected_batch[idx_ptr]
                    idx_ptr += 1
                    fut = ex.submit(_nhmmer_worker, (r["seq_sha256"], r["sequence"], str(RNACENTRAL_FA), str(out_dir / f"{r['seq_sha256']}.a3m")))
                    in_flight[fut] = (r["seq_sha256"], d_cur)
            elif idx_ptr < len(selected_batch):
                budget_stopped = True

    summary = {
        "db": "rnacentral_active_seq_id_90_cov_80_linclust.fasta",
        "total_shallow_lt32_after_stage2a": total_shallow_lt32,
        "total_shallow_lt16_after_stage2a": total_shallow_lt16,
        "budget_s": budget_s,
        "max_targets_cap": max_targets,
        "budget_stopped": budget_stopped,
        "n_searched": done,
        "n_hits_nonq_ge1": hits,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    (stage_dir / "stage2b_rnacentral_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[W16-MSA rnacentral DONE] searched={done}/{total_shallow_lt32} hits={hits} budget_stopped={budget_stopped} elapsed={summary['elapsed_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rfam149", "rnacentral"], required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rnacentral_budget_s", type=float, default=6600.0)
    ap.add_argument("--rnacentral_max_targets", type=int, default=320)
    args = ap.parse_args()
    if args.stage == "rfam149":
        run_rfam149_all10k(args.workers)
    else:
        run_rnacentral_budgeted(args.workers, args.rnacentral_budget_s, args.rnacentral_max_targets)


if __name__ == "__main__":
    main()
