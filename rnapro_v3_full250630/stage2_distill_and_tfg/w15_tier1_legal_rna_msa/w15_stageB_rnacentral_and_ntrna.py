#!/usr/bin/env python3
"""W15 Stage B: Official Protenix/AF3 nhmmer search on legal <=2025-06-30 databases:
  - rnacentral_active_seq_id_90_cov_80_linclust.fasta (13 GB, AF3 RNAcentral v21.0, Sep 2022)
  - nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta (76 GB, NCBI nt_rna 2023-02-23)

Strictly read-only on upstream DBs; resume-safe atomic writes under w15_tier1_legal_rna_msa/_stage_work/.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PROTENIX_DS = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
DB_DIR = PROTENIX_DS / "search_database"
W15_DIR = HUB / "node4090/w15_tier1_legal_rna_msa"

sys.path.insert(0, str(HUB / "node4090/w14b_stage2_s2fix369_2"))
sys.path.insert(0, "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
import stage2_s2fix369_core as core
from protenix.data.constants import RNA_CHAIN
from protenix.data.msa.msa_utils import RawMsa
from protenix.data.tools.search import Nhmmer

NHMMER_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/nhmmer"
HMMBUILD_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/hmmbuild"
HMMALIGN_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/hmmalign"
TIER1_INDEX = HUB / "node4090/w5_eval_v3_and_tfg_pack/tier1_tfg_hints_pack/tier1_hints_index.jsonl"

DBS = {
    "rnacentral": DB_DIR / "rnacentral_active_seq_id_90_cov_80_linclust.fasta",
    "nt_rna": DB_DIR / "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta",
}


def _worker(task: Tuple[str, str, str, str, int]) -> Tuple[str, int, float, str]:
    logging.disable(logging.INFO)
    seq_sha, seq, db_path, out_a3m_str, n_cpu = task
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
        n_cpu=n_cpu,
        e_value=1e-3,
        alphabet="rna",
        max_sequences=10_000,
    )
    res = tool.query(seq)
    msa = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=res.a3m, depth_limit=None, dedup=True)
    raw = msa.to_a3m().encode("utf-8")
    ver = core.verify_a3m_bytes_and_query(raw, seq, label=f"stageB:{seq_sha[:12]}")
    tmp = out_p.with_suffix(".a3m.tmp")
    tmp.write_bytes(raw)
    tmp.replace(out_p)
    return seq_sha, ver["n_raw_a3m_seqs"] - 1, time.perf_counter() - t0, ver["a3m_sha256"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", choices=["rnacentral", "nt_rna"], required=True)
    ap.add_argument("--max_prev_nonq", type=int, default=15, help="Run on canonical chains whose current max nonq <= this (-1 = all non-357)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cpus_per_worker", type=int, default=1)
    ap.add_argument("--include_ineligible_rdat", type=int, default=1, choices=[0, 1])
    args = ap.parse_args()

    stage_dir = W15_DIR / "_stage_work"
    stageA = json.loads((stage_dir / "stageA_summary.json").read_text())
    prev_rnac = {}
    rnac_sum_p = stage_dir / "stageB_rnacentral_summary.json"
    if args.db == "nt_rna" and rnac_sum_p.is_file():
        prev_rnac = json.loads(rnac_sum_p.read_text()).get("results", {})

    hints = [json.loads(l) for l in TIER1_INDEX.open() if l.strip()]
    chains: Dict[str, Dict[str, Any]] = {}
    for h in hints:
        for s in h["sequences"]:
            su = "".join(s.upper().split()).replace("T", "U")
            sh = core.sha256_seq_rna(su)
            if sh not in chains:
                chains[sh] = {"seq": su, "has_non_acgu": bool(set(su) - set("ACGU")), "modalities": set()}
            chains[sh]["modalities"].add(h["modality"])

    out_sub = stage_dir / f"src_{args.db}_nhmmer"
    out_sub.mkdir(parents=True, exist_ok=True)
    db_path = str(DBS[args.db])

    targets: List[Tuple[str, str, str, str, int]] = []
    for sh, info in sorted(chains.items(), key=lambda kv: (len(kv[1]["seq"]), kv[0])):
        if info["has_non_acgu"]:
            continue
        if not args.include_ineligible_rdat and info["modalities"] == {"chemical_probing_1d_rdat"}:
            continue
        d_prev = max(
            stageA["res_357"].get(sh, {}).get("nonq", 0),
            stageA["res_r149"].get(sh, {}).get("nonq", 0),
            stageA["res_r15cm"].get(sh, {}).get("nonq", 0),
            prev_rnac.get(sh, {}).get("nonq", 0),
        )
        if args.max_prev_nonq < 0:
            if sh in stageA["res_357"] and stageA["res_357"][sh]["nonq"] >= 1:
                continue
            targets.append((sh, info["seq"], db_path, str(out_sub / f"{sh}.a3m"), int(args.cpus_per_worker)))
        elif d_prev <= args.max_prev_nonq:
            targets.append((sh, info["seq"], db_path, str(out_sub / f"{sh}.a3m"), int(args.cpus_per_worker)))

    t0 = time.perf_counter()
    print(f"[W15-StageB:{args.db}] Starting {len(targets)} chains (max_prev_nonq={args.max_prev_nonq}, workers={args.workers}x{args.cpus_per_worker})", flush=True)
    results: Dict[str, Dict[str, Any]] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for sh, nonq, dt, a_sha in ex.map(_worker, targets):
            results[sh] = {"nonq": nonq, "a3m_sha256": a_sha, "elapsed_s": round(dt, 3)}
            done += 1
            if done % 16 == 0 or done == len(targets):
                hits = sum(1 for v in results.values() if v["nonq"] >= 1)
                print(f"  [{args.db}] {done}/{len(targets)} done ({time.perf_counter()-t0:.1f}s) hits={hits}", flush=True)

    summary = {
        "db": args.db,
        "db_path": db_path,
        "max_prev_nonq": args.max_prev_nonq,
        "n_searched": len(targets),
        "n_hits_nonq_ge1": sum(1 for v in results.values() if v["nonq"] >= 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    (stage_dir / f"stageB_{args.db}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[W15-StageB:{args.db} DONE] searched={len(targets)} hits={summary['n_hits_nonq_ge1']} elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
