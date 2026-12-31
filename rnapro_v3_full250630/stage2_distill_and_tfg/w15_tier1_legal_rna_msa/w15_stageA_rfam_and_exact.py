#!/usr/bin/env python3
"""W15 Stage A: Legal <=2025-06-30 Tier-1 711-chain exact match (msa357) +
official Protenix nhmmer on rfam_14_9 (Nov 2022) + verified Rfam 15.0 (Sep 2024) cmscan/cmalign.

Strictly read-only on upstream legal databases. NEVER touches Rfam 15.1, post-2025-06-30 DBs,
or any sealed/forbidden set.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
CMSCAN_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/venv_rnacmap2/bin/cmscan"
CMALIGN_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/venv_rnacmap2/bin/cmalign"
CMFETCH_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/venv_rnacmap2/bin/cmfetch"

RFAM149_FA = DB_DIR / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"
RFAM15_CM = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/RFMcoFold_deployment_20261202/assets/rfam15/Rfam.cm")
RFAM15_CLANIN = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/RFMcoFold_deployment_20261202/assets/rfam15/Rfam.clanin")
RFAM15_SEED_GZ = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz")
MSA357_JSON = HUB / "phase0_full250630/stage0_shards/rna_msa_sequence357.json"
TIER1_INDEX = HUB / "node4090/w5_eval_v3_and_tfg_pack/tier1_tfg_hints_pack/tier1_hints_index.jsonl"


def parse_stockholm_to_a3m_for_query(sto_text: str, query_name: str, expected_seq: str) -> str:
    seqs: Dict[str, List[str]] = {}
    order: List[str] = []
    for ln in sto_text.splitlines():
        if not ln or ln.startswith("#") or ln.startswith("//"):
            continue
        parts = ln.split()
        if len(parts) < 2:
            continue
        sid, chunk = parts[0], parts[1]
        if sid not in seqs:
            seqs[sid] = []
            order.append(sid)
        seqs[sid].append(chunk)
    if query_name not in seqs:
        raise ValueError(f"Query {query_name} not found in Stockholm output")
    q_aln = "".join(seqs[query_name])
    keep_cols = [i for i, ch in enumerate(q_aln) if ch.isalpha()]
    q_rec = "".join(q_aln[i].upper().replace("T", "U") for i in keep_cols)
    if q_rec != expected_seq:
        raise ValueError(f"cmalign query mismatch: len={len(q_rec)} vs exp={len(expected_seq)}")
    keep_set = set(keep_cols)
    out_lines = [f">query\n{expected_seq}"]
    seen_seqs = {expected_seq}
    for sid in order:
        if sid == query_name:
            continue
        s_aln = "".join(seqs[sid])
        if len(s_aln) != len(q_aln):
            continue
        row_chars: List[str] = []
        n_match = 0
        for i, ch in enumerate(s_aln):
            if i in keep_set:
                if ch.isalpha():
                    c = ch.upper().replace("T", "U")
                    if c not in ("A", "C", "G", "U"):
                        c = "N"
                    row_chars.append(c)
                    n_match += 1
                else:
                    row_chars.append("-")
            else:
                if ch.isalpha():
                    c = ch.lower().replace("t", "u")
                    if c not in ("a", "c", "g", "u"):
                        c = "n"
                    row_chars.append(c)
        if n_match == 0:
            continue
        a3m_seq = "".join(row_chars)
        dedup_key = "".join(c for c in a3m_seq if not c.islower())
        if dedup_key in seen_seqs:
            continue
        seen_seqs.add(dedup_key)
        out_lines.append(f">{sid}\n{a3m_seq}")
    return "\n".join(out_lines) + "\n"


def _run_rfam149_worker(task: Tuple[str, str, str]) -> Tuple[str, int, float, str]:
    import logging
    logging.disable(logging.INFO)
    seq_sha, seq, out_a3m_str = task
    out_p = Path(out_a3m_str)
    if out_p.is_file() and out_p.stat().st_size > 0:
        raw = out_p.read_bytes()
        ver = core.verify_a3m_bytes_and_query(raw, seq, label=f"rfam149_cached:{seq_sha[:12]}")
        return seq_sha, ver["n_raw_a3m_seqs"] - 1, 0.0, ver["a3m_sha256"]
    t0 = time.perf_counter()
    tool = Nhmmer(
        binary_path=NHMMER_BIN,
        hmmalign_binary_path=HMMALIGN_BIN,
        hmmbuild_binary_path=HMMBUILD_BIN,
        database_path=str(RFAM149_FA),
        n_cpu=1,
        e_value=1e-3,
        alphabet="rna",
        max_sequences=10_000,
    )
    res = tool.query(seq)
    msa = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=res.a3m, depth_limit=None, dedup=True)
    a3m_txt = msa.to_a3m()
    raw = a3m_txt.encode("utf-8")
    ver = core.verify_a3m_bytes_and_query(raw, seq, label=f"rfam149:{seq_sha[:12]}")
    tmp_p = out_p.with_suffix(".a3m.tmp")
    tmp_p.write_bytes(raw)
    tmp_p.replace(out_p)
    return seq_sha, ver["n_raw_a3m_seqs"] - 1, time.perf_counter() - t0, ver["a3m_sha256"]


def _run_cmscan_batch(task: Tuple[int, List[Tuple[str, str]]]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    batch_id, items = task
    with tempfile.TemporaryDirectory() as td:
        fa = Path(td) / f"b{batch_id}.fa"
        tbl = Path(td) / f"b{batch_id}.tbl"
        fa.write_text("".join(f">{sh}\n{sq}\n" for sh, sq in items), encoding="utf-8")
        subprocess.run(
            [
                CMSCAN_BIN, "--cpu", "1", "--rfam", "--cut_ga", "--nohmmonly",
                "--fmt", "2", "--clanin", str(RFAM15_CLANIN),
                "--tblout", str(tbl), "-o", "/dev/null", str(RFAM15_CM), str(fa),
            ],
            check=True,
        )
        hits_by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ln in tbl.read_text(encoding="utf-8").splitlines():
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) < 18:
                continue
            # fmt 2: idx target_name accession query_name qacc clan mdl mdl_from mdl_to seq_from seq_to strand trunc pass gc bias score E-value inc olp
            ac = parts[2]
            qsha = parts[3]
            s_from = int(parts[9])
            s_to = int(parts[10])
            strand = parts[11]
            score = float(parts[16])
            evalue = float(parts[17])
            inc = parts[18] if len(parts) > 18 else "!"
            olp = parts[19] if len(parts) > 19 else "*"
            if strand == "+" and inc == "!" and olp != "=":
                hits_by_q[qsha].append({
                    "rfam_ac": ac,
                    "seq_from": min(s_from, s_to),
                    "seq_to": max(s_from, s_to),
                    "cov_nt": abs(s_to - s_from) + 1,
                    "score": score,
                    "evalue": evalue,
                })
        return [(sh, sorted(hits_by_q.get(sh, []), key=lambda x: (-x["score"], x["evalue"]))) for sh, _ in items]


def extract_rfam15_seed_blocks(needed_acs: set) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    cur_ac: Optional[str] = None
    cur_lines: List[str] = []
    with gzip.open(RFAM15_SEED_GZ, "rt", encoding="latin1") as f:
        for ln in f:
            if ln.startswith("# STOCKHOLM"):
                cur_lines = [ln]
                cur_ac = None
                continue
            cur_lines.append(ln)
            if ln.startswith("#=GF AC"):
                cur_ac = ln.split()[2].strip()
            elif ln.startswith("//"):
                if cur_ac and cur_ac in needed_acs:
                    blocks[cur_ac] = "".join(cur_lines)
                cur_lines = []
                cur_ac = None
    return blocks


def _run_cmalign_family_worker(task: Tuple[str, str, List[Tuple[str, str, str]]]) -> List[Tuple[str, int, str]]:
    ac, seed_sto_text, q_items = task
    out_res: List[Tuple[str, int, str]] = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cm_p = td_p / f"{ac}.cm"
        seed_p = td_p / f"{ac}.seed.sto"
        seed_p.write_text(seed_sto_text, encoding="latin1")
        with cm_p.open("wb") as out_f:
            subprocess.run([CMFETCH_BIN, str(RFAM15_CM), ac], stdout=out_f, check=True)
        for seq_sha, seq, out_a3m_str in q_items:
            q_fa = td_p / f"{seq_sha[:12]}.fa"
            q_fa.write_text(f">W15_QUERY\n{seq}\n", encoding="utf-8")
            sto_out = td_p / f"{seq_sha[:12]}.sto"
            subprocess.run(
                [CMALIGN_BIN, "--cpu", "1", "--mapali", str(seed_p), "-o", str(sto_out), str(cm_p), str(q_fa)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            a3m_txt = parse_stockholm_to_a3m_for_query(sto_out.read_text(encoding="latin1"), "W15_QUERY", seq)
            msa = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=a3m_txt, depth_limit=None, dedup=True)
            final_raw = msa.to_a3m().encode("utf-8")
            ver = core.verify_a3m_bytes_and_query(final_raw, seq, label=f"rfam15_cm:{seq_sha[:12]}:{ac}")
            Path(out_a3m_str).write_bytes(final_raw)
            out_res.append((seq_sha, ver["n_raw_a3m_seqs"] - 1, ver["a3m_sha256"]))
    return out_res


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = W15_DIR / "_stage_work"
    d_357 = stage_dir / "src_msa357"
    d_r149 = stage_dir / "src_rfam149_nhmmer"
    d_r15cm = stage_dir / "src_rfam15_cmalign"
    for d in (d_357, d_r149, d_r15cm):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract all 711 unique Tier-1 chains
    hints = [json.loads(l) for l in TIER1_INDEX.open() if l.strip()]
    chains: Dict[str, Dict[str, Any]] = {}
    for h in hints:
        for s in h["sequences"]:
            su = "".join(s.upper().split()).replace("T", "U")
            sh = core.sha256_seq_rna(su)
            if sh not in chains:
                chains[sh] = {
                    "seq_sha256": sh,
                    "seq": su,
                    "length": len(su),
                    "has_non_acgu": bool(set(su) - set("ACGU")),
                    "hints": [],
                    "modalities": set(),
                }
            chains[sh]["hints"].append(h["hint_id"])
            chains[sh]["modalities"].add(h["modality"])

    canon_items = sorted(
        [(sh, info["seq"]) for sh, info in chains.items() if not info["has_non_acgu"]],
        key=lambda x: (-len(x[1]), x[0]),
    )
    print(f"[W15-StageA] Total unique chains={len(chains)}, canonical_ACGU={len(canon_items)}, non_ACGU={len(chains)-len(canon_items)}", flush=True)

    # 2. Exact verified lookup in Codex #2 §357-approved rna_msa_sequence357.json
    msa357_raw = core.read_verified_bytes(MSA357_JSON, core.EXPECTED_MSA357_SHA256, label="rna_msa_sequence357.json")
    msa357_idx = json.loads(msa357_raw)
    m357_by_sha = {core.sha256_seq_rna("".join(k.upper().split()).replace("T", "U")): v for k, v in msa357_idx.items()}
    res_357: Dict[str, Dict[str, Any]] = {}
    for sh, info in chains.items():
        if sh in m357_by_sha:
            for cid in m357_by_sha[sh]:
                p = PROTENIX_DS / "rna_msa/msas" / str(cid) / f"{cid}_all.a3m"
                if p.is_file():
                    raw = p.read_bytes()
                    ver = core.verify_a3m_bytes_and_query(raw, info["seq"], label=f"msa357:{cid}")
                    out_p = d_357 / f"{sh}.a3m"
                    out_p.write_bytes(raw)
                    res_357[sh] = {"cid": str(cid), "src_path": str(p), "nonq": ver["n_raw_a3m_seqs"] - 1, "a3m_sha256": ver["a3m_sha256"]}
                    break
    print(f"[W15-StageA] msa357 exact verified: {len(res_357)}/711 (nonq>=1: {sum(1 for v in res_357.values() if v['nonq']>=1)})", flush=True)

    # 3. Official Protenix nhmmer on rfam_14_9 (Nov 2022) across all 710 canonical chains (16 workers x 1 cpu = 16 cgroup CPUs)
    t1 = time.perf_counter()
    r149_tasks = [(sh, sq, str(d_r149 / f"{sh}.a3m")) for sh, sq in canon_items]
    res_r149: Dict[str, Dict[str, Any]] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=16) as ex:
        for sh, nonq, dt, a_sha in ex.map(_run_rfam149_worker, r149_tasks):
            res_r149[sh] = {"nonq": nonq, "a3m_sha256": a_sha, "elapsed_s": round(dt, 3)}
            done_cnt += 1
            if done_cnt % 100 == 0 or done_cnt == len(r149_tasks):
                hits_so_far = sum(1 for v in res_r149.values() if v["nonq"] >= 1)
                print(f"  [rfam_14_9] {done_cnt}/{len(r149_tasks)} done ({time.perf_counter()-t1:.1f}s) hits={hits_so_far}", flush=True)
    n_r149_hit = sum(1 for v in res_r149.values() if v["nonq"] >= 1)
    print(f"[W15-StageA] nhmmer rfam_14_9 DONE in {time.perf_counter()-t1:.1f}s: nonq>=1={n_r149_hit}/{len(canon_items)}", flush=True)

    # 4. Official Rfam 15.0 (Sep 2024) cmscan across all 710 canonical chains (16 workers x 1 cpu = 16 cgroup CPUs)
    t2 = time.perf_counter()
    batch_size = 24
    batches = [(i, canon_items[i:i + batch_size]) for i in range(0, len(canon_items), batch_size)]
    cmscan_hits: Dict[str, List[Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for batch_res in ex.map(_run_cmscan_batch, batches):
            for sh, hlist in batch_res:
                if hlist:
                    cmscan_hits[sh] = hlist
    print(f"[W15-StageA] cmscan Rfam 15.0 DONE in {time.perf_counter()-t2:.1f}s: families_hit={len(cmscan_hits)}/{len(canon_items)}", flush=True)

    # Keep top Rfam 15.0 family per chain with meaningful coverage (>= max(20, 0.4 * L))
    fam_to_queries: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    chosen_rfam15_fam: Dict[str, Dict[str, Any]] = {}
    for sh, hlist in cmscan_hits.items():
        L = chains[sh]["length"]
        good = [h for h in hlist if h["cov_nt"] >= max(20, int(0.40 * L))]
        if good:
            top = good[0]
            chosen_rfam15_fam[sh] = top
            fam_to_queries[top["rfam_ac"]].append((sh, chains[sh]["seq"], str(d_r15cm / f"{sh}.a3m")))

    t3 = time.perf_counter()
    seed_blocks = extract_rfam15_seed_blocks(set(fam_to_queries.keys()))
    cmalign_tasks = [(ac, seed_blocks[ac], qlist) for ac, qlist in sorted(fam_to_queries.items()) if ac in seed_blocks]
    res_r15cm: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(16, max(1, len(cmalign_tasks)))) as ex:
        for fam_res in ex.map(_run_cmalign_family_worker, cmalign_tasks):
            for sh, nonq, a_sha in fam_res:
                res_r15cm[sh] = {"rfam_ac": chosen_rfam15_fam[sh]["rfam_ac"], "score": chosen_rfam15_fam[sh]["score"], "nonq": nonq, "a3m_sha256": a_sha}
    n_r15_hit = sum(1 for v in res_r15cm.values() if v["nonq"] >= 1)
    print(f"[W15-StageA] cmalign Rfam 15.0 seed DONE in {time.perf_counter()-t3:.1f}s: families={len(cmalign_tasks)}, chains_aligned={len(res_r15cm)}, nonq>=1={n_r15_hit}", flush=True)

    # Compute Stage A union coverage stats
    union_nonq1 = 0
    union_ge16 = 0
    union_ge64 = 0
    still_zero: List[str] = []
    low_lt32: List[str] = []
    for sh, info in chains.items():
        if info["has_non_acgu"]:
            continue
        d_max = max(
            res_357.get(sh, {}).get("nonq", 0),
            res_r149.get(sh, {}).get("nonq", 0),
            res_r15cm.get(sh, {}).get("nonq", 0),
        )
        if d_max >= 1:
            union_nonq1 += 1
        else:
            still_zero.append(sh)
        if d_max >= 16:
            union_ge16 += 1
        if d_max >= 64:
            union_ge64 += 1
        if d_max < 32:
            low_lt32.append(sh)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_unique_chains": len(chains),
        "canonical_acgu_chains": len(canon_items),
        "msa357_hits": len(res_357),
        "msa357_nonq_ge1": sum(1 for v in res_357.values() if v["nonq"] >= 1),
        "rfam149_nhmmer_nonq_ge1": n_r149_hit,
        "rfam15_cmscan_matched_chains": len(chosen_rfam15_fam),
        "rfam15_cmalign_nonq_ge1": n_r15_hit,
        "rfam15_unique_families": len(fam_to_queries),
        "stageA_union_nonq_ge1": union_nonq1,
        "stageA_union_nonq_ge16": union_ge16,
        "stageA_union_nonq_ge64": union_ge64,
        "stageA_still_zero_count": len(still_zero),
        "stageA_low_lt32_count": len(low_lt32),
        "res_357": res_357,
        "res_r149": res_r149,
        "res_r15cm": res_r15cm,
        "still_zero_shas": still_zero,
        "low_lt32_shas": low_lt32,
    }
    (stage_dir / "stageA_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        f"[W15-StageA SUMMARY] total_elapsed={summary['elapsed_s']}s | "
        f"union nonq>=1: {union_nonq1}/711 (ge16: {union_ge16}, ge64: {union_ge64}) | "
        f"still_zero={len(still_zero)}, low_lt32={len(low_lt32)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
