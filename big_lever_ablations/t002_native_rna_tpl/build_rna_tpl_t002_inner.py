#!/usr/bin/env python3
"""Build strictly isolated Pre-Retrieval Excluded-73 Clean M2-v1.1 RNA Template Cache for T002 (`Inner-ABC v2`).

Fixes Codex #1 §259 & Codex #2 §273 P0:
  - Removes ALL 73 `inner_excluded_all_v2.json` PDBs AND all their RNA entity sequence SHAs (96 pool chains)
    from the M2-v1.1 template pool (`registry_v2.json`: 8,182 -> 8,086 chains) STRICTLY BEFORE retrieval,
    NW scoring, medoid TM, and PairRidge15 ranking!
  - Rebuilds 100% from scratch for ALL 1,349 PDBs in `schedule_2000x4_seed20261227.json` (all 8,000 slots,
    1,317 train PDBs) U `inner_val_v2.jsonl` (32 val PDBs), writing strictly into
    `v2_clean/dev_post_waveB/t002_native_rna_tpl/rna_tpl_inner_clean/`.
  - ZERO modifications to frozen `v2_clean/rna_tpl/` or `build_rna_tpl_v2.py`!
  - Performs full post-build audit verifying 0 overlap with `excluded-73` PDBs, 0 overlap with `excluded-73`
    RNA sequence SHAs, 0 banned D/E hits, 0 self/date/revision violations!
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1_ROOT = ROOT / "work_protenix_v1_0630_20261226"
V2_ROOT = V1_ROOT / "v2_clean"
M2_STEP1 = ROOT / "work_rna_tpl_m2_20261225/step1_pool_and_t3"
TBM_SCRIPTS = ROOT / "work_tbm_upperbound_20261225/scripts"
INNER_DIR = ROOT / "work_nodeB/T001_highcap_msa_rfm/data_prep/inner_abc_v2"
T002_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(V2_ROOT))
import build_rna_tpl_v2 as m2  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out_root", type=Path, default=T002_DIR / "rna_tpl_inner_clean")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    t0 = time.perf_counter()

    pool_dir = args.out_root / "pool"
    cache_dir = args.out_root / "cache"
    pool_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load excluded-73 PDBs AND all their RNA sequence SHAs from clean ABC manifest
    excl73 = {p.lower() for p in json.loads((INNER_DIR / "inner_excluded_all_v2.json").read_text())}
    assert len(excl73) == 73
    abc_rows = [json.loads(l) for l in (V2_ROOT / "manifests/train_abc_clean_v2.jsonl").open() if l.strip()]
    abc_by_pdb = {r["pdb_id"].lower(): r for r in abc_rows}
    excl73_shas = set()
    for p in excl73:
        r = abc_by_pdb.get(p)
        if r is not None:
            for c in r.get("rna_chains", []):
                excl73_shas.add(hashlib.sha256(m2.norm_rna(c["sequence"]).encode("ascii")).hexdigest())

    # 2. Remove excluded-73 PDBs & seq SHAs from frozen registry_v2.json STRICTLY BEFORE retrieval!
    base_reg = json.loads((V2_ROOT / "rna_tpl/pool/registry_v2.json").read_text())
    clean_reg = [
        r for r in base_reg
        if r["pdb"].lower() not in excl73 and r["seq_sha256"] not in excl73_shas
    ]
    n_removed = len(base_reg) - len(clean_reg)
    clean_pdbs_set = {r["pdb"].lower() for r in clean_reg}
    assert clean_pdbs_set.isdisjoint(excl73), "excluded-73 leaked into clean_reg!"
    assert {r["seq_sha256"] for r in clean_reg}.isdisjoint(excl73_shas), "excluded-73 seq SHA leaked into clean_reg!"

    reg_p = pool_dir / "registry_inner_clean.json"
    reg_p.write_text(json.dumps(clean_reg, sort_keys=True) + "\n")
    pool_sha = m2.sha_file(reg_p)
    print(
        f"[T002-M2-CLEAN] Pool filtered BEFORE retrieval: {len(base_reg)} -> {len(clean_reg)} chains "
        f"(removed {n_removed} excluded-73 chains, {len(clean_pdbs_set)} PDBs, SHA {pool_sha[:12]})",
        flush=True,
    )

    # 3. Initialize read-only pool arrays & C++ affine.so inside build_rna_tpl_v2._G
    v1_pool = V1_ROOT / "v1_rna_tpl/pool"
    old_obs = np.load(v1_pool / "observed.npy", mmap_mode="r", allow_pickle=False)
    old_useqs = json.loads((v1_pool / "unique_seqs.json").read_text())
    old_ri = np.load(v1_pool / "ri_pooled.npz", allow_pickle=False)

    sys.path.insert(0, str(TBM_SCRIPTS))
    import tbm_geometry_ext
    import tbm_metrics

    dp = ct.CDLL(str(M2_STEP1 / "affine.so")).affine
    dp.argtypes = [ct.c_int] * 3 + [ct.c_char_p] * 2 + [ct.c_void_p] * 2 + [ct.c_float] * 3 + [ct.c_void_p]
    dp.restype = ct.c_float

    feat_idx = json.loads((V1_ROOT / "v1_rfm_features/merged_feature_index.json").read_text())
    locked = json.loads((M2_STEP1 / "reranker_refit/LOCKED.json").read_text())
    pairridge = json.loads((M2_STEP1 / "reranker_refit/pairridge.json").read_text())

    m2._G.update(
        dp=dp,
        reg=clean_reg,
        obs=old_obs,
        useqs=old_useqs,
        ri_means=old_ri["means"].astype(np.float32),
        ri_maxes=old_ri["maxes"].astype(np.float32),
        ri_has=old_ri["has"].astype(bool),
        pool_pdbs=np.array([r["pdb"].lower() for r in clean_reg]),
        pool_dates=np.array([r["release_date"] for r in clean_reg]),
        pool_revs=np.array([r["last_local_revision"] for r in clean_reg]),
        pool_lens=np.array([r["length"] for r in clean_reg], dtype=np.int32),
        pool_uids=np.array([r["seq_uid"] for r in clean_reg], dtype=np.int32),
        pool_shas=np.array([r["seq_sha256"] for r in clean_reg]),
        pool_snap_shas=np.array([r["snapshot_sha256"] for r in clean_reg]),
        feat_idx=feat_idx,
        grid=locked["grid_choice"],
        pairridge=pairridge,
        cache_root=cache_dir,
        pool_sha=pool_sha,
        tbm_geom=tbm_geometry_ext,
        tbm_metrics=tbm_metrics,
    )

    # 4. Target query set: ALL 8,000 schedule PDBs (1,317) U ALL 32 Inner-Val v2 PDBs = 1,349 PDBs!
    sched = json.loads((INNER_DIR / "schedule_2000x4_seed20261227.json").read_text())["slots"]
    sched_pdbs = {s["pdb_id"].lower() for s in sched}
    val_rows = [json.loads(l) for l in (INNER_DIR / "inner_val_v2.jsonl").open() if l.strip()]
    val_pdbs = {r["pdb_id"].lower() for r in val_rows}
    target_pdbs = sched_pdbs | val_pdbs
    assert sched_pdbs.isdisjoint(excl73), "Schedule contains excluded-73!"

    by_seq: Dict[str, Tuple[str, Dict[str, str]]] = {}
    for p in sorted(target_pdbs):
        r = abc_by_pdb[p]
        qd = r["release_date"]
        for c in r["rna_chains"]:
            s = m2.norm_rna(c["sequence"])
            if 10 <= len(s) <= 512:
                sh = hashlib.sha256(s.encode("ascii")).hexdigest()
                by_seq.setdefault(sh, (s, {}))[1][p] = qd

    groups = [(sh, seq, sorted(pd_map.items())) for sh, (seq, pd_map) in sorted(by_seq.items(), key=lambda x: -len(x[1][0]))]
    total_queries = sum(len(g[2]) for g in groups)
    print(
        f"[T002-M2-CLEAN] Building from-scratch clean cache for {len(target_pdbs)} PDBs "
        f"({total_queries} queries, {len(groups)} unique seqs) on {args.workers} CPUs...",
        flush=True,
    )

    index: Dict[str, Dict[str, Any]] = {}
    done_g = done_q = 0
    with mp.get_context("fork").Pool(args.workers) as pool:
        for res_list in pool.imap_unordered(m2._process_seq_group, groups, chunksize=4):
            for k, meta in res_list:
                index[k] = meta
            done_g += 1
            done_q += len(res_list)
            if done_g % 200 == 0 or done_g == len(groups):
                mapped = sum(1 for m in index.values() if m["K"] > 0)
                print(
                    f"  [seq {done_g}/{len(groups)} | queries {done_q}/{total_queries}] "
                    f"mapped={mapped}/{done_q} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    idx_p = cache_dir / "index.json"
    idx_p.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    # 5. Zero-tolerance post-build leakage & alignment audit!
    banned_de = {p.lower() for p in json.loads((V1_ROOT / "manifests/banned_template_pdbs_250630.json").read_text())}
    viols = {"excl73_pdb": 0, "excl73_sha": 0, "banned_de": 0, "self": 0, "date": 0, "rev": 0, "npz_len": 0}
    for k, meta in index.items():
        K = int(meta.get("K", 0))
        hp_list = [p.lower() for p in meta.get("hit_pdbs", [])]
        hs_list = meta.get("hit_seq_shas", [])
        hd_list = meta.get("hit_dates", [])
        hr_list = meta.get("hit_rev_dates", [])
        assert len(hp_list) == K == len(hs_list) == len(hd_list) == len(hr_list)
        if K > 0:
            npz_p = cache_dir / meta["relpath"]
            with np.load(npz_p, allow_pickle=False) as z:
                if int(z["coords"].shape[0]) != K:
                    viols["npz_len"] += 1
        for hp, hs, hd, hr in zip(hp_list, hs_list, hd_list, hr_list):
            if hp in excl73: viols["excl73_pdb"] += 1
            if hs in excl73_shas: viols["excl73_sha"] += 1
            if hp in banned_de: viols["banned_de"] += 1
            if hp == meta["pdb"].lower(): viols["self"] += 1
            if hd > meta["query_cutoff"] or hd > "2025-06-30": viols["date"] += 1
            if hr > meta["query_cutoff"] or hr > "2025-06-30" or hr < hd: viols["rev"] += 1
    assert all(v == 0 for v in viols.values()), f"AUDIT FAILED: {viols}"

    tr_pdbs_with_std = {m["pdb"].lower() for m in index.values() if m["pdb"].lower() in sched_pdbs and int(m.get("n_std", 0)) > 0}
    vl_pdbs_with_std = {m["pdb"].lower() for m in index.values() if m["pdb"].lower() in val_pdbs and int(m.get("n_std", 0)) > 0}
    val_rna_pdbs = {r["pdb_id"].lower() for r in val_rows if r["domain"] == "RNA"}
    val_rnp_pdbs = {r["pdb_id"].lower() for r in val_rows if r["domain"] == "RNP"}

    # Check 5w1i and 6fz0 explicitly
    spot = {}
    for probe_p in ("5w1i", "6fz0"):
        spot[probe_p] = {k: {"n_std": m.get("n_std", 0), "hit_pdbs": m.get("hit_pdbs", [])} for k, m in index.items() if m["pdb"].lower() == probe_p}

    audit = {
        "version": "T002-M2-v1.1-inner-clean",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "base_pool_chains": len(base_reg),
        "clean_pool_chains": len(clean_reg),
        "removed_excl73_chains": n_removed,
        "clean_pool_sha256": pool_sha,
        "index_sha256": m2.sha_file(idx_p),
        "n_target_pdbs": len(target_pdbs),
        "n_queries": len(index),
        "sched_pdbs_with_std_le95": len(tr_pdbs_with_std),
        "sched_pdbs_total": len(sched_pdbs),
        "val_pdbs_with_std_le95": len(vl_pdbs_with_std),
        "val_rna_with_std_le95": len(vl_pdbs_with_std & val_rna_pdbs),
        "val_rnp_with_std_le95": len(vl_pdbs_with_std & val_rnp_pdbs),
        "audit_violations": viols,
        "spot_checks": spot,
    }
    (cache_dir / "audit_summary.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print("[T002-M2-CLEAN] CERTIFIED COMPLETE:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
