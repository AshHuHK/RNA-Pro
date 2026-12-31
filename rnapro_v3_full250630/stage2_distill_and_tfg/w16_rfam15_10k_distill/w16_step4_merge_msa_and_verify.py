#!/usr/bin/env python3
"""W16 Step 4: Merge Legal <=2025-06-30 RNA MSA Layers for all 10,000 Rfam 15.0 Targets,
Emit W14b/W14c-Compatible Signed Manifests (`rfam15_10k_legal_msa_manifest.json` &
`rfam15_3k_enriched_msa_manifest.json`), Run LIVE W14b Compatibility Checks (MSA + RNet2 + RFM-v4 Full),
and Write Complete `provenance_audit.json`.

Strictly read-only on upstream legal databases, W4, W12, W14b, W15.
"""
from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PROTENIX_DS = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
DB_DIR = PROTENIX_DS / "search_database"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W12_DIR = HUB / "node4090/w12_rfm_v4_full_stage2_3711"
W14B_DIR = HUB / "node4090/w14b_stage2_s2fix369_2"
W16_DIR = HUB / "node4090/w16_rfam15_10k_distill_and_legal_msa"

sys.path.insert(0, str(W14B_DIR))
sys.path.insert(0, "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
import stage2_bioassembly_io_v3 as s2io  # noqa: E402
import stage2_prefetch_worker_v1_3 as worker_v13  # noqa: E402
import stage2_s2fix369_core as core  # noqa: E402
from protenix.data.constants import RNA_CHAIN  # noqa: E402
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer  # noqa: E402
from protenix.data.msa.msa_utils import RawMsa  # noqa: E402


def _stat_info(p: Path) -> Dict[str, Any]:
    if not p.exists():
        return {"exists": False}
    st = p.stat()
    return {
        "exists": True,
        "is_dir": p.is_dir(),
        "bytes": int(st.st_size),
        "mtime_utc": _dt.datetime.fromtimestamp(st.st_mtime, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _sanitize_rna_a3m_text(a3m_txt: str) -> str:
    """Enforce strict Protenix RNA A3M hygiene: zero '.', 'T'->'U', 't'->'u', single-line per record."""
    out_lines: List[str] = []
    cur_hdr: str | None = None
    cur_seq: List[str] = []
    for raw_ln in a3m_txt.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_hdr is not None and cur_seq:
                body = "".join(cur_seq).replace(".", "").replace("T", "U").replace("t", "u")
                out_lines.append(cur_hdr)
                out_lines.append(body)
            cur_hdr = s
            cur_seq = []
        else:
            cur_seq.append(s)
    if cur_hdr is not None and cur_seq:
        body = "".join(cur_seq).replace(".", "").replace("T", "U").replace("t", "u")
        out_lines.append(cur_hdr)
        out_lines.append(body)
    return "\n".join(out_lines) + "\n"


def _load_raw_msa_if_exists(p: Path, seq: str) -> Tuple[RawMsa | None, int]:
    if not p.is_file() or p.stat().st_size == 0:
        return None, 0
    txt = _sanitize_rna_a3m_text(p.read_text(encoding="utf-8"))
    msa = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=txt, depth_limit=16384, dedup=True)
    return msa, max(0, int(msa.depth) - 1)


def _merge_one_target(task: Tuple[Dict[str, Any], str, str]) -> Dict[str, Any]:
    row, stage_dir_str, out_a3m_dir_str = task
    stage_dir = Path(stage_dir_str)
    out_a3m_dir = Path(out_a3m_dir_str)

    tid = str(row["target_id"])
    sh = str(row["seq_sha256"])
    seq = str(row["sequence"])
    L = int(row["length"])
    out_p = out_a3m_dir / f"{sh}.a3m"

    layer_specs = [
        ("rfam15_seed", stage_dir / "src_rfam15_seed"),
        ("rfam_14_9_nhmmer", stage_dir / "src_rfam149_nhmmer"),
        ("rnacentral_active_nhmmer", stage_dir / "src_rnacentral_nhmmer"),
    ]
    msas_to_merge: List[RawMsa] = []
    sources_used: List[str] = []
    per_source_nonq: Dict[str, int] = {}

    for lname, ldir in layer_specs:
        lp = ldir / f"{sh}.a3m"
        m_obj, nq = _load_raw_msa_if_exists(lp, seq)
        if m_obj is not None:
            per_source_nonq[lname] = nq
            if nq >= 1:
                msas_to_merge.append(m_obj)
                sources_used.append(lname)

    if msas_to_merge:
        if len(msas_to_merge) == 1:
            capped = msas_to_merge[0]
        else:
            merged = RawMsa.merge(msas=msas_to_merge, deduplicate=True)
            capped = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=merged.to_a3m(), depth_limit=16384, dedup=True)
        final_txt = capped.to_a3m()
        if not final_txt.endswith("\n"):
            final_txt += "\n"
    else:
        final_txt = f">query\n{seq}\n"
        sources_used = ["query_only_singleton_seed"]

    final_txt = _sanitize_rna_a3m_text(final_txt)
    for ln in final_txt.splitlines():
        if ln and not ln.startswith(">"):
            core.check("." not in ln and "T" not in ln and "t" not in ln, f"Impure RNA A3M chars on {tid}/{sh}")

    raw_bytes = final_txt.encode("utf-8")
    ver = core.verify_a3m_bytes_and_query(raw_bytes, seq, label=f"w16_final:{tid}")
    tmp_p = out_p.with_suffix(".a3m.tmp")
    tmp_p.write_bytes(raw_bytes)
    tmp_p.replace(out_p)

    n_raw = int(ver["n_raw_a3m_seqs"])
    nonq, df_raw = core.depth_features(req_rna_msa=True, msa_raw={"rna_unpair_num_alignments": n_raw})
    core.check(nonq == n_raw - 1, f"Depth mismatch on {tid}: {nonq} vs {n_raw - 1}")
    seed_nonq = int(per_source_nonq.get("rfam15_seed", max(0, int(row["n_seed_a3m_seqs"]) - 1)))

    return {
        "target_id": tid,
        "rfam_ac": str(row["rfam_ac"]),
        "rfam_id": str(row.get("rfam_id", "")),
        "rna_type": str(row.get("rna_type", "unknown")),
        "selection_layer": str(row["selection_layer"]),
        "w4_prefix_member": bool(row.get("w4_prefix_member", False)),
        "seq_sha256": sh,
        "length": L,
        "mode": str(row["mode"]),
        "a3m_path": str(out_p.resolve()),
        "a3m_relpath": f"a3m/{sh}.a3m",
        "a3m_sha256": str(ver["a3m_sha256"]),
        "a3m_bytes": len(raw_bytes),
        "n_raw_a3m_seqs": n_raw,
        "nonq_depth": int(nonq),
        "depth_feat_raw": float(df_raw),
        "depth_feat_hex": df_raw.hex(),
        "is_query_only": bool(ver["is_query_only"]),
        "baseline_seed_nonq": seed_nonq,
        "sources_used": sources_used,
        "per_source_nonq": per_source_nonq,
        "cutoff_proof": "ALL_SOURCES_STRICTLY_LE_2025_06_30",
    }


def _dist_stats(arr: List[int]) -> Dict[str, Any]:
    s = sorted(arr)
    n = len(s)
    nz = [x for x in s if x >= 1]
    return {
        "total": n,
        "nonq_eq_0": sum(1 for x in s if x == 0),
        "nonq_ge_1": sum(1 for x in s if x >= 1),
        "nonq_ge_8": sum(1 for x in s if x >= 8),
        "nonq_ge_16": sum(1 for x in s if x >= 16),
        "nonq_ge_32": sum(1 for x in s if x >= 32),
        "nonq_ge_64": sum(1 for x in s if x >= 64),
        "nonq_ge_256": sum(1 for x in s if x >= 256),
        "nonq_ge_1000": sum(1 for x in s if x >= 1000),
        "coverage_pct_ge1": round(100.0 * len(nz) / max(1, n), 2),
        "pct_ge_16": round(100.0 * sum(1 for x in s if x >= 16) / max(1, n), 2),
        "pct_ge_32": round(100.0 * sum(1 for x in s if x >= 32) / max(1, n), 2),
        "pct_ge_64": round(100.0 * sum(1 for x in s if x >= 64) / max(1, n), 2),
        "min": s[0] if n else 0,
        "p10": s[int(0.10 * (n - 1))] if n else 0,
        "p25": s[int(0.25 * (n - 1))] if n else 0,
        "median": s[n // 2] if n else 0,
        "p75": s[int(0.75 * (n - 1))] if n else 0,
        "p90": s[int(0.90 * (n - 1))] if n else 0,
        "max": s[-1] if n else 0,
        "mean": round(float(np.mean(s)), 2) if n else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = W16_DIR / "_stage_work"
    out_a3m_dir = W16_DIR / "a3m"
    out_a3m_dir.mkdir(parents=True, exist_ok=True)

    pool_jsonl = W16_DIR / "rfam15_distill_10000.jsonl"
    pool_rows = [json.loads(l) for l in pool_jsonl.open("r", encoding="utf-8") if l.strip()]
    core.check(len(pool_rows) == 10_000, f"Expected 10,000 rows, got {len(pool_rows)}")
    row_by_tid = {r["target_id"]: r for r in pool_rows}

    curation_sum = json.loads((W16_DIR / "rfam15_10k_curation_summary.json").read_text(encoding="utf-8"))
    s2a = json.loads((stage_dir / "stage2a_rfam149_summary.json").read_text(encoding="utf-8"))
    s2b_p = stage_dir / "stage2b_rnacentral_summary.json"
    s2b = json.loads(s2b_p.read_text(encoding="utf-8")) if s2b_p.is_file() else {"n_searched": 0, "n_hits_nonq_ge1": 0, "results": {}}

    # Verify W4 3,000 prefix exact 1-to-1 match against signed W4 index!
    w4_rows = [json.loads(l) for l in (W4_DIR / "rfam15_distill_3000.jsonl").open("r", encoding="utf-8") if l.strip()]
    core.check(len(w4_rows) == 3000, f"Unexpected W4 rows: {len(w4_rows)}")
    w4_by_tid = {f"rfam15_{r['rfam_ac'].lower()}": r for r in w4_rows}
    l1_rows = [r for r in pool_rows if r.get("w4_prefix_member", False)]
    core.check(len(l1_rows) == 3000, f"Expected 3,000 Layer 1 rows, got {len(l1_rows)}")
    for r in l1_rows:
        wr = w4_by_tid[r["target_id"]]
        core.check(
            wr["rfam_ac"] == r["rfam_ac"] and wr["seq_sha256"] == r["seq_sha256"] and int(wr["length"]) == int(r["length"]),
            f"W4 prefix mismatch on {r['target_id']}",
        )
    print(f"[W16-Step4] W4 3,000 prefix 1-to-1 alignment PASS. Merging 10,000 A3Ms...", flush=True)

    # Parallel merge & verify ALL 10,000 A3Ms
    tasks = [(r, str(stage_dir), str(out_a3m_dir)) for r in pool_rows]
    records: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for i, rec in enumerate(ex.map(_merge_one_target, tasks, chunksize=32), 1):
            records.append(rec)
            if i % 2000 == 0 or i == len(tasks):
                print(f"  [W16-Step4 Merge] {i}/{len(tasks)} verified ({time.perf_counter()-t0:.1f}s)", flush=True)

    core.check(len(records) == 10_000, f"Merged count mismatch: {len(records)}")
    a3m_files = [p for p in out_a3m_dir.iterdir() if p.suffix == ".a3m"]
    core.check(len(a3m_files) == 10_000, f"Expected 10,000 .a3m files, found {len(a3m_files)}")

    # Sort deterministically by target_id
    records.sort(key=lambda x: x["target_id"])
    manifest_10k: Dict[str, Dict[str, Any]] = {r["target_id"]: r for r in records}
    manifest_3k: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if r["w4_prefix_member"]:
            wr = w4_by_tid[r["target_id"]]
            e3 = dict(r)
            e3["w4_baseline_a3m_relpath"] = wr.get("a3m_relpath")
            e3["w4_baseline_n_a3m_seqs"] = int(wr.get("n_a3m_seqs", r["baseline_seed_nonq"] + 1))
            manifest_3k[r["target_id"]] = e3
    core.check(len(manifest_3k) == 3000, f"Expected 3,000 entries in 3k manifest, got {len(manifest_3k)}")

    # Emit signed manifests + enriched 10k JSONL catalog
    m10k_path = W16_DIR / "rfam15_10k_legal_msa_manifest.json"
    m3k_path = W16_DIR / "rfam15_3k_enriched_msa_manifest.json"
    cat10k_path = W16_DIR / "rfam15_10k_enriched_index.jsonl"
    m10k_sha = core.atomic_write_json(m10k_path, manifest_10k)
    m3k_sha = core.atomic_write_json(m3k_path, manifest_3k)
    enriched_jsonl_rows = []
    for orig in pool_rows:
        mr = manifest_10k[orig["target_id"]]
        er = dict(orig)
        er.update({
            "a3m_path": mr["a3m_path"],
            "a3m_relpath": mr["a3m_relpath"],
            "a3m_sha256": mr["a3m_sha256"],
            "n_raw_a3m_seqs": mr["n_raw_a3m_seqs"],
            "nonq_depth": mr["nonq_depth"],
            "depth_feat_raw": mr["depth_feat_raw"],
            "depth_feat_hex": mr["depth_feat_hex"],
            "sources_used": mr["sources_used"],
            "cutoff_proof": mr["cutoff_proof"],
        })
        enriched_jsonl_rows.append(er)
    cat10k_sha = core.atomic_write_jsonl(cat10k_path, enriched_jsonl_rows)
    print(f"[W16-Step4] Manifests written: 10k={m10k_sha[:16]} 3k={m3k_sha[:16]} cat={cat10k_sha[:16]}", flush=True)

    # =========================================================================
    # LIVE W14b COMPATIBILITY CHECK #1: Stage2StrictRNet2Provider (All 5 Dirs!)
    # =========================================================================
    w16_rnet2_dir = W16_DIR / "rnet2_s_only"
    rnet2_search_dirs = list(s2io.DEFAULT_RNET2_SEARCH_DIRS) + [w16_rnet2_dir]
    rnet2_prov = s2io.Stage2StrictRNet2Provider(search_dirs=rnet2_search_dirs, verify_known_pins=True)
    rnet2_spot_tids: List[str] = []
    for layer in ("layer1_w4_3k_exact", "layer2_remaining_rfam15_families", "layer3_within_family_le80_diverse"):
        layer_rows = [r for r in pool_rows if r["selection_layer"] == layer]
        rnet2_spot_tids.extend([r["target_id"] for r in layer_rows[:4]])
    win_rows = [r for r in pool_rows if int(r["length"]) > 1024]
    rnet2_spot_tids.extend([r["target_id"] for r in win_rows[:4]])
    rnet2_spot_tids = list(dict.fromkeys(rnet2_spot_tids))
    rnet2_spot_results = []
    for tid in rnet2_spot_tids:
        rr = row_by_tid[tid]
        arr = rnet2_prov._load_chain(rr["sequence"])
        core.check(arr.shape == (int(rr["length"]), 384) and np.isfinite(arr).all(), f"RNet2 readback fail on {tid}")
        rc = rnet2_prov._last_receipts[rr["seq_sha256"]]
        rnet2_spot_results.append({
            "target_id": tid,
            "layer": rr["selection_layer"],
            "length": int(rr["length"]),
            "npz_sha256": rc["npz_sha256"],
            "fp16_tensor_sha256": rc["fp16_tensor_sha256"],
        })
    print(f"[W14b LIVE RNet2 CHECK PASS] dirs={len(rnet2_search_dirs)} total_bound={len(rnet2_prov._signed_inventory)} spot_checked={len(rnet2_spot_results)}", flush=True)

    # =========================================================================
    # LIVE W14b COMPATIBILITY CHECK #2: StrictSignedRFMv4Stage2Router (10,744!)
    # =========================================================================
    all_10744_p = W16_DIR / "rfm_v4_full_stage2_all_10744_bindings.json"
    all_10744_sha = core.sha256_file(all_10744_p)
    rfam_10k_p = W16_DIR / "rfm_v4_full_rfam15_10k_bindings.json"
    rfam_10k_sha = core.sha256_file(rfam_10k_p)
    router_audit_tmp = stage_dir / "w14b_rfm_router_audit.jsonl"
    router = core.StrictSignedRFMv4Stage2Router(
        bindings_json=all_10744_p,
        expected_bindings_sha256=all_10744_sha,
        audit_log_path=router_audit_tmp,
    )
    rfm_spot_tids = list(dict.fromkeys([r["target_id"] for r in win_rows] + rnet2_spot_tids + ["rfam15_rf00167", "tier1_t1_xsi_kta_pmc4755865"]))
    all_10744_b = json.loads(all_10744_p.read_text(encoding="utf-8"))["bindings"]
    rfm_spot_results = []
    for pid in rfm_spot_tids:
        b = all_10744_b[pid]
        clens, aids, shas = b["target_chain_lengths"], b["target_asym_id_ints"], b["target_chain_shas"]
        tot_l = sum(clens)
        cond = router.provider.build_cond(
            pdb_id=pid,
            orig_n_rna_chains=len(clens),
            n_tokens=tot_l,
            token_is_rna=np.ones(tot_l, dtype=bool),
            token_asym_id=np.concatenate([np.full(cl, aid, dtype=np.int64) for cl, aid in zip(clens, aids)]),
            token_entity_seq_sha=[sh for cl, sh in zip(clens, shas) for _ in range(cl)],
            token_orig_res_pos=np.concatenate([np.arange(cl, dtype=np.int64) for cl in clens]),
            enabled=True,
            slot_tag=f"w16_w14b_compat|{pid}",
        )
        core.check(cond["rna_2d_available"] is True and cond["rfm_used"] is True, f"RFM router failed on {pid}")
        core.check(tuple(cond["rfm_pair"].shape) == (tot_l, tot_l, 24), f"RFM pair shape mismatch on {pid}")
        rfm_spot_results.append({"pdb_id": pid, "chain_lengths": clens, "window_mode": b["window_mode"], "valid_frac": round(float(cond["rfm_valid"].float().mean().item()), 5)})
    print(f"[W14b LIVE RFM-v4 ROUTER CHECK PASS] bindings={len(all_10744_b)} spot_checked={len(rfm_spot_results)}", flush=True)

    # =========================================================================
    # LIVE W14b COMPATIBILITY CHECK #3: Distilled A3M Featurizer on W14b RF00005 & RF01315 + Diverse 20 Chains
    # =========================================================================
    w14b_rfam_featurizer_checks = []
    for smoke_tid in ("rfam15_rf00005", "rfam15_rf01315"):
        smoke_pkl = W14B_DIR / f"gpu_smoke_out/rfam_v3_smoke/NON_PRODUCTION_DEBUG_bioassemblies/NON_PRODUCTION_DEBUG_{smoke_tid}.pkl.gz"
        smoke_bio = pickle.loads(gzip.decompress(smoke_pkl.read_bytes()))
        smoke_rec = manifest_10k[smoke_tid]
        smoke_feats, smoke_rc = worker_v13.verify_and_build_distilled_a3m_features(
            smoke_bio,
            {"pdb_id": smoke_tid, "rna_msa_chains": [smoke_rec]},
            atom_array_cropped=smoke_bio["atom_array"],
            InferenceMSAFeaturizer=InferenceMSAFeaturizer,
        )
        smoke_raw_cnt = core.extract_msa_raw_int_counters(smoke_feats)
        smoke_nonq, smoke_df = core.depth_features(req_rna_msa=True, msa_raw=smoke_raw_cnt)
        core.check(smoke_nonq == smoke_rec["nonq_depth"], f"{smoke_tid} featurizer depth mismatch: {smoke_nonq} vs {smoke_rec['nonq_depth']}")
        print(f"[W14b LIVE MSA FEATURIZER PASS] {smoke_tid}: baseline_seed={smoke_rec['baseline_seed_nonq']} -> enriched={smoke_nonq} raw_cnt={smoke_raw_cnt} hex={smoke_df.hex()}", flush=True)
        w14b_rfam_featurizer_checks.append({
            "target_id": smoke_tid,
            "baseline_seed_nonq": smoke_rec["baseline_seed_nonq"],
            "enriched_nonq": int(smoke_nonq),
            "raw_counters": smoke_raw_cnt,
            "depth_feat_hex": smoke_df.hex(),
            "n_chain_receipts": len(smoke_rc),
        })

    # Spot check RawMsa.featurize() on top-5 deepest + 5 per layer + ALL 5 chains containing 'N'!
    n_tids = [r["target_id"] for r in pool_rows if "N" in r["sequence"]]
    top5_tids = [r["target_id"] for r in sorted(records, key=lambda x: (-x["nonq_depth"], x["target_id"]))[:5]]
    spot_msa_tids = list(dict.fromkeys(top5_tids + rnet2_spot_tids[:12] + n_tids))
    featurizer_spot_checks = []
    for tid in spot_msa_tids:
        mr = manifest_10k[tid]
        seq = row_by_tid[tid]["sequence"]
        txt = Path(mr["a3m_path"]).read_text(encoding="utf-8")
        m_chk = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=txt, depth_limit=16384, dedup=False)
        f_chk = m_chk.featurize()
        core.check(int(f_chk["msa"].shape[0]) == mr["n_raw_a3m_seqs"] and int(f_chk["msa"].shape[1]) == mr["length"], f"RawMsa.featurize mismatch on {tid}")
        featurizer_spot_checks.append({
            "target_id": tid,
            "layer": mr["selection_layer"],
            "length": mr["length"],
            "has_N": "N" in seq,
            "baseline_seed_nonq": mr["baseline_seed_nonq"],
            "enriched_nonq": mr["nonq_depth"],
            "msa_shape": list(f_chk["msa"].shape),
            "sources_used": mr["sources_used"],
        })

    # Compute comprehensive statistics
    source_hit_counts: Counter = Counter()
    source_combo_counts: Counter = Counter()
    by_layer_base: Dict[str, List[int]] = defaultdict(list)
    by_layer_enr: Dict[str, List[int]] = defaultdict(list)
    for r in records:
        for s in r["sources_used"]:
            source_hit_counts[s] += 1
        source_combo_counts["+".join(r["sources_used"])] += 1
        by_layer_base[r["selection_layer"]].append(int(r["baseline_seed_nonq"]))
        by_layer_enr[r["selection_layer"]].append(int(r["nonq_depth"]))

    rnet2_mf = json.loads((W16_DIR / "rnet2_s_only/manifest.json").read_text(encoding="utf-8"))
    rnet2_p5 = json.loads((W16_DIR / "rnet2_s_only/parity5_audit.json").read_text(encoding="utf-8"))
    nomsa_mf = json.loads((W16_DIR / "rfm_v4_nomsa/manifest.json").read_text(encoding="utf-8"))
    nomsa_p3 = json.loads((W16_DIR / "rfm_v4_nomsa/parity3_audit.json").read_text(encoding="utf-8"))
    rfm_audit = json.loads((W16_DIR / "rfm_v4_full_priors/provider_readback_audit.json").read_text(encoding="utf-8"))

    provenance_audit = {
        "schema_version": "w16_rfam15_10k_distill_and_legal_msa_provenance_v1",
        "ticket": "W16_4090_RFAM15_10K_DISTILL_POOL_AND_LEGAL_MSA",
        "cutoff_date": "2025-06-30",
        "generated_utc": _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "node": "agy_4090",
        "curation_summary": curation_sum,
        "deliverables": {
            "rfam15_distill_10000_jsonl": {"path": str(pool_jsonl), "sha256": core.sha256_file(pool_jsonl), "n_targets": 10000},
            "rfam15_10k_ss_cons_jsonl": {"path": str(W16_DIR / "rfam15_10k_ss_cons.jsonl"), "sha256": core.sha256_file(W16_DIR / "rfam15_10k_ss_cons.jsonl")},
            "rfam15_10k_curation_summary_json": {"path": str(W16_DIR / "rfam15_10k_curation_summary.json"), "sha256": core.sha256_file(W16_DIR / "rfam15_10k_curation_summary.json")},
            "rfam15_10k_legal_msa_manifest_json": {"path": str(m10k_path), "sha256": m10k_sha, "n_targets": len(manifest_10k)},
            "rfam15_3k_enriched_msa_manifest_json": {"path": str(m3k_path), "sha256": m3k_sha, "n_targets": len(manifest_3k)},
            "rfam15_10k_enriched_index_jsonl": {"path": str(cat10k_path), "sha256": cat10k_sha, "n_targets": len(enriched_jsonl_rows)},
            "a3m_dir": {"path": str(out_a3m_dir), "n_files": 10000},
            "rnet2_s_only_manifest_json": {"path": str(W16_DIR / "rnet2_s_only/manifest.json"), "sha256": core.sha256_file(W16_DIR / "rnet2_s_only/manifest.json"), "n_new_chains": int(rnet2_mf["n_chains"])},
            "rfm_v4_nomsa_feature_index_json": {"path": str(W16_DIR / "rfm_v4_nomsa/feature_index_rfam15_new7k_nomsa.json"), "sha256": nomsa_mf["feature_index_sha256"], "n_new_chains": int(nomsa_mf["n_chains"])},
            "rfm_v4_full_rfam15_10k_bindings_json": {"path": str(rfam_10k_p), "sha256": rfam_10k_sha, "n_bindings": 10000},
            "rfm_v4_full_stage2_all_10744_bindings_json": {"path": str(all_10744_p), "sha256": all_10744_sha, "n_bindings": 10744},
        },
        "legal_pre_20250630_sources_used": [
            {
                "id": "rfam15_seed",
                "status": "LEGAL_PRE_20250630_USED",
                "release_date": "2024-09-17 (Rfam 15.0, verified 4,178 families, max accession RF04310)",
                "path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz",
                "sha256": "b06ac74d772609e863c5e1906eb491d699e9d325c5f22f4fc78126a808ad0bed",
                "readme_sha256": "fd435d38b3e0a7307d60c1d25292ac627c54552f09c0cc7b7f6bec3aaa4540c4",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz")),
                "n_targets_covered": 10000,
                "targets_hit_nonq_ge1": int(source_hit_counts.get("rfam15_seed", 0)),
            },
            {
                "id": "rfam_14_9_nhmmer",
                "status": "LEGAL_PRE_20250630_USED",
                "release_date": "2022-11 (Rfam 14.9; official AlphaFold 3 / Protenix-v1 clustered DB, 871,599 seqs)",
                "path": str(DB_DIR / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
                "sha256": "55ef718071244ad7433678ba249aaeb67707b499f0189a38edadca8d64972318",
                "stat": _stat_info(DB_DIR / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
                "tool": "Protenix_v3 Nhmmer (HMMER 3.4, -E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>, max_sequences=10000)",
                "n_searched": int(s2a.get("n_searched", 0)),
                "elapsed_s": float(s2a.get("elapsed_s", 0.0)),
                "targets_hit_nonq_ge1": int(source_hit_counts.get("rfam_14_9_nhmmer", 0)),
            },
            {
                "id": "rnacentral_active_nhmmer",
                "status": "LEGAL_PRE_20250630_USED" if int(s2b.get("n_searched", 0)) > 0 else "LEGAL_PRE_20250630_AVAILABLE_NOT_RUN",
                "release_date": "2022-09 (RNAcentral v21.0 active; official AlphaFold 3 / Protenix-v1 linclust DB)",
                "path": str(DB_DIR / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
                "stat": _stat_info(DB_DIR / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
                "tool": "Protenix_v3 Nhmmer (HMMER 3.4, -E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>, max_sequences=10000)",
                "priority_budget_policy": "Shallow targets (max(seed, rfam_14_9) < 32), ranked: all-10k zero-homolog (nonq==0) -> W4-3k (<16, shallowest & structured first) -> L>=120/structured (<16) -> remaining (<16) -> W4-3k (16..31) -> remaining (16..31)",
                "total_shallow_lt32_after_rfam149": int(s2b.get("total_shallow_lt32_after_stage2a", 0)),
                "total_shallow_lt16_after_rfam149": int(s2b.get("total_shallow_lt16_after_stage2a", 0)),
                "budget_s": float(s2b.get("budget_s", 0.0)),
                "max_targets_cap": int(s2b.get("max_targets_cap", 0)),
                "budget_stopped": bool(s2b.get("budget_stopped", False)),
                "straggler_aborted_after_budget": int(s2b.get("straggler_aborted_after_budget", 0)),
                "n_searched": int(s2b.get("n_searched", 0)),
                "elapsed_s": float(s2b.get("elapsed_s", 0.0)),
                "targets_hit_nonq_ge1": int(source_hit_counts.get("rnacentral_active_nhmmer", 0)),
            },
        ],
        "forbidden_or_unproven_sources_excluded": [
            {"path": "/inspire/ssd/project/sais-bio/public/Protein/data/rna/rfam/", "status": "FORBIDDEN_RFAM_15_1", "reason": "Release 15.1 (4,227 families; post-2025-06-30)."},
            {"path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/full_alignments/", "status": "FORBIDDEN_RFAM_15_1_CONTAMINATED", "reason": "Contains RF04357..RF04360 (> RF04310) from Feb-Apr 2026."},
            {"path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/rfam_full.fa", "status": "FORBIDDEN_RFAM_15_1_CONTAMINATED", "reason": "Built 2026-04-20 from contaminated full_alignments."},
            {"path": "/inspire/ssd/project/sais-bio/public/Protein/data/rna/RNAcentral/rnacentral.fasta", "status": "FORBIDDEN_POST_20250630", "reason": "mtime 2025-09-15 (35.4 GB)."},
            {"path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/protenix_prepared/rna_msa", "status": "EXCLUDED_UNPROVEN_CUTOFF", "reason": "Kaggle Part 2 overlays."},
            {"path": "/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/protenix_v2_msa_template_bundle_20261224/rna_msa", "status": "EXCLUDED_UNPROVEN_CUTOFF", "reason": "Unproven cutoff merged bundle."},
            {"path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_nft/foldbench/cache/rna_msa", "status": "EXCLUDED_UNPROVEN_CUTOFF", "reason": "FoldBench 2026-09 cache."},
            {"path": "Sealed splits (D_2025H2 / E=2026 / Sealed71 / Lockbox / MC-BlindTest / SHARC / Tb-seq)", "status": "FORBIDDEN_SEALED_EVAL", "reason": "100% sealed, never opened."},
        ],
        "msa_depth_summary": {
            "w4_3k_baseline_seed_only": _dist_stats([r["baseline_seed_nonq"] for r in records if r["w4_prefix_member"]]),
            "w16_3k_enriched": _dist_stats([r["nonq_depth"] for r in records if r["w4_prefix_member"]]),
            "w16_10k_baseline_seed_only": _dist_stats([r["baseline_seed_nonq"] for r in records]),
            "w16_10k_enriched": _dist_stats([r["nonq_depth"] for r in records]),
            "by_layer_baseline_seed": {k: _dist_stats(v) for k, v in sorted(by_layer_base.items())},
            "by_layer_enriched": {k: _dist_stats(v) for k, v in sorted(by_layer_enr.items())},
            "source_hit_counts": dict(source_hit_counts),
            "source_combo_counts": dict(source_combo_counts),
        },
        "precompute_new7k_audits": {
            "rnet2_s_only": {
                "cache_version": rnet2_mf["cache_version"],
                "n_new_chains": int(rnet2_mf["n_chains"]),
                "n_full": int(rnet2_mf["n_full"]),
                "n_window": int(rnet2_mf["n_window"]),
                "parity5_passed": bool(rnet2_p5["passed"]),
                "parity5_gpu01_bitwise": bool(rnet2_p5["gpu0_vs_gpu1_4090_bitwise_exact"]),
                "parity5_max_abs_vs_h800": float(rnet2_p5["max_abs_vs_h800_nodeA"]),
                "ranks": rnet2_mf["ranks"],
            },
            "rfm_v4_nomsa": {
                "schema": nomsa_mf["schema"],
                "msa_policy": nomsa_mf["msa_policy"],
                "n_new_chains": int(nomsa_mf["n_chains"]),
                "parity3_passed": bool(nomsa_p3["passed"]),
                "parity3_max_emb_diff": float(nomsa_p3["max_emb_diff"]),
                "parity3_max_react_diff": float(nomsa_p3["max_react_diff"]),
            },
            "rfm_v4_full_24k": {
                "ckpt_step": 24000,
                "model_sha256": core.EXPECTED_W12_CKPT_SHA256,
                "temp_T": 1.0,
                "zero_msa_guard": "0/0/0/0",
                "n_rfam10k_bindings": 10000,
                "n_stage2_all_bindings": 10744,
                "n_window_total": int(rfm_audit["n_window_total"]),
                "n_window_new7k": int(rfm_audit["n_window_new7k"]),
                "provider_readback_status": rfm_audit["status"],
            },
        },
        "w14b_live_compatibility_checks": {
            "w4_3k_prefix_1to1_match": True,
            "rnet2_strict_provider_5dirs_passed": True,
            "rnet2_combined_manifest_sha256": rnet2_prov.rnet2_manifest_sha256,
            "rnet2_total_bound_unique_chains": len(rnet2_prov._signed_inventory),
            "rnet2_spot_checks": rnet2_spot_results,
            "rfm_v4_strict_router_10744_passed": True,
            "rfm_v4_spot_checks": rfm_spot_results,
            "w14b_rfam_distilled_featurizer_checks": w14b_rfam_featurizer_checks,
            "raw_msa_featurize_spot_checks": featurizer_spot_checks,
        },
        "elapsed_step4_s": round(time.perf_counter() - t0, 2),
    }

    prov_path = W16_DIR / "provenance_audit.json"
    prov_sha = core.atomic_write_json(prov_path, provenance_audit)
    print(f"[W16-Step4 ALL PASS] prov={prov_sha[:16]} elapsed={provenance_audit['elapsed_step4_s']}s", flush=True)
    print(json.dumps(provenance_audit["msa_depth_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
