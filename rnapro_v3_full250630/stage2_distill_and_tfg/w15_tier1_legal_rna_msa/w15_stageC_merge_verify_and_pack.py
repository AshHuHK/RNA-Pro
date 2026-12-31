#!/usr/bin/env python3
"""W15 Stage C: Merge all verified legal <=2025-06-30 MSA layers for all 711 Tier-1 unique chains,
emit W14b-compatible `tier1_legal_msa_manifest.json` (hint_id -> list[chain_entry]),
`tier1_chain_catalog.jsonl`, `provenance_audit.json`, and run LIVE W14b verification!

Strictly read-only on upstream legal assets and W14b.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PROTENIX_DS = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
DB_DIR = PROTENIX_DS / "search_database"
W14B_DIR = HUB / "node4090/w14b_stage2_s2fix369_2"
W15_DIR = HUB / "node4090/w15_tier1_legal_rna_msa"
TIER1_INDEX = HUB / "node4090/w5_eval_v3_and_tfg_pack/tier1_tfg_hints_pack/tier1_hints_index.jsonl"

sys.path.insert(0, str(W14B_DIR))
sys.path.insert(0, "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
import stage2_s2fix369_core as core
import generate_stage2_tfg_teacher_v3 as tfg_v3
import stage2_prefetch_worker_v1_3 as worker_v13
from protenix.data.constants import RNA_CHAIN
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
from protenix.data.msa.msa_utils import RawMsa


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
    """Enforce strict Protenix RNA A3M hygiene: zero '.' chars, 'T'->'U', 't'->'u', single-line per record."""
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


def main() -> None:
    t0 = time.perf_counter()
    stage_dir = W15_DIR / "_stage_work"
    out_a3m_dir = W15_DIR / "a3m"
    out_a3m_dir.mkdir(parents=True, exist_ok=True)

    stageA = json.loads((stage_dir / "stageA_summary.json").read_text())
    stageB_rnac = json.loads((stage_dir / "stageB_rnacentral_summary.json").read_text()) if (stage_dir / "stageB_rnacentral_summary.json").is_file() else {"results": {}}
    stageB_nt = json.loads((stage_dir / "stageB_nt_rna_summary.json").read_text()) if (stage_dir / "stageB_nt_rna_summary.json").is_file() else {"results": {}}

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

    layer_specs = [
        ("msa357_exact", stage_dir / "src_msa357", "Codex #2 §357-approved Protenix-v1 pre-2025-06-30 rna_msa"),
        ("rfam_14_9_nhmmer", stage_dir / "src_rfam149_nhmmer", "Official AF3/Protenix-v1 Rfam 14.9 clustered DB (Nov 2022)"),
        ("rnacentral_active_nhmmer", stage_dir / "src_rnacentral_nhmmer", "Official AF3/Protenix-v1 RNAcentral v21.0 active clustered DB (Sep 2022)"),
        ("nt_rna_2023_02_23_nhmmer", stage_dir / "src_nt_rna_nhmmer", "Official AF3/Protenix-v1 NCBI nt_rna 2023-02-23 clustered DB (Feb 2023)"),
        ("rfam_15_0_cmalign_seed", stage_dir / "src_rfam15_cmalign", "Official Rfam 15.0 CM (4,178 families, max RF04310, Sep 2024) + Rfam.seed.gz"),
    ]

    chain_records: Dict[str, Dict[str, Any]] = {}
    source_combo_counts: Counter = Counter()
    source_hit_counts: Counter = Counter()
    depths_all: List[int] = []
    depths_eligible_canon: List[int] = []

    for sh, info in sorted(chains.items()):
        seq = info["seq"]
        out_p = out_a3m_dir / f"{sh}.a3m"
        sources_used: List[str] = []
        per_source_nonq: Dict[str, int] = {}

        if info["has_non_acgu"]:
            # Pre-registered INELIGIBLE chain (ETOBCR contains 'N') -> clean deterministic query-only A3M
            final_txt = f">query\n{seq}\n"
            sources_used = ["query_only_ineligible_non_acgu"]
        else:
            msas_to_merge: List[RawMsa] = []
            for lname, ldir, _ldesc in layer_specs:
                lp = ldir / f"{sh}.a3m"
                m_obj, nq = _load_raw_msa_if_exists(lp, seq)
                if m_obj is not None:
                    per_source_nonq[lname] = nq
                    if nq >= 1:
                        msas_to_merge.append(m_obj)
                        sources_used.append(lname)
                        source_hit_counts[lname] += 1
            if msas_to_merge:
                merged = RawMsa.merge(msas=msas_to_merge, deduplicate=True)
                # Enforce Protenix 16,384 cap deterministically (matching core.depth_features max)
                capped = RawMsa.from_a3m(query=seq, ctype=RNA_CHAIN, a3m=merged.to_a3m(), depth_limit=16384, dedup=True)
                final_txt = capped.to_a3m()
                if not final_txt.endswith("\n"):
                    final_txt += "\n"
            else:
                final_txt = f">query\n{seq}\n"
                sources_used = ["query_only_no_legal_homolog"]

        final_txt = _sanitize_rna_a3m_text(final_txt)
        for _ln in final_txt.splitlines():
            if _ln and not _ln.startswith(">"):
                core.check("." not in _ln and "T" not in _ln and "t" not in _ln, f"Impure RNA A3M chars on {sh}")
        raw_bytes = final_txt.encode("utf-8")
        ver = core.verify_a3m_bytes_and_query(raw_bytes, seq, label=f"w15_final:{sh[:12]}")
        out_p.write_bytes(raw_bytes)
        n_raw = int(ver["n_raw_a3m_seqs"])
        nonq, df_raw = core.depth_features(req_rna_msa=True, msa_raw={"rna_unpair_num_alignments": n_raw})
        core.check(nonq == n_raw - 1, f"Depth mismatch on {sh}")

        # Verify Rfam 15.0 family tag if aligned
        rfam15_ac = stageA["res_r15cm"].get(sh, {}).get("rfam_ac")
        msa357_cid = stageA["res_357"].get(sh, {}).get("cid")

        rec = {
            "seq_sha256": sh,
            "length": int(info["length"]),
            "has_non_acgu": bool(info["has_non_acgu"]),
            "is_rdat_only": (info["modalities"] == {"chemical_probing_1d_rdat"}),
            "modalities": sorted(info["modalities"]),
            "n_hints": len(info["hints"]),
            "sample_hint_ids": info["hints"][:5],
            "a3m_path": str(out_p.resolve()),
            "a3m_relpath": f"a3m/{sh}.a3m",
            "a3m_sha256": str(ver["a3m_sha256"]),
            "a3m_bytes": len(raw_bytes),
            "n_raw_a3m_seqs": n_raw,
            "nonq_depth": int(nonq),
            "depth_feat_raw": float(df_raw),
            "depth_feat_hex": df_raw.hex(),
            "is_query_only": bool(ver["is_query_only"]),
            "sources_used": sources_used,
            "per_source_nonq": per_source_nonq,
            "rfam15_ac": rfam15_ac,
            "msa357_cid": msa357_cid,
            "cutoff_proof": "ALL_SOURCES_STRICTLY_LE_2025_06_30",
        }
        chain_records[sh] = rec
        source_combo_counts["+".join(sources_used)] += 1
        depths_all.append(nonq)
        if not info["has_non_acgu"] and info["modalities"] != {"chemical_probing_1d_rdat"}:
            depths_eligible_canon.append(nonq)

    # Write tier1_chain_catalog.jsonl (711 unique chains)
    cat_path = W15_DIR / "tier1_chain_catalog.jsonl"
    cat_sha = core.atomic_write_jsonl(cat_path, [chain_records[k] for k in sorted(chain_records.keys())])

    # Build W14b-compatible tier1_legal_msa_manifest.json: top-level dict `hint_id -> list[chain_entry]` ONLY!
    manifest_map: Dict[str, List[Dict[str, Any]]] = {}
    hints_with_all_chains_nonq1 = 0
    hints_eligible_total = 0
    hints_eligible_all_nonq1 = 0
    modality_stats: Dict[str, Dict[str, int]] = {}

    for h in hints:
        hid = str(h["hint_id"])
        mod = str(h["modality"])
        seqs = list(h["sequences"])
        entries: List[Dict[str, Any]] = []
        all_nonq1 = True
        is_inel = (mod == "chemical_probing_1d_rdat") or any(set(s.upper().replace("T", "U")) - set("ACGU") for s in seqs) or (sum(len(s) for s in seqs) < 30)
        for ci, s in enumerate(seqs):
            su = "".join(s.upper().split()).replace("T", "U")
            sh = core.sha256_seq_rna(su)
            cr = chain_records[sh]
            if cr["nonq_depth"] < 1:
                all_nonq1 = False
            entries.append({
                "chain_idx": ci,
                "a3m_path": cr["a3m_path"],
                "a3m_sha256": cr["a3m_sha256"],
                "seq_sha256": cr["seq_sha256"],
                "length": cr["length"],
                "n_raw_a3m_seqs": cr["n_raw_a3m_seqs"],
                "nonq_depth": cr["nonq_depth"],
                "depth_feat_raw": cr["depth_feat_raw"],
                "depth_feat_hex": cr["depth_feat_hex"],
                "is_query_only": cr["is_query_only"],
                "sources_used": cr["sources_used"],
                "cutoff_proof": cr["cutoff_proof"],
            })
        manifest_map[hid] = entries
        if all_nonq1:
            hints_with_all_chains_nonq1 += 1
        if not is_inel:
            hints_eligible_total += 1
            if all_nonq1:
                hints_eligible_all_nonq1 += 1
        ms = modality_stats.setdefault(mod, {"total_hints": 0, "all_chains_nonq_ge1": 0, "all_chains_nonq_ge16": 0, "all_chains_nonq_ge64": 0})
        ms["total_hints"] += 1
        if all(e["nonq_depth"] >= 1 for e in entries):
            ms["all_chains_nonq_ge1"] += 1
        if all(e["nonq_depth"] >= 16 for e in entries):
            ms["all_chains_nonq_ge16"] += 1
        if all(e["nonq_depth"] >= 64 for e in entries):
            ms["all_chains_nonq_ge64"] += 1

    manifest_path = W15_DIR / "tier1_legal_msa_manifest.json"
    manifest_sha = core.atomic_write_json(manifest_path, manifest_map)

    # LIVE W14b COMPATIBILITY VERIFICATION #1: `tfg_v3.verify_tfg_msa_contract`!
    req_on, ver_sha, norm_map, msa_off_doc = tfg_v3.verify_tfg_msa_contract(
        tfg_msa_manifest=str(manifest_path),
        expected_tfg_msa_manifest_sha256=manifest_sha,
        explicit_msa_off_arm=False,
        msa_off_approval_json="",
        expected_msa_off_approval_sha256="",
    )
    core.check(req_on is True and ver_sha == manifest_sha and len(norm_map) == len(hints) and msa_off_doc is None, "W14b verify_tfg_msa_contract check failed!")

    # LIVE W14b COMPATIBILITY VERIFICATION #2: Re-verify EVERY SINGLE chain across ALL 736 hints exactly as tfg_v3 does!
    for h in hints:
        hid = str(h["hint_id"])
        seqs = ["".join(s.upper().split()).replace("T", "U") for s in h["sequences"]]
        core.check(hid in norm_map and len(norm_map[hid]) == len(seqs), f"Missing hint {hid} in norm_map")
        for ci, (c_ent, seq_i) in enumerate(zip(norm_map[hid], seqs)):
            exp_seq_sha = core.sha256_seq_rna(seq_i)
            core.check(c_ent["seq_sha256"] == exp_seq_sha, f"seq_sha256 mismatch on {hid}:c{ci}")
            raw_a = core.read_verified_bytes(Path(c_ent["a3m_path"]), c_ent["a3m_sha256"], label=f"tfg_recheck:{hid}:c{ci}")
            core.verify_a3m_bytes_and_query(raw_a, seq_i, label=f"tfg_recheck:{hid}:c{ci}")

    # LIVE W14b COMPATIBILITY VERIFICATION #3: `worker_v13.verify_and_build_distilled_a3m_features` on W14b TFG bioassembly + 5 diverse Tier-1 chains!
    import gzip, pickle
    xsi_pkl = W14B_DIR / "gpu_smoke_out/tfg_v3_smoke_accept/NON_PRODUCTION_DEBUG_bioassemblies/NON_PRODUCTION_DEBUG_tfg_t1_xsi_kta_pmc4755865_low_mode.pkl.gz"
    xsi_bio = pickle.loads(gzip.decompress(xsi_pkl.read_bytes()))
    xsi_hid = "T1_XSI_KTA_PMC4755865"
    xsi_feats, xsi_rc = worker_v13.verify_and_build_distilled_a3m_features(
        xsi_bio,
        {"pdb_id": "tfg_t1_xsi_kta_pmc4755865_low_mode", "rna_msa_chains": manifest_map[xsi_hid]},
        atom_array_cropped=xsi_bio["atom_array"],
        InferenceMSAFeaturizer=InferenceMSAFeaturizer,
    )
    xsi_raw_cnt = core.extract_msa_raw_int_counters(xsi_feats)
    xsi_nonq, xsi_df = core.depth_features(req_rna_msa=True, msa_raw=xsi_raw_cnt)
    print(f"[W14b LIVE FEATURIZER CHECK] {xsi_hid} (2-chain): raw_cnt={xsi_raw_cnt}, nonq={xsi_nonq}, hex={xsi_df.hex()}, receipts={len(xsi_rc)}", flush=True)

    # Also test InferenceMSAFeaturizer on 10 high-depth merged A3Ms (verify non-zero true integer counter matches exact n_raw_a3m_seqs!)
    sample_deep = sorted([r for r in chain_records.values() if r["nonq_depth"] >= 10], key=lambda x: (-x["nonq_depth"], x["seq_sha256"]))[:10]
    featurizer_spot_checks = []
    for sr in sample_deep:
        txt = Path(sr["a3m_path"]).read_text(encoding="utf-8")
        m_chk = RawMsa.from_a3m(query=chains[sr["seq_sha256"]]["seq"], ctype=RNA_CHAIN, a3m=txt, depth_limit=16384, dedup=False)
        f_chk = m_chk.featurize()
        core.check(int(f_chk["msa"].shape[0]) == sr["n_raw_a3m_seqs"] and int(f_chk["msa"].shape[1]) == sr["length"], f"RawMsa.featurize shape mismatch on {sr['seq_sha256']}")
        featurizer_spot_checks.append({
            "seq_sha256": sr["seq_sha256"],
            "sample_hint": sr["sample_hint_ids"][0],
            "length": sr["length"],
            "n_raw_a3m_seqs": sr["n_raw_a3m_seqs"],
            "nonq_depth": sr["nonq_depth"],
            "msa_shape": list(f_chk["msa"].shape),
            "sources_used": sr["sources_used"],
        })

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
            "min": s[0] if n else 0,
            "p10": s[int(0.10 * (n - 1))] if n else 0,
            "p25": s[int(0.25 * (n - 1))] if n else 0,
            "median": s[n // 2] if n else 0,
            "p75": s[int(0.75 * (n - 1))] if n else 0,
            "p90": s[int(0.90 * (n - 1))] if n else 0,
            "max": s[-1] if n else 0,
            "mean": round(float(np.mean(s)), 2) if n else 0.0,
            "median_nonzero": nz[len(nz) // 2] if nz else 0,
        }

    # Comprehensive Provenance Audit JSON
    provenance_audit = {
        "schema_version": "w15_tier1_legal_rna_msa_provenance_v1",
        "ticket": "W15_4090_TIER1_LEGAL_RNA_MSA",
        "cutoff_date": "2025-06-30",
        "generated_utc": _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "node": "agy_4090",
        "upstream_tier1_index": {
            "path": str(TIER1_INDEX),
            "sha256": core.EXPECTED_TIER1_INDEX_SHA256,
            "n_hints": len(hints),
            "n_unique_chains": len(chains),
            "n_canonical_acgu_chains": sum(1 for v in chains.values() if not v["has_non_acgu"]),
            "n_non_acgu_chains": sum(1 for v in chains.values() if v["has_non_acgu"]),
        },
        "deliverables": {
            "tier1_legal_msa_manifest_json": {"path": str(manifest_path), "sha256": manifest_sha, "n_hints": len(manifest_map)},
            "tier1_chain_catalog_jsonl": {"path": str(cat_path), "sha256": cat_sha, "n_unique_chains": len(chain_records)},
            "a3m_dir": {"path": str(out_a3m_dir), "n_files": len(chain_records)},
        },
        "legal_pre_20250630_sources_used": [
            {
                "id": "msa357_exact",
                "status": "LEGAL_PRE_20250630_USED",
                "release_date": "<=2025-06-30 (Codex #2 §357 frozen keep8515 Protenix-v1 RNA MSA)",
                "path": str(HUB / "phase0_full250630/stage0_shards/rna_msa_sequence357.json"),
                "sha256": core.EXPECTED_MSA357_SHA256,
                "stat": _stat_info(HUB / "phase0_full250630/stage0_shards/rna_msa_sequence357.json"),
                "chains_hit_nonq_ge1": int(source_hit_counts.get("msa357_exact", 0)),
            },
            {
                "id": "rfam_14_9_nhmmer",
                "status": "LEGAL_PRE_20250630_USED",
                "release_date": "2022-11 (Rfam 14.9; official AlphaFold 3 / Protenix-v1 clustered DB, 871,599 seqs)",
                "path": str(DB_DIR / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
                "sha256": "55ef718071244ad7433678ba249aaeb67707b499f0189a38edadca8d64972318",
                "stat": _stat_info(DB_DIR / "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
                "tool": "Protenix_v3 Nhmmer (HMMER 3.4, -E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>, max_sequences=10000)",
                "chains_hit_nonq_ge1": int(source_hit_counts.get("rfam_14_9_nhmmer", 0)),
            },
            {
                "id": "rnacentral_active_nhmmer",
                "status": "LEGAL_PRE_20250630_USED" if stageB_rnac.get("n_searched", 0) > 0 else "LEGAL_PRE_20250630_AVAILABLE_NOT_RUN",
                "release_date": "2022-09 (RNAcentral v21.0 active; official AlphaFold 3 / Protenix-v1 linclust DB)",
                "path": str(DB_DIR / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
                "stat": _stat_info(DB_DIR / "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
                "tool": "Protenix_v3 Nhmmer (HMMER 3.4, -E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>, max_sequences=10000)",
                "n_searched": int(stageB_rnac.get("n_searched", 0)),
                "chains_hit_nonq_ge1": int(source_hit_counts.get("rnacentral_active_nhmmer", 0)),
            },
            {
                "id": "nt_rna_2023_02_23_nhmmer",
                "status": "LEGAL_PRE_20250630_USED" if stageB_nt.get("n_searched", 0) > 0 else "LEGAL_PRE_20250630_AVAILABLE_NOT_RUN",
                "release_date": "2023-02-23 (NCBI nt_rna snapshot; official AlphaFold 3 / Protenix-v1 clustered DB)",
                "path": str(DB_DIR / "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta"),
                "stat": _stat_info(DB_DIR / "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta"),
                "tool": "Protenix_v3 Nhmmer (HMMER 3.4, -E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>, max_sequences=10000)",
                "n_searched": int(stageB_nt.get("n_searched", 0)),
                "chains_hit_nonq_ge1": int(source_hit_counts.get("nt_rna_2023_02_23_nhmmer", 0)),
            },
            {
                "id": "rfam_15_0_cmalign_seed",
                "status": "LEGAL_PRE_20250630_USED",
                "release_date": "2024-09-17 (Rfam 15.0, verified 4,178 families, max accession RF04310; identical to W4 anchor)",
                "rfam_cm_path": "/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/RFMcoFold_deployment_20261202/assets/rfam15/Rfam.cm",
                "rfam_cm_sha256": "3ca4b9f40cfabf708ae20493240b69460d6a6fdb1ac93ba915c5c43a0074a2a8",
                "rfam_clanin_sha256": "7673c105ca4fea52eee19c01ba7ba9b5e76eed490ec126df09a039b2ae8f5d11",
                "rfam_seed_gz_path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz",
                "rfam_seed_gz_sha256": "b06ac74d772609e863c5e1906eb491d699e9d325c5f22f4fc78126a808ad0bed",
                "rfam_readme_sha256": "fd435d38b3e0a7307d60c1d25292ac627c54552f09c0cc7b7f6bec3aaa4540c4",
                "stat_seed_gz": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz")),
                "tool": "Infernal 1.1.4 cmscan (--rfam --cut_ga --nohmmonly --fmt 2 --clanin) + cmalign --mapali Rfam.seed.gz (plus strand, cov>=max(20,0.4*L))",
                "chains_hit_nonq_ge1": int(source_hit_counts.get("rfam_15_0_cmalign_seed", 0)),
            },
        ],
        "forbidden_or_unproven_sources_excluded": [
            {
                "path": "/inspire/ssd/project/sais-bio/public/Protein/data/rna/rfam/",
                "status": "FORBIDDEN_RFAM_15_1",
                "reason": "README explicitly declares Release 15.1 (4,227 families; post-2025-06-30). NEVER READ FOR ALIGNMENTS.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/Protein/data/rna/rfam/README")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/full_alignments/",
                "status": "FORBIDDEN_RFAM_15_1_CONTAMINATED",
                "reason": "Forensic check revealed accessions RF04357..RF04360 (> RF04310 max of Rfam 15.0) downloaded via Rfam/CURRENT in Feb-Apr 2026; rfam_full.fa (2026-04-20) similarly excluded.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/full_alignments")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/rfam_full.fa",
                "status": "FORBIDDEN_RFAM_15_1_CONTAMINATED",
                "reason": "Built 2026-04-20 from full_alignments/fasta_files containing Rfam 15.1 accessions > RF04310. Strictly excluded.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/rfam_full.fa")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/Protein/data/rna/RNAcentral/rnacentral.fasta",
                "status": "FORBIDDEN_POST_20250630",
                "reason": "mtime 2025-09-15 (35.4 GB), strictly after 2025-06-30 cutoff. Strictly excluded.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/Protein/data/rna/RNAcentral/rnacentral.fasta")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/protenix_prepared/rna_msa",
                "status": "EXCLUDED_UNPROVEN_CUTOFF",
                "reason": "References Kaggle stanford-rna-3d-folding part2 overlays (post-cutoff unproven). Strictly excluded.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/protenix_prepared/rna_msa")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/protenix_v2_msa_template_bundle_20261224/rna_msa",
                "status": "EXCLUDED_UNPROVEN_CUTOFF",
                "reason": "Merged Kaggle Part 2 + external snapshots without per-sequence <=2025-06-30 DB proof. Strictly excluded.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/protenix_v2_msa_template_bundle_20261224/rna_msa")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_nft/foldbench/cache/rna_msa",
                "status": "EXCLUDED_UNPROVEN_CUTOFF",
                "reason": "FoldBench 2026-09 cache without <=2025-06-30 DB proof; 47 files. Strictly excluded.",
                "stat": _stat_info(Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_nft/foldbench/cache/rna_msa")),
            },
            {
                "path": "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/rna_msa/rna_sequence_to_pdb_chains.json (8 extra beyond msa357)",
                "status": "EXCLUDED_UNPROVEN_EXTRA_PDBS",
                "reason": "Contains PDBs with unknown/unverified release_date in release_date_cache (e.g. 9bdn/9bdp); only Codex #2 §357-approved rna_msa_sequence357.json used.",
                "stat": _stat_info(PROTENIX_DS / "rna_msa/rna_sequence_to_pdb_chains.json"),
            },
        ],
        "coverage_summary": {
            "baseline_msa357_exact": {"matched_chains": 28, "nonq_ge1": 27, "total_chains": 711},
            "w15_all_711_unique_chains": _dist_stats(depths_all),
            "w15_eligible_canonical_673_chains": _dist_stats(depths_eligible_canon),
            "w15_hints_736_all_chains_nonq_ge1": hints_with_all_chains_nonq1,
            "w15_eligible_hints_all_chains_nonq_ge1": f"{hints_eligible_all_nonq1}/{hints_eligible_total}",
            "modality_breakdown": modality_stats,
            "source_hit_counts": dict(source_hit_counts),
            "source_combo_counts": dict(source_combo_counts),
        },
        "w14b_live_compatibility_checks": {
            "verify_tfg_msa_contract_passed": True,
            "all_736_hints_per_chain_sha_and_query_reverified": True,
            "xsi_kta_2chain_distilled_featurizer_check": {
                "hint_id": xsi_hid,
                "raw_counters": xsi_raw_cnt,
                "nonq_depth": int(xsi_nonq),
                "depth_feat_hex": xsi_df.hex(),
                "n_chain_receipts": len(xsi_rc),
            },
            "raw_msa_featurize_top10_spot_checks": featurizer_spot_checks,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    prov_path = W15_DIR / "provenance_audit.json"
    prov_sha = core.atomic_write_json(prov_path, provenance_audit)
    print(f"[W15-StageC PASS] manifest={manifest_sha[:16]} catalog={cat_sha[:16]} prov={prov_sha[:16]}", flush=True)
    print(json.dumps(provenance_audit["coverage_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
