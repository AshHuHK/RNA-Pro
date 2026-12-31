#!/usr/bin/env python3
"""Prepare deterministic disjoint Stage 0 shards for Node A (2xH800) and Node C (2xH800).

Reads Codex #2's verified 8,473 preview catalog (`work_codex2/phase0_346/preview/{catalog,folds}.jsonl`)
strictly read-only and outputs SHA-256 verified shards into `$HUB/phase0_full250630/stage0_shards/`:
  - `reusable_exact_rnapolis.jsonl`: PDBs whose chain-sequence multiset exactly matches existing RNApolis 0.11.5 annotations.
  - `shard_nodeA_even.jsonl` / `shard_nodeC_odd.jsonl`: Disjoint 50/50 split of all remaining PDBs (<=1500 ordered first!).
  - `rnet2_missing_for_nodeC.jsonl`: Missing unique RNA chains (<=1024 full + 1024..1500 right-aligned 1024/512 window).
  - `rfm_v4_missing_chains.jsonl`: Missing unique RNA chains (<=1500) vs existing 10,656-chain `nomsa_feature_cache`.
  - `rna_msa_index_v3_8473.json`: Unified RNA MSA map reusing `$RT/rna_msa/msas`.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
P346 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview"
RFM25 = ROOT / "work_rfmcofold_250630_20261225"
NOMSA_IDX = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa/feature_index_nomsa.json"
RNET2_DIR = HUB / "nodeA/rnet2_cache_w0_46/chains"
OUT = HUB / "phase0_full250630/stage0_shards"


def norm_rna(seq: str) -> str:
    return re.sub(r"[^ACGU]", "N", "".join(seq.upper().split()).replace("T", "U"))


def seq_sha(seq: str) -> str:
    return hashlib.sha256(norm_rna(seq).encode("ascii")).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    catalog = [json.loads(l) for l in (P346 / "catalog.jsonl").open() if l.strip()]
    folds = {json.loads(l)["pdb_id"].lower(): json.loads(l) for l in (P346 / "folds.jsonl").open() if l.strip()}
    assert len(catalog) == 8473, len(catalog)

    # 1. Load existing RNApolis 0.11.5 annotations (xray/em + nmr) and index by pdb_id -> sorted sequence multiset
    existing_ann: Dict[str, dict] = {}
    for src_p in (
        RFM25 / "phase0_corpus/recipeA_xray_em/annotated_full_assemblies.jsonl",
        RFM25 / "phase0_corpus/recipeA_nmr/annotated_nmr.jsonl",
    ):
        for ln in src_p.open():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            p = obj["pdb_id"].lower()
            seqs = sorted(norm_rna(c["sequence"]) for c in obj.get("chains", []) if c.get("sequence"))
            existing_ann[p] = {"source": str(src_p), "seqs": seqs}

    reusable = []
    to_annotate = []
    for rec in sorted(catalog, key=lambda r: (0 if r["rna_layout_len"] <= 1500 else 1, r["pdb_id"].lower())):
        p = rec["pdb_id"].lower()
        cat_seqs = sorted(norm_rna(c["sequence"]) for c in rec.get("rna_chains", []) if c.get("sequence"))
        ex = existing_ann.get(p)
        if ex is not None and ex["seqs"] == cat_seqs:
            reusable.append({"pdb_id": p, "source": ex["source"], "n_chains": len(cat_seqs), "rna_layout_len": rec["rna_layout_len"]})
        else:
            finfo = folds.get(p, {})
            dom = rec["domain"]
            nc = int(rec["n_rna_chains"])
            dom_type = ("pure_single" if nc == 1 else "pure_multi") if dom == "RNA" else ("rnp_single" if nc == 1 else "rnp_multi")
            to_annotate.append({
                "pdb_id": p,
                "mmcif_path": rec["cif_path"],
                "assembly_id": "1",
                "component_id": finfo.get("component", p),
                "domain_type": dom_type,
                "len_tier": "layout_le512" if rec["rna_layout_len"] <= 512 else ("layout_le1024" if rec["rna_layout_len"] <= 1024 else "layout_gt1024"),
                "mod_tier": "unmod",
                "rna_layout_len": rec["rna_layout_len"],
                "rfm_mode": rec.get("rfm", "off"),
                "release_date": rec["release_date"],
                "cif_sha256": rec["cif_sha256"],
            })

    # Split to_annotate into exact 50/50 interleaved shards (preserves <=1500-first balance on BOTH nodes!)
    shard_a = [r for i, r in enumerate(to_annotate) if i % 2 == 0]
    shard_c = [r for i, r in enumerate(to_annotate) if i % 2 == 1]

    # 2. Unique RNA chains across 8,473 -> RNet2 missing (<=1024 full + 1024..1500 window) & RFM-v4 missing features
    uniq_chains: Dict[str, str] = {}
    for rec in catalog:
        for ch in rec.get("rna_chains", []):
            s = norm_rna(ch["sequence"])
            sh = seq_sha(s)
            if sh not in uniq_chains:
                uniq_chains[sh] = s

    cached_rnet2 = {p.stem for p in RNET2_DIR.glob("*.npz")} if RNET2_DIR.is_dir() else set()
    nomsa_idx = json.loads(NOMSA_IDX.read_text()) if NOMSA_IDX.is_file() else {}
    nomsa_shas = set(nomsa_idx.keys())

    rnet2_missing = []
    rfm_missing = []
    len_buckets = Counter()
    for sh in sorted(uniq_chains):
        s = uniq_chains[sh]
        L = len(s)
        if L <= 1024:
            len_buckets["le1024"] += 1
            mode = "full"
            if sh not in cached_rnet2:
                rnet2_missing.append({"seq_sha256": sh, "length": L, "mode": mode, "sequence": s})
            if sh not in nomsa_shas:
                rfm_missing.append({"seq_sha256": sh, "length": L, "mode": mode, "sequence": s})
        elif L <= 1500:
            len_buckets["1025_1500_window"] += 1
            mode = "window_1024_512_right"
            rnet2_missing.append({"seq_sha256": sh, "length": L, "mode": mode, "sequence": s})
            if sh not in nomsa_shas:
                rfm_missing.append({"seq_sha256": sh, "length": L, "mode": mode, "sequence": s})
        else:
            len_buckets["gt1500_off"] += 1

    # 3. Unified RNA MSA index for all 8,473 unique chains
    rt_msa_raw = json.loads((RT / "rna_msa/rna_sequence_to_pdb_chains.json").read_text())
    rt_msa_by_sha: Dict[str, List[str]] = {}
    for raw_seq, chain_list in rt_msa_raw.items():
        sh = seq_sha(raw_seq)
        if sh not in rt_msa_by_sha:
            rt_msa_by_sha[sh] = list(chain_list)

    msa_index_v3 = {}
    msa_missing = 0
    for sh in sorted(uniq_chains):
        if sh in rt_msa_by_sha:
            msa_index_v3[sh] = rt_msa_by_sha[sh]
        else:
            msa_missing += 1

    def write_jsonl(path: Path, rows: List[dict]) -> str:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        return sha_file(path)

    shas = {
        "reusable_exact_rnapolis.jsonl": write_jsonl(OUT / "reusable_exact_rnapolis.jsonl", reusable),
        "shard_nodeA_even.jsonl": write_jsonl(OUT / "shard_nodeA_even.jsonl", shard_a),
        "shard_nodeC_odd.jsonl": write_jsonl(OUT / "shard_nodeC_odd.jsonl", shard_c),
        "rnet2_missing_for_nodeC.jsonl": write_jsonl(OUT / "rnet2_missing_for_nodeC.jsonl", rnet2_missing),
        "rfm_v4_missing_chains.jsonl": write_jsonl(OUT / "rfm_v4_missing_chains.jsonl", rfm_missing),
    }
    msa_p = OUT / "rna_msa_index_v3_8473.json"
    msa_p.write_text(json.dumps(msa_index_v3, sort_keys=True) + "\n", encoding="utf-8")
    shas["rna_msa_index_v3_8473.json"] = sha_file(msa_p)

    summary = {
        "catalog_total": len(catalog),
        "rnapolis_reusable_exact": len(reusable),
        "rnapolis_to_annotate_total": len(to_annotate),
        "shard_nodeA_even_total": len(shard_a),
        "shard_nodeA_even_le1500": sum(1 for r in shard_a if r["rna_layout_len"] <= 1500),
        "shard_nodeC_odd_total": len(shard_c),
        "shard_nodeC_odd_le1500": sum(1 for r in shard_c if r["rna_layout_len"] <= 1500),
        "unique_rna_chains_total": len(uniq_chains),
        "chain_length_buckets": dict(len_buckets),
        "rnet2_already_cached_le1024": len([sh for sh, s in uniq_chains.items() if len(s) <= 1024 and sh in cached_rnet2]),
        "rnet2_missing_for_nodeC_total": len(rnet2_missing),
        "rnet2_missing_le1024": sum(1 for r in rnet2_missing if r["mode"] == "full"),
        "rnet2_missing_1025_1500_window": sum(1 for r in rnet2_missing if r["mode"] != "full"),
        "rfm_v4_already_in_nomsa_cache": len([sh for sh, s in uniq_chains.items() if len(s) <= 1500 and sh in nomsa_shas]),
        "rfm_v4_missing_chains_le1500": len(rfm_missing),
        "rna_msa_covered_chains": len(msa_index_v3),
        "rna_msa_missing_chains": msa_missing,
        "sha256": shas,
    }
    (OUT / "stage0_shards_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
