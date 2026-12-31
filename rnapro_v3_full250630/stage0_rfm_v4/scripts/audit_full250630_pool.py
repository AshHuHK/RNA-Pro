#!/usr/bin/env python3
"""Phase 0 Route-B Read-Only Audit of the Full <= 2025-06-30 RNA/RNP/MIXED Universe.

Strictly read-only on all upstream files. NEVER touches D_2025H2, E=2026, Sealed71,
Lockbox, MC-BlindTest, or Rfam 15.1. Outputs deterministic SHA-256 verified Phase 0 audit
into `$HUB/phase0_full250630/`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT / "work_protenix_v1_0630_20261226"
IV3 = ROOT / "work_node4090_rnapro_v2/inner_val_v3"
TIME_TSV = ROOT / "group_sync_20261218/work_codex2/v1_clean_rules_257/time257.tsv"
RFM25 = ROOT / "work_rfmcofold_250630_20261225"
OUT = HUB / "phase0_full250630"

CUTOFF = "2025-06-30"
SUBSTANTIVE_REV_KEYWORDS = (
    "atomic coordinates",
    "coordinate",
    "polymer",
    "sequence",
    "assembly",
    "structure",
    "refinement",
    "entity",
    "monomer",
    "symmetry",
    "remediation",
    "ligand",
    "non-polymer",
    "derived calculations",
)


def norm_rna(seq: str) -> str:
    return re.sub(r"[^ACGU]", "N", "".join(seq.upper().split()).replace("T", "U"))


def seq_sha(seq: str) -> str:
    return hashlib.sha256(norm_rna(seq).encode("ascii")).hexdigest()


def parse_cif_revision_and_dates(pdb_and_cif: Tuple[str, str]) -> Dict[str, Any]:
    pdb, cif_str = pdb_and_cif
    cif = Path(cif_str)
    out: Dict[str, Any] = {
        "pdb_id": pdb,
        "cif_exists": cif.is_file(),
        "bio_pkl_exists": (RT / "mmcif_bioassembly" / f"{pdb}.pkl.gz").is_file(),
        "release_date": "",
        "last_rev_date": "",
        "post_cutoff_revs": [],
        "post_cutoff_groups": [],
        "post_cutoff_types": [],
        "metadata_only_post_cutoff": None,
        "has_poly_rna": False,
        "is_obsolete": False,
    }
    if not cif.is_file():
        return out

    # Lightweight fast line-scan for audit revision & entity_poly tables (no full atom parse!)
    rev_dates: Dict[str, str] = {}
    rev_groups: Dict[str, List[str]] = defaultdict(list)
    rev_types: Dict[str, List[str]] = defaultdict(list)
    in_loop = False
    cols: List[str] = []
    mode = None

    def flush_row(tokens: List[str], cur_mode: str, cur_cols: List[str]) -> None:
        if len(tokens) < len(cur_cols):
            return
        row = dict(zip(cur_cols, tokens))
        if cur_mode == "rev_hist":
            ord_id = row.get("_pdbx_audit_revision_history.ordinal", "")
            dt = row.get("_pdbx_audit_revision_history.revision_date", "")
            if ord_id and dt:
                rev_dates[ord_id] = dt
        elif cur_mode == "rev_group":
            ord_id = row.get("_pdbx_audit_revision_group.revision_ordinal", "")
            grp = row.get("_pdbx_audit_revision_group.group", "")
            if ord_id and grp:
                rev_groups[ord_id].append(grp)
        elif cur_mode == "rev_details":
            ord_id = row.get("_pdbx_audit_revision_details.revision_ordinal", "")
            tp = row.get("_pdbx_audit_revision_details.type", "")
            if ord_id and tp:
                rev_types[ord_id].append(tp)

    import shlex
    try:
        with cif.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    if s.startswith("#"):
                        in_loop = False
                        cols = []
                        mode = None
                    continue
                if s.startswith("_atom_site."):
                    # Stop before coordinates!
                    break
                if "polyribonucleotide" in s:
                    out["has_poly_rna"] = True
                if s.startswith("_pdbx_database_status.status_code") and "OBS" in s:
                    out["is_obsolete"] = True
                if s == "loop_":
                    in_loop = True
                    cols = []
                    mode = None
                    continue
                if s.startswith("_"):
                    parts = s.split(None, 1)
                    k = parts[0]
                    if in_loop and not mode and len(parts) == 1:
                        cols.append(k)
                        continue
                    if in_loop and mode is None and len(parts) > 1:
                        in_loop = False
                        cols = []
                    if not in_loop and len(parts) == 2:
                        val = parts[1].strip().strip("'\"")
                        if k == "_pdbx_audit_revision_history.revision_date":
                            rev_dates["1"] = val
                        elif k == "_pdbx_audit_revision_group.group":
                            rev_groups["1"].append(val)
                        elif k == "_pdbx_audit_revision_details.type":
                            rev_types["1"].append(val)
                    continue
                if in_loop and cols:
                    if mode is None:
                        c0 = cols[0]
                        if c0.startswith("_pdbx_audit_revision_history."):
                            mode = "rev_hist"
                        elif c0.startswith("_pdbx_audit_revision_group."):
                            mode = "rev_group"
                        elif c0.startswith("_pdbx_audit_revision_details."):
                            mode = "rev_details"
                        else:
                            mode = "skip"
                    if mode != "skip":
                        try:
                            toks = shlex.split(s)
                        except ValueError:
                            toks = s.split()
                        flush_row(toks, mode, cols)
    except Exception as exc:
        out["parse_error"] = str(exc)
        return out

    if rev_dates:
        # Sort by integer ordinal if possible
        def ord_key(x: str) -> Tuple[int, str]:
            return (int(x), x) if x.isdigit() else (999999, x)

        ordered = sorted(rev_dates.items(), key=lambda kv: ord_key(kv[0]))
        out["release_date"] = ordered[0][1]
        out["last_rev_date"] = max(v for _, v in ordered)
        post = [(o, d) for o, d in ordered if d > CUTOFF]
        out["post_cutoff_revs"] = post
        p_grps: List[str] = []
        p_tps: List[str] = []
        for o, _ in post:
            p_grps.extend(rev_groups.get(o, []))
            p_tps.extend(rev_types.get(o, []))
        out["post_cutoff_groups"] = sorted(set(p_grps))
        out["post_cutoff_types"] = sorted(set(p_tps))
        if not post:
            out["metadata_only_post_cutoff"] = True
        else:
            joined = " | ".join(p_grps + p_tps).lower()
            has_sub = any(kw in joined for kw in SUBSTANTIVE_REV_KEYWORDS)
            out["metadata_only_post_cutoff"] = (not has_sub) and bool(p_grps or p_tps)
    return out


def load_jsonl_by_pdb(path: Path) -> Dict[str, dict]:
    d: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            p = obj["pdb_id"].lower()
            d[p] = obj
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    inner = load_jsonl_by_pdb(IV3 / "inner_train.jsonl")
    f0 = load_jsonl_by_pdb(IV3 / "f0_dev_screen.jsonl")
    f1 = load_jsonl_by_pdb(IV3 / "f1_locked_confirm.jsonl")
    f2 = load_jsonl_by_pdb(IV3 / "f2_rank_fit.jsonl")
    train_abc = load_jsonl_by_pdb(V1 / "manifests/train_abc_250630.jsonl")

    clean7413 = set(inner) | set(f0) | set(f1) | set(f2)
    assert len(clean7413) == 7413, len(clean7413)
    assert len(train_abc) == 7938, len(train_abc)

    time_rows: Dict[str, dict] = {}
    with TIME_TSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            time_rows[r["pdb"].lower()] = r

    # Exact 8,373 historical PDB union (matching build_rfm_v3_clean_nomsa.py:340-376)
    rel_dates_raw = json.loads((RT / "common/release_date_cache.json").read_text())
    rel_dates = {k.lower(): (v["release_date"] if isinstance(v, dict) else str(v)) for k, v in rel_dates_raw.items()}
    cust = RFM25 / "phase0_recipeA_custodian"
    direct_pdbs: set[str] = set()
    for fn in ("allowed_pdb_xray_em.jsonl", "allowed_pdb_nmr.jsonl"):
        for v in map(json.loads, (cust / fn).open()):
            p = v["pdb_id"].lower()
            d = rel_dates.get(p)
            if d is None or d <= CUTOFF:
                direct_pdbs.add(p)
    rna_msa_map_early = json.loads((RT / "rna_msa/rna_sequence_to_pdb_chains.json").read_text())
    hist_rt_pdbs: set[str] = set()
    for chains in rna_msa_map_early.values():
        for ch in chains:
            p = str(ch).split("_", 1)[0].strip().lower()
            d = rel_dates.get(p)
            if d and d <= CUTOFF and (RT / "mmcif" / f"{p}.cif").is_file():
                hist_rt_pdbs.add(p)
    witness_pdbs: set[str] = set()
    v2_ledger_p = V1 / "v2_clean/oof/oof_ledger_v3.tsv"
    if v2_ledger_p.is_file():
        for lr in csv.DictReader(v2_ledger_p.open(), delimiter="\t"):
            wp = str(lr.get("witness_path", "")).strip()
            for tok in wp.split(">"):
                if tok.startswith("P:"):
                    q = tok[2:].strip().lower()
                    d = rel_dates.get(q)
                    if q in clean7413 or (d and d <= CUTOFF):
                        witness_pdbs.add(q)
    all_hist_raw = clean7413 | set(train_abc) | direct_pdbs | hist_rt_pdbs | witness_pdbs
    all_hist_pdbs = {p for p in all_hist_raw if (p in clean7413) or (rel_dates.get(p, "9999-99-99") <= CUTOFF)}

    extra525 = sorted(set(train_abc) - clean7413)
    research185 = []
    late340 = []
    other525 = []
    for p in extra525:
        tr = time_rows.get(p)
        if tr and tr.get("late") == "1":
            late340.append(p)
        elif tr and tr.get("research") == "1":
            research185.append(p)
        else:
            other525.append(p)

    bridge435 = sorted(all_hist_pdbs - set(train_abc))

    # Parallel fast CIF header audit on late340 + other525 + bridge435
    to_audit = [(p, str(RT / "mmcif" / f"{p}.cif")) for p in sorted(set(late340) | set(other525) | set(bridge435))]
    audit_map: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(parse_cif_revision_and_dates, to_audit):
            audit_map[res["pdb_id"]] = res

    # Summarize late340
    late_summary = Counter()
    late_groups = Counter()
    late_metadata_only = []
    late_substantive = []
    for p in late340:
        a = audit_map[p]
        for g in a["post_cutoff_groups"]:
            late_groups[g] += 1
        if a["metadata_only_post_cutoff"] is True:
            late_summary["metadata_only_safe"] += 1
            late_metadata_only.append(p)
        else:
            late_summary["substantive_or_unknown"] += 1
            late_substantive.append(p)

    # Summarize bridge435
    bridge_summary = Counter()
    bridge_valid_le_cutoff = []
    for p in bridge435:
        a = audit_map[p]
        if not a["cif_exists"]:
            bridge_summary["no_cif"] += 1
        elif not a["bio_pkl_exists"]:
            bridge_summary["no_bio_pkl"] += 1
        elif not a["release_date"] or a["release_date"] > CUTOFF:
            bridge_summary["post_cutoff_or_no_date"] += 1
        elif not a["has_poly_rna"]:
            bridge_summary["no_poly_rna"] += 1
        elif a["last_rev_date"] <= CUTOFF:
            bridge_summary["valid_le_cutoff_no_late_rev"] += 1
            bridge_valid_le_cutoff.append(p)
        elif a["metadata_only_post_cutoff"] is True:
            bridge_summary["valid_le_cutoff_metadata_only_rev"] += 1
            bridge_valid_le_cutoff.append(p)
        else:
            bridge_summary["valid_le_cutoff_substantive_late_rev"] += 1

    # Check existing resources across ALL 7,938 train_abc PDBs:
    # 1) Unique RNA chains from train_abc_250630.jsonl (field check)
    sample_row = next(iter(train_abc.values()))
    row_keys = sorted(sample_row.keys())

    # 2) Existing RNApolis annotated PDBs
    rfm_xray_pdbs = set()
    for line in (RFM25 / "phase0_corpus/recipeA_xray_em/annotated_full_assemblies.jsonl").open():
        if line.strip():
            rfm_xray_pdbs.add(json.loads(line)["pdb_id"].lower())
    rfm_nmr_pdbs = set()
    for line in (RFM25 / "phase0_corpus/recipeA_nmr/annotated_nmr.jsonl").open():
        if line.strip():
            rfm_nmr_pdbs.add(json.loads(line)["pdb_id"].lower())
    rfm_all_annotated = rfm_xray_pdbs | rfm_nmr_pdbs

    # 3) Existing RNet2 cache chain shas
    rnet2_dir = HUB / "nodeA/rnet2_cache_w0_46/chains"
    rnet2_shas = {p.stem for p in rnet2_dir.glob("*.npz")} if rnet2_dir.is_dir() else set()

    # 4) Existing RNA MSA sequence map
    rna_msa_map = json.loads((RT / "rna_msa/rna_sequence_to_pdb_chains.json").read_text())
    rna_msa_shas = {seq_sha(s) for s in rna_msa_map.keys()}
    wl_msa_path = ROOT / "work_nodeB/T001_highcap_msa_rfm/data_prep/rt_rna_msa_whitelist_index_nodeB.json"
    wl_msa = json.loads(wl_msa_path.read_text()) if wl_msa_path.is_file() else {}

    # Collect unique RNA sequences from train_abc_250630.jsonl
    seq_to_pdbs: Dict[str, set] = defaultdict(set)
    domain_counts_7598 = Counter()
    domain_counts_meta = Counter()
    for p, obj in train_abc.items():
        dom = obj.get("domain", obj.get("category", "UNKNOWN"))
        if p in clean7413 or p in research185:
            domain_counts_7598[dom] += 1
        if p in clean7413 or p in research185 or p in late_metadata_only:
            domain_counts_meta[dom] += 1
        for seq in obj.get("rna_seqs", obj.get("rna_sequences", [])):
            if isinstance(seq, str) and seq:
                seq_to_pdbs[seq_sha(seq)].add(p)

    # Check if rna_seqs wasn't in train_abc keys -> also check chains field
    if not seq_to_pdbs:
        for p, obj in train_abc.items():
            for ch in obj.get("rna_chains", obj.get("chains", [])):
                s = ch.get("seq", ch.get("sequence", "")) if isinstance(ch, dict) else ""
                if s:
                    seq_to_pdbs[seq_sha(s)].add(p)

    all_seq_shas = set(seq_to_pdbs.keys())
    summary = {
        "cutoff": CUTOFF,
        "counts": {
            "inner_train": len(inner),
            "f0": len(f0),
            "f1": len(f1),
            "f2": len(f2),
            "clean7413": len(clean7413),
            "train_abc_250630": len(train_abc),
            "extra525_in_train_abc": len(extra525),
            "research185": len(research185),
            "late340": len(late340),
            "other525": len(other525),
            "base_clean_7598": len(clean7413) + len(research185),
            "late340_metadata_only_safe": len(late_metadata_only),
            "late340_substantive_or_unknown": len(late_substantive),
            "clean_plus_metadata_only_late": len(clean7413) + len(research185) + len(late_metadata_only),
            "all_hist_pdbs_in_closure": len(all_hist_pdbs),
            "bridge435_outside_train_abc": len(bridge435),
        },
        "domain_counts_7598": dict(domain_counts_7598),
        "domain_counts_with_meta_only_late": dict(domain_counts_meta),
        "late340_breakdown": dict(late_summary),
        "late340_post_cutoff_groups_top20": late_groups.most_common(20),
        "bridge435_breakdown": dict(bridge_summary),
        "bridge435_valid_le_cutoff_count": len(bridge_valid_le_cutoff),
        "train_abc_row_keys": row_keys,
        "rfm_v3_existing_annotated_pdbs_in_7938": len(rfm_all_annotated & set(train_abc)),
        "rfm_v4_pdbs_needing_rnapolis_annotation_in_7938": len(set(train_abc) - rfm_all_annotated),
        "unique_rna_seq_shas_in_7938": len(all_seq_shas),
        "rnet2_cached_shas_total": len(rnet2_shas),
        "rnet2_covered_in_7938": len(all_seq_shas & rnet2_shas),
        "rnet2_missing_in_7938": len(all_seq_shas - rnet2_shas),
        "rt_rna_msa_seq_shas_total": len(rna_msa_shas),
        "rt_rna_msa_covered_in_7938": len(all_seq_shas & rna_msa_shas),
        "wl_msa_nodeB_keys": len(wl_msa) if isinstance(wl_msa, dict) else 0,
    }

    (OUT / "audit_full250630_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (OUT / "audit_late340_and_bridge435_details.json").write_text(json.dumps(audit_map, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
