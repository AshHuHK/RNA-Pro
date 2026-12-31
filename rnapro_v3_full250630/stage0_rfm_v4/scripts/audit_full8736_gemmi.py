#!/usr/bin/env python3
"""Gemmi-exact Phase 0 Route-B Audit across the FULL 8,736-PDB candidate union.

Fixes the lightweight line-scanner blind spot on 363 single-row mmCIF revision tables,
parses `_pdbx_audit_revision_{history,group,details,category,item}` with `gemmi.cif`,
and audits ALL 798 outside-train_abc bioassemblies + ALL 340 late-only PDBs.

Strictly read-only on upstream files. ZERO access to post-2025-06-30 heldout sets.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import pickle
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gemmi
import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT / "work_protenix_v1_0630_20261226"
IV3 = ROOT / "work_node4090_rnapro_v2/inner_val_v3"
TIME_TSV = ROOT / "group_sync_20261218/work_codex2/v1_clean_rules_257/time257.tsv"
RFM25 = ROOT / "work_rfmcofold_250630_20261225"
OUT = HUB / "phase0_full250630"
CUTOFF = "2025-06-30"

# Categories/items that can affect training fields (coords, sequences, entities, chains, assemblies, occupancies, resolution/method)
TRAINING_SENSITIVE_CAT_PREFIXES = (
    "_atom_site",
    "_entity",
    "_pdbx_poly_seq_scheme",
    "_pdbx_struct_assembly",
    "_pdbx_struct_oper_list",
    "_struct_asym",
    "_struct_conn",
    "_chem_comp",
    "_pdbx_nonpoly_scheme",
    "_pdbx_branch_scheme",
    "_refine",
    "_em_3d_reconstruction",
    "_exptl",
    "_cell",
    "_symmetry",
)


def _table_rows(block: gemmi.cif.Block, prefix: str, cols: List[str]) -> List[Dict[str, str]]:
    tbl = block.find(prefix, cols)
    rows = []
    for r in tbl:
        rows.append({c: gemmi.cif.as_string(r[i]).strip() for i, c in enumerate(cols)})
    return rows


def audit_one_pdb(args: Tuple[str, bool]) -> Dict[str, Any]:
    pdb, check_bio = args
    cif_path = RT / "mmcif" / f"{pdb}.cif"
    pkl_path = RT / "mmcif_bioassembly" / f"{pdb}.pkl.gz"
    res: Dict[str, Any] = {
        "pdb_id": pdb,
        "cif_exists": cif_path.is_file(),
        "bio_pkl_exists": pkl_path.is_file(),
        "release_date": "",
        "last_rev_date": "",
        "n_revs": 0,
        "post_cutoff_ordinals": [],
        "post_cutoff_groups": [],
        "post_cutoff_categories": [],
        "post_cutoff_items": [],
        "touches_training_fields": None,
        "status_code": "",
        "superseded_by": [],
        "has_poly_rna": False,
        "bio_status": "not_checked",
        "n_rna_res": 0,
        "n_prot_res": 0,
        "n_dna_res": 0,
        "n_atoms": 0,
        "resolution": None,
        "finite_resolved": None,
    }
    if not cif_path.is_file():
        return res

    try:
        doc = gemmi.cif.read_file(str(cif_path))
        block = doc.sole_block()
        # Revision history
        hist = _table_rows(block, "_pdbx_audit_revision_history.", ["ordinal", "revision_date"])
        if hist:
            def okey(r):
                o = r["ordinal"]
                return (int(o), o) if o.isdigit() else (999999, o)
            hist.sort(key=okey)
            res["n_revs"] = len(hist)
            res["release_date"] = hist[0]["revision_date"]
            res["last_rev_date"] = max(r["revision_date"] for r in hist)
            post_ords = {r["ordinal"] for r in hist if r["revision_date"] > CUTOFF}
            res["post_cutoff_ordinals"] = sorted(post_ords, key=lambda x: (int(x), x) if x.isdigit() else (999999, x))
            if post_ords:
                grps = _table_rows(block, "_pdbx_audit_revision_group.", ["revision_ordinal", "group"])
                cats = _table_rows(block, "_pdbx_audit_revision_category.", ["revision_ordinal", "category"])
                itms = _table_rows(block, "_pdbx_audit_revision_item.", ["revision_ordinal", "item"])
                p_grps = sorted({r["group"] for r in grps if r["revision_ordinal"] in post_ords})
                p_cats = sorted({r["category"] for r in cats if r["revision_ordinal"] in post_ords})
                p_itms = sorted({r["item"] for r in itms if r["revision_ordinal"] in post_ords})
                res["post_cutoff_groups"] = p_grps
                res["post_cutoff_categories"] = p_cats
                res["post_cutoff_items"] = p_itms
                # Check whether ANY category or item touches training-sensitive tables
                all_tags = [c.lower() if c.startswith("_") else f"_{c.lower()}" for c in p_cats] + [x.lower() for x in p_itms]
                # If no category/item table exists, fall back conservatively to True
                if not all_tags:
                    res["touches_training_fields"] = True
                else:
                    touches = any(
                        any(tag.startswith(pref) for pref in TRAINING_SENSITIVE_CAT_PREFIXES)
                        for tag in all_tags
                    )
                    # Also flag if group explicitly mentions Atomic model / Polymer sequence / Non-polymer / Refinement
                    if any(g in {"Atomic model", "Polymer sequence", "Non-polymer description", "Refinement description"} for g in p_grps):
                        touches = True
                    res["touches_training_fields"] = touches
            else:
                res["touches_training_fields"] = False

        # Status & obsolete/supersede
        st_vals = list(block.find_values("_pdbx_database_status.status_code"))
        if st_vals:
            res["status_code"] = gemmi.cif.as_string(st_vals[0]).strip()
        obs_vals = list(block.find_values("_pdbx_database_PDB_obs_spr.replace_pdb_id"))
        if obs_vals:
            res["superseded_by"] = [gemmi.cif.as_string(v).strip() for v in obs_vals]

        # Entity poly types
        poly_types = [gemmi.cif.as_string(v).strip().lower() for v in block.find_values("_entity_poly.type")]
        res["has_poly_rna"] = any("polyribonucleotide" in t for t in poly_types)
    except Exception as exc:
        res["cif_error"] = f"{type(exc).__name__}:{exc}"
        return res

    if check_bio and pkl_path.is_file():
        try:
            with gzip.open(pkl_path, "rb") as f:
                obj = pickle.load(f)
            aa = obj.get("atom_array")
            if aa is None:
                res["bio_status"] = "no_atom_array"
            else:
                res_m = (aa.is_resolved == 1)
                rna_m = (aa.mol_type == "rna") & res_m
                prot_m = (aa.mol_type == "protein") & res_m
                dna_m = (aa.mol_type == "dna") & res_m
                n_rna = len(set(zip(aa.chain_id[rna_m], aa.res_id[rna_m])))
                n_prot = len(set(zip(aa.chain_id[prot_m], aa.res_id[prot_m])))
                n_dna = len(set(zip(aa.chain_id[dna_m], aa.res_id[dna_m])))
                finite = bool(np.isfinite(aa.coord[res_m]).all()) if res_m.any() else False
                resol = obj.get("resolution", None)
                resol_f = float(resol) if resol is not None else None
                res["n_rna_res"] = n_rna
                res["n_prot_res"] = n_prot
                res["n_dna_res"] = n_dna
                res["n_atoms"] = int(len(aa))
                res["resolution"] = resol_f
                res["finite_resolved"] = finite
                if not finite:
                    res["bio_status"] = "nonfinite_coords"
                elif n_rna < 4:
                    res["bio_status"] = f"tiny_rna_lt4(n={n_rna})"
                elif resol_f is not None and resol_f > 9.0:
                    res["bio_status"] = "res_gt_9"
                else:
                    res["bio_status"] = "VALID_3D"
        except Exception as exc:
            res["bio_status"] = f"bio_err:{type(exc).__name__}"
    return res


def load_jsonl_pdbs(p: Path) -> set[str]:
    return {json.loads(l)["pdb_id"].lower() for l in p.open() if l.strip()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inner = load_jsonl_pdbs(IV3 / "inner_train.jsonl")
    f0 = load_jsonl_pdbs(IV3 / "f0_dev_screen.jsonl")
    f1 = load_jsonl_pdbs(IV3 / "f1_locked_confirm.jsonl")
    f2 = load_jsonl_pdbs(IV3 / "f2_rank_fit.jsonl")
    clean7413 = inner | f0 | f1 | f2
    train_abc = load_jsonl_pdbs(V1 / "manifests/train_abc_250630.jsonl")

    time_rows = {r["pdb"].lower(): r for r in csv.DictReader(TIME_TSV.open(), delimiter="\t")}
    extra525 = train_abc - clean7413
    late340 = sorted(p for p in extra525 if time_rows.get(p, {}).get("late") == "1")
    research185 = sorted(p for p in extra525 if time_rows.get(p, {}).get("research") == "1")

    # Exact 8,373 union -> full union with train_abc = 8,736
    rel_dates_raw = json.loads((RT / "common/release_date_cache.json").read_text())
    rel_dates = {k.lower(): (v["release_date"] if isinstance(v, dict) else str(v)) for k, v in rel_dates_raw.items()}
    cust = RFM25 / "phase0_recipeA_custodian"
    direct_pdbs = set()
    for fn in ("allowed_pdb_xray_em.jsonl", "allowed_pdb_nmr.jsonl"):
        for v in map(json.loads, (cust / fn).open()):
            p = v["pdb_id"].lower()
            d = rel_dates.get(p)
            if d is None or d <= CUTOFF:
                direct_pdbs.add(p)
    rna_msa_map = json.loads((RT / "rna_msa/rna_sequence_to_pdb_chains.json").read_text())
    hist_rt_pdbs = set()
    for chains in rna_msa_map.values():
        for ch in chains:
            p = str(ch).split("_", 1)[0].strip().lower()
            d = rel_dates.get(p)
            if d and d <= CUTOFF and (RT / "mmcif" / f"{p}.cif").is_file():
                hist_rt_pdbs.add(p)
    witness_pdbs = set()
    for lr in csv.DictReader((V1 / "v2_clean/oof/oof_ledger_v3.tsv").open(), delimiter="\t"):
        for tok in str(lr.get("witness_path", "")).split(">"):
            if tok.startswith("P:"):
                q = tok[2:].strip().lower()
                d = rel_dates.get(q)
                if q in clean7413 or (d and d <= CUTOFF):
                    witness_pdbs.add(q)
    hist8373 = {p for p in (clean7413 | train_abc | direct_pdbs | hist_rt_pdbs | witness_pdbs)
                if (p in clean7413) or (rel_dates.get(p, "9999-99-99") <= CUTOFF)}
    union8736 = train_abc | hist8373
    bridge798 = sorted(union8736 - train_abc)

    assert len(train_abc) == 7938
    assert len(hist8373) == 8373
    assert len(union8736) == 8736
    assert len(bridge798) == 798

    tasks = [(p, False) for p in late340] + [(p, True) for p in bridge798]
    results: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for r in ex.map(audit_one_pdb, tasks):
            results[r["pdb_id"]] = r

    # Summarize late340 (strict item+category check!)
    late_no_train_touch = []
    late_touches_train = []
    late_cats_safe = Counter()
    late_cats_touch = Counter()
    for p in late340:
        r = results[p]
        if r["touches_training_fields"] is False and r["release_date"] <= CUTOFF:
            late_no_train_touch.append(p)
            for c in r["post_cutoff_categories"]:
                late_cats_safe[c] += 1
        else:
            late_touches_train.append(p)
            for c in r["post_cutoff_categories"]:
                late_cats_touch[c] += 1

    # Summarize ALL 798 bridge PDBs
    b_date_cnt = Counter()
    b_bio_cnt = Counter()
    b_valid_clean = []
    b_valid_meta_late = []
    b_cache_date_diffs = []
    for p in bridge798:
        r = results[p]
        cd = rel_dates.get(p, "")
        if cd and r["release_date"] and cd != r["release_date"]:
            b_cache_date_diffs.append({"pdb": p, "cache": cd, "cif_first": r["release_date"], "cif_last": r["last_rev_date"]})
        if not r["release_date"] or r["release_date"] > CUTOFF:
            b_date_cnt["release_gt_cutoff_or_empty"] += 1
        elif r["last_rev_date"] <= CUTOFF:
            b_date_cnt["first_and_last_le_cutoff"] += 1
        elif r["touches_training_fields"] is False:
            b_date_cnt["first_le_cutoff_late_metadata_only"] += 1
        else:
            b_date_cnt["first_le_cutoff_late_touches_train"] += 1

        b_bio_cnt[r["bio_status"]] += 1
        if r["bio_status"] == "VALID_3D" and r["release_date"] and r["release_date"] <= CUTOFF:
            if r["last_rev_date"] <= CUTOFF:
                b_valid_clean.append(p)
            elif r["touches_training_fields"] is False:
                b_valid_meta_late.append(p)

    # Domain counts for newly recovered b_valid_clean
    b_dom = Counter()
    for p in b_valid_clean:
        r = results[p]
        if r["n_prot_res"] == 0 and r["n_dna_res"] == 0:
            b_dom["RNA"] += 1
        elif r["n_prot_res"] > 0 and r["n_dna_res"] == 0:
            b_dom["RNP"] += 1
        else:
            b_dom["MIXED"] += 1

    summary = {
        "cutoff": CUTOFF,
        "candidate_union": len(union8736),
        "train_abc": len(train_abc),
        "hist8373": len(hist8373),
        "bridge798_outside_train_abc": len(bridge798),
        "base_clean_7598": len(clean7413) + len(research185),
        "late340_item_level_audit": {
            "total": len(late340),
            "safe_zero_training_field_touch": len(late_no_train_touch),
            "touches_training_fields_or_unverified": len(late_touches_train),
            "safe_top_categories": late_cats_safe.most_common(15),
            "touched_top_categories": late_cats_touch.most_common(15),
        },
        "bridge798_gemmi_audit": {
            "total": len(bridge798),
            "date_status": dict(b_date_cnt),
            "bio_status": dict(b_bio_cnt),
            "valid_3d_first_and_last_le_cutoff": len(b_valid_clean),
            "valid_3d_domain_breakdown": dict(b_dom),
            "valid_3d_late_metadata_only": len(b_valid_meta_late),
            "cache_vs_cif_first_date_diffs_count": len(b_cache_date_diffs),
            "cache_vs_cif_first_date_diffs_sample": b_cache_date_diffs[:10],
        },
        "projected_clean_totals": {
            "strict_zero_post_cutoff_rev": len(clean7413) + len(research185) + len(b_valid_clean),
            "plus_item_verified_metadata_only_late": len(clean7413) + len(research185) + len(b_valid_clean) + len(late_no_train_touch) + len(b_valid_meta_late),
        },
    }

    (OUT / "audit_full8736_gemmi_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (OUT / "audit_full8736_gemmi_details.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
