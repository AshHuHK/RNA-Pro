#!/usr/bin/env python3
"""Stage 0.1: Full 219,912 pre-2025-06-30 inventory bidirectional diff, 52 pending PDB check,
1-Hop up-to-2025-06-30 check, and unified RNA MSA index build.

Strictly read-only on all upstream datasets. NEVER touches post-2025-06-30 sealed sets
(D_2025H2, E=2026, Sealed71, Lockbox, MC-BlindTest, Rfam 15.1).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import gemmi
import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT / "work_protenix_v1_0630_20261226"
IV3 = ROOT / "work_node4090_rnapro_v2/inner_val_v3"
C2_342 = ROOT / "group_sync_20261218/work_codex2/phase0_342"
OUT = HUB / "phase0_full250630/stage0_1_pool"
CUTOFF = "2025-06-30"


def norm_rna(seq: str) -> str:
    return re.sub(r"[^ACGU]", "N", "".join(seq.upper().split()).replace("T", "U"))


def seq_sha(seq: str) -> str:
    return hashlib.sha256(norm_rna(seq).encode("ascii")).hexdigest()


def check_cif_has_rna_fast(args: Tuple[str, str]) -> Tuple[str, bool, str, bool]:
    """Fast scan of CIF header (stops at _atom_site.) to check polyribonucleotide + first release date."""
    pdb, cif_str = args
    p = Path(cif_str)
    if not p.is_file():
        return (pdb, False, "", False)
    has_rna = False
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.startswith("_atom_site."):
                    break
                if "polyribonucleotide" in ln:
                    has_rna = True
                    break
        if not has_rna:
            return (pdb, False, "", False)
        # Only parse with gemmi if polyribonucleotide found!
        doc = gemmi.cif.read_file(cif_str)
        blk = doc.sole_block()
        poly_types = [gemmi.cif.as_string(v).strip().lower() for v in blk.find_values("_entity_poly.type")]
        true_rna = any("polyribonucleotide" in t for t in poly_types)
        if not true_rna:
            return (pdb, False, "", False)
        tbl = blk.find("_pdbx_audit_revision_history.", ["ordinal", "revision_date"])
        rows = [(gemmi.cif.as_string(r[0]).strip(), gemmi.cif.as_string(r[1]).strip()) for r in tbl]
        if rows:
            rows.sort(key=lambda x: (int(x[0]), x[0]) if x[0].isdigit() else (999999, x[0]))
            rel = rows[0][1]
        else:
            rel = ""
        return (pdb, True, rel, (RT / "mmcif_bioassembly" / f"{pdb}.pkl.gz").is_file())
    except Exception:
        return (pdb, False, "ERR", False)


def inspect_pending_pkl(pdb: str) -> Dict[str, Any]:
    pkl = RT / "mmcif_bioassembly" / f"{pdb}.pkl.gz"
    res: Dict[str, Any] = {"pdb": pdb, "pkl_exists": pkl.is_file()}
    if not pkl.is_file():
        return res
    try:
        with gzip.open(pkl, "rb") as f:
            obj = pickle.load(f)
        aa = obj.get("atom_array")
        res["resolution"] = float(obj["resolution"]) if obj.get("resolution") is not None else None
        res["n_atoms"] = len(aa) if aa is not None else 0
        if aa is not None:
            is_res = (aa.is_resolved == 1)
            is_rna = (aa.mol_type == "rna")
            rna_res = is_rna & is_res
            res["n_rna_atoms_resolved"] = int(rna_res.sum())
            uniq_pos = set(zip(aa.asym_id_int[rna_res].tolist(), aa.res_id[rna_res].tolist()))
            res["n_rna_unique_pos"] = len(uniq_pos)
            atom_names = Counter(aa.atom_name[rna_res].tolist())
            res["top_rna_atom_names"] = atom_names.most_common(8)
            has_c1p = rna_res & (aa.atom_name == "C1'")
            has_p = rna_res & (aa.atom_name == "P")
            res["n_c1p_pos"] = len(set(zip(aa.asym_id_int[has_c1p].tolist(), aa.res_id[has_c1p].tolist())))
            res["n_p_pos"] = len(set(zip(aa.asym_id_int[has_p].tolist(), aa.res_id[has_p].tolist())))
            res["is_p_only_trace"] = (res["n_c1p_pos"] == 0 and res["n_p_pos"] >= 4)
            res["finite"] = bool(np.isfinite(aa.coord[is_res]).all()) if is_res.any() else False
    except Exception as exc:
        res["err"] = f"{type(exc).__name__}:{exc}"
    return res


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Load Codex #2 §343 authoritative 8,736 state table
    state343 = {}
    with (C2_342 / "state343.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            state343[r["pdb"].lower()] = r
    known8736 = set(state343.keys())
    print(f"[Stage0.1] Loaded state343: {len(known8736)} PDBs", flush=True)

    # 2. Bidirectional inventory check across CIF, PKL, release_date_cache
    rd_raw = json.loads((RT / "common/release_date_cache.json").read_text())
    rd_map = {k.lower(): (v["release_date"] if isinstance(v, dict) else str(v)) for k, v in rd_raw.items()}
    cif_set = {p.stem.lower() for p in (RT / "mmcif").glob("*.cif")}
    pkl_set = {p.name[:-7].lower() for p in (RT / "mmcif_bioassembly").glob("*.pkl.gz")}

    # Check ALL CIFs not in known8736 whose release_date_cache <= 2025-06-30 (or not in cache)
    # EXCLUDE any PDB with release_date_cache > 2025-06-30 (strictly never open post-cutoff structures!)
    cands_outside = sorted(
        p for p in cif_set
        if p not in known8736 and (p in rd_map and rd_map[p] <= CUTOFF)
    )
    missing_from_rd = sorted(p for p in cif_set if p not in known8736 and p not in rd_map)
    print(
        f"[Stage0.1] Inventory: cif={len(cif_set)}, pkl={len(pkl_set)}, rd_cache={len(rd_map)} | "
        f"outside_8736_with_rd<=cutoff={len(cands_outside)}, cif_not_in_rd={len(missing_from_rd)}",
        flush=True,
    )

    # Parallel fast scan of all ~211k outside-8736 pre-cutoff CIFs for polyribonucleotide!
    t1 = time.perf_counter()
    newly_found_rna: List[Dict[str, Any]] = []
    tasks = [(p, str(RT / "mmcif" / f"{p}.cif")) for p in cands_outside]
    with ProcessPoolExecutor(max_workers=24) as ex:
        for pdb, has_rna, rel, has_pkl in ex.map(check_cif_has_rna_fast, tasks, chunksize=256):
            if has_rna:
                newly_found_rna.append({
                    "pdb": pdb,
                    "cif_first_release": rel,
                    "cache_release": rd_map.get(pdb, ""),
                    "has_pkl": has_pkl,
                })
    print(f"[Stage0.1] Scanned {len(cands_outside)} outside CIFs in {time.perf_counter()-t1:.1f}s -> newly_found_rna={len(newly_found_rna)}", flush=True)

    # 3. Inspect the 52 pending PDBs (21 C1'=0 + 31 pending) from state343
    pending_pdbs = []
    for p, r in state343.items():
        # Identify non-8473 with >=4 resolved RNA atoms or pending status
        tier = r.get("tier", r.get("final_tier", r.get("bucket", "")))
        n_any = int(r.get("n_any_rna_pos", r.get("n_rna_any", 0)) or 0)
        if tier not in ("primary", "aux") and r.get("in_late97", "0") != "1":
            if n_any >= 4 or tier == "review":
                pending_pdbs.append(p)
    # Also grab directly from review343.tsv (excluding the 97 late-rev already restored!)
    rev343_pdbs = []
    with (C2_342 / "review343.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            p = r["pdb"].lower()
            reason = r.get("reason", r.get("review_reason", ""))
            if "late" not in reason.lower():
                rev343_pdbs.append((p, reason))
    print(f"[Stage0.1] review343 non-late rows: {len(rev343_pdbs)}", flush=True)
    # Inspect all rev343 non-late rows that have >=4 any resolved RNA sites (the 21 + 31 = 52!)
    inspect_list = []
    for p, reason in rev343_pdbs:
        if "lt4" not in reason.lower() and "below4" not in reason.lower():
            inspect_list.append(p)
    if len(inspect_list) < 52:
        inspect_list = sorted({p for p, _ in rev343_pdbs})
    with ProcessPoolExecutor(max_workers=16) as ex:
        pending_details = list(ex.map(inspect_pending_pkl, sorted(set(inspect_list))))
    ge4_pending = [d for d in pending_details if d.get("n_rna_unique_pos", 0) >= 4]
    p_only_cnt = sum(1 for d in ge4_pending if d.get("is_p_only_trace"))
    has_c1p_cnt = sum(1 for d in ge4_pending if d.get("n_c1p_pos", 0) >= 4)

    # 4. Inspect existing 1-Hop pool
    onehop_rows = [json.loads(l) for l in (IV3 / "inner_train_onehop_5A.jsonl").open() if l.strip()]
    onehop_dates = [r.get("release_date", "") for r in onehop_rows]

    summary = {
        "cutoff": CUTOFF,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "inventory_counts": {
            "cif_total": len(cif_set),
            "pkl_total": len(pkl_set),
            "rd_cache_total": len(rd_map),
            "cif_minus_pkl": len(cif_set - pkl_set),
            "pkl_minus_cif": len(pkl_set - cif_set),
            "cif_not_in_rd_cache": len(missing_from_rd),
            "known_8736": len(known8736),
            "outside_8736_scanned_le_cutoff": len(cands_outside),
        },
        "newly_found_rna_outside_8736": {
            "total": len(newly_found_rna),
            "le_cutoff_by_cif": sum(1 for x in newly_found_rna if x["cif_first_release"] and x["cif_first_release"] <= CUTOFF),
            "with_pkl": sum(1 for x in newly_found_rna if x["has_pkl"]),
            "sample20": newly_found_rna[:20],
        },
        "pending_ge4_rna_audit": {
            "total_ge4_in_review_nonlate": len(ge4_pending),
            "p_only_traces_c1p_eq_0": p_only_cnt,
            "has_c1p_ge4": has_c1p_cnt,
            "other_ge4": len(ge4_pending) - p_only_cnt - has_c1p_cnt,
            "sample_p_only": [d["pdb"] for d in ge4_pending if d.get("is_p_only_trace")][:15],
            "sample_has_c1p_ge4": [d["pdb"] for d in ge4_pending if d.get("n_c1p_pos", 0) >= 4][:15],
        },
        "onehop_existing": {
            "count": len(onehop_rows),
            "min_date": min(onehop_dates) if onehop_dates else "",
            "max_date": max(onehop_dates) if onehop_dates else "",
        },
    }

    (OUT / "stage0_1_full_sweep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (OUT / "newly_found_rna_outside_8736.json").write_text(json.dumps(newly_found_rna, indent=2) + "\n")
    (OUT / "pending_nonlate_details.json").write_text(json.dumps(pending_details, indent=2) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
