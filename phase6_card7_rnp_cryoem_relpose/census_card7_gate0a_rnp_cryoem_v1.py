#!/usr/bin/env python3
"""
Phase 6 Card #7 — Zero-GPU Gate 0A Feasibility Census (Metadata-Only via Clash Proxy).
Strictly answers Codex #1 §290.3 & Codex #2 §160 before writing a single line of GPU code:
  How many post-2021-09-30, non-viral, DNA-free, BA1 <= 1024-token (counting ALL copies &
  non-polymer ligand tokens, NEVER cropping proteins!) RNP Cryo-EM entries actually have
  official raw independent EMDB half-maps (half_map_list len == 2), and what is the
  surviving family cluster count G (at 30% protein sequence identity)?

Zero coordinates downloaded, zero GPU, zero contact with Card #6 blind/reference outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

CLASH_PROXY = "http://127.0.0.1:7890"
NODES_DMP = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase5_card5_rna_msa_2d_directx0/gate1_ncbi_taxonomy_ref/nodes.dmp"
)
EXPOSED_56_JSON = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase5_card5_rna_msa_2d_directx0/live_enrich56_v4_out/exposed56_enrichment_live_v4_nobody.json"
)
CARD5_12_JSON = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase5_card5_rna_msa_2d_directx0/live_gate1_v6_out/gate1_full_window_live_v6_nobody.json"
)
CARD6_2A_JSON = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase5_card6_multifam_rnamsa_localrel/live_gate2_step2a_v5_out/"
    "card6_gate2_reconciliation_and_cluster_graph_v2_nobody.json"
)
OUT_DIR = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase6_card7_rnp_cryoem_relpose/gate0a_census_v1_out"
)

VIRAL_RE = re.compile(
    r"\b(virus|viral|phage|bacteriophage|coronavirus|sars-cov|hiv-?1|influenza|ebola|"
    r"dengue|zika|hepatitis|poliovirus|reovirus|rotavirus|flavivirus|retrovirus|"
    r"lentivirus|paramyxovirus|rhabdovirus|arenavirus|bunyavirus|filovirus|poxvirus|"
    r"herpesvirus|adenovirus|picornavirus|alphavirus|togavirus|calicivirus|norovirus|"
    r"tobacco mosaic|turnip yellow|brome mosaic|vesicular stomatitis|rabies|measles|"
    r"mumps|nipah|hendra|lassa|machupo|hantaan|marburg|chikungunya|sindbis|semliki|"
    r"bluetongue|orbivirus|cypovirus|birnavirus|totivirus|levivirus|ms2|qbeta|phi29|"
    r"phi6|t7 phage|lambda phage)\b",
    re.IGNORECASE,
)


def build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": CLASH_PROXY, "https": CLASH_PROXY})
    )


def fetch_json(opener: urllib.request.OpenerDirector, url: str, payload: Optional[Dict[str, Any]] = None, retries: int = 3) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", "User-Agent": "card7-gate0a-census/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with opener.open(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))


def load_viral_lineage_checker(nodes_path: Path) -> Dict[int, int]:
    parents: Dict[int, int] = {}
    with nodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split("\t|\t", 2)
            if len(parts) >= 2:
                parents[int(parts[0].strip())] = int(parts[1].strip())
    return parents


def is_viral_taxid(tid: int, parents: Dict[int, int]) -> bool:
    cur = tid
    seen: Set[int] = set()
    while cur not in seen:
        if cur == 10239:  # NCBI Viruses superkingdom
            return True
        if cur == 1 or cur not in parents:
            return False
        seen.add(cur)
        cur = parents[cur]
    return False


def load_exposed_ids() -> Dict[str, Set[str]]:
    sets: Dict[str, Set[str]] = {"exposed56": set(), "card5_12": set(), "card6_12": set()}
    if EXPOSED_56_JSON.is_file():
        d = json.loads(EXPOSED_56_JSON.read_text(encoding="utf-8"))
        for row in d.get("entries", d.get("records", [])):
            if isinstance(row, dict) and row.get("pdb_id"):
                sets["exposed56"].add(str(row["pdb_id"]).upper())
        if not sets["exposed56"] and isinstance(d.get("by_pdb_id"), dict):
            sets["exposed56"].update(k.upper() for k in d["by_pdb_id"].keys())
    if CARD5_12_JSON.is_file():
        d = json.loads(CARD5_12_JSON.read_text(encoding="utf-8"))
        for row in d.get("track2_ledger56_desc", {}).get("enrolled", []):
            if isinstance(row, dict) and row.get("pdb_id"):
                sets["card5_12"].add(str(row["pdb_id"]).upper())
    if CARD6_2A_JSON.is_file():
        d = json.loads(CARD6_2A_JSON.read_text(encoding="utf-8"))
        for row in d.get("enrolled_targets", d.get("targets", [])):
            if isinstance(row, dict):
                pid = row.get("pdb_id") or row.get("source_pdb_id")
                if pid:
                    sets["card6_12"].add(str(pid).upper())
    return sets


GQL_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    rcsb_entry_container_identifiers { emdb_ids }
    rcsb_entry_info {
      resolution_combined
      deposited_polymer_monomer_count
      deposited_nonpolymer_entity_instance_count
      polymer_entity_count_protein
      polymer_entity_count_RNA
      polymer_entity_count_DNA
      assembly_count
    }
    struct { title }
    struct_keywords { pdbx_keywords text }
    assemblies {
      rcsb_assembly_container_identifiers { assembly_id }
      rcsb_assembly_info {
        polymer_entity_count
        polymer_entity_count_protein
        polymer_entity_count_RNA
        polymer_entity_count_DNA
        polymer_entity_instance_count
        polymer_entity_instance_count_protein
        polymer_entity_instance_count_RNA
        polymer_entity_instance_count_DNA
        nonpolymer_entity_instance_count
        modeled_polymer_monomer_count
        polymer_monomer_count
      }
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        entity_id
        auth_asym_ids
        uniprot_ids
      }
      entity_poly {
        type
        rcsb_sample_sequence_length
        rcsb_non_std_monomer_count
      }
      rcsb_polymer_entity { pdbx_description }
      rcsb_entity_source_organism { ncbi_taxonomy_id scientific_name }
      rcsb_cluster_membership { cluster_id identity }
    }
    nonpolymer_entities {
      nonpolymer_comp {
        chem_comp { id formula_weight }
        rcsb_chem_comp_info { atom_count_heavy }
      }
      rcsb_nonpolymer_entity_container_identifiers { auth_asym_ids }
    }
  }
}
"""


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opener = build_opener()
    parents = load_viral_lineage_checker(NODES_DMP)
    exp_sets = load_exposed_ids()
    all_exposed = exp_sets["exposed56"] | exp_sets["card5_12"] | exp_sets["card6_12"]
    print(f"Loaded nodes.dmp ({len(parents)} taxids) & exposed ledger ({len(all_exposed)} IDs: { {k: len(v) for k, v in exp_sets.items()} })", flush=True)

    # Step 1: Query ALL Cryo-EM post-2021-09-30 Prot+RNA no-DNA with deposited<=1500
    search_q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "ELECTRON MICROSCOPY"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater", "value": "2021-09-30T23:59:59Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_RNA", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_DNA", "operator": "equals", "value": 0}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_monomer_count", "operator": "less_or_equal", "value": 1500}},
            ],
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 2000}},
    }
    sr = fetch_json(opener, "https://search.rcsb.org/rcsbsearch/v2/query", search_q)
    raw_ids = sorted({r["identifier"].upper() for r in sr.get("result_set", [])})
    print(f"Step 1 RCSB raw CryoEM post-2021-09-30 Prot+RNA no-DNA dep<=1500: {len(raw_ids)}", flush=True)

    # Step 2: GraphQL metadata fetch in batches of 50
    entries: List[Dict[str, Any]] = []
    for i in range(0, len(raw_ids), 50):
        batch = raw_ids[i : i + 50]
        g = fetch_json(opener, "https://data.rcsb.org/graphql", {"query": GQL_QUERY, "variables": {"ids": batch}})
        entries.extend(g.get("data", {}).get("entries") or [])
    print(f"Fetched GraphQL metadata for {len(entries)} entries.", flush=True)

    funnel = defaultdict(int)
    funnel["step1_rcsb_raw_dep_le_1500"] = len(entries)
    candidates_for_emdb: List[Dict[str, Any]] = []

    for e in entries:
        pid = str(e["rcsb_id"]).upper()
        rel_date = str((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        emdb_ids = list((e.get("rcsb_entry_container_identifiers") or {}).get("emdb_ids") or [])
        title = str((e.get("struct") or {}).get("title") or "")
        kw = str((e.get("struct_keywords") or {}).get("pdbx_keywords") or "") + " " + str((e.get("struct_keywords") or {}).get("text") or "")

        # Check viral (NCBI taxonomy + text fallback)
        viral = bool(VIRAL_RE.search(title) or VIRAL_RE.search(kw))
        rna_lens: List[int] = []
        prot_lens: List[int] = []
        prot_clusters_30: Set[int] = set()
        non_std_total = 0
        other_poly = False
        for pe in (e.get("polymer_entities") or []):
            ep = pe.get("entity_poly") or {}
            ptype = str(ep.get("type") or "")
            plen = int(ep.get("rcsb_sample_sequence_length") or 0)
            non_std_total += int(ep.get("rcsb_non_std_monomer_count") or 0)
            desc = str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
            if VIRAL_RE.search(desc):
                viral = True
            for org in (pe.get("rcsb_entity_source_organism") or []):
                tid = org.get("ncbi_taxonomy_id")
                sname = str(org.get("scientific_name") or "")
                if VIRAL_RE.search(sname):
                    viral = True
                if tid is not None and is_viral_taxid(int(tid), parents):
                    viral = True
            if "polypeptide" in ptype:
                prot_lens.append(plen)
                for cm in (pe.get("rcsb_cluster_membership") or []):
                    if cm.get("identity") == 30 and cm.get("cluster_id") is not None:
                        prot_clusters_30.add(int(cm["cluster_id"]))
            elif "polyribonucleotide" in ptype:
                rna_lens.append(plen)
            else:
                other_poly = True

        if viral:
            funnel["drop_viral"] += 1
            continue
        if other_poly:
            funnel["drop_hybrid_or_other_polymer"] += 1
            continue
        if not emdb_ids:
            funnel["drop_no_emdb_id"] += 1
            continue

        # BA1 check
        ba1 = None
        for a in (e.get("assemblies") or []):
            if str((a.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id")) == "1":
                ba1 = a.get("rcsb_assembly_info") or {}
                break
        if ba1 is None:
            funnel["drop_no_ba1"] += 1
            continue
        ba1_prot_inst = int(ba1.get("polymer_entity_instance_count_protein") or 0)
        ba1_rna_inst = int(ba1.get("polymer_entity_instance_count_RNA") or 0)
        ba1_dna_inst = int(ba1.get("polymer_entity_instance_count_DNA") or 0)
        ba1_poly_len = int(ba1.get("polymer_monomer_count") or 0)
        if ba1_prot_inst < 1 or ba1_rna_inst < 1 or ba1_dna_inst > 0:
            funnel["drop_ba1_not_prot_rna"] += 1
            continue

        # Conservative split-token estimate: each nonpolymer heavy atom could be 1 token (Protenix ligand tokenization)
        est_nonpoly_atoms = 0
        for npe in (e.get("nonpolymer_entities") or []):
            ah = int(((npe.get("nonpolymer_comp") or {}).get("rcsb_chem_comp_info") or {}).get("atom_count_heavy") or 0)
            n_inst = len((npe.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("auth_asym_ids") or [])
            est_nonpoly_atoms += ah * max(1, n_inst)
        # Modified residues also split into heavy atoms (~15 worst-case); flag if ba1_poly_len > 1024
        if ba1_poly_len > 1024:
            funnel["drop_ba1_poly_gt_1024"] += 1
            continue

        total_est_tok = ba1_poly_len + est_nonpoly_atoms
        res_list = (e.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res_A = float(res_list[0]) if res_list else None
        max_rna = max(rna_lens) if rna_lens else 0
        if max_rna < 10:
            funnel["drop_max_rna_lt_10"] += 1
            continue

        candidates_for_emdb.append({
            "pdb_id": pid,
            "release_date": rel_date,
            "emdb_ids": emdb_ids,
            "resolution_A": res_A,
            "ba1_poly_len": ba1_poly_len,
            "est_nonpoly_atoms": est_nonpoly_atoms,
            "total_est_tokens": total_est_tok,
            "strict_total_le_1024": (total_est_tok <= 1024),
            "ba1_prot_chains": ba1_prot_inst,
            "ba1_rna_chains": ba1_rna_inst,
            "max_rna_len": max_rna,
            "rna_lens": sorted(rna_lens),
            "prot_lens": sorted(prot_lens),
            "prot_clusters_30": sorted(prot_clusters_30),
            "non_std_monomer_count": non_std_total,
            "in_exposed_ledger_80": (pid in all_exposed),
            "post_2025_07_01": (rel_date >= "2025-07-01"),
            "title": title[:160],
        })

    funnel["step2_nonviral_ba1_poly_le_1024_rna_ge_10"] = len(candidates_for_emdb)
    print(f"Checking EMDB API for {len(candidates_for_emdb)} surviving BA1<=1024 non-viral RNP entries...", flush=True)

    # Step 3: Query EMDB REST API for official raw half_map_list on every surviving candidate!
    emdb_cache: Dict[str, Dict[str, Any]] = {}
    for row in candidates_for_emdb:
        emd_id = row["emdb_ids"][0]
        if emd_id not in emdb_cache:
            try:
                ed = fetch_json(opener, f"https://www.ebi.ac.uk/emdb/api/entry/{emd_id}")
                hlist = ((ed.get("interpretation") or {}).get("half_map_list") or {}).get("half_map") or []
                h_files = [str(h.get("file") or "") for h in hlist]
                h_details = [str(h.get("annotation_details") or "") for h in hlist]
                m = ed.get("map") or {}
                emdb_cache[emd_id] = {
                    "ok": True,
                    "n_half_maps": len(hlist),
                    "has_two_half_maps": (len(hlist) == 2),
                    "half_map_files": h_files,
                    "half_map_details": h_details,
                    "map_file": str(m.get("file") or ""),
                    "contour_level": None,
                }
            except Exception as exc:
                emdb_cache[emd_id] = {"ok": False, "error": str(exc)[:120], "n_half_maps": 0, "has_two_half_maps": False}
            time.sleep(0.05)
        row["primary_emdb"] = emd_id
        row["emdb_half_info"] = emdb_cache[emd_id]

    # Step 4: Connected-component cluster count G (by RCSB 30% protein clusters; fallback to PDB ID if singleton/no cluster)
    def count_clusters(rows: List[Dict[str, Any]]) -> Tuple[int, List[List[str]]]:
        if not rows:
            return 0, []
        adj: Dict[int, Set[int]] = {i: set() for i in range(len(rows))}
        by_c: Dict[int, List[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            for c in r["prot_clusters_30"]:
                by_c[c].append(i)
        for idxs in by_c.values():
            for a in idxs:
                for b in idxs:
                    if a != b:
                        adj[a].add(b)
        vis: Set[int] = set()
        comps: List[List[str]] = []
        for i in range(len(rows)):
            if i in vis:
                continue
            stack = [i]; comp = []
            while stack:
                u = stack.pop()
                if u in vis:
                    continue
                vis.add(u)
                comp.append(rows[u]["pdb_id"])
                for v in adj[u]:
                    if v not in vis:
                        stack.append(v)
            comps.append(sorted(comp))
        return len(comps), sorted(comps, key=lambda x: (-len(x), x[0]))

    def summarize_slice(name: str, pred) -> Dict[str, Any]:
        sub = [r for r in candidates_for_emdb if pred(r)]
        g, comps = count_clusters(sub)
        return {
            "slice": name,
            "N_entries": len(sub),
            "G_prot30_clusters": g,
            "passes_G_ge_6_gate": (g >= 6),
            "clusters_preview": comps[:20],
        }

    slices = [
        summarize_slice("ALL_post2021_ba1poly_le1024_rna_ge10", lambda r: True),
        summarize_slice("ALL_post2021_ba1poly_le1024_HAS_2_HALFMAPS", lambda r: r["emdb_half_info"]["has_two_half_maps"]),
        summarize_slice("STRICT_totTok_le1024_HAS_2_HALFMAPS", lambda r: r["strict_total_le_1024"] and r["emdb_half_info"]["has_two_half_maps"]),
        summarize_slice("STRICT_totTok_le1024_UNEXPOSED_HAS_2_HALFMAPS", lambda r: r["strict_total_le_1024"] and (not r["in_exposed_ledger_80"]) and r["emdb_half_info"]["has_two_half_maps"]),
        summarize_slice("STRICT_totTok_le1024_UNEXPOSED_RNA_ge15_HAS_2_HALFMAPS", lambda r: r["strict_total_le_1024"] and (not r["in_exposed_ledger_80"]) and r["max_rna_len"] >= 15 and r["emdb_half_info"]["has_two_half_maps"]),
        summarize_slice("STRICT_totTok_le1024_UNEXPOSED_RNA_ge25_HAS_2_HALFMAPS", lambda r: r["strict_total_le_1024"] and (not r["in_exposed_ledger_80"]) and r["max_rna_len"] >= 25 and r["emdb_half_info"]["has_two_half_maps"]),
        summarize_slice("STRICT_totTok_le1024_UNEXPOSED_1P_1R_HAS_2_HALFMAPS", lambda r: r["strict_total_le_1024"] and (not r["in_exposed_ledger_80"]) and r["ba1_prot_chains"] == 1 and r["ba1_rna_chains"] == 1 and r["emdb_half_info"]["has_two_half_maps"]),
        summarize_slice("POST_2025_07_01_STRICT_totTok_le1024_UNEXPOSED_HAS_2_HALFMAPS", lambda r: r["post_2025_07_01"] and r["strict_total_le_1024"] and (not r["in_exposed_ledger_80"]) and r["emdb_half_info"]["has_two_half_maps"]),
    ]

    report = {
        "schema": "phase6_card7_gate0a_rnp_cryoem_halfmap_census_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "funnel": dict(funnel),
        "slices": slices,
        "candidates": candidates_for_emdb,
    }
    out_p = OUT_DIR / "card7_gate0a_rnp_cryoem_halfmap_census_v1.json"
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== CARD #7 GATE 0A FUNNEL ===")
    print(json.dumps(dict(funnel), indent=2))
    print("\n=== CARD #7 GATE 0A SLICES (N & G at 30% prot identity) ===")
    for sl in slices:
        print(f"  {sl['slice']:62s} | N={sl['N_entries']:3d} | G={sl['G_prot30_clusters']:2d} | G>=6={sl['passes_G_ge_6_gate']}")
    print(f"\nSaved census ({out_p.stat().st_size} B, sha256={hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
