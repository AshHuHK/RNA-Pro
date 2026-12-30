#!/usr/bin/env python3
"""
Deterministic, zero-network strict post-audit of Card #7 Gate 0A RNP Cryo-EM
independent half-map feasibility census (<= 1024 total assembly tokens,
exact 80-ID historical exposure exclusion = exposed56 U card5_12 U card6_12).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec")
OUT_DIR = ROOT / "phase6_card7_rnp_cryoem_relpose" / "gate0a_census_v1_out"
CLUSTERED_V2 = OUT_DIR / "card7_gate0a_rnp_cryoem_halfmap_clustered_v2.json"
OUT_JSON = OUT_DIR / "card7_gate0a_strict_summary_v2.json"

EXP56_PATH = ROOT / "phase5_card5_rna_msa_2d_directx0/live_enrich56_v4_out/exposed56_enrichment_live_v4_nobody.json"
CARD5_PATH = ROOT / "phase5_card5_rna_msa_2d_directx0/live_gate1_v6_out/gate1_full_window_live_v6_nobody.json"
CARD6_PATH = ROOT / "phase5_card6_multifam_rnamsa_localrel/live_gate2_step2a_v5_out/card6_gate2_reconciliation_and_cluster_graph_v2_nobody.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def family_components(sub: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    n = len(sub)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    key_to_idx: Dict[tuple, int] = {}
    for idx, r in enumerate(sub):
        keys = (
            [("c30", str(c)) for c in r.get("c30", [])]
            + [("pf", str(p)) for p in r.get("pfams", [])]
            + [("up", str(u)) for u in r.get("uniprots", [])]
        )
        for k in keys:
            if k in key_to_idx:
                ri, rj = find(idx), find(key_to_idx[k])
                if ri != rj:
                    parent[ri] = rj
            else:
                key_to_idx[k] = idx
    comps: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(sub):
        comps[find(idx)].append(r)
    return sorted(comps.values(), key=lambda c: (-len(c), min(r["pdb_id"] for r in c)))


def summarize_stratum(rows: List[Dict[str, Any]], all_exp: Set[str], pred) -> Dict[str, Any]:
    sub = [r for r in rows if pred(r)]
    comps = family_components(sub)
    res_bins = Counter()
    stoich_bins = Counter()
    tok_vals = sorted(int(r["total_est_tokens"]) for r in sub)
    for r in sub:
        res = r.get("resolution_A")
        if res is None:
            res_bins["missing"] += 1
        elif res <= 3.0:
            res_bins["<=3.0A"] += 1
        elif res <= 4.0:
            res_bins["3.0-4.0A"] += 1
        elif res <= 5.0:
            res_bins["4.0-5.0A"] += 1
        else:
            res_bins[">5.0A"] += 1
        stoich_bins[f"{r['ba1_prot_chains']}P+{r['ba1_rna_chains']}R"] += 1
    comp_summaries = []
    for idx, comp in enumerate(comps, 1):
        rep = sorted(comp, key=lambda r: (r["release_date"], r["pdb_id"]))[-1]
        comp_summaries.append({
            "family_rank": idx,
            "n_entries": len(comp),
            "n_post_2025_07_01": sum(1 for r in comp if r["post_2025_07_01"]),
            "representative_pdb_id": rep["pdb_id"],
            "representative_emdb_id": rep["primary_emdb"],
            "representative_release_date": rep["release_date"],
            "representative_resolution_A": rep["resolution_A"],
            "representative_total_est_tokens": rep["total_est_tokens"],
            "representative_prot_lens": rep["prot_lens"],
            "representative_rna_lens": rep["rna_lens"],
            "representative_title": rep["title"],
            "member_pdb_ids": sorted(r["pdb_id"] for r in comp),
        })
    return {
        "N_entries": len(sub),
        "G_families": len(comps),
        "gate0a_G_ge_6_pass": len(comps) >= 6,
        "token_min": tok_vals[0] if tok_vals else None,
        "token_median": tok_vals[len(tok_vals) // 2] if tok_vals else None,
        "token_max": tok_vals[-1] if tok_vals else None,
        "resolution_bins": dict(sorted(res_bins.items())),
        "stoichiometry_bins": dict(sorted(stoich_bins.items())),
        "families": comp_summaries,
    }


def main() -> None:
    exp56_d = json.loads(EXP56_PATH.read_text(encoding="utf-8"))
    exp56 = {str(r["canonical_pdb_id"]).upper() for r in exp56_d["enriched_entries"]}
    c5_d = json.loads(CARD5_PATH.read_text(encoding="utf-8"))
    c5 = {str(x).upper() for x in c5_d["track2_ledger56_desc"]["enrolled_ids"]}
    c6_d = json.loads(CARD6_PATH.read_text(encoding="utf-8"))
    c6 = {str(x).upper() for x in c6_d["full_frame_cluster_and_quota"]["enrolled_ids"]}
    all_exp = exp56 | c5 | c6
    assert len(exp56) == 56, f"Expected 56 exposed56, got {len(exp56)}"
    assert len(c5) == 12, f"Expected 12 card5, got {len(c5)}"
    assert len(c6) == 12, f"Expected 12 card6, got {len(c6)}"
    assert len(all_exp) == 80, f"Expected 80 disjoint union, got {len(all_exp)}"

    raw = json.loads(CLUSTERED_V2.read_text(encoding="utf-8"))
    rows = raw["half_rows_with_clusters"]
    assert len(rows) == 175

    def base_ok(r: Dict[str, Any]) -> bool:
        return (
            bool(r["strict_total_le_1024"])
            and (str(r["pdb_id"]).upper() not in all_exp)
            and bool(r["emdb_half_info"]["has_two_half_maps"])
        )

    strata = {
        "ALL_UNEXPOSED80_le1024_RNA_ge15": summarize_stratum(
            rows, all_exp, lambda r: base_ok(r) and int(r["max_rna_len"]) >= 15
        ),
        "ALL_UNEXPOSED80_le1024_RNA_ge25": summarize_stratum(
            rows, all_exp, lambda r: base_ok(r) and int(r["max_rna_len"]) >= 25
        ),
        "ONE_P_ONE_R_UNEXPOSED80_le1024_RNA_ge15": summarize_stratum(
            rows, all_exp,
            lambda r: base_ok(r) and int(r["ba1_prot_chains"]) == 1 and int(r["ba1_rna_chains"]) == 1 and int(r["max_rna_len"]) >= 15,
        ),
        "POST_2025_07_01_ALL_UNEXPOSED80_le1024_RNA_ge15": summarize_stratum(
            rows, all_exp, lambda r: base_ok(r) and bool(r["post_2025_07_01"]) and int(r["max_rna_len"]) >= 15
        ),
        "POST_2025_07_01_ONE_P_ONE_R_UNEXPOSED80_le1024_RNA_ge15": summarize_stratum(
            rows, all_exp,
            lambda r: base_ok(r) and bool(r["post_2025_07_01"]) and int(r["ba1_prot_chains"]) == 1 and int(r["ba1_rna_chains"]) == 1 and int(r["max_rna_len"]) >= 15,
        ),
    }

    overlap_exp = sorted(r["pdb_id"].upper() for r in rows if r["pdb_id"].upper() in all_exp)
    out = {
        "schema": "phase6_card7_gate0a_strict_summary_v2",
        "size_cap_rule": "strict_total_assembly_est_tokens_le_1024_incl_all_copies_and_nonpoly_heavy_atoms",
        "input_clustered_v2_path": str(CLUSTERED_V2),
        "input_clustered_v2_sha256": sha256_file(CLUSTERED_V2),
        "exposed_ledger_provenance": {
            "exposed56_sha256": sha256_file(EXP56_PATH),
            "card5_12_sha256": sha256_file(CARD5_PATH),
            "card6_12_sha256": sha256_file(CARD6_PATH),
            "counts": {"exposed56": len(exp56), "card5_12": len(c5), "card6_12": len(c6), "union": len(all_exp)},
            "overlap_with_175_halfmap_rows": overlap_exp,
        },
        "total_halfmap_rows_input": len(rows),
        "strata": strata,
        "OVERALL_GATE0A_FEASIBILITY_PASS": all(v["gate0a_G_ge_6_pass"] for v in strata.values()),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} B, sha256={sha256_file(OUT_JSON)[:16]}...)")
    print(f"Exposed-80 overlap in 175 rows: {len(overlap_exp)} -> {overlap_exp}")
    for k, v in strata.items():
        print(f"  {k:56s}: N={v['N_entries']:3d}, G={v['G_families']:2d}, pass={v['gate0a_G_ge_6_pass']} tok=[{v['token_min']},{v['token_median']},{v['token_max']}]")


if __name__ == "__main__":
    main()
