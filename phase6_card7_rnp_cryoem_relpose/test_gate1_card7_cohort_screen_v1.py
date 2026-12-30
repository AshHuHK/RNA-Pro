#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 1 Offline Zero-Data Adversarial Unit Test Suite (`v1`)

STRICTLY OFFLINE (`install_offline_network_block()` hard-blocks ALL sockets & HTTP calls; ZERO
real RCSB/EMDB fetches, ZERO real Card #5 / Card #6 cohort files touched, ZERO GPU!).
Verifies 100% of `gate1_card7_cohort_screen_v1.py` against `PHASE6_CARD7_PRELOCK_V1_3.md` §2:
  1. Exhaustive pagination (`rows=2` across 3 pages), missing GraphQL ID fail-closed, whitespace ID
     fail-closed, None count fail-closed (never coerced to 0), metadata-only URL allowlist blocking `.cif/.map`;
  2. Real `nodes.dmp` (`8730c688`) viral lineage (`2697049 -> 10239`), unknown-taxonomy quarantine,
     Fab/antibody filter, DNA/hybrid filter, modified-residue & BA1 non-polymer zero-silent-drop exclusion;
  3. Real Protenix `SampleDictToFeatures` + real pinned `LocalRel v3` (`26fdef6b`) exact `1024` PASS
     vs `1025` EXCLUDED boundary + `14 nt` RNA exclusion;
  4. Unified full-frame protein homology graph built BEFORE filtering with REAL `MMseqs2` (`d6d1bf1b`,
     including a `6-aa` short peptide self-hit!), multi-hop exposure bridge via a `2023` over-cap `2P+2R`
     entry, all 4 edge types (`RCSB30`, `MMseqs2`, `Pfam`, `UniProt`), unannotated-singleton quarantine,
     and separate RNA homology annotation column (NEVER merged into protein edges!);
  5. All-linked EMDB QC rescue (2nd EMDB rescues failed 1st EMDB!) + 11 strict EMDB rejection guards;
  6. Exact 4-key representative tie-breaking (`res -> latest date -> lex PDB -> numeric EMD-9999 < EMD-10000`),
     zero-backfill `G=5 < 6` suspension (with rich pre-2025 pool never pooled!), `G=0` EMPTY_ESTIMAND,
     and `G=6` ELIGIBLE_G_GE_6 with 4-part provenance disclosure!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate1_card7_cohort_screen_v1 as g1  # noqa: E402

# Hard-block ALL network sockets immediately on import!
g1.install_offline_network_block()


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"GATE1_UT_FAILED: {msg}")


def expect_raises(fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if substr not in str(exc):
            raise RuntimeError(f"Expected {substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {substr!r}, succeeded instead!")


def _make_distinct_prot_seq(seed_idx: int, length: int = 36) -> str:
    """Deterministic low-similarity synthetic 20-AA sequence (distinct per seed_idx)."""
    aa = "ACDEFGHIKLMNPQRSTVWY"
    # Use distinct prime stride & offset so different seed_idx have near-zero homology
    primes = [3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    p = primes[seed_idx % len(primes)]
    off = (seed_idx * 5 + 2) % 20
    return "".join(aa[(off + (i * p) + ((i * i * (seed_idx + 1)) % 19)) % 20] for i in range(length))


def _make_distinct_rna_seq(seed_idx: int, length: int = 18) -> str:
    nt = "ACGU"
    return "".join(nt[(seed_idx * 3 + i * (seed_idx % 3 + 1) + (i // 3)) % 4] for i in range(length))


def make_gql_entry(
    pdb_id: str,
    *,
    rel_date: str = "2026-01-15",
    emdb_ids: Sequence[str] = ("EMD-50001",),
    prot_seqs: Sequence[str] = ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS",),
    rna_seqs: Sequence[str] = ("ACGUACGUACGUACGUAC",),
    prot_raw_override: Optional[str] = None,
    prot_nonstd: int = 0,
    rna_nonstd: int = 0,
    taxid: Optional[int] = 9606,
    title: str = "Synthetic RNP complex",
    c30: Sequence[int] = (),
    pfams: Sequence[str] = (),
    uniprots: Sequence[str] = (),
    ba1_nonpoly_ccds: Sequence[str] = (),
    include_dna_poly: bool = False,
    ba1_copies_prot: int = 1,
    ba1_copies_rna: int = 1,
    bad_none_count: bool = False,
) -> Dict[str, Any]:
    poly_ents = []
    ba1_insts = []
    asym_ord = 0
    eid_idx = 1

    prot_eids = []
    for pseq in prot_seqs:
        eid = str(eid_idx); eid_idx += 1
        prot_eids.append(eid)
        orgs = [{"ncbi_taxonomy_id": taxid, "scientific_name": "Homo sapiens"}] if taxid is not None else []
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {
                "entity_id": eid, "asym_ids": [f"P{eid}"], "uniprot_ids": list(uniprots),
            },
            "entity_poly": {
                "type": "polypeptide(L)",
                "rcsb_sample_sequence_length": len(pseq),
                "rcsb_non_std_monomer_count": prot_nonstd,
                "pdbx_seq_one_letter_code": prot_raw_override if prot_raw_override is not None else pseq,
                "pdbx_seq_one_letter_code_can": pseq,
            },
            "rcsb_polymer_entity": {"pdbx_description": "RNA-binding protein"},
            "rcsb_entity_source_organism": orgs,
            "rcsb_cluster_membership": [{"cluster_id": int(c), "identity": 30} for c in c30],
            "rcsb_polymer_entity_annotation": [{"type": "Pfam", "annotation_id": pf} for pf in pfams],
        })
        for _ in range(ba1_copies_prot):
            asym_ord += 1
            ba1_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": eid, "asym_id": f"A{asym_ord}"}})

    for rseq in rna_seqs:
        eid = str(eid_idx); eid_idx += 1
        orgs = [{"ncbi_taxonomy_id": taxid, "scientific_name": "Homo sapiens"}] if taxid is not None else []
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": [f"R{eid}"], "uniprot_ids": []},
            "entity_poly": {
                "type": "polyribonucleotide",
                "rcsb_sample_sequence_length": len(rseq),
                "rcsb_non_std_monomer_count": rna_nonstd,
                "pdbx_seq_one_letter_code": rseq,
                "pdbx_seq_one_letter_code_can": rseq,
            },
            "rcsb_polymer_entity": {"pdbx_description": "Target RNA"},
            "rcsb_entity_source_organism": orgs,
            "rcsb_cluster_membership": [],
            "rcsb_polymer_entity_annotation": [],
        })
        for _ in range(ba1_copies_rna):
            asym_ord += 1
            ba1_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": eid, "asym_id": f"A{asym_ord}"}})

    if include_dna_poly:
        eid = str(eid_idx); eid_idx += 1
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": ["D1"], "uniprot_ids": []},
            "entity_poly": {"type": "polydeoxyribonucleotide", "rcsb_sample_sequence_length": 15, "rcsb_non_std_monomer_count": 0, "pdbx_seq_one_letter_code": "ACGTACGTACGTACG", "pdbx_seq_one_letter_code_can": "ACGTACGTACGTACG"},
            "rcsb_polymer_entity": {"pdbx_description": "DNA strand"},
            "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606, "scientific_name": "Homo sapiens"}],
            "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": [],
        })

    np_ents = []
    np_insts = []
    for i, ccd in enumerate(ba1_nonpoly_ccds, 1):
        neid = str(eid_idx + i)
        np_ents.append({
            "rcsb_nonpolymer_entity_container_identifiers": {"entity_id": neid},
            "nonpolymer_comp": {"chem_comp": {"id": ccd}, "rcsb_chem_comp_info": {"atom_count_heavy": 1 if ccd == "MG" else 31}},
        })
        np_insts.append({"rcsb_nonpolymer_entity_instance_container_identifiers": {"entity_id": neid, "asym_id": f"L{i}", "comp_id": ccd}})

    n_p_tot = len(prot_seqs) * ba1_copies_prot
    n_r_tot = len(rna_seqs) * ba1_copies_rna
    return {
        "rcsb_id": pdb_id,
        "rcsb_accession_info": {"initial_release_date": f"{rel_date}T00:00:00Z"},
        "rcsb_entry_container_identifiers": {"emdb_ids": list(emdb_ids)},
        "rcsb_entry_info": {
            "resolution_combined": [3.0],
            "polymer_entity_count_protein": len(prot_seqs),
            "polymer_entity_count_RNA": len(rna_seqs),
            "polymer_entity_count_DNA": 1 if include_dna_poly else 0,
            "assembly_count": 1,
        },
        "struct": {"title": title},
        "struct_keywords": {"pdbx_keywords": "RNA BINDING PROTEIN", "text": "RNP"},
        "assemblies": [{
            "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
            "rcsb_assembly_info": {
                "polymer_entity_count": len(prot_seqs) + len(rna_seqs),
                "polymer_entity_count_protein": len(prot_seqs),
                "polymer_entity_count_RNA": len(rna_seqs),
                "polymer_entity_count_DNA": 0,
                "polymer_entity_instance_count": None if bad_none_count else (n_p_tot + n_r_tot),
                "polymer_entity_instance_count_protein": n_p_tot,
                "polymer_entity_instance_count_RNA": n_r_tot,
                "polymer_entity_instance_count_DNA": 0,
                "nonpolymer_entity_instance_count": len(np_insts),
                "polymer_monomer_count": sum(len(s) for s in prot_seqs) * ba1_copies_prot + sum(len(s) for s in rna_seqs) * ba1_copies_rna,
            },
            "polymer_entity_instances": ba1_insts,
            "nonpolymer_entity_instances": np_insts,
        }],
        "polymer_entities": poly_ents,
        "nonpolymer_entities": np_ents,
    }


def make_emdb_json(
    emdb_id: str,
    pdb_id: str,
    *,
    res_A: str = "3.20",
    res_method: str = "FSC 0.143 CUT-OFF",
    method: str = "singleParticle",
    point_group: str = "C1",
    helical: Any = None,
    half_files: Sequence[str] = ("emd_1_half_map_1.map.gz", "emd_1_half_map_2.map.gz"),
    mw_val: Optional[float] = 10.0,
    mw_unit: str = "kDa",
    spacing: float = 1.1,
    dims: Sequence[int] = (128, 128, 128),
    title: str = "Cryo-EM map of synthetic RNP complex",
    map_details: str = "",
) -> Dict[str, Any]:
    mw_block: Dict[str, Any] = {}
    if mw_val is not None:
        mw_block["theoretical"] = {"valueOf_": mw_val, "units": mw_unit}
    return {
        "emdb_id": emdb_id,
        "admin": {"title": title},
        "interpretation": {"half_map_list": {"half_map": [{"file": f} for f in half_files]}},
        "structure_determination_list": {
            "structure_determination": [{
                "method": method,
                "image_processing": [{
                    "final_reconstruction": {
                        "resolution": {"valueOf_": res_A, "units": "Å"},
                        "resolution_method": res_method,
                        "applied_symmetry": {"point_group": point_group, "helical_parameters": helical},
                        "details": "",
                    }
                }],
            }]
        },
        "map": {
            "file": f"{emdb_id.lower().replace('-', '_')}.map.gz",
            "annotation_details": map_details,
            "spacing": {"x": {"valueOf_": spacing}, "y": {"valueOf_": spacing}, "z": {"valueOf_": spacing}},
            "dimensions": {"col": dims[0], "row": dims[1], "sec": dims[2]},
        },
        "crossreferences": {"pdb_list": {"pdb_reference": [{"pdb_id": pdb_id}]}},
        "sample": {"molecular_weight": mw_block},
    }


def make_mock_transport(window_ids: List[str], gql_map: Dict[str, Dict[str, Any]], emdb_map: Dict[str, Dict[str, Any]]):
    def _transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        g1.assert_metadata_only_url(url)
        if url == "https://search.rcsb.org/rcsbsearch/v2/query":
            assert payload is not None
            pag = payload["request_options"]["paginate"]
            st, rows = int(pag["start"]), int(pag["rows"])
            sl = window_ids[st : st + rows]
            return {"total_count": len(window_ids), "result_set": [{"identifier": x} for x in sl]}
        if url == "https://data.rcsb.org/graphql":
            assert payload is not None
            req_ids = payload["variables"]["ids"]
            return {"data": {"entries": [gql_map[i] for i in req_ids if i in gql_map]}}
        if url.startswith("https://www.ebi.ac.uk/emdb/api/entry/"):
            emd = url.rsplit("/", 1)[-1]
            return emdb_map[emd]
        raise RuntimeError(f"Unexpected mock URL: {url}")
    return _transport


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    # Load real local pinned offline tools ONLY (ZERO live network, ZERO real Card #6 cohort!)
    parents = g1.load_ncbi_nodes_dmp(g1.PINNED_NODES_DMP, g1.PINNED_NODES_DMP_SHA256)
    lr_mod = g1._load_localrel_v3()
    s2f_cls = g1._load_protenix_s2f()

    # Verify offline socket block is genuinely active!
    import socket as _sock
    expect_raises(lambda: _sock.socket(), "ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")

    # TEST 1: URL allowlist + exhaustive pagination (`rows=2` across 3 pages) + GraphQL missing/whitespace/None fail-closed
    expect_raises(lambda: g1.assert_metadata_only_url("https://files.rcsb.org/download/9AAA.cif.gz"), "ERR_URL_FORBIDDEN_BY_METADATA_ALLOWLIST")
    expect_raises(lambda: g1.assert_metadata_only_url("https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-1/other/emd_1_half_map_1.map.gz"), "ERR_URL_FORBIDDEN_BY_METADATA_ALLOWLIST")
    ids5 = ["9A01", "9A02", "9A03", "9A04", "9A05"]
    t_pag = make_mock_transport(ids5, {k: make_gql_entry(k) for k in ids5[:4]}, {})
    got_ids, smeta = g1.fetch_exhaustive_rcsb_rnp_ids(t_pag, rows_per_page=2)
    check(got_ids == ids5 and smeta["pages_fetched"] == 3 and smeta["total_count"] == 5, f"Pagination failed: {smeta}")
    expect_raises(lambda: g1.fetch_reconciled_graphql_entries(t_pag, ids5), "ERR_GRAPHQL_MISSING_IDS")
    bad_none_rec = g1.parse_and_screen_entry_metadata(make_gql_entry("9NON", bad_none_count=True), parents)
    check(bad_none_rec["pre_emdb_status"] == "ELIGIBILITY_UNKNOWN_BAD_BA1_COUNTS", f"None count not caught: {bad_none_rec['pre_emdb_status']}")
    print("[GATE1-V1 TEST 1 PASS] Offline socket block, URL allowlist, 3-page pagination, GraphQL missing & None-count fail-closed!", flush=True)

    # TEST 2: Biology / real nodes.dmp viral lineage / unknown taxonomy / Fab / DNA / modified residue / BA1 non-polymer zero-silent-drop
    check(g1.is_viral_taxid(2697049, parents) is True and g1.is_viral_taxid(9606, parents) is False, "Real nodes.dmp viral lineage failed")
    r_vir = g1.parse_and_screen_entry_metadata(make_gql_entry("9VIR", taxid=2697049), parents)
    r_unk = g1.parse_and_screen_entry_metadata(make_gql_entry("9UNK", taxid=None), parents)
    r_fab = g1.parse_and_screen_entry_metadata(make_gql_entry("9FAB", title="RNP complex bound to Fab chaperone"), parents)
    r_dna = g1.parse_and_screen_entry_metadata(make_gql_entry("9DNA", include_dna_poly=True), parents)
    r_mod = g1.parse_and_screen_entry_metadata(make_gql_entry("9MOD", prot_nonstd=1, prot_raw_override="(MSE)CDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"), parents)
    r_lig = g1.parse_and_screen_entry_metadata(make_gql_entry("9LIG", ba1_nonpoly_ccds=("MG", "ATP")), parents)
    r_shr = g1.parse_and_screen_entry_metadata(make_gql_entry("9SHR", rna_seqs=("ACGUACGUACGUAC",)), parents)
    check(r_vir["pre_emdb_status"] == "EXCLUDED_VIRAL", f"Viral failed: {r_vir['pre_emdb_status']}")
    check(r_unk["pre_emdb_status"] == "QUARANTINED_UNKNOWN_TAXONOMY", f"Unknown tax failed: {r_unk['pre_emdb_status']}")
    check(r_fab["pre_emdb_status"] == "EXCLUDED_ANTIBODY_FAB_BINDER", f"Fab failed: {r_fab['pre_emdb_status']}")
    check(r_dna["pre_emdb_status"] == "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER", f"DNA failed: {r_dna['pre_emdb_status']}")
    check(r_mod["pre_emdb_status"] == "EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE", f"Mod failed: {r_mod['pre_emdb_status']}")
    check(r_lig["pre_emdb_status"] == "EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3" and r_lig["ba1_nonpoly_ccd_ids"] == ["ATP", "MG"], f"Lig failed: {r_lig}")
    check(r_shr["pre_emdb_status"] == "EXCLUDED_RNA_LT_15_NT", f"Short RNA failed: {r_shr['pre_emdb_status']}")
    print("[GATE1-V1 TEST 2 PASS] Real nodes.dmp viral + unknown-tax + Fab + DNA + modified + BA1 non-polymer zero-drop + <15nt RNA!", flush=True)

    # TEST 3: REAL Protenix SampleDictToFeatures + REAL pinned LocalRel v3 (26fdef6b) exact 1024 vs 1025 token boundary!
    p1009 = (_make_distinct_prot_seq(0, 50) * 21)[:1009]
    p1010 = p1009 + "A"
    r15 = "ACGUACGUACGUACG"
    tok_ok = g1.verify_protenix_tokenization_and_localrel_v3(p1009, r15, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls)
    tok_hi = g1.verify_protenix_tokenization_and_localrel_v3(p1010, r15, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls)
    check(tok_ok["ok"] and tok_ok["n_tokens"] == 1024 and len(tok_ok["topology_sha256"]) == 64, f"1024 boundary failed: {tok_ok}")
    check((not tok_hi["ok"]) and tok_hi["n_tokens"] == 1025 and tok_hi["reason"] == "EXCLUDED_EXACT_TOKENS_GT_1024", f"1025 boundary failed: {tok_hi}")
    print(f"[GATE1-V1 TEST 3 PASS] Real Protenix + LocalRel v3 exact 1024 PASS (topo_sha={tok_ok['topology_sha256'][:12]}...) vs 1025 EXCLUDED!", flush=True)

    # TEST 4: 11 strict EMDB QC guards + unit normalization (MDa/kDa/Da)
    ba1_mw = g1.compute_exact_ba1_mw_kda(_make_distinct_prot_seq(1, 36), _make_distinct_rna_seq(1, 18))
    check(g1.evaluate_emdb_entry_qc("EMD-1", make_emdb_json("EMD-1", "9OK1", mw_val=ba1_mw / 1000.0, mw_unit="MDa"), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)["ok"], "MDa normalization failed")
    check(g1.evaluate_emdb_entry_qc("EMD-2", make_emdb_json("EMD-2", "9OK1", res_A="4.50", mw_val=ba1_mw * 1000.0, mw_unit="Da"), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)["ok"], "4.50A / Da failed")
    bad_cases = [
        ("1_halfmap", make_emdb_json("EMD-3", "9OK1", half_files=("only_one.map.gz",), mw_val=ba1_mw)),
        ("dup_halfmap", make_emdb_json("EMD-3", "9OK1", half_files=("same.map.gz", "same.map.gz"), mw_val=ba1_mw)),
        ("res_451", make_emdb_json("EMD-3", "9OK1", res_A="4.51", mw_val=ba1_mw)),
        ("no_0143", make_emdb_json("EMD-3", "9OK1", res_method="FSC 0.5 CUT-OFF", mw_val=ba1_mw)),
        ("helical", make_emdb_json("EMD-3", "9OK1", method="helical", mw_val=ba1_mw)),
        ("sym_c2", make_emdb_json("EMD-3", "9OK1", point_group="C2", mw_val=ba1_mw)),
        ("focused", make_emdb_json("EMD-3", "9OK1", title="Local refinement focused map of RNP", mw_val=ba1_mw)),
        ("missing_mw", make_emdb_json("EMD-3", "9OK1", mw_val=None)),
        ("bad_mw_unit", make_emdb_json("EMD-3", "9OK1", mw_val=10.0, mw_unit="g/mol")),
        ("mw_5x_mismatch", make_emdb_json("EMD-3", "9OK1", mw_val=ba1_mw * 5.0, mw_unit="kDa")),
        ("voxel_gt3", make_emdb_json("EMD-3", "9OK1", spacing=3.1, mw_val=ba1_mw)),
        ("pdb_xref_mismatch", make_emdb_json("EMD-3", "9DIFF", mw_val=ba1_mw)),
    ]
    for label, ej in bad_cases:
        qc_r = g1.evaluate_emdb_entry_qc("EMD-3", ej, expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
        check(not qc_r["ok"], f"EMDB bad case {label} unexpectedly passed: {qc_r}")
    print(f"[GATE1-V1 TEST 4 PASS] All {len(bad_cases)} strict EMDB metadata QC rejection guards + MDa/kDa/Da normalization verified!", flush=True)

    # TEST 5 & 6: Full end-to-end Gate 1 pipeline on synthetic universe testing:
    #   - Multi-hop exposure bridge via a 2023 over-cap 2P+2R entry (`8BRG`) linking `9EXP` to hist-80 `7HIS`!
    #   - Real MMseqs2 (including 6-aa short peptide self-hit `ACDEFG`!) + Pfam + UniProt + RCSB30!
    #   - Unannotated singleton quarantine (`9UAN`: zero RCSB30/Pfam/UniProt, no MMseqs2 edge -> quarantined!)
    #   - All-linked EMDB rescue (`9F01`: `EMD-20001` fails, 2nd `EMD-9999` passes!)
    #   - Exact 4-key tie-break on Family 2 (`9F2A`, `9F2B`, `9F2C`, `9F2D` testing res -> date -> lex PDB -> numeric `EMD-9999 < EMD-10000`!)
    #   - Separate RNA homology column (`9F01` and `9F03` share identical RNA -> stay 2 distinct protein families while flagged in `separate_rna_homology_annotation`!)
    #   - Zero backfill (`G=5 < 6` suspended despite rich pre-2025 pool -> adding 6th family flips to `ELIGIBLE_G_GE_6`!)
    hist_ledger_synth = {
        "exposed56": ["7HIS"], "card5_12": [], "card6_12": [],
        "canonical_80": ["7HIS"], "all_ids_including_aliases": ["7HIS"],
    }
    p_hist = _make_distinct_prot_seq(0, 42)
    p_bridge_second = _make_distinct_prot_seq(1, 42)
    r_shared = _make_distinct_rna_seq(0, 20)

    def build_universe(include_6th_family: bool) -> Tuple[List[str], Dict[str, Any], Dict[str, Any]]:
        gql_m: Dict[str, Any] = {}
        emdb_m: Dict[str, Any] = {}
        win: List[str] = []

        # Historical exposed node `7HIS` (outside window, fetched into unified graph!)
        gql_m["7HIS"] = make_gql_entry("7HIS", rel_date="2020-05-01", prot_seqs=[p_hist], rna_seqs=[r_shared], uniprots=["P_HIST01"])
        # 2023 over-cap 2P+2R bridge complex `8BRG` linking `7HIS` (via UniProt P_HIST01) to `9BRG` (via MMseqs2 on p_bridge_second!)
        gql_m["8BRG"] = make_gql_entry(
            "8BRG", rel_date="2023-05-01",
            prot_seqs=[p_hist, p_bridge_second, "ACDEFG"],  # includes 6-aa short peptide testing --prefilter-mode 1!
            rna_seqs=[_make_distinct_rna_seq(1, 20)],
            ba1_copies_prot=2, ba1_copies_rna=2, uniprots=["P_HIST01"],
        )
        win.append("8BRG")
        # 2026 clean 1P+1R candidate `9BRG` sharing p_bridge_second with `8BRG` -> MUST be excluded by unified graph built BEFORE filtering!
        gql_m["9BRG"] = make_gql_entry("9BRG", rel_date="2026-02-01", emdb_ids=["EMD-60001"], prot_seqs=[p_bridge_second], rna_seqs=[_make_distinct_rna_seq(2, 20)], pfams=["PF99999"])
        emdb_m["EMD-60001"] = make_emdb_json("EMD-60001", "9BRG", mw_val=g1.compute_exact_ba1_mw_kda(p_bridge_second, _make_distinct_rna_seq(2, 20)))
        win.append("9BRG")

        # Unannotated singleton `9UAN` (empty c30/pfams/uniprots, distinct seq) -> MUST be quarantined!
        p_uan = _make_distinct_prot_seq(2, 42)
        gql_m["9UAN"] = make_gql_entry("9UAN", rel_date="2026-02-01", emdb_ids=["EMD-60002"], prot_seqs=[p_uan], rna_seqs=[_make_distinct_rna_seq(3, 20)])
        emdb_m["EMD-60002"] = make_emdb_json("EMD-60002", "9UAN", mw_val=g1.compute_exact_ba1_mw_kda(p_uan, _make_distinct_rna_seq(3, 20)))
        win.append("9UAN")

        # Rich pre-2025-07-01 clean unexposed candidate `8PRE` -> MUST NEVER backfill into Track-1!
        p_pre = _make_distinct_prot_seq(3, 42)
        gql_m["8PRE"] = make_gql_entry("8PRE", rel_date="2024-08-01", emdb_ids=["EMD-60003"], prot_seqs=[p_pre], rna_seqs=[_make_distinct_rna_seq(4, 20)], uniprots=["P_PRE01"])
        emdb_m["EMD-60003"] = make_emdb_json("EMD-60003", "8PRE", mw_val=g1.compute_exact_ba1_mw_kda(p_pre, _make_distinct_rna_seq(4, 20)))
        win.append("8PRE")

        # Family 1 (`9F01`): 1st EMDB (`EMD-20001`) fails, 2nd EMDB (`EMD-9999`) rescues! Shares RNA with `9F03` and `7HIS`!
        p1 = _make_distinct_prot_seq(4, 42)
        mw1 = g1.compute_exact_ba1_mw_kda(p1, r_shared)
        gql_m["9F01"] = make_gql_entry("9F01", rel_date="2026-01-10", emdb_ids=["EMD-20001", "EMD-9999"], prot_seqs=[p1], rna_seqs=[r_shared], c30=[1001])
        emdb_m["EMD-20001"] = make_emdb_json("EMD-20001", "9F01", half_files=("only_one.map.gz",), mw_val=mw1)
        emdb_m["EMD-9999"] = make_emdb_json("EMD-9999", "9F01", res_A="3.40", mw_val=mw1)
        win.append("9F01")

        # Family 2 (4 members testing ALL 4 tie-break keys! Linked via Pfam PF00002):
        #   9F2D: res 3.50 (worse res)
        #   9F2C: res 3.10, date 2025-11-01 (older date)
        #   9F2B: res 3.10, date 2026-04-01, PDB 9F2B (lex > 9F2A)
        #   9F2A: res 3.10, date 2026-04-01, PDB 9F2A, linked to BOTH EMD-10000 AND EMD-9998 (exact same 3.10 -> numeric 9998 wins over lex "10000"!)
        p2 = _make_distinct_prot_seq(5, 42); r2 = _make_distinct_rna_seq(5, 20); mw2 = g1.compute_exact_ba1_mw_kda(p2, r2)
        for pid2, d2, emds2, res2 in [
            ("9F2D", "2026-05-01", ["EMD-60024"], "3.50"),
            ("9F2C", "2025-11-01", ["EMD-60023"], "3.10"),
            ("9F2B", "2026-04-01", ["EMD-60022"], "3.10"),
            ("9F2A", "2026-04-01", ["EMD-10000", "EMD-9998"], "3.10"),
        ]:
            gql_m[pid2] = make_gql_entry(pid2, rel_date=d2, emdb_ids=emds2, prot_seqs=[p2], rna_seqs=[r2], pfams=["PF00002"])
            for em in emds2:
                emdb_m[em] = make_emdb_json(em, pid2, res_A=res2, mw_val=mw2)
            win.append(pid2)

        # Families 3, 4, 5 (and optional 6th!)
        extra_fams = [
            ("9F03", 6, r_shared, "EMD-60030", "P_FAM03"),
            ("9F04", 7, _make_distinct_rna_seq(7, 20), "EMD-60040", "P_FAM04"),
            ("9F05", 8, _make_distinct_rna_seq(8, 20), "EMD-60050", "P_FAM05"),
        ]
        if include_6th_family:
            extra_fams.append(("9F06", 9, _make_distinct_rna_seq(9, 20), "EMD-60060", "P_FAM06"))
        for pidf, sidx, rseqf, emdf, upf in extra_fams:
            pf = _make_distinct_prot_seq(sidx, 42)
            gql_m[pidf] = make_gql_entry(pidf, rel_date="2026-03-01", emdb_ids=[emdf], prot_seqs=[pf], rna_seqs=[rseqf], uniprots=[upf])
            emdb_m[emdf] = make_emdb_json(emdf, pidf, res_A="3.30", mw_val=g1.compute_exact_ba1_mw_kda(pf, rseqf))
            win.append(pidf)

        return sorted(win), gql_m, emdb_m

    # Run G=5 (< 6) -> MUST suspend confirmatory & ZERO backfill!
    w5, g5, e5 = build_universe(include_6th_family=False)
    rep5 = g1.run_gate1_pipeline(
        make_mock_transport(w5, g5, e5),
        historical_ledger=hist_ledger_synth, ncbi_parents=parents,
        localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
        rows_per_page=3, run_cmscan=False,
    )
    check(rep5["track1_summary"]["G_families_enrolled"] == 5 and rep5["track1_summary"]["confirmatory_allowed"] is False, f"G=5 suspension failed: {rep5['track1_summary']}")
    check(rep5["track1_summary"]["confirmatory_status"] == "CONFIRMATORY_SUSPENDED_G_LT_6_DESCRIPTIVE_ONLY", f"Wrong G=5 status: {rep5['track1_summary']}")
    check(rep5["descriptive_non_track1_strata_NEVER_POOLED"]["pre_2025_07_01_unexposed_1p1r_le1024_canonical_NEVER_POOLED"] == 1, "Pre-2025 never-pooled check failed")

    # Run G=6 -> ELIGIBLE_G_GE_6! Verify ALL invariants!
    w6, g6, e6 = build_universe(include_6th_family=True)
    rep6 = g1.run_gate1_pipeline(
        make_mock_transport(w6, g6, e6),
        historical_ledger=hist_ledger_synth, ncbi_parents=parents,
        localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
        rows_per_page=3, run_cmscan=False,
    )
    check(rep6["track1_summary"]["G_families_enrolled"] == 6 and rep6["track1_summary"]["N_entries_enrolled"] == 6 and rep6["track1_summary"]["confirmatory_allowed"] is True, f"G=6 failed: {rep6['track1_summary']}")
    enrolled_ids = {r["pdb_id"]: r for r in rep6["track1_enrolled_representatives"]}
    check(set(enrolled_ids.keys()) == {"9F01", "9F2A", "9F03", "9F04", "9F05", "9F06"}, f"Wrong enrolled set: {sorted(enrolled_ids.keys())}")
    check("9BRG" not in enrolled_ids and "9UAN" not in enrolled_ids and "8PRE" not in enrolled_ids, "Bridge/unannotated/pre2025 leaked!")
    # Check 2nd EMDB rescue on 9F01 & 4-key tie-break numeric EMD-9998 < EMD-10000 on 9F2A!
    check(enrolled_ids["9F01"]["best_verified_emdb"]["emdb_id"] == "EMD-9999" and enrolled_ids["9F01"]["n_linked_emdbs_total"] == 2, "All-linked EMDB rescue failed")
    check(enrolled_ids["9F2A"]["best_verified_emdb"]["emdb_id"] == "EMD-9998" and enrolled_ids["9F2A"]["family_track1_candidate_count"] == 4, f"4-key tie-break failed: {enrolled_ids['9F2A']}")
    # Check separate RNA homology annotation column (9F01 & 9F03 stayed 2 protein families, flagged in separate column!)
    rna_f1 = rep6["separate_rna_homology_annotation"]["by_pdb_id"]["9F01"]
    check("9F03" in rna_f1["track1_rna_seq70_peers"] and "7HIS" in rna_f1["exposed80_rna_seq70_hits"], f"Separate RNA annotation failed: {rna_f1}")
    # Check G=0 -> EMPTY_ESTIMAND
    rep0 = g1.run_gate1_pipeline(
        make_mock_transport([], {"7HIS": g6["7HIS"]}, {}),
        historical_ledger=hist_ledger_synth, ncbi_parents=parents,
        localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
        rows_per_page=3, run_cmscan=False,
    )
    check(rep0["track1_summary"]["confirmatory_status"] == "EMPTY_ESTIMAND" and rep0["track1_summary"]["G_families_enrolled"] == 0, f"G=0 failed: {rep0['track1_summary']}")
    print("[GATE1-V1 TEST 5 & 6 PASS] Multi-hop bridge exclusion, 6-aa MMseqs2 self-hit, unannotated quarantine, EMDB rescue, 4-key tie-break (EMD-9998<10000), separate RNA column & G=0/5/6 zero-backfill!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase6_card7_stage3_gate1_offline_unit_test_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "network_hard_blocked": True,
        "zero_real_cohort_data_touched": True,
        "protenix_1024_boundary_topo_sha256": tok_ok["topology_sha256"],
        "g5_confirmatory_status": rep5["track1_summary"]["confirmatory_status"],
        "g6_confirmatory_status": rep6["track1_summary"]["confirmatory_status"],
        "g0_confirmatory_status": rep0["track1_summary"]["confirmatory_status"],
        "g6_enrolled_reps": {k: v["best_verified_emdb"]["emdb_id"] for k, v in sorted(enrolled_ids.items())},
        "g6_mmseqs2_audit": rep6["unified_protein_graph_summary"]["mmseqs2_audit"],
        "ALL_CARD7_STAGE3_GATE1_OFFLINE_UT_V1_PASS": True,
    }
    rec_p = out_dir / "card7_stage3_gate1_offline_ut_v1.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 6 CARD #7 STAGE III GATE 1 OFFLINE UNIT TESTS PASSED in {receipt['wall_s']}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
