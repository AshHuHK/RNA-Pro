#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 1 Offline Zero-Data Adversarial Unit Test Suite (`v2`)
(Directly tests 100% of Codex #1 `§307.3 #1–#5` counterexamples + real pinned `cmscan` Rfam 14.9,
`MMseqs2`, `nodes.dmp`, Protenix `SampleDictToFeatures`, and `LocalRel v3` — STRICTLY OFFLINE!)
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate1_card7_cohort_screen_v2 as g1  # noqa: E402

g1.install_offline_network_block()

# Synthetic canonical yeast tRNA-Phe sequence (76 nt) for real cmscan Rfam 14.9 hit-parsing proof (RF00005)
SYNTH_TRNA_PHE_76 = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA"


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"GATE1_V2_UT_FAILED: {msg}")


def expect_raises(fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if substr not in str(exc):
            raise RuntimeError(f"Expected {substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {substr!r}, succeeded instead!")


def _make_distinct_prot_seq(seed_idx: int, length: int = 36) -> str:
    aa = "ACDEFGHIKLMNPQRSTVWY"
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
    taxids: Sequence[Optional[int]] = (9606,),
    title: str = "Synthetic RNP complex",
    c30: Sequence[int] = (),
    pfams: Sequence[str] = (),
    uniprots: Sequence[str] = (),
    ba1_nonpoly_ccds: Sequence[str] = (),
    nonpoly_count_override: Optional[int] = None,
    include_dna_poly: bool = False,
    dna_count_override: Optional[int] = None,
    ba1_copies_prot: int = 1,
    ba1_copies_rna: int = 1,
    bad_none_count: bool = False,
    dup_ba1: bool = False,
    mismatch_asym: bool = False,
    declared_len_override: Optional[int] = None,
    monomer_count_override: Optional[int] = None,
    empty_poly_ents: bool = False,
) -> Dict[str, Any]:
    if empty_poly_ents:
        return {
            "rcsb_id": pdb_id,
            "rcsb_accession_info": {"initial_release_date": f"{rel_date}T00:00:00Z"},
            "rcsb_entry_container_identifiers": {"emdb_ids": list(emdb_ids)},
            "rcsb_entry_info": {"polymer_entity_count_protein": 0, "polymer_entity_count_RNA": 0, "polymer_entity_count_DNA": 0},
            "struct": {"title": title},
            "struct_keywords": {"pdbx_keywords": "", "text": ""},
            "assemblies": [], "polymer_entities": [], "nonpolymer_entities": [],
        }

    poly_ents = []
    ba1_insts = []
    eid_idx = 1

    orgs_list = [
        {"ncbi_taxonomy_id": tid, "scientific_name": "Homo sapiens"} for tid in taxids
    ]

    for pseq in prot_seqs:
        eid = str(eid_idx); eid_idx += 1
        asyms = [f"P{eid}_{k}" for k in range(1, ba1_copies_prot + 1)]
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {
                "entity_id": eid, "asym_ids": asyms, "uniprot_ids": list(uniprots),
            },
            "entity_poly": {
                "type": "polypeptide(L)",
                "rcsb_sample_sequence_length": declared_len_override if declared_len_override is not None else len(pseq),
                "rcsb_non_std_monomer_count": prot_nonstd,
                "pdbx_seq_one_letter_code": prot_raw_override if prot_raw_override is not None else pseq,
                "pdbx_seq_one_letter_code_can": pseq,
            },
            "rcsb_polymer_entity": {"pdbx_description": "RNA-binding protein"},
            "rcsb_entity_source_organism": orgs_list,
            "rcsb_cluster_membership": [{"cluster_id": int(c), "identity": 30} for c in c30],
            "rcsb_polymer_entity_annotation": [{"type": "Pfam", "annotation_id": pf} for pf in pfams],
        })
        for a_id in asyms:
            ba1_insts.append({
                "rcsb_polymer_entity_instance_container_identifiers": {
                    "entity_id": eid,
                    "asym_id": ("WRONG_ASYM" if mismatch_asym else a_id),
                }
            })

    for rseq in rna_seqs:
        eid = str(eid_idx); eid_idx += 1
        asyms = [f"R{eid}_{k}" for k in range(1, ba1_copies_rna + 1)]
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": asyms, "uniprot_ids": []},
            "entity_poly": {
                "type": "polyribonucleotide",
                "rcsb_sample_sequence_length": len(rseq),
                "rcsb_non_std_monomer_count": rna_nonstd,
                "pdbx_seq_one_letter_code": rseq,
                "pdbx_seq_one_letter_code_can": rseq,
            },
            "rcsb_polymer_entity": {"pdbx_description": "Target RNA"},
            "rcsb_entity_source_organism": orgs_list,
            "rcsb_cluster_membership": [],
            "rcsb_polymer_entity_annotation": [],
        })
        for a_id in asyms:
            ba1_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": eid, "asym_id": a_id}})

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
    mono_sum = sum(len(s) for s in prot_seqs) * ba1_copies_prot + sum(len(s) for s in rna_seqs) * ba1_copies_rna
    ba1_rec = {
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
            "nonpolymer_entity_instance_count": nonpoly_count_override if nonpoly_count_override is not None else len(np_insts),
            "polymer_monomer_count": monomer_count_override if monomer_count_override is not None else mono_sum,
        },
        "polymer_entity_instances": ba1_insts,
        "nonpolymer_entity_instances": np_insts,
    }
    return {
        "rcsb_id": pdb_id,
        "rcsb_accession_info": {"initial_release_date": f"{rel_date}T00:00:00Z"},
        "pdbx_database_PDB_obs_spr": [],
        "rcsb_entry_container_identifiers": {"emdb_ids": list(emdb_ids)},
        "rcsb_entry_info": {
            "resolution_combined": [3.0],
            "polymer_entity_count_protein": len(prot_seqs),
            "polymer_entity_count_RNA": len(rna_seqs),
            "polymer_entity_count_DNA": dna_count_override if dna_count_override is not None else (1 if include_dna_poly else 0),
            "assembly_count": 2 if dup_ba1 else 1,
        },
        "struct": {"title": title},
        "struct_keywords": {"pdbx_keywords": "RNA BINDING PROTEIN", "text": "RNP"},
        "assemblies": [ba1_rec, ba1_rec] if dup_ba1 else [ba1_rec],
        "polymer_entities": poly_ents,
        "nonpolymer_entities": np_ents,
    }


def make_emdb_json(
    emdb_id: str,
    pdb_id: str,
    *,
    resp_id_override: Optional[str] = None,
    res_A: str = "3.20",
    res_unit: str = "Å",
    res_method: str = "FSC 0.143 CUT-OFF",
    method: str = "singleParticle",
    point_group: str = "C1",
    second_ip_pg: Optional[str] = None,
    helical: Any = None,
    half_files: Optional[Sequence[str]] = None,
    half_details: Sequence[str] = ("", ""),
    mw_val: Optional[float] = 10.0,
    mw_unit: str = "kDa",
    mw_exp_val: Optional[float] = None,
    supramol_copies: Optional[int] = None,
    macromol_copies: Optional[Sequence[int]] = None,
    spacing: float = 1.1,
    dims: Sequence[int] = (128, 128, 128),
    title: str = "Cryo-EM map of synthetic RNP complex",
    map_details: str = "",
) -> Dict[str, Any]:
    num = emdb_id.split("-")[1]
    hfs = list(half_files) if half_files is not None else [f"emd_{num}_half_map_1.map.gz", f"emd_{num}_half_map_2.map.gz"]
    mw_block: Dict[str, Any] = {}
    if mw_val is not None:
        mw_block["theoretical"] = {"valueOf_": mw_val, "units": mw_unit}
    if mw_exp_val is not None:
        mw_block["experimental"] = {"valueOf_": mw_exp_val, "units": mw_unit}
    ip_list = [{
        "final_reconstruction": {
            "resolution": {"valueOf_": res_A, "units": res_unit},
            "resolution_method": res_method,
            "applied_symmetry": {"point_group": point_group, "helical_parameters": helical},
            "details": "",
        }
    }]
    if second_ip_pg is not None:
        ip_list.append({
            "final_reconstruction": {
                "resolution": {"valueOf_": res_A, "units": res_unit},
                "resolution_method": res_method,
                "applied_symmetry": {"point_group": second_ip_pg, "helical_parameters": None},
                "details": "",
            }
        })
    sample_blk: Dict[str, Any] = {"molecular_weight": mw_block}
    if supramol_copies is not None:
        sample_blk["supramolecule_list"] = {"supramolecule": [{"number_of_copies": supramol_copies}]}
    if macromol_copies is not None:
        sample_blk["macromolecule_list"] = {"macromolecule": [{"number_of_copies": c} for c in macromol_copies]}
    return {
        "emdb_id": resp_id_override if resp_id_override is not None else emdb_id,
        "admin": {"title": title},
        "interpretation": {
            "half_map_list": {
                "half_map": [
                    {"file": f, "annotation_details": half_details[i] if i < len(half_details) else ""}
                    for i, f in enumerate(hfs)
                ]
            }
        },
        "structure_determination_list": {
            "structure_determination": [{"method": method, "image_processing": ip_list}]
        },
        "map": {
            "file": f"emd_{num}.map.gz",
            "annotation_details": map_details,
            "spacing": {"x": {"valueOf_": spacing}, "y": {"valueOf_": spacing}, "z": {"valueOf_": spacing}},
            "dimensions": {"col": dims[0], "row": dims[1], "sec": dims[2]},
        },
        "crossreferences": {"pdb_list": {"pdb_reference": [{"pdb_id": pdb_id}]}},
        "sample": sample_blk,
    }


def make_mock_transport(window_ids: List[str], gql_map: Dict[str, Dict[str, Any]], emdb_map: Dict[str, Dict[str, Any]], *, inject_extra_gql_id: Optional[str] = None):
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
            res = [gql_map[i] for i in req_ids if i in gql_map]
            if inject_extra_gql_id is not None and inject_extra_gql_id in gql_map:
                res.append(gql_map[inject_extra_gql_id])
            return {"data": {"entries": res}}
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
    snap = date(2026, 12, 31)

    parents = g1.load_ncbi_nodes_dmp(g1.PINNED_NODES_DMP, g1.PINNED_NODES_DMP_SHA256)
    lr_mod = g1._load_localrel_v3()
    s2f_cls = g1._load_protenix_s2f()

    import socket as _sock
    expect_raises(lambda: _sock.socket(), "ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")

    # TEST 1 (§307.3 #5): Transport hardening (redirect forbidden, non-JSON Content-Type, >max_bytes, Clash proxy env)
    expect_raises(lambda: g1._NoRedirectHandler().redirect_request(None, None, 302, "Found", {}, "https://evil.example/x.cif"), "ERR_HTTP_REDIRECT_FORBIDDEN")
    class _FakeResp:
        def __init__(self, status: int, ctype: str, body: bytes):
            self.status = status; self.headers = {"Content-Type": ctype}; self._bio = io.BytesIO(body)
        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)
    expect_raises(lambda: g1.read_bounded_json_response(_FakeResp(200, "text/html", b"{}")), "ERR_HTTP_UNEXPECTED_CONTENT_TYPE")
    expect_raises(lambda: g1.read_bounded_json_response(_FakeResp(500, "application/json", b"{}")), "ERR_HTTP_NON_200_STATUS")
    expect_raises(lambda: g1.read_bounded_json_response(_FakeResp(200, "application/json", b" " * 100), max_bytes=32), "ERR_HTTP_RESPONSE_TOO_LARGE")
    check(g1.read_bounded_json_response(_FakeResp(200, "application/json; charset=utf-8", b'{"ok":true}')) == {"ok": True}, "Valid JSON resp failed")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": "", "https_proxy": g1.CLASH_PROXY, "NO_PROXY": "localhost"}, probe_tcp=False), "ERR_CLASH_PROXY_ENV_REQUIRED")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "https_proxy": g1.CLASH_PROXY, "NO_PROXY": "localhost,rcsb.org"}, probe_tcp=False), "ERR_INVALID_NO_PROXY_BYPASS_LIST")
    g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "https_proxy": g1.CLASH_PROXY, "NO_PROXY": "localhost,127.0.0.1,::1"}, probe_tcp=False)
    print("[GATE1-V2 TEST 1 PASS] Transport guards: no-redirect, Content-Type, max_bytes, Clash proxy & NO_PROXY!", flush=True)

    # TEST 2 (§307.3 #3): ALL taxonomy, calendar/future date, BA1/entity/asym/length/DNA/nonpolymer contradictions!
    bad_meta_cases = [
        ("unknown_taxid_999999999", make_gql_entry("9T01", taxids=(999999999,)), "QUARANTINED_UNKNOWN_TAXONOMY"),
        ("mixed_none_taxid", make_gql_entry("9T02", taxids=(9606, None)), "QUARANTINED_UNKNOWN_TAXONOMY"),
        ("invalid_calendar_2025_13_46", make_gql_entry("9T03", rel_date="2025-13-46"), "ELIGIBILITY_UNKNOWN_INVALID_RELEASE_DATE"),
        ("future_date_2027", make_gql_entry("9T04", rel_date="2027-01-01"), "ELIGIBILITY_UNKNOWN_FUTURE_OR_OOB_RELEASE_DATE"),
        ("dup_ba1", make_gql_entry("9T05", dup_ba1=True), "ELIGIBILITY_UNKNOWN_DUPLICATE_BA1"),
        ("mismatch_asym", make_gql_entry("9T06", mismatch_asym=True), "ELIGIBILITY_UNKNOWN_BA1_ASYM_NOT_IN_ENTITY"),
        ("declared_len_1500", make_gql_entry("9T07", declared_len_override=1500), "ELIGIBILITY_UNKNOWN_DECLARED_SEQ_LEN_CONTRADICTION"),
        ("monomer_cnt_1500", make_gql_entry("9T08", monomer_count_override=1500), "ELIGIBILITY_UNKNOWN_BA1_STOICH_OR_MONOMER_CONTRADICTION"),
        ("dna_count_contradiction", make_gql_entry("9T09", dna_count_override=1), "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER"),
        ("mg_listed_with_count_0", make_gql_entry("9T10", ba1_nonpoly_ccds=("MG",), nonpoly_count_override=0), "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_COUNT_CONTRADICTION"),
        ("missing_none_ba1_cnt", make_gql_entry("9T11", bad_none_count=True), "ELIGIBILITY_UNKNOWN_BAD_BA1_COUNTS"),
    ]
    for lbl, ent_j, exp_st in bad_meta_cases:
        r = g1.parse_and_screen_entry_metadata(ent_j, parents, snapshot_date=snap)
        check(r["pre_emdb_status"] == exp_st, f"Case {lbl}: expected {exp_st}, got {r['pre_emdb_status']}")
    print(f"[GATE1-V2 TEST 2 PASS] All {len(bad_meta_cases)} taxonomy/calendar/BA1/nonpoly contradiction guards caught!", flush=True)

    # TEST 3 (§307.3 #4): ALL Codex #1 EMDB counterexamples!
    ba1_mw = g1.compute_exact_ba1_mw_kda(_make_distinct_prot_seq(1, 36), _make_distinct_rna_seq(1, 18))
    check(g1.evaluate_emdb_entry_qc("EMD-100", make_emdb_json("EMD-100", "9OK1", res_A="4.50", mw_val=ba1_mw, mw_exp_val=ba1_mw * 1.1, supramol_copies=1, macromol_copies=(1, 1)), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)["ok"], "Valid EMDB failed")
    bad_emdb_cases = [
        ("resp_id_mismatch", make_emdb_json("EMD-100", "9OK1", resp_id_override="EMD-999", mw_val=ba1_mw)),
        ("other_emdb_halfmaps", make_emdb_json("EMD-100", "9OK1", half_files=("emd_888_half_map_1.map.gz", "emd_888_half_map_2.map.gz"), mw_val=ba1_mw)),
        ("arbitrary_ab_maps", make_emdb_json("EMD-100", "9OK1", half_files=("a.map", "b.mrc"), mw_val=ba1_mw)),
        ("other_0143_method", make_emdb_json("EMD-100", "9OK1", res_method="OTHER 0.143", mw_val=ba1_mw)),
        ("fsc_01439_method", make_emdb_json("EMD-100", "9OK1", res_method="FSC 0.1439", mw_val=ba1_mw)),
        ("res_unit_nm", make_emdb_json("EMD-100", "9OK1", res_unit="nm", mw_val=ba1_mw)),
        ("second_rec_c2", make_emdb_json("EMD-100", "9OK1", second_ip_pg="C2", mw_val=ba1_mw)),
        ("halfmap_details_focused", make_emdb_json("EMD-100", "9OK1", half_details=("focused map of RNA domain", ""), mw_val=ba1_mw)),
        ("supramol_copies_2", make_emdb_json("EMD-100", "9OK1", supramol_copies=2, mw_val=ba1_mw)),
        ("macromol_copies_4", make_emdb_json("EMD-100", "9OK1", macromol_copies=(2, 2), mw_val=ba1_mw)),
        ("th_vs_exp_mw_conflict", make_emdb_json("EMD-100", "9OK1", mw_val=ba1_mw, mw_exp_val=ba1_mw * 3.5)),
        ("tiny_box_volume", make_emdb_json("EMD-100", "9OK1", spacing=0.5, dims=(16, 16, 16), mw_val=ba1_mw)),
        ("res_4_50000000000001", make_emdb_json("EMD-100", "9OK1", res_A="4.50000000000001", mw_val=ba1_mw)),
    ]
    for lbl, ej in bad_emdb_cases:
        qc = g1.evaluate_emdb_entry_qc("EMD-100", ej, expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
        check(not qc["ok"], f"EMDB counterexample {lbl} unexpectedly passed: {qc}")
    print(f"[GATE1-V2 TEST 3 PASS] All {len(bad_emdb_cases)} EMDB evidence-binding counterexamples cleanly rejected!", flush=True)

    # TEST 4 (§307.3 #1 & #2): Real cmscan Rfam 14.9 branch (`run_cmscan=True` on synthetic tRNA + random RNA)
    #   + Historical-80 missing/empty-entity fail-closed (NEVER flips G=5 -> 6!) + unexpected extra GraphQL ID!
    hist_ledger_synth = {
        "exposed56": ["7HIS"], "card5_12": [], "card6_12": [],
        "canonical_80": ["7HIS"], "aliases_by_canonical": {}, "all_ids_including_aliases": ["7HIS"],
    }
    p_hist = _make_distinct_prot_seq(0, 42)
    p_f1 = _make_distinct_prot_seq(4, 42)
    p_f2 = _make_distinct_prot_seq(5, 42)
    r_rand = _make_distinct_rna_seq(2, 22)

    gql_base: Dict[str, Any] = {
        "7HIS": make_gql_entry("7HIS", rel_date="2020-05-01", prot_seqs=[p_hist], rna_seqs=[SYNTH_TRNA_PHE_76], uniprots=["P_HIST01"]),
        "9EXP": make_gql_entry("9EXP", rel_date="2026-02-01", emdb_ids=["EMD-60001"], prot_seqs=[p_hist], rna_seqs=[r_rand], uniprots=["P_HIST01"]),
        "9TRN": make_gql_entry("9TRN", rel_date="2026-03-01", emdb_ids=["EMD-60002"], prot_seqs=[p_f1], rna_seqs=[SYNTH_TRNA_PHE_76], c30=[1001]),
        "9RND": make_gql_entry("9RND", rel_date="2026-03-02", emdb_ids=["EMD-60003"], prot_seqs=[p_f2], rna_seqs=[r_rand], uniprots=["P_FAM02"]),
        "9XTR": make_gql_entry("9XTR", rel_date="2026-03-03", emdb_ids=["EMD-60004"], prot_seqs=[_make_distinct_prot_seq(6, 42)], rna_seqs=[r_rand], uniprots=["P_FAM03"]),
    }
    emdb_base = {
        "EMD-60001": make_emdb_json("EMD-60001", "9EXP", mw_val=g1.compute_exact_ba1_mw_kda(p_hist, r_rand)),
        "EMD-60002": make_emdb_json("EMD-60002", "9TRN", mw_val=g1.compute_exact_ba1_mw_kda(p_f1, SYNTH_TRNA_PHE_76)),
        "EMD-60003": make_emdb_json("EMD-60003", "9RND", mw_val=g1.compute_exact_ba1_mw_kda(p_f2, r_rand)),
    }
    win_ids = ["9EXP", "9RND", "9TRN"]

    # 4a. Missing historical 7HIS -> MUST fail closed (`ERR_GRAPHQL_MISSING_IDS`)!
    gql_no_hist = {k: v for k, v in gql_base.items() if k != "7HIS"}
    expect_raises(
        lambda: g1.run_gate1_pipeline(
            make_mock_transport(win_ids, gql_no_hist, emdb_base),
            historical_ledger=hist_ledger_synth, ncbi_parents=parents,
            localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
            snapshot_date=snap, rows_per_page=2, run_cmscan=False,
        ),
        "ERR_GRAPHQL_MISSING_IDS",
    )
    # 4b. Empty-entity historical 7HIS -> MUST fail closed (`ERR_HISTORICAL_80_INCOMPLETE_OR_EMPTY_PROTEIN_GRAPH_EVIDENCE`)!
    gql_empty_hist = dict(gql_base)
    gql_empty_hist["7HIS"] = make_gql_entry("7HIS", empty_poly_ents=True)
    expect_raises(
        lambda: g1.run_gate1_pipeline(
            make_mock_transport(win_ids, gql_empty_hist, emdb_base),
            historical_ledger=hist_ledger_synth, ncbi_parents=parents,
            localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
            snapshot_date=snap, rows_per_page=2, run_cmscan=False,
        ),
        "ERR_HISTORICAL_80_INCOMPLETE_OR_EMPTY_PROTEIN_GRAPH_EVIDENCE",
    )
    # 4c. Unexpected extra GraphQL ID in batch -> MUST fail closed (`ERR_GQL_UNEXPECTED_EXTRA_ID`)!
    expect_raises(
        lambda: g1.fetch_reconciled_graphql_entries(
            make_mock_transport(win_ids, gql_base, emdb_base, inject_extra_gql_id="9XTR"), win_ids
        ),
        "ERR_GQL_UNEXPECTED_EXTRA_ID",
    )
    # 4d. Complete pipeline WITH REAL `run_cmscan=True` against pinned Rfam 14.9 `frozen_dir`!
    rep_full = g1.run_gate1_pipeline(
        make_mock_transport(win_ids, gql_base, emdb_base),
        historical_ledger=hist_ledger_synth, ncbi_parents=parents,
        localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
        snapshot_date=snap, rows_per_page=2, run_cmscan=True,
    )
    cm_aud = rep_full["separate_rna_homology_annotation"]["cmscan_audit"]
    trn_ann = rep_full["separate_rna_homology_annotation"]["by_pdb_id"]["9TRN"]
    rnd_ann = rep_full["separate_rna_homology_annotation"]["by_pdb_id"]["9RND"]
    check(cm_aud["status"] == "COMPLETED_PINNED_RFAM_14_9" and len(cm_aud["verified_cm_files_sha256"]) == 5, f"cmscan audit bad: {cm_aud}")
    check("RF00005" in trn_ann["rfam_accessions"] and "7HIS" in trn_ann["exposed80_rna_rfam_hits"], f"Synthetic tRNA RF00005 hit missing: {trn_ann}")
    check(rnd_ann["rfam_query_status"] == "RFAM_CONFIRMED_ZERO_HITS", f"Random RNA expected zero hits: {rnd_ann}")
    check(rep_full["track1_summary"]["G_families_enrolled"] == 2 and "9EXP" not in {r["pdb_id"] for r in rep_full["track1_enrolled_representatives"]}, "9EXP leaked!")
    check("per_entry_emdb_audit" in rep_full and "per_entry_dispositions" in rep_full and "unified_protein_graph_full_evidence" in rep_full, "Full audit tables missing!")
    print(f"[GATE1-V2 TEST 4 PASS] Historical-80 fail-closed (missing & empty-entity), extra-GQL-ID caught, AND REAL Rfam 14.9 cmscan verified (RF00005 hit + zero-hit + 5 CM SHAs)!", flush=True)

    # TEST 5: Exact Protenix 1024 vs 1025 token + LocalRel v3 boundary
    p1009 = (_make_distinct_prot_seq(0, 50) * 21)[:1009]
    tok_ok = g1.verify_protenix_tokenization_and_localrel_v3(p1009, "ACGUACGUACGUACG", localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls)
    tok_hi = g1.verify_protenix_tokenization_and_localrel_v3(p1009 + "A", "ACGUACGUACGUACG", localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls)
    check(tok_ok["ok"] and tok_ok["n_tokens"] == 1024 and (not tok_hi["ok"]) and tok_hi["n_tokens"] == 1025, "1024/1025 boundary bad")
    print("[GATE1-V2 TEST 5 PASS] Exact Protenix + LocalRel v3 1024 PASS vs 1025 EXCLUDED verified!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase6_card7_stage3_gate1_offline_unit_test_v2",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "network_hard_blocked": True,
        "zero_real_cohort_data_touched": True,
        "transport_guards_verified": True,
        "n_meta_ba1_tax_contradiction_guards_verified": len(bad_meta_cases),
        "n_emdb_counterexamples_rejected": len(bad_emdb_cases),
        "historical_80_missing_and_empty_fail_closed_verified": True,
        "real_rfam14_9_cmscan_verified": {
            "status": cm_aud["status"],
            "n_cm_files_sha_verified": len(cm_aud["verified_cm_files_sha256"]),
            "synth_trna_rfam_hits": trn_ann["rfam_accessions"],
            "synth_rand_status": rnd_ann["rfam_query_status"],
            "tblout_data_rows_sha256": cm_aud["tblout_data_rows_sha256"],
        },
        "protenix_1024_boundary_topo_sha256": tok_ok["topology_sha256"],
        "ALL_CARD7_STAGE3_GATE1_OFFLINE_UT_V2_PASS": True,
    }
    rec_p = out_dir / "card7_stage3_gate1_offline_ut_v2.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 5 CARD #7 STAGE III GATE 1 v2 OFFLINE TESTS PASSED in {receipt['wall_s']}s! ===")


if __name__ == "__main__":
    main()
