#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 1 Offline Zero-Data Adversarial Unit Test Suite (`v5`)
(Closes 100% of Codex #1 `§311.3`, `§315.3`, `§315.4`, AND `§319.3 #1–#3` nested wrapped DNA,
explicit D-polypeptide & L/D conflict, plus persistent `verified_sample_macromol_types` audit!)
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import io
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate1_card7_cohort_screen_v7 as g1  # noqa: E402

g1.install_offline_network_block()

SYNTH_TRNA_PHE_76 = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA"


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"GATE1_V7_UT_FAILED: {msg}")


def expect_raises(fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if substr not in str(exc):
            raise RuntimeError(f"Expected {substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {substr!r}, succeeded instead!")


def _make_distinct_prot_seq(seed_idx: int, length: int = 90) -> str:
    import hashlib
    aa = "ACDEFGHIKLMNPQRSTVWY"
    out: List[str] = []
    blk = 0
    while len(out) < length:
        dig = hashlib.sha256(f"card7_g1v3_orth_prot_{seed_idx}_{blk}".encode("utf-8")).digest()
        for b in dig:
            if len(out) >= length:
                break
            out.append(aa[b % 20])
        blk += 1
    return "".join(out)


def _make_distinct_rna_seq(seed_idx: int, length: int = 18) -> str:
    nt = "ACGU"
    return "".join(nt[(seed_idx * 3 + i * (seed_idx % 3 + 1) + (i // 3)) % 4] for i in range(length))


def make_gql_entry(
    pdb_id: str,
    *,
    rel_date: str = "2026-01-15",
    emdb_ids: Optional[Sequence[Any]] = ("EMD-50001",),
    prot_seqs: Sequence[Optional[str]] = ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYAC",),
    prot_raw_seqs: Optional[Sequence[Optional[str]]] = None,
    prot_nonstd_counts: Optional[Sequence[int]] = None,
    prot_declared_lens: Optional[Sequence[int]] = None,
    prot_count_override: Optional[int] = None,
    rna_seqs: Sequence[str] = ("ACGUACGUACGUACGUAC",),
    taxids: Sequence[Optional[int]] = (9606,),
    title: str = "Synthetic RNP complex",
    c30: Sequence[int] = (),
    pfams: Sequence[str] = (),
    uniprots: Sequence[str] = (),
    obs_spr: Sequence[Dict[str, Any]] = (),
    ba1_nonpoly_ccds: Sequence[str] = (),
) -> Dict[str, Any]:
    poly_ents = []
    ba1_insts = []
    eid_idx = 1
    orgs_list = [{"ncbi_taxonomy_id": tid, "scientific_name": "Homo sapiens"} for tid in taxids]

    for idx_p, pseq in enumerate(prot_seqs):
        eid = str(eid_idx); eid_idx += 1
        dlen = prot_declared_lens[idx_p] if (prot_declared_lens is not None) else (len(pseq) if isinstance(pseq, str) else 42)
        rseq_p = prot_raw_seqs[idx_p] if (prot_raw_seqs is not None) else pseq
        nstd_p = prot_nonstd_counts[idx_p] if (prot_nonstd_counts is not None) else 0
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {
                "entity_id": eid, "asym_ids": [f"P{eid}_1"], "uniprot_ids": list(uniprots),
            },
            "entity_poly": {
                "type": "polypeptide(L)",
                "rcsb_sample_sequence_length": dlen,
                "rcsb_non_std_monomer_count": nstd_p,
                "pdbx_seq_one_letter_code": rseq_p,
                "pdbx_seq_one_letter_code_can": pseq,
            },
            "rcsb_polymer_entity": {"pdbx_description": "RNA-binding protein"},
            "rcsb_entity_source_organism": orgs_list,
            "rcsb_cluster_membership": [{"cluster_id": int(c), "identity": 30} for c in c30],
            "rcsb_polymer_entity_annotation": [{"type": "Pfam", "annotation_id": pf} for pf in pfams],
        })
        ba1_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": eid, "asym_id": f"P{eid}_1"}})

    for rseq in rna_seqs:
        eid = str(eid_idx); eid_idx += 1
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": [f"R{eid}_1"], "uniprot_ids": []},
            "entity_poly": {
                "type": "polyribonucleotide",
                "rcsb_sample_sequence_length": len(rseq),
                "rcsb_non_std_monomer_count": 0,
                "pdbx_seq_one_letter_code": rseq,
                "pdbx_seq_one_letter_code_can": rseq,
            },
            "rcsb_polymer_entity": {"pdbx_description": "Target RNA"},
            "rcsb_entity_source_organism": orgs_list,
            "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": [],
        })
        ba1_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": eid, "asym_id": f"R{eid}_1"}})

    np_ents, np_insts = [], []
    for i, ccd in enumerate(ba1_nonpoly_ccds, 1):
        neid = str(eid_idx + i)
        np_ents.append({
            "rcsb_nonpolymer_entity_container_identifiers": {"entity_id": neid},
            "nonpolymer_comp": {"chem_comp": {"id": ccd}, "rcsb_chem_comp_info": {"atom_count_heavy": 1}},
        })
        np_insts.append({"rcsb_nonpolymer_entity_instance_container_identifiers": {"entity_id": neid, "asym_id": f"L{i}", "comp_id": ccd}})

    mono_sum = sum((len(s) if isinstance(s, str) else 0) for s in prot_seqs) + sum(len(s) for s in rna_seqs)
    ba1_rec = {
        "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
        "rcsb_assembly_info": {
            "polymer_entity_count": len(prot_seqs) + len(rna_seqs),
            "polymer_entity_count_protein": len(prot_seqs),
            "polymer_entity_count_RNA": len(rna_seqs),
            "polymer_entity_count_DNA": 0,
            "polymer_entity_instance_count": len(prot_seqs) + len(rna_seqs),
            "polymer_entity_instance_count_protein": len(prot_seqs),
            "polymer_entity_instance_count_RNA": len(rna_seqs),
            "polymer_entity_instance_count_DNA": 0,
            "nonpolymer_entity_instance_count": len(np_insts),
            "polymer_monomer_count": mono_sum,
        },
        "polymer_entity_instances": ba1_insts,
        "nonpolymer_entity_instances": np_insts,
    }
    return {
        "rcsb_id": pdb_id,
        "rcsb_accession_info": {"initial_release_date": f"{rel_date}T00:00:00Z"},
        "pdbx_database_PDB_obs_spr": list(obs_spr),
        "rcsb_entry_container_identifiers": {"emdb_ids": list(emdb_ids) if emdb_ids is not None else None},
        "rcsb_entry_info": {
            "resolution_combined": [3.0],
            "polymer_entity_count_protein": prot_count_override if prot_count_override is not None else len(prot_seqs),
            "polymer_entity_count_RNA": len(rna_seqs),
            "polymer_entity_count_DNA": 0,
            "assembly_count": 1,
        },
        "struct": {"title": title},
        "struct_keywords": {"pdbx_keywords": "RNA BINDING PROTEIN", "text": "RNP"},
        "assemblies": [ba1_rec],
        "polymer_entities": poly_ents,
        "nonpolymer_entities": np_ents,
    }


def make_emdb_json(
    emdb_id: str,
    pdb_id: str,
    *,
    primary_map_file: Optional[str] = None,
    res_A: str = "3.20",
    res_unit: str = "Å",
    res_method: str = "FSC 0.143 CUT-OFF",
    half_files: Optional[Sequence[str]] = None,
    mw_th: Optional[float] = 10.0,
    mw_exp: Optional[float] = None,
    spacing_val: float = 1.1,
    spacing_unit: str = "Å",
    dims: Sequence[int] = (128, 128, 128),
    macromol_list: Optional[Dict[str, Any]] = None,
    supramol_copies: Optional[int] = 1,
    map_details: str = "",
) -> Dict[str, Any]:
    num = emdb_id.split("-")[1]
    hfs = list(half_files) if half_files is not None else [f"emd_{num}_half_map_1.map.gz", f"emd_{num}_half_map_2.map.gz"]
    mw_block: Dict[str, Any] = {}
    if mw_th is not None:
        mw_block["theoretical"] = {"valueOf_": mw_th, "units": "kDa"}
    if mw_exp is not None:
        mw_block["experimental"] = {"valueOf_": mw_exp, "units": "kDa"}
    ml = macromol_list if macromol_list is not None else {
        "macromolecule": [
            {"instance_type": "protein_or_peptide", "number_of_copies": 1, "name": {"valueOf_": "RNA-binding protein"}},
            {"instance_type": "rna", "number_of_copies": 1, "name": {"valueOf_": "Protein-binding RNA"}},
        ]
    }
    sample_blk: Dict[str, Any] = {"molecular_weight": mw_block, "macromolecule_list": ml}
    if supramol_copies is not None:
        sample_blk["supramolecule_list"] = {"supramolecule": [{"number_of_copies": supramol_copies}]}
    return {
        "emdb_id": emdb_id,
        "admin": {"title": "Cryo-EM map of synthetic RNP complex"},
        "interpretation": {
            "half_map_list": {"half_map": [{"file": f, "annotation_details": ""} for f in hfs]}
        },
        "structure_determination_list": {
            "structure_determination": [{
                "method": "singleParticle",
                "image_processing": [{
                    "final_reconstruction": {
                        "resolution": {"valueOf_": res_A, "units": res_unit},
                        "resolution_method": res_method,
                        "applied_symmetry": {"point_group": "C1", "helical_parameters": None},
                        "details": "",
                    }
                }],
            }]
        },
        "map": {
            "file": primary_map_file if primary_map_file is not None else f"emd_{num}.map.gz",
            "annotation_details": map_details,
            "spacing": {
                "x": {"valueOf_": spacing_val, "units": spacing_unit},
                "y": {"valueOf_": spacing_val, "units": spacing_unit},
                "z": {"valueOf_": spacing_val, "units": spacing_unit},
            },
            "dimensions": {"col": dims[0], "row": dims[1], "sec": dims[2]},
        },
        "crossreferences": {"pdb_list": {"pdb_reference": [{"pdb_id": pdb_id}]}},
        "sample": sample_blk,
    }


def make_mock_transport(
    window_ids: List[str],
    gql_map: Dict[str, Dict[str, Any]],
    emdb_map: Dict[str, Dict[str, Any]],
    *,
    captured_search_payloads: Optional[List[Dict[str, Any]]] = None,
):
    def _transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        g1.assert_metadata_only_url(url)
        if url == "https://search.rcsb.org/rcsbsearch/v2/query":
            assert payload is not None
            if captured_search_payloads is not None:
                captured_search_payloads.append(payload)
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


def build_80hist_6win_base():
    """Exact Codex #1 §311.3 fixture: 56+12+12=80 historical IDs (`7H00`..`7H79`) + 6 window candidates (`9C01`..`9C06`)."""
    hist_ids = [f"7H{i:02d}" for i in range(80)]
    hist_ledger = {
        "exposed56": hist_ids[:56], "card5_12": hist_ids[56:68], "card6_12": hist_ids[68:80],
        "canonical_80": hist_ids, "aliases_by_canonical": {}, "all_ids_including_aliases": hist_ids,
    }
    p_shared = _make_distinct_prot_seq(99, 60)  # shared ONLY by 7H00 entity #2 and 9C01!
    r_base = _make_distinct_rna_seq(3, 18)

    gql_map: Dict[str, Dict[str, Any]] = {}
    for i, hid in enumerate(hist_ids):
        p_i = _make_distinct_prot_seq(i, 90)
        if hid == "7H00":
            gql_map[hid] = make_gql_entry(hid, rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_i, p_shared], rna_seqs=[SYNTH_TRNA_PHE_76], uniprots=["P_H00"])
        else:
            gql_map[hid] = make_gql_entry(hid, rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_i], rna_seqs=[r_base], uniprots=[f"P_H{i:02d}"])

    win_ids = [f"9C0{k}" for k in range(1, 7)]
    emdb_map: Dict[str, Dict[str, Any]] = {}
    for k, wid in enumerate(win_ids, 1):
        emd = f"EMD-5999{k}"
        p_w = p_shared if wid == "9C01" else _make_distinct_prot_seq(120 + k, 90)
        r_w = SYNTH_TRNA_PHE_76 if wid == "9C02" else _make_distinct_rna_seq(20 + k, 18)
        gql_map[wid] = make_gql_entry(wid, rel_date=f"2026-02-0{k}", emdb_ids=[emd], prot_seqs=[p_w], rna_seqs=[r_w], c30=[5000 + k])
        emdb_map[emd] = make_emdb_json(emd, wid, mw_th=g1.compute_exact_ba1_mw_kda(p_w, r_w))
    return hist_ledger, win_ids, gql_map, emdb_map, p_shared, r_base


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

    # =========================================================================
    # TEST 1 (§311.3 #1): Full-Frame Per-Protein-Entity Graph Completeness
    #   (Exact Codex #1 80-hist + 6-window G=5 vs G=6 regressions on 7H00 & 8BRG!)
    # =========================================================================
    hist_led, win_ids, gql_base, emdb_base, p_shared, r_base = build_80hist_6win_base()
    # 1a. Complete 2-protein 7H00 -> 9C01 excluded -> G = 5! (WITH REAL cmscan Rfam 14.9!)
    captured_q: List[Dict[str, Any]] = []
    rep_g5 = g1.run_gate1_pipeline(
        make_mock_transport(win_ids, gql_base, emdb_base, captured_search_payloads=captured_q),
        historical_ledger=hist_led, ncbi_parents=parents,
        localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls,
        snapshot_date=snap, rows_per_page=100, run_cmscan=True,
    )
    check(rep_g5["track1_summary"]["G_families_enrolled"] == 5 and not rep_g5["track1_summary"]["confirmatory_allowed"], f"Expected G=5: {rep_g5['track1_summary']}")
    check("9C01" not in {r["pdb_id"] for r in rep_g5["track1_enrolled_representatives"]}, "9C01 should be excluded by 7H00 entity 2!")
    cm_aud = rep_g5["separate_rna_homology_annotation"]["cmscan_audit"]
    check(cm_aud["status"] == "COMPLETED_PINNED_RFAM_14_9" and len(cm_aud["verified_cm_files_sha256"]) == 5, "Real cmscan failed!")
    check("RF00005" in rep_g5["separate_rna_homology_annotation"]["by_pdb_id"]["9C02"]["rfam_accessions"], "RF00005 missing on 9C02!")
    check("7H00" in rep_g5["separate_rna_homology_annotation"]["by_pdb_id"]["9C02"]["exposed80_rna_rfam_hits"], "7H00 Rfam hit missing!")
    check(len(rep_g5["unified_protein_graph_full_evidence"]["entity_to_prot_seq_sha256_by_pdb"]["7H00"]) == 2, "7H00 entity->sha map missing!")
    # Check snapshot upper bound was sent in RCSB search query (§311.3 #3)!
    search_nodes = captured_q[0]["query"]["nodes"]
    check(any(n["parameters"].get("operator") == "less_or_equal" and n["parameters"].get("value") == "2026-12-31T23:59:59Z" for n in search_nodes), f"Snapshot upper bound missing in search query: {search_nodes}")

    # 1b. Omit entity #2 on 7H00 while still declaring 2 -> MUST fail closed (NEVER G=6!)
    gql_omit = dict(gql_base)
    gql_omit["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[_make_distinct_prot_seq(0, 90)], prot_count_override=2, rna_seqs=[SYNTH_TRNA_PHE_76], uniprots=["P_H00"])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_omit, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION")

    # 1c. Entity #2 canonical sequence = None on 7H00 -> MUST fail closed!
    gql_null = dict(gql_base)
    gql_null["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[_make_distinct_prot_seq(0, 90), None], prot_declared_lens=[90, 60], rna_seqs=[SYNTH_TRNA_PHE_76], uniprots=["P_H00"])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_null, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION")

    # 1d. Entity #2 truncated to 18 aa while declared 60 on 7H00 -> MUST fail closed!
    gql_trunc = dict(gql_base)
    gql_trunc["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[_make_distinct_prot_seq(0, 90), p_shared[:18]], prot_declared_lens=[90, 60], rna_seqs=[SYNTH_TRNA_PHE_76], uniprots=["P_H00"])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_trunc, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION")

    # 1e. Move 2-protein bridge to 2023 window entry 8BRG (pre-2025 + >1024-aa multi-chain valid bridge -> MUST bridge G=5; truncated 8BRG -> MUST fail closed!)
    gql_brg_ok = dict(gql_base)
    p_h0 = _make_distinct_prot_seq(0, 90)
    gql_brg_ok["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_h0], rna_seqs=[r_base], uniprots=["P_H00"])
    gql_brg_ok["8BRG"] = make_gql_entry("8BRG", rel_date="2023-06-15", emdb_ids=[], prot_seqs=[p_h0, p_shared], rna_seqs=[r_base, r_base], ba1_nonpoly_ccds=("MG",))
    rep_brg = g1.run_gate1_pipeline(make_mock_transport(win_ids + ["8BRG"], gql_brg_ok, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
    check(rep_brg["track1_summary"]["G_families_enrolled"] == 5, f"Valid pre-2025 multi-chain 8BRG bridge failed to hold G=5: {rep_brg['track1_summary']}")

    gql_brg_bad = dict(gql_brg_ok)
    gql_brg_bad["8BRG"] = make_gql_entry("8BRG", rel_date="2023-06-15", emdb_ids=[], prot_seqs=[p_h0, p_shared[:18]], prot_declared_lens=[90, 60], rna_seqs=[r_base])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids + ["8BRG"], gql_brg_bad, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION")

    # 1f (§315.3 #1): Equal-length unmodified standard raw=A != can=B on 7H00 AND on 8BRG -> MUST fail closed (NEVER G=6)!
    p_other_60 = _make_distinct_prot_seq(250, 60)
    gql_rawcan_7h = dict(gql_base)
    gql_rawcan_7h["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_h0, p_other_60], prot_raw_seqs=[p_h0, p_shared], prot_nonstd_counts=[0, 0], rna_seqs=[SYNTH_TRNA_PHE_76], uniprots=["P_H00"])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_rawcan_7h, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION")

    gql_rawcan_brg = dict(gql_brg_ok)
    gql_rawcan_brg["8BRG"] = make_gql_entry("8BRG", rel_date="2023-06-15", emdb_ids=[], prot_seqs=[p_h0, p_other_60], prot_raw_seqs=[p_h0, p_shared], prot_nonstd_counts=[0, 0], rna_seqs=[r_base])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids + ["8BRG"], gql_rawcan_brg, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION")

    # 1g (§315.3 #1 positive control): Legitimate modified-residue bridge `(MSE)` (`nonstd=1`, raw token aligns to can) MUST PASS and hold G=5!
    p_shared_mod_raw = "(MSE)" + p_shared[1:]
    p_shared_mod_can = "M" + p_shared[1:]
    gql_mod_brg = dict(gql_brg_ok)
    gql_mod_brg["8BRG"] = make_gql_entry("8BRG", rel_date="2023-06-15", emdb_ids=[], prot_seqs=[p_h0, p_shared_mod_can], prot_raw_seqs=[p_h0, p_shared_mod_raw], prot_nonstd_counts=[0, 1], rna_seqs=[r_base])
    rep_mod_brg = g1.run_gate1_pipeline(make_mock_transport(win_ids + ["8BRG"], gql_mod_brg, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
    check(rep_mod_brg["track1_summary"]["G_families_enrolled"] == 5, f"Legitimate (MSE) modified bridge failed: {rep_mod_brg['track1_summary']}")
    print("[GATE1-V7 TEST 1 PASS] §311.3 #1 & §315.3 #1: omit/null/truncation + equal-len raw!=can fail-closed; valid (MSE) bridge preserved!", flush=True)

    # =========================================================================
    # TEST 2 (§311.3 #2): Bidirectional Transitive obs_spr Alias Closure & Contradiction
    # =========================================================================
    gql_noprot = dict(gql_base)
    p_c01_indep = _make_distinct_prot_seq(190, 90)
    gql_noprot["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_h0], rna_seqs=[r_base], uniprots=["P_H00"])
    gql_noprot["9C01"] = make_gql_entry("9C01", rel_date="2026-02-01", emdb_ids=["EMD-59991"], prot_seqs=[p_c01_indep], rna_seqs=[r_base], c30=[5001])
    emdb_noprot = dict(emdb_base)
    emdb_noprot["EMD-59991"] = make_emdb_json("EMD-59991", "9C01", mw_th=g1.compute_exact_ba1_mw_kda(p_c01_indep, r_base))

    # 2a. Baseline without alias -> G=6
    rep_g6 = g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_noprot, emdb_noprot), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
    check(rep_g6["track1_summary"]["G_families_enrolled"] == 6, "Unlinked baseline should be G=6")

    # 2b. One-sided historical OBSLTE on 7H00 -> 9C01 (9C01 has empty obs_spr!) -> MUST exclude 9C01 -> G=5!
    gql_obs1 = dict(gql_noprot)
    gql_obs1["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_h0], rna_seqs=[r_base], uniprots=["P_H00"], obs_spr=[{"id": "OBSLTE", "pdb_id": "9C01", "replace_pdb_id": "7H00"}])
    rep_obs1 = g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_obs1, emdb_noprot), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
    check(rep_obs1["track1_summary"]["G_families_enrolled"] == 5 and "9C01" not in {r["pdb_id"] for r in rep_obs1["track1_enrolled_representatives"]}, "One-sided 7H00->9C01 OBSLTE failed to exclude 9C01!")

    # 2c. 2-hop transitive alias chain 7H00 -- 8OLD -- 9C01 -> MUST exclude 9C01 -> G=5!
    gql_obs2 = dict(gql_noprot)
    gql_obs2["7H00"] = make_gql_entry("7H00", rel_date="2020-05-01", emdb_ids=[], prot_seqs=[p_h0], rna_seqs=[r_base], uniprots=["P_H00"], obs_spr=[{"id": "OBSLTE", "pdb_id": "8OLD", "replace_pdb_id": "7H00"}])
    gql_obs2["9C01"] = make_gql_entry("9C01", rel_date="2026-02-01", emdb_ids=["EMD-59991"], prot_seqs=[p_c01_indep], rna_seqs=[r_base], c30=[5001], obs_spr=[{"id": "SPRSDE", "pdb_id": "9C01", "replace_pdb_id": "8OLD"}])
    rep_obs2 = g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_obs2, emdb_noprot), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
    check(rep_obs2["track1_summary"]["G_families_enrolled"] == 5, "2-hop 7H00--8OLD--9C01 alias failed to exclude 9C01!")

    # 2d. Unexposed alias pair (9C02 supersedes 9C01) -> MUST merge into 1 family (G=5, zero double-count)!
    gql_obs_unexp = dict(gql_noprot)
    gql_obs_unexp["9C02"] = make_gql_entry("9C02", rel_date="2026-02-02", emdb_ids=["EMD-59992"], prot_seqs=[_make_distinct_prot_seq(122, 90)], rna_seqs=[SYNTH_TRNA_PHE_76], c30=[5002], obs_spr=[{"id": "SPRSDE", "pdb_id": "9C02", "replace_pdb_id": "9C01"}])
    rep_obs_u = g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_obs_unexp, emdb_noprot), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
    check(rep_obs_u["track1_summary"]["G_families_enrolled"] == 5, "Alias pair 9C01/9C02 double-counted into 2 families!")

    # 2e. Malformed / contradictory reciprocal SPRSDE -> MUST fail closed!
    gql_obs_bad = dict(gql_noprot)
    gql_obs_bad["9C01"] = make_gql_entry("9C01", rel_date="2026-02-01", emdb_ids=["EMD-59991"], prot_seqs=[p_c01_indep], rna_seqs=[r_base], c30=[5001], obs_spr=[{"id": "SPRSDE", "pdb_id": "9C01", "replace_pdb_id": "9C02"}])
    gql_obs_bad["9C02"] = make_gql_entry("9C02", rel_date="2026-02-02", emdb_ids=["EMD-59992"], prot_seqs=[_make_distinct_prot_seq(122, 90)], rna_seqs=[SYNTH_TRNA_PHE_76], c30=[5002], obs_spr=[{"id": "SPRSDE", "pdb_id": "9C02", "replace_pdb_id": "9C01"}])
    expect_raises(lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_obs_bad, emdb_noprot), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False), "ERR_OBS_SPR_CONTRADICTORY_RECIPROCAL_SPRSDE")

    # 2f (§315.3 #2): Unannotated 9C01 + unannotated old 9C07 with SPRSDE (BOTH different seqs AND identical seq!) MUST remain QUARANTINED (G=5, NEVER G=6!)
    for lbl_q, p_9c07 in (("diff_seq", _make_distinct_prot_seq(299, 90)), ("same_seq", p_c01_indep)):
        gql_q = dict(gql_noprot)
        gql_q["9C01"] = make_gql_entry("9C01", rel_date="2026-02-01", emdb_ids=["EMD-59991"], prot_seqs=[p_c01_indep], rna_seqs=[r_base], c30=[], pfams=[], uniprots=[], obs_spr=[{"id": "SPRSDE", "pdb_id": "9C01", "replace_pdb_id": "9C07"}])
        gql_q["9C07"] = make_gql_entry("9C07", rel_date="2023-05-01", emdb_ids=[], prot_seqs=[p_9c07], rna_seqs=[r_base], c30=[], pfams=[], uniprots=[])
        rep_q = g1.run_gate1_pipeline(make_mock_transport(win_ids + ["9C07"], gql_q, emdb_noprot), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
        check(rep_q["track1_summary"]["G_families_enrolled"] == 5 and rep_q["per_entry_dispositions"]["9C01"]["status"] == "QUARANTINED_UNANNOTATED_PROTEIN", f"Pure alias lifted quarantine ({lbl_q}): {rep_q['per_entry_dispositions']['9C01']}")
    print("[GATE1-V7 TEST 2 PASS] §311.3 #2 & §315.3 #2: OBSLTE/2-hop/dedup/contradiction + pure-alias NEVER lifts quarantine verified!", flush=True)

    # =========================================================================
    # TEST 3 (§311.3 #3): Pre-Graph Snapshot Window Bounds (`2027-01-01` & `2021-09-30`)
    # =========================================================================
    for oob_date in ("2027-01-01", "2021-09-30"):
        gql_oob = dict(gql_brg_ok)
        gql_oob["8BRG"] = make_gql_entry("8BRG", rel_date=oob_date, emdb_ids=[], prot_seqs=[p_h0, p_shared], rna_seqs=[r_base])
        expect_raises(
            lambda: g1.run_gate1_pipeline(make_mock_transport(win_ids + ["8BRG"], gql_oob, emdb_base), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False),
            "ERR_WINDOW_ENTRY_DATE_OUT_OF_SNAPSHOT_BOUNDS",
        )
    print("[GATE1-V7 TEST 3 PASS] §311.3 #3: Out-of-snapshot window bridge dates (2027-01-01 & 2021-09-30) blocked BEFORE graph construction!", flush=True)

    # =========================================================================
    # TEST 4 (§311.3 #4): Strict EMDB 1P+1R Sample, .map.gz, Primary Map, nm Spacing, Subtraction & Raw emdb_ids
    # =========================================================================
    ba1_mw = g1.compute_exact_ba1_mw_kda(p_c01_indep, r_base)
    # 4a. Valid single-MW (theoretical-only OR experimental-only) + typed keys (`protein_or_peptide` + `rna`) + omitted supramolecule copies pass!
    ok_th_only = g1.evaluate_emdb_entry_qc("EMD-100", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, mw_exp=None), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
    ok_exp_only = g1.evaluate_emdb_entry_qc("EMD-100", make_emdb_json("EMD-100", "9OK1", mw_th=None, mw_exp=ba1_mw), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
    ok_typed_keys = g1.evaluate_emdb_entry_qc("EMD-100", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, supramol_copies=None, macromol_list={"protein_or_peptide": [{"number_of_copies": 1}], "rna": [{"number_of_copies": 1}]}), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
    ok_nm_small = g1.evaluate_emdb_entry_qc("EMD-100", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, spacing_val=0.11, spacing_unit="nm"), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
    ok_l_prot = g1.evaluate_emdb_entry_qc("EMD-100", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"type": "polypeptide(L)", "number_of_copies": 1}, {"type": "RNA", "number_of_copies": 1}]}), expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
    check(ok_th_only["ok"] and ok_exp_only["ok"] and ok_typed_keys["ok"] and ok_nm_small["ok"] and ok_l_prot["ok"], "Valid single-MW/typed-key/L-prot/0.11nm EMDB failed!")
    check(len(ok_l_prot.get("verified_sample_macromol_types") or []) == 2 and ok_l_prot["verified_sample_macromol_types"][0]["observed_type_tokens"] == ["polypeptide(l)"], f"Missing sample type audit in passing qc: {ok_l_prot}")

    emdb_explicit_null_supra = make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, supramol_copies=None)
    emdb_explicit_null_supra["sample"]["supramolecule_list"] = {"supramolecule": [{"number_of_copies": None}]}
    emdb_explicit_zero_exp_mw = make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, mw_exp=None)
    emdb_explicit_zero_exp_mw["sample"]["molecular_weight"]["experimental"] = {"valueOf_": 0, "units": "kDa"}
    emdb_explicit_null_exp_mw = make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, mw_exp=None)
    emdb_explicit_null_exp_mw["sample"]["molecular_weight"]["experimental"] = None

    bad_emdb_v5 = [
        ("2P_0R_macromol", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 2}]})),
        ("1P_1P_two_prots", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "protein_or_peptide", "number_of_copies": 1}]})),
        ("9_copies_protein_or_peptide_key", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"protein_or_peptide": [{"number_of_copies": 9}], "rna": [{"number_of_copies": 1}]})),
        ("missing_macromol_list", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={})),
        ("null_copy_item", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "rna", "number_of_copies": 1}, {"instance_type": "protein_or_peptide", "number_of_copies": None}]})),
        ("unknown_type_name_only", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"name": "RNA-binding protein", "number_of_copies": 1}, {"name": "Protein-binding RNA", "number_of_copies": 1}]})),
        ("substring_trap_internal_rna", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "internal", "number_of_copies": 1}]})),
        ("substring_trap_peptide_nucleic_acid", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "peptide nucleic acid", "number_of_copies": 1}, {"instance_type": "rna", "number_of_copies": 1}]})),
        ("nested_seq_type_plain_dna_conflict", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "rna", "number_of_copies": 1, "sequence": {"type": "DNA"}}]})),
        ("nested_seq_type_valueOf_dna_conflict", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "rna", "number_of_copies": 1, "sequence": {"type": {"valueOf_": "DNA"}}}]})),
        ("nested_seq_type_malformed_obj", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "rna", "number_of_copies": 1, "sequence": {"type": {"bad": 1}}}]})),
        ("explicit_d_polypeptide", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"type": "polypeptide(D)", "number_of_copies": 1}, {"type": "rna", "number_of_copies": 1}]})),
        ("typed_key_with_explicit_d_polypeptide", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"protein_or_peptide": [{"type": "polypeptide(D)", "number_of_copies": 1}], "rna": [{"number_of_copies": 1}]})),
        ("explicit_l_vs_nested_d_conflict", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, macromol_list={"macromolecule": [{"type": "polypeptide(L)", "number_of_copies": 1, "sequence": {"polymer_type": "polypeptide(D)"}}, {"type": "rna", "number_of_copies": 1}]})),
        ("explicit_null_supramol_copies", emdb_explicit_null_supra),
        ("explicit_zero_experimental_mw", emdb_explicit_zero_exp_mw),
        ("explicit_null_experimental_mw", emdb_explicit_null_exp_mw),
        ("supramol_copies_2", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, supramol_copies=2)),
        ("bare_mrc_halfmaps", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, half_files=("emd_100_half_map_1.mrc", "emd_100_half_map_2.mrc"))),
        ("wrong_primary_map_owner", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, primary_map_file="emd_999.map.gz")),
        ("spacing_1_1_nm_gt_3A", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, spacing_val=1.1, spacing_unit="nm")),
        ("spacing_missing_unit", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, spacing_val=1.1, spacing_unit="")),
        ("signal_subtraction_detail", make_emdb_json("EMD-100", "9OK1", mw_th=ba1_mw, map_details="Map after signal subtraction of outer shell")),
    ]
    for lbl, ej in bad_emdb_v5:
        qc = g1.evaluate_emdb_entry_qc("EMD-100", ej, expected_pdb_id="9OK1", expected_ba1_mw_kda=ba1_mw)
        check(not qc["ok"], f"EMDB v5 counterexample {lbl} unexpectedly passed: {qc}")

    # 4c (§319.3 end-to-end G=5 vs G=6): nested valueOf_ DNA AND L/D conflict MUST hold G=5 on full pipeline!
    for lbl_e2e, bad_ml in [
        ("nested_valueOf_dna", {"macromolecule": [{"instance_type": "protein_or_peptide", "number_of_copies": 1}, {"instance_type": "rna", "number_of_copies": 1, "sequence": {"type": {"valueOf_": "DNA"}}}]}),
        ("l_vs_d_conflict", {"macromolecule": [{"type": "polypeptide(L)", "number_of_copies": 1, "sequence": {"polymer_type": "polypeptide(D)"}}, {"type": "rna", "number_of_copies": 1}]}),
    ]:
        emdb_bad_9c01 = dict(emdb_noprot)
        emdb_bad_9c01["EMD-59991"] = make_emdb_json("EMD-59991", "9C01", mw_th=ba1_mw, macromol_list=bad_ml)
        rep_c = g1.run_gate1_pipeline(make_mock_transport(win_ids, gql_noprot, emdb_bad_9c01), historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False)
        check(rep_c["track1_summary"]["G_families_enrolled"] == 5 and not rep_c["track1_summary"]["confirmatory_allowed"], f"E2E {lbl_e2e} flipped G=5->6!")

    # 4b. Raw emdb_id with trailing space ("EMD-59991 ") MUST NOT be silently dropped!
    ent_ws_emdb = make_gql_entry("9WSP", emdb_ids=["EMD-59992", "EMD-59991 "], prot_seqs=[p_c01_indep], rna_seqs=[r_base])
    r_ws = g1.parse_and_screen_entry_metadata(ent_ws_emdb, parents, snapshot_date=snap)
    check(r_ws["pre_emdb_status"] == "ELIGIBILITY_UNKNOWN_MALFORMED_EMDB_ID" and r_ws["malformed_emdb_ids"] == ["EMD-59991 "], f"Whitespace EMDB ID silently dropped: {r_ws}")
    print(f"[GATE1-V7 TEST 4 PASS] §311.3 #4, §315.3 #3 & §319.3: All {len(bad_emdb_v5)} EMDB traps + E2E G=5 holds + type audit verified!", flush=True)

    # =========================================================================
    # TEST 5 (§311.3 #5 + §315.4 Clash Combo + Protenix 1024/1025)
    # =========================================================================
    class _FakeResp:
        def __init__(self, status: int, ctype: str, body: bytes):
            self.status = status; self.headers = {"Content-Type": ctype}; self._bio = io.BytesIO(body)
        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)
    expect_raises(lambda: g1.read_bounded_json_response(_FakeResp(200, "application/jsonp; charset=utf-8", b'{"ok":true}')), "ERR_HTTP_UNEXPECTED_MEDIA_TYPE")
    check(g1.read_bounded_json_response(_FakeResp(200, "application/json; charset=utf-8", b'{"ok":true}')) == {"ok": True}, "Exact application/json failed!")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "HTTP_PROXY": "http://127.0.0.1:9999", "https_proxy": g1.CLASH_PROXY, "NO_PROXY": "localhost"}, probe_tcp=False), "ERR_CLASH_PROXY_ENV_CONFLICT_OR_BAD")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "Http_Proxy": "http://evil:8080", "https_proxy": g1.CLASH_PROXY, "NO_PROXY": "localhost"}, probe_tcp=False), "ERR_CLASH_PROXY_ENV_CONFLICT_OR_BAD")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "https_proxy": g1.CLASH_PROXY, "all_proxy": "socks5h://127.0.0.1:9999", "NO_PROXY": "localhost"}, probe_tcp=False), "ERR_ALL_PROXY_CONFLICT")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "https_proxy": g1.CLASH_PROXY, "all_proxy": g1.CLASH_SOCKS5_PROXY, "ALL_PROXY": g1.CLASH_PROXY, "NO_PROXY": "localhost"}, probe_tcp=False), "ERR_ALL_PROXY_CASE_CONFLICT")
    expect_raises(lambda: g1.verify_clash_proxy_env_strict({"http_proxy": g1.CLASH_PROXY, "https_proxy": g1.CLASH_PROXY, "no_proxy": "localhost", "NO_PROXY": "localhost,127.0.0.1"}, probe_tcp=False), "ERR_NO_PROXY_CASE_CONFLICT")
    # Project AGENTS.md Clash combo (`7890` HTTP/HTTPS + `7891` SOCKS5 ALL_PROXY + localhost-only NO_PROXY) MUST PASS (§315.4)!
    g1.verify_clash_proxy_env_strict({
        "http_proxy": g1.CLASH_PROXY, "HTTP_PROXY": g1.CLASH_PROXY,
        "https_proxy": g1.CLASH_PROXY, "HTTPS_PROXY": g1.CLASH_PROXY,
        "all_proxy": g1.CLASH_SOCKS5_PROXY, "ALL_PROXY": g1.CLASH_SOCKS5_PROXY,
        "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1",
    }, probe_tcp=False)

    p1009 = (_make_distinct_prot_seq(0, 50) * 21)[:1009]
    tok_ok = g1.verify_protenix_tokenization_and_localrel_v3(p1009, "ACGUACGUACGUACG", localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls)
    tok_hi = g1.verify_protenix_tokenization_and_localrel_v3(p1009 + "A", "ACGUACGUACGUACG", localrel_mod=lr_mod, sample_dict_to_features_cls=s2f_cls)
    check(tok_ok["ok"] and tok_ok["n_tokens"] == 1024 and (not tok_hi["ok"]) and tok_hi["n_tokens"] == 1025, "1024/1025 boundary failed!")
    print("[GATE1-V7 TEST 5 PASS] §315.4 Clash combo (7890 + 7891), proxy conflict guards, JSONP reject & exact 1024/1025 boundary verified!", flush=True)

    # =========================================================================
    # TEST 6 (Live v5 Halt Closure): RCSB background polypeptide(D) + MMseqs2 X/U/O audit!
    # =========================================================================
    # 6a. Background ribosome with polypeptide(L) + polypeptide(D) (`declared = n_L + n_D`):
    #     passes graph completeness, is EXCLUDED from Track-1, appears in background_polypeptide_d_audit,
    #     and STILL propagates homology exposure via its L-protein entities!
    p_d_bridge = _make_distinct_prot_seq(701, 90)
    ent_bg_d = make_gql_entry("8B7Y", rel_date="2024-06-01", prot_seqs=[p_d_bridge], rna_seqs=[r_base], c30=(99911,))
    ent_bg_d["rcsb_entry_info"]["polymer_entity_count_protein"] = 2
    ent_bg_d["polymer_entities"].append({
        "rcsb_polymer_entity_container_identifiers": {"entity_id": "52", "asym_ids": ["D"], "uniprot_ids": []},
        "entity_poly": {
            "type": "polypeptide(D)",
            "rcsb_sample_sequence_length": 4,
            "rcsb_non_std_monomer_count": 4,
            "pdbx_seq_one_letter_code": "(DAL)(DLE)(DVA)(DPR)",
            "pdbx_seq_one_letter_code_can": "ALVP",
        },
        "rcsb_polymer_entity": {"pdbx_description": "D-peptide antibiotic"},
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 562, "scientific_name": "Escherichia coli"}],
        "rcsb_cluster_membership": [],
        "rcsb_polymer_entity_annotation": [],
    })
    rec_bg_d = g1.parse_and_screen_entry_metadata(ent_bg_d, parents, snapshot_date=snap)
    check(
        rec_bg_d["graph_prot_complete"]
        and rec_bg_d["n_ent_prot_l"] == 1
        and rec_bg_d["n_ent_prot_d"] == 1
        and rec_bg_d["pre_emdb_status"] == "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER"
        and rec_bg_d["has_valid_prot_seq"],
        f"Background polypeptide(D) ribosome mis-handled: {rec_bg_d}",
    )

    # 6b. Post-2025 candidate containing polypeptide(D) -> strictly excluded from Track-1!
    ent_cand_d = make_gql_entry("9PD1", rel_date="2026-01-15", prot_seqs=[_make_distinct_prot_seq(702, 90)], rna_seqs=[r_base], c30=(99912,))
    ent_cand_d["rcsb_entry_info"]["polymer_entity_count_protein"] = 2
    ent_cand_d["polymer_entities"].append({
        "rcsb_polymer_entity_container_identifiers": {"entity_id": "3", "asym_ids": ["D"], "uniprot_ids": []},
        "entity_poly": {
            "type": "polypeptide(D)",
            "rcsb_sample_sequence_length": 3,
            "rcsb_non_std_monomer_count": 3,
            "pdbx_seq_one_letter_code": "(DAL)(DLE)(DVA)",
            "pdbx_seq_one_letter_code_can": "ALV",
        },
        "rcsb_polymer_entity": {"pdbx_description": "D-peptide"},
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606, "scientific_name": "Homo sapiens"}],
        "rcsb_cluster_membership": [],
        "rcsb_polymer_entity_annotation": [],
    })
    rec_cand_d = g1.parse_and_screen_entry_metadata(ent_cand_d, parents, snapshot_date=snap)
    check(rec_cand_d["pre_emdb_status"] == "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER", f"Candidate with polypeptide(D) not excluded: {rec_cand_d}")

    # 6c. Genuine declared != n_L + n_D mismatch -> STILL fails graph_prot_complete!
    ent_bad_cnt = json.loads(json.dumps(ent_bg_d))
    ent_bad_cnt["rcsb_entry_info"]["polymer_entity_count_protein"] = 3
    rec_bad_cnt = g1.parse_and_screen_entry_metadata(ent_bad_cnt, parents, snapshot_date=snap)
    check((not rec_bad_cnt["graph_prot_complete"]) and any("ENTRY_INFO_PROT_COUNT_MISMATCH" in x for x in rec_bad_cnt["graph_prot_issues"]), f"Count mismatch not caught: {rec_bad_cnt}")

    # 6d. Unknown non-L/non-D polypeptide -> STILL fails graph_prot_complete!
    ent_unk_p = json.loads(json.dumps(ent_bg_d))
    ent_unk_p["polymer_entities"][-1]["entity_poly"]["type"] = "polypeptide(D/L)"
    rec_unk_p = g1.parse_and_screen_entry_metadata(ent_unk_p, parents, snapshot_date=snap)
    check((not rec_unk_p["graph_prot_complete"]) and any("NON_L_POLYPEPTIDE_ENTITY" in x for x in rec_unk_p["graph_prot_issues"]), f"Unknown non-L polypeptide not caught: {rec_unk_p}")

    # 6e. Full pipeline with background polypeptide(D) ribosome + all-X & partial-X/U background chains in REAL MMseqs2!
    ent_x_bg = make_gql_entry("8UNK", rel_date="2024-07-01", prot_seqs=[_make_distinct_prot_seq(703, 90)], rna_seqs=[r_base], c30=(99913,))
    ent_x_bg["rcsb_entry_info"]["polymer_entity_count_protein"] = 3
    ent_x_bg["polymer_entities"].extend([
        {
            "rcsb_polymer_entity_container_identifiers": {"entity_id": "3", "asym_ids": ["X"], "uniprot_ids": []},
            "entity_poly": {
                "type": "polypeptide(L)",
                "rcsb_sample_sequence_length": 12,
                "rcsb_non_std_monomer_count": 12,
                "pdbx_seq_one_letter_code": "(UNK)" * 12,
                "pdbx_seq_one_letter_code_can": "X" * 12,
            },
            "rcsb_polymer_entity": {"pdbx_description": "Unidentified poly-UNK helix"},
            "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606, "scientific_name": "Homo sapiens"}],
            "rcsb_cluster_membership": [],
            "rcsb_polymer_entity_annotation": [],
        },
        {
            "rcsb_polymer_entity_container_identifiers": {"entity_id": "4", "asym_ids": ["U"], "uniprot_ids": []},
            "entity_poly": {
                "type": "polypeptide(L)",
                "rcsb_sample_sequence_length": 12,
                "rcsb_non_std_monomer_count": 10,
                "pdbx_seq_one_letter_code": "(UNK)(UNK)(UNK)(UNK)(UNK)MK(UNK)(UNK)(UNK)(UNK)(SEC)",
                "pdbx_seq_one_letter_code_can": "XXXXXMKXXXXU",
            },
            "rcsb_polymer_entity": {"pdbx_description": "Partially modeled selenoprotein"},
            "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606, "scientific_name": "Homo sapiens"}],
            "rcsb_cluster_membership": [],
            "rcsb_polymer_entity_annotation": [],
        },
    ])
    win_ids_v6 = list(win_ids) + ["8B7Y", "9PD1", "8UNK"]
    gql_v6 = dict(gql_noprot); gql_v6["8B7Y"] = ent_bg_d; gql_v6["9PD1"] = ent_cand_d; gql_v6["8UNK"] = ent_x_bg
    rep_v6_bg = g1.run_gate1_pipeline(
        make_mock_transport(win_ids_v6, gql_v6, emdb_noprot),
        historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod,
        sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False,
    )
    check(
        rep_v6_bg["track1_summary"]["G_families_enrolled"] == 6
        and len(rep_v6_bg["background_polypeptide_d_audit"]) == 2
        and rep_v6_bg["unified_protein_graph_full_evidence"]["mmseqs2_audit"]["n_unalignable_all_xuo_entities"] == 1
        and rep_v6_bg["per_entry_dispositions"]["9PD1"]["status"] == "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER"
        and rep_v6_bg["per_entry_dispositions"]["8B7Y"]["status"] == "EXCLUDED_PRE_2025_07_01_BRIDGE_ONLY",
        f"v6 background D-prot / poly-UNK pipeline check failed: G={rep_v6_bg['track1_summary']['G_families_enrolled']} d_audit={rep_v6_bg['background_polypeptide_d_audit']} mm={rep_v6_bg['unified_protein_graph_full_evidence']['mmseqs2_audit']}",
    )

    # 6f. Historical-80 entry containing polypeptide(D) MUST STILL HALT!
    gql_hist_d = dict(gql_noprot)
    h0 = hist_led["canonical_80"][0]
    ent_hd = json.loads(json.dumps(gql_hist_d[h0]))
    ent_hd["rcsb_entry_info"]["polymer_entity_count_protein"] = int(ent_hd["rcsb_entry_info"]["polymer_entity_count_protein"]) + 1
    ent_hd["polymer_entities"].append(ent_bg_d["polymer_entities"][-1])
    gql_hist_d[h0] = ent_hd
    expect_raises(
        lambda: g1.run_gate1_pipeline(
            make_mock_transport(win_ids, gql_hist_d, emdb_noprot),
            historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod,
            sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False,
        ),
        "HIST80_NON_L_OR_ZERO_L_PROT",
    )
    print("[GATE1-V7 TEST 6 PASS] Background polypeptide(D) accounting, Track-1/Hist-80 strict rejection, & MMseqs2 X/U/O audit verified!", flush=True)

    # =========================================================================
    # TEST 7 (§327.4 Blocker 1 & Blocker 2): Source-aware MMseqs2 self-hit + strict D-entity integrity!
    # =========================================================================
    # 7a. Verify `partial_non20_local_self_hit_audit` populated for valid background partial-X/U chain (8UNK|4)!
    mm_aud = rep_v6_bg["unified_protein_graph_full_evidence"]["mmseqs2_audit"]
    p_aud = mm_aud.get("partial_non20_local_self_hit_audit") or []
    check(
        len(p_aud) == 1
        and "8UNK|4" in p_aud[0]["entity_keys"]
        and p_aud[0]["qlen"] == 12
        and p_aud[0]["qstart"] == 6 and p_aud[0]["qend"] == 7
        and p_aud[0]["fident"] == 1.0
        and set(p_aud[0]["non20_chars"]) == {"X", "U"},
        f"Partial non-20AA local self-hit audit missing/bad: {p_aud}",
    )
    check(
        "Only polypeptide(L) sequences enter MMseqs2" in rep_v6_bg["unified_protein_graph_full_evidence"].get("polypeptide_d_graph_role_disclosure", "")
        and "Only polypeptide(L) sequences enter MMseqs2" in rep_v6_bg.get("background_polypeptide_d_graph_role_policy", ""),
        "Missing explicit polypeptide(D) graph role disclosure!",
    )

    # 7b. Historical-80 with 42-aa `18*UNK + MK + 22*UNK` (matching Codex #1 §327.4 Blocker 1!) MUST HALT,
    #     BOTH when owned solely by historical AND when ALSO shared by a background entry (dedup owner retention)!
    seq_unk42_can = ("X" * 18) + "MK" + ("X" * 22)
    seq_unk42_raw = ("(UNK)" * 18) + "MK" + ("(UNK)" * 22)
    gql_hist_local = dict(gql_noprot)
    ent_h_loc = json.loads(json.dumps(gql_hist_local[h0]))
    ent_h_loc["polymer_entities"][0]["entity_poly"].update({
        "rcsb_sample_sequence_length": 42,
        "rcsb_non_std_monomer_count": 40,
        "pdbx_seq_one_letter_code": seq_unk42_raw,
        "pdbx_seq_one_letter_code_can": seq_unk42_can,
    })
    gql_hist_local[h0] = ent_h_loc
    expect_raises(
        lambda: g1.run_gate1_pipeline(
            make_mock_transport(win_ids, gql_hist_local, emdb_noprot),
            historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod,
            sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False,
        ),
        "ERR_MMSEQS_MISSING_SELF_HIT",
    )
    # Shared with a background entry -> deduplicated sequence STILL has historical owner -> MUST STILL HALT!
    ent_bg_share = make_gql_entry("8SHR", rel_date="2024-05-01", prot_seqs=[seq_unk42_can], prot_raw_seqs=[seq_unk42_raw], prot_nonstd_counts=[40], rna_seqs=[r_base], c30=(99920,))
    gql_hist_shared = dict(gql_hist_local); gql_hist_shared["8SHR"] = ent_bg_share
    expect_raises(
        lambda: g1.run_gate1_pipeline(
            make_mock_transport(list(win_ids) + ["8SHR"], gql_hist_shared, emdb_noprot),
            historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod,
            sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False,
        ),
        "ERR_MMSEQS_MISSING_SELF_HIT",
    )

    # 7c. Direct `run_mmseqs2_prot_edges` with illegal `?` characters MUST HALT (`ERR_MMSEQS_ILLEGAL_AA_CHAR`)!
    expect_raises(
        lambda: g1.run_mmseqs2_prot_edges({"8BAD|1": "?" * 18 + "MK" + "?" * 22}),
        "ERR_MMSEQS_ILLEGAL_AA_CHAR",
    )

    # 7d. ALL 4 Codex #1 §327.4 Blocker 2 `polypeptide(D)` corruption traps MUST HALT (`graph_prot_complete=False`)
    #     AND MUST NOT ingest external UniProt annotations even in full pipeline!
    d_traps = [
        ("raw_1tok_vs_can4", {"pdbx_seq_one_letter_code": "A", "pdbx_seq_one_letter_code_can": "ALVP", "rcsb_sample_sequence_length": 4, "rcsb_non_std_monomer_count": 4}),
        ("nonstd_gt_len", {"pdbx_seq_one_letter_code": "(DAL)(DLE)(DVA)(DPR)", "pdbx_seq_one_letter_code_can": "ALVP", "rcsb_sample_sequence_length": 4, "rcsb_non_std_monomer_count": 7}),
        ("numeric_can_1234", {"pdbx_seq_one_letter_code": "(DAL)(DLE)(DVA)(DPR)", "pdbx_seq_one_letter_code_can": 1234, "rcsb_sample_sequence_length": 4, "rcsb_non_std_monomer_count": 4}),
        ("nonstd0_raw_ne_can", {"pdbx_seq_one_letter_code": "AAAA", "pdbx_seq_one_letter_code_can": "ALVP", "rcsb_sample_sequence_length": 4, "rcsb_non_std_monomer_count": 0}),
    ]
    for trap_lbl, ep_upd in d_traps:
        ent_tr = json.loads(json.dumps(ent_bg_d))
        ent_tr["polymer_entities"][-1]["rcsb_polymer_entity_container_identifiers"]["uniprot_ids"] = ["P_TRAP_SHARED"]
        ent_tr["polymer_entities"][-1]["entity_poly"].update(ep_upd)
        rec_tr = g1.parse_and_screen_entry_metadata(ent_tr, parents, snapshot_date=snap)
        check(
            (not rec_tr["graph_prot_complete"]) and ("P_TRAP_SHARED" not in rec_tr["prot_uniprots"]),
            f"D-entity trap {trap_lbl} was NOT rejected or leaked UniProt: {rec_tr}",
        )
        gql_tr = dict(gql_noprot); gql_tr["8B7Y"] = ent_tr
        expect_raises(
            lambda g=gql_tr: g1.run_gate1_pipeline(
                make_mock_transport(list(win_ids) + ["8B7Y"], g, emdb_noprot),
                historical_ledger=hist_led, ncbi_parents=parents, localrel_mod=lr_mod,
                sample_dict_to_features_cls=s2f_cls, snapshot_date=snap, run_cmscan=False,
            ),
            "ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION",
        )
    print("[GATE1-V7 TEST 7 PASS] §327.4 Blocker 1 (hist/shared local self-hit reject + ? char reject + partial audit) & Blocker 2 (all 4 D-entity corruption traps + role disclosure) verified!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase6_card7_stage3_gate1_offline_unit_test_v7",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "network_hard_blocked": True,
        "zero_real_cohort_data_touched": True,
        "section_315_3_item1_equal_len_raw_vs_can_and_mse_bridge_verified": True,
        "section_315_3_item2_alias_collapsed_quarantine_verified": True,
        "section_319_3_unified_nested_type_and_d_prot_conflict_verified": len(bad_emdb_v5),
        "section_319_3_passing_qc_sample_type_audit_verified": True,
        "section_315_4_project_clash_7890_7891_combo_verified": True,
        "real_rfam14_9_cmscan_verified": {
            "status": cm_aud["status"],
            "n_cm_files_sha_verified": len(cm_aud["verified_cm_files_sha256"]),
            "tblout_data_rows_sha256": cm_aud["tblout_data_rows_sha256"],
        },
        "protenix_1024_boundary_topo_sha256": tok_ok["topology_sha256"],
        "live_v5_polypeptide_d_and_mmseqs_xuo_audit_verified": True,
        "section_327_4_source_aware_hist_self_hit_and_illegal_aa_verified": True,
        "section_327_4_all_4_d_entity_corruption_traps_and_role_disclosure_verified": True,
        "ALL_CARD7_STAGE3_GATE1_OFFLINE_UT_V7_PASS": True,
    }
    rec_p = out_dir / "card7_stage3_gate1_offline_ut_v7.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 7 CARD #7 STAGE III GATE 1 v7 OFFLINE TESTS PASSED in {receipt['wall_s']}s! ===")


if __name__ == "__main__":
    main()
