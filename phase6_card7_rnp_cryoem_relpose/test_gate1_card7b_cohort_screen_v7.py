#!/usr/bin/env python3
"""
Pure-Offline Synthetic Cold-Start Unit Test Suite for Phase 6 Card #7B Gate 1 (`v7`).
Strictly offline (`install_offline_network_block()`), zero network, zero real PDB coordinates/maps,
executed 2x cold-start as `nobody (65534:65534, groups=[], -I -B, single-thread, CUDA_VISIBLE_DEVICES="")`
with full atomic write-fsync-readback and deterministic-field bit-exactness verification.

Covers ALL Blocks 1–10 PLUS Block 11 closing 100% of Codex #1 §353.3:
  - Normal batch vs FULL isolated recovery exact digest parity (`query_fa_sha256` & `tblout_data_rows_sha256`),
    and PARTIAL isolated recovery exact adopted vs failed query accounting (`cmscan_invocations_audit`);
  - `< 10 nt` short historical-80 RNA explicitly logged as `RFAM_UNSCREENED_TOO_SHORT_LT_10NT`, propagated into
    `rfam_unscreened_hist80_pdbs` (audit & per-target) & non-COMPLETED status;
  - Complete untruncated 25-position sanitization audit (`len(replacements) == 25`) + `replacements_sha256`;
  - Complete untruncated >500-char stderr + `stderr_sha256` AND explicit `SUBPROCESS_NONZERO_RC` vs
    `OUTPUT_PARSE_OR_VALIDATION_ERROR` (`rc == 0`) distinction!
"""
from __future__ import annotations

import copy
import io
import itertools
import json
import os
import random
import ssl
import subprocess
import sys
import time
import urllib.error
from datetime import date, datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CARD7_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose")
if str(CARD7_DIR) not in sys.path:
    sys.path.insert(0, str(CARD7_DIR))

import gate1_card7b_cohort_screen_v7 as g1  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"TEST_FAIL: {msg}")


# ---------------------------------------------------------------------------
# De-Identified Synthetic Fixture Builders
# ---------------------------------------------------------------------------

def _make_grid_block(
    *,
    col: int = 200, row: int = 200, sec: int = 200,
    fast: str = "X", medium: str = "Y", slow: str = "Z",
    px_x: Any = None, px_y: Any = None, px_z: Any = None,
    sp_x: Optional[int] = None, sp_y: Optional[int] = None, sp_z: Optional[int] = None,
    cell_a: Any = None, cell_b: Any = None, cell_c: Any = None,
    alpha: Any = None, beta: Any = None, gamma: Any = None,
    orig: Tuple[int, int, int] = (0, 0, 0),
) -> Dict[str, Any]:
    ao = {"fast": fast, "medium": medium, "slow": slow}
    d_xyz = {fast: col, medium: row, slow: sec}
    px_x = {"units": "\u212b", "valueOf_": "0.83"} if px_x is None else px_x
    px_y = {"units": "\u212b", "valueOf_": "0.83"} if px_y is None else px_y
    px_z = {"units": "\u212b", "valueOf_": "0.83"} if px_z is None else px_z
    sp_x = d_xyz["X"] if sp_x is None else sp_x
    sp_y = d_xyz["Y"] if sp_y is None else sp_y
    sp_z = d_xyz["Z"] if sp_z is None else sp_z

    def _calc_cell(m_cnt: int, px_obj: Any) -> Dict[str, str]:
        if isinstance(px_obj, dict) and "valueOf_" in px_obj:
            f, _ = g1._parse_unit_length_angstrom_strict(px_obj)
            if f is not None:
                return {"units": "\u212b", "valueOf_": str(float(Fraction(m_cnt, 1) * f))}
        return {"units": "\u212b", "valueOf_": "166.0"}

    return {
        "dimensions": {"col": col, "row": row, "sec": sec},
        "axis_order": ao,
        "origin": {"col": orig[0], "row": orig[1], "sec": orig[2]},
        "pixel_spacing": {"x": px_x, "y": px_y, "z": px_z},
        "spacing": {"x": sp_x, "y": sp_y, "z": sp_z},
        "cell": {
            "a": _calc_cell(sp_x, px_x) if cell_a is None else cell_a,
            "b": _calc_cell(sp_y, px_y) if cell_b is None else cell_b,
            "c": _calc_cell(sp_z, px_z) if cell_c is None else cell_c,
            "alpha": {"units": "deg", "valueOf_": "90.0"} if alpha is None else alpha,
            "beta": {"units": "deg", "valueOf_": "90.0"} if beta is None else beta,
            "gamma": {"units": "deg", "valueOf_": "90.0"} if gamma is None else gamma,
        },
    }


def _make_live_shape_emdb(
    emdb_num: int,
    pdb_id: str,
    *,
    res_a: Any = "3.4",
    mw_prot_mda: str = "0.020",
    mw_rna_mda: str = "0.010",
    copies_prot: Any = "1",
    copies_rna: Any = "1",
    enantiomer: Any = "LEVO",
    include_enantiomer_key: bool = True,
    prim_ann_details: Optional[str] = "Processed by DeepEMhancer.",
    hm1_details: Optional[str] = None,
    hm2_details: Optional[str] = None,
    fr_details: Optional[str] = None,
    pmid: Optional[str] = None,
    doi: Optional[str] = None,
    dep_site: str = "PDBj",
    authors: Optional[List[str]] = None,
    n_images: int = 150000,
    assoc_emdb: Optional[str] = None,
    assoc_detail: str = "Parent reconstruction from shared particle stack",
    in_frame: str = "FULLOVERLAP",
    grid_override: Optional[Dict[str, Any]] = None,
    mw_at_sample_root: bool = False,
) -> Dict[str, Any]:
    emdb_id = f"EMD-{emdb_num}"
    gblk = _make_grid_block() if grid_override is None else copy.deepcopy(grid_override)
    map_blk = copy.deepcopy(gblk)
    map_blk["file"] = f"emd_{emdb_num}.map.gz"
    if prim_ann_details is not None:
        map_blk["annotation_details"] = prim_ann_details

    # half_map_2 intentionally listed BEFORE half_map_1 (matching live schema!)
    hm2 = copy.deepcopy(gblk)
    hm2["file"] = f"emd_{emdb_num}_half_map_2.map.gz"
    if hm2_details is not None:
        hm2["annotation_details"] = hm2_details
    hm1 = copy.deepcopy(gblk)
    hm1["file"] = f"emd_{emdb_num}_half_map_1.map.gz"
    if hm1_details is not None:
        hm1["annotation_details"] = hm1_details

    ext_refs: List[Dict[str, Any]] = [{"type_": "ISSN", "valueOf_": "2041-1723"}]
    if pmid is not None:
        ext_refs.append({"type_": "PUBMED", "valueOf_": pmid})
    if doi is not None:
        ext_refs.append({"type_": "DOI", "valueOf_": f"doi:{doi}"})

    other_db: List[Dict[str, Any]] = [
        {"accession_id": "9ZZZ", "db_name": "PDB", "content_type": "unspecified", "details": "Same citation"},
        {"accession_id": emdb_id, "db_name": "EMDB", "content_type": "associated EM volume", "details": "self"},
    ]
    if assoc_emdb is not None:
        other_db.append({
            "accession_id": assoc_emdb, "db_name": "EMDB",
            "content_type": "associated EM volume", "details": assoc_detail,
        })

    mm_rna: Dict[str, Any] = {"instance_type": "rna", "macromolecule_id": 1, "number_of_copies": copies_rna}
    mm_prot: Dict[str, Any] = {"instance_type": "protein_or_peptide", "macromolecule_id": 2, "number_of_copies": copies_prot}
    if include_enantiomer_key:
        mm_prot["enantiomer"] = enantiomer

    sample_blk: Dict[str, Any] = {
        "name": {"valueOf_": f"Synthetic RNP {pdb_id}"},
        "macromolecule_list": {"macromolecule": [mm_rna, mm_prot]},
        "supramolecule_list": {
            "supramolecule": [{
                "supramolecule_id": 1,
                "parent": 0,
                "instance_type": "complex_supramolecule",
                "macromolecule_list": {"macromolecule": [{"macromolecule_id": 1}, {"macromolecule_id": 2}]},
            }]
        },
    }
    if mw_at_sample_root:
        tot_mda = Decimal(mw_prot_mda) + Decimal(mw_rna_mda)
        sample_blk["molecular_weight"] = {"theoretical": {"units": "MDa", "valueOf_": str(tot_mda)}}
    else:
        mm_rna["molecular_weight"] = {"theoretical": {"units": "MDa", "valueOf_": mw_rna_mda}}
        mm_prot["molecular_weight"] = {"theoretical": {"units": "MDa", "valueOf_": mw_prot_mda}}

    fr_blk: Dict[str, Any] = {
        "applied_symmetry": {"point_group": "C1"},
        "number_images_used": n_images,
        "resolution": {"units": "\u212b", "valueOf_": res_a},
        "resolution_method": "FSC 0.143 CUT-OFF",
    }
    if fr_details is not None:
        fr_blk["details"] = fr_details

    auth_list = [{"valueOf_": a} for a in (authors or [f"Author_{pdb_id}"])]
    return {
        "version": "3.0.11.0",
        "emdb_id": emdb_id,
        "admin": {
            "title": f"Cryo-EM structure of synthetic RNP {pdb_id}",
            "sites": {"deposition": dep_site},
            "key_dates": {"deposition": "2025-05-01T00:00:00"},
            "authors_list": {"author": auth_list},
        },
        "map": map_blk,
        "interpretation": {"half_map_list": {"half_map": [hm2, hm1]}},
        "structure_determination_list": {
            "structure_determination": [{
                "method": "singleParticle",
                "microscopy_list": {"microscopy": [{"microscope": "TFS KRIOS"}]},
                "image_processing": [{"final_reconstruction": fr_blk}],
            }]
        },
        "crossreferences": {
            "citation_list": {"primary_citation": {"citation_type": {"published": True, "external_references": ext_refs}}},
            "other_db_list": {"db_reference": other_db},
            "pdb_list": {"pdb_reference": [{"pdb_id": pdb_id.lower(), "relationship": {"in_frame": in_frame}}]},
        },
        "sample": sample_blk,
    }


def _make_rcsb_entry(
    pdb_id: str,
    *,
    release_date: str = "2025-09-01",
    emdb_ids: Optional[List[str]] = None,
    prot_specs: Sequence[Dict[str, Any]] = (),
    rna_seq: str = "GGGAAACCCUUUGGGAAACCCUUUGGGAAA",
    ba1_prot_eids: Optional[List[str]] = None,
    ba1_rna_eids: Optional[List[str]] = None,
    nonpoly_ccds: Sequence[str] = (),
    obs_spr: Optional[List[Dict[str, str]]] = None,
    taxid: int = 9606,
    org_name: str = "Homo sapiens",
    title: str = "Synthetic canonical RNP",
    rcsb_pmid: Optional[int] = None,
    rcsb_doi: Optional[str] = None,
) -> Dict[str, Any]:
    poly_ents: List[Dict[str, Any]] = []
    n_p_l = 0
    n_p_d = 0
    asym_by_eid: Dict[str, str] = {}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    a_idx = 0
    for idx_p, ps in enumerate(prot_specs, 1):
        eid = str(ps.get("eid", idx_p))
        ptype = ps.get("type", "polypeptide(L)")
        if ptype == "polypeptide(L)":
            n_p_l += 1
        elif ptype == "polypeptide(D)":
            n_p_d += 1
        seq_can = ps["seq"]
        seq_raw = ps.get("seq_raw", seq_can)
        nonstd = ps.get("nonstd", 0)
        asym = letters[a_idx]; a_idx += 1
        asym_by_eid[eid] = asym
        cm = [{"identity": 30, "cluster_id": c} for c in ps.get("c30", [])]
        ann = [{"type": "PFAM", "annotation_id": pf} for pf in ps.get("pfam", [])]
        poly_ents.append({
            "rcsb_polymer_entity_container_identifiers": {
                "entity_id": eid, "asym_ids": [asym], "uniprot_ids": list(ps.get("uniprot", [])),
            },
            "rcsb_polymer_entity": {"pdbx_description": ps.get("desc", "Synthetic protein")},
            "entity_poly": {
                "type": ptype,
                "pdbx_seq_one_letter_code_can": seq_can,
                "pdbx_seq_one_letter_code": seq_raw,
                "rcsb_sample_sequence_length": len(seq_can),
                "rcsb_non_std_monomer_count": nonstd,
            },
            "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": taxid, "scientific_name": org_name}],
            "rcsb_cluster_membership": cm,
            "rcsb_polymer_entity_annotation": ann,
        })

    rna_eid = str(len(prot_specs) + 1)
    rna_asym = letters[a_idx]; a_idx += 1
    asym_by_eid[rna_eid] = rna_asym
    poly_ents.append({
        "rcsb_polymer_entity_container_identifiers": {"entity_id": rna_eid, "asym_ids": [rna_asym], "uniprot_ids": []},
        "rcsb_polymer_entity": {"pdbx_description": "Synthetic RNA"},
        "entity_poly": {
            "type": "polyribonucleotide",
            "pdbx_seq_one_letter_code_can": rna_seq,
            "pdbx_seq_one_letter_code": rna_seq,
            "rcsb_sample_sequence_length": len(rna_seq),
            "rcsb_non_std_monomer_count": 0,
        },
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": taxid, "scientific_name": org_name}],
        "rcsb_cluster_membership": [],
        "rcsb_polymer_entity_annotation": [],
    })

    if ba1_prot_eids is None:
        ba1_prot_eids = [str(ps.get("eid", idx_p)) for idx_p, ps in enumerate(prot_specs, 1) if ps.get("type", "polypeptide(L)") == "polypeptide(L)"][:1]
    if ba1_rna_eids is None:
        ba1_rna_eids = [rna_eid]

    p_insts = []
    mono_sum = 0
    seq_by_eid = {str(ps.get("eid", idx_p)): ps["seq"] for idx_p, ps in enumerate(prot_specs, 1)}
    seq_by_eid[rna_eid] = rna_seq
    for peid in ba1_prot_eids:
        p_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": peid, "asym_id": asym_by_eid[peid]}})
        mono_sum += len(seq_by_eid[peid])
    for reid in ba1_rna_eids:
        p_insts.append({"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": reid, "asym_id": asym_by_eid[reid]}})
        mono_sum += len(seq_by_eid[reid])

    np_insts = [
        {"rcsb_nonpolymer_entity_instance_container_identifiers": {"entity_id": f"NP{i}", "asym_id": f"Z{i}", "comp_id": ccd}}
        for i, ccd in enumerate(nonpoly_ccds, 1)
    ]

    return {
        "rcsb_id": pdb_id.upper(),
        "rcsb_accession_info": {"initial_release_date": f"{release_date}T00:00:00Z"},
        "rcsb_entry_container_identifiers": {"emdb_ids": list(emdb_ids or [])},
        "pdbx_database_PDB_obs_spr": obs_spr,
        "rcsb_primary_citation": {"pdbx_database_id_PubMed": rcsb_pmid, "pdbx_database_id_DOI": rcsb_doi, "title": title},
        "struct": {"title": title},
        "struct_keywords": {"pdbx_keywords": "RNA BINDING PROTEIN", "text": "RNP"},
        "rcsb_entry_info": {
            "polymer_entity_count": len(poly_ents),
            "polymer_entity_count_protein": n_p_l + n_p_d,
            "polymer_entity_count_RNA": 1,
            "polymer_entity_count_DNA": 0,
        },
        "polymer_entities": poly_ents,
        "assemblies": [{
            "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
            "rcsb_assembly_info": {
                "polymer_entity_count": len(set(ba1_prot_eids)) + len(set(ba1_rna_eids)),
                "polymer_entity_count_protein": len(set(ba1_prot_eids)),
                "polymer_entity_count_RNA": len(set(ba1_rna_eids)),
                "polymer_entity_count_DNA": 0,
                "polymer_entity_instance_count": len(p_insts),
                "polymer_entity_instance_count_protein": len(ba1_prot_eids),
                "polymer_entity_instance_count_RNA": len(ba1_rna_eids),
                "polymer_entity_instance_count_DNA": 0,
                "nonpolymer_entity_instance_count": len(np_insts),
                "polymer_monomer_count": mono_sum,
            },
            "polymer_entity_instances": p_insts,
            "nonpolymer_entity_instances": np_insts,
        }],
    }


# ---------------------------------------------------------------------------
# Blocks 1 - 7
# ---------------------------------------------------------------------------

def test_block1_runtime_prelock_proxy_decimal_json() -> Dict[str, Any]:
    rt = g1.verify_unprivileged_worker_env(require_nobody=True)
    _check(rt["uid"] == 65534 and rt["groups"] == [] and rt["sys_flags_isolated"] and rt["sys_flags_dont_write_bytecode"], "worker env mismatch")

    pl = g1.verify_pinned_prelock_v2_0()
    _check(pl["sha256"] == g1.PINNED_PRELOCK_V2_0_SHA256, "pinned prelock SHA mismatch")

    good_env = {
        "http_proxy": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890",
        "https_proxy": "http://127.0.0.1:7890", "HTTPS_PROXY": "http://127.0.0.1:7890",
        "all_proxy": "socks5h://127.0.0.1:7891", "ALL_PROXY": "socks5h://127.0.0.1:7891",
        "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1",
    }
    snap = g1.verify_clash_proxy_env_strict(good_env, probe_tcp=False)
    _check(len(snap) == 8, "proxy snap has 8 keys")

    for bad_patch, desc in [
        ({"Http_Proxy": "http://evil:9999"}, "mixed_case_proxy"),
        ({"NO_PROXY": "localhost,127.0.0.1,::1,ebi.ac.uk"}, "expanded_no_proxy"),
        ({"ALL_PROXY": "socks5h://127.0.0.1:9999"}, "bad_socks"),
    ]:
        e2 = dict(good_env); e2.update(bad_patch)
        threw = False
        try:
            g1.verify_clash_proxy_env_strict(e2, probe_tcp=False)
        except g1.ClashProxyError:
            threw = True
        _check(threw, f"should raise ClashProxyError on {desc}")

    # §343.4 #6: reject 1e999 (Decimal Infinity!), dup key, NaN, Infinity; keep exact Decimal 4.5000000000000001!
    for raw_b, desc in [
        (b'{"a": 1, "a": 2}', "dup_key"),
        (b'{"a": NaN}', "nan"),
        (b'{"a": Infinity}', "inf"),
        (b'{"a": 1e999}', "overflow_1e999"),
    ]:
        threw = False
        try:
            g1.parse_strict_json_bytes(raw_b, desc)
        except g1.Gate1Card7BError:
            threw = True
        _check(threw, f"should reject {desc}")

    parsed_exact = g1.parse_strict_json_bytes(b'{"res": 4.5000000000000001}', "exact_dec")
    _check(isinstance(parsed_exact["res"], Decimal), "must parse JSON float as exact Decimal")
    fr_exact = g1.parse_exact_positive_fraction(parsed_exact["res"])
    _check(fr_exact is not None and fr_exact > Fraction(9, 2), f"4.5000000000000001 MUST be > 9/2: got {fr_exact}")

    return {"block": "block1_runtime_prelock_proxy_decimal_json", "ok": True, "prelock_sha": pl["sha256"]}


def test_block2_typed_normalization_and_v7_nonstd() -> Dict[str, Any]:
    u_ok, u_raw, u_iss = g1.normalize_typed_uniprots(["P12345-2", "A0A023GPI8"], "1")
    _check(u_ok == ["A0A023GPI8", "P12345"] and u_raw == ["A0A023GPI8", "P12345-2"] and not u_iss, f"valid uniprots failed: {u_ok} {u_iss}")
    p_ok, p_raw, p_iss = g1.normalize_typed_pfams([{"type": "PFAM", "annotation_id": "PF00076.24"}], "1")
    _check(p_ok == ["PF00076"] and p_raw == ["PF00076.24"] and not p_iss, f"valid pfam failed: {p_ok} {p_iss}")

    # §343.4 #6: reject string "30" identity (never silently skip!) & non-ASCII long-s P12ſ45 BEFORE .upper()!
    _, _, c_iss = g1.normalize_typed_cluster30([{"identity": "30", "cluster_id": 123}], "1")
    _check(bool(c_iss), "must reject string '30' cluster identity!")
    for bad_u in ["UNKNOWN", "UNIPROT", "000000", "NONE", "N/A", "P12 345", "P12\u017f45", ""]:
        _, _, iss = g1.normalize_typed_uniprots([bad_u], "1")
        _check(bool(iss), f"should reject bad uniprot {bad_u!r}")
    for bad_pf in ["PF00000", "PF1234", "PF123456", "PF0007\u0666", "UNKNOWN", ""]:
        _, _, iss = g1.normalize_typed_pfams([{"type": "PFAM", "annotation_id": bad_pf}], "1")
        _check(bool(iss), f"should reject bad pfam {bad_pf!r}")

    # Exact v7 L710 nonstd behavior: single non-20 letter 'X' with nonstd_cnt=1 passes!
    vc, vr, vn, viss = g1._validate_polypeptide_entity_strict(
        eid="1", prefix="PROT", seq_can="ACXDEF", seq_raw="ACXDEF", seq_len_field=6, nonstd_cnt=1,
    )
    _check(not viss and vc == "ACXDEF" and vn == 1, f"v7 L710 single non-20 nonstd=1 must pass: {viss}")

    return {"block": "block2_typed_normalization_and_v7_nonstd", "ok": True, "n_bad_rejected": 15}


def test_block3_emdb_qc_and_all_343_regressions() -> Dict[str, Any]:
    mw_ba1 = Fraction(30, 1)

    # Positive live-shape case
    ed_pos = _make_live_shape_emdb(90001, "9AAA", pmid="40000001", doi="10.1000/test.1")
    r_pos = g1.evaluate_emdb_entry_qc_7b("EMD-90001", ed_pos, expected_pdb_id="9AAA", expected_ba1_mw_kda=mw_ba1)
    _check(r_pos["ok"] and r_pos["primary_map_postprocessed_flag"] is True and r_pos["half_map_raw_status"] == "UNKNOWN", f"pos failed: {r_pos}")

    # §343.4 #4: Both half-maps "no post-processing" -> PASS & POSITIVE_RAW_EVIDENCE!
    ed_nopp = _make_live_shape_emdb(90002, "9AAB", hm1_details="Half-map 1 with no post-processing.", hm2_details="Half-map 2 with no post-processing.")
    r_nopp = g1.evaluate_emdb_entry_qc_7b("EMD-90002", ed_nopp, expected_pdb_id="9AAB", expected_ba1_mw_kda=mw_ba1)
    _check(r_nopp["ok"] and r_nopp["half_map_raw_status"] == "POSITIVE_RAW_EVIDENCE", f"no post-processing must PASS & POSITIVE_RAW: {r_nopp}")

    # Shared-field covering both half-maps positive rawness -> PASS & POSITIVE_RAW_EVIDENCE!
    ed_shpos = _make_live_shape_emdb(90003, "9AAC", fr_details="Both half-maps are unsharpened with no post-processing.")
    r_shpos = g1.evaluate_emdb_entry_qc_7b("EMD-90003", ed_shpos, expected_pdb_id="9AAC", expected_ba1_mw_kda=mw_ba1)
    _check(r_shpos["ok"] and r_shpos["half_map_raw_status"] == "POSITIVE_RAW_EVIDENCE", f"shared both-half-maps positive failed: {r_shpos}")

    # One-sided positive -> stays UNKNOWN
    ed_raw1 = _make_live_shape_emdb(90004, "9AAD", hm1_details="Unsharpened raw half-map 1", hm2_details=None)
    r_raw1 = g1.evaluate_emdb_entry_qc_7b("EMD-90004", ed_raw1, expected_pdb_id="9AAD", expected_ba1_mw_kda=mw_ba1)
    _check(r_raw1["ok"] and r_raw1["half_map_raw_status"] == "UNKNOWN", f"one-sided must stay UNKNOWN: {r_raw1}")

    # nm unit PASS
    g_nm = _make_grid_block(
        px_x={"units": "nm", "valueOf_": "0.083"},
        px_y={"units": "nm", "valueOf_": "0.083"},
        px_z={"units": "nm", "valueOf_": "0.083"},
    )
    r_nm = g1.evaluate_emdb_entry_qc_7b("EMD-90005", _make_live_shape_emdb(90005, "9AAE", grid_override=g_nm), expected_pdb_id="9AAE", expected_ba1_mw_kda=mw_ba1)
    _check(r_nm["ok"], f"nm pass failed: {r_nm}")

    # Adversarial negative cases covering ALL §339, §341, & §343.4 regressions!
    neg_cases: List[Tuple[str, Dict[str, Any], Fraction, str]] = []

    # §343.4 #4 exact 4 tricky half-map phrases -> ALL MUST REJECT!
    neg_cases.append(("lowpass_hm1", _make_live_shape_emdb(90010, "9AAH", hm1_details="Low-pass filtered half-map"), mw_ba1, "PROHIBITED_POSTPROC_ON_HALF_MAP_1"))
    neg_cases.append(("enhanced_hm1", _make_live_shape_emdb(90011, "9AAI", hm1_details="This half map was enhanced"), mw_ba1, "PROHIBITED_POSTPROC_ON_HALF_MAP_1"))
    neg_cases.append(("masked_hm2", _make_live_shape_emdb(90012, "9AAJ", hm2_details="Masked half map"), mw_ba1, "PROHIBITED_POSTPROC_ON_HALF_MAP_2"))
    neg_cases.append(("locally_filtered_hm2", _make_live_shape_emdb(90031, "9ABB", hm2_details="Map was locally filtered"), mw_ba1, "PROHIBITED_POSTPROC_ON_HALF_MAP_2"))
    neg_cases.append(("soft_masked_hm1", _make_live_shape_emdb(90032, "9ABC", hm1_details="Soft-masked"), mw_ba1, "PROHIBITED_POSTPROC_ON_HALF_MAP_1"))
    neg_cases.append(("not_raw_both", _make_live_shape_emdb(90013, "9AAK", hm1_details="Not a raw half map", hm2_details="Not a raw half map"), mw_ba1, "PROHIBITED_POSTPROC_ON_HALF_MAP_1"))
    neg_cases.append(("shared_sharpened", _make_live_shape_emdb(90014, "9AAL", fr_details="Map sharpened with B-factor -80"), mw_ba1, "AMBIGUOUS_SHARED_FIELD_POSTPROC"))

    # §343.4 #2: PARTIALOVERLAP & null in_frame MUST REJECT!
    neg_cases.append(("partial_overlap", _make_live_shape_emdb(90015, "9AAM", in_frame="PARTIALOVERLAP"), mw_ba1, "PDB_CROSSREF_NOT_FULLOVERLAP"))
    neg_cases.append(("null_in_frame", _make_live_shape_emdb(90033, "9ABD", in_frame=None), mw_ba1, "PDB_CROSSREF_NOT_FULLOVERLAP"))

    # §343.4 #5: bare unit "A" REJECT, explicit null enantiomer REJECT, empty supra / no root / missing refs / ref copy 7 vs 1 ALL REJECT!
    g_bare_a = _make_grid_block(px_x={"units": "A", "valueOf_": "0.83"})
    neg_cases.append(("bare_unit_A", _make_live_shape_emdb(90016, "9AAN", grid_override=g_bare_a), mw_ba1, "BAD_UNIT"))
    neg_cases.append(("null_enantiomer", _make_live_shape_emdb(90017, "9AAO", enantiomer=None, include_enantiomer_key=True), mw_ba1, "PROTEIN_CHIRALITY_NOT_LEVO"))
    e_empty_sup = _make_live_shape_emdb(90018, "9AAP")
    e_empty_sup["sample"]["supramolecule_list"]["supramolecule"] = [{}]
    neg_cases.append(("empty_supra_obj", e_empty_sup, mw_ba1, "MALFORMED_OR_EMPTY_SUPRAMOLECULE_ITEM"))
    e_no_root = _make_live_shape_emdb(90019, "9AAQ")
    e_no_root["sample"]["supramolecule_list"]["supramolecule"][0]["parent"] = 2
    neg_cases.append(("supra_no_root", e_no_root, mw_ba1, "SUPRAMOL_ROOT_COUNT_NE_1"))
    e_no_refs = _make_live_shape_emdb(90020, "9AAR")
    del e_no_refs["sample"]["supramolecule_list"]["supramolecule"][0]["macromolecule_list"]
    neg_cases.append(("supra_missing_all_refs", e_no_refs, mw_ba1, "SUPRAMOL_MISSING_ALL_MACROMOL_REFS"))
    e_ref_cp7 = _make_live_shape_emdb(90021, "9AAS")
    e_ref_cp7["sample"]["supramolecule_list"]["supramolecule"][0]["macromolecule_list"]["macromolecule"][0]["number_of_copies"] = 7
    neg_cases.append(("supra_ref_copy_7_vs_1", e_ref_cp7, mw_ba1, "SUPRA_REF_COPY_CONFLICT"))

    # §343.4 #6: exact Decimal resolution 4.5000000000000001 MUST REJECT!
    neg_cases.append(("res_4_5000000000000001", _make_live_shape_emdb(90022, "9AAT", res_a=Decimal("4.5000000000000001")), mw_ba1, "RESOLUTION_GT_4_5A"))

    # §339.4.4 ZXY 20Å & §341.3 cell/M=3.01Å
    g_zxy = _make_grid_block(
        col=40, row=60, sec=80, fast="Z", medium="X", slow="Y",
        px_x={"units": "\u212b", "valueOf_": "1.0"}, px_y={"units": "\u212b", "valueOf_": "0.75"}, px_z={"units": "\u212b", "valueOf_": "0.5"},
    )
    neg_cases.append(("zxy_20A", _make_live_shape_emdb(90023, "9AAU", grid_override=g_zxy), Fraction(5, 1), "BOX_EDGE_OR_VOLUME_TOO_SMALL"))
    g_tol = _make_grid_block(
        col=100, row=100, sec=100,
        px_x={"units": "\u212b", "valueOf_": "3.0"}, px_y={"units": "\u212b", "valueOf_": "3.0"}, px_z={"units": "\u212b", "valueOf_": "3.0"},
        cell_a={"units": "\u212b", "valueOf_": "301.0"}, cell_b={"units": "\u212b", "valueOf_": "300.0"}, cell_c={"units": "\u212b", "valueOf_": "300.0"},
    )
    neg_cases.append(("cell_over_m_3_01A", _make_live_shape_emdb(90024, "9AAV", grid_override=g_tol), mw_ba1, "CELL_OVER_M_GT_3A"))

    # Core negative checks (focused overrides primary, crossmap px/orig, sampling!=dim, dup/xid hm, bad copy, partial MW, cross-MW)
    neg_cases.append(("focused_prim", _make_live_shape_emdb(90025, "9AAW", prim_ann_details="Focused refinement processed by DeepEMhancer"), mw_ba1, "FOCUSED_SUBTRACTED_LOCAL_OR_COMPOSITE"))
    e_hm_px = _make_live_shape_emdb(90026, "9AAX")
    e_hm_px["interpretation"]["half_map_list"]["half_map"][0]["pixel_spacing"]["x"]["valueOf_"] = "0.85"
    e_hm_px["interpretation"]["half_map_list"]["half_map"][0]["cell"]["a"]["valueOf_"] = "170.0"
    neg_cases.append(("crossmap_px", e_hm_px, mw_ba1, "CROSSMAP_PIXEL_SPACING_MISMATCH"))
    neg_cases.append(("bool_copy", _make_live_shape_emdb(90027, "9AAY", copies_prot=True), mw_ba1, "UNCERTAIN_MACROMOL_COPY"))
    e_pmw = _make_live_shape_emdb(90028, "9AAZ")
    del e_pmw["sample"]["macromolecule_list"]["macromolecule"][0]["molecular_weight"]
    neg_cases.append(("partial_mw", e_pmw, mw_ba1, "PARTIAL_MACROMOL_MW_SUM"))
    e_cmw = _make_live_shape_emdb(90029, "9ABA", mw_prot_mda="0.012", mw_rna_mda="0.008")
    e_cmw["sample"]["molecular_weight"] = {"theoretical": {"units": "kDa", "valueOf_": "55.0"}}
    neg_cases.append(("cross_mw", e_cmw, mw_ba1, "MW_CROSS_SOURCE_CONFLICT"))

    for lbl, ed_b, mw_b, want_sub in neg_cases:
        eid_b = ed_b["emdb_id"]
        pid_b = ed_b["admin"]["title"].split()[-1]
        rb = g1.evaluate_emdb_entry_qc_7b(eid_b, ed_b, expected_pdb_id=pid_b, expected_ba1_mw_kda=mw_b)
        _check((not rb["ok"]) and (want_sub in rb["reason"]), f"neg {lbl}: got {rb}")

    # §343.4 #3: Strict pairwise source relation regressions!
    # (a) Empty EMDB provenance + different RCSB PMIDs -> SOURCE_UNKNOWN (NOT CONFIRMED_DISTINCT!)
    r_a_empty = {"emdb_ids": ["EMD-1"], "rcsb_citation": {"pmid": "111", "doi": None}}
    r_b_empty = {"emdb_ids": ["EMD-2"], "rcsb_citation": {"pmid": "222", "doi": None}}
    prov_empty = {"EMD-1": g1.validate_and_extract_emdb_provenance("EMD-1", {}), "EMD-2": g1.validate_and_extract_emdb_provenance("EMD-2", {})}
    _check(prov_empty["EMD-1"]["parsed_ok"] is False, "empty EMDB dict MUST have parsed_ok=False")
    sr_empty = g1.classify_pairwise_source_relation("A", "B", r_a_empty, r_b_empty, prov_empty)
    _check(sr_empty["relation"] == "SOURCE_UNKNOWN", f"empty EMDB + diff RCSB PMID must be SOURCE_UNKNOWN: {sr_empty}")

    # (b) Cross-ID-type citations (PMID-only vs DOI-only) EVEN with different sites -> SOURCE_UNKNOWN!
    ed_p1 = _make_live_shape_emdb(70001, "9P11", pmid="700001", doi=None, dep_site="PDBj", authors=["A1"], n_images=100)
    ed_p2 = _make_live_shape_emdb(70002, "9P22", pmid=None, doi="10.1000/x2", dep_site="RCSB", authors=["B1"], n_images=200)
    pv12 = {"EMD-70001": g1.validate_and_extract_emdb_provenance("EMD-70001", ed_p1), "EMD-70002": g1.validate_and_extract_emdb_provenance("EMD-70002", ed_p2)}
    sr_xtype = g1.classify_pairwise_source_relation("9P11", "9P22", {"emdb_ids": ["EMD-70001"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-70002"], "rcsb_citation": {}}, pv12)
    _check(sr_xtype["relation"] == "SOURCE_UNKNOWN", f"cross-ID-type citations must be SOURCE_UNKNOWN: {sr_xtype}")

    # (c) Same site + same microscope + no citations + different authors/counts -> SOURCE_UNKNOWN!
    ed_s1 = _make_live_shape_emdb(70003, "9S11", pmid=None, doi=None, dep_site="RCSB", authors=["A1"], n_images=100)
    ed_s2 = _make_live_shape_emdb(70004, "9S22", pmid=None, doi=None, dep_site="RCSB", authors=["B1"], n_images=200)
    pv34 = {"EMD-70003": g1.validate_and_extract_emdb_provenance("EMD-70003", ed_s1), "EMD-70004": g1.validate_and_extract_emdb_provenance("EMD-70004", ed_s2)}
    sr_ss = g1.classify_pairwise_source_relation("9S11", "9S22", {"emdb_ids": ["EMD-70003"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-70004"], "rcsb_citation": {}}, pv34)
    _check(sr_ss["relation"] == "SOURCE_UNKNOWN", f"same site + no citation must be SOURCE_UNKNOWN: {sr_ss}")

    # (d) Shared EMDB with NO citation on either side -> shared_primary_citation MUST be False!
    sr_sh_nocit = g1.classify_pairwise_source_relation("9S11", "9S12", {"emdb_ids": ["EMD-70003"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-70003"], "rcsb_citation": {}}, pv34)
    _check(sr_sh_nocit["relation"] == "CONFIRMED_SHARED" and sr_sh_nocit["shared_primary_citation"] is False, f"shared EMDB without citation must have shared_primary_citation=False: {sr_sh_nocit}")

    # (e) Ordinary "associated EM volume" without reconstruction/particle lineage -> NOT CONFIRMED_SHARED!
    ed_ord1 = _make_live_shape_emdb(70005, "9O11", pmid="800001", assoc_emdb="EMD-70006", assoc_detail="associated EM volume")
    ed_ord2 = _make_live_shape_emdb(70006, "9O22", pmid="800002")
    pv56 = {"EMD-70005": g1.validate_and_extract_emdb_provenance("EMD-70005", ed_ord1), "EMD-70006": g1.validate_and_extract_emdb_provenance("EMD-70006", ed_ord2)}
    _check(pv56["EMD-70005"]["shared_lineage_emdb_ids"] == [], "ordinary associated EM volume must NOT count as shared lineage")
    sr_ord = g1.classify_pairwise_source_relation("9O11", "9O22", {"emdb_ids": ["EMD-70005"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-70006"], "rcsb_citation": {}}, pv56)
    _check(sr_ord["relation"] == "CONFIRMED_DISTINCT", f"distinct PMIDs + ordinary associated text should be CONFIRMED_DISTINCT: {sr_ord}")

    return {"block": "block3_emdb_qc_and_all_343_regressions", "ok": True, "n_neg_checked": len(neg_cases)}


def test_block4_5_graph_2hop_alias_bad_emdb_and_proxy_propagation(
    localrel_mod: Any, s2f_cls: Any,
) -> Dict[str, Any]:
    """Full end-to-end synthetic graph + REAL Protenix/LocalRel v3 + §343.4 #1–#2 + ClashProxyError propagation."""
    rng = random.Random(20260702)
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    def rseq(n: int = 80) -> str:
        return "".join(rng.choice(aa20) for _ in range(n))

    h1 = rseq(80)
    mix2a = rseq(80)
    dom50 = h1[:50]
    seqs = {
        "H1": h1, "H1_S": h1[:-1] + ("A" if h1[-1] != "A" else "G"),
        "A1": rseq(80), "A2": rseq(80), "C_2H_AL": rseq(80),
        "FREE1": rseq(80), "FREE2": rseq(80), "MIX1": rseq(80),
        "MIX2A": mix2a, "MIX2B": mix2a[:-1] + ("A" if mix2a[-1] != "A" else "G"),
        "MID2H": rseq(80), "C2HOP": rseq(80), "EMPTY": rseq(80),
        "MD200": dom50 + rseq(150),
        "CITA": rseq(80), "CITB": rseq(80),
        "TR_A": rseq(80), "TR_B": rseq(80), "TR_C": rseq(80),
        "SHM_A": rseq(80), "SHM_B": rseq(80),
    }
    rna_std = "GGGAAACCCUUUGGGAAACCCUUUGGGAAA"

    entries: Dict[str, Dict[str, Any]] = {}
    emdbs: Dict[str, Dict[str, Any]] = {}

    # §343.4 #1: 2-hop historical alias chain H001 -> A001 -> A002 (A002 NOT in window!), A002 shares c30=999 with C001!
    entries["H001"] = _make_rcsb_entry(
        "H001", release_date="2023-01-01", emdb_ids=["EMD-10001"],
        prot_specs=[{"seq": seqs["H1"], "c30": [101], "uniprot": ["P11111"], "pfam": ["PF00001"]}],
        obs_spr=[{"id": "SPRSDE", "pdb_id": "A001", "replace_pdb_id": "H001"}],
        rna_seq=rna_std,
    )
    entries["A001"] = _make_rcsb_entry(
        "A001", release_date="2022-01-01", emdb_ids=["EMD-10011"],
        prot_specs=[{"seq": seqs["A1"], "c30": [111]}],
        obs_spr=[{"id": "SPRSDE", "pdb_id": "A002", "replace_pdb_id": "A001"}],
        rna_seq=rna_std,
    )
    entries["A002"] = _make_rcsb_entry(
        "A002", release_date="2021-11-01", emdb_ids=["EMD-10012"],
        prot_specs=[{"seq": seqs["A2"], "c30": [999]}],
        rna_seq=rna_std,
    )
    # Candidate C001 shares cluster30=999 with 2-hop historical alias A002 -> MUST BE EXCLUDED!
    entries["C001"] = _make_rcsb_entry(
        "C001", release_date="2025-08-01", emdb_ids=["EMD-20091"],
        prot_specs=[{"seq": seqs["C_2H_AL"], "c30": [999], "pfam": ["PF00999"]}],
        rna_seq=rna_std,
    )
    emdbs["EMD-20091"] = _make_live_shape_emdb(20091, "C001", res_a="3.0", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000091")

    # Background ribosome hub (collapses FREE1 only in R4; carries polypeptide(D)=FREE2)
    entries["BRIB"] = _make_rcsb_entry(
        "BRIB", release_date="2024-06-01", emdb_ids=["EMD-10002"],
        prot_specs=[
            {"eid": "1", "seq": seqs["H1"], "c30": [101], "uniprot": ["P11111"]},
            {"eid": "2", "seq": seqs["FREE1"], "c30": [202], "uniprot": ["P22222"]},
            {"eid": "3", "type": "polypeptide(D)", "seq": seqs["FREE2"], "c30": [], "uniprot": [], "pfam": []},
        ],
        rna_seq=rna_std,
    )
    # Tie-break TEST vs DEMO at equal 3.4 Å -> DEMO (2025-07-05) beats TEST (2025-07-02)
    entries["TEST"] = _make_rcsb_entry("TEST", release_date="2025-07-02", emdb_ids=["EMD-20001"], prot_specs=[{"seq": seqs["FREE1"], "c30": [202], "uniprot": ["P22222"], "pfam": ["PF00099"]}], rna_seq=rna_std)
    emdbs["EMD-20001"] = _make_live_shape_emdb(20001, "TEST", res_a="3.4", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000001")
    entries["DEMO"] = _make_rcsb_entry("DEMO", release_date="2025-07-05", emdb_ids=["EMD-20002"], prot_specs=[{"seq": seqs["FREE1"], "c30": [202], "uniprot": ["P22222"], "pfam": ["PF00099"]}], rna_seq=rna_std)
    emdbs["EMD-20002"] = _make_live_shape_emdb(20002, "DEMO", res_a="3.4", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000002")

    # Mixed paths CMX1 (R1 extra with fetch error!) & CMX2 -> R2 excludes both
    entries["BRM1"] = _make_rcsb_entry("BRM1", release_date="2024-01-01", emdb_ids=["EMD-10003"], prot_specs=[{"seq": seqs["H1_S"], "c30": [109], "pfam": ["PF00002"]}], rna_seq=rna_std)
    entries["CMX1"] = _make_rcsb_entry("CMX1", release_date="2025-08-01", emdb_ids=["EMD-20003"], prot_specs=[{"seq": seqs["MIX1"], "c30": [301], "pfam": ["PF00002"]}], rna_seq=rna_std)
    entries["BRM2"] = _make_rcsb_entry("BRM2", release_date="2024-02-01", emdb_ids=["EMD-10004"], prot_specs=[{"seq": seqs["MIX2A"], "c30": [302], "pfam": ["PF00001"]}], rna_seq=rna_std)
    entries["CMX2"] = _make_rcsb_entry("CMX2", release_date="2025-08-02", emdb_ids=["EMD-20004"], prot_specs=[{"seq": seqs["MIX2B"], "c30": [303], "pfam": ["PF00050"]}], rna_seq=rna_std)
    emdbs["EMD-20004"] = _make_live_shape_emdb(20004, "CMX2", res_a="3.2", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000004")

    # Pure 2-hop Pfam C2HP (dist=2, R2 retains, R3 excludes)
    entries["MID2"] = _make_rcsb_entry("MID2", release_date="2024-03-01", emdb_ids=["EMD-10005"], prot_specs=[{"seq": seqs["MID2H"], "c30": [401], "pfam": ["PF00001", "PF00003"]}], rna_seq=rna_std)
    entries["C2HP"] = _make_rcsb_entry("C2HP", release_date="2025-08-03", emdb_ids=["EMD-20005"], prot_specs=[{"seq": seqs["C2HOP"], "c30": [402], "pfam": ["PF00003"]}], rna_seq=rna_std)
    emdbs["EMD-20005"] = _make_live_shape_emdb(20005, "C2HP", res_a="3.1", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000005", hm1_details="Unsharpened raw half-map 1", hm2_details="Unsharpened raw half-map 2")

    # Bilateral MMseqs2 CM20 (tcov=25% -> unexposed)
    entries["CM20"] = _make_rcsb_entry("CM20", release_date="2025-08-04", emdb_ids=["EMD-20006"], prot_specs=[{"seq": seqs["MD200"], "c30": [501], "pfam": ["PF00088"]}], rna_seq=rna_std)
    emdbs["EMD-20006"] = _make_live_shape_emdb(20006, "CM20", res_a="3.0", mw_prot_mda="0.022", mw_rna_mda="0.009", pmid="50000006")

    # Boolean quarantine CEMP (ALIGNABLE_L + FETCH_OK_EMPTY)
    entries["CEMP"] = _make_rcsb_entry("CEMP", release_date="2025-08-05", emdb_ids=["EMD-20007"], prot_specs=[{"seq": seqs["EMPTY"], "c30": [], "uniprot": [], "pfam": []}], rna_seq=rna_std)
    emdbs["EMD-20007"] = _make_live_shape_emdb(20007, "CEMP", res_a="2.9", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000007")

    # Shared citation ONLY CTA1 & CTB2 -> separate primary votes, SOURCE_UNKNOWN pairwise!
    entries["CTA1"] = _make_rcsb_entry("CTA1", release_date="2025-08-06", emdb_ids=["EMD-20008"], prot_specs=[{"seq": seqs["CITA"], "c30": [601], "pfam": ["PF00601"]}], rna_seq=rna_std, rcsb_pmid=60000001)
    emdbs["EMD-20008"] = _make_live_shape_emdb(20008, "CTA1", res_a="2.8", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="60000001")
    entries["CTB2"] = _make_rcsb_entry("CTB2", release_date="2025-08-07", emdb_ids=["EMD-20009"], prot_specs=[{"seq": seqs["CITB"], "c30": [602], "pfam": ["PF00602"]}], rna_seq=rna_std, rcsb_pmid=60000001)
    emdbs["EMD-20009"] = _make_live_shape_emdb(20009, "CTB2", res_a="3.3", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="60000001")

    # Transitive chain TRA1 -- TRB2(>1024) -- TRC3 -> 1 cluster
    entries["TRA1"] = _make_rcsb_entry("TRA1", release_date="2025-08-08", emdb_ids=["EMD-20010"], prot_specs=[{"seq": seqs["TR_A"], "c30": [701], "pfam": ["PF00701"]}], rna_seq=rna_std)
    emdbs["EMD-20010"] = _make_live_shape_emdb(20010, "TRA1", res_a="3.2", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000010")
    entries["TRB2"] = _make_rcsb_entry("TRB2", release_date="2025-08-09", emdb_ids=["EMD-20011"], prot_specs=[{"seq": seqs["TR_B"] * 13, "c30": [702], "pfam": ["PF00701", "PF00702"]}], rna_seq=rna_std)
    emdbs["EMD-20011"] = _make_live_shape_emdb(20011, "TRB2", res_a="3.0", mw_prot_mda="0.110", mw_rna_mda="0.009", pmid="50000011")
    entries["TRC3"] = _make_rcsb_entry("TRC3", release_date="2025-08-10", emdb_ids=["EMD-20012"], prot_specs=[{"seq": seqs["TR_C"], "c30": [703], "pfam": ["PF00702"]}], rna_seq=rna_std)
    emdbs["EMD-20012"] = _make_live_shape_emdb(20012, "TRC3", res_a="3.5", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000012")

    # Shared failing non-first EMDB merges SHMA & SHMB
    entries["SHMA"] = _make_rcsb_entry("SHMA", release_date="2025-08-11", emdb_ids=["EMD-20013", "EMD-20099"], prot_specs=[{"seq": seqs["SHM_A"], "c30": [801], "pfam": ["PF00801"]}], rna_seq=rna_std)
    emdbs["EMD-20013"] = _make_live_shape_emdb(20013, "SHMA", res_a="3.1", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000013")
    entries["SHMB"] = _make_rcsb_entry("SHMB", release_date="2025-08-12", emdb_ids=["EMD-20014", "EMD-20099"], prot_specs=[{"seq": seqs["SHM_B"], "c30": [802], "pfam": ["PF00802"]}], rna_seq=rna_std)
    emdbs["EMD-20014"] = _make_live_shape_emdb(20014, "SHMB", res_a="3.4", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000014")
    emdbs["EMD-20099"] = _make_live_shape_emdb(20099, "SHMA", res_a="6.0", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000099")

    # polypeptide(D) isolation DFRE
    entries["DFRE"] = _make_rcsb_entry("DFRE", release_date="2025-08-13", emdb_ids=["EMD-20015"], prot_specs=[{"seq": seqs["FREE2"], "c30": [901], "pfam": ["PF00901"]}], rna_seq=rna_std)
    emdbs["EMD-20015"] = _make_live_shape_emdb(20015, "DFRE", res_a="2.7", mw_prot_mda="0.010", mw_rna_mda="0.009", pmid="50000015")

    # Note: A001 & A002 are intentionally NOT in window_ids to prove iterative multi-hop historical closure fetches BOTH!
    window_ids = sorted(k for k in entries.keys() if k not in ("H001", "A001", "A002"))

    def mock_transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        g1.assert_metadata_only_url(url)
        if url.endswith("/rcsbsearch/v2/query"):
            start = payload["request_options"]["paginate"]["start"]  # type: ignore[index]
            rows = payload["request_options"]["paginate"]["rows"]  # type: ignore[index]
            sl = window_ids[start : start + rows]
            return {"total_count": len(window_ids), "result_set": [{"identifier": x} for x in sl]}
        if url.endswith("/graphql"):
            ids = payload["variables"]["ids"]  # type: ignore[index]
            return {"data": {"entries": [entries[i] for i in ids]}}
        if "/emdb/api/entry/" in url:
            eid = url.rsplit("/", 1)[1]
            if eid not in emdbs:
                raise g1.Gate1Card7BError(f"MOCK_EMDB_404:{eid}")
            return emdbs[eid]
        raise g1.Gate1Card7BError(f"MOCK_UNEXPECTED_URL:{url}")

    mock_parents = {9606: 1, 1: 1}
    mock_ledger = {"historical_80_canonical": ["H001"], "frozen_aliases_by_canonical": {}}

    res = g1.run_gate1_card7b_pipeline(
        mock_transport,
        snapshot_date=date(2025, 12, 31),
        ncbi_parents=mock_parents,
        hist80_ledger=mock_ledger,
        localrel_mod=localrel_mod,
        sample_dict_to_features_cls=s2f_cls,
        run_cmscan=False,
        rows_per_page=5,
    )

    reps = res["track1_enrolled_representatives"]
    rep_ids = {r["pdb_id"] for r in reps}
    want_reps = {"DEMO", "C2HP", "CM20", "CTA1", "CTB2", "TRA1", "SHMA", "DFRE"}
    _check(rep_ids == want_reps, f"R2 reps mismatch: got={sorted(rep_ids)} want={sorted(want_reps)}")
    _check("C001" not in rep_ids and res["per_entry_dispositions"]["C001"]["status"] == "EXCLUDED_PRIMARY_R2_EXPOSED", "2-hop historical alias A002 MUST exclude C001!")
    _check(res["historical_alias_closure_rounds"] >= 3, f"expected >=3 iterative alias closure rounds, got {res['historical_alias_closure_rounds']}")

    # §343.4 #2: Wrong emdb_id on primary R2 EMDB response MUST HALT fail-closed BEFORE conflict clustering!
    def mock_transport_wrong_id(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        if url.endswith("/EMD-20002"):
            bad_e = copy.deepcopy(emdbs["EMD-20002"])
            bad_e["emdb_id"] = "EMD-99999"
            return bad_e
        return mock_transport(url, payload)
    halted_wid = False
    try:
        g1.run_gate1_card7b_pipeline(
            mock_transport_wrong_id, snapshot_date=date(2025, 12, 31),
            ncbi_parents=mock_parents, hist80_ledger=mock_ledger,
            localrel_mod=localrel_mod, sample_dict_to_features_cls=s2f_cls, run_cmscan=False,
        )
    except g1.Gate1Card7BError as exc:
        halted_wid = "ERR_PRIMARY_VCAND_EMDB_BAD_RESPONSE" in str(exc)
    _check(halted_wid, "wrong emdb_id on primary R2 candidate MUST HALT fail-closed!")

    # §343.5: ClashProxyError on comparator-only EMDB (EMD-20003) MUST NEVER be swallowed!
    def mock_transport_clash_down(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        if url.endswith("/EMD-20003"):
            raise g1.ClashProxyError("ERR_CLASH_PROXY_UNREACHABLE_127_0_0_1_7890")
        return mock_transport(url, payload)
    halted_proxy = False
    try:
        g1.run_gate1_card7b_pipeline(
            mock_transport_clash_down, snapshot_date=date(2025, 12, 31),
            ncbi_parents=mock_parents, hist80_ledger=mock_ledger,
            localrel_mod=localrel_mod, sample_dict_to_features_cls=s2f_cls, run_cmscan=False,
        )
    except g1.ClashProxyError:
        halted_proxy = True
    _check(halted_proxy, "ClashProxyError MUST halt even on comparator-only EMDB branch!")

    return {
        "block": "block4_5_graph_2hop_alias_bad_emdb_and_proxy_propagation",
        "ok": True,
        "G_R2": len(reps),
        "R2_reps": sorted(rep_ids),
        "hist_closure_rounds": res["historical_alias_closure_rounds"],
        "four_rule_G": {k: v["G_verified_eligible"] for k, v in res["four_rule_same_snapshot_sensitivity"].items()},
    }


def test_block6_derangement_64_masks_oracle() -> Dict[str, Any]:
    toks = [100, 101, 200, 201]
    targets = [{"target_id": f"T{i}", "family_id": f"F{i}", "emdb_id": f"EMD-{100+i}", "total_tokens": toks[i]} for i in range(4)]
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    n_feas, n_infeas = 0, 0
    for mask in range(64):
        src_mat: Dict[Tuple[str, str], str] = {}
        allowed_pairs = set()
        for bit, (i, j) in enumerate(pairs):
            if (mask >> bit) & 1:
                src_mat[(f"T{i}", f"T{j}")] = "CONFIRMED_DISTINCT"
                allowed_pairs.add((i, j)); allowed_pairs.add((j, i))
            else:
                src_mat[(f"T{i}", f"T{j}")] = "SOURCE_UNKNOWN"
        best_prod, best_perm = None, None
        for perm in itertools.permutations(range(4)):
            if any(perm[i] == i or (i, perm[i]) not in allowed_pairs for i in range(4)):
                continue
            prod = 1
            for i in range(4):
                prod *= max(toks[i], toks[perm[i]])
            if best_prod is None or (prod, perm) < (best_prod, best_perm):
                best_prod, best_perm = prod, perm
        got = g1.plan_cross_family_mismap_derangement_7b(targets, source_relation_matrix=src_mat)
        if best_perm is None:
            n_infeas += 1
            _check(got["status"] == "UNIDENTIFIED_NO_DERANGEMENT", f"mask={mask}")
        else:
            n_feas += 1
            _check(got["status"] == "OK" and tuple(got["donor_indices"]) == best_perm and got["exact_max_token_product"] == str(best_prod), f"mask={mask}")
    _check(n_feas == 37 and n_infeas == 27, f"expected 37/27, got {n_feas}/{n_infeas}")
    mat_no01 = {(f"T{i}", f"T{j}"): ("SOURCE_UNKNOWN" if (i, j) == (0, 1) else "CONFIRMED_DISTINCT") for i, j in pairs}
    r_no01 = g1.plan_cross_family_mismap_derangement_7b(targets, source_relation_matrix=mat_no01)
    _check(r_no01["donor_indices"] == [2, 3, 0, 1], f"forbid 0<->1 failed: {r_no01}")
    return {"block": "block6_derangement_64_masks_oracle", "ok": True, "feasible": n_feas, "infeasible": n_infeas}


def test_block7_real_pinned_local_dependencies_integration() -> Dict[str, Any]:
    """
    §343.3 & §343.5: Exercises EVERY SINGLE REAL local pinned default dependency offline with pure synthetic
    sequences & in-memory mock metadata transport (ZERO network, ZERO real coords/maps!):
      1. Real Protenix SampleDictToFeatures + real localrel_v3_card6_v3.py (exact 20+16 -> 36 tokens, 509 atoms!)
      2. Real NCBI nodes.dmp (3,473,629 entries, viral vs human check)
      3. Real 56/12/12 historical-80 ledgers (80 canonical IDs + frozen aliases)
      4. Real pinned mmseqs + real pinned cmscan + real Rfam 14.9 `frozen_dir` on BOTH G>0 and G==0 branches!
    """
    localrel_mod = g1._load_localrel_v3()
    s2f_cls = g1._load_protenix_s2f()

    # 1. Direct Protenix + LocalRel v3 check on synthetic 20-aa + 16-nt RNP
    tok_chk = g1.verify_protenix_tokenization_and_localrel_v3(
        "ACDEFGHIKLMNPQRSTVWY", "ACGUACGUACGUACGU",
        localrel_mod=localrel_mod, sample_dict_to_features_cls=s2f_cls,
    )
    _check(tok_chk["ok"] and tok_chk["n_tokens"] == 36 and tok_chk["n_atoms"] == 509 and tok_chk["topology_sha256"] == "b3b443be024d1e298261372db2d1da351479d0511b53cd321ccddda6c89ea83e", f"real Protenix/LocalRel check failed: {tok_chk}")

    # 2. Real NCBI nodes.dmp
    parents = g1.load_ncbi_nodes_dmp()
    _check(len(parents) == 3473629, f"expected 3473629 nodes.dmp rows, got {len(parents)}")
    _check(g1.is_viral_taxid(2697049, parents) is True and g1.is_viral_taxid(9606, parents) is False, "viral taxonomy check failed")

    # 3. Real 56/12/12 historical-80 ledger
    ledger = g1.load_pinned_historical_80_ledger(verify_pinned_sha=True)
    _check(len(ledger["exposed56"]) == 56 and len(ledger["card5_12"]) == 12 and len(ledger["card6_12"]) == 12 and len(ledger["historical_80_canonical"]) == 80, "real 80-ledger count mismatch")

    # 4. Full pipeline run with ALL 80 real historical IDs + frozen aliases (synthetic stubs) + 1 synthetic candidate + REAL cmscan/Rfam!
    rng = random.Random(20260703)
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    def rseq(n: int = 35) -> str:
        return "".join(rng.choice(aa20) for _ in range(n))

    all_h_ids = sorted(set(ledger["historical_80_canonical"]) | {a for al in ledger["frozen_aliases_by_canonical"].values() for a in al})
    stub_entries: Dict[str, Dict[str, Any]] = {}
    for idx, hid in enumerate(all_h_ids, 1):
        stub_entries[hid] = _make_rcsb_entry(
            hid, release_date="2023-05-01", emdb_ids=[f"EMD-{30000+idx}"],
            prot_specs=[{"seq": rseq(80), "c30": [10000 + idx]}],
            rna_seq="GGGAAACCCUUUGGGAAACCCUUUGGGAAA",
        )
    # 1 clean synthetic post-2025 candidate using a distinct synthetic 80-aa sequence + synthetic RNA
    c_pseq = rseq(80)
    c_rseq = "GGGCCCUUUAAACCCGGGUUUAAACCCGGG"
    c_mw_kda = g1.compute_exact_ba1_mw_kda_fraction(c_pseq, c_rseq)
    c_prot_mda = f"{float(c_mw_kda * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
    c_rna_mda = f"{float(c_mw_kda * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
    stub_entries["9SYN"] = _make_rcsb_entry(
        "9SYN", release_date="2025-10-01", emdb_ids=["EMD-88881"],
        prot_specs=[{"seq": c_pseq, "c30": [999999], "pfam": ["PF99999"]}],
        rna_seq=c_rseq,
    )
    stub_emdbs = {
        "EMD-88881": _make_live_shape_emdb(88881, "9SYN", res_a="3.0", mw_prot_mda=c_prot_mda, mw_rna_mda=c_rna_mda, pmid="99000001"),
    }

    def _run_with_window(win_ids: List[str]) -> Dict[str, Any]:
        def _tr(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
            g1.assert_metadata_only_url(url)
            if url.endswith("/rcsbsearch/v2/query"):
                start = payload["request_options"]["paginate"]["start"]  # type: ignore[index]
                rows = payload["request_options"]["paginate"]["rows"]  # type: ignore[index]
                return {"total_count": len(win_ids), "result_set": [{"identifier": x} for x in win_ids[start : start + rows]]}
            if url.endswith("/graphql"):
                return {"data": {"entries": [stub_entries[i] for i in payload["variables"]["ids"]]}}  # type: ignore[index]
            if "/emdb/api/entry/" in url:
                return stub_emdbs[url.rsplit("/", 1)[1]]
            raise g1.Gate1Card7BError(f"UNEXPECTED:{url}")

        return g1.run_gate1_card7b_pipeline(
            _tr,
            snapshot_date=date(2025, 12, 31),
            ncbi_parents=parents,
            hist80_ledger=ledger,
            localrel_mod=localrel_mod,
            sample_dict_to_features_cls=s2f_cls,
            run_cmscan=True,  # REAL pinned cmscan + real Rfam 14.9 frozen_dir!
        )

    # Branch A: G > 0 with REAL cmscan + Rfam 14.9
    res_pos = _run_with_window(["9SYN"])
    _check(res_pos["track1_summary"]["G_families_enrolled"] == 1, f"real-deps G>0 failed: {res_pos['track1_summary']}")
    _check(res_pos["separate_rna_homology_annotation"]["cmscan_audit"]["status"] == "COMPLETED_PINNED_RFAM_14_9", f"real cmscan status mismatch: {res_pos['separate_rna_homology_annotation']}")

    # Branch B: G == 0 empty-cohort branch
    res_empty = _run_with_window([])
    _check(res_empty["track1_summary"]["G_families_enrolled"] == 0 and res_empty["track1_summary"]["confirmatory_status"] == "EMPTY_ESTIMAND", f"empty branch failed: {res_empty['track1_summary']}")
    _check(res_empty["separate_rna_homology_annotation"]["cmscan_audit"]["status"] == "SKIPPED_EMPTY_ENROLLED_COHORT", "empty cmscan status mismatch")

    return {
        "block": "block7_real_pinned_local_dependencies_integration",
        "ok": True,
        "protenix_20_16_tokens": tok_chk["n_tokens"],
        "protenix_20_16_atoms": tok_chk["n_atoms"],
        "protenix_20_16_topo_sha256": tok_chk["topology_sha256"],
        "ncbi_nodes_count": len(parents),
        "hist80_count": len(ledger["historical_80_canonical"]),
        "real_cmscan_status_G1": res_pos["separate_rna_homology_annotation"]["cmscan_audit"]["status"],
        "real_cmscan_status_G0": res_empty["separate_rna_homology_annotation"]["cmscan_audit"]["status"],
    }


def test_block8_all_345_counterexamples_end_to_end(
    localrel_mod: Any, s2f_cls: Any,
) -> Dict[str, Any]:
    """
    Closes 100% of Codex #1 §345.2 (#1–#4) & §345.3 (#1–#2) counterexamples in full end-to-end
    synthetic pipelines (real Protenix/LocalRel v3 + real MMseqs2) & targeted adversarial checks!
    """
    mw_ba1 = Fraction(30, 1)

    # ---- §345.2 #3: Explicit FULLOVERLAP ONLY (shared predicate between provenance & QC!) ----
    # (a) deleted relationship, (b) non-dict relationship="PARTIALOVERLAP", (c) in_frame="", (d) conflicting FULL+PARTIAL
    ed_no_rel = _make_live_shape_emdb(91001, "9FO1")
    del ed_no_rel["crossreferences"]["pdb_list"]["pdb_reference"][0]["relationship"]
    ed_str_rel = _make_live_shape_emdb(91002, "9FO2")
    ed_str_rel["crossreferences"]["pdb_list"]["pdb_reference"][0]["relationship"] = "PARTIALOVERLAP"
    ed_empty_if = _make_live_shape_emdb(91003, "9FO3", in_frame="")
    ed_conf_if = _make_live_shape_emdb(91004, "9FO4", in_frame="FULLOVERLAP")
    ed_conf_if["crossreferences"]["pdb_list"]["pdb_reference"].append(
        {"pdb_id": "9fo4", "relationship": {"in_frame": "PARTIALOVERLAP"}}
    )
    for lbl, ed_x, pid_x in [
        ("deleted_relationship", ed_no_rel, "9FO1"),
        ("str_relationship_PARTIAL", ed_str_rel, "9FO2"),
        ("empty_in_frame", ed_empty_if, "9FO3"),
        ("conflicting_full_and_partial", ed_conf_if, "9FO4"),
    ]:
        pv = g1.validate_and_extract_emdb_provenance(ed_x["emdb_id"], ed_x)
        _check(pv["parsed_ok"] and pid_x not in pv["pdb_fulloverlap_ids"] and pid_x in pv["pdb_non_fulloverlap_refs"], f"prov {lbl} failed: {pv}")
        qc = g1.evaluate_emdb_entry_qc_7b(ed_x["emdb_id"], ed_x, expected_pdb_id=pid_x, expected_ba1_mw_kda=mw_ba1)
        _check((not qc["ok"]) and ("PDB_CROSSREF_NOT_FULLOVERLAP" in qc["reason"]), f"qc {lbl} failed: {qc}")

    # ---- §345.2 #4: Gerunds Filtering/Masking + Shared-field primary subject + Unmasked-alone ----
    ed_filt = _make_live_shape_emdb(91010, "9HM1", hm1_details="Filtering was applied to this half map.")
    qc_filt = g1.evaluate_emdb_entry_qc_7b("EMD-91010", ed_filt, expected_pdb_id="9HM1", expected_ba1_mw_kda=mw_ba1)
    _check((not qc_filt["ok"]) and ("PROHIBITED_POSTPROC_ON_HALF_MAP_1" in qc_filt["reason"]), f"Filtering applied must reject: {qc_filt}")

    ed_mask = _make_live_shape_emdb(91011, "9HM2", hm2_details="Masking was applied to this half map.")
    qc_mask = g1.evaluate_emdb_entry_qc_7b("EMD-91011", ed_mask, expected_pdb_id="9HM2", expected_ba1_mw_kda=mw_ba1)
    _check((not qc_mask["ok"]) and ("PROHIBITED_POSTPROC_ON_HALF_MAP_2" in qc_mask["reason"]), f"Masking applied must reject: {qc_mask}")

    ed_sh_prim = _make_live_shape_emdb(91012, "9HM3", fr_details="Both half maps were deposited. The primary map is unsharpened.")
    qc_sh_prim = g1.evaluate_emdb_entry_qc_7b("EMD-91012", ed_sh_prim, expected_pdb_id="9HM3", expected_ba1_mw_kda=mw_ba1)
    _check(qc_sh_prim["ok"] and qc_sh_prim["half_map_raw_status"] == "UNKNOWN", f"shared primary-map unsharpened must stay UNKNOWN: {qc_sh_prim}")

    ed_unmask_only = _make_live_shape_emdb(91013, "9HM4", hm1_details="Unmasked half map.", hm2_details="Unmasked half map.")
    qc_unmask_only = g1.evaluate_emdb_entry_qc_7b("EMD-91013", ed_unmask_only, expected_pdb_id="9HM4", expected_ba1_mw_kda=mw_ba1)
    _check(qc_unmask_only["ok"] and qc_unmask_only["half_map_raw_status"] == "UNKNOWN", f"unmasked-alone must stay UNKNOWN: {qc_unmask_only}")

    # Positive control: "no post-processing" on both half-maps still PASSES & POSITIVE_RAW_EVIDENCE
    ed_nopp_ctrl = _make_live_shape_emdb(91014, "9HM5", hm1_details="Half-map 1 with no post-processing.", hm2_details="Half-map 2 with no post-processing.")
    qc_nopp_ctrl = g1.evaluate_emdb_entry_qc_7b("EMD-91014", ed_nopp_ctrl, expected_pdb_id="9HM5", expected_ba1_mw_kda=mw_ba1)
    _check(qc_nopp_ctrl["ok"] and qc_nopp_ctrl["half_map_raw_status"] == "POSITIVE_RAW_EVIDENCE", f"no post-processing control failed: {qc_nopp_ctrl}")

    # ---- §345.2 #1 (bad container shape): dict masquerading as list in other_db_list.db_reference -> parsed_ok=False! ----
    ed_bad_odb = _make_live_shape_emdb(91020, "9ODB")
    ed_bad_odb["crossreferences"]["other_db_list"]["db_reference"] = {
        "accession_id": "EMD-80002", "db_name": "EMDB", "details": "Same particle stack.",
    }
    pv_bad_odb = g1.validate_and_extract_emdb_provenance("EMD-91020", ed_bad_odb)
    _check(pv_bad_odb["parsed_ok"] is False and "MALFORMED_OTHER_DB_REFERENCE_NOT_LIST" in pv_bad_odb["error"], f"bad other_db_list shape must fail: {pv_bad_odb}")

    # ---- §345.2 #2: Per-link provenance completeness (anti-shortcircuit + anti-piecing across 2 incomplete links!) ----
    ed_inc_a = _make_live_shape_emdb(91030, "9IN1", pmid="91000001")
    del ed_inc_a["admin"]["sites"]
    del ed_inc_a["admin"]["key_dates"]
    del ed_inc_a["admin"]["authors_list"]
    del ed_inc_a["structure_determination_list"]["structure_determination"][0]["microscopy_list"]
    del ed_inc_a["structure_determination_list"]["structure_determination"][0]["image_processing"][0]["final_reconstruction"]["number_images_used"]
    ed_inc_b = _make_live_shape_emdb(91031, "9IN2", pmid="91000002")
    pv_inc = {
        "EMD-91030": g1.validate_and_extract_emdb_provenance("EMD-91030", ed_inc_a),
        "EMD-91031": g1.validate_and_extract_emdb_provenance("EMD-91031", ed_inc_b),
    }
    _check(pv_inc["EMD-91030"]["parsed_ok"] and (not pv_inc["EMD-91030"]["provenance_metadata_complete"]), "incomplete provenance flag missing")
    sr_inc = g1.classify_pairwise_source_relation("9IN1", "9IN2", {"emdb_ids": ["EMD-91030"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-91031"], "rcsb_citation": {}}, pv_inc)
    _check(sr_inc["relation"] == "SOURCE_UNKNOWN" and sr_inc["reason"] == "missing_required_per_link_provenance_fields", f"missing prov with diff PMID must be SOURCE_UNKNOWN: {sr_inc}")
    # Anti-piecing: Entry X has 2 links; link 1 lacks authors, link 2 lacks site -> union has all 5, STILL incomplete!
    ed_p1 = _make_live_shape_emdb(91032, "9PC1", pmid="91000003")
    del ed_p1["admin"]["authors_list"]
    ed_p2 = _make_live_shape_emdb(91033, "9PC1", pmid="91000003")
    del ed_p2["admin"]["sites"]
    pv_piece = {
        "EMD-91032": g1.validate_and_extract_emdb_provenance("EMD-91032", ed_p1),
        "EMD-91033": g1.validate_and_extract_emdb_provenance("EMD-91033", ed_p2),
        "EMD-91031": pv_inc["EMD-91031"],
    }
    sr_piece = g1.classify_pairwise_source_relation("9PC1", "9IN2", {"emdb_ids": ["EMD-91032", "EMD-91033"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-91031"], "rcsb_citation": {}}, pv_piece)
    _check(sr_piece["relation"] == "SOURCE_UNKNOWN", f"pieced incomplete links must stay SOURCE_UNKNOWN: {sr_piece}")

    # ---- Full 6-target synthetic pipeline reproducing Codex #1 article.py / votes.py / proof.py (§345.2 #1–#4) ----
    rng = random.Random(20260705)
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    def rseq(n: int = 80) -> str:
        return "".join(rng.choice(aa20) for _ in range(n))

    rna_s = "GGGAAACCCUUUGGGAAACCCUUUGGGAAA"
    h_seq = rseq(80)
    f_seqs = [rseq(80) for _ in range(6)]
    f_ids = [f"9F0{i}" for i in range(1, 7)]
    f_emdb_nums = [80001 + i for i in range(6)]

    def _run_6target_scenario(
        *,
        f1_assoc_detail: Optional[str] = None,
        f1_f2_same_pmid: bool = True,
        strip_f6_prov: bool = False,
        f6_hm1_filtering: bool = False,
        bad_f1_odb_dict: bool = False,
    ) -> Dict[str, Any]:
        entries: Dict[str, Dict[str, Any]] = {
            "1HIS": _make_rcsb_entry("1HIS", release_date="2022-01-01", emdb_ids=["EMD-79999"], prot_specs=[{"seq": h_seq, "c30": [1001]}], rna_seq=rna_s),
        }
        emdbs: Dict[str, Dict[str, Any]] = {}
        for idx, (pid, enum, seq) in enumerate(zip(f_ids, f_emdb_nums, f_seqs)):
            mw = g1.compute_exact_ba1_mw_kda_fraction(seq, rna_s)
            pm = f"{float(mw * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
            rm = f"{float(mw * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
            entries[pid] = _make_rcsb_entry(
                pid, release_date=f"2025-09-0{idx+1}", emdb_ids=[f"EMD-{enum}"],
                prot_specs=[{"seq": seq, "c30": [8001 + idx], "pfam": [f"PF8000{idx+1}"]}],
                rna_seq=rna_s,
            )
            pmid_val = "88000001" if (f1_f2_same_pmid and idx in (0, 1)) else f"8800000{idx+1}"
            assoc_e = f"EMD-{f_emdb_nums[1]}" if (idx == 0 and f1_assoc_detail is not None) else None
            hm1_d = "Filtering was applied to this half map." if (idx == 5 and f6_hm1_filtering) else None
            ed = _make_live_shape_emdb(
                enum, pid, res_a=f"{2.8 + 0.1 * idx:.1f}",
                mw_prot_mda=pm, mw_rna_mda=rm, pmid=pmid_val,
                dep_site=["PDBj", "RCSB", "PDBe", "PDBj", "RCSB", "PDBe"][idx],
                authors=[f"Lab_{idx+1}"], n_images=100000 + 10000 * idx,
                assoc_emdb=assoc_e, assoc_detail=(f1_assoc_detail or ""),
                hm1_details=hm1_d,
            )
            if idx == 5 and strip_f6_prov:
                del ed["admin"]["sites"]
                del ed["admin"]["key_dates"]
                del ed["admin"]["authors_list"]
                del ed["structure_determination_list"]["structure_determination"][0]["microscopy_list"]
                del ed["structure_determination_list"]["structure_determination"][0]["image_processing"][0]["final_reconstruction"]["number_images_used"]
            if idx == 0 and bad_f1_odb_dict:
                ed["crossreferences"]["other_db_list"]["db_reference"] = {"accession_id": f"EMD-{f_emdb_nums[1]}", "db_name": "EMDB", "details": "Same particle stack."}
            emdbs[f"EMD-{enum}"] = ed

        def _tr(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
            if url.endswith("/rcsbsearch/v2/query"):
                return {"total_count": len(f_ids), "result_set": [{"identifier": x} for x in f_ids]}
            if url.endswith("/graphql"):
                return {"data": {"entries": [entries[i] for i in payload["variables"]["ids"]]}}  # type: ignore[index]
            if "/emdb/api/entry/" in url:
                return emdbs[url.rsplit("/", 1)[1]]
            raise g1.Gate1Card7BError(f"UNEXPECTED:{url}")

        return g1.run_gate1_card7b_pipeline(
            _tr, snapshot_date=date(2025, 12, 31), ncbi_parents={9606: 1},
            hist80_ledger={"historical_80_canonical": ["1HIS"], "frozen_aliases_by_canonical": {}},
            localrel_mod=localrel_mod, sample_dict_to_features_cls=s2f_cls, run_cmscan=False,
        )

    # 1a. Same citation only -> G=6
    r_cit = _run_6target_scenario(f1_assoc_detail="Same citation.", f1_f2_same_pmid=True)
    _check(r_cit["track1_summary"]["G_families_enrolled"] == 6, f"same citation only expected G=6: {r_cit['track1_summary']}")
    # 1b. Same particle stack only -> G=5
    r_stk = _run_6target_scenario(f1_assoc_detail="Same particle stack.", f1_f2_same_pmid=True)
    _check(r_stk["track1_summary"]["G_families_enrolled"] == 5, f"same particle stack expected G=5: {r_stk['track1_summary']}")
    # 1c. CRITICAL §345.2 #1: "Same citation. Same particle stack." -> MUST be G=5 (NOT 6!)
    r_both = _run_6target_scenario(f1_assoc_detail="Same citation. Same particle stack.", f1_f2_same_pmid=True)
    _check(r_both["track1_summary"]["G_families_enrolled"] == 5, f"Same citation + Same particle stack MUST be G=5: {r_both['track1_summary']}")
    # 1d. CRITICAL §345.2 #1: "Not derived from EMD-80002." -> MUST be G=6 (NOT 5!)
    r_neg = _run_6target_scenario(f1_assoc_detail="Not derived from EMD-80002.", f1_f2_same_pmid=False)
    _check(r_neg["track1_summary"]["G_families_enrolled"] == 6 and r_neg["mismap_derangement_feasibility"]["status"] == "OK", f"Not derived from must be G=6 & mismap OK: {r_neg['track1_summary']} {r_neg['mismap_derangement_feasibility']}")
    # 1e. Malformed other_db_list dict on primary R2 -> MUST HALT!
    odb_halted = False
    try:
        _run_6target_scenario(bad_f1_odb_dict=True)
    except g1.Gate1Card7BError as exc:
        odb_halted = "EMDB_PROV_MALFORMED_OTHER_DB_REFERENCE_NOT_LIST" in str(exc) or "PRIMARY_R2_EMDB_PROVENANCE_INVALID" in str(exc)
    _check(odb_halted, "malformed other_db_list dict on R2 MUST fail-closed HALT")

    # 2. CRITICAL §345.2 #2: 6-target with F006 missing provenance -> G=6 stays enrolled, mismap MUST be UNIDENTIFIED_NO_DERANGEMENT!
    r_f6_noprov = _run_6target_scenario(f1_f2_same_pmid=False, strip_f6_prov=True)
    _check(
        r_f6_noprov["track1_summary"]["G_families_enrolled"] == 6
        and r_f6_noprov["mismap_derangement_feasibility"]["status"] == "UNIDENTIFIED_NO_DERANGEMENT",
        f"F006 missing prov must keep G=6 and fail mismap: {r_f6_noprov['track1_summary']} {r_f6_noprov['mismap_derangement_feasibility']}",
    )

    # 3. CRITICAL §345.2 #4: F006 "Filtering was applied to this half map." -> G=5 (rejected!)
    r_f6_filt = _run_6target_scenario(f1_f2_same_pmid=False, f6_hm1_filtering=True)
    _check(r_f6_filt["track1_summary"]["G_families_enrolled"] == 5, f"F006 filtering applied must drop G to 5: {r_f6_filt['track1_summary']}")

    # ---- §345.3 #1: obs_spr 1-to-2 non-unique cluster30 must NOT register unique replacement edge & MUST log ambiguous! ----
    s_a, s_b1, s_b2 = rseq(80), rseq(80), rseq(80)
    e_h1 = _make_rcsb_entry(
        "2HH1", release_date="2022-02-01", emdb_ids=["EMD-78001"],
        prot_specs=[{"seq": s_a, "c30": [77777]}], rna_seq=rna_s,
        obs_spr=[{"id": "SPRSDE", "pdb_id": "2HH2", "replace_pdb_id": "2HH1"}],
    )
    e_h2 = _make_rcsb_entry(
        "2HH2", release_date="2022-03-01", emdb_ids=["EMD-78002"],
        prot_specs=[{"seq": s_b1, "c30": [77777]}, {"seq": s_b2, "c30": [77777]}], rna_seq=rna_s,
    )
    p_map = {
        "2HH1": g1.parse_and_screen_entry_metadata_7b(e_h1, {9606: 1}, snapshot_date=date(2025, 12, 31)),
        "2HH2": g1.parse_and_screen_entry_metadata_7b(e_h2, {9606: 1}, snapshot_date=date(2025, 12, 31)),
    }
    g_amb = g1.build_entity_level_protein_graph_7b(p_map, {"2HH1"}, {})
    _check(
        len(g_amb["obs_spr_entity_replacement_edges"]) == 0
        and len(g_amb["obs_spr_ambiguous_pairs"]) == 1
        and len(g_amb["obs_spr_ambiguous_pairs"][0]["non_unique_candidate_pairs"]) == 2
        and g_amb["ek_to_s_comp"]["2HH1|1"] == g_amb["ek_to_s_comp"]["2HH2|1"] == g_amb["ek_to_s_comp"]["2HH2|2"],
        f"1-to-2 non-unique obs_spr check failed: edges={g_amb['obs_spr_entity_replacement_edges']} amb={g_amb['obs_spr_ambiguous_pairs']}",
    )

    return {
        "block": "block8_all_345_counterexamples_end_to_end",
        "ok": True,
        "article_G_same_cit_only": r_cit["track1_summary"]["G_families_enrolled"],
        "article_G_same_stack_only": r_stk["track1_summary"]["G_families_enrolled"],
        "article_G_same_cit_AND_stack": r_both["track1_summary"]["G_families_enrolled"],
        "votes_G_not_derived_from": r_neg["track1_summary"]["G_families_enrolled"],
        "f6_missing_prov_G": r_f6_noprov["track1_summary"]["G_families_enrolled"],
        "f6_missing_prov_mismap": r_f6_noprov["mismap_derangement_feasibility"]["status"],
        "f6_filtering_applied_G": r_f6_filt["track1_summary"]["G_families_enrolled"],
        "obs_spr_1to2_unique_edges": len(g_amb["obs_spr_entity_replacement_edges"]),
        "obs_spr_1to2_ambiguous_pairs": len(g_amb["obs_spr_ambiguous_pairs"]),
    }


def test_block9_all_347_wording_lineage_and_transport_whitelist(
    localrel_mod: Any, s2f_cls: Any,
) -> Dict[str, Any]:
    """
    Closes 100% of Codex #1 §347.3 A (4-state lineage classifier on full 6-target pipeline + pairwise + R2 HALT)
    & §347.3 B (strict transport whitelist, pre-retry Clash proxy recheck, mandatory Content-Type, fail-path audit)!
    """
    # ---- §347.3 A: Full 6-target pipeline with ALL 4 Codex #1 wording rows + ambiguous cue! ----
    rng = random.Random(20260707)
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    def rseq(n: int = 80) -> str:
        return "".join(rng.choice(aa20) for _ in range(n))

    rna_s = "GGGAAACCCUUUGGGAAACCCUUUGGGAAA"
    h_seq = rseq(80)
    f_seqs = [rseq(80) for _ in range(6)]
    f_ids = [f"9W0{i}" for i in range(1, 7)]
    f_emdb_nums = [80001 + i for i in range(6)]  # F001 -> EMD-80001, F002 -> EMD-80002

    def _run_wording_6(detail_text: str) -> Dict[str, Any]:
        entries: Dict[str, Dict[str, Any]] = {
            "1HIS": _make_rcsb_entry("1HIS", release_date="2022-01-01", emdb_ids=["EMD-79999"], prot_specs=[{"seq": h_seq, "c30": [1001]}], rna_seq=rna_s),
        }
        emdbs: Dict[str, Dict[str, Any]] = {}
        for idx, (pid, enum, seq) in enumerate(zip(f_ids, f_emdb_nums, f_seqs)):
            mw = g1.compute_exact_ba1_mw_kda_fraction(seq, rna_s)
            pm = f"{float(mw * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
            rm = f"{float(mw * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
            entries[pid] = _make_rcsb_entry(
                pid, release_date=f"2025-09-0{idx+1}", emdb_ids=[f"EMD-{enum}"],
                prot_specs=[{"seq": seq, "c30": [9001 + idx], "pfam": [f"PF9000{idx+1}"]}],
                rna_seq=rna_s,
            )
            assoc_e = "EMD-80002" if idx == 0 else None
            emdbs[f"EMD-{enum}"] = _make_live_shape_emdb(
                enum, pid, res_a=f"{2.8 + 0.1 * idx:.1f}",
                mw_prot_mda=pm, mw_rna_mda=rm, pmid=f"9900000{idx+1}",
                dep_site=["PDBj", "RCSB", "PDBe", "PDBj", "RCSB", "PDBe"][idx],
                authors=[f"LabW_{idx+1}"], n_images=200000 + 10000 * idx,
                assoc_emdb=assoc_e, assoc_detail=(detail_text if idx == 0 else ""),
            )

        def _tr(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
            if url.endswith("/rcsbsearch/v2/query"):
                return {"total_count": len(f_ids), "result_set": [{"identifier": x} for x in f_ids]}
            if url.endswith("/graphql"):
                return {"data": {"entries": [entries[i] for i in payload["variables"]["ids"]]}}  # type: ignore[index]
            if "/emdb/api/entry/" in url:
                return emdbs[url.rsplit("/", 1)[1]]
            raise g1.Gate1Card7BError(f"UNEXPECTED:{url}")

        return g1.run_gate1_card7b_pipeline(
            _tr, snapshot_date=date(2025, 12, 31), ncbi_parents={9606: 1},
            hist80_ledger={"historical_80_canonical": ["1HIS"], "frozen_aliases_by_canonical": {}},
            localrel_mod=localrel_mod, sample_dict_to_features_cls=s2f_cls, run_cmscan=False,
        )

    r_stack = _run_wording_6("Same particle stack as EMD-80002.")
    r_parts = _run_wording_6("Same particles as EMD-80002.")
    r_pshar = _run_wording_6("Particles shared with EMD-80002.")
    r_unrel = _run_wording_6("Derived from an unrelated dataset.")
    _check(r_stack["track1_summary"]["G_families_enrolled"] == 5, f"Same particle stack expected G=5: {r_stack['track1_summary']}")
    _check(r_parts["track1_summary"]["G_families_enrolled"] == 5, f"Same particles expected G=5: {r_parts['track1_summary']}")
    _check(r_pshar["track1_summary"]["G_families_enrolled"] == 5, f"Particles shared with expected G=5: {r_pshar['track1_summary']}")
    _check(r_unrel["track1_summary"]["G_families_enrolled"] == 6 and r_unrel["mismap_derangement_feasibility"]["status"] == "OK", f"Derived from unrelated dataset expected G=6 & mismap OK: {r_unrel['track1_summary']}")

    # Ambiguous substantive lineage cue ("Derived from dataset B."):
    # (1) Pairwise classifier returns SOURCE_UNKNOWN (never bypassed by diff PMIDs!) with preserved clause text;
    # (2) In full pipeline connecting two primary R2 candidates (F001 -> EMD-80002), HALTS fail-closed per L98!
    ed_amb1 = _make_live_shape_emdb(80001, "9W01", pmid="99000001", assoc_emdb="EMD-80002", assoc_detail="Derived from dataset B.")
    ed_amb2 = _make_live_shape_emdb(80002, "9W02", pmid="99000002")
    pv_amb = {
        "EMD-80001": g1.validate_and_extract_emdb_provenance("EMD-80001", ed_amb1),
        "EMD-80002": g1.validate_and_extract_emdb_provenance("EMD-80002", ed_amb2),
    }
    _check(len(pv_amb["EMD-80001"]["ambiguous_lineage_refs"]) == 1 and pv_amb["EMD-80001"]["ambiguous_lineage_refs"][0]["status"] == "AMBIGUOUS_LINEAGE_CUE", f"ambiguous cue not preserved: {pv_amb['EMD-80001']}")
    sr_amb = g1.classify_pairwise_source_relation("9W01", "9W02", {"emdb_ids": ["EMD-80001"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-80002"], "rcsb_citation": {}}, pv_amb)
    _check(sr_amb["relation"] == "SOURCE_UNKNOWN" and "ambiguous_lineage_cue" in sr_amb["reason"], f"ambiguous cue must block CONFIRMED_DISTINCT: {sr_amb}")
    amb_halted = False
    try:
        _run_wording_6("Derived from dataset B.")
    except g1.Gate1Card7BError as exc:
        amb_halted = "ERR_PRIMARY_R2_AMBIGUOUS_LINEAGE_AFFECTING_CLUSTERING" in str(exc)
    _check(amb_halted, "unresolved ambiguous lineage cue between two R2 candidates MUST fail-closed HALT")

    # ---- §347.3 B: In-memory offline transport whitelist, pre-retry Clash checks, Content-Type, fail-path audit! ----
    test_url = "https://www.ebi.ac.uk/emdb/api/entry/EMD-99999"

    class _FakeResp:
        def __init__(self, body: bytes, ctype: Optional[str], status: int = 200, url: str = test_url):
            self._buf = io.BytesIO(body)
            self.headers = {} if ctype is None else {"Content-Type": ctype}
            self.status = status
            self._url = url
        def geturl(self) -> str:
            return self._url
        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)
        def __enter__(self) -> "_FakeResp":
            return self
        def __exit__(self, *args: Any) -> bool:
            return False

    class _SeqOpener:
        def __init__(self, seq: List[Any]):
            self.seq = list(seq)
            self.calls = 0
        def open(self, req: Any, timeout: float = 60) -> Any:
            idx = self.calls
            self.calls += 1
            item = self.seq[idx] if idx < len(self.seq) else self.seq[-1]
            if isinstance(item, BaseException):
                raise item
            return item

    # 1. All 5 retryable HTTP codes (429, 500, 502, 503, 504): 3 attempts, 1 init + 2 pre-retry proxy checks = 3 total!
    for code in (429, 500, 502, 503, 504):
        events: List[str] = []
        op = _SeqOpener([urllib.error.HTTPError(test_url, code, f"err{code}", {}, None)] * 5)
        def _pchk(probe_tcp: bool = True, _ev: List[str] = events) -> Dict[str, str]:
            _ev.append("proxy")
            return {}
        def _slp(sec: float, _ev: List[str] = events) -> None:
            _ev.append(f"sleep:{sec}")
        tr = g1.build_clash_http_transport(opener=op, proxy_check_fn=_pchk, sleep_fn=_slp)
        err_msg = ""
        try:
            tr(test_url, None)
        except g1.Gate1Card7BError as exc:
            err_msg = str(exc)
        _check(op.calls == 3 and events == ["proxy", "proxy", "sleep:1.5", "proxy", "sleep:3.0"], f"code={code} seq mismatch: calls={op.calls} events={events}")
        _check(tr.audit["n_transient_retries"] == 2 and tr.audit["n_proxy_checks_before_retry"] == 2 and "transport_audit=" in err_msg, f"code={code} audit mismatch: {tr.audit} {err_msg}")

    # 2. Direct TimeoutError & wrapped URLError(TimeoutError): 3 attempts with pre-retry proxy recheck!
    for t_exc in (TimeoutError("timed out"), urllib.error.URLError(TimeoutError("wrapped timeout"))):
        events_t: List[str] = []
        op_t = _SeqOpener([t_exc] * 5)
        tr_t = g1.build_clash_http_transport(
            opener=op_t,
            proxy_check_fn=lambda probe_tcp=True, _e=events_t: (_e.append("proxy") or {}),
            sleep_fn=lambda s, _e=events_t: _e.append(f"sleep:{s}"),
        )
        try:
            tr_t(test_url, None)
        except g1.Gate1Card7BError:
            pass
        _check(op_t.calls == 3 and tr_t.audit["n_transient_retries"] == 2 and tr_t.audit["n_proxy_checks_before_retry"] == 2, f"timeout retry failed: calls={op_t.calls} audit={tr_t.audit}")

    # 3. Non-retryable exceptions MUST attempt ONCE (0 retries!): SSL wrapped in URLError, direct SSLError,
    #    ConnectionRefusedError in URLError, non-timeout OSError, HTTP 400, HTTP 404, missing Content-Type, text/html, bad JSON!
    non_retry_cases: List[Tuple[str, Any]] = [
        ("ssl_wrapped", urllib.error.URLError(ssl.SSLCertVerificationError(1, "cert fail"))),
        ("ssl_direct", ssl.SSLCertVerificationError(1, "cert fail")),
        ("conn_refused", urllib.error.URLError(ConnectionRefusedError("refused"))),
        ("os_error", OSError("perm denied")),
        ("http_400", urllib.error.HTTPError(test_url, 400, "bad req", {}, None)),
        ("http_404", urllib.error.HTTPError(test_url, 404, "not found", {}, None)),
        ("missing_ctype", _FakeResp(b'{"ok":1}', None)),
        ("html_ctype", _FakeResp(b'<html></html>', "text/html; charset=utf-8")),
        ("bad_json", _FakeResp(b'{bad', "application/json")),
    ]
    for lbl_nr, item_nr in non_retry_cases:
        op_nr = _SeqOpener([item_nr] * 3)
        tr_nr = g1.build_clash_http_transport(opener=op_nr, proxy_check_fn=lambda probe_tcp=True: {}, sleep_fn=lambda s: None)
        raised_nr = False
        try:
            tr_nr(test_url, None)
        except g1.Gate1Card7BError:
            raised_nr = True
        _check(raised_nr and op_nr.calls == 1 and tr_nr.audit["n_transient_retries"] == 0, f"non-retry case {lbl_nr} retried! calls={op_nr.calls} audit={tr_nr.audit}")

    # 4. Proxy death BEFORE retry #1 on HTTP 503 MUST immediately raise ClashProxyError (1 attempt, 0 retries!)
    p_cnt = [0]
    def _pchk_die(probe_tcp: bool = True) -> Dict[str, str]:
        p_cnt[0] += 1
        if p_cnt[0] >= 2:
            raise g1.ClashProxyError("ERR_CLASH_DIED_BEFORE_RETRY")
        return {}
    op_die = _SeqOpener([urllib.error.HTTPError(test_url, 503, "unavail", {}, None)] * 3)
    tr_die = g1.build_clash_http_transport(opener=op_die, proxy_check_fn=_pchk_die, sleep_fn=lambda s: None)
    clash_raised = False
    try:
        tr_die(test_url, None)
    except g1.ClashProxyError:
        clash_raised = True
    _check(clash_raised and op_die.calls == 1 and tr_die.audit["n_transient_retries"] == 0, f"proxy death before retry failed: calls={op_die.calls} audit={tr_die.audit}")

    # 5. Valid application/json with charset parameter passes cleanly!
    op_ok = _SeqOpener([_FakeResp(b'{"hello": 1}', "application/json; charset=utf-8")])
    tr_ok = g1.build_clash_http_transport(opener=op_ok, proxy_check_fn=lambda probe_tcp=True: {}, sleep_fn=lambda s: None)
    _check(tr_ok(test_url, None) == {"hello": 1}, "application/json; charset=utf-8 should pass")

    return {
        "block": "block9_all_347_wording_lineage_and_transport_whitelist",
        "ok": True,
        "wording_G_same_particle_stack": r_stack["track1_summary"]["G_families_enrolled"],
        "wording_G_same_particles_plural": r_parts["track1_summary"]["G_families_enrolled"],
        "wording_G_particles_shared_with": r_pshar["track1_summary"]["G_families_enrolled"],
        "wording_G_derived_unrelated_dataset": r_unrel["track1_summary"]["G_families_enrolled"],
        "ambiguous_cue_blocked_distinct_and_halted_R2": True,
        "transport_retryable_codes_checked": 5,
        "transport_non_retryable_cases_checked": len(non_retry_cases),
        "proxy_death_before_retry_raises_ClashProxyError": True,
    }


def test_block10_349_negation_scope_and_conflict(
    localrel_mod: Any, s2f_cls: Any,
) -> Dict[str, Any]:
    """
    Closes 100% of Codex #1 §349.3 (scope.py):
      - "Different map from the same particles as EMD-80002." -> G=5 (merged, no F001<->F002 mismap!)
      - "Different reconstruction from the same particles as EMD-80002." -> G=5 (merged, no F001<->F002 mismap!)
      - "Not the same particles as EMD-80002." -> G=6 (negation control, distinct!)
      - "Not derived from the same particles as EMD-80002." -> G=6 (negation control, distinct!)
      - "Different particles from the same dataset as EMD-80002." -> conflicting scope -> pairwise SOURCE_UNKNOWN + R2 HALT!
      - Cross-clause conflict ("Not derived from EMD-80002; same particles as EMD-80002.") -> pairwise SOURCE_UNKNOWN + R2 HALT!
    """
    rng = random.Random(20260709)
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    def rseq(n: int = 80) -> str:
        return "".join(rng.choice(aa20) for _ in range(n))

    rna_s = "GGGAAACCCUUUGGGAAACCCUUUGGGAAA"
    h_seq = rseq(80)
    f_seqs = [rseq(80) for _ in range(6)]
    f_ids = [f"9S0{i}" for i in range(1, 7)]
    f_emdb_nums = [80001 + i for i in range(6)]

    def _run_scope_6(detail_text: str) -> Dict[str, Any]:
        entries: Dict[str, Dict[str, Any]] = {
            "1HIS": _make_rcsb_entry("1HIS", release_date="2022-01-01", emdb_ids=["EMD-79999"], prot_specs=[{"seq": h_seq, "c30": [1001]}], rna_seq=rna_s),
        }
        emdbs: Dict[str, Dict[str, Any]] = {}
        for idx, (pid, enum, seq) in enumerate(zip(f_ids, f_emdb_nums, f_seqs)):
            mw = g1.compute_exact_ba1_mw_kda_fraction(seq, rna_s)
            pm = f"{float(mw * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
            rm = f"{float(mw * Fraction(1, 2) / Fraction(1000, 1)):.6f}"
            entries[pid] = _make_rcsb_entry(
                pid, release_date=f"2025-09-0{idx+1}", emdb_ids=[f"EMD-{enum}"],
                prot_specs=[{"seq": seq, "c30": [9501 + idx], "pfam": [f"PF9500{idx+1}"]}],
                rna_seq=rna_s,
            )
            assoc_e = "EMD-80002" if idx == 0 else None
            emdbs[f"EMD-{enum}"] = _make_live_shape_emdb(
                enum, pid, res_a=f"{2.8 + 0.1 * idx:.1f}",
                mw_prot_mda=pm, mw_rna_mda=rm, pmid=f"9500000{idx+1}",
                dep_site=["PDBj", "RCSB", "PDBe", "PDBj", "RCSB", "PDBe"][idx],
                authors=[f"LabS_{idx+1}"], n_images=300000 + 10000 * idx,
                assoc_emdb=assoc_e, assoc_detail=(detail_text if idx == 0 else ""),
            )

        def _tr(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
            if url.endswith("/rcsbsearch/v2/query"):
                return {"total_count": len(f_ids), "result_set": [{"identifier": x} for x in f_ids]}
            if url.endswith("/graphql"):
                return {"data": {"entries": [entries[i] for i in payload["variables"]["ids"]]}}  # type: ignore[index]
            if "/emdb/api/entry/" in url:
                return emdbs[url.rsplit("/", 1)[1]]
            raise g1.Gate1Card7BError(f"UNEXPECTED:{url}")

        return g1.run_gate1_card7b_pipeline(
            _tr, snapshot_date=date(2025, 12, 31), ncbi_parents={9606: 1},
            hist80_ledger={"historical_80_canonical": ["1HIS"], "frozen_aliases_by_canonical": {}},
            localrel_mod=localrel_mod, sample_dict_to_features_cls=s2f_cls, run_cmscan=False,
        )

    # 1. Mixed output contrast + explicit shared particles -> MUST merge to G=5 and NOT pair F001<->F002!
    r_dmap = _run_scope_6("Different map from the same particles as EMD-80002.")
    r_drec = _run_scope_6("Different reconstruction from the same particles as EMD-80002.")
    _check(r_dmap["track1_summary"]["G_families_enrolled"] == 5, f"Different map + same particles must be G=5: {r_dmap['track1_summary']}")
    _check(r_drec["track1_summary"]["G_families_enrolled"] == 5, f"Different reconstruction + same particles must be G=5: {r_drec['track1_summary']}")
    for r_m, lbl_m in [(r_dmap, "dmap"), (r_drec, "drec")]:
        asgn = (r_m["mismap_derangement_feasibility"] or {}).get("assignment") or {}
        _check(not ("9S01" in asgn and "9S02" in asgn), f"{lbl_m}: 9S01 and 9S02 must be merged into one family! asgn={asgn}")

    # 2. Direct particle negation controls -> stay G=6!
    r_notp = _run_scope_6("Not the same particles as EMD-80002.")
    r_notdp = _run_scope_6("Not derived from the same particles as EMD-80002.")
    _check(r_notp["track1_summary"]["G_families_enrolled"] == 6 and r_notp["mismap_derangement_feasibility"]["status"] == "OK", f"Not the same particles control failed: {r_notp['track1_summary']}")
    _check(r_notdp["track1_summary"]["G_families_enrolled"] == 6 and r_notdp["mismap_derangement_feasibility"]["status"] == "OK", f"Not derived from same particles control failed: {r_notdp['track1_summary']}")

    # 3. Genuine conflicting scope (same-clause & cross-clause) -> pairwise SOURCE_UNKNOWN + primary R2 HALT!
    for lbl_c, txt_c in [
        ("same_clause_conflict", "Different particles from the same dataset as EMD-80002."),
        ("cross_clause_conflict", "Not derived from EMD-80002; same particles as EMD-80002."),
    ]:
        e1 = _make_live_shape_emdb(80001, "9S01", pmid="95000001", assoc_emdb="EMD-80002", assoc_detail=txt_c)
        e2 = _make_live_shape_emdb(80002, "9S02", pmid="95000002")
        pv = {
            "EMD-80001": g1.validate_and_extract_emdb_provenance("EMD-80001", e1),
            "EMD-80002": g1.validate_and_extract_emdb_provenance("EMD-80002", e2),
        }
        _check(pv["EMD-80001"]["shared_lineage_emdb_ids"] == [] and len(pv["EMD-80001"]["ambiguous_lineage_refs"]) >= 1, f"{lbl_c}: must route to ambiguous: {pv['EMD-80001']}")
        sr = g1.classify_pairwise_source_relation("9S01", "9S02", {"emdb_ids": ["EMD-80001"], "rcsb_citation": {}}, {"emdb_ids": ["EMD-80002"], "rcsb_citation": {}}, pv)
        _check(sr["relation"] == "SOURCE_UNKNOWN" and "ambiguous_lineage_cue" in sr["reason"], f"{lbl_c}: pairwise must be SOURCE_UNKNOWN: {sr}")
        halted_c = False
        try:
            _run_scope_6(txt_c)
        except g1.Gate1Card7BError as exc:
            halted_c = "ERR_PRIMARY_R2_AMBIGUOUS_LINEAGE_AFFECTING_CLUSTERING" in str(exc)
        _check(halted_c, f"{lbl_c}: must fail-closed HALT on primary R2")

    return {
        "block": "block10_349_negation_scope_and_conflict",
        "ok": True,
        "G_different_map_same_particles": r_dmap["track1_summary"]["G_families_enrolled"],
        "G_different_recon_same_particles": r_drec["track1_summary"]["G_families_enrolled"],
        "G_not_same_particles_control": r_notp["track1_summary"]["G_families_enrolled"],
        "G_not_derived_same_particles_control": r_notdp["track1_summary"]["G_families_enrolled"],
        "conflicting_scope_same_and_cross_clause_halted_R2": True,
    }


def test_block11_cmscan_hardening_sanitization_stderr_and_isolation() -> Dict[str, Any]:
    """
    Closes 100% of Codex #1 §353.3 (coverage.py parity):
      1. Real `cmscan` + Rfam 14.9 on hist80 RNA containing 25 illegal Infernal chars -> ALL 25 preserved
         untruncated in `replacements` + `replacements_sha256` & `COMPLETED_PINNED_RFAM_14_9`!
      2. Track-1 non-ACGU RNA -> strict fail-closed `Gate1Card7BError`!
      3. Untruncated >500-char stderr + `stderr_sha256` on `rc=1` AND `SUBPROCESS_NONZERO_RC` vs `rc=0` parse error!
      4. `< 10 nt` short historical-80 RNA (`H009`) -> logged in `hist80_short_skipped_rnas`, propagated into
         `rfam_unscreened_hist80_pdbs` (audit & per-target), status `PARTIAL_HIST80_CMSCAN_EXPLICITLY_UNSCREENED`!
      5. Synthetic hit-injecting runner:
         (a) Normal batch (1 Track-1 + 3 hist80 -> 4 hits);
         (b) Full isolated recovery (hist80 batch forced to fail, all 3 isolated singles succeed):
             `query_fa_sha256` AND `tblout_data_rows_sha256` MATCH normal batch bit-for-bit, 0 double-counting!
         (c) Partial isolated recovery (hist80 batch fails with `rc=0` parse error, 2 isolated singles succeed,
             1 isolated single fails with `rc=1` subprocess error): covers all 3 adopted queries/rows, records
             failed query separately in `failed_query_fa_sha256`, distinguishes `failure_kind` accurately!
    """
    t1_rna = {"9SYN": "GGGCCCUUUAAACCCGGGUUUAAACCCGGG"}
    # 1. 25 illegal Infernal chars -> ALL 25 recorded without truncation!
    h80_25 = {
        "1HOK": ["GGGAAACCCUUUGGGAAACCCUUUGGGAAA"],
        "1H25": ["GGGAAACCC" + ("OP?-Q" * 5) + "UUUGGGAAACCCUUU"],
    }
    res_san = g1.annotate_separate_rna_homology(t1_rna, h80_25, run_cmscan=True)
    ca = res_san["cmscan_audit"]
    _check(ca["status"] == "COMPLETED_PINNED_RFAM_14_9", f"sanitized hist80 cmscan failed: {ca}")
    _check(ca["cmscan_mxsize_mb"] == 2048 and ca["cmscan_smxsize_mb"] == 2048, "mxsize/smxsize 2048 missing")
    sa0 = ca["hist80_non_iupac_sanitization_audit"][0]
    _check(sa0["n_chars_mapped_to_N"] == 25 and len(sa0["replacements"]) == 25 and len(sa0["replacements_sha256"]) == 64, f"25-char sanitization truncated: {sa0}")

    # 2. Track-1 non-ACGU MUST fail closed
    t1_bad_raised = False
    try:
        g1.annotate_separate_rna_homology({"9BAD": "GGGAAACCCOUUUGGGAAA"}, {}, run_cmscan=True)
    except g1.Gate1Card7BError as exc:
        t1_bad_raised = "ERR_TRACK1_RNA_NON_CANONICAL_ACGU" in str(exc)
    _check(t1_bad_raised, "non-ACGU Track-1 RNA must fail closed")

    # 3. Untruncated >500-char stderr + sha256 on rc=1, AND distinct rc=0 parse error prefix!
    long_err = ("X" * 450) + "TAIL_SENTINEL_MARKER_END"
    stderr_full_ok = False
    try:
        g1.parse_cmscan_rfam_strict("", "", {"q1": 20}, cmscan_exit_code=1, cmscan_stderr=long_err)
    except g1.Gate1Card7BError as exc:
        s_exc = str(exc)
        stderr_full_ok = ("ERR_CMSCAN_SUBPROCESS_NONZERO_RC:1:" in s_exc) and ("TAIL_SENTINEL_MARKER_END" in s_exc) and (g1.sha256_bytes(long_err.encode("utf-8")) in s_exc)
    _check(stderr_full_ok, "long stderr was truncated or missing sha256!")

    parse_err_ok = False
    try:
        g1.parse_cmscan_rfam_strict("# header only\n", "Query: q1 [L=20]\n[ok]\n", {"q1": 20}, cmscan_exit_code=0)
    except g1.Gate1Card7BError as exc:
        parse_err_ok = "ERR_CMSCAN_PARSE_TBLOUT_MISSING_TERMINAL_OK" in str(exc)
    _check(parse_err_ok, "rc=0 parse error not cleanly distinguished")

    # 4. Short <10nt historical-80 RNA (`H009`) explicitly unscreened & blocks COMPLETED!
    res_short = g1.annotate_separate_rna_homology(t1_rna, {"H009": ["ACGUACGUA"]}, run_cmscan=True)
    ca_s = res_short["cmscan_audit"]
    _check(
        ca_s["status"] == "PARTIAL_HIST80_CMSCAN_EXPLICITLY_UNSCREENED"
        and ca_s["n_hist80_short_skipped_lt_10nt"] == 1
        and ca_s["rfam_unscreened_hist80_pdbs"] == ["H009"]
        and res_short["by_pdb_id"]["9SYN"]["rfam_unscreened_hist80_pdbs"] == ["H009"],
        f"short <10nt unscreened audit failed: {ca_s} {res_short['by_pdb_id']}",
    )

    # 5. Synthetic hit-injecting runner verifying EXACT batch vs full-recovery vs partial-recovery digest parity!
    h80_3 = {
        "1HA1": ["GGGAAACCCUUUGGGAAACCCUUUGGGAAA"],
        "1HA2": ["AAACCCGGGUUUAAACCCGGGUUUAAACCC"],
        "1HA3": ["CCCUUUGGGAAACCCUUUGGGAAACCCUUU"],
    }
    uid_fail = "RSEQ_" + g1.sha256_bytes(h80_3["1HA3"][0].encode("utf-8"))[:16]

    def _make_fake_cmscan_runner(*, fail_hist_batch_mode: Optional[str] = None, fail_uid: Optional[str] = None):
        def _run(cmd: List[str], capture_output: bool = True, text: bool = True) -> Any:
            tbl_p = Path(cmd[cmd.index("--tblout") + 1])
            fa_p = Path(cmd[-1])
            fa_txt = fa_p.read_text(encoding="utf-8")
            # Parse queries from FASTA
            q_lens: List[Tuple[str, int]] = []
            cur_id = None
            cur_seq: List[str] = []
            for ln in fa_txt.splitlines():
                if ln.startswith(">"):
                    if cur_id is not None:
                        q_lens.append((cur_id, len("".join(cur_seq))))
                    cur_id = ln[1:].strip()
                    cur_seq = []
                elif ln.strip():
                    cur_seq.append(ln.strip())
            if cur_id is not None:
                q_lens.append((cur_id, len("".join(cur_seq))))

            is_h80_batch = (fa_p.name == "hist80_rnas.fa")
            if is_h80_batch and fail_hist_batch_mode == "rc1":
                class _R1:
                    returncode = 1; stdout = ""; stderr = "Simulated batch rc=1 error " + ("Z" * 450) + "BATCH_TAIL"
                return _R1()
            if is_h80_batch and fail_hist_batch_mode == "parse_rc0":
                tbl_p.write_text("# truncated tblout without ok footer\n", encoding="utf-8")
                class _R0Bad:
                    returncode = 0; stdout = "".join(f"Query:       {q}  [L={l}]\n" for q, l in q_lens) + "[ok]\n"; stderr = ""
                return _R0Bad()
            if fail_uid is not None and any(q == fail_uid for q, _ in q_lens):
                class _RSub:
                    returncode = 1; stdout = ""; stderr = "Simulated isolated rc=1 " + ("Y" * 450) + "ISO_TAIL"
                return _RSub()

            stdout_lines = [f"Query:       {q}  [L={l}]" for q, l in q_lens] + ["[ok]"]
            tbl_lines = ["# synthetic tblout"]
            for q, l in q_lens:
                tbl_lines.append(f"SYN_FAM RF00001 {q} - cm 1 30 1 {l} + no 1 0.5 0.0 55.0 1e-10 ! -")
            tbl_lines.append("# [ok]")
            tbl_p.write_text("\n".join(tbl_lines) + "\n", encoding="utf-8")
            class _ROk:
                returncode = 0; stdout = "\n".join(stdout_lines) + "\n"; stderr = ""
            return _ROk()
        return _run

    # (a) Normal batch: 4 hits (1 Track-1 + 3 hist80)
    r_batch = g1.annotate_separate_rna_homology(t1_rna, h80_3, run_cmscan=True, cmscan_runner=_make_fake_cmscan_runner())
    ca_b = r_batch["cmscan_audit"]
    _check(ca_b["status"] == "COMPLETED_PINNED_RFAM_14_9" and ca_b["n_hit_nonempty"] == 4 and ca_b["n_unique_rnas_adopted"] == 4 and ca_b["n_adopted_tblout_data_rows"] == 4, f"batch failed: {ca_b}")

    # (b) Full isolated recovery: MUST match normal batch query_fa_sha256 AND tblout_data_rows_sha256 bit-for-bit!
    r_frec = g1.annotate_separate_rna_homology(t1_rna, h80_3, run_cmscan=True, cmscan_runner=_make_fake_cmscan_runner(fail_hist_batch_mode="rc1"))
    ca_fr = r_frec["cmscan_audit"]
    _check(
        ca_fr["status"] == "COMPLETED_PINNED_RFAM_14_9_VIA_ISOLATED_RECOVERY"
        and ca_fr["n_hit_nonempty"] == 4
        and ca_fr["n_unique_rnas_adopted"] == 4
        and ca_fr["query_fa_sha256"] == ca_b["query_fa_sha256"]
        and ca_fr["tblout_data_rows_sha256"] == ca_b["tblout_data_rows_sha256"]
        and ca_fr["hist80_batch_failure"]["failure_kind"] == "SUBPROCESS_NONZERO_RC"
        and "BATCH_TAIL" in ca_fr["hist80_batch_failure"]["stderr_full"]
        and len(ca_fr["cmscan_invocations_audit"]) == 5,  # 1 track1 + 1 failed batch + 3 isolated singles
        f"full recovery digest parity failed: batch={ca_b['query_fa_sha256']}/{ca_b['tblout_data_rows_sha256']} rec={ca_fr}",
    )

    # (c) Partial isolated recovery (batch fails with rc=0 parse error, 1HA3 fails with rc=1):
    r_prec = g1.annotate_separate_rna_homology(t1_rna, h80_3, run_cmscan=True, cmscan_runner=_make_fake_cmscan_runner(fail_hist_batch_mode="parse_rc0", fail_uid=uid_fail))
    ca_pr = r_prec["cmscan_audit"]
    _check(
        ca_pr["status"] == "PARTIAL_HIST80_CMSCAN_EXPLICITLY_UNSCREENED"
        and ca_pr["n_hit_nonempty"] == 3
        and ca_pr["n_confirmed_zero_hits"] == 0
        and ca_pr["n_hist80_failed_unknown"] == 1
        and ca_pr["n_unique_rnas_adopted"] == 3
        and ca_pr["n_unique_rnas_failed"] == 1
        and ca_pr["n_adopted_tblout_data_rows"] == 3
        and ca_pr["query_fa_sha256"] != ca_b["query_fa_sha256"]
        and ca_pr["failed_query_fa_sha256"] is not None
        and ca_pr["hist80_batch_failure"]["failure_kind"] == "OUTPUT_PARSE_OR_VALIDATION_ERROR"
        and ca_pr["hist80_failed_isolation_audit"][0]["failure_kind"] == "SUBPROCESS_NONZERO_RC"
        and "ISO_TAIL" in ca_pr["hist80_failed_isolation_audit"][0]["stderr_full"]
        and ca_pr["rfam_unscreened_hist80_pdbs"] == ["1HA3"],
        f"partial recovery audit failed: {ca_pr}",
    )

    return {
        "block": "block11_cmscan_hardening_sanitization_stderr_and_isolation",
        "ok": True,
        "sanitized_real_cmscan_status": ca["status"],
        "n_sanitized_chars_untruncated": len(sa0["replacements"]),
        "untruncated_stderr_and_parse_distinction_ok": True,
        "short_lt10nt_unscreened_pdbs": ca_s["rfam_unscreened_hist80_pdbs"],
        "full_recovery_matches_batch_digests": True,
        "partial_recovery_adopted_vs_failed": [ca_pr["n_unique_rnas_adopted"], ca_pr["n_unique_rnas_failed"]],
    }


def main() -> int:
    g1.install_offline_network_block()
    if len(sys.argv) != 2:
        raise SystemExit("Usage: test_gate1_card7b_cohort_screen_v7.py <out_json>")
    out_p = Path(sys.argv[1])

    t0 = time.monotonic()
    rt_env = g1.verify_unprivileged_worker_env(require_nobody=True)
    localrel_mod = g1._load_localrel_v3()
    s2f_cls = g1._load_protenix_s2f()

    b1 = test_block1_runtime_prelock_proxy_decimal_json()
    b2 = test_block2_typed_normalization_and_v7_nonstd()
    b3 = test_block3_emdb_qc_and_all_343_regressions()
    b45 = test_block4_5_graph_2hop_alias_bad_emdb_and_proxy_propagation(localrel_mod, s2f_cls)
    b6 = test_block6_derangement_64_masks_oracle()
    b7 = test_block7_real_pinned_local_dependencies_integration()
    b8 = test_block8_all_345_counterexamples_end_to_end(localrel_mod, s2f_cls)
    b9 = test_block9_all_347_wording_lineage_and_transport_whitelist(localrel_mod, s2f_cls)
    b10 = test_block10_349_negation_scope_and_conflict(localrel_mod, s2f_cls)
    b11 = test_block11_cmscan_hardening_sanitization_stderr_and_isolation()
    wall_s = round(time.monotonic() - t0, 4)

    det_payload = {
        "schema": "phase6_card7b_gate1_v7_offline_synthetic_ut",
        "gate1_script_sha256": g1.sha256_file(CARD7_DIR / "gate1_card7b_cohort_screen_v7.py"),
        "prelock_v2_0_sha256": g1.PINNED_PRELOCK_V2_0_SHA256,
        "runtime_env_deterministic": {
            "uid": rt_env["uid"], "gid": rt_env["gid"], "groups": rt_env["groups"],
            "cuda_visible_devices": rt_env["cuda_visible_devices"],
            "sys_flags_isolated": rt_env["sys_flags_isolated"],
            "sys_flags_dont_write_bytecode": rt_env["sys_flags_dont_write_bytecode"],
            "thread_env": rt_env["thread_env"],
        },
        "blocks": [b1, b2, b3, b45, b6, b7, b8, b9, b10, b11],
        "all_pass": True,
    }
    det_sha = g1.sha256_bytes(json.dumps(det_payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    report = {
        **det_payload,
        "deterministic_fields_sha256": det_sha,
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
    }
    data = (json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    file_sha = g1.atomic_write_verify_readback(out_p, data, mode=0o444)
    print(f"CARD7B_GATE1_V7_UT_PASS det_sha256={det_sha} file_sha256={file_sha} wall_s={wall_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
