#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 — Blind 12-Entry Sequence Fetch, Exact Complex-Signature Verification,
and Transitive Homology/Rfam Cluster-Weight Builder (v1).

Strictly aligned with:
- Codex #1 §226.1–226.2 (Gate 1 anchors 9081973a / 6f683e71, complex-level composition_sig_sha256
  & weighted length verification, multi-copy BA1 explicit mapping, 66-pair transitive homology/Rfam
  union graph, exact rational Fraction(1, G*n_g) weights, separate non-bridging historical ledger).
- Codex #2 §134 & Errata v1.5 (96076990): Track 1 N=0 (NO_ESTIMAND), Track 2 N=12 conditional on
  obs_spr=null empty-alias assumption (N=0 under strict-unknown interpretation).

Python 3.11.14 stdlib ONLY. Zero live network call in `--mock_self_test`.
"""

from __future__ import annotations

import argparse
import datetime
import fractions
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# =============================================================================
# IMMUTABLE GATE 1 HANDOFF ANCHORS & PINNED LOCAL BINARY SHAS
# =============================================================================
BASE_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
PINNED_GATE1_PATH = BASE_DIR / "live_gate1_v6_out" / "gate1_full_window_live_v6_nobody.json"
PINNED_GATE1_SHA256 = "b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff"
PINNED_ENRICH56_PATH = BASE_DIR / "live_enrich56_v4_out" / "exposed56_enrichment_live_v4_nobody.json"
PINNED_ENRICH56_SHA256 = "79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f"
PINNED_TAX_LEDGER_SHA256 = "e0bb336274d2f3b6251b609d1183d64ee8022203bd3655d271b67552d378d9c5"

PINNED_ENROLLED12_IDS_SHA256 = "9081973ae535c2e5ee423c74cccb68359831a0edcedc6e7788f9bcd0e4718a68"
PINNED_ENROLLED12_BINDINGS_SHA256 = "6f683e710095d324b12afd83849b8aa194e366cf014801f07e38e0c355a08484"

PINNED_MMSEQS_BIN = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/openfold3/bin/mmseqs")
PINNED_MMSEQS_SHA256 = "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773"
PINNED_CMSCAN_BIN = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/builds/infernal-1.1.3-native/bin/cmscan")
PINNED_CMSCAN_SHA256 = "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23"

LOCKED_PROXY_HOST = "127.0.0.1"
LOCKED_PROXY_PORT = 7890
LOCKED_PROXY_URL = "http://127.0.0.1:7890"
LOCKED_NO_PROXY_EXACT = {"localhost", "127.0.0.1", "::1"}
LOCKED_GRAPHQL_HOST = "data.rcsb.org"
LOCKED_GRAPHQL_PATH = "/graphql"
LOCKED_USER_AGENT = "python-http-client/3.11"
LOCKED_SOCKET_TIMEOUT_S = 30.0
LOCKED_TOTAL_BUDGET_S = 60.0
LOCKED_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
LOCKED_STREAM_CHUNK_BYTES = 65536

ALLOWED_CANONICAL_AA: Set[str] = set("ACDEFGHIKLMNPQRSTVWY")
ALLOWED_CANONICAL_RNA: Set[str] = set("ACGU")
_RE_PDB_ID = re.compile(r"^[0-9A-Za-z]{4}$")
_RE_ASCII_WS = re.compile(r"[\x09\x0a\x0b\x0c\x0d\x20]+")
_RE_ANY_WS = re.compile(r"\s")
_RE_RFAM_ACC = re.compile(r"^RF[0-9]{5}$")

# Frozen minimal GraphQL query: ONLY identity, revision, BA1 counts, entity containers, and sequences!
# ZERO coordinates, transforms, resolved masks, titles, abstracts, citations, templates, or maps!
FROZEN_GATE2_BLIND12_QUERY = (
    "query FetchGate2Blind12V1($ids:[String!]!){"
    "entries(entry_ids:$ids){"
    "rcsb_id "
    "rcsb_entry_container_identifiers{entry_id assembly_ids polymer_entity_ids}"
    "pdbx_database_status{status_code}"
    "rcsb_accession_info{initial_release_date revision_date major_revision minor_revision}"
    "assemblies{"
    "rcsb_assembly_container_identifiers{assembly_id}"
    "rcsb_assembly_info{"
    "polymer_entity_count polymer_entity_instance_count "
    "polymer_entity_instance_count_protein polymer_entity_instance_count_RNA "
    "polymer_entity_instance_count_DNA polymer_entity_instance_count_nucleic_acid_hybrid"
    "}}"
    "polymer_entities{"
    "rcsb_polymer_entity_container_identifiers{entity_id asym_ids}"
    "entity_poly{type pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can}"
    "}}}"
)
FROZEN_GATE2_BLIND12_QUERY_SHA256 = hashlib.sha256(FROZEN_GATE2_BLIND12_QUERY.encode("utf-8")).hexdigest()

FORBIDDEN_KEYS: Set[str] = {
    "coordinates", "coords", "transform_matrix", "symmetry_matrices", "pdbx_struct_oper_list",
    "pdbx_struct_assembly_gen", "matrix", "vector", "title", "abstract", "rcsb_primary_citation",
    "emdb_map", "density", "resolved_mask", "modeled_residues", "contacts", "interface", "template",
}

# Locked Graph / Homology Parameters (PRELOCK_v1.0 L57-61)
LOCKED_PROT_MIN_FIDENT = 0.30
LOCKED_PROT_MIN_COV = 0.80
LOCKED_PROT_MAX_EVALUE = 1e-3
LOCKED_MMSEQS_SENSITIVITY = "7.5"
LOCKED_MMSEQS_SEARCH_EVALUE = "10.0"
LOCKED_MMSEQS_MAX_SEQS = "1000"

LOCKED_RNA_NW_MATCH = 2
LOCKED_RNA_NW_MISMATCH = -1
LOCKED_RNA_NW_GAP_OPEN = -4
LOCKED_RNA_NW_GAP_EXTEND = -1
LOCKED_RNA_MIN_IDENT_WITH_GAPS = 0.80
LOCKED_RNA_MIN_COV = 0.80


class Gate2SafeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
        self.http_status: Optional[int] = None
        self.post_sent: bool = False
        self.write_started: bool = False
        self.bytes_read: int = 0


def _block_network_for_offline_mode() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_BLIND_INPUTS_V1_OFFLINE_MODE")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_BLIND_INPUTS_V1_OFFLINE_MODE")

    socket.socket = _BlockedSocket  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalize_pdb_id(raw_id: Any) -> str:
    if type(raw_id) is not str or not _RE_PDB_ID.fullmatch(raw_id):
        raise Gate2SafeError("ERR_INVALID_PDB_ID_FORMAT")
    return raw_id.upper()


def strip_ascii_ws_upper(raw_seq: Optional[str]) -> Optional[str]:
    if type(raw_seq) is not str:
        return None
    cleaned = _RE_ASCII_WS.sub("", raw_seq).upper()
    return cleaned if len(cleaned) > 0 else None


def _validate_clean_id_token(raw_tok: Any) -> Optional[str]:
    if type(raw_tok) is not str or len(raw_tok) == 0 or _RE_ANY_WS.search(raw_tok) is not None:
        return None
    return raw_tok


def _default_now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# 1. GATE 1 ANCHOR LOADING & EXACT CRYPTOGRAPHIC BINDING (§226.1)
# =============================================================================
def load_and_verify_gate1_enrolled12_anchors(
    gate1_path: Path = PINNED_GATE1_PATH,
    expected_gate1_sha256: str = PINNED_GATE1_SHA256,
    enrich56_path: Path = PINNED_ENRICH56_PATH,
    expected_enrich56_sha256: str = PINNED_ENRICH56_SHA256,
) -> Dict[str, Any]:
    """Load frozen Gate 1 receipt & verify exact 12-ID and 12-binding cryptographic anchors."""
    g1_bytes = gate1_path.read_bytes()
    if hashlib.sha256(g1_bytes).hexdigest() != expected_gate1_sha256.lower():
        raise Gate2SafeError("ERR_GATE1_RECEIPT_SHA_MISMATCH")
    e56_bytes = enrich56_path.read_bytes()
    if hashlib.sha256(e56_bytes).hexdigest() != expected_enrich56_sha256.lower():
        raise Gate2SafeError("ERR_ENRICH56_RECEIPT_SHA_MISMATCH")

    g1 = json.loads(g1_bytes.decode("utf-8", errors="strict"))
    if g1.get("overall_pass") is not True or g1.get("window_process_state") != "COMPLETE_ENUMERATION_COMPLETED":
        raise Gate2SafeError("ERR_GATE1_RECEIPT_NOT_COMPLETE")
    if g1.get("enriched56_supplement_sha256") != expected_enrich56_sha256.lower():
        raise Gate2SafeError("ERR_GATE1_ENRICH56_CROSS_SHA_MISMATCH")

    t1 = g1["track1_strict_clean"]
    t2 = g1["track2_ledger56_desc"]
    if t1["enrolled_count"] != 0 or t1["enrolled_ids"] != []:
        raise Gate2SafeError("ERR_GATE1_TRACK1_UNEXPECTED_NONZERO")
    enr_ids: List[str] = list(t2["enrolled_ids"])
    if len(enr_ids) != 12:
        raise Gate2SafeError("ERR_GATE1_TRACK2_COUNT_NOT_12")

    ids_compact = json.dumps(enr_ids, separators=(",", ":")).encode("utf-8")
    ids_sha = hashlib.sha256(ids_compact).hexdigest()
    if ids_sha != PINNED_ENROLLED12_IDS_SHA256:
        raise Gate2SafeError("ERR_ENROLLED12_IDS_ANCHOR_SHA_MISMATCH")

    p1_rev = g1["pass1_audit"]["revision_bindings"]
    per_by_id = {r["pdb_id"]: r for r in g1["per_entry_audit"]}
    bindings_2d: List[List[Any]] = []
    anchors_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, cid in enumerate(enr_ids):
        row = per_by_id[cid]
        rev_b = p1_rev[cid]
        bindings_2d.append([cid, rev_b, row["ba1_proof_mode"], row["total_ba1_len"], row["composition_sig_sha256"]])
        anchors_by_id[cid] = {
            "opaque_target_id": f"T{idx + 1:02d}",
            "pdb_id": cid,
            "initial_release_utc": row["initial_release_utc"],
            "revision_binding": list(rev_b),
            "ba1_proof_mode": row["ba1_proof_mode"],
            "total_ba1_len": int(row["total_ba1_len"]),
            "composition_sig_sha256": str(row["composition_sig_sha256"]),
        }

    bind_compact = json.dumps(bindings_2d, separators=(",", ":")).encode("utf-8")
    bind_sha = hashlib.sha256(bind_compact).hexdigest()
    if bind_sha != PINNED_ENROLLED12_BINDINGS_SHA256:
        raise Gate2SafeError("ERR_ENROLLED12_BINDINGS_ANCHOR_SHA_MISMATCH")

    return {
        "gate1_sha256": expected_gate1_sha256.lower(),
        "enrich56_sha256": expected_enrich56_sha256.lower(),
        "enrolled12_ids": enr_ids,
        "enrolled12_ids_sha256": ids_sha,
        "enrolled12_bindings_sha256": bind_sha,
        "anchors_by_id": anchors_by_id,
    }


# =============================================================================
# 2. CLOSED SCHEMA VALIDATION & EXACT COMPLEX-LEVEL SEQUENCE VERIFIER (§226.2.1)
# =============================================================================
RAW_BLIND12_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "data": {
            "type": "object",
            "properties": {
                "entries": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rcsb_id": {"type": "str", "non_empty": True},
                            "rcsb_entry_container_identifiers": {
                                "type": "object",
                                "properties": {
                                    "entry_id": {"type": "str", "non_empty": True},
                                    "assembly_ids": {"type": "array", "nullable": True, "items": {"type": "str", "non_empty": True}},
                                    "polymer_entity_ids": {"type": "array", "nullable": True, "items": {"type": "str", "non_empty": True}},
                                },
                            },
                            "pdbx_database_status": {
                                "type": "object",
                                "nullable": True,
                                "properties": {"status_code": {"type": "str", "enum": ["REL", "OBS", "WDRN"], "nullable": True}},
                            },
                            "rcsb_accession_info": {
                                "type": "object",
                                "properties": {
                                    "initial_release_date": {"type": "str", "non_empty": True},
                                    "revision_date": {"type": "str", "non_empty": True},
                                    "major_revision": {"type": "int", "min": 0},
                                    "minor_revision": {"type": "int", "min": 0},
                                },
                            },
                            "assemblies": {
                                "type": "array",
                                "nullable": True,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "rcsb_assembly_container_identifiers": {
                                            "type": "object",
                                            "properties": {"assembly_id": {"type": "str", "non_empty": True}},
                                        },
                                        "rcsb_assembly_info": {
                                            "type": "object",
                                            "properties": {
                                                "polymer_entity_count": {"type": "int", "min": 0, "nullable": True},
                                                "polymer_entity_instance_count": {"type": "int", "min": 0, "nullable": True},
                                                "polymer_entity_instance_count_protein": {"type": "int", "min": 0, "nullable": True},
                                                "polymer_entity_instance_count_RNA": {"type": "int", "min": 0, "nullable": True},
                                                "polymer_entity_instance_count_DNA": {"type": "int", "min": 0, "nullable": True},
                                                "polymer_entity_instance_count_nucleic_acid_hybrid": {"type": "int", "min": 0, "nullable": True},
                                            },
                                        },
                                    },
                                },
                            },
                            "polymer_entities": {
                                "type": "array",
                                "nullable": True,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "rcsb_polymer_entity_container_identifiers": {
                                            "type": "object",
                                            "properties": {
                                                "entity_id": {"type": "str", "non_empty": True},
                                                "asym_ids": {"type": "array", "nullable": True, "items": {"type": "str", "non_empty": True}},
                                            },
                                        },
                                        "entity_poly": {
                                            "type": "object",
                                            "nullable": True,
                                            "properties": {
                                                "type": {"type": "str", "nullable": True},
                                                "pdbx_seq_one_letter_code": {"type": "str", "nullable": True},
                                                "pdbx_seq_one_letter_code_can": {"type": "str", "nullable": True},
                                            },
                                        },
                                    },
                                },
                            },
                        },
                    },
                }
            },
        }
    },
}


def strict_json_loads(raw_bytes: bytes) -> Any:
    def _reject_const(tok: str) -> Any:
        raise Gate2SafeError("ERR_JSON_NONSTANDARD_CONSTANT")

    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise Gate2SafeError("ERR_JSON_DUPLICATE_KEY")
            if k.lower() in FORBIDDEN_KEYS:
                raise Gate2SafeError("ERR_FORBIDDEN_KEY_IN_PAYLOAD")
            out[k] = v
        return out

    try:
        return json.loads(raw_bytes.decode("utf-8", errors="strict"), parse_constant=_reject_const, object_pairs_hook=_no_dup)
    except Gate2SafeError:
        raise
    except Exception as e:
        raise Gate2SafeError("ERR_JSON_PARSE_FAILED") from e


def validate_strict_schema(obj: Any, schema: Dict[str, Any]) -> None:
    if obj is None:
        if schema.get("nullable", False):
            return
        raise Gate2SafeError("ERR_SCHEMA_UNEXPECTED_NULL")
    kind = schema["type"]
    if kind == "object":
        if type(obj) is not dict:
            raise Gate2SafeError("ERR_SCHEMA_EXPECTED_OBJECT")
        props = schema["properties"]
        got = set(obj.keys())
        req = set(props.keys())
        if not got.issubset(req):
            raise Gate2SafeError("ERR_SCHEMA_UNKNOWN_KEYS")
        if not req.issubset(got):
            raise Gate2SafeError("ERR_SCHEMA_MISSING_KEYS")
        for k, sub in props.items():
            validate_strict_schema(obj[k], sub)
    elif kind == "array":
        if type(obj) is not list:
            raise Gate2SafeError("ERR_SCHEMA_EXPECTED_ARRAY")
        sub = schema["items"]
        for el in obj:
            validate_strict_schema(el, sub)
    elif kind == "str":
        if type(obj) is not str:
            raise Gate2SafeError("ERR_SCHEMA_EXPECTED_STR")
        if schema.get("non_empty") and len(obj) == 0:
            raise Gate2SafeError("ERR_SCHEMA_EMPTY_STR")
        if "enum" in schema and obj not in schema["enum"]:
            raise Gate2SafeError("ERR_SCHEMA_ENUM_VIOLATION")
    elif kind == "int":
        if type(obj) is not int:
            raise Gate2SafeError("ERR_SCHEMA_EXPECTED_INT")
        if "min" in schema and obj < schema["min"]:
            raise Gate2SafeError("ERR_SCHEMA_INT_LT_MIN")
    else:
        raise Gate2SafeError("ERR_INTERNAL_SCHEMA")


def verify_and_extract_blind_entries(
    raw_entries: Sequence[Dict[str, Any]],
    anchors_by_id: Dict[str, Dict[str, Any]],
    ordered_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    """Verify fetched entries against Gate 1 anchors at COMPLEX level (composition_sig_sha256,
    revision_binding, BA1 unique positive copy counts, weighted total_ba1_len, explicit model-input mapping).
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    for ent in raw_entries:
        cid = normalize_pdb_id(ent["rcsb_id"])
        if cid in by_id:
            raise Gate2SafeError("ERR_GATE2_DUPLICATE_ID_IN_RESPONSE")
        by_id[cid] = ent

    if set(by_id.keys()) != set(ordered_ids) or len(by_id) != len(ordered_ids):
        raise Gate2SafeError("ERR_GATE2_ID_SET_MISMATCH")

    verified_targets: List[Dict[str, Any]] = []
    for cid in ordered_ids:
        ent = by_id[cid]
        anc = anchors_by_id[cid]

        # 1. Exact revision binding parity with Gate 1 pass1_audit
        acc = ent["rcsb_accession_info"]
        st_obj = ent["pdbx_database_status"]
        obs_rev = [
            st_obj["status_code"] if st_obj is not None else None,
            acc["initial_release_date"],
            acc["revision_date"],
            acc["major_revision"],
            acc["minor_revision"],
        ]
        if obs_rev != anc["revision_binding"]:
            raise Gate2SafeError("ERR_GATE2_REVISION_DRIFT")

        # 2. Container, assembly, polymer entity & disjoint asym_ids verification
        cids = ent["rcsb_entry_container_identifiers"]
        if normalize_pdb_id(cids["entry_id"]) != cid:
            raise Gate2SafeError("ERR_GATE2_CONTAINER_ENTRY_ID_MISMATCH")
        c_asm = cids["assembly_ids"]
        c_pe = cids["polymer_entity_ids"]
        asms = ent["assemblies"]
        pes = ent["polymer_entities"]
        if c_asm is None or asms is None or c_pe is None or pes is None:
            raise Gate2SafeError("ERR_GATE2_CONTAINER_NULL")
        if len(c_asm) != len(set(c_asm)) or len(c_pe) != len(set(c_pe)):
            raise Gate2SafeError("ERR_GATE2_CONTAINER_DUPLICATE_ID")
        asm_ids = [a["rcsb_assembly_container_identifiers"]["assembly_id"] for a in asms]
        pe_ids = [p["rcsb_polymer_entity_container_identifiers"]["entity_id"] for p in pes]
        if len(asm_ids) != len(set(asm_ids)) or set(asm_ids) != set(c_asm):
            raise Gate2SafeError("ERR_GATE2_ASSEMBLY_LIST_MISMATCH")
        if len(pe_ids) != len(set(pe_ids)) or set(pe_ids) != set(c_pe):
            raise Gate2SafeError("ERR_GATE2_ENTITY_LIST_MISMATCH")

        all_asyms: List[str] = []
        for pe in pes:
            eid = _validate_clean_id_token(pe["rcsb_polymer_entity_container_identifiers"]["entity_id"])
            al = pe["rcsb_polymer_entity_container_identifiers"]["asym_ids"]
            if eid is None or al is None or len(al) == 0 or len(al) != len(set(al)):
                raise Gate2SafeError("ERR_GATE2_INVALID_ENTITY_OR_ASYM")
            all_asyms.extend(al)
        if len(all_asyms) != len(set(all_asyms)):
            raise Gate2SafeError("ERR_GATE2_SHARED_ASYM_ACROSS_ENTITIES")

        # 3. Unique BA1 & exact positive per-entity copy counts (NEVER assume 1 copy each!)
        a1_list = [a for a in asms if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
        if "1" not in c_asm or len(a1_list) != 1:
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")
        ai = a1_list[0]["rcsb_assembly_info"]
        c_ent = ai["polymer_entity_count"]
        c_tot = ai["polymer_entity_instance_count"]
        c_p = ai["polymer_entity_instance_count_protein"]
        c_r = ai["polymer_entity_instance_count_RNA"]
        c_dna = ai["polymer_entity_instance_count_DNA"]
        c_hyb = ai["polymer_entity_instance_count_nucleic_acid_hybrid"]
        if not all(type(x) is int for x in (c_ent, c_tot, c_p, c_r, c_dna, c_hyb)):
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")
        if c_dna != 0 or c_hyb != 0 or c_p < 1 or c_r < 1 or (c_p + c_r) != c_tot:
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")

        prot_pes: List[Dict[str, Any]] = []
        rna_pes: List[Dict[str, Any]] = []
        for pe in pes:
            ep = pe["entity_poly"]
            pt = ep["type"] if ep is not None else None
            if pt == "polypeptide(L)":
                prot_pes.append(pe)
            elif pt == "polyribonucleotide":
                rna_pes.append(pe)
            else:
                raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")

        if anc["ba1_proof_mode"] != "PROVEN_UNIQUE_1P_1R_ENTITIES":
            raise Gate2SafeError("ERR_GATE2_UNSUPPORTED_BA1_PROOF_MODE")
        if len(prot_pes) != 1 or len(rna_pes) != 1 or c_ent != 2:
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")

        # 4. Canonical whitespace-stripped sequences -> collapsed complex composition_sig_sha256 & weighted length!
        collapsed: Dict[Tuple[str, str], int] = {}
        weighted_len = 0
        entity_specs: List[Dict[str, Any]] = []
        for norm_pt, pe, ba1_copies, allowed_alpha in [
            ("proteinChain", prot_pes[0], c_p, ALLOWED_CANONICAL_AA),
            ("rnaSequence", rna_pes[0], c_r, ALLOWED_CANONICAL_RNA),
        ]:
            eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
            ep = pe["entity_poly"]
            full_clean = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code"])
            can_clean = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"])
            if full_clean is None or can_clean is None or full_clean != can_clean or not set(can_clean).issubset(allowed_alpha):
                raise Gate2SafeError("ERR_GATE2_NONCANONICAL_OR_MISSING_SEQ")
            seq_sha = hashlib.sha256(can_clean.encode("utf-8")).hexdigest()
            collapsed[(norm_pt, seq_sha)] = collapsed.get((norm_pt, seq_sha), 0) + ba1_copies
            weighted_len += ba1_copies * len(can_clean)
            entity_specs.append({
                "entity_id": eid,
                "norm_poly_type": norm_pt,
                "ba1_copies": ba1_copies,
                "seq_len": len(can_clean),
                "canonical_seq_sha256": seq_sha,
                "canonical_seq": can_clean,
            })

        ms_sorted = sorted([[k[0], k[1], v] for k, v in collapsed.items()])
        obs_comp_sig = hashlib.sha256(json.dumps(ms_sorted, separators=(",", ":")).encode("utf-8")).hexdigest()
        if obs_comp_sig != anc["composition_sig_sha256"]:
            raise Gate2SafeError("ERR_GATE2_COMPOSITION_SIG_MISMATCH")
        if weighted_len != anc["total_ba1_len"]:
            raise Gate2SafeError("ERR_GATE2_TOTAL_LEN_MISMATCH")

        verified_targets.append({
            "opaque_target_id": anc["opaque_target_id"],
            "pdb_id": cid,
            "initial_release_utc": anc["initial_release_utc"],
            "revision_binding": obs_rev,
            "ba1_proof_mode": anc["ba1_proof_mode"],
            "ba1_total_instances": c_tot,
            "ba1_protein_instances": c_p,
            "ba1_rna_instances": c_r,
            "total_ba1_len": weighted_len,
            "composition_sig_sha256": obs_comp_sig,
            "entities": entity_specs,
        })

    return verified_targets


# =============================================================================
# 3. CLASH-ONLY SINGLE-SHOT FETCH TRANSPORT (SAME HARDENED CONTRACT AS GATE 1)
# =============================================================================
def validate_proxy_environment(env: Dict[str, str]) -> None:
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if env.get(k, "") != LOCKED_PROXY_URL:
            raise Gate2SafeError("ERR_PROXY_ENV_MISMATCH")
    np_raw = env.get("NO_PROXY", "") or env.get("no_proxy", "")
    np_set = {x.strip().lower() for x in np_raw.split(",") if x.strip()}
    if np_set != LOCKED_NO_PROXY_EXACT:
        raise Gate2SafeError("ERR_NO_PROXY_POLICY_VIOLATION")


def fetch_blind12_via_clash_single_shot(
    *,
    conn_factory: Callable[..., Any],
    env: Dict[str, str],
    ordered_ids: Sequence[str],
    anchors_by_id: Dict[str, Dict[str, Any]],
    total_budget_s: float = LOCKED_TOTAL_BUDGET_S,
    clock_fn: Callable[[], float] = time.monotonic,
    arm_os_hard_watchdog: bool = True,
) -> Dict[str, Any]:
    """Execute 1 single Clash POST for the 12 enrolled IDs, verify complex signatures, persist ZERO raw responses."""
    validate_proxy_environment(env)
    req_payload = {"query": FROZEN_GATE2_BLIND12_QUERY, "variables": {"ids": list(ordered_ids)}}
    req_bytes = json.dumps(req_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    req_sha = hashlib.sha256(req_bytes).hexdigest()

    old_handler = None
    if arm_os_hard_watchdog:
        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise Gate2SafeError("ERR_WALLCLOCK_HARD_ABORT")
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    conn = None
    resp = None
    post_sent = False
    observed_status: Optional[int] = None
    bytes_read = 0
    deadline = clock_fn() + total_budget_s
    start_utc = _default_now_utc()
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        rem = deadline - clock_fn()
        if rem <= 0.0:
            raise Gate2SafeError("ERR_WALLCLOCK_BUDGET_EXCEEDED")
        conn = conn_factory(LOCKED_PROXY_HOST, LOCKED_PROXY_PORT, timeout=min(LOCKED_SOCKET_TIMEOUT_S, rem), context=ctx)
        conn.set_tunnel(LOCKED_GRAPHQL_HOST, 443, headers={"Host": f"{LOCKED_GRAPHQL_HOST}:443"})
        headers = {
            "Host": LOCKED_GRAPHQL_HOST,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Content-Length": str(len(req_bytes)),
            "Connection": "close",
            "User-Agent": LOCKED_USER_AGENT,
        }
        conn.request("POST", LOCKED_GRAPHQL_PATH, body=req_bytes, headers=headers)
        post_sent = True
        resp = conn.getresponse()
        observed_status = int(resp.status)
        if 300 <= observed_status < 400:
            raise Gate2SafeError("ERR_HTTP_REDIRECT_FORBIDDEN")
        if observed_status != 200:
            raise Gate2SafeError("ERR_HTTP_NON_200")
        ct = (resp.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            raise Gate2SafeError("ERR_UNEXPECTED_CONTENT_TYPE")
        cl_h = resp.getheader("Content-Length")
        exp_len: Optional[int] = None
        if cl_h is not None:
            exp_len = int(cl_h.strip())
            if exp_len < 0 or exp_len > LOCKED_MAX_RESPONSE_BYTES:
                raise Gate2SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP")
        buf = bytearray()
        while True:
            if deadline - clock_fn() <= 0.0:
                raise Gate2SafeError("ERR_WALLCLOCK_BUDGET_EXCEEDED")
            step = min(LOCKED_STREAM_CHUNK_BYTES, max(1, LOCKED_MAX_RESPONSE_BYTES - len(buf) + 1))
            chunk = resp.read(step)
            if chunk:
                if type(chunk) is not bytes:
                    raise Gate2SafeError("ERR_STREAM_READ_FAILED")
                bytes_read += len(chunk)
            if deadline - clock_fn() <= 0.0:
                raise Gate2SafeError("ERR_WALLCLOCK_BUDGET_EXCEEDED")
            if not chunk:
                break
            if len(buf) + len(chunk) > LOCKED_MAX_RESPONSE_BYTES:
                raise Gate2SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP")
            buf.extend(chunk)
        raw_bytes = bytes(buf)
        if exp_len is not None and len(raw_bytes) != exp_len:
            raise Gate2SafeError("ERR_TRUNCATED_OR_LENGTH_MISMATCH")
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        parsed = strict_json_loads(raw_bytes)
        validate_strict_schema(parsed, RAW_BLIND12_SCHEMA)
        targets = verify_and_extract_blind_entries(parsed["data"]["entries"], anchors_by_id, ordered_ids)
        return {
            "schema": "phase5_card5_gate2_blind12_verified_sequences_v1",
            "overall_pass": True,
            "error_code": "OK",
            "raw_http_response_persisted": False,
            "zero_coordinates_or_refs_in_schema": True,
            "query_sha256": FROZEN_GATE2_BLIND12_QUERY_SHA256,
            "request_bytes_len": len(req_bytes),
            "request_sha256": req_sha,
            "post_sent": post_sent,
            "http_status": observed_status,
            "response_bytes_len": len(raw_bytes),
            "response_raw_sha256": raw_sha,
            "fetch_utc": start_utc,
            "n_targets": len(targets),
            "targets": targets,
        }
    except Gate2SafeError as e:
        e.http_status = observed_status
        e.post_sent = post_sent
        e.bytes_read = bytes_read
        raise
    except ConnectionRefusedError as e:
        raise Gate2SafeError("ERR_PROXY_UNAVAILABLE") from e
    except TimeoutError as e:
        raise Gate2SafeError("ERR_REQUEST_TIMEOUT") from e
    except ssl.SSLError as e:
        raise Gate2SafeError("ERR_TLS_VERIFICATION_FAILED") from e
    except (http.client.HTTPException, OSError) as e:
        raise Gate2SafeError("ERR_TRANSPORT_IO_FAILED") from e
    finally:
        if resp is not None:
            try:
                resp.close()
            except (OSError, http.client.HTTPException):
                pass
        if conn is not None:
            try:
                conn.close()
            except (OSError, http.client.HTTPException):
                pass
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


# =============================================================================
# 4. PURE DETERMINISTIC AFFINE-GAP GLOBAL NEEDLEMAN-WUNSCH FOR RNA (§226.2.3)
# =============================================================================
def rna_global_nw_affine_exact(
    seq1: str,
    seq2: str,
    *,
    match: int = LOCKED_RNA_NW_MATCH,
    mismatch: int = LOCKED_RNA_NW_MISMATCH,
    gap_open: int = LOCKED_RNA_NW_GAP_OPEN,
    gap_extend: int = LOCKED_RNA_NW_GAP_EXTEND,
) -> Dict[str, Any]:
    """Order-invariant deterministic affine-gap global Needleman-Wunsch (Gotoh) alignment.

    Canonicalizes pair order as (a, b) = (seq1, seq2) if seq1 <= seq2 else (seq2, seq1)
    so NW(s1, s2) and NW(s2, s1) yield strictly identical scores, identity, and coverages!
    Gap of length k >= 1 has penalty `gap_open + (k - 1) * gap_extend` (full global end gaps penalized).
    Deterministic tie-breaking priority at every cell: M (diag) > IX (up, gap in b) > IY (left, gap in a).
    """
    if not seq1 or not seq2:
        raise Gate2SafeError("ERR_RNA_NW_EMPTY_SEQ")
    swapped = seq1 > seq2
    a, b = (seq2, seq1) if swapped else (seq1, seq2)
    n, m = len(a), len(b)
    NEG = -10**12

    # State 0 = M (match/mismatch), 1 = IX (gap in b, advancing i), 2 = IY (gap in a, advancing j)
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    IX = [[NEG] * (m + 1) for _ in range(n + 1)]
    IY = [[NEG] * (m + 1) for _ in range(n + 1)]
    # Traceback matrices store predecessor state (0, 1, or 2)
    tb_M = [[0] * (m + 1) for _ in range(n + 1)]
    tb_IX = [[0] * (m + 1) for _ in range(n + 1)]
    tb_IY = [[0] * (m + 1) for _ in range(n + 1)]

    M[0][0] = 0
    for i in range(1, n + 1):
        IX[i][0] = gap_open + (i - 1) * gap_extend
        tb_IX[i][0] = 0 if i == 1 else 1
    for j in range(1, m + 1):
        IY[0][j] = gap_open + (j - 1) * gap_extend
        tb_IY[0][j] = 0 if j == 1 else 2

    for i in range(1, n + 1):
        ai = a[i - 1]
        M_i, M_prev = M[i], M[i - 1]
        IX_i, IX_prev = IX[i], IX[i - 1]
        IY_i, IY_prev = IY[i], IY[i - 1]
        tbM_i, tbIX_i, tbIY_i = tb_M[i], tb_IX[i], tb_IY[i]
        for j in range(1, m + 1):
            # M[i][j]: diag from (i-1, j-1) — priority M > IX > IY
            s_diag = match if ai == b[j - 1] else mismatch
            v0, v1, v2 = M_prev[j - 1], IX_prev[j - 1], IY_prev[j - 1]
            if v0 >= v1 and v0 >= v2:
                M_i[j] = v0 + s_diag
                tbM_i[j] = 0
            elif v1 >= v2:
                M_i[j] = v1 + s_diag
                tbM_i[j] = 1
            else:
                M_i[j] = v2 + s_diag
                tbM_i[j] = 2

            # IX[i][j]: up from (i-1, j) — priority M(open) > IX(extend) > IY(open)
            u0 = M_prev[j] + gap_open
            u1 = IX_prev[j] + gap_extend
            u2 = IY_prev[j] + gap_open
            if u0 >= u1 and u0 >= u2:
                IX_i[j] = u0
                tbIX_i[j] = 0
            elif u1 >= u2:
                IX_i[j] = u1
                tbIX_i[j] = 1
            else:
                IX_i[j] = u2
                tbIX_i[j] = 2

            # IY[i][j]: left from (i, j-1) — priority M(open) > IX(open) > IY(extend)
            l0 = M_i[j - 1] + gap_open
            l1 = IX_i[j - 1] + gap_open
            l2 = IY_i[j - 1] + gap_extend
            if l0 >= l1 and l0 >= l2:
                IY_i[j] = l0
                tbIY_i[j] = 0
            elif l1 >= l2:
                IY_i[j] = l1
                tbIY_i[j] = 1
            else:
                IY_i[j] = l2
                tbIY_i[j] = 2

    # End state tie-break: M > IX > IY
    f0, f1, f2 = M[n][m], IX[n][m], IY[n][m]
    if f0 >= f1 and f0 >= f2:
        state, best_score = 0, f0
    elif f1 >= f2:
        state, best_score = 1, f1
    else:
        state, best_score = 2, f2

    # Traceback
    aln_cols = 0
    exact_matches = 0
    paired_cols = 0
    i, j = n, m
    while i > 0 or j > 0:
        if state == 0:
            prev = tb_M[i][j]
            aln_cols += 1
            paired_cols += 1
            if a[i - 1] == b[j - 1]:
                exact_matches += 1
            i -= 1
            j -= 1
            state = prev
        elif state == 1:
            prev = tb_IX[i][j]
            aln_cols += 1
            i -= 1
            state = prev
        else:
            prev = tb_IY[i][j]
            aln_cols += 1
            j -= 1
            state = prev

    ident = exact_matches / aln_cols
    cov_a = paired_cols / n
    cov_b = paired_cols / m
    cov1, cov2 = (cov_b, cov_a) if swapped else (cov_a, cov_b)
    qualifies = (
        ident >= LOCKED_RNA_MIN_IDENT_WITH_GAPS
        and cov1 >= LOCKED_RNA_MIN_COV
        and cov2 >= LOCKED_RNA_MIN_COV
    )
    return {
        "score": int(best_score),
        "aln_cols_with_gaps": int(aln_cols),
        "exact_matches": int(exact_matches),
        "paired_nongap_cols": int(paired_cols),
        "identity_with_gaps": round(ident, 8),
        "cov_1": round(cov1, 8),
        "cov_2": round(cov2, 8),
        "edge_qualifies": bool(qualifies),
    }


# =============================================================================
# 5. DETERMINISTIC MMSEQS2 PROTEIN EDGE RUNNER & CMSCAN RFAM PARSER (§226.2.3)
# =============================================================================
def run_mmseqs2_protein_edges(
    prot_seqs_by_id: Dict[str, str],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_mmseqs_sha256: str = PINNED_MMSEQS_SHA256,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Run single-threaded deterministic MMseqs2 pairwise search over enrolled protein sequences ONLY."""
    if _sha256_file(mmseqs_bin) != expected_mmseqs_sha256.lower():
        raise Gate2SafeError("ERR_MMSEQS_BINARY_SHA_MISMATCH")
    if len(prot_seqs_by_id) == 0:
        return {}

    td = Path(tempfile.mkdtemp(prefix="g2_mmseqs_"))
    try:
        fa = td / "prots.fa"
        lines: List[str] = []
        for pid in sorted(prot_seqs_by_id.keys()):
            lines.append(f">{pid}\n{prot_seqs_by_id[pid]}\n")
        fa.write_text("".join(lines), encoding="utf-8")

        out_tsv = td / "res.tsv"
        tmp_sub = td / "tmp"
        tmp_sub.mkdir()
        cmd = [
            str(mmseqs_bin), "easy-search", str(fa), str(fa), str(out_tsv), str(tmp_sub),
            "--threads", "1",
            "-s", LOCKED_MMSEQS_SENSITIVITY,
            "-e", LOCKED_MMSEQS_SEARCH_EVALUE,
            "--max-seqs", LOCKED_MMSEQS_MAX_SEQS,
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise Gate2SafeError("ERR_MMSEQS_EXECUTION_FAILED")

        # Parse all directed hits with deterministic tie-breaking
        best_dir: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for line in out_tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 12:
                raise Gate2SafeError("ERR_MMSEQS_TSV_FORMAT")
            q, t = parts[0], parts[1]
            if q == t:
                continue
            fident = float(parts[2])
            alnlen = int(parts[3])
            qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
            tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
            evalue = float(parts[10])
            bits = float(parts[11])
            qcov = (qend - qstart + 1) / qlen
            tcov = (tend - tstart + 1) / tlen
            qual = (
                fident >= LOCKED_PROT_MIN_FIDENT
                and qcov >= LOCKED_PROT_MIN_COV
                and tcov >= LOCKED_PROT_MIN_COV
                and evalue <= LOCKED_PROT_MAX_EVALUE
            )
            rank_key = (-bits, evalue, -fident, qstart, qend, tstart, tend)
            cur = best_dir.get((q, t))
            if cur is None or rank_key < cur["_rank_key"]:
                best_dir[(q, t)] = {
                    "_rank_key": rank_key,
                    "fident": round(fident, 8),
                    "alnlen": alnlen,
                    "qcov": round(qcov, 8),
                    "tcov": round(tcov, 8),
                    "evalue": evalue,
                    "bits": bits,
                    "qualifies": qual,
                }
        for v in best_dir.values():
            v.pop("_rank_key", None)
        return best_dir
    finally:
        shutil.rmtree(td, ignore_errors=True)


def parse_cmscan_rfam_tblout(tbl_text: str, query_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Parse Infernal cmscan --tblout (fmt 1) cleanly into per-query Rfam accession sets (GA-threshold hits)."""
    hits_by_q: Dict[str, Set[str]] = {q: set() for q in query_ids}
    for line in tbl_text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 3:
            continue
        acc = toks[1]
        qname = toks[2]
        if qname in hits_by_q and _RE_RFAM_ACC.fullmatch(acc):
            hits_by_q[qname].add(acc)
    out: Dict[str, Dict[str, Any]] = {}
    for q in query_ids:
        accs = sorted(hits_by_q[q])
        out[q] = {
            "status": "RFAM_HIT_NONEMPTY" if accs else "RFAM_CONFIRMED_ZERO_HITS",
            "rfam_accessions": accs,
        }
    return out


# =============================================================================
# 6. TRANSITIVE UNION GRAPH + EXACT RATIONAL CLUSTER WEIGHTS (§226.2.3)
# =============================================================================
def build_homology_cluster_graph_and_weights(
    enrolled_targets: Sequence[Dict[str, Any]],
    prot_dir_hits: Dict[Tuple[str, str], Dict[str, Any]],
    rfam_by_rna_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Build strictly within-track transitive homology & Rfam union graph and exact Fraction(1, G*n_g) weights.

    Historical nodes NEVER enter or bridge this graph. Release dates NEVER create edges.
    """
    n_enr = len(enrolled_targets)
    if n_enr == 0:
        return {
            "n_enrolled": 0,
            "n_pairs": 0,
            "G_components": 0,
            "estimand_status": "NO_ESTIMAND",
            "cross_cluster_robustness_status": "NO_ESTIMAND",
            "max_cluster_share": None,
            "components": [],
            "weights_by_pdb_id": {},
            "pair_evidence": [],
            "historical_cross_edge_ledger": {
                "never_bridges_main_cohort_graph": True,
                "within_56_homology_status": "HOMOLOGY_UNKNOWN_HASH_ONLY_IN_ENRICH56",
                "out_of_scope_homology_status": "UNKNOWN",
            },
        }

    # Deterministic ordering by (initial_release_utc, pdb_id)
    ordered = sorted(enrolled_targets, key=lambda t: (t["initial_release_utc"], t["pdb_id"]))
    ids = [t["pdb_id"] for t in ordered]
    by_id = {t["pdb_id"]: t for t in ordered}

    adj: Dict[str, Set[str]] = {cid: set() for cid in ids}
    pair_evidence: List[Dict[str, Any]] = []

    for i in range(n_enr):
        for j in range(i + 1, n_enr):
            a_id, b_id = ids[i], ids[j]
            ta, tb = by_id[a_id], by_id[b_id]

            # All same-polymer-type chain pairs across (ta, tb)
            p_a = [e for e in ta["entities"] if e["norm_poly_type"] == "proteinChain"]
            p_b = [e for e in tb["entities"] if e["norm_poly_type"] == "proteinChain"]
            r_a = [e for e in ta["entities"] if e["norm_poly_type"] == "rnaSequence"]
            r_b = [e for e in tb["entities"] if e["norm_poly_type"] == "rnaSequence"]

            prot_edge = False
            prot_details: List[Dict[str, Any]] = []
            for ea in p_a:
                for eb in p_b:
                    ka = f"{a_id}|E{ea['entity_id']}"
                    kb = f"{b_id}|E{eb['entity_id']}"
                    if ea["canonical_seq"] == eb["canonical_seq"]:
                        prot_edge = True
                        prot_details.append({"pair": [ka, kb], "exact_identical_seq": True, "qualifies": True})
                    else:
                        h_ab = prot_dir_hits.get((ka, kb))
                        h_ba = prot_dir_hits.get((kb, ka))
                        q_ab = bool(h_ab and h_ab["qualifies"])
                        q_ba = bool(h_ba and h_ba["qualifies"])
                        if q_ab or q_ba:
                            prot_edge = True
                        prot_details.append({"pair": [ka, kb], "a_to_b": h_ab, "b_to_a": h_ba, "qualifies": (q_ab or q_ba)})

            rna_edge = False
            rna_details: List[Dict[str, Any]] = []
            rfam_edge = False
            rfam_shared: Set[str] = set()
            rfam_pair_statuses: List[str] = []
            for ea in r_a:
                for eb in r_b:
                    ka = f"{a_id}|E{ea['entity_id']}"
                    kb = f"{b_id}|E{eb['entity_id']}"
                    nw = rna_global_nw_affine_exact(ea["canonical_seq"], eb["canonical_seq"])
                    if nw["edge_qualifies"]:
                        rna_edge = True
                    rna_details.append({"pair": [ka, kb], **nw})
                    ra = rfam_by_rna_key.get(ka, {"status": "RFAM_SEARCH_FAILED_UNKNOWN", "rfam_accessions": []})
                    rb = rfam_by_rna_key.get(kb, {"status": "RFAM_SEARCH_FAILED_UNKNOWN", "rfam_accessions": []})
                    rfam_pair_statuses.append(f"{ra['status']}|{rb['status']}")
                    sh = set(ra["rfam_accessions"]).intersection(set(rb["rfam_accessions"]))
                    if sh:
                        rfam_edge = True
                        rfam_shared.update(sh)

            union_edge = prot_edge or rna_edge or rfam_edge
            if union_edge:
                adj[a_id].add(b_id)
                adj[b_id].add(a_id)

            pair_evidence.append({
                "pair": [a_id, b_id],
                "union_edge": union_edge,
                "protein_edge": prot_edge,
                "rna_nw_edge": rna_edge,
                "rfam_family_edge": rfam_edge,
                "shared_rfam_accessions": sorted(rfam_shared),
                "rfam_pair_statuses": sorted(set(rfam_pair_statuses)),
                "protein_details": prot_details,
                "rna_nw_details": rna_details,
            })

    # Connected components (deterministic BFS, sorted by earliest (initial_release_utc, pdb_id))
    visited: Set[str] = set()
    raw_comps: List[List[str]] = []
    for cid in ids:
        if cid in visited:
            continue
        comp: List[str] = []
        q = [cid]
        visited.add(cid)
        while q:
            cur = q.pop(0)
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comp.sort(key=lambda x: (by_id[x]["initial_release_utc"], x))
        raw_comps.append(comp)
    raw_comps.sort(key=lambda c: (by_id[c[0]]["initial_release_utc"], c[0]))

    G = len(raw_comps)
    components_out: List[Dict[str, Any]] = []
    weights_by_id: Dict[str, Dict[str, Any]] = {}
    total_frac = fractions.Fraction(0, 1)

    for g_idx, members in enumerate(raw_comps, start=1):
        n_g = len(members)
        w_frac = fractions.Fraction(1, G * n_g)
        c_sum = fractions.Fraction(0, 1)
        for m in members:
            c_sum += w_frac
            total_frac += w_frac
            weights_by_id[m] = {
                "opaque_target_id": by_id[m]["opaque_target_id"],
                "component_id": f"C{g_idx:02d}",
                "component_size_ng": n_g,
                "G_components": G,
                "weight_rational": f"{w_frac.numerator}/{w_frac.denominator}",
                "weight_num": w_frac.numerator,
                "weight_den": w_frac.denominator,
                "weight_float64": float(w_frac),
            }
        assert c_sum == fractions.Fraction(1, G), f"Cluster sum {c_sum} != 1/{G}"
        components_out.append({
            "component_id": f"C{g_idx:02d}",
            "size_ng": n_g,
            "representative_pdb_id": members[0],
            "representative_release_utc": by_id[members[0]]["initial_release_utc"],
            "member_pdb_ids": members,
            "cluster_weight_sum_rational": f"{c_sum.numerator}/{c_sum.denominator}",
        })

    assert total_frac == fractions.Fraction(1, 1), f"Total weight sum {total_frac} != 1"
    max_ng = max(len(c) for c in raw_comps)
    return {
        "n_enrolled": n_enr,
        "n_pairs": len(pair_evidence),
        "G_components": G,
        "estimand_status": "CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3",
        "cross_cluster_robustness_status": "ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE" if G == 1 else "MULTI_CLUSTER_COMPONENT_GRAPH_NOT_PROVEN_INDEPENDENCE",
        "max_cluster_share_rational": f"{max_ng}/{n_enr}",
        "max_cluster_share_float64": round(max_ng / n_enr, 8),
        "weight_sum_check_exact_one": True,
        "components": components_out,
        "weights_by_pdb_id": weights_by_id,
        "pair_evidence": pair_evidence,
        "historical_cross_edge_ledger": {
            "never_bridges_main_cohort_graph": True,
            "within_56_homology_status": "HOMOLOGY_UNKNOWN_HASH_ONLY_IN_ENRICH56",
            "out_of_scope_homology_status": "UNKNOWN",
        },
    }


# =============================================================================
# 7. ATOMIC OS.LINK VERIFIED WRITER
# =============================================================================
def write_json_atomic_verified(out_path: Path, obj: Dict[str, Any]) -> str:
    if out_path.exists() or out_path.is_symlink():
        raise Gate2SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gate2_blind_v1_", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    linked = False
    try:
        view = memoryview(payload)
        w = 0
        while w < len(payload):
            n = os.write(fd, bytes(view[w:]))
            if n <= 0:
                raise Gate2SafeError("ERR_ATOMIC_WRITE_FAILED")
            w += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.link(str(tmp_path), str(out_path))
        linked = True
        tmp_path.unlink()
        if hashlib.sha256(out_path.read_bytes()).hexdigest() != expected_sha:
            raise Gate2SafeError("ERR_ATOMIC_FINAL_VERIFY_MISMATCH")
        return expected_sha
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if linked and out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        raise


# =============================================================================
# 8. COMPREHENSIVE OFFLINE MOCK SELF-TEST (ZERO REAL SEQUENCES / ZERO NETWORK)
# =============================================================================
def run_mock_self_test() -> Dict[str, Any]:
    _block_network_for_offline_mode()
    uid, gid = os.geteuid(), os.getegid()
    net_blocked = False
    try:
        socket.socket()
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    assert net_blocked

    # 1. Verify REAL Gate 1 frozen anchors cleanly (metadata/hashes ONLY — zero real sequences exist in Gate 1!)
    g1_anc = load_and_verify_gate1_enrolled12_anchors()
    assert g1_anc["enrolled12_ids_sha256"] == PINNED_ENROLLED12_IDS_SHA256
    assert g1_anc["enrolled12_bindings_sha256"] == PINNED_ENROLLED12_BINDINGS_SHA256

    # 2. Build synthetic 12-target cohort (testing whitespace wrapping, reversed response order, multi-copy 2P+3R BA1!)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    synth_ids = [f"9M{i:02d}" for i in range(12)]
    synth_anchors: Dict[str, Dict[str, Any]] = {}
    synth_raw_entries: List[Dict[str, Any]] = []
    for idx, cid in enumerate(synth_ids):
        # Multi-copy BA1 on idx==2: c_p=2, c_r=3!
        cp = 2 if idx == 2 else 1
        cr = 3 if idx == 2 else 1
        # Distinct synthetic proteins (length 40) and RNAs (length 24) via SHA-256 bytes so no accidental pairwise >= 80%!
        p_dig = hashlib.sha256(f"synth_prot_v1_{idx}".encode()).digest() + hashlib.sha256(f"synth_prot_v1b_{idx}".encode()).digest()
        r_dig = hashlib.sha256(f"synth_rna_v1_{idx}".encode()).digest()
        p_clean = "".join(aas[p_dig[k] % 20] for k in range(40))
        r_clean = "".join("ACGU"[r_dig[k] % 4] for k in range(24))
        p_wrapped = f"\x09{p_clean[:10]}\x0b\x0c{p_clean[10:25]}\x0d\x0a{p_clean[25:]}\x20" if idx == 0 else p_clean
        r_wrapped = f"\x20{r_clean[:8]}\x0a{r_clean[8:16]}\x0d\x09{r_clean[16:]}" if idx == 0 else r_clean
        p_sha = hashlib.sha256(p_clean.encode()).hexdigest()
        r_sha = hashlib.sha256(r_clean.encode()).hexdigest()
        ms = sorted([["proteinChain", p_sha, cp], ["rnaSequence", r_sha, cr]])
        csig = hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest()
        rel_day = "2025-12-17T00:00:00Z" if idx < 8 else ("2026-01-14T00:00:00Z" if idx < 10 else "2026-01-21T00:00:00Z")
        rev_b = ["REL", rel_day, rel_day, 1, 0]
        synth_anchors[cid] = {
            "opaque_target_id": f"T{idx + 1:02d}",
            "pdb_id": cid,
            "initial_release_utc": rel_day,
            "revision_binding": rev_b,
            "ba1_proof_mode": "PROVEN_UNIQUE_1P_1R_ENTITIES",
            "total_ba1_len": cp * len(p_clean) + cr * len(r_clean),
            "composition_sig_sha256": csig,
        }
        synth_raw_entries.append({
            "rcsb_id": cid,
            "rcsb_entry_container_identifiers": {"entry_id": cid, "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
            "pdbx_database_status": {"status_code": "REL"},
            "rcsb_accession_info": {"initial_release_date": rel_day, "revision_date": rel_day, "major_revision": 1, "minor_revision": 0},
            "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
                "polymer_entity_count": 2, "polymer_entity_instance_count": cp + cr,
                "polymer_entity_instance_count_protein": cp, "polymer_entity_instance_count_RNA": cr,
                "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0,
            }}],
            "polymer_entities": [
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "asym_ids": ["A"]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": p_wrapped, "pdbx_seq_one_letter_code_can": p_wrapped}},
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2", "asym_ids": ["B"]}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": r_wrapped, "pdbx_seq_one_letter_code_can": r_wrapped}},
            ],
        })

    # Reversed response order via fake Clash server -> MUST pass & verify exact multi-copy 2P+3R weighted length!
    rev_body = json.dumps({"data": {"entries": list(reversed(synth_raw_entries))}}).encode("utf-8")
    good_env = {
        "HTTP_PROXY": LOCKED_PROXY_URL, "HTTPS_PROXY": LOCKED_PROXY_URL,
        "http_proxy": LOCKED_PROXY_URL, "https_proxy": LOCKED_PROXY_URL,
        "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
    }

    def _mk_conn(body_bytes: bytes):
        class _R:
            def __init__(self) -> None:
                self.status = 200
                self._b = body_bytes
            def getheader(self, k: str, d: Any = None) -> Any:
                if k.lower() == "content-type":
                    return "application/json"
                if k.lower() == "content-length":
                    return str(len(body_bytes))
                return d
            def read(self, n: int) -> bytes:
                out, self._b = self._b[:n], self._b[n:]
                return out
            def close(self) -> None:
                pass
        class _C:
            def __init__(self, *a: Any, **kw: Any) -> None:
                pass
            def set_tunnel(self, *a: Any, **kw: Any) -> None:
                pass
            def request(self, *a: Any, **kw: Any) -> None:
                pass
            def getresponse(self) -> _R:
                return _R()
            def close(self) -> None:
                pass
        return _C

    res_ok = fetch_blind12_via_clash_single_shot(
        conn_factory=_mk_conn(rev_body), env=good_env, ordered_ids=synth_ids, anchors_by_id=synth_anchors, arm_os_hard_watchdog=False,
    )
    assert res_ok["overall_pass"] is True and res_ok["n_targets"] == 12
    assert res_ok["targets"][2]["ba1_protein_instances"] == 2 and res_ok["targets"][2]["ba1_rna_instances"] == 3
    assert res_ok["targets"][2]["total_ba1_len"] == 2 * 40 + 3 * 24

    # 3. Exact individual negative tests on blind sequence verification (§226.2.1–226.2.2)
    def _expect_err(mut_fn: Callable[[List[Dict[str, Any]], Dict[str, Dict[str, Any]]], None], exp_code: str) -> str:
        ents_c = json.loads(json.dumps(synth_raw_entries))
        anc_c = json.loads(json.dumps(synth_anchors))
        mut_fn(ents_c, anc_c)
        body_c = json.dumps({"data": {"entries": ents_c}}).encode("utf-8")
        try:
            fetch_blind12_via_clash_single_shot(conn_factory=_mk_conn(body_c), env=good_env, ordered_ids=synth_ids, anchors_by_id=anc_c, arm_os_hard_watchdog=False)
            raise AssertionError(f"Expected {exp_code}")
        except Gate2SafeError as e:
            assert e.code == exp_code, f"Expected {exp_code}, got {e.code}"
            return e.code

    neg_fetch = {
        "revision_drift": _expect_err(lambda es, ac: es[0]["rcsb_accession_info"].__setitem__("minor_revision", 9), "ERR_GATE2_REVISION_DRIFT"),
        "comp_sig_mismatch": _expect_err(lambda es, ac: es[1]["polymer_entities"][0]["entity_poly"].__setitem__("pdbx_seq_one_letter_code", "A" * 40) or es[1]["polymer_entities"][0]["entity_poly"].__setitem__("pdbx_seq_one_letter_code_can", "A" * 40), "ERR_GATE2_COMPOSITION_SIG_MISMATCH"),
        "weighted_len_mismatch": _expect_err(lambda es, ac: ac["9M02"].__setitem__("total_ba1_len", 999), "ERR_GATE2_TOTAL_LEN_MISMATCH"),
        "ba1_dna_nonzero": _expect_err(lambda es, ac: es[0]["assemblies"][0]["rcsb_assembly_info"].__setitem__("polymer_entity_instance_count_DNA", 1), "ERR_GATE2_BA1_UNPROVEN_OR_INVALID"),
        "missing_id": _expect_err(lambda es, ac: es.pop(), "ERR_GATE2_ID_SET_MISMATCH"),
        "forbidden_key": _expect_err(lambda es, ac: es[0].__setitem__("coordinates", []), "ERR_FORBIDDEN_KEY_IN_PAYLOAD"),
        "noncanonical_seq": _expect_err(lambda es, ac: es[0]["polymer_entities"][0]["entity_poly"].__setitem__("pdbx_seq_one_letter_code", "X" * 40) or es[0]["polymer_entities"][0]["entity_poly"].__setitem__("pdbx_seq_one_letter_code_can", "X" * 40), "ERR_GATE2_NONCANONICAL_OR_MISSING_SEQ"),
    }

    # 4. Real openfold3/bin/mmseqs binary smoke test on tiny synthetic 4-protein FASTA (ZERO real data!)
    p_base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
    p_hom = p_base[:10] + "A" * 10 + p_base[20:]  # ~97% identity, 100% coverage!
    p_unrel1 = ("DEFGHIKLMNPQRSTVWYAC" * 15)[:180]
    p_unrel2 = ("WYWYWYQQQQCCCCNNNNMM" * 9)[:180]
    mm_hits = run_mmseqs2_protein_edges({"P1": p_base, "P2": p_hom, "P3": p_unrel1, "P4": p_unrel2})
    assert mm_hits[("P1", "P2")]["qualifies"] is True and mm_hits[("P2", "P1")]["qualifies"] is True
    assert ("P1", "P3") not in mm_hits or mm_hits[("P1", "P3")]["qualifies"] is False

    # 5. Pure deterministic RNA global NW symmetry, identity & boundary checks
    r1 = "GGGCUAGCUAGCUAGCUAGCUAGC"  # 24 nt
    r2 = "GGGCUAGCUAGCUAGCUAGCAAAA"  # 21/24 = 0.875 >= 0.80
    r3 = "GGGCUAGCUAGCUAGCAAAAAAAA"  # 18/24 = 0.750 < 0.80
    nw_12 = rna_global_nw_affine_exact(r1, r2)
    nw_21 = rna_global_nw_affine_exact(r2, r1)
    assert nw_12 == nw_21 and nw_12["edge_qualifies"] is True
    nw_13 = rna_global_nw_affine_exact(r1, r3)
    assert nw_13["edge_qualifies"] is False

    # 6. cmscan --tblout parser check
    tbl_mock = "# comment\nU1  RF00003  9M00|E2  -  cm  1  24  1  24  +  no  1  0.5  0.0  45.2  1.2e-10  !  -\n"
    rfam_parsed = parse_cmscan_rfam_tblout(tbl_mock, ["9M00|E2", "9M01|E2"])
    assert rfam_parsed["9M00|E2"] == {"status": "RFAM_HIT_NONEMPTY", "rfam_accessions": ["RF00003"]}
    assert rfam_parsed["9M01|E2"] == {"status": "RFAM_CONFIRMED_ZERO_HITS", "rfam_accessions": []}

    # 7. Graph & exact rational weight regressions: G=0, G=1, G=3 (8+2+2), G=12, transitive bridge, same-date no edge!
    g_empty = build_homology_cluster_graph_and_weights([], {}, {})
    assert g_empty["G_components"] == 0 and g_empty["estimand_status"] == "NO_ESTIMAND"

    # G=12 (same release date 2025-12-17 for 8 entries WITHOUT sequence/Rfam edge MUST stay 12 separate components!)
    rfam_none = {f"{t['pdb_id']}|E2": {"status": "RFAM_CONFIRMED_ZERO_HITS", "rfam_accessions": []} for t in res_ok["targets"]}
    g12 = build_homology_cluster_graph_and_weights(res_ok["targets"], {}, rfam_none)
    assert g12["G_components"] == 12 and g12["n_pairs"] == 66
    assert all(w["weight_rational"] == "1/12" for w in g12["weights_by_pdb_id"].values())

    # G=3 (uneven 8 + 2 + 2 via protein chain + transitive Rfam edge: 0..6 prot chain, 6..7 Rfam edge -> size 8; 8..9 prot -> size 2; 10..11 Rfam -> size 2)
    dir_822: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for k in range(6):
        dir_822[(f"9M{k:02d}|E1", f"9M{k + 1:02d}|E1")] = {"fident": 0.9, "alnlen": 40, "qcov": 1.0, "tcov": 1.0, "evalue": 1e-20, "bits": 80.0, "qualifies": True}
    dir_822[("9M08|E1", "9M09|E1")] = {"fident": 0.5, "alnlen": 38, "qcov": 0.95, "tcov": 0.95, "evalue": 1e-10, "bits": 50.0, "qualifies": True}
    rfam_822 = dict(rfam_none)
    rfam_822["9M06|E2"] = {"status": "RFAM_HIT_NONEMPTY", "rfam_accessions": ["RF00001"]}
    rfam_822["9M07|E2"] = {"status": "RFAM_HIT_NONEMPTY", "rfam_accessions": ["RF00001"]}
    rfam_822["9M10|E2"] = {"status": "RFAM_HIT_NONEMPTY", "rfam_accessions": ["RF00005"]}
    rfam_822["9M11|E2"] = {"status": "RFAM_HIT_NONEMPTY", "rfam_accessions": ["RF00005"]}
    g3 = build_homology_cluster_graph_and_weights(res_ok["targets"], dir_822, rfam_822)
    assert g3["G_components"] == 3 and [c["size_ng"] for c in g3["components"]] == [8, 2, 2]
    assert g3["weights_by_pdb_id"]["9M00"]["weight_rational"] == "1/24"
    assert g3["weights_by_pdb_id"]["9M08"]["weight_rational"] == "1/6"
    assert g3["weights_by_pdb_id"]["9M10"]["weight_rational"] == "1/6"
    assert g3["max_cluster_share_rational"] == "8/12"

    # G=1 (all connected -> ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE)
    rfam_all1 = {f"{t['pdb_id']}|E2": {"status": "RFAM_HIT_NONEMPTY", "rfam_accessions": ["RF00099"]} for t in res_ok["targets"]}
    g1_comp = build_homology_cluster_graph_and_weights(res_ok["targets"], {}, rfam_all1)
    assert g1_comp["G_components"] == 1 and g1_comp["cross_cluster_robustness_status"] == "ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE"

    return {
        "schema": "phase5_card5_gate2_blind_inputs_mock_audit_v1",
        "runtime": {"uid": uid, "gid": gid, "python": sys.version.split()[0], "network_hard_blocked": net_blocked},
        "pinned_gate1_anchors_verified": {
            "gate1_sha256": g1_anc["gate1_sha256"],
            "enrich56_sha256": g1_anc["enrich56_sha256"],
            "enrolled12_ids_sha256": g1_anc["enrolled12_ids_sha256"],
            "enrolled12_bindings_sha256": g1_anc["enrolled12_bindings_sha256"],
            "frozen_query_sha256": FROZEN_GATE2_BLIND12_QUERY_SHA256,
        },
        "blind_fetch_positive_multicopy_test": {
            "n_targets": res_ok["n_targets"],
            "multicopy_2p_3r_weighted_len": res_ok["targets"][2]["total_ba1_len"],
            "raw_http_response_persisted": res_ok["raw_http_response_persisted"],
        },
        "blind_fetch_negative_tests": neg_fetch,
        "mmseqs2_real_binary_smoke": {
            "mmseqs_sha256": PINNED_MMSEQS_SHA256,
            "p1_p2_qualifies": mm_hits[("P1", "P2")]["qualifies"],
            "p1_p2_fident": mm_hits[("P1", "P2")]["fident"],
            "p1_p3_qualifies": bool(mm_hits.get(("P1", "P3"), {}).get("qualifies", False)),
        },
        "rna_nw_exact_tests": {"sym_equal": nw_12 == nw_21, "above_80_qualifies": nw_12["edge_qualifies"], "below_80_qualifies": nw_13["edge_qualifies"]},
        "graph_and_rational_weight_tests": {
            "g0_estimand": g_empty["estimand_status"],
            "g12_same_date_no_edge_G": g12["G_components"],
            "g12_n_pairs": g12["n_pairs"],
            "g3_sizes": [c["size_ng"] for c in g3["components"]],
            "g3_weights_sample": [g3["weights_by_pdb_id"]["9M00"]["weight_rational"], g3["weights_by_pdb_id"]["9M08"]["weight_rational"], g3["weights_by_pdb_id"]["9M10"]["weight_rational"]],
            "g3_max_share": g3["max_cluster_share_rational"],
            "g1_robustness_status": g1_comp["cross_cluster_robustness_status"],
        },
        "ALL_TESTS_PASS": True,
    }


def run_live_blind12_fetch(expected_script_sha256: str, out_json: Path) -> str:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise Gate2SafeError("ERR_MUST_RUN_AS_NOBODY")
    if _sha256_file(Path(__file__).resolve()) != expected_script_sha256.lower():
        raise Gate2SafeError("ERR_SCRIPT_SELF_SHA_MISMATCH")
    if out_json.exists() or out_json.is_symlink():
        raise Gate2SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    if not out_json.parent.is_dir() or any(out_json.parent.iterdir()):
        raise Gate2SafeError("ERR_LIVE_OUTPUT_DIR_NOT_EMPTY_OR_MISSING")
    anc = load_and_verify_gate1_enrolled12_anchors()
    res = fetch_blind12_via_clash_single_shot(
        conn_factory=http.client.HTTPSConnection,
        env=dict(os.environ),
        ordered_ids=anc["enrolled12_ids"],
        anchors_by_id=anc["anchors_by_id"],
        arm_os_hard_watchdog=True,
    )
    res["gate1_anchors"] = {
        "gate1_sha256": anc["gate1_sha256"],
        "enrich56_sha256": anc["enrich56_sha256"],
        "enrolled12_ids_sha256": anc["enrolled12_ids_sha256"],
        "enrolled12_bindings_sha256": anc["enrolled12_bindings_sha256"],
    }
    return write_json_atomic_verified(out_json, res)


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GATE2_BLIND_V1_ERROR:ERR_INVALID_CLI_ARGS", file=sys.stderr)
        sys.exit(2)


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("GATE2_BLIND_V1_ERROR:ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY", file=sys.stderr)
        sys.exit(2)
    parser = _SafeArgumentParser(add_help=False)
    parser.add_argument("--mock_self_test", action="store_true")
    parser.add_argument("--run_blind12_live", action="store_true")
    parser.add_argument("--confirm_gate2_blind12_clash_only", action="store_true")
    parser.add_argument("--expected_script_sha256", type=str, default=None)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()
    try:
        if args.mock_self_test and args.run_blind12_live:
            raise Gate2SafeError("ERR_MUTUALLY_EXCLUSIVE_MODES")
        if args.mock_self_test:
            res = run_mock_self_test()
            sha = write_json_atomic_verified(Path(args.out_json), res)
            print(f"GATE2_BLIND_V1_MOCK_OK sha256={sha}")
            return
        if args.run_blind12_live:
            if not args.confirm_gate2_blind12_clash_only or not args.expected_script_sha256:
                raise Gate2SafeError("ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED")
            sha = run_live_blind12_fetch(args.expected_script_sha256, Path(args.out_json))
            print(f"GATE2_BLIND_V1_LIVE_OK sha256={sha}")
            return
        raise Gate2SafeError("ERR_NO_MODE_SELECTED")
    except Gate2SafeError as e:
        print(f"GATE2_BLIND_V1_ERROR:{e.code}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
