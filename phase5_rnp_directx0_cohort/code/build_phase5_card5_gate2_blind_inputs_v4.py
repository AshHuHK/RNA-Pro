#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 v4 — Complete Closure of §232 (Anchor-Bound RNA Query Length & Content-SHA
Verification, Diagnostic-Only Graph Core & Bounded Exclusive-Directory Two-File Publish Semantics).

Supersedes v3 (7ffbfac8, retained untouched) by closing ALL Codex #1 §232.2 findings:
1. Formal 12-node graph freeze (`freeze_track2_12node_cluster_graph`) derives the exact expected RNA
   entity keyset, lengths, and canonical sequence SHA-256 digests from anchor-verified enrolled targets:
   rejects extra unexpected query keys, mismatched/missing `stdout_query_len_verified` (e.g. L=16 vs L=24),
   and equal-length stale query results via execution-side `query_seq_sha256`!
2. Private `_build_graph_core` NEVER emits `CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3` (diagnostic-only);
   formal frozen status is granted EXCLUSIVELY by `freeze_track2_12node_cluster_graph` after full 12-node
   anchor, protein-DB, RNA-query, and 66-pair verification!
3. Precisely bounds two-file publish semantics to sequential per-file `os.link()` + caught-exception
   rollback inside an exclusive `0700` directory (outer `0:0` wrapper verifies & freezes only on rc=0).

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

BASE_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
PINNED_GATE1_PATH = BASE_DIR / "live_gate1_v6_out" / "gate1_full_window_live_v6_nobody.json"
PINNED_GATE1_SHA256 = "b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff"
PINNED_ENRICH56_PATH = BASE_DIR / "live_enrich56_v4_out" / "exposed56_enrichment_live_v4_nobody.json"
PINNED_ENRICH56_SHA256 = "79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f"
PINNED_TAX_LEDGER_PATH = BASE_DIR / "gate1_ncbi_taxonomy_provenance_ledger.json"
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
_RE_OPAQUE_TID = re.compile(r"^T[0-9]{2}$")
_RE_ISO_DATE = re.compile(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b")
_RE_CMSCAN_QUERY = re.compile(r"^Query:\s+(\S+)\s+\[L=(\d+)\]\s*$")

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

VALID_RFAM_STATUSES: Set[str] = {"RFAM_HIT_NONEMPTY", "RFAM_CONFIRMED_ZERO_HITS", "RFAM_SEARCH_FAILED_UNKNOWN"}


class Gate2SafeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
        self.http_status: Optional[int] = None
        self.post_sent: bool = False
        self.write_started: bool = False
        self.post_sent_utc: Optional[str] = None
        self.bytes_read: int = 0


def _block_network_for_offline_mode() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_BLIND_INPUTS_V3_OFFLINE_MODE")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_BLIND_INPUTS_V3_OFFLINE_MODE")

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


def _check_deadline(deadline: float, clock_fn: Callable[[], float]) -> float:
    rem = deadline - clock_fn()
    if rem <= 0.0:
        raise Gate2SafeError("ERR_WALLCLOCK_BUDGET_EXCEEDED")
    return rem


def compute_complex_comp_sig_and_len(entities: Sequence[Dict[str, Any]]) -> Tuple[str, int]:
    """Recompute exact canonical-key-collapsed composition_sig_sha256 & weighted total_ba1_len."""
    collapsed: Dict[Tuple[str, str], int] = {}
    weighted_len = 0
    for e in entities:
        pt = e["norm_poly_type"]
        copies = e["ba1_copies"]
        seq = e["canonical_seq"]
        if type(copies) is not int or copies < 1 or type(seq) is not str or len(seq) == 0:
            raise Gate2SafeError("ERR_INVALID_ENTITY_SPEC")
        if pt == "proteinChain" and not set(seq).issubset(ALLOWED_CANONICAL_AA):
            raise Gate2SafeError("ERR_INVALID_PROTEIN_SEQ_ALPHABET")
        if pt == "rnaSequence" and not set(seq).issubset(ALLOWED_CANONICAL_RNA):
            raise Gate2SafeError("ERR_INVALID_RNA_SEQ_ALPHABET")
        if pt not in ("proteinChain", "rnaSequence"):
            raise Gate2SafeError("ERR_INVALID_POLY_TYPE")
        sh = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        collapsed[(pt, sh)] = collapsed.get((pt, sh), 0) + copies
        weighted_len += copies * len(seq)
    ms_sorted = sorted([[k[0], k[1], v] for k, v in collapsed.items()])
    return hashlib.sha256(json.dumps(ms_sorted, separators=(",", ":")).encode("utf-8")).hexdigest(), weighted_len


# =============================================================================
# 1. GATE 1 + ENRICH56 + TAXONOMY LEDGER RUNTIME ANCHORS
# =============================================================================
def load_and_verify_gate1_enrolled12_anchors(
    gate1_path: Path = PINNED_GATE1_PATH,
    expected_gate1_sha256: str = PINNED_GATE1_SHA256,
    enrich56_path: Path = PINNED_ENRICH56_PATH,
    expected_enrich56_sha256: str = PINNED_ENRICH56_SHA256,
    tax_ledger_path: Path = PINNED_TAX_LEDGER_PATH,
    expected_tax_ledger_sha256: str = PINNED_TAX_LEDGER_SHA256,
) -> Dict[str, Any]:
    g1_bytes = gate1_path.read_bytes()
    if hashlib.sha256(g1_bytes).hexdigest() != expected_gate1_sha256.lower():
        raise Gate2SafeError("ERR_GATE1_RECEIPT_SHA_MISMATCH")
    e56_bytes = enrich56_path.read_bytes()
    if hashlib.sha256(e56_bytes).hexdigest() != expected_enrich56_sha256.lower():
        raise Gate2SafeError("ERR_ENRICH56_RECEIPT_SHA_MISMATCH")
    tax_bytes = tax_ledger_path.read_bytes()
    if hashlib.sha256(tax_bytes).hexdigest() != expected_tax_ledger_sha256.lower():
        raise Gate2SafeError("ERR_TAXONOMY_LEDGER_SHA_MISMATCH")

    g1 = json.loads(g1_bytes.decode("utf-8", errors="strict"))
    tax_obj = json.loads(tax_bytes.decode("utf-8", errors="strict"))
    if g1.get("overall_pass") is not True or g1.get("window_process_state") != "COMPLETE_ENUMERATION_COMPLETED":
        raise Gate2SafeError("ERR_GATE1_RECEIPT_NOT_COMPLETE")
    if g1.get("enriched56_supplement_sha256") != expected_enrich56_sha256.lower():
        raise Gate2SafeError("ERR_GATE1_ENRICH56_CROSS_SHA_MISMATCH")
    if g1.get("live_execution_metadata", {}).get("taxonomy_nodes_dmp_sha256") != tax_obj.get("nodes_dmp_sha256"):
        raise Gate2SafeError("ERR_GATE1_TAXONOMY_CROSS_SHA_MISMATCH")

    t1, t2 = g1["track1_strict_clean"], g1["track2_ledger56_desc"]
    if t1["enrolled_count"] != 0 or t1["enrolled_ids"] != []:
        raise Gate2SafeError("ERR_GATE1_TRACK1_UNEXPECTED_NONZERO")
    enr_ids: List[str] = list(t2["enrolled_ids"])
    if len(enr_ids) != 12:
        raise Gate2SafeError("ERR_GATE1_TRACK2_COUNT_NOT_12")

    ids_sha = hashlib.sha256(json.dumps(enr_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if ids_sha != PINNED_ENROLLED12_IDS_SHA256:
        raise Gate2SafeError("ERR_ENROLLED12_IDS_ANCHOR_SHA_MISMATCH")

    p1_rev = g1["pass1_audit"]["revision_bindings"]
    per_by_id = {r["pdb_id"]: r for r in g1["per_entry_audit"]}
    bindings_2d: List[List[Any]] = []
    anchors_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_anchors: List[Dict[str, Any]] = []
    for idx, cid in enumerate(enr_ids):
        row = per_by_id[cid]
        rev_b = p1_rev[cid]
        bindings_2d.append([cid, rev_b, row["ba1_proof_mode"], row["total_ba1_len"], row["composition_sig_sha256"]])
        a_rec = {
            "opaque_target_id": f"T{idx + 1:02d}",
            "pdb_id": cid,
            "initial_release_utc": row["initial_release_utc"],
            "revision_binding": list(rev_b),
            "ba1_proof_mode": row["ba1_proof_mode"],
            "total_ba1_len": int(row["total_ba1_len"]),
            "composition_sig_sha256": str(row["composition_sig_sha256"]),
        }
        anchors_by_id[cid] = a_rec
        ordered_anchors.append(a_rec)

    bind_sha = hashlib.sha256(json.dumps(bindings_2d, separators=(",", ":")).encode("utf-8")).hexdigest()
    if bind_sha != PINNED_ENROLLED12_BINDINGS_SHA256:
        raise Gate2SafeError("ERR_ENROLLED12_BINDINGS_ANCHOR_SHA_MISMATCH")

    return {
        "in_process_verified_shas": {
            "gate1_receipt_sha256": expected_gate1_sha256.lower(),
            "enrich56_receipt_sha256": expected_enrich56_sha256.lower(),
            "taxonomy_provenance_ledger_sha256": expected_tax_ledger_sha256.lower(),
            "taxonomy_nodes_dmp_sha256_cross_matched": str(tax_obj["nodes_dmp_sha256"]),
        },
        "enrolled12_ids": enr_ids,
        "enrolled12_ids_sha256": ids_sha,
        "enrolled12_bindings_sha256": bind_sha,
        "anchors_by_id": anchors_by_id,
        "ordered_anchors": ordered_anchors,
    }


# =============================================================================
# 2. CLOSED SCHEMA, MINIMAL ZERO-DIGEST MODEL VIEW & TRUSTED ANCHOR VERIFIER (§230.2)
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
        got, req = set(obj.keys()), set(props.keys())
        if not got.issubset(req):
            raise Gate2SafeError("ERR_SCHEMA_UNKNOWN_KEYS")
        if not req.issubset(got):
            raise Gate2SafeError("ERR_SCHEMA_MISSING_KEYS")
        for k, sub in props.items():
            validate_strict_schema(obj[k], sub)
    elif kind == "array":
        if type(obj) is not list:
            raise Gate2SafeError("ERR_SCHEMA_EXPECTED_ARRAY")
        for el in obj:
            validate_strict_schema(el, schema["items"])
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


def verify_and_split_blind_entries(
    raw_entries: Sequence[Dict[str, Any]],
    anchors_by_id: Dict[str, Dict[str, Any]],
    ordered_ids: Sequence[str],
    *,
    track_name: str = "track2_ledger56_desc",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Verify fetched entries at complex level AND produce:
    (1) reconciliation_rows (identity/audit ONLY, zero raw sequences),
    (2) blind_model_view_v3 (strictly minimal zero-digest anonymized model view: NO composition_sig,
        NO canonical_seq_sha256, NO PDB IDs, NO dates, NO revisions, NO RCSB entity IDs!).
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    for ent in raw_entries:
        cid = normalize_pdb_id(ent["rcsb_id"])
        if cid in by_id:
            raise Gate2SafeError("ERR_GATE2_DUPLICATE_ID_IN_RESPONSE")
        by_id[cid] = ent

    if set(by_id.keys()) != set(ordered_ids) or len(by_id) != len(ordered_ids):
        raise Gate2SafeError("ERR_GATE2_ID_SET_MISMATCH")

    reconcile_rows: List[Dict[str, Any]] = []
    model_view_targets: List[Dict[str, Any]] = []
    for cid in ordered_ids:
        ent = by_id[cid]
        anc = anchors_by_id[cid]

        acc = ent["rcsb_accession_info"]
        st_obj = ent["pdbx_database_status"]
        obs_rev = [
            st_obj["status_code"] if st_obj is not None else None,
            acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"],
        ]
        if obs_rev != anc["revision_binding"]:
            raise Gate2SafeError("ERR_GATE2_REVISION_DRIFT")

        cids = ent["rcsb_entry_container_identifiers"]
        if normalize_pdb_id(cids["entry_id"]) != cid:
            raise Gate2SafeError("ERR_GATE2_CONTAINER_ENTRY_ID_MISMATCH")
        c_asm, c_pe = cids["assembly_ids"], cids["polymer_entity_ids"]
        asms, pes = ent["assemblies"], ent["polymer_entities"]
        if c_asm is None or asms is None or c_pe is None or pes is None:
            raise Gate2SafeError("ERR_GATE2_CONTAINER_NULL")

        clean_c_asm = [_validate_clean_id_token(x) for x in c_asm]
        clean_c_pe = [_validate_clean_id_token(x) for x in c_pe]
        if any(x is None for x in clean_c_asm) or any(x is None for x in clean_c_pe):
            raise Gate2SafeError("ERR_GATE2_INVALID_CONTAINER_TOKEN")
        if len(clean_c_asm) != len(set(clean_c_asm)) or len(clean_c_pe) != len(set(clean_c_pe)):
            raise Gate2SafeError("ERR_GATE2_CONTAINER_DUPLICATE_ID")

        asm_ids = [_validate_clean_id_token(a["rcsb_assembly_container_identifiers"]["assembly_id"]) for a in asms]
        pe_ids = [_validate_clean_id_token(p["rcsb_polymer_entity_container_identifiers"]["entity_id"]) for p in pes]
        if any(x is None for x in asm_ids) or len(asm_ids) != len(set(asm_ids)) or set(asm_ids) != set(clean_c_asm):
            raise Gate2SafeError("ERR_GATE2_ASSEMBLY_LIST_MISMATCH")
        if any(x is None for x in pe_ids) or len(pe_ids) != len(set(pe_ids)) or set(pe_ids) != set(clean_c_pe):
            raise Gate2SafeError("ERR_GATE2_ENTITY_LIST_MISMATCH")

        all_asyms: List[str] = []
        for pe in pes:
            al = pe["rcsb_polymer_entity_container_identifiers"]["asym_ids"]
            if al is None or len(al) == 0:
                raise Gate2SafeError("ERR_GATE2_INVALID_ENTITY_OR_ASYM")
            clean_al: List[str] = []
            for raw_a in al:
                ca = _validate_clean_id_token(raw_a)
                if ca is None:
                    raise Gate2SafeError("ERR_GATE2_INVALID_ASYM_WHITESPACE")
                clean_al.append(ca)
            if len(clean_al) != len(set(clean_al)):
                raise Gate2SafeError("ERR_GATE2_DUPLICATE_ASYM_IN_ENTITY")
            all_asyms.extend(clean_al)
        if len(all_asyms) != len(set(all_asyms)):
            raise Gate2SafeError("ERR_GATE2_SHARED_ASYM_ACROSS_ENTITIES")

        a1_list = [a for a in asms if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
        if "1" not in clean_c_asm or len(a1_list) != 1:
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")
        ai = a1_list[0]["rcsb_assembly_info"]
        c_ent, c_tot = ai["polymer_entity_count"], ai["polymer_entity_instance_count"]
        c_p, c_r = ai["polymer_entity_instance_count_protein"], ai["polymer_entity_instance_count_RNA"]
        c_dna, c_hyb = ai["polymer_entity_instance_count_DNA"], ai["polymer_entity_instance_count_nucleic_acid_hybrid"]
        if not all(type(x) is int for x in (c_ent, c_tot, c_p, c_r, c_dna, c_hyb)):
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")
        if c_dna != 0 or c_hyb != 0 or c_p < 1 or c_r < 1 or (c_p + c_r) != c_tot:
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")

        prot_pes, rna_pes = [], []
        for pe in pes:
            ep = pe["entity_poly"]
            pt = ep["type"] if ep is not None else None
            if pt == "polypeptide(L)":
                prot_pes.append(pe)
            elif pt == "polyribonucleotide":
                rna_pes.append(pe)
            else:
                raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")

        if anc["ba1_proof_mode"] != "PROVEN_UNIQUE_1P_1R_ENTITIES" or len(prot_pes) != 1 or len(rna_pes) != 1 or c_ent != 2:
            raise Gate2SafeError("ERR_GATE2_BA1_UNPROVEN_OR_INVALID")

        mv_entities: List[Dict[str, Any]] = []
        rec_entities: List[Dict[str, Any]] = []
        for local_idx, (norm_pt, pe, ba1_copies, allowed_alpha) in enumerate(
            [
                ("proteinChain", prot_pes[0], c_p, ALLOWED_CANONICAL_AA),
                ("rnaSequence", rna_pes[0], c_r, ALLOWED_CANONICAL_RNA),
            ],
            start=1,
        ):
            eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
            ep = pe["entity_poly"]
            full_clean = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code"])
            can_clean = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"])
            if full_clean is None or can_clean is None or full_clean != can_clean or not set(can_clean).issubset(allowed_alpha):
                raise Gate2SafeError("ERR_GATE2_NONCANONICAL_OR_MISSING_SEQ")
            seq_sha = hashlib.sha256(can_clean.encode("utf-8")).hexdigest()
            mv_entities.append({
                "local_entity_idx": local_idx,
                "norm_poly_type": norm_pt,
                "ba1_copies": ba1_copies,
                "seq_len": len(can_clean),
                "canonical_seq": can_clean,
            })
            rec_entities.append({
                "local_entity_idx": local_idx,
                "rcsb_entity_id": eid,
                "norm_poly_type": norm_pt,
                "ba1_copies": ba1_copies,
                "seq_len": len(can_clean),
                "canonical_seq_sha256": seq_sha,
            })

        obs_comp_sig, weighted_len = compute_complex_comp_sig_and_len(mv_entities)
        if obs_comp_sig != anc["composition_sig_sha256"]:
            raise Gate2SafeError("ERR_GATE2_COMPOSITION_SIG_MISMATCH")
        if weighted_len != anc["total_ba1_len"]:
            raise Gate2SafeError("ERR_GATE2_TOTAL_LEN_MISMATCH")

        reconcile_rows.append({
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
            "entity_digest_map": rec_entities,
        })
        model_view_targets.append({
            "opaque_target_id": anc["opaque_target_id"],
            "ba1_total_instances": c_tot,
            "total_ba1_len": weighted_len,
            "entities": mv_entities,
        })

    blind_model_view = {
        "schema": "phase5_card5_gate2_blind_model_view_v4",
        "track_name": track_name,
        "contains_source_pdb_ids_or_dates": False,
        "n_targets": len(model_view_targets),
        "targets": model_view_targets,
    }
    return reconcile_rows, blind_model_view


def verify_blind_model_view_structure_only(
    model_view: Any,
    *,
    forbidden_pdb_ids: Sequence[str],
    forbidden_dates: Sequence[str] = (),
) -> Dict[str, Any]:
    """Structural whitelist & anonymity check ONLY (does NOT prove anchor binding! §230.2)."""
    if type(model_view) is not dict:
        raise Gate2SafeError("ERR_MODEL_VIEW_NOT_DICT")
    top_allow = {"schema", "track_name", "contains_source_pdb_ids_or_dates", "n_targets", "targets"}
    if set(model_view.keys()) != top_allow:
        raise Gate2SafeError("ERR_MODEL_VIEW_TOP_KEYS_VIOLATION")
    if model_view["schema"] != "phase5_card5_gate2_blind_model_view_v4" or model_view["contains_source_pdb_ids_or_dates"] is not False:
        raise Gate2SafeError("ERR_MODEL_VIEW_HEADER_INVALID")
    targets = model_view["targets"]
    if type(targets) is not list or type(model_view["n_targets"]) is not int or len(targets) != model_view["n_targets"]:
        raise Gate2SafeError("ERR_MODEL_VIEW_TARGETS_LEN_MISMATCH")

    # Truly minimal zero-digest keyset (§230.2: NO composition_sig_sha256, NO canonical_seq_sha256!)
    tgt_allow = {"opaque_target_id", "ba1_total_instances", "total_ba1_len", "entities"}
    ent_allow = {"local_entity_idx", "norm_poly_type", "ba1_copies", "seq_len", "canonical_seq"}
    forb_ids_upper = {p.upper() for p in forbidden_pdb_ids}
    forb_dates_set = set(forbidden_dates)

    seen_tids: Set[str] = set()
    for t in targets:
        if type(t) is not dict or set(t.keys()) != tgt_allow:
            raise Gate2SafeError("ERR_MODEL_VIEW_TARGET_KEYS_VIOLATION")
        tid = t["opaque_target_id"]
        if type(tid) is not str or not _RE_OPAQUE_TID.fullmatch(tid) or tid in seen_tids:
            raise Gate2SafeError("ERR_MODEL_VIEW_INVALID_OPAQUE_TID")
        seen_tids.add(tid)
        if type(t["ba1_total_instances"]) is not int or type(t["total_ba1_len"]) is not int:
            raise Gate2SafeError("ERR_MODEL_VIEW_INTERNAL_TOTAL_MISMATCH")
        ents = t["entities"]
        if type(ents) is not list or len(ents) == 0:
            raise Gate2SafeError("ERR_MODEL_VIEW_EMPTY_ENTITIES")
        sum_copies = 0
        sum_len = 0
        for e_idx, e in enumerate(ents, start=1):
            if type(e) is not dict or set(e.keys()) != ent_allow:
                raise Gate2SafeError("ERR_MODEL_VIEW_ENTITY_KEYS_VIOLATION")
            if type(e["local_entity_idx"]) is not int or e["local_entity_idx"] != e_idx:
                raise Gate2SafeError("ERR_MODEL_VIEW_BAD_LOCAL_ENTITY_IDX")
            if e["norm_poly_type"] not in ("proteinChain", "rnaSequence"):
                raise Gate2SafeError("ERR_MODEL_VIEW_BAD_POLY_TYPE")
            if type(e["ba1_copies"]) is not int or e["ba1_copies"] < 1:
                raise Gate2SafeError("ERR_MODEL_VIEW_BAD_COPIES")
            if type(e["canonical_seq"]) is not str or type(e["seq_len"]) is not int or len(e["canonical_seq"]) != e["seq_len"] or e["seq_len"] < 1:
                raise Gate2SafeError("ERR_MODEL_VIEW_BAD_SEQ_LEN")
            allowed_alpha = ALLOWED_CANONICAL_AA if e["norm_poly_type"] == "proteinChain" else ALLOWED_CANONICAL_RNA
            if not set(e["canonical_seq"]).issubset(allowed_alpha):
                raise Gate2SafeError("ERR_MODEL_VIEW_NONCANONICAL_SEQ")
            sum_copies += e["ba1_copies"]
            sum_len += e["ba1_copies"] * e["seq_len"]
        if t["ba1_total_instances"] != sum_copies or t["total_ba1_len"] != sum_len:
            raise Gate2SafeError("ERR_MODEL_VIEW_INTERNAL_TOTAL_MISMATCH")

    def _scan(node: Any, key_name: str = "") -> None:
        if type(node) is dict:
            for k, v in node.items():
                if k.lower() in ("pdb_id", "rcsb_id", "entry_id", "initial_release_utc", "revision_binding", "revision_date", "rcsb_entity_id", "composition_sig_sha256", "canonical_seq_sha256"):
                    raise Gate2SafeError("ERR_MODEL_VIEW_FORBIDDEN_KEY_LEAK")
                _scan(v, k)
        elif type(node) is list:
            for el in node:
                _scan(el, key_name)
        elif type(node) is str and key_name != "canonical_seq":
            up = node.upper()
            for pid in forb_ids_upper:
                if pid in up:
                    raise Gate2SafeError("ERR_MODEL_VIEW_SOURCE_PDB_ID_LEAK")
            if _RE_ISO_DATE.search(node) is not None or any(d in node for d in forb_dates_set if d):
                raise Gate2SafeError("ERR_MODEL_VIEW_DATE_LEAK")

    _scan(model_view)
    return {
        "structure_and_anonymity_verified": True,
        "n_targets": len(targets),
        "model_view_canon_sha256": hashlib.sha256(json.dumps(model_view, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }


def verify_blind_model_view_against_trusted_anchors(
    model_view_bytes: bytes,
    *,
    expected_ordered_anchors: Sequence[Dict[str, Any]],
    expected_model_view_disk_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Reconciliation-side trusted anchor binding verifier (§230.2!).
    Enforces: external disk SHA match (if pinned), structural whitelist + anonymity, exact ordered
    queue T01..T12 (rejects swaps & empty targets!), exact ba1_copies, weighted total_ba1_len,
    and recomputed complex composition_sig_sha256 against trusted Gate 1 anchors!
    """
    actual_disk_sha = hashlib.sha256(model_view_bytes).hexdigest()
    if expected_model_view_disk_sha256 is not None and actual_disk_sha != expected_model_view_disk_sha256.lower():
        raise Gate2SafeError("ERR_MODEL_VIEW_EXTERNAL_SHA_MISMATCH")

    mv = strict_json_loads(model_view_bytes)
    forb_ids = [a["pdb_id"] for a in expected_ordered_anchors]
    forb_dates = [a["initial_release_utc"][:10] for a in expected_ordered_anchors]
    st_info = verify_blind_model_view_structure_only(mv, forbidden_pdb_ids=forb_ids, forbidden_dates=forb_dates)

    if mv["n_targets"] != len(expected_ordered_anchors) or len(mv["targets"]) != len(expected_ordered_anchors):
        raise Gate2SafeError("ERR_MODEL_VIEW_ANCHOR_COUNT_MISMATCH")

    for idx, (t, anc) in enumerate(zip(mv["targets"], expected_ordered_anchors)):
        if t["opaque_target_id"] != anc["opaque_target_id"]:
            raise Gate2SafeError("ERR_MODEL_VIEW_QUEUE_ORDER_OR_TID_MISMATCH")
        if anc.get("ba1_proof_mode") == "PROVEN_UNIQUE_1P_1R_ENTITIES":
            if [e["norm_poly_type"] for e in t["entities"]] != ["proteinChain", "rnaSequence"]:
                raise Gate2SafeError("ERR_MODEL_VIEW_ANCHOR_ENTITY_COMPOSITION_MISMATCH")
        obs_sig, obs_len = compute_complex_comp_sig_and_len(t["entities"])
        if obs_sig != anc["composition_sig_sha256"]:
            raise Gate2SafeError("ERR_MODEL_VIEW_ANCHOR_COMP_SIG_MISMATCH")
        if obs_len != anc["total_ba1_len"] or t["total_ba1_len"] != anc["total_ba1_len"]:
            raise Gate2SafeError("ERR_MODEL_VIEW_ANCHOR_LEN_MISMATCH")

    return {
        "anchor_binding_verified": True,
        "n_targets": len(expected_ordered_anchors),
        "model_view_disk_sha256": actual_disk_sha,
        "model_view_canon_sha256": st_info["model_view_canon_sha256"],
    }


# =============================================================================
# 3. HARDENED CLASH TRANSPORT WITH EXPLICIT write_started (§230.2)
# =============================================================================
def validate_proxy_environment(env: Dict[str, str]) -> None:
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if env.get(k, "") != LOCKED_PROXY_URL:
            raise Gate2SafeError("ERR_PROXY_ENV_MISMATCH")
    for k in ("NO_PROXY", "no_proxy"):
        raw = env.get(k, "")
        np_set = {x.strip().lower() for x in raw.split(",") if x.strip()}
        if np_set != LOCKED_NO_PROXY_EXACT:
            raise Gate2SafeError("ERR_NO_PROXY_POLICY_VIOLATION")


def _execute_single_blind_post(
    conn_factory: Callable[..., Any],
    req_bytes: bytes,
    deadline: float,
    clock_fn: Callable[[], float],
    wall_utc_fn: Callable[[], str],
) -> Tuple[int, bytes, bool, Optional[str]]:
    rem = _check_deadline(deadline, clock_fn)
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    conn = None
    resp = None
    write_started = False
    post_sent = False
    post_sent_utc: Optional[str] = None
    observed_status: Optional[int] = None
    bytes_read_so_far = 0

    def _attach(err: Gate2SafeError) -> Gate2SafeError:
        err.write_started = write_started
        err.post_sent = post_sent
        err.post_sent_utc = post_sent_utc
        err.bytes_read = bytes_read_so_far
        if err.http_status is None and observed_status is not None:
            err.http_status = observed_status
        return err

    try:
        conn = conn_factory(LOCKED_PROXY_HOST, LOCKED_PROXY_PORT, timeout=min(LOCKED_SOCKET_TIMEOUT_S, rem), context=ctx)
        conn.set_tunnel(LOCKED_GRAPHQL_HOST, 443, headers={"Host": f"{LOCKED_GRAPHQL_HOST}:443"})
        headers = {
            "Host": LOCKED_GRAPHQL_HOST, "Content-Type": "application/json", "Accept": "application/json",
            "Accept-Encoding": "identity", "Content-Length": str(len(req_bytes)), "Connection": "close",
            "User-Agent": LOCKED_USER_AGENT,
        }
        _check_deadline(deadline, clock_fn)
        write_started = True
        conn.request("POST", LOCKED_GRAPHQL_PATH, body=req_bytes, headers=headers)
        post_sent = True
        post_sent_utc = wall_utc_fn()

        rem_pre_hdr = _check_deadline(deadline, clock_fn)
        raw_sock = getattr(conn, "sock", None)
        if raw_sock is not None and hasattr(raw_sock, "settimeout"):
            raw_sock.settimeout(min(LOCKED_SOCKET_TIMEOUT_S, rem_pre_hdr))

        resp = conn.getresponse()
        observed_status = int(resp.status)
        _check_deadline(deadline, clock_fn)

        if 300 <= observed_status < 400:
            raise _attach(Gate2SafeError("ERR_HTTP_REDIRECT_FORBIDDEN"))
        if observed_status != 200:
            raise _attach(Gate2SafeError("ERR_HTTP_NON_200"))

        ct = (resp.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            raise _attach(Gate2SafeError("ERR_UNEXPECTED_CONTENT_TYPE"))
        cl_h = resp.getheader("Content-Length")
        exp_len: Optional[int] = None
        if cl_h is not None:
            cl_s = cl_h.strip()
            if not cl_s.isdigit():
                raise _attach(Gate2SafeError("ERR_INVALID_CONTENT_LENGTH_HEADER"))
            exp_len = int(cl_s)
            if exp_len < 0 or exp_len > LOCKED_MAX_RESPONSE_BYTES:
                raise _attach(Gate2SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP"))

        buf = bytearray()
        while True:
            rem_loop = _check_deadline(deadline, clock_fn)
            raw_sock = getattr(conn, "sock", None)
            if raw_sock is not None and hasattr(raw_sock, "settimeout"):
                raw_sock.settimeout(min(LOCKED_SOCKET_TIMEOUT_S, rem_loop))
            step = min(LOCKED_STREAM_CHUNK_BYTES, max(1, LOCKED_MAX_RESPONSE_BYTES - len(buf) + 1))
            chunk = resp.read(step)
            if chunk:
                if type(chunk) is not bytes:
                    raise _attach(Gate2SafeError("ERR_STREAM_READ_FAILED"))
                bytes_read_so_far += len(chunk)
            _check_deadline(deadline, clock_fn)
            if not chunk:
                break
            if len(buf) + len(chunk) > LOCKED_MAX_RESPONSE_BYTES:
                raise _attach(Gate2SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP"))
            buf.extend(chunk)

        raw = bytes(buf)
        if exp_len is not None and len(raw) != exp_len:
            raise _attach(Gate2SafeError("ERR_TRUNCATED_OR_LENGTH_MISMATCH"))
        return observed_status, raw, post_sent, post_sent_utc
    except Gate2SafeError as e:
        raise _attach(e)
    except ConnectionRefusedError as e:
        write_started = False
        raise _attach(Gate2SafeError("ERR_PROXY_UNAVAILABLE")) from e
    except TimeoutError as e:
        raise _attach(Gate2SafeError("ERR_REQUEST_TIMEOUT")) from e
    except ssl.SSLError as e:
        raise _attach(Gate2SafeError("ERR_TLS_VERIFICATION_FAILED")) from e
    except http.client.HTTPException as e:
        raise _attach(Gate2SafeError("ERR_HTTP_PROTOCOL_ERROR")) from e
    except OSError as e:
        raise _attach(Gate2SafeError("ERR_TRANSPORT_IO_FAILED")) from e
    except Exception as e:
        raise _attach(Gate2SafeError("ERR_UNEXPECTED_INTERNAL")) from e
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


def fetch_blind12_via_clash_single_shot(
    *,
    conn_factory: Callable[..., Any],
    env: Dict[str, str],
    ordered_ids: Sequence[str],
    anchors_by_id: Dict[str, Dict[str, Any]],
    total_budget_s: float = LOCKED_TOTAL_BUDGET_S,
    clock_fn: Callable[[], float] = time.monotonic,
    wall_utc_fn: Callable[[], str] = _default_now_utc,
    arm_os_hard_watchdog: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    req_payload = {"query": FROZEN_GATE2_BLIND12_QUERY, "variables": {"ids": list(ordered_ids)}}
    req_bytes = json.dumps(req_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    req_sha = hashlib.sha256(req_bytes).hexdigest()

    attempt_utc: Optional[str] = None
    write_started = False
    post_sent = False
    post_sent_utc: Optional[str] = None
    http_status: Optional[int] = None
    bytes_read = 0
    raw_sha: Optional[str] = None

    def _delivery_status() -> str:
        if post_sent:
            return "SENT_CONFIRMED"
        if attempt_utc is None:
            return "NO_ATTEMPT"
        if write_started:
            return "WRITE_INTERRUPTED_DELIVERY_UNKNOWN"
        return "PROXY_REFUSED_NOT_SENT"

    def _fail_receipt(code: str) -> Dict[str, Any]:
        return {
            "schema": "phase5_card5_gate2_blind12_reconciliation_ledger_v4",
            "receipt_validity": "FAILED_FETCH_ZERO_SEQUENCES_RETAINED",
            "overall_pass": False,
            "error_code": code,
            "raw_http_response_persisted": False,
            "zero_coordinates_or_refs_in_schema": True,
            "query_sha256": FROZEN_GATE2_BLIND12_QUERY_SHA256,
            "request_bytes_len": len(req_bytes),
            "request_sha256": req_sha,
            "attempt_utc": attempt_utc,
            "write_started": write_started,
            "post_sent": post_sent,
            "post_sent_utc": post_sent_utc,
            "request_delivery_status": _delivery_status(),
            "http_status": http_status,
            "bytes_read": bytes_read,
            "response_raw_sha256": raw_sha,
            "n_targets": 0,
            "reconciliation_rows": [],
            "blind_model_view_canon_sha256": None,
        }

    old_handler = None
    if arm_os_hard_watchdog:
        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise Gate2SafeError("ERR_WALLCLOCK_HARD_ABORT")
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    try:
        validate_proxy_environment(env)
        deadline = clock_fn() + total_budget_s
        attempt_utc = wall_utc_fn()
        st, raw_bytes, p_sent, p_utc = _execute_single_blind_post(conn_factory, req_bytes, deadline, clock_fn, wall_utc_fn)
        write_started = True
        post_sent = p_sent
        post_sent_utc = p_utc
        http_status = st
        bytes_read = len(raw_bytes)
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()

        parsed = strict_json_loads(raw_bytes)
        _check_deadline(deadline, clock_fn)
        validate_strict_schema(parsed, RAW_BLIND12_SCHEMA)
        rec_rows, model_view = verify_and_split_blind_entries(parsed["data"]["entries"], anchors_by_id, ordered_ids)
        ordered_anc = [anchors_by_id[c] for c in ordered_ids]
        mv_bytes = (json.dumps(model_view, indent=2, sort_keys=True) + "\n").encode("utf-8")
        mv_check = verify_blind_model_view_against_trusted_anchors(mv_bytes, expected_ordered_anchors=ordered_anc)
        ledger = {
            "schema": "phase5_card5_gate2_blind12_reconciliation_ledger_v4",
            "receipt_validity": "VALID_BLIND12_RECONCILIATION_AND_MODEL_VIEW",
            "overall_pass": True,
            "error_code": "OK",
            "raw_http_response_persisted": False,
            "zero_coordinates_or_refs_in_schema": True,
            "query_sha256": FROZEN_GATE2_BLIND12_QUERY_SHA256,
            "request_bytes_len": len(req_bytes),
            "request_sha256": req_sha,
            "attempt_utc": attempt_utc,
            "write_started": write_started,
            "post_sent": post_sent,
            "post_sent_utc": post_sent_utc,
            "request_delivery_status": _delivery_status(),
            "http_status": http_status,
            "bytes_read": bytes_read,
            "response_raw_sha256": raw_sha,
            "n_targets": len(rec_rows),
            "reconciliation_rows": rec_rows,
            "blind_model_view_canon_sha256": mv_check["model_view_canon_sha256"],
        }
        return ledger, model_view
    except Gate2SafeError as e:
        if e.write_started:
            write_started = True
        if e.post_sent:
            post_sent = True
        if e.post_sent_utc is not None and post_sent_utc is None:
            post_sent_utc = e.post_sent_utc
        if e.http_status is not None and http_status is None:
            http_status = int(e.http_status)
        if e.bytes_read > 0 and bytes_read == 0:
            bytes_read = int(e.bytes_read)
        return _fail_receipt(e.code), None
    finally:
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


# =============================================================================
# 4. PURE DETERMINISTIC AFFINE-GAP GLOBAL NEEDLEMAN-WUNSCH FOR RNA
# =============================================================================
def rna_global_nw_affine_exact(
    seq1: str, seq2: str, *,
    match: int = LOCKED_RNA_NW_MATCH, mismatch: int = LOCKED_RNA_NW_MISMATCH,
    gap_open: int = LOCKED_RNA_NW_GAP_OPEN, gap_extend: int = LOCKED_RNA_NW_GAP_EXTEND,
) -> Dict[str, Any]:
    if not seq1 or not seq2:
        raise Gate2SafeError("ERR_RNA_NW_EMPTY_SEQ")
    swapped = seq1 > seq2
    a, b = (seq2, seq1) if swapped else (seq1, seq2)
    n, m = len(a), len(b)
    NEG = -10**12
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    IX = [[NEG] * (m + 1) for _ in range(n + 1)]
    IY = [[NEG] * (m + 1) for _ in range(n + 1)]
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
        M_i, M_prev, IX_i, IX_prev, IY_i, IY_prev = M[i], M[i - 1], IX[i], IX[i - 1], IY[i], IY[i - 1]
        tbM_i, tbIX_i, tbIY_i = tb_M[i], tb_IX[i], tb_IY[i]
        for j in range(1, m + 1):
            sd = match if ai == b[j - 1] else mismatch
            v0, v1, v2 = M_prev[j - 1], IX_prev[j - 1], IY_prev[j - 1]
            if v0 >= v1 and v0 >= v2:
                M_i[j], tbM_i[j] = v0 + sd, 0
            elif v1 >= v2:
                M_i[j], tbM_i[j] = v1 + sd, 1
            else:
                M_i[j], tbM_i[j] = v2 + sd, 2
            u0, u1, u2 = M_prev[j] + gap_open, IX_prev[j] + gap_extend, IY_prev[j] + gap_open
            if u0 >= u1 and u0 >= u2:
                IX_i[j], tbIX_i[j] = u0, 0
            elif u1 >= u2:
                IX_i[j], tbIX_i[j] = u1, 1
            else:
                IX_i[j], tbIX_i[j] = u2, 2
            l0, l1, l2 = M_i[j - 1] + gap_open, IX_i[j - 1] + gap_open, IY_i[j - 1] + gap_extend
            if l0 >= l1 and l0 >= l2:
                IY_i[j], tbIY_i[j] = l0, 0
            elif l1 >= l2:
                IY_i[j], tbIY_i[j] = l1, 1
            else:
                IY_i[j], tbIY_i[j] = l2, 2
    f0, f1, f2 = M[n][m], IX[n][m], IY[n][m]
    if f0 >= f1 and f0 >= f2:
        state, best_score = 0, f0
    elif f1 >= f2:
        state, best_score = 1, f1
    else:
        state, best_score = 2, f2
    aln_cols = exact_matches = paired_cols = 0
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
    cov_a, cov_b = paired_cols / n, paired_cols / m
    cov1, cov2 = (cov_b, cov_a) if swapped else (cov_a, cov_b)
    return {
        "score": int(best_score), "aln_cols_with_gaps": int(aln_cols),
        "exact_matches": int(exact_matches), "paired_nongap_cols": int(paired_cols),
        "identity_with_gaps": round(ident, 8), "cov_1": round(cov1, 8), "cov_2": round(cov2, 8),
        "edge_qualifies": bool(ident >= LOCKED_RNA_MIN_IDENT_WITH_GAPS and cov1 >= LOCKED_RNA_MIN_COV and cov2 >= LOCKED_RNA_MIN_COV),
    }


# =============================================================================
# 5. DEDUP MMSEQS2 WITH LIVE SEQ-SHA BINDING & STRICT CMSCAN WITH STDOUT PROOF (§230.3)
# =============================================================================
def run_mmseqs2_protein_edges_dedup(
    prot_seqs_by_entity_key: Dict[str, str],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_mmseqs_sha256: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    if _sha256_file(mmseqs_bin) != expected_mmseqs_sha256.lower():
        raise Gate2SafeError("ERR_MMSEQS_BINARY_SHA_MISMATCH")

    unique_seq_by_uid: Dict[str, str] = {}
    unique_sha_by_uid: Dict[str, str] = {}
    entity_to_uid: Dict[str, str] = {}
    for ek in sorted(prot_seqs_by_entity_key.keys()):
        seq = prot_seqs_by_entity_key[ek]
        if not seq or not set(seq).issubset(ALLOWED_CANONICAL_AA):
            raise Gate2SafeError("ERR_MMSEQS_INVALID_PROTEIN_SEQ")
        full_sha = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        uid = "PSEQ_" + full_sha[:16]
        unique_seq_by_uid[uid] = seq
        unique_sha_by_uid[uid] = full_sha
        entity_to_uid[ek] = uid

    if len(unique_seq_by_uid) == 0:
        return {
            "search_completed_ok": True, "mmseqs_sha256": expected_mmseqs_sha256.lower(),
            "n_entity_keys": 0, "n_unique_proteins": 0,
            "entity_to_unique_prot_id": {}, "unique_prot_seq_sha256": {}, "unique_pair_directed_hits": {},
        }

    td = Path(tempfile.mkdtemp(prefix="g2_mmseqs_v3_"))
    try:
        fa = td / "unique_prots.fa"
        fa.write_text("".join(f">{u}\n{unique_seq_by_uid[u]}\n" for u in sorted(unique_seq_by_uid.keys())), encoding="utf-8")
        out_tsv = td / "res.tsv"
        tmp_sub = td / "tmp"
        tmp_sub.mkdir()
        cmd = [
            str(mmseqs_bin), "easy-search", str(fa), str(fa), str(out_tsv), str(tmp_sub),
            "--threads", "1", "-s", LOCKED_MMSEQS_SENSITIVITY, "-e", LOCKED_MMSEQS_SEARCH_EVALUE,
            "--max-seqs", LOCKED_MMSEQS_MAX_SEQS,
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not out_tsv.is_file():
            raise Gate2SafeError("ERR_MMSEQS_EXECUTION_FAILED")

        best_dir: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for line in out_tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 12:
                raise Gate2SafeError("ERR_MMSEQS_TSV_FORMAT")
            q, t = parts[0], parts[1]
            if q not in unique_seq_by_uid or t not in unique_seq_by_uid:
                raise Gate2SafeError("ERR_MMSEQS_UNKNOWN_ID_IN_TSV")
            fident, alnlen = float(parts[2]), int(parts[3])
            qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
            tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
            evalue, bits = float(parts[10]), float(parts[11])
            qcov = (qend - qstart + 1) / qlen
            tcov = (tend - tstart + 1) / tlen
            qual = fident >= LOCKED_PROT_MIN_FIDENT and qcov >= LOCKED_PROT_MIN_COV and tcov >= LOCKED_PROT_MIN_COV and evalue <= LOCKED_PROT_MAX_EVALUE
            rank_key = (-bits, evalue, -fident, qstart, qend, tstart, tend)
            cur = best_dir.get((q, t))
            if cur is None or rank_key < cur["_rank_key"]:
                best_dir[(q, t)] = {
                    "_rank_key": rank_key, "fident": round(fident, 8), "alnlen": alnlen,
                    "qcov": round(qcov, 8), "tcov": round(tcov, 8), "evalue": evalue, "bits": bits, "qualifies": qual,
                }
        for v in best_dir.values():
            v.pop("_rank_key", None)

        return {
            "search_completed_ok": True, "mmseqs_sha256": expected_mmseqs_sha256.lower(),
            "n_entity_keys": len(entity_to_uid), "n_unique_proteins": len(unique_seq_by_uid),
            "entity_to_unique_prot_id": entity_to_uid, "unique_prot_seq_sha256": unique_sha_by_uid,
            "unique_pair_directed_hits": best_dir,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def parse_cmscan_rfam_tblout_strict(
    tbl_text: Optional[str],
    cmscan_stdout_text: Optional[str],
    expected_query_lens: Dict[str, int],
    *,
    cmscan_exit_code: int,
    query_seq_sha256_by_id: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Strict Infernal cmscan parser requiring BOTH:
    1. exit_code == 0, terminal `# [ok]` as LAST non-empty line of tblout (zero data after `# [ok]`),
       18+ col rows, finite score, finite non-negative E-value >= 0.0, `inc == '!'` GA hits only;
    2. Complete per-query execution proof in `cmscan_stdout_text` (`Query: <qid> [L=<len>]` matching
       100% of `expected_query_lens` + unique terminal `[ok]`) AND optional execution-side
       `query_seq_sha256_by_id` content digest binding (§232.2: distinguishes stdout-proven length
       from execution-bound query sequence SHA!).
    """
    if type(cmscan_exit_code) is not int or cmscan_exit_code != 0 or not tbl_text or not tbl_text.strip():
        raise Gate2SafeError("ERR_CMSCAN_TBLOUT_TRUNCATED_OR_INCOMPLETE")
    if not expected_query_lens:
        raise Gate2SafeError("ERR_CMSCAN_EMPTY_QUERY_SET")
    for q_k, q_len in expected_query_lens.items():
        if type(q_k) is not str or not q_k or type(q_len) is not int or q_len <= 0:
            raise Gate2SafeError("ERR_CMSCAN_INVALID_EXPECTED_QUERY_LENS")
    if query_seq_sha256_by_id is not None:
        if set(query_seq_sha256_by_id.keys()) != set(expected_query_lens.keys()):
            raise Gate2SafeError("ERR_CMSCAN_QUERY_SHA_KEYSET_MISMATCH")
        for q_sha in query_seq_sha256_by_id.values():
            if type(q_sha) is not str or len(q_sha) != 64 or not all(c in "0123456789abcdef" for c in q_sha):
                raise Gate2SafeError("ERR_CMSCAN_INVALID_QUERY_SHA")

    # 1. Verify per-query execution evidence in cmscan stdout! (§230.3)
    if not cmscan_stdout_text or not cmscan_stdout_text.strip():
        raise Gate2SafeError("ERR_CMSCAN_MISSING_PER_QUERY_EXECUTION_EVIDENCE")
    stdout_nonempty = [ln.strip() for ln in cmscan_stdout_text.splitlines() if ln.strip()]
    stdout_ok_idxs = [i for i, ln in enumerate(stdout_nonempty) if ln == "[ok]"]
    if stdout_ok_idxs != [len(stdout_nonempty) - 1]:
        raise Gate2SafeError("ERR_CMSCAN_STDOUT_MISSING_TERMINAL_OK")
    executed_queries: Dict[str, int] = {}
    for ln in stdout_nonempty:
        m = _RE_CMSCAN_QUERY.match(ln)
        if m:
            q_id, q_l = m.group(1), int(m.group(2))
            if q_id in executed_queries:
                raise Gate2SafeError("ERR_CMSCAN_DUPLICATE_QUERY_IN_STDOUT")
            executed_queries[q_id] = q_l
    if executed_queries != expected_query_lens:
        raise Gate2SafeError("ERR_CMSCAN_MISSING_PER_QUERY_EXECUTION_EVIDENCE")

    # 2. Verify `# [ok]` is the FINAL non-empty line of tblout (no data lines after `# [ok]`!)
    nonempty_tbl = [ln.strip() for ln in tbl_text.splitlines() if ln.strip()]
    ok_indices = [i for i, ln in enumerate(nonempty_tbl) if ln == "# [ok]"]
    if len(ok_indices) != 1:
        raise Gate2SafeError("ERR_CMSCAN_TBLOUT_TRUNCATED_OR_INCOMPLETE")
    if ok_indices[0] != len(nonempty_tbl) - 1:
        raise Gate2SafeError("ERR_CMSCAN_TBLOUT_DATA_AFTER_OK_FOOTER")

    q_set = set(expected_query_lens.keys())
    hits_by_q: Dict[str, Set[str]] = {q: set() for q in expected_query_lens}
    for s in nonempty_tbl[:-1]:
        if s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) < 18:
            raise Gate2SafeError("ERR_CMSCAN_TBLOUT_MALFORMED_ROW")
        acc, qname, inc = toks[1], toks[2], toks[16]
        if not _RE_RFAM_ACC.fullmatch(acc):
            raise Gate2SafeError("ERR_CMSCAN_TBLOUT_INVALID_ACCESSION")
        if inc not in ("!", "?"):
            raise Gate2SafeError("ERR_CMSCAN_TBLOUT_INVALID_INC_FLAG")
        try:
            sc_f = float(toks[14])
            ev_f = float(toks[15])
        except ValueError as e:
            raise Gate2SafeError("ERR_CMSCAN_TBLOUT_INVALID_SCORE_OR_EVALUE") from e
        if (not math.isfinite(sc_f)) or (not math.isfinite(ev_f)) or ev_f < 0.0:
            raise Gate2SafeError("ERR_CMSCAN_TBLOUT_INVALID_SCORE_OR_EVALUE")
        if qname not in q_set:
            raise Gate2SafeError("ERR_CMSCAN_TBLOUT_UNEXPECTED_QUERY_ID")
        if inc == "!":
            hits_by_q[qname].add(acc)

    return {
        q: {
            "status": "RFAM_HIT_NONEMPTY" if hits_by_q[q] else "RFAM_CONFIRMED_ZERO_HITS",
            "rfam_accessions": sorted(hits_by_q[q]),
            "stdout_query_len_verified": expected_query_lens[q],
            "query_seq_sha256": (query_seq_sha256_by_id[q] if query_seq_sha256_by_id is not None else None),
        }
        for q in expected_query_lens
    }


# =============================================================================
# 6. DIAGNOSTIC GRAPH CORE & ANCHOR-BOUND FORMAL 12-NODE GRAPH FREEZE (§232.2!)
# =============================================================================
def _build_graph_core(
    enrolled_targets: Sequence[Dict[str, Any]],
    mmseqs_bundle: Dict[str, Any],
    rfam_by_rna_key: Dict[str, Dict[str, Any]],
    *,
    track_name: str,
) -> Dict[str, Any]:
    """Diagnostic graph builder ONLY (§232.2): NEVER emits `CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3`!
    Enforces exact live protein DB mapping + live RNA query keyset/length/content-SHA binding!
    """
    n_enr = len(enrolled_targets)
    if n_enr == 0:
        return {
            "track_name": track_name, "n_enrolled": 0, "n_pairs": 0, "G_components": 0,
            "graph_complete": True, "estimand_status": "NO_ESTIMAND",
            "cross_cluster_robustness_status": "NO_ESTIMAND", "components": [], "weights_by_pdb_id": {}, "pair_evidence": [],
        }

    seen_ids: Set[str] = set()
    prot_seq_by_key: Dict[str, str] = {}
    rna_seq_by_key: Dict[str, str] = {}
    any_rfam_failed = False
    for t in enrolled_targets:
        cid = normalize_pdb_id(t["pdb_id"])
        if cid in seen_ids:
            raise Gate2SafeError("ERR_GRAPH_DUPLICATE_ENROLLED_NODE")
        seen_ids.add(cid)
        for e in t["entities"]:
            ek = f"{cid}|E{e['entity_id']}"
            if e["norm_poly_type"] == "proteinChain":
                prot_seq_by_key[ek] = e["canonical_seq"]
            elif e["norm_poly_type"] == "rnaSequence":
                rna_seq_by_key[ek] = e["canonical_seq"]

    # Reject any unexpected extra RNA query key not belonging to the enrolled cohort (§232.2!)
    extra_rfam_keys = set(rfam_by_rna_key.keys()) - set(rna_seq_by_key.keys())
    if extra_rfam_keys:
        raise Gate2SafeError("ERR_RFAM_UNEXPECTED_QUERY_KEY")

    for ek, rna_seq in sorted(rna_seq_by_key.items()):
        r_rec = rfam_by_rna_key.get(ek)
        if r_rec is None:
            any_rfam_failed = True
            continue
        if type(r_rec) is not dict:
            raise Gate2SafeError("ERR_RFAM_RECORD_MALFORMED")
        st, accs = r_rec.get("status"), r_rec.get("rfam_accessions")
        if st not in VALID_RFAM_STATUSES or type(accs) is not list:
            raise Gate2SafeError("ERR_RFAM_RECORD_MALFORMED")
        if st == "RFAM_SEARCH_FAILED_UNKNOWN":
            if len(accs) > 0:
                raise Gate2SafeError("ERR_RFAM_FAILED_STATE_WITH_RESIDUAL_ACCESSIONS")
            any_rfam_failed = True
        else:
            if st == "RFAM_CONFIRMED_ZERO_HITS" and len(accs) > 0:
                raise Gate2SafeError("ERR_RFAM_ZERO_STATE_WITH_NONEMPTY_ACCESSIONS")
            elif st == "RFAM_HIT_NONEMPTY" and (len(accs) == 0 or not all(type(a) is str and _RE_RFAM_ACC.fullmatch(a) for a in accs)):
                raise Gate2SafeError("ERR_RFAM_NONEMPTY_STATE_INVALID_ACCESSIONS")
            # Completed Rfam records MUST match BOTH stdout-verified length AND execution-bound seq SHA (§232.2!)
            qlen_v = r_rec.get("stdout_query_len_verified")
            if type(qlen_v) is not int or qlen_v <= 0 or qlen_v != len(rna_seq):
                raise Gate2SafeError("ERR_RFAM_QUERY_LEN_MISMATCH_OR_MISSING")
            qsha_v = r_rec.get("query_seq_sha256")
            exp_rsha = hashlib.sha256(rna_seq.encode("utf-8")).hexdigest()
            if type(qsha_v) is not str or qsha_v != exp_rsha:
                raise Gate2SafeError("ERR_RFAM_QUERY_SEQ_SHA_MISMATCH")

    prot_ok = bool(mmseqs_bundle.get("search_completed_ok") is True)
    ent_to_uid: Dict[str, str] = mmseqs_bundle.get("entity_to_unique_prot_id", {})
    uid_to_sha: Dict[str, str] = mmseqs_bundle.get("unique_prot_seq_sha256", {})
    uid_dir_hits: Dict[Tuple[str, str], Dict[str, Any]] = mmseqs_bundle.get("unique_pair_directed_hits", {})

    if prot_ok:
        if set(ent_to_uid.keys()) != set(prot_seq_by_key.keys()):
            raise Gate2SafeError("ERR_MMSEQS_ENTITY_KEYSET_MISMATCH")
        # LIVE sequence-to-unique-DB SHA verification (§230.3: catches mutated protein reusing old mapping!)
        for ek, live_seq in prot_seq_by_key.items():
            uid = ent_to_uid[ek]
            live_sha = hashlib.sha256(live_seq.encode("utf-8")).hexdigest()
            if uid_to_sha.get(uid) != live_sha or uid != ("PSEQ_" + live_sha[:16]):
                raise Gate2SafeError("ERR_MMSEQS_PROTEIN_SEQ_MAPPING_STALE")

    if (not prot_ok) or any_rfam_failed:
        return {
            "track_name": track_name, "n_enrolled": n_enr, "n_pairs": n_enr * (n_enr - 1) // 2,
            "G_components": None, "graph_complete": False, "estimand_status": "GRAPH_INCOMPLETE_SEARCH_FAILED",
            "cross_cluster_robustness_status": "UNAVAILABLE_GRAPH_INCOMPLETE",
            "prot_search_completed_ok": prot_ok, "any_rfam_search_failed_or_missing": any_rfam_failed,
            "components": [], "weights_by_pdb_id": {}, "pair_evidence": [],
        }

    ordered = sorted(enrolled_targets, key=lambda t: (t["initial_release_utc"], t["pdb_id"]))
    ids = [t["pdb_id"] for t in ordered]
    by_id = {t["pdb_id"]: t for t in ordered}
    adj: Dict[str, Set[str]] = {cid: set() for cid in ids}
    pair_evidence: List[Dict[str, Any]] = []

    for i in range(n_enr):
        for j in range(i + 1, n_enr):
            a_id, b_id = ids[i], ids[j]
            ta, tb = by_id[a_id], by_id[b_id]
            p_a = [e for e in ta["entities"] if e["norm_poly_type"] == "proteinChain"]
            p_b = [e for e in tb["entities"] if e["norm_poly_type"] == "proteinChain"]
            r_a = [e for e in ta["entities"] if e["norm_poly_type"] == "rnaSequence"]
            r_b = [e for e in tb["entities"] if e["norm_poly_type"] == "rnaSequence"]

            prot_edge = False
            prot_details: List[Dict[str, Any]] = []
            for ea in p_a:
                for eb in p_b:
                    ka, kb = f"{a_id}|E{ea['entity_id']}", f"{b_id}|E{eb['entity_id']}"
                    ua, ub = ent_to_uid[ka], ent_to_uid[kb]
                    if ua == ub:
                        h_self = uid_dir_hits.get((ua, ua))
                        if h_self is None or not h_self["qualifies"]:
                            raise Gate2SafeError("ERR_MMSEQS_MISSING_SELF_HIT_FOR_IDENTICAL_PROTEIN")
                        prot_edge = True
                        prot_details.append({"pair": [ka, kb], "unique_ids": [ua, ub], "identical_unique_prot_id": True, "self_hit": h_self, "qualifies": True})
                    else:
                        h_ab, h_ba = uid_dir_hits.get((ua, ub)), uid_dir_hits.get((ub, ua))
                        q_ab, q_ba = bool(h_ab and h_ab["qualifies"]), bool(h_ba and h_ba["qualifies"])
                        if q_ab or q_ba:
                            prot_edge = True
                        prot_details.append({"pair": [ka, kb], "unique_ids": [ua, ub], "a_to_b": h_ab, "b_to_a": h_ba, "qualifies": (q_ab or q_ba)})

            rna_edge = False
            rna_details: List[Dict[str, Any]] = []
            rfam_edge = False
            rfam_shared: Set[str] = set()
            for ea in r_a:
                for eb in r_b:
                    ka, kb = f"{a_id}|E{ea['entity_id']}", f"{b_id}|E{eb['entity_id']}"
                    nw = rna_global_nw_affine_exact(ea["canonical_seq"], eb["canonical_seq"])
                    if nw["edge_qualifies"]:
                        rna_edge = True
                    rna_details.append({"pair": [ka, kb], **nw})
                    ra, rb = rfam_by_rna_key[ka], rfam_by_rna_key[kb]
                    if ra["status"] == "RFAM_HIT_NONEMPTY" and rb["status"] == "RFAM_HIT_NONEMPTY":
                        sh = set(ra["rfam_accessions"]).intersection(set(rb["rfam_accessions"]))
                        if sh:
                            rfam_edge = True
                            rfam_shared.update(sh)

            union_edge = prot_edge or rna_edge or rfam_edge
            if union_edge:
                adj[a_id].add(b_id)
                adj[b_id].add(a_id)
            pair_evidence.append({
                "pair": [a_id, b_id], "union_edge": union_edge, "protein_edge": prot_edge,
                "rna_nw_edge": rna_edge, "rfam_family_edge": rfam_edge,
                "shared_rfam_accessions": sorted(rfam_shared),
                "protein_details": prot_details, "rna_nw_details": rna_details,
            })

    visited: Set[str] = set()
    raw_comps: List[List[str]] = []
    for cid in ids:
        if cid in visited:
            continue
        comp, q = [], [cid]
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
                "opaque_target_id": by_id[m]["opaque_target_id"], "component_id": f"C{g_idx:02d}",
                "component_size_ng": n_g, "G_components": G,
                "weight_rational": f"{w_frac.numerator}/{w_frac.denominator}",
                "weight_num": w_frac.numerator, "weight_den": w_frac.denominator, "weight_float64": float(w_frac),
            }
        assert c_sum == fractions.Fraction(1, G)
        components_out.append({
            "component_id": f"C{g_idx:02d}", "size_ng": n_g,
            "representative_pdb_id": members[0], "representative_release_utc": by_id[members[0]]["initial_release_utc"],
            "member_pdb_ids": members, "cluster_weight_sum_rational": f"{c_sum.numerator}/{c_sum.denominator}",
        })
    assert total_frac == fractions.Fraction(1, 1)
    max_ng = max(len(c) for c in raw_comps)
    return {
        "track_name": track_name, "n_enrolled": n_enr, "n_pairs": len(pair_evidence), "G_components": G,
        "graph_complete": True,
        "estimand_status": "NON_FORMAL_SMALL_GRAPH_DIAGNOSTIC_ONLY",
        "cross_cluster_robustness_status": "ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE" if G == 1 else "MULTI_CLUSTER_COMPONENT_GRAPH_NOT_PROVEN_INDEPENDENCE",
        "max_cluster_share_rational": f"{max_ng}/{n_enr}",
        "max_cluster_share_float64": round(max_ng / n_enr, 8),
        "weight_sum_check_exact_one": True,
        "components": components_out, "weights_by_pdb_id": weights_by_id, "pair_evidence": pair_evidence,
        "historical_cross_edge_ledger": {
            "never_bridges_main_cohort_graph": True,
            "within_56_homology_status": "HOMOLOGY_UNKNOWN_HASH_ONLY_IN_ENRICH56",
            "out_of_scope_homology_status": "UNKNOWN",
        },
    }


def freeze_track2_12node_cluster_graph(
    *,
    enrolled_targets: Sequence[Dict[str, Any]],
    expected_enrolled_anchors: Sequence[Dict[str, Any]],
    mmseqs_bundle: Dict[str, Any],
    rfam_by_rna_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Formal Track-2 12-node anchor-bound graph freeze entrypoint (§230.3 + §232.2!).
    ONLY this entrypoint can grant `CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3`, and ONLY after verifying:
    - Exact 12-node enrolled Track-2 anchor set, metadata, and recomputed composition/lengths;
    - Live protein DB SHA mapping;
    - Exact RNA query keyset (no extra keys), stdout-proven positive int lengths, and execution-bound seq SHAs;
    - Complete 66-pair graph!
    """
    if len(expected_enrolled_anchors) != 12:
        raise Gate2SafeError("ERR_FORMAL_FREEZE_REQUIRES_12_TRACK2_ANCHORS")
    exp_by_id = {a["pdb_id"]: a for a in expected_enrolled_anchors}
    got_ids = [t["pdb_id"] for t in enrolled_targets]
    if len(got_ids) != 12 or len(set(got_ids)) != 12 or set(got_ids) != set(exp_by_id.keys()):
        raise Gate2SafeError("ERR_GRAPH_ENROLLED_SET_MISMATCH")

    # Verify EVERY target's live sequences & ba1_copies against trusted Gate 1 anchors!
    for t in enrolled_targets:
        anc = exp_by_id[t["pdb_id"]]
        if t["opaque_target_id"] != anc["opaque_target_id"] or t["initial_release_utc"] != anc["initial_release_utc"]:
            raise Gate2SafeError("ERR_GRAPH_TARGET_METADATA_ANCHOR_MISMATCH")
        obs_sig, obs_len = compute_complex_comp_sig_and_len(t["entities"])
        if obs_sig != anc["composition_sig_sha256"] or obs_len != anc["total_ba1_len"]:
            raise Gate2SafeError("ERR_GRAPH_TARGET_SEQUENCE_ANCHOR_MISMATCH")

    res = _build_graph_core(
        enrolled_targets, mmseqs_bundle, rfam_by_rna_key, track_name="track2_ledger56_desc",
    )
    if res["graph_complete"]:
        assert res["n_enrolled"] == 12 and res["n_pairs"] == 66
        res["estimand_status"] = "CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3"
    return res


# =============================================================================
# 7. TRANSACTIONAL TWO-FILE ATOMIC PUBLISHER (§230.2: ZERO PARTIAL PUBLICATION!)
# =============================================================================
def write_json_atomic_verified(
    out_path: Path,
    obj: Dict[str, Any],
    *,
    link_fn: Callable[[str, str], None] = os.link,
    post_link_read_fn: Optional[Callable[[Path], bytes]] = None,
) -> str:
    if out_path.exists() or out_path.is_symlink():
        raise Gate2SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gate2_v3_", dir=str(out_path.parent))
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
        try:
            link_fn(str(tmp_path), str(out_path))
        except FileExistsError as e:
            raise Gate2SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS") from e
        linked = True
        tmp_path.unlink()
        reader = post_link_read_fn if post_link_read_fn is not None else (lambda p: p.read_bytes())
        if hashlib.sha256(reader(out_path)).hexdigest() != expected_sha:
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


def publish_two_json_files_atomically(
    out_dir: Path,
    files_ordered: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    link_fn: Callable[[str, str], None] = os.link,
    post_link_read_fn: Optional[Callable[[Path], bytes]] = None,
    post_publish_verify_fn: Optional[Callable[[Dict[str, str]], None]] = None,
) -> Dict[str, str]:
    """Stage ALL files in a private temp dir inside out_dir, verify hashes, link all via os.link(),
    run optional post_publish_verify_fn inside the rollback guard, and on ANY failure (e.g., EEXIST
    on second file or read-back verification error) roll back ONLY files newly linked by THIS call
    without ever deleting any pre-existing file! (§230.2)
    """
    if not files_ordered or len({fn for fn, _ in files_ordered}) != len(files_ordered):
        raise Gate2SafeError("ERR_INVALID_PUBLISH_BATCH")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, _ in files_ordered:
        dst = out_dir / fname
        if dst.exists() or dst.is_symlink():
            raise Gate2SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")

    stage_dir = Path(tempfile.mkdtemp(prefix=".stage_gate2_v3_", dir=str(out_dir)))
    staged: List[Tuple[str, Path, Path, str]] = []
    newly_linked: List[Path] = []
    try:
        for fname, obj in files_ordered:
            payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
            sha = hashlib.sha256(payload).hexdigest()
            sp = stage_dir / fname
            fd = os.open(str(sp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                view = memoryview(payload)
                w = 0
                while w < len(payload):
                    n = os.write(fd, bytes(view[w:]))
                    if n <= 0:
                        raise Gate2SafeError("ERR_ATOMIC_WRITE_FAILED")
                    w += n
                os.fsync(fd)
            finally:
                os.close(fd)
            if hashlib.sha256(sp.read_bytes()).hexdigest() != sha:
                raise Gate2SafeError("ERR_ATOMIC_STAGE_VERIFY_MISMATCH")
            staged.append((fname, sp, out_dir / fname, sha))

        reader = post_link_read_fn if post_link_read_fn is not None else (lambda p: p.read_bytes())
        shas: Dict[str, str] = {}
        for fname, sp, dst, sha in staged:
            try:
                link_fn(str(sp), str(dst))
            except FileExistsError as e:
                raise Gate2SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS") from e
            newly_linked.append(dst)
            if hashlib.sha256(reader(dst)).hexdigest() != sha:
                raise Gate2SafeError("ERR_ATOMIC_FINAL_VERIFY_MISMATCH")
            shas[fname] = sha
        if post_publish_verify_fn is not None:
            post_publish_verify_fn(shas)
        return shas
    except Exception:
        # Roll back ONLY files newly linked by THIS call; NEVER touch pre-existing files!
        for p in reversed(newly_linked):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


# =============================================================================
# 8. COMPREHENSIVE OFFLINE MOCK SELF-TEST CLOSING EVERY §230.2 & §230.3 ITEM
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

    def _exp_err(fn: Callable[[], Any], code: str) -> str:
        try:
            fn()
            raise AssertionError(f"Expected {code}")
        except Gate2SafeError as e:
            assert e.code == code, f"Expected {code}, got {e.code}"
            return e.code

    g1_anc = load_and_verify_gate1_enrolled12_anchors()
    assert g1_anc["in_process_verified_shas"]["taxonomy_provenance_ledger_sha256"] == PINNED_TAX_LEDGER_SHA256

    aas = "ACDEFGHIKLMNPQRSTVWY"
    synth_ids = [f"9M{i:02d}" for i in range(12)]
    synth_anchors: Dict[str, Dict[str, Any]] = {}
    synth_raw_entries: List[Dict[str, Any]] = []
    p_long_base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWD"
    for idx, cid in enumerate(synth_ids):
        cp, cr = (2, 3) if idx == 2 else (1, 1)
        if idx == 0:
            p_clean = p_long_base
        elif idx == 1:
            p_clean = p_long_base[:15] + "AAAAA" + p_long_base[20:]
        elif idx in (2, 3):
            p_clean = "DEFGHIKLMNPQRSTVWYAC" * 6
        else:
            pd = hashlib.sha256(f"sp3_{idx}".encode()).digest() + hashlib.sha256(f"sp3b_{idx}".encode()).digest() + hashlib.sha256(f"sp3c_{idx}".encode()).digest()
            p_clean = "".join(aas[pd[k] % 20] for k in range(80))
        rd = hashlib.sha256(f"sr3_{idx}".encode()).digest()
        r_clean = "".join("ACGU"[rd[k] % 4] for k in range(24))
        p_wrapped = f"\x09{p_clean[:10]}\x0b\x0c{p_clean[10:25]}\x0d\x0a{p_clean[25:]}\x20" if idx == 0 else p_clean
        csig, wlen = compute_complex_comp_sig_and_len([
            {"norm_poly_type": "proteinChain", "ba1_copies": cp, "canonical_seq": p_clean},
            {"norm_poly_type": "rnaSequence", "ba1_copies": cr, "canonical_seq": r_clean},
        ])
        rel_day = "2025-12-17T00:00:00Z" if idx < 8 else ("2026-01-14T00:00:00Z" if idx < 10 else "2026-01-21T00:00:00Z")
        synth_anchors[cid] = {
            "opaque_target_id": f"T{idx + 1:02d}", "pdb_id": cid, "initial_release_utc": rel_day,
            "revision_binding": ["REL", rel_day, rel_day, 1, 0], "ba1_proof_mode": "PROVEN_UNIQUE_1P_1R_ENTITIES",
            "total_ba1_len": wlen, "composition_sig_sha256": csig,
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
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2", "asym_ids": ["B"]}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": r_clean, "pdbx_seq_one_letter_code_can": r_clean}},
            ],
        })

    good_env = {
        "HTTP_PROXY": LOCKED_PROXY_URL, "HTTPS_PROXY": LOCKED_PROXY_URL,
        "http_proxy": LOCKED_PROXY_URL, "https_proxy": LOCKED_PROXY_URL,
        "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
    }

    def _mk_conn(spec: Dict[str, Any]):
        class _R:
            def __init__(self) -> None:
                self.status = spec.get("status", 200)
                self._chunks = list(spec.get("chunks", [b"{}"]))
                self._pos = 0
                self._headers = spec.get("headers", {"Content-Type": "application/json"})
                self._raise_on_read = spec.get("raise_on_read")
            def getheader(self, k: str, d: Any = None) -> Any:
                for hk, hv in self._headers.items():
                    if hk.lower() == k.lower():
                        return hv
                return d
            def read(self, n: int) -> bytes:
                if self._raise_on_read is not None and self._pos == self._raise_on_read[0]:
                    raise self._raise_on_read[1]
                if self._pos >= len(self._chunks):
                    return b""
                c = self._chunks[self._pos]
                self._pos += 1
                return c
            def close(self) -> None:
                pass
        class _C:
            def __init__(self, *a: Any, **kw: Any) -> None:
                pass
            def set_tunnel(self, *a: Any, **kw: Any) -> None:
                pass
            def request(self, *a: Any, **kw: Any) -> None:
                if "raise_on_request" in spec:
                    raise spec["raise_on_request"]
            def getresponse(self) -> _R:
                return _R()
            def close(self) -> None:
                pass
        return _C

    rev_body = json.dumps({"data": {"entries": list(reversed(synth_raw_entries))}}).encode("utf-8")
    wfn = lambda: "2026-06-01T00:00:00Z"
    ledger_ok, mv_ok = fetch_blind12_via_clash_single_shot(
        conn_factory=_mk_conn({"status": 200, "chunks": [rev_body], "headers": {"Content-Type": "application/json", "Content-Length": str(len(rev_body))}}),
        env=good_env, ordered_ids=synth_ids, anchors_by_id=synth_anchors, wall_utc_fn=wfn, arm_os_hard_watchdog=False,
    )
    assert ledger_ok["overall_pass"] is True and ledger_ok["write_started"] is True and mv_ok is not None
    # Verify ZERO digest fields inside minimal blind_model_view_v3 (§230.2)!
    mv_str = json.dumps(mv_ok)
    assert "composition_sig_sha256" not in mv_str and "canonical_seq_sha256" not in mv_str

    # 1. §230.2 Trusted Anchor Verifier regressions (T01/T02 swap, ba1_copies edit, empty targets, disk SHA mismatch!)
    ord_anc = [synth_anchors[c] for c in synth_ids]
    mv_bytes_ok = (json.dumps(mv_ok, indent=2, sort_keys=True) + "\n").encode("utf-8")
    mv_sha_ok = hashlib.sha256(mv_bytes_ok).hexdigest()
    bind_ok = verify_blind_model_view_against_trusted_anchors(mv_bytes_ok, expected_ordered_anchors=ord_anc, expected_model_view_disk_sha256=mv_sha_ok)
    assert bind_ok["anchor_binding_verified"] is True

    def _mut_mv(fn: Callable[[Dict[str, Any]], None]) -> bytes:
        c = json.loads(mv_bytes_ok.decode("utf-8"))
        fn(c)
        return (json.dumps(c, indent=2, sort_keys=True) + "\n").encode("utf-8")

    def _swap01(c: Dict[str, Any]) -> None:
        c["targets"][0], c["targets"][1] = c["targets"][1], c["targets"][0]
        c["targets"][0]["opaque_target_id"], c["targets"][1]["opaque_target_id"] = "T01", "T02"

    def _edit_copies(c: Dict[str, Any]) -> None:
        c["targets"][0]["entities"][0]["ba1_copies"] = 2
        c["targets"][0]["ba1_total_instances"] += 1
        c["targets"][0]["total_ba1_len"] += c["targets"][0]["entities"][0]["seq_len"]

    def _empty_targets(c: Dict[str, Any]) -> None:
        c["targets"] = []
        c["n_targets"] = 0

    s230_2_mv_guards = {
        "swap_t01_t02_rejected": _exp_err(lambda: verify_blind_model_view_against_trusted_anchors(_mut_mv(_swap01), expected_ordered_anchors=ord_anc), "ERR_MODEL_VIEW_ANCHOR_COMP_SIG_MISMATCH"),
        "edit_ba1_copies_rejected": _exp_err(lambda: verify_blind_model_view_against_trusted_anchors(_mut_mv(_edit_copies), expected_ordered_anchors=ord_anc), "ERR_MODEL_VIEW_ANCHOR_COMP_SIG_MISMATCH"),
        "empty_targets_rejected": _exp_err(lambda: verify_blind_model_view_against_trusted_anchors(_mut_mv(_empty_targets), expected_ordered_anchors=ord_anc), "ERR_MODEL_VIEW_ANCHOR_COUNT_MISMATCH"),
        "wrong_disk_sha_rejected": _exp_err(lambda: verify_blind_model_view_against_trusted_anchors(mv_bytes_ok, expected_ordered_anchors=ord_anc, expected_model_view_disk_sha256="0" * 64), "ERR_MODEL_VIEW_EXTERNAL_SHA_MISMATCH"),
    }

    # 2. §230.2 Transactional Two-File Publication Rollback Regression!
    td_pub = Path(tempfile.mkdtemp(prefix="g2v3_pub_"))
    try:
        # Simulate race: second file appears right when second os.link runs -> MUST roll back first newly-linked file & leave pre-existing second file intact!
        link_calls = [0]
        def _race_second(src: str, dst: str) -> None:
            link_calls[0] += 1
            if link_calls[0] == 2:
                Path(dst).write_bytes(b"PREEXISTING_SECOND")
            os.link(src, dst)
        pub_rollback_err = _exp_err(
            lambda: publish_two_json_files_atomically(td_pub, [("first.json", {"a": 1}), ("second.json", {"b": 2})], link_fn=_race_second),
            "ERR_OUTPUT_PATH_ALREADY_EXISTS",
        )
        assert (not (td_pub / "first.json").exists()) and (td_pub / "second.json").read_bytes() == b"PREEXISTING_SECOND"
        # Clean transactional publish succeeds
        td_pub2 = td_pub / "clean"
        shas_pub = publish_two_json_files_atomically(td_pub2, [("first.json", {"a": 1}), ("second.json", {"b": 2})])
        assert len(shas_pub) == 2 and (td_pub2 / "first.json").is_file() and (td_pub2 / "second.json").is_file()
    finally:
        shutil.rmtree(td_pub, ignore_errors=True)

    # Transport 5B + HTTP 200 + TimeoutError + write_started check
    l_5b, _ = fetch_blind12_via_clash_single_shot(
        conn_factory=_mk_conn({"status": 200, "chunks": [b"12345"], "raise_on_read": (1, TimeoutError("t"))}),
        env=good_env, ordered_ids=synth_ids, anchors_by_id=synth_anchors, wall_utc_fn=wfn, arm_os_hard_watchdog=False,
    )
    assert l_5b["write_started"] is True and l_5b["post_sent"] is True and l_5b["http_status"] == 200 and l_5b["bytes_read"] == 5

    # 3. §230.3 + §232.2 Anchor-Bound Formal 12-Node Graph Freeze + Strict cmscan Query Length & Content-SHA Regressions!
    graph_targets: List[Dict[str, Any]] = []
    prot_by_ek: Dict[str, str] = {}
    rna_lens: Dict[str, int] = {}
    rna_shas: Dict[str, str] = {}
    for rrow, mtgt in zip(ledger_ok["reconciliation_rows"], mv_ok["targets"]):
        ents_g = []
        for re_m, me_m in zip(rrow["entity_digest_map"], mtgt["entities"]):
            ek = f"{rrow['pdb_id']}|E{re_m['rcsb_entity_id']}"
            if me_m["norm_poly_type"] == "proteinChain":
                prot_by_ek[ek] = me_m["canonical_seq"]
            else:
                rna_lens[ek] = me_m["seq_len"]
                rna_shas[ek] = hashlib.sha256(me_m["canonical_seq"].encode("utf-8")).hexdigest()
            ents_g.append({"entity_id": re_m["rcsb_entity_id"], "norm_poly_type": me_m["norm_poly_type"], "ba1_copies": me_m["ba1_copies"], "canonical_seq": me_m["canonical_seq"]})
        graph_targets.append({
            "opaque_target_id": rrow["opaque_target_id"], "pdb_id": rrow["pdb_id"],
            "initial_release_utc": rrow["initial_release_utc"], "entities": ents_g,
        })

    mm_bundle = run_mmseqs2_protein_edges_dedup(prot_by_ek)
    valid_stdout = "".join(f"Query:       {k}  [L={v}]\n" for k, v in sorted(rna_lens.items())) + "[ok]\n"
    valid_tbl = (
        "# target name accession query name accession mdl mdl from mdl to seq from seq to strand trunc pass gc bias score E-value inc description\n"
        "U1 RF00003 9M04|E2 - cm 1 24 1 24 + no 1 0.50 0.0 42.1 1.2e-10 ! U1_snRNA\n"
        "U1 RF00003 9M05|E2 - cm 1 24 1 24 + no 1 0.50 0.0 40.5 3.4e-10 ! U1_snRNA\n"
        "# [ok]\n"
    )
    rfam_ok = parse_cmscan_rfam_tblout_strict(valid_tbl, valid_stdout, rna_lens, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas)
    g_formal = freeze_track2_12node_cluster_graph(
        enrolled_targets=graph_targets, expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_ok,
    )
    assert g_formal["graph_complete"] is True and g_formal["G_components"] == 9 and g_formal["n_pairs"] == 66
    assert g_formal["estimand_status"] == "CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3"

    # §232.2: Diagnostic single-node core NEVER emits formal frozen status!
    single_gt = graph_targets[:1]
    single_mm = run_mmseqs2_protein_edges_dedup({"9M00|E1": prot_by_ek["9M00|E1"]})
    single_diag = _build_graph_core(single_gt, single_mm, {"9M00|E2": rfam_ok["9M00|E2"]}, track_name="diag_single")
    assert single_diag["estimand_status"] == "NON_FORMAL_SMALL_GRAPH_DIAGNOSTIC_ONLY"

    # ALL §230.3 + §232.2 counterexamples caught!
    gt_mut_prot = json.loads(json.dumps(graph_targets))
    gt_mut_prot[1]["entities"][0]["canonical_seq"] = "A" * len(gt_mut_prot[1]["entities"][0]["canonical_seq"])
    anc_mut = json.loads(json.dumps(ord_anc))
    ms_sig, ms_len = compute_complex_comp_sig_and_len(gt_mut_prot[1]["entities"])
    anc_mut[1]["composition_sig_sha256"] = ms_sig
    anc_mut[1]["total_ba1_len"] = ms_len

    # §232.2 exact counterexample: L=16 zero-hit receipt fed to L=24 formal cohort!
    bad_lens_16 = dict(rna_lens)
    bad_lens_16["9M04|E2"] = 16
    bad_stdout_16 = "".join(f"Query:       {k}  [L={v}]\n" for k, v in sorted(bad_lens_16.items())) + "[ok]\n"
    rfam_l16 = parse_cmscan_rfam_tblout_strict("# [ok]\n", bad_stdout_16, bad_lens_16, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas)
    rfam_nolen = json.loads(json.dumps(rfam_ok))
    for v in rfam_nolen.values():
        v.pop("stdout_query_len_verified", None)
    rfam_extra = json.loads(json.dumps(rfam_ok))
    rfam_extra["9M99|E2"] = {"status": "RFAM_CONFIRMED_ZERO_HITS", "rfam_accessions": [], "stdout_query_len_verified": 24, "query_seq_sha256": "0" * 64}
    rfam_stale_sha = json.loads(json.dumps(rfam_ok))
    rfam_stale_sha["9M04|E2"]["query_seq_sha256"] = "f" * 64

    s230_3_guards = {
        "subset_11_nodes_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=graph_targets[:11], expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_ok),
            "ERR_GRAPH_ENROLLED_SET_MISMATCH",
        ),
        "mutated_seq_vs_anchor_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=gt_mut_prot, expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_ok),
            "ERR_GRAPH_TARGET_SEQUENCE_ANCHOR_MISMATCH",
        ),
        "stale_mmseqs_mapping_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=gt_mut_prot, expected_enrolled_anchors=anc_mut, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_ok),
            "ERR_MMSEQS_PROTEIN_SEQ_MAPPING_STALE",
        ),
        "mismatched_l16_vs_l24_rfam_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=graph_targets, expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_l16),
            "ERR_RFAM_QUERY_LEN_MISMATCH_OR_MISSING",
        ),
        "deleted_stdout_len_proof_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=graph_targets, expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_nolen),
            "ERR_RFAM_QUERY_LEN_MISMATCH_OR_MISSING",
        ),
        "extra_unexpected_rfam_query_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=graph_targets, expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_extra),
            "ERR_RFAM_UNEXPECTED_QUERY_KEY",
        ),
        "equal_len_stale_query_seq_sha_rejected": _exp_err(
            lambda: freeze_track2_12node_cluster_graph(enrolled_targets=graph_targets, expected_enrolled_anchors=ord_anc, mmseqs_bundle=mm_bundle, rfam_by_rna_key=rfam_stale_sha),
            "ERR_RFAM_QUERY_SEQ_SHA_MISMATCH",
        ),
        "single_node_diag_core_never_formal": single_diag["estimand_status"],
        "bare_ok_without_stdout_query_proof_rejected": _exp_err(
            lambda: parse_cmscan_rfam_tblout_strict("# [ok]\n", "[ok]\n", rna_lens, cmscan_exit_code=0),
            "ERR_CMSCAN_MISSING_PER_QUERY_EXECUTION_EVIDENCE",
        ),
        "data_after_ok_footer_rejected": _exp_err(
            lambda: parse_cmscan_rfam_tblout_strict("# [ok]\nU1 RF00003 9M04|E2 - cm 1 24 1 24 + no 1 0.50 0.0 42.1 1.2e-10 ! U1\n", valid_stdout, rna_lens, cmscan_exit_code=0),
            "ERR_CMSCAN_TBLOUT_DATA_AFTER_OK_FOOTER",
        ),
        "nan_score_rejected": _exp_err(
            lambda: parse_cmscan_rfam_tblout_strict("U1 RF00003 9M04|E2 - cm 1 24 1 24 + no 1 0.50 0.0 NaN 1.2e-10 ! U1\n# [ok]\n", valid_stdout, rna_lens, cmscan_exit_code=0),
            "ERR_CMSCAN_TBLOUT_INVALID_SCORE_OR_EVALUE",
        ),
        "negative_evalue_rejected": _exp_err(
            lambda: parse_cmscan_rfam_tblout_strict("U1 RF00003 9M04|E2 - cm 1 24 1 24 + no 1 0.50 0.0 42.1 -1.0e-5 ! U1\n# [ok]\n", valid_stdout, rna_lens, cmscan_exit_code=0),
            "ERR_CMSCAN_TBLOUT_INVALID_SCORE_OR_EVALUE",
        ),
    }

    return {
        "schema": "phase5_card5_gate2_blind_inputs_mock_audit_v4",
        "runtime": {"uid": uid, "gid": gid, "python": sys.version.split()[0], "network_hard_blocked": net_blocked},
        "in_process_verified_gate1_anchors": g1_anc["in_process_verified_shas"],
        "codex1_230_2_model_view_and_transactional_publish": {
            "model_view_zero_digests": ("composition_sig_sha256" not in mv_str and "canonical_seq_sha256" not in mv_str),
            "write_started_present_on_ok_and_fail": [ledger_ok["write_started"], l_5b["write_started"]],
            "trusted_anchor_binding_guards": s230_2_mv_guards,
            "transactional_second_file_eexist_rollback": pub_rollback_err,
        },
        "codex1_230_3_anchor_bound_formal_graph_freeze": {
            "formal_G_components": g_formal["G_components"],
            "formal_n_pairs": g_formal["n_pairs"],
            "guards": s230_3_guards,
        },
        "ALL_TESTS_PASS": True,
    }


def run_live_blind12_fetch(expected_script_sha256: str, out_dir: Path) -> Tuple[str, Optional[str], bool, str]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise Gate2SafeError("ERR_MUST_RUN_AS_NOBODY")
    if _sha256_file(Path(__file__).resolve()) != expected_script_sha256.lower():
        raise Gate2SafeError("ERR_SCRIPT_SELF_SHA_MISMATCH")
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise Gate2SafeError("ERR_LIVE_OUTPUT_DIR_NOT_EMPTY_OR_MISSING")

    anc = load_and_verify_gate1_enrolled12_anchors()
    ledger, model_view = fetch_blind12_via_clash_single_shot(
        conn_factory=http.client.HTTPSConnection,
        env=dict(os.environ),
        ordered_ids=anc["enrolled12_ids"],
        anchors_by_id=anc["anchors_by_id"],
        arm_os_hard_watchdog=True,
    )
    ledger["in_process_verified_gate1_anchors"] = anc["in_process_verified_shas"]
    ledger["enrolled12_ids_sha256"] = anc["enrolled12_ids_sha256"]
    ledger["enrolled12_bindings_sha256"] = anc["enrolled12_bindings_sha256"]

    if model_view is not None and ledger["overall_pass"] is True:
        mv_bytes = (json.dumps(model_view, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ledger["blind_model_view_disk_sha256"] = hashlib.sha256(mv_bytes).hexdigest()
        shas = publish_two_json_files_atomically(
            out_dir,
            [
                ("blind_model_view_v4_nobody.json", model_view),
                ("blind_reconciliation_ledger_v4_nobody.json", ledger),
            ],
            post_publish_verify_fn=lambda published_shas: verify_blind_model_view_against_trusted_anchors(
                (out_dir / "blind_model_view_v4_nobody.json").read_bytes(),
                expected_ordered_anchors=anc["ordered_anchors"],
                expected_model_view_disk_sha256=published_shas["blind_model_view_v4_nobody.json"],
            ),
        )
        return shas["blind_reconciliation_ledger_v4_nobody.json"], shas["blind_model_view_v4_nobody.json"], True, "OK"

    led_sha = write_json_atomic_verified(out_dir / "blind_reconciliation_ledger_v4_nobody.json", ledger)
    return led_sha, None, False, str(ledger["error_code"])


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GATE2_BLIND_V4_ERROR:ERR_INVALID_CLI_ARGS", file=sys.stderr)
        sys.exit(2)


def main() -> None:
    if os.geteuid() != 65534 or os.getegid() != 65534:
        print("GATE2_BLIND_V4_ERROR:ERR_MUST_RUN_AS_NOBODY", file=sys.stderr)
        sys.exit(2)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("GATE2_BLIND_V4_ERROR:ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY", file=sys.stderr)
        sys.exit(2)
    parser = _SafeArgumentParser(add_help=False)
    parser.add_argument("--mock_self_test", action="store_true")
    parser.add_argument("--run_blind12_live", action="store_true")
    parser.add_argument("--confirm_gate2_blind12_clash_only", action="store_true")
    parser.add_argument("--expected_script_sha256", type=str, default=None)
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    try:
        if args.mock_self_test and args.run_blind12_live:
            raise Gate2SafeError("ERR_MUTUALLY_EXCLUSIVE_MODES")
        if args.mock_self_test:
            if not args.out_json:
                raise Gate2SafeError("ERR_OUT_JSON_REQUIRED")
            res = run_mock_self_test()
            sha = write_json_atomic_verified(Path(args.out_json), res)
            print(f"GATE2_BLIND_V4_MOCK_OK sha256={sha}")
            return
        if args.run_blind12_live:
            if not (args.confirm_gate2_blind12_clash_only and args.expected_script_sha256 and args.out_dir):
                raise Gate2SafeError("ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED")
            led_sha, mv_sha, ok, ec = run_live_blind12_fetch(args.expected_script_sha256, Path(args.out_dir))
            if ok:
                print(f"GATE2_BLIND_V4_LIVE_OK ledger_sha256={led_sha} model_view_sha256={mv_sha}")
                return
            print(f"GATE2_BLIND_V4_LIVE_FAILED code={ec} ledger_sha256={led_sha}", file=sys.stderr)
            sys.exit(1)
        raise Gate2SafeError("ERR_NO_MODE_SELECTED")
    except Gate2SafeError as e:
        print(f"GATE2_BLIND_V4_ERROR:{e.code}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
