#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 1 Full-Window Metadata Cohort Pipeline v6 (Codex #1 §222.3 closure).

Supersedes Gate 1 v4 (dc12146e, retained untouched) by closing ALL Codex #1 §220.3 items
(timestamps, streaming cumulative byte cap, integer ceiling, split response_parsed_ok vs
semantic pass_ok, full per-row/per-track/overlap semantic replay, container/asym parity,
and strict enrich56 v3 supplement semantic validation) while preserving 100% of v4's
verified guarantees and Errata v1.5 (96076990).
"""

from __future__ import annotations

import argparse
import base64
import copy
import datetime
import hashlib
import http.client
import json
import math
import os
import re
import signal
import socket
import ssl
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"

# =============================================================================
# FROZEN GATE 1 PARAMETERS, SEPARATED CAPS & TRANSPORT CONSTANTS (§216.3)
# =============================================================================
LOCKED_WINDOW_START_UTC = "2025-12-01T00:00:00Z"
LOCKED_WINDOW_END_UTC = "2026-12-01T00:00:00Z"
LOCKED_N_CAP = 12
LOCKED_MAX_BA1_RESIDUES = 1024

PINNED_BASE_LEDGER_SHA256 = "097b3dce1144168b55a51f60a5acdef963f1268d1b64f6889b47bdfdfbba2f0a"
EXPECTED_ENRICHED56_COUNT = 56
LOCKED_SORTED_56_IDS_SHA256 = "c59244ff38ed24e27f930256e490030765281d01ef47eed57dba07bb02b6acee"

LOCKED_PROXY_HOST = "127.0.0.1"
LOCKED_PROXY_PORT = 7890
LOCKED_PROXY_URL = "http://127.0.0.1:7890"
LOCKED_USER_AGENT = "python-http-client/3.11"

LOCKED_SEARCH_HOST = "search.rcsb.org"
LOCKED_SEARCH_PATH = "/rcsbsearch/v2/query"
LOCKED_GRAPHQL_HOST = "data.rcsb.org"
LOCKED_GRAPHQL_PATH = "/graphql"
ALLOWED_TARGETS: Set[Tuple[str, str, str]] = {
    ("POST", LOCKED_SEARCH_HOST, LOCKED_SEARCH_PATH),
    ("POST", LOCKED_GRAPHQL_HOST, LOCKED_GRAPHQL_PATH),
}

LOCKED_PAGE_SIZE = 100
LOCKED_GRAPHQL_BATCH_SIZE = 25
LOCKED_SOCKET_TIMEOUT_S = 30.0
LOCKED_TOTAL_BUDGET_S = 300.0
LOCKED_STREAM_CHUNK_BYTES = 8192

# Separated caps (§216.3.2): single HTTP response vs cumulative HTTP responses vs synthetic bundle!
LOCKED_MAX_SINGLE_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB per response
LOCKED_MAX_TOTAL_RESPONSE_BYTES = 64 * 1024 * 1024   # 64 MiB cumulative per run
LOCKED_MAX_BUNDLE_BYTES = 64 * 1024 * 1024           # 64 MiB max synthetic replay bundle
LOCKED_MAX_PAGES = 500
LOCKED_MAX_TOTAL_REQUESTS = 200

STAGE_ORDER: Tuple[str, str, str, str] = ("pass1_search", "pass1_gql", "pass2_search", "pass2_gql")

ALLOWED_CANONICAL_AA: Set[str] = set("ACDEFGHIKLMNPQRSTVWY")
ALLOWED_CANONICAL_RNA: Set[str] = set("ACGU")
FORBIDDEN_ANYWHERE_KEYS: Set[str] = {
    "coordinates", "coords", "transform_matrix", "symmetry_matrices",
    "pdbx_struct_oper_list", "pdbx_struct_assembly_gen", "matrix", "vector",
    "modeled_residue_mask", "resolved_residues", "contacts", "interfaces",
    "title", "abstract", "rcsb_primary_citation", "emdb_map", "density",
    "em_3d_reconstruction", "templates", "mutations", "__schema", "__type",
}
_RE_ISO_UTC = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z$")
_RE_PDB_ID = re.compile(r"^[0-9][0-9A-Za-z]{3}$")
_RE_ASCII_WS = re.compile(r"[\x09\x0a\x0b\x0c\x0d\x20]+")
_RE_ANY_WS = re.compile(r"\s")


class Gate1SafeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
        self.post_sent = False
        self.write_started = False
        self.http_status: Optional[int] = None
        self.bytes_read: int = 0
        self.post_sent_utc: Optional[str] = None


def _block_network_for_offline_mode() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE1_V6_OFFLINE_MODE")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE1_V6_OFFLINE_MODE")

    socket.socket = _BlockedSocket  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def normalize_pdb_id(raw_id: Any) -> str:
    if type(raw_id) is not str or not _RE_PDB_ID.fullmatch(raw_id):
        raise Gate1SafeError("ERR_INVALID_PDB_ID_FORMAT")
    return raw_id.upper()


def strip_ascii_ws_upper(raw_seq: Optional[str]) -> Optional[str]:
    if type(raw_seq) is not str:
        return None
    cleaned = _RE_ASCII_WS.sub("", raw_seq).upper()
    return cleaned if len(cleaned) > 0 else None


def canonicalize_seq_sha256(raw_can_seq: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    cleaned = strip_ascii_ws_upper(raw_can_seq)
    if cleaned is None:
        return None, None
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest(), len(cleaned)


def parse_strict_utc_timestamp(ts: Any) -> datetime.datetime:
    if type(ts) is not str:
        raise Gate1SafeError("ERR_TIMESTAMP_NOT_STR")
    m = _RE_ISO_UTC.fullmatch(ts)
    if not m:
        raise Gate1SafeError("ERR_INVALID_UTC_FORMAT")
    yr, mo, dy, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime.datetime(yr, mo, dy, hh, mm, ss, tzinfo=datetime.timezone.utc)
    except ValueError as e:
        raise Gate1SafeError("ERR_INVALID_UTC_CALENDAR_DATE") from e


def compute_required_two_pass_requests(
    n_entries: int,
    page_size: int = LOCKED_PAGE_SIZE,
    graphql_batch_size: int = LOCKED_GRAPHQL_BATCH_SIZE,
) -> int:
    """Exact integer two-pass request count (§216.3.2 & §220.3: zero float OverflowError on huge N!)."""
    if type(n_entries) is not int or n_entries < 0:
        raise Gate1SafeError("ERR_INVALID_ENTRY_COUNT")
    if n_entries == 0:
        return 2
    search_pages_per_pass = (n_entries // page_size) + 1
    gql_batches_per_pass = (n_entries + graphql_batch_size - 1) // graphql_batch_size
    return 2 * (search_pages_per_pass + gql_batches_per_pass)


def validate_proxy_environment(env: Dict[str, str]) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if env.get(var) != LOCKED_PROXY_URL:
            raise Gate1SafeError("ERR_PROXY_ENV_VIOLATION")
    for var in ("NO_PROXY", "no_proxy"):
        val = env.get(var, "")
        toks = {t.strip().lower() for t in val.split(",") if t.strip()}
        if not toks.issubset({"localhost", "127.0.0.1", "::1"}):
            raise Gate1SafeError("ERR_NO_PROXY_BYPASS_VIOLATION")


def build_strict_tls_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


# =============================================================================
# FROZEN QUERIES & EXTERNAL QUERY MANIFEST SHA
# =============================================================================
def build_frozen_search_payload(start: int, rows: int = LOCKED_PAGE_SIZE) -> Dict[str, Any]:
    return {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": LOCKED_WINDOW_START_UTC}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": LOCKED_WINDOW_END_UTC}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_RNA", "operator": "greater_or_equal", "value": 1}},
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": int(start), "rows": int(rows)},
            "sort": [
                {"sort_by": "rcsb_accession_info.initial_release_date", "direction": "asc"},
                {"sort_by": "rcsb_id", "direction": "asc"},
            ],
            "results_verbosity": "minimal",
        },
    }


FROZEN_GRAPHQL_DETAIL_QUERY = """
query Gate1EntryDetails($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_entry_container_identifiers {
      entry_id
      assembly_ids
      polymer_entity_ids
    }
    pdbx_database_status {
      status_code
    }
    pdbx_database_PDB_obs_spr {
      id
      pdb_id
      replace_pdb_id
    }
    rcsb_accession_info {
      initial_release_date
      revision_date
      major_revision
      minor_revision
    }
    exptl {
      method
    }
    assemblies {
      rcsb_assembly_container_identifiers {
        assembly_id
      }
      rcsb_assembly_info {
        polymer_entity_count
        polymer_entity_instance_count
        polymer_entity_instance_count_protein
        polymer_entity_instance_count_RNA
        polymer_entity_instance_count_DNA
        polymer_entity_instance_count_nucleic_acid_hybrid
        polymer_monomer_count
      }
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        entity_id
        asym_ids
      }
      entity_poly {
        type
        pdbx_seq_one_letter_code
        pdbx_seq_one_letter_code_can
      }
      rcsb_entity_source_organism {
        ncbi_taxonomy_id
        ncbi_scientific_name
      }
      rcsb_polymer_entity {
        rcsb_source_part_count
      }
    }
  }
}
""".strip()

FROZEN_GRAPHQL_REVISION_PASS2_QUERY = """
query Gate1RevisionCheck($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    pdbx_database_status {
      status_code
    }
    rcsb_accession_info {
      initial_release_date
      revision_date
      major_revision
      minor_revision
    }
  }
}
""".strip()


def compute_frozen_queries_manifest_sha256(page_size: int = LOCKED_PAGE_SIZE) -> str:
    manifest = {
        "search_start0": build_frozen_search_payload(0, page_size),
        "graphql_detail": FROZEN_GRAPHQL_DETAIL_QUERY,
        "graphql_rev_pass2": FROZEN_GRAPHQL_REVISION_PASS2_QUERY,
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


FROZEN_QUERIES_MANIFEST_SHA256 = compute_frozen_queries_manifest_sha256(LOCKED_PAGE_SIZE)


# =============================================================================
# STRICT CLOSED JSON PARSER & 1-TO-1 ONLINE RAW SCHEMAS
# =============================================================================
def _reject_dup_or_forbidden_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise Gate1SafeError("ERR_DUPLICATE_JSON_KEY")
        if k in FORBIDDEN_ANYWHERE_KEYS:
            raise Gate1SafeError("ERR_FORBIDDEN_KEY")
        d[k] = v
    return d


def strict_json_loads(raw_bytes: bytes, max_bytes: int = LOCKED_MAX_SINGLE_RESPONSE_BYTES) -> Any:
    if len(raw_bytes) > max_bytes:
        raise Gate1SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP")
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        raise Gate1SafeError("ERR_INVALID_UTF8_RESPONSE") from e
    try:
        obj = json.loads(text, object_pairs_hook=_reject_dup_or_forbidden_keys)
    except json.JSONDecodeError as e:
        raise Gate1SafeError("ERR_NON_JSON_RESPONSE") from e
    if isinstance(obj, dict) and "errors" in obj:
        raise Gate1SafeError("ERR_GRAPHQL_ERRORS_PRESENT")
    return obj


def _is_finite_json_number(val: Any) -> bool:
    if type(val) is float:
        return math.isfinite(val)
    if type(val) is int:
        try:
            return math.isfinite(float(val))
        except OverflowError:
            return False
    return False


def validate_strict_schema(obj: Any, schema: Dict[str, Any]) -> None:
    if obj is None:
        if schema.get("nullable", False):
            return
        raise Gate1SafeError("ERR_SCHEMA_NULL_NOT_ALLOWED")
    kind = schema["type"]
    if kind == "object":
        if type(obj) is not dict:
            raise Gate1SafeError("ERR_SCHEMA_EXPECTED_OBJECT")
        props = schema["properties"]
        allowed = set(props.keys())
        required = set(schema.get("required", allowed))
        got = set(obj.keys())
        for k in got:
            if k in FORBIDDEN_ANYWHERE_KEYS:
                raise Gate1SafeError("ERR_FORBIDDEN_KEY")
        if not got.issubset(allowed):
            raise Gate1SafeError("ERR_SCHEMA_UNKNOWN_KEYS")
        if not required.issubset(got):
            raise Gate1SafeError("ERR_SCHEMA_MISSING_KEYS")
        for k in sorted(got):
            validate_strict_schema(obj[k], props[k])
    elif kind == "array":
        if type(obj) is not list:
            raise Gate1SafeError("ERR_SCHEMA_EXPECTED_ARRAY")
        for item in obj:
            validate_strict_schema(item, schema["items"])
    elif kind == "str":
        if type(obj) is not str:
            raise Gate1SafeError("ERR_SCHEMA_EXPECTED_STR")
        if schema.get("non_empty", False) and len(obj) == 0:
            raise Gate1SafeError("ERR_SCHEMA_EMPTY_STR")
        if "enum" in schema and obj not in schema["enum"]:
            raise Gate1SafeError("ERR_SCHEMA_ENUM_VIOLATION")
    elif kind == "int":
        if type(obj) is not int:
            raise Gate1SafeError("ERR_SCHEMA_EXPECTED_INT")
        if "min" in schema and obj < schema["min"]:
            raise Gate1SafeError("ERR_SCHEMA_INT_LT_MIN")
    elif kind == "number":
        if not _is_finite_json_number(obj):
            raise Gate1SafeError("ERR_SCHEMA_EXPECTED_NUMBER")
    else:
        raise Gate1SafeError("ERR_INTERNAL_SCHEMA")


def validate_and_extract_search_response(
    parsed: Any,
    on_first_valid_id: Optional[Callable[[str], None]] = None,
) -> Tuple[int, List[str]]:
    if type(parsed) is not dict:
        raise Gate1SafeError("ERR_SCHEMA_EXPECTED_OBJECT")
    allowed_top = {"query_id", "result_type", "total_count", "result_set"}
    req_top = {"total_count", "result_set"}
    got_top = set(parsed.keys())
    if not got_top.issubset(allowed_top):
        raise Gate1SafeError("ERR_SCHEMA_UNKNOWN_KEYS")
    if not req_top.issubset(got_top):
        raise Gate1SafeError("ERR_SCHEMA_MISSING_KEYS")
    if "query_id" in parsed and (type(parsed["query_id"]) is not str or len(parsed["query_id"]) == 0):
        raise Gate1SafeError("ERR_SCHEMA_EXPECTED_STR")
    if "result_type" in parsed and parsed["result_type"] != "entry":
        raise Gate1SafeError("ERR_SCHEMA_ENUM_VIOLATION")
    tot = parsed["total_count"]
    if type(tot) is not int or tot < 0:
        raise Gate1SafeError("ERR_SCHEMA_EXPECTED_INT")
    rset = parsed["result_set"]
    if type(rset) is not list:
        raise Gate1SafeError("ERR_SCHEMA_EXPECTED_ARRAY")

    out_ids: List[str] = []
    for elem in rset:
        if type(elem) is str:
            cid = normalize_pdb_id(elem)
        elif type(elem) is dict:
            ek = set(elem.keys())
            if ek not in ({"identifier"}, {"identifier", "score"}):
                raise Gate1SafeError("ERR_SCHEMA_UNKNOWN_KEYS")
            if "score" in elem and not _is_finite_json_number(elem["score"]):
                raise Gate1SafeError("ERR_SCHEMA_EXPECTED_NUMBER")
            cid = normalize_pdb_id(elem["identifier"])
        else:
            raise Gate1SafeError("ERR_SCHEMA_EXPECTED_OBJECT")
        if len(out_ids) == 0 and on_first_valid_id is not None:
            on_first_valid_id(cid)
        out_ids.append(cid)
    return tot, out_ids


RAW_GRAPHQL_DETAIL_RESPONSE_SCHEMA: Dict[str, Any] = {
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
                            "pdbx_database_PDB_obs_spr": {
                                "type": "array",
                                "nullable": True,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "str", "nullable": True},
                                        "pdb_id": {"type": "str", "nullable": True},
                                        "replace_pdb_id": {"type": "str", "nullable": True},
                                    },
                                },
                            },
                            "rcsb_accession_info": {
                                "type": "object",
                                "properties": {
                                    "initial_release_date": {"type": "str", "non_empty": True},
                                    "revision_date": {"type": "str", "non_empty": True},
                                    "major_revision": {"type": "int", "min": 1},
                                    "minor_revision": {"type": "int", "min": 0},
                                },
                            },
                            "exptl": {
                                "type": "array",
                                "nullable": True,
                                "items": {"type": "object", "properties": {"method": {"type": "str", "nullable": True}}},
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
                                                "polymer_monomer_count": {"type": "int", "min": 0, "nullable": True},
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
                                        "rcsb_entity_source_organism": {
                                            "type": "array",
                                            "nullable": True,
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "ncbi_taxonomy_id": {"type": "int", "min": 1, "nullable": True},
                                                    "ncbi_scientific_name": {"type": "str", "nullable": True},
                                                },
                                            },
                                        },
                                        "rcsb_polymer_entity": {
                                            "type": "object",
                                            "nullable": True,
                                            "properties": {"rcsb_source_part_count": {"type": "int", "min": 0, "nullable": True}},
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

RAW_GRAPHQL_REV_PASS2_SCHEMA: Dict[str, Any] = {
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
                                    "major_revision": {"type": "int", "min": 1},
                                    "minor_revision": {"type": "int", "min": 0},
                                },
                            },
                        },
                    },
                }
            },
        }
    },
}


# =============================================================================
# TAXONOMY CLASSIFIER (JSON MAP OR OFFICIAL SHA-PINNED NCBI nodes.dmp)
# =============================================================================
def load_ncbi_nodes_dmp_viral_resolver(dmp_path: Path, expected_sha256: str) -> Callable[[int], Optional[bool]]:
    """Load official NCBI taxonomy nodes.dmp (SHA-pinned) -> deterministic tri-state resolver:
    True = Viruses (10239), False = Cellular organisms (131567), None = Other/Synthetic/Unclassified/Unknown."""
    raw = dmp_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
        raise Gate1SafeError("ERR_TAXONOMY_NODES_DMP_SHA_MISMATCH")
    parent: Dict[int, int] = {}
    for line in raw.decode("utf-8", errors="strict").splitlines():
        if not line:
            continue
        parts = line.split("\t|\t")
        if len(parts) < 2:
            continue
        tid = int(parts[0].strip())
        pid = int(parts[1].strip())
        parent[tid] = pid

    cache: Dict[int, Optional[bool]] = {}

    def resolve(tax_id: int) -> Optional[bool]:
        if tax_id in cache:
            return cache[tax_id]
        if tax_id not in parent:
            cache[tax_id] = None
            return None
        cur = tax_id
        seen: Set[int] = set()
        res: Optional[bool] = None
        while cur not in seen:
            seen.add(cur)
            if cur == 10239:  # Viruses
                res = True
                break
            if cur in (28384, 12908, 32630):  # other sequences / unclassified / synthetic
                res = None
                break
            if cur == 131567:  # cellular organisms (Bacteria/Archaea/Eukaryota)
                res = False
                break
            nxt = parent.get(cur)
            if nxt is None or nxt == cur:
                break
            cur = nxt
        cache[tax_id] = res
        return res

    return resolve


def dict_taxonomy_resolver(tax_map: Dict[int, Any]) -> Callable[[int], Optional[bool]]:
    for k, v in tax_map.items():
        if type(k) is not int or k < 1:
            raise Gate1SafeError("ERR_INVALID_TAXONOMY_KEY_TYPE")
        if v is not None and type(v) is not bool:
            raise Gate1SafeError("ERR_INVALID_TAXONOMY_FLAG_TYPE")

    def resolve(tax_id: int) -> Optional[bool]:
        if tax_id not in tax_map:
            return None
        return tax_map[tax_id]

    return resolve


# =============================================================================
# ENRICHED 56-ID SUPPLEMENT LOADER & CONTRAPOSITIVE ENGINE (ERRATA v1.5!)
# =============================================================================
_VALID_NORM_POLY_TYPES: Set[str] = {"proteinChain", "rnaSequence", "dnaSequence", "naHybrid", "knownOtherPolymer"}
_RE_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def validate_enriched56_record_semantics(r: Dict[str, Any]) -> None:
    """Validate internal semantic invariants of an enrich56 v3 record before consuming (§220.3!)."""
    if type(r) is not dict:
        raise Gate1SafeError("ERR_ENRICHED56_ENTRY_NOT_DICT")
    normalize_pdb_id(r.get("canonical_pdb_id"))
    if type(r.get("alias_metadata_resolved")) is not bool:
        raise Gate1SafeError("ERR_ENRICHED56_ALIAS_RESOLVED_NOT_BOOL")
    if type(r.get("obs_spr_alias_edges")) is not list:
        raise Gate1SafeError("ERR_ENRICHED56_ALIAS_EDGES_NOT_LIST")
    for al in r["obs_spr_alias_edges"]:
        normalize_pdb_id(al)

    ba1_st = r.get("ba1_status")
    if ba1_st not in ("PROVEN_BA1", "NON_PROTEIN_RNA_ONLY_BA1", "UNPROVEN_BA1", "MISSING_BA1"):
        raise Gate1SafeError("ERR_ENRICHED56_INVALID_BA1_STATUS")
    prof = r.get("necessary_incompatibility_profile")
    if type(prof) is not dict:
        raise Gate1SafeError("ERR_ENRICHED56_MISSING_INCOMP_PROFILE")

    conflicts = prof.get("ba1_conflict_reasons")
    if type(conflicts) is not list:
        raise Gate1SafeError("ERR_ENRICHED56_CONFLICTS_NOT_LIST")
    has_conf = len(conflicts) > 0
    if has_conf:
        if ba1_st == "PROVEN_BA1" or prof.get("has_unique_ba1_info") is True or prof.get("n1_evidence_available") is True:
            raise Gate1SafeError("ERR_ENRICHED56_CONFLICT_STATE_INCONSISTENT")

    sig = r.get("ba1_composition_sig_sha256")
    if ba1_st == "PROVEN_BA1":
        if type(sig) is not str or not _RE_SHA256_HEX.fullmatch(sig):
            raise Gate1SafeError("ERR_ENRICHED56_PROVEN_BA1_INVALID_SIG")
    elif sig is not None:
        raise Gate1SafeError("ERR_ENRICHED56_NONPROVEN_BA1_NONNULL_SIG")

    n1_avail = prof.get("n1_evidence_available")
    if type(n1_avail) is not bool:
        raise Gate1SafeError("ERR_ENRICHED56_N1_AVAIL_NOT_BOOL")
    if n1_avail:
        req5 = (
            prof.get("ba1_total_instances"), prof.get("ba1_protein_instances"),
            prof.get("ba1_rna_instances"), prof.get("ba1_dna_instances"),
            prof.get("ba1_na_hybrid_instances"),
        )
        if not all(type(x) is int and x >= 0 for x in req5):
            raise Gate1SafeError("ERR_ENRICHED56_N1_AVAIL_MISSING_5COUNTS")

    pe_comp = prof.get("entry_entity_enumeration_proven_complete")
    if type(pe_comp) is not bool:
        raise Gate1SafeError("ERR_ENRICHED56_PE_COMP_NOT_BOOL")
    cset = prof.get("complete_entry_canonical_entity_set")
    if pe_comp:
        if type(cset) is not list or len(cset) == 0:
            raise Gate1SafeError("ERR_ENRICHED56_COMPLETE_SET_EMPTY_OR_INVALID")
        for pair in cset:
            if type(pair) is not list or len(pair) != 2 or pair[0] not in _VALID_NORM_POLY_TYPES or type(pair[1]) is not str or not _RE_SHA256_HEX.fullmatch(pair[1]):
                raise Gate1SafeError("ERR_ENRICHED56_COMPLETE_SET_BAD_ENTRY")
    elif cset is not None:
        raise Gate1SafeError("ERR_ENRICHED56_INCOMPLETE_SET_NONNULL")


def load_pinned_enriched56_supplement(path: Path, expected_sha256: str) -> List[Dict[str, Any]]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
        raise Gate1SafeError("ERR_ENRICHED56_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("schema") != "phase5_card5_exposed56_enrichment_result_v4":
        raise Gate1SafeError("ERR_ENRICHED56_INVALID_SCHEMA")
    if obj.get("overall_pass") is not True or obj.get("receipt_validity") != "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY":
        raise Gate1SafeError("ERR_ENRICHED56_NOT_VALID_RECEIPT")
    if obj.get("base_exposure_ledger_sha256") != PINNED_BASE_LEDGER_SHA256:
        raise Gate1SafeError("ERR_ENRICHED56_BASE_LEDGER_MISMATCH")
    if obj.get("sorted_56_ids_sha256") != LOCKED_SORTED_56_IDS_SHA256:
        raise Gate1SafeError("ERR_ENRICHED56_56IDS_SHA_MISMATCH")
    recs = obj.get("enriched_entries")
    if type(recs) is not list or len(recs) != EXPECTED_ENRICHED56_COUNT:
        raise Gate1SafeError("ERR_ENRICHED56_COUNT_MISMATCH")
    seen: Set[str] = set()
    ids: List[str] = []
    for r in recs:
        validate_enriched56_record_semantics(r)
        cid = normalize_pdb_id(r["canonical_pdb_id"])
        if cid in seen:
            raise Gate1SafeError("ERR_ENRICHED56_DUPLICATE_ID")
        seen.add(cid)
        ids.append(cid)
    ids.sort()
    if hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest() != LOCKED_SORTED_56_IDS_SHA256:
        raise Gate1SafeError("ERR_ENRICHED56_ID_SET_MISMATCH")
    return recs


def _eval_ba1_collision_contrapositives(
    cand_ba1: Dict[str, Any],
    hist_rec: Dict[str, Any],
) -> Tuple[str, str]:
    """Errata v1.5 §2 & Codex #1 §218.2: exact canonical-key-collapsed multiset + strict 5-count N1, N2, N3."""
    h_st = hist_rec["ba1_status"]
    prof = hist_rec["necessary_incompatibility_profile"]
    has_ba1_conflict = bool(prof.get("ba1_conflict_reasons"))
    if h_st == "PROVEN_BA1" and not has_ba1_conflict:
        if hist_rec["ba1_composition_sig_sha256"] == cand_ba1["comp_sig_sha256"]:
            return "EXACT_MATCH", "PROVEN_BA1_CANONICAL_SIG_EQUAL"
        return "RULED_OUT", "PROVEN_BA1_CANONICAL_SIG_DIFFERENT"

    if not has_ba1_conflict and prof.get("has_unique_ba1_info") is True:
        if prof.get("n1_evidence_available") is True:
            c_tot = prof.get("ba1_total_instances")
            c_p = prof.get("ba1_protein_instances")
            c_r = prof.get("ba1_rna_instances")
            c_dna = prof.get("ba1_dna_instances")
            c_hyb = prof.get("ba1_na_hybrid_instances")
            if all(type(x) is int for x in (c_tot, c_p, c_r, c_dna, c_hyb)):
                if (c_dna > 0) or (c_hyb > 0) or (c_p < 1) or (c_r < 1) or ((c_p + c_r) < c_tot):
                    return "RULED_OUT", "N1_PROVEN_5COUNT_HIST_NON_PR_BA1"
        if type(prof.get("ba1_total_instances")) is int and prof["ba1_total_instances"] != cand_ba1["total_instances"]:
            return "RULED_OUT", "N2_BA1_TOTAL_INSTANCES_UNEQUAL"
        if type(prof.get("ba1_protein_instances")) is int and prof["ba1_protein_instances"] != cand_ba1["protein_instances"]:
            return "RULED_OUT", "N2_BA1_PROTEIN_INSTANCES_UNEQUAL"
        if type(prof.get("ba1_rna_instances")) is int and prof["ba1_rna_instances"] != cand_ba1["rna_instances"]:
            return "RULED_OUT", "N2_BA1_RNA_INSTANCES_UNEQUAL"
    if prof.get("entry_entity_enumeration_proven_complete") is True:
        comp_set = prof.get("complete_entry_canonical_entity_set")
        if type(comp_set) is list:
            hist_ent_set = {(x[0], x[1]) for x in comp_set}
            for pt, sh in cand_ba1["active_canonical_entity_set"]:
                if (pt, sh) not in hist_ent_set:
                    return "RULED_OUT", "N3_CANDIDATE_CANONICAL_ENTITY_ABSENT_IN_COMPLETE_HIST_ENUM"
    return "UNKNOWN", "CANNOT_RULE_OUT_UNPROVEN_BA1_HIST_COLLISION"


# =============================================================================
# UNIFIED CLASH TRANSPORT PRESERVING http_status ACROSS ALL ERRORS (§214.2/§216.3)
# =============================================================================
def _check_deadline(deadline: float, clock_fn: Callable[[], float]) -> float:
    rem = deadline - clock_fn()
    if rem <= 0.0:
        raise Gate1SafeError("ERR_WALLCLOCK_BUDGET_EXCEEDED")
    return rem


def _validate_response_headers(resp: Any, remaining_total_bytes: int) -> Optional[int]:
    getheader = getattr(resp, "getheader", None)
    if getheader is None:
        raise Gate1SafeError("ERR_PROTOCOL_MISSING_HEADERS")
    ct_raw = getheader("Content-Type")
    if not isinstance(ct_raw, str) or len(ct_raw.strip()) == 0:
        raise Gate1SafeError("ERR_UNEXPECTED_CONTENT_TYPE")
    parts = [p.strip().lower() for p in ct_raw.split(";") if p.strip()]
    if parts[0] != "application/json":
        raise Gate1SafeError("ERR_UNEXPECTED_CONTENT_TYPE")
    for param in parts[1:]:
        if param.startswith("charset="):
            cs = param.split("=", 1)[1].strip().strip('"')
            if cs not in ("utf-8", "utf8"):
                raise Gate1SafeError("ERR_UNEXPECTED_CHARSET")
    ce_raw = getheader("Content-Encoding")
    if ce_raw is not None and ce_raw.strip().lower() not in ("", "identity"):
        raise Gate1SafeError("ERR_UNEXPECTED_CONTENT_ENCODING")
    cl_raw = getheader("Content-Length")
    expected_len: Optional[int] = None
    if cl_raw is not None and cl_raw.strip() != "":
        cl_s = cl_raw.strip()
        if not cl_s.isdigit():
            raise Gate1SafeError("ERR_INVALID_CONTENT_LENGTH")
        expected_len = int(cl_s)
        if expected_len > LOCKED_MAX_SINGLE_RESPONSE_BYTES:
            raise Gate1SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP")
        if expected_len > remaining_total_bytes:
            raise Gate1SafeError("ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP")
    return expected_len


def _default_now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _execute_single_clash_request(
    conn_factory: Callable[..., Any],
    method: str,
    host: str,
    path: str,
    req_bytes: bytes,
    deadline: float,
    clock_fn: Callable[[], float],
    remaining_total_bytes: int,
    wall_utc_fn: Callable[[], str] = _default_now_utc,
) -> Tuple[int, bytes, bool, Optional[str]]:
    if (method, host, path) not in ALLOWED_TARGETS:
        raise Gate1SafeError("ERR_ENDPOINT_WHITELIST_VIOLATION")
    rem = _check_deadline(deadline, clock_fn)
    sock_timeout = min(LOCKED_SOCKET_TIMEOUT_S, rem)
    ctx = build_strict_tls_context()
    conn = None
    resp = None
    write_started = False
    post_sent = False
    post_sent_utc: Optional[str] = None
    observed_status: Optional[int] = None
    bytes_read_so_far = 0

    def _attach(err: Gate1SafeError) -> Gate1SafeError:
        err.post_sent = post_sent
        err.write_started = write_started
        err.bytes_read = bytes_read_so_far
        err.post_sent_utc = post_sent_utc
        if err.http_status is None and observed_status is not None:
            err.http_status = observed_status
        return err

    try:
        conn = conn_factory(LOCKED_PROXY_HOST, LOCKED_PROXY_PORT, timeout=sock_timeout, context=ctx)
        conn.set_tunnel(host, 443, headers={"Host": f"{host}:443"})
        headers = {
            "Host": host,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Content-Length": str(len(req_bytes)),
            "Connection": "close",
            "User-Agent": LOCKED_USER_AGENT,
        }
        _check_deadline(deadline, clock_fn)
        write_started = True
        conn.request(method, path, body=req_bytes, headers=headers)
        post_sent = True
        # §222.3.1: sample send timestamp IMMEDIATELY after conn.request() returns normally, shared across normal & exception paths!
        post_sent_utc = wall_utc_fn()

        rem_pre_hdr = _check_deadline(deadline, clock_fn)
        raw_sock = getattr(conn, "sock", None)
        if raw_sock is not None and hasattr(raw_sock, "settimeout"):
            raw_sock.settimeout(min(LOCKED_SOCKET_TIMEOUT_S, rem_pre_hdr))

        resp = conn.getresponse()
        observed_status = int(resp.status)
        _check_deadline(deadline, clock_fn)

        if 300 <= observed_status < 400:
            raise _attach(Gate1SafeError("ERR_HTTP_REDIRECT_FORBIDDEN"))
        if observed_status != 200:
            raise _attach(Gate1SafeError("ERR_HTTP_NON_200"))

        expected_len = _validate_response_headers(resp, remaining_total_bytes)
        eff_cap = min(LOCKED_MAX_SINGLE_RESPONSE_BYTES, remaining_total_bytes)

        buf = bytearray()
        while True:
            rem_loop = _check_deadline(deadline, clock_fn)
            raw_sock = getattr(conn, "sock", None)
            if raw_sock is not None and hasattr(raw_sock, "settimeout"):
                raw_sock.settimeout(min(LOCKED_SOCKET_TIMEOUT_S, rem_loop))
            # Bounded incremental read: at most (eff_cap - len(buf) + 1) to probe 1 byte past cap for unknown-length streams!
            max_step = min(LOCKED_STREAM_CHUNK_BYTES, max(1, eff_cap - len(buf) + 1))
            chunk = resp.read(max_step)
            # §222.3.2: account returned chunk length BEFORE checking deadline!
            if chunk:
                if type(chunk) is not bytes:
                    raise _attach(Gate1SafeError("ERR_STREAM_READ_FAILED"))
                bytes_read_so_far += len(chunk)
            _check_deadline(deadline, clock_fn)
            if not chunk:
                break
            if len(buf) + len(chunk) > LOCKED_MAX_SINGLE_RESPONSE_BYTES:
                raise _attach(Gate1SafeError("ERR_RESPONSE_BYTES_EXCEED_CAP"))
            if len(buf) + len(chunk) > remaining_total_bytes:
                raise _attach(Gate1SafeError("ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP"))
            buf.extend(chunk)

        raw = bytes(buf)
        if expected_len is not None and len(raw) != expected_len:
            raise _attach(Gate1SafeError("ERR_TRUNCATED_OR_LENGTH_MISMATCH"))
        return observed_status, raw, post_sent, post_sent_utc
    except Gate1SafeError as e:
        raise _attach(e)
    except ConnectionRefusedError as e:
        write_started = False
        raise _attach(Gate1SafeError("ERR_PROXY_UNAVAILABLE")) from e
    except TimeoutError as e:
        raise _attach(Gate1SafeError("ERR_REQUEST_TIMEOUT")) from e
    except ssl.SSLError as e:
        raise _attach(Gate1SafeError("ERR_TLS_VERIFICATION_FAILED")) from e
    except http.client.HTTPException as e:
        raise _attach(Gate1SafeError("ERR_HTTP_PROTOCOL_ERROR")) from e
    except OSError as e:
        raise _attach(Gate1SafeError("ERR_TRANSPORT_IO_FAILED")) from e
    except Exception as e:
        raise _attach(Gate1SafeError("ERR_UNEXPECTED_INTERNAL")) from e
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


# =============================================================================
# SERVER-ORDER VERIFICATION, BA1 RESOLUTION & DUAL-TRACK EVALUATION (v4)
# =============================================================================
def audit_search_server_return_order(
    pass1_ids: Sequence[str],
    rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]],
) -> Dict[str, Any]:
    """Explicitly audit whether RCSB Search returned IDs in ascending (initial_release_utc, pdb_id) order (§216.3.1)."""
    inversions: List[Dict[str, Any]] = []
    for idx in range(len(pass1_ids) - 1):
        a = pass1_ids[idx]
        b = pass1_ids[idx + 1]
        ka = (rev_map[a][1], a)
        kb = (rev_map[b][1], b)
        if ka > kb:
            inversions.append({"pos": idx, "prev": [a, rev_map[a][1]], "next": [b, rev_map[b][1]]})
    return {
        "exact_asc_release_id_order": (len(inversions) == 0),
        "inversion_count": len(inversions),
        "first_inversions_sample": inversions[:10],
    }


def _extract_obs_spr_aliases_checked(cid: str, raw_obs_spr: Optional[List[Dict[str, Any]]]) -> Tuple[Set[str], bool]:
    """Strict per-row obs_spr check (§218.2.4): reject all-null, missing endpoints, bad tokens, or disconnected rows!"""
    aliases: Set[str] = set()
    resolved = True
    for o in raw_obs_spr or []:
        rec_kind = o.get("id")
        p_raw = o.get("pdb_id")
        r_raw = o.get("replace_pdb_id")
        row_ok = rec_kind in ("OBSLTE", "SPRSDE")
        p_toks: List[str] = []
        r_toks: List[str] = []
        for val, dest in ((p_raw, p_toks), (r_raw, r_toks)):
            if type(val) is not str or len(val.strip()) == 0:
                row_ok = False
            else:
                for tok in val.split():
                    if not _RE_PDB_ID.fullmatch(tok):
                        row_ok = False
                    else:
                        dest.append(tok.upper())
        if row_ok and (cid not in p_toks) and (cid not in r_toks):
            row_ok = False
        if not row_ok:
            resolved = False
        else:
            for nt in p_toks + r_toks:
                if nt != cid:
                    aliases.add(nt)
    return aliases, resolved


def _resolve_candidate_proven_ba1(
    asm1: Dict[str, Any],
    polymer_entities: Sequence[Dict[str, Any]],
    local_ba1_evidence: Optional[Dict[str, int]],
) -> Tuple[bool, Optional[Dict[str, int]], str]:
    """Resolve proven Protein+RNA-only BA1 per-entity copies without transform matrices or ASU==BA1 assumption."""
    ainfo = asm1["rcsb_assembly_info"]
    req_ints = (
        "polymer_entity_count", "polymer_entity_instance_count",
        "polymer_entity_instance_count_protein", "polymer_entity_instance_count_RNA",
        "polymer_entity_instance_count_DNA", "polymer_entity_instance_count_nucleic_acid_hybrid",
        "polymer_monomer_count",
    )
    if any(type(ainfo.get(k)) is not int for k in req_ints):
        return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"

    c_ent = ainfo["polymer_entity_count"]
    c_tot = ainfo["polymer_entity_instance_count"]
    c_p = ainfo["polymer_entity_instance_count_protein"]
    c_r = ainfo["polymer_entity_instance_count_RNA"]
    c_dna = ainfo["polymer_entity_instance_count_DNA"]
    c_hyb = ainfo["polymer_entity_instance_count_nucleic_acid_hybrid"]
    c_mono = ainfo["polymer_monomer_count"]

    pos_cats = sum(1 for x in (c_p, c_r, c_dna, c_hyb) if x > 0) + (1 if (c_p + c_r + c_dna + c_hyb) < c_tot else 0)
    if (c_p + c_r + c_dna + c_hyb) > c_tot or c_ent > c_tot or pos_cats > c_ent or ((c_ent == 0) != (c_tot == 0)):
        return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
    if c_dna > 0 or c_hyb > 0 or (c_p + c_r) < c_tot or c_p < 1 or c_r < 1:
        return False, None, "EXCLUDED_FORBIDDEN_POLYMER_OR_COMPOSITION"

    pe_by_id: Dict[str, Dict[str, Any]] = {}
    prot_eids: List[str] = []
    rna_eids: List[str] = []
    dna_eids: List[str] = []
    hyb_eids: List[str] = []
    other_eids: List[str] = []
    for pe in polymer_entities:
        eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
        if type(eid) is not str or len(eid) == 0 or _RE_ANY_WS.search(eid) is not None or eid in pe_by_id:
            return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
        ep = pe["entity_poly"]
        if ep is None or ep["type"] is None or strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"]) is None:
            return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
        pt = ep["type"]
        pe_by_id[eid] = pe
        if pt == "polypeptide(L)":
            prot_eids.append(eid)
        elif pt == "polyribonucleotide":
            rna_eids.append(eid)
        elif pt == "polydeoxyribonucleotide":
            dna_eids.append(eid)
        elif pt == "polydeoxyribonucleotide/polyribonucleotide hybrid":
            hyb_eids.append(eid)
        else:
            other_eids.append(eid)

    if local_ba1_evidence is not None:
        if set(local_ba1_evidence.keys()) != set(pe_by_id.keys()):
            return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
        s_tot = sum(local_ba1_evidence.values())
        s_p = sum(local_ba1_evidence[e] for e in prot_eids)
        s_r = sum(local_ba1_evidence[e] for e in rna_eids)
        s_dna = sum(local_ba1_evidence[e] for e in dna_eids)
        s_hyb = sum(local_ba1_evidence[e] for e in hyb_eids)
        s_other = sum(local_ba1_evidence[e] for e in other_eids)
        s_active = sum(1 for c in local_ba1_evidence.values() if c > 0)
        if s_dna > 0 or s_hyb > 0 or s_other > 0:
            return False, None, "EXCLUDED_FORBIDDEN_POLYMER_OR_COMPOSITION"
        if s_tot == c_tot and s_p == c_p and s_r == c_r and s_active == c_ent:
            return True, dict(local_ba1_evidence), "PROVEN_LOCAL_PER_ENTITY_BA1_EVIDENCE"
        return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"

    if len(prot_eids) == 1 and len(rna_eids) == 1 and len(other_eids) == 0 and c_ent == 2:
        p_eid, r_eid = prot_eids[0], rna_eids[0]
        copies: Dict[str, int] = {p_eid: c_p, r_eid: c_r}
        for e in dna_eids + hyb_eids:
            copies[e] = 0
        mode = "PROVEN_UNIQUE_1P_1R_ZERO_BA1_DNA_HYBRID" if (dna_eids or hyb_eids) else "PROVEN_UNIQUE_1P_1R_ENTITIES"
        return True, copies, mode

    return False, None, "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"


def _build_alias_closure(
    win_aliases: Dict[str, Set[str]],
    hist_records: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, Set[str]], Set[str]]:
    adj: Dict[str, Set[str]] = {}
    win_nodes: Set[str] = set()
    hist_nodes: Set[str] = set()

    def add_e(u: str, v: str) -> None:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    for raw_c, als in win_aliases.items():
        c = normalize_pdb_id(raw_c)
        win_nodes.add(c)
        adj.setdefault(c, set())
        for a in als:
            na = normalize_pdb_id(a)
            if na != c:
                add_e(c, na)

    for hr in hist_records:
        h = normalize_pdb_id(hr["canonical_pdb_id"])
        hist_nodes.add(h)
        adj.setdefault(h, set())
        for ha in hr["obs_spr_alias_edges"]:
            nha = normalize_pdb_id(ha)
            hist_nodes.add(nha)
            if nha != h:
                add_e(h, nha)

    visited: Set[str] = set()
    node_to_comp: Dict[str, str] = {}
    comp_to_win: Dict[str, Set[str]] = {}
    exposed_comps: Set[str] = set()
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        nodes: List[str] = []
        q = [start]
        visited.add(start)
        while q:
            cur = q.pop(0)
            nodes.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        cid_lbl = f"ALIAS_COMP_{min(nodes)}"
        for nd in nodes:
            node_to_comp[nd] = cid_lbl
        w_in = set(nodes).intersection(win_nodes)
        if w_in:
            comp_to_win[cid_lbl] = w_in
        if set(nodes).intersection(hist_nodes):
            exposed_comps.add(cid_lbl)
    return node_to_comp, comp_to_win, exposed_comps


def _finalize_track_selection(
    track_name: str,
    sorted_ids: Sequence[str],
    per_entry: Dict[str, Dict[str, Any]],
    disp_key: str,
    n_cap: int,
) -> Dict[str, Any]:
    """Run canonical-key-collapsed dedup BEFORE N_cap, cut at N_cap, and produce complete track summary."""
    qual_pre: List[Dict[str, Any]] = [per_entry[cid] for cid in sorted_ids if per_entry[cid][disp_key] == "QUALIFIED_PRE_DEDUP"]
    seen_comp: Dict[str, str] = {}
    qual_dedup: List[Dict[str, Any]] = []
    dedup_map: Dict[str, Tuple[str, Optional[str]]] = {}
    for rec in qual_pre:
        csig = rec["composition_sig_sha256"]
        assert csig is not None
        if csig in seen_comp:
            dedup_map[rec["pdb_id"]] = ("REMOVED_EXACT_COMPOSITION_DUPLICATE", seen_comp[csig])
            rec[disp_key] = "DEDUP_REMOVED_CROSS_CANDIDATE_EXACT_COMPOSITION"
        else:
            seen_comp[csig] = rec["pdb_id"]
            dedup_map[rec["pdb_id"]] = ("UNIQUE_KEPT", None)
            qual_dedup.append(rec)

    enrolled = qual_dedup[:n_cap]
    overflow = qual_dedup[n_cap:]
    for r in enrolled:
        r[disp_key] = "ENROLLED_FINAL"
    for r in overflow:
        r[disp_key] = "OVERFLOW_EXCEEDS_N_CAP"

    disp_counts: Dict[str, int] = {}
    for cid in sorted_ids:
        d = per_entry[cid][disp_key]
        disp_counts[d] = disp_counts.get(d, 0) + 1

    cutoff_ts = enrolled[-1]["initial_release_utc"] if enrolled else None
    cutoff_day = enrolled[-1]["release_day_utc"] if enrolled else None
    same_day_overflow = sum(1 for r in overflow if cutoff_day is not None and r["release_day_utc"] == cutoff_day)
    outcome = "COMPLETE_ENUMERATION_NONEMPTY_ENROLLED" if len(enrolled) > 0 else "COMPLETE_ENUMERATION_ZERO_ENROLLED"
    return {
        "track_name": track_name,
        "track_enrollment_outcome": outcome,
        "estimand_status": "ENROLLED_PENDING_GATE2_GATE3" if len(enrolled) > 0 else "NO_ESTIMAND",
        "n_cap": n_cap,
        "pre_cap_qualified_pre_dedup": len(qual_pre),
        "pre_cap_qualified_dedup": len(qual_dedup),
        "enrolled_count": len(enrolled),
        "overflow_count": len(overflow),
        "cutoff_boundary_release_utc": cutoff_ts,
        "cutoff_boundary_day_utc": cutoff_day,
        "same_day_overflow_at_cutoff_day": same_day_overflow,
        "disposition_counts": dict(sorted(disp_counts.items())),
        "enrolled_ids": [r["pdb_id"] for r in enrolled],
        "overflow_ids": [r["pdb_id"] for r in overflow],
        "dedup_map": {k: {"status": v[0], "duplicate_of": v[1]} for k, v in sorted(dedup_map.items())},
    }


def _evaluate_dual_track_cohort_main(
    *,
    s1: Dict[str, Any],
    s2: Dict[str, Any],
    p1_gql_batches: List[Dict[str, Any]],
    p2_gql_batches: List[Dict[str, Any]],
    p1_raw_by_id: Dict[str, Dict[str, Any]],
    p1_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]],
    p2_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]],
    request_logs: List[Dict[str, Any]],
    total_response_bytes: int,
    enriched56_records: Sequence[Dict[str, Any]],
    enriched56_sha256: str,
    taxonomy_resolver: Callable[[int], Optional[bool]],
    proven_ba1_evidence_by_id: Optional[Dict[str, Dict[str, int]]] = None,
    has_unbounded_out_of_scope_gaps: bool = True,
    strict_server_order: bool = False,
    n_cap: int = LOCKED_N_CAP,
) -> Dict[str, Any]:
    win_start_dt = parse_strict_utc_timestamp(LOCKED_WINDOW_START_UTC)
    win_end_dt = parse_strict_utc_timestamp(LOCKED_WINDOW_END_UTC)

    p1_ids: List[str] = s1["ids"]
    p2_ids: List[str] = s2["ids"]
    if p2_ids != p1_ids or s2["total_count"] != s1["total_count"] or p2_rev_map != p1_rev_map:
        raise Gate1SafeError("ERR_BATCH_REVISION_OR_WINDOW_DRIFT")

    server_order_audit = audit_search_server_return_order(p1_ids, p1_rev_map)
    if strict_server_order and not server_order_audit["exact_asc_release_id_order"]:
        raise Gate1SafeError("ERR_SEARCH_SERVER_ORDER_INVERSION")

    # Normalize local optional BA1 evidence
    norm_ev_map: Dict[str, Dict[str, int]] = {}
    if proven_ba1_evidence_by_id is not None:
        for rk, rv in proven_ba1_evidence_by_id.items():
            nk = normalize_pdb_id(rk)
            if nk in norm_ev_map:
                raise Gate1SafeError("ERR_DUPLICATE_LOCAL_BA1_EVIDENCE_ID")
            if type(rv) is not dict:
                raise Gate1SafeError("ERR_INVALID_LOCAL_BA1_EVIDENCE_TYPE")
            clean_v: Dict[str, int] = {}
            for ek, cnt in rv.items():
                if type(ek) is not str or len(ek) == 0 or type(cnt) is not int or cnt < 0:
                    raise Gate1SafeError("ERR_INVALID_LOCAL_BA1_EVIDENCE_VALUE")
                clean_v[ek] = cnt
            norm_ev_map[nk] = clean_v

    win_aliases: Dict[str, Set[str]] = {}
    cand_alias_resolved_map: Dict[str, bool] = {}
    for cid in p1_ids:
        als, al_res = _extract_obs_spr_aliases_checked(cid, p1_raw_by_id[cid]["pdbx_database_PDB_obs_spr"])
        win_aliases[cid] = als
        cand_alias_resolved_map[cid] = al_res

    node_to_comp, comp_to_win, exposed_comps = _build_alias_closure(win_aliases, enriched56_records)
    hist_unresolved_alias_ids = sorted(
        hr["canonical_pdb_id"] for hr in enriched56_records if not hr.get("alias_metadata_resolved", True)
    )

    sorted_ids = sorted(p1_ids, key=lambda cid: (p1_rev_map[cid][1], cid))
    per_entry: Dict[str, Dict[str, Any]] = {}

    for cid in sorted_ids:
        raw_ent = p1_raw_by_id[cid]
        cids = raw_ent["rcsb_entry_container_identifiers"]
        container_entry_id = normalize_pdb_id(cids["entry_id"])
        status_code, init_rel, rev_dt, maj_r, min_r = p1_rev_map[cid]
        init_dt = parse_strict_utc_timestamp(init_rel)

        # Structural container verification
        struct_err: Optional[str] = None
        c_asm_ids = cids["assembly_ids"]
        c_pe_ids = cids["polymer_entity_ids"]
        asms = raw_ent["assemblies"]
        pes = raw_ent["polymer_entities"]
        if container_entry_id != cid:
            struct_err = "ELIGIBILITY_UNKNOWN_CONTAINER_ID_MISMATCH"
        elif c_asm_ids is None or asms is None:
            struct_err = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISSING"
        elif len(c_asm_ids) != len(set(c_asm_ids)):
            struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
        else:
            asm_actual = [a["rcsb_assembly_container_identifiers"]["assembly_id"] for a in asms]
            if len(asm_actual) != len(set(asm_actual)):
                struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
            elif set(asm_actual) != set(c_asm_ids):
                struct_err = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISMATCH"
            elif c_pe_ids is None or pes is None:
                struct_err = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISSING"
            elif len(c_pe_ids) != len(set(c_pe_ids)):
                struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ENTITY_ID"
            else:
                pe_actual = [pe["rcsb_polymer_entity_container_identifiers"]["entity_id"] for pe in pes]
                if len(pe_actual) != len(set(pe_actual)) or set(pe_actual) != set(c_pe_ids):
                    struct_err = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISMATCH"
                else:
                    all_asyms: List[str] = []
                    for pe in pes:
                        al = pe["rcsb_polymer_entity_container_identifiers"]["asym_ids"]
                        if al is None or len(al) == 0 or len(al) != len(set(al)):
                            struct_err = "ELIGIBILITY_UNKNOWN_INVALID_ASYM_IDS"
                            break
                        all_asyms.extend(al)
                    if struct_err is None and len(all_asyms) != len(set(all_asyms)):
                        struct_err = "ELIGIBILITY_UNKNOWN_SHARED_ASYM_ACROSS_ENTITIES"

        ba1_proof_mode = "NOT_EVALUATED"
        proven_ba1_profile: Optional[Dict[str, Any]] = None
        comp_sig: Optional[str] = None
        total_ba1_len: Optional[int] = None
        elig_status = "ELIGIBLE"

        if status_code != "REL" or not (win_start_dt <= init_dt < win_end_dt):
            elig_status = "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
        elif struct_err is not None:
            elig_status = struct_err
        else:
            asm1_list = [a for a in (asms or []) if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
            if "1" not in (c_asm_ids or []) or len(asm1_list) != 1:
                elig_status = "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
            else:
                ba1_ok, ba1_copies, ba1_proof_mode = _resolve_candidate_proven_ba1(
                    asm1_list[0], pes or [], norm_ev_map.get(cid)
                )
                if not ba1_ok or ba1_copies is None:
                    elig_status = ba1_proof_mode
                else:
                    # Canonical-key-collapsed multiset (Errata v1.5 §2.1!)
                    collapsed_counts: Dict[Tuple[str, str], int] = {}
                    seq_fail = False
                    tax_status: Optional[str] = None
                    t_len = 0
                    tot_p_inst = 0
                    tot_r_inst = 0
                    for pe in pes or []:
                        eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
                        c_e = ba1_copies[eid]
                        if c_e == 0:
                            continue
                        ep = pe["entity_poly"]
                        full_clean = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code"] if ep is not None else None)
                        can_clean = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"] if ep is not None else None)
                        if can_clean is None:
                            elig_status = "ELIGIBILITY_UNKNOWN_MISSING_SEQUENCE"
                            break
                        can_sha = hashlib.sha256(can_clean.encode("utf-8")).hexdigest()
                        pt = ep["type"]
                        if pt == "polypeptide(L)":
                            norm_pt = "proteinChain"
                            tot_p_inst += c_e
                            if full_clean is None or full_clean != can_clean or not set(can_clean).issubset(ALLOWED_CANONICAL_AA):
                                seq_fail = True
                        elif pt == "polyribonucleotide":
                            norm_pt = "rnaSequence"
                            tot_r_inst += c_e
                            if full_clean is None or full_clean != can_clean or not set(can_clean).issubset(ALLOWED_CANONICAL_RNA):
                                seq_fail = True
                        else:
                            elig_status = "EXCLUDED_FORBIDDEN_POLYMER_OR_COMPOSITION"
                            break

                        t_len += c_e * len(can_clean)
                        collapsed_counts[(norm_pt, can_sha)] = collapsed_counts.get((norm_pt, can_sha), 0) + c_e

                        pe_meta = pe["rcsb_polymer_entity"]
                        src_part = pe_meta["rcsb_source_part_count"] if pe_meta is not None else None
                        orgs = pe["rcsb_entity_source_organism"]
                        if src_part != 1 or orgs is None or len(orgs) == 0:
                            if tax_status is None:
                                tax_status = "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                        else:
                            for org in orgs:
                                tid = org["ncbi_taxonomy_id"]
                                if tid is None:
                                    if tax_status is None:
                                        tax_status = "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                                else:
                                    vflag = taxonomy_resolver(tid)
                                    if vflag is None:
                                        if tax_status is None:
                                            tax_status = "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                                    elif vflag is True:
                                        tax_status = "EXCLUDED_VIRAL"

                    if elig_status == "ELIGIBLE":
                        total_ba1_len = t_len
                        ms_sorted = sorted([[k[0], k[1], v] for k, v in collapsed_counts.items()])
                        comp_sig = hashlib.sha256(json.dumps(ms_sorted, separators=(",", ":")).encode("utf-8")).hexdigest()
                        proven_ba1_profile = {
                            "comp_sig_sha256": comp_sig,
                            "protein_instances": tot_p_inst,
                            "rna_instances": tot_r_inst,
                            "total_instances": tot_p_inst + tot_r_inst,
                            "active_canonical_entity_set": sorted(collapsed_counts.keys()),
                        }
                        if t_len > LOCKED_MAX_BA1_RESIDUES:
                            elig_status = "EXCLUDED_BA1_LEN_EXCEEDS_1024"
                        elif seq_fail:
                            elig_status = "EXCLUDED_NONCANONICAL_OR_AMBIGUOUS_SEQ"
                        elif tax_status == "EXCLUDED_VIRAL":
                            elig_status = "EXCLUDED_VIRAL"
                        elif tax_status is not None:
                            elig_status = tax_status

        # Closed 3x3 Two-Path Exposure Evaluation (Errata v1.4/v1.5 §4!)
        comp_id = node_to_comp[cid]
        flag_direct = comp_id in exposed_comps
        flag_ambig = len(comp_to_win.get(comp_id, set())) > 1
        unk_id_reasons: List[str] = []
        if not cand_alias_resolved_map[cid]:
            unk_id_reasons.append("CANDIDATE_ALIAS_METADATA_UNRESOLVED")
        if flag_ambig:
            unk_id_reasons.append("WINDOW_ALIAS_IDENTITY_AMBIGUITY")
        for hid in hist_unresolved_alias_ids:
            unk_id_reasons.append(f"HIST56_ALIAS_METADATA_UNRESOLVED:{hid}")
        if flag_direct:
            id_path = "HIT"
        elif unk_id_reasons:
            id_path = "UNKNOWN"
        else:
            id_path = "RULED_OUT_WITHIN_DECLARED_OBS_SPR_SCOPE"

        comp_hit = False
        unk_comp_reasons: List[str] = []
        if proven_ba1_profile is None:
            unk_comp_reasons.append("CANDIDATE_BA1_UNPROVEN")
        else:
            for hr in enriched56_records:
                st, rsn = _eval_ba1_collision_contrapositives(proven_ba1_profile, hr)
                if st == "EXACT_MATCH":
                    comp_hit = True
                elif st == "UNKNOWN":
                    unk_comp_reasons.append(f"{hr['canonical_pdb_id']}:{rsn}")
        if comp_hit:
            comp_path = "HIT"
        elif unk_comp_reasons:
            comp_path = "UNKNOWN"
        else:
            comp_path = "RULED_OUT_WITHIN_56"

        # Primary exposure reason for BOTH tracks (Track 1 NEVER overwrites known HITs!)
        if id_path == "HIT":
            t1_exp_primary = "EXPOSED_DIRECT_ID_OR_ALIAS"
            t2_exp_primary = "EXPOSED_DIRECT_ID_OR_ALIAS"
        elif comp_path == "HIT":
            t1_exp_primary = "EXPOSED_EXACT_COMPOSITION_DERIVED"
            t2_exp_primary = "EXPOSED_EXACT_COMPOSITION_DERIVED"
        elif id_path == "UNKNOWN" or comp_path == "UNKNOWN":
            t1_exp_primary = "ISOLATED_EXPOSURE_UNKNOWN"
            t2_exp_primary = "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER56"
        else:
            t2_exp_primary = "NOT_DETECTED_IN_AUDITED_56ID_LEDGER"
            t1_exp_primary = "ISOLATED_EXPOSURE_UNKNOWN" if has_unbounded_out_of_scope_gaps else "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER"

        def _pre_dedup_disp(exp_prim: str, not_det_lbl: str) -> str:
            if elig_status == "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE":
                return "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
            if exp_prim == "EXPOSED_DIRECT_ID_OR_ALIAS":
                return "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS"
            if exp_prim == "EXPOSED_EXACT_COMPOSITION_DERIVED":
                return "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED"
            if exp_prim != not_det_lbl:
                return exp_prim
            if elig_status != "ELIGIBLE":
                return elig_status
            return "QUALIFIED_PRE_DEDUP"

        t1_disp = _pre_dedup_disp(t1_exp_primary, "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER")
        t2_disp = _pre_dedup_disp(t2_exp_primary, "NOT_DETECTED_IN_AUDITED_56ID_LEDGER")

        per_entry[cid] = {
            "pdb_id": cid,
            "initial_release_utc": init_rel,
            "release_day_utc": init_rel[:10],
            "revision": f"{maj_r}.{min_r}",
            "alias_component_id": comp_id,
            "raw_exposure_flags": {
                "identity_path_within_56": id_path,
                "composition_path_within_56": comp_path,
                "flag_direct_id_or_alias": flag_direct,
                "flag_exact_composition_derived_56": comp_hit,
                "flag_alias_window_ambiguity": flag_ambig,
                "flag_candidate_alias_metadata_resolved": cand_alias_resolved_map[cid],
                "flag_out_of_scope_unbounded_gaps_present": bool(has_unbounded_out_of_scope_gaps),
            },
            "unknown_reasons_identity_56": sorted(unk_id_reasons),
            "unknown_reasons_composition_56": sorted(unk_comp_reasons),
            "track1_exposure_primary": t1_exp_primary,
            "track2_exposure_primary": t2_exp_primary,
            "ba1_proof_mode": ba1_proof_mode,
            "total_ba1_len": total_ba1_len,
            "composition_sig_sha256": comp_sig,
            "eligibility_status": elig_status,
            "track1_final_disposition": t1_disp,
            "track2_final_disposition": t2_disp,
        }

    track1_summary = _finalize_track_selection("track1_strict_clean", sorted_ids, per_entry, "track1_final_disposition", n_cap)
    track2_summary = _finalize_track_selection("track2_ledger56_desc", sorted_ids, per_entry, "track2_final_disposition", n_cap)
    overlap_n = len(set(track1_summary["enrolled_ids"]).intersection(set(track2_summary["enrolled_ids"])))

    per_stage_counts: Dict[str, Dict[str, int]] = {}
    for stg in STAGE_ORDER:
        rows = [r for r in request_logs if r["stage"] == stg]
        per_stage_counts[stg] = {
            "attempts": len(rows),
            "posts_sent": sum(1 for r in rows if r["post_sent"]),
            "parsed_ok": sum(1 for r in rows if r.get("response_parsed_ok", False)),
            "passed": sum(1 for r in rows if r["pass_ok"]),
        }

    return {
        "schema": "phase5_card5_gate1_full_window_result_v6",
        "window_process_state": "COMPLETE_ENUMERATION_COMPLETED",
        "expected_pre_query_track1": "STRUCTURAL_EMPTY_SET_IF_UNBOUNDED_GAPS_APPLY",
        "evaluation_state": "NOT_YET_EXECUTED",
        "receipt_validity": "VALID_DUAL_TRACK_GATE1_COHORT_LEDGER",
        "overall_pass": True,
        "error_code": "OK",
        "consistency_mode": "TWO_PASS_OBSERVED_ID_AND_REVISION_CONSISTENCY_ONLY",
        "window_utc": [LOCKED_WINDOW_START_UTC, LOCKED_WINDOW_END_UTC],
        "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256,
        "enriched56_supplement_sha256": enriched56_sha256,
        "frozen_queries_manifest_sha256": compute_frozen_queries_manifest_sha256(LOCKED_PAGE_SIZE),
        "raw_sequences_or_responses_persisted": False,
        "total_attempts": len(request_logs),
        "total_posts_sent": sum(1 for r in request_logs if r["post_sent"]),
        "total_response_bytes": total_response_bytes,
        "per_stage_accounting": per_stage_counts,
        "request_logs": request_logs,
        "server_order_audit": server_order_audit,
        "pass1_audit": {
            "search": s1,
            "graphql_batches": p1_gql_batches,
            "revision_bindings": {k: list(v) for k, v in sorted(p1_rev_map.items())},
        },
        "pass2_audit": {
            "search": s2,
            "graphql_batches": p2_gql_batches,
            "revision_bindings": {k: list(v) for k, v in sorted(p2_rev_map.items())},
        },
        "total_window_candidates": len(sorted_ids),
        "track1_strict_clean": track1_summary,
        "track2_ledger56_desc": track2_summary,
        "overlap_track1_and_track2_enrolled_count": overlap_n,
        "per_entry_audit": [per_entry[cid] for cid in sorted_ids],
    }


# =============================================================================
# GATE 1 FULL-WINDOW TWO-PASS ORCHESTRATOR WITH 300s SIGALRM & STREAM CAP (§220.3)
# =============================================================================
def execute_gate1_v6_pipeline(
    *,
    conn_factory: Callable[..., Any],
    env: Dict[str, str],
    enriched56_records: Sequence[Dict[str, Any]],
    enriched56_sha256: str,
    taxonomy_resolver: Callable[[int], Optional[bool]],
    proven_ba1_evidence_by_id: Optional[Dict[str, Dict[str, int]]] = None,
    has_unbounded_out_of_scope_gaps: bool = True,
    strict_server_order: bool = False,
    retain_raw_bytes_for_synth_replay: bool = False,
    page_size: int = LOCKED_PAGE_SIZE,
    graphql_batch_size: int = LOCKED_GRAPHQL_BATCH_SIZE,
    n_cap: int = LOCKED_N_CAP,
    max_total_requests: int = LOCKED_MAX_TOTAL_REQUESTS,
    max_total_response_bytes: int = LOCKED_MAX_TOTAL_RESPONSE_BYTES,
    total_budget_s: float = LOCKED_TOTAL_BUDGET_S,
    clock_fn: Callable[[], float] = time.monotonic,
    wall_utc_fn: Callable[[], str] = _default_now_utc,
    arm_os_hard_watchdog: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run full two-pass Gate 1 v6 with exact post-send timestamp, failure byte accounting & streaming total byte cap."""
    request_logs: List[Dict[str, Any]] = []
    synth_exchanges: List[Dict[str, Any]] = []
    global_seq = [0]
    total_resp_bytes = [0]
    first_attempt_utc: List[Optional[str]] = [None]
    first_req_sent_utc: List[Optional[str]] = [None]
    first_cand_visible_utc: List[Optional[str]] = [None]

    def _now_utc() -> str:
        return wall_utc_fn()

    def _delivery_status() -> str:
        n_att = len(request_logs)
        n_posts = sum(1 for r in request_logs if r["post_sent"])
        if n_posts > 0:
            return "SENT_CONFIRMED"
        if n_att == 0:
            return "NO_ATTEMPT"
        if any(r.get("write_started", False) for r in request_logs):
            return "WRITE_INTERRUPTED_DELIVERY_UNKNOWN"
        return "PROXY_REFUSED_NOT_SENT"

    def _build_failure_receipt(err_code: str) -> Dict[str, Any]:
        n_att = len(request_logs)
        n_posts = sum(1 for r in request_logs if r["post_sent"])
        if not (0 <= n_posts <= n_att <= max_total_requests):
            raise Gate1SafeError("ERR_RECEIPT_ACCOUNTING_INVARIANT")
        per_stage: Dict[str, Dict[str, int]] = {}
        for stg in STAGE_ORDER:
            rows = [r for r in request_logs if r["stage"] == stg]
            per_stage[stg] = {
                "attempts": len(rows),
                "posts_sent": sum(1 for r in rows if r["post_sent"]),
                "parsed_ok": sum(1 for r in rows if r.get("response_parsed_ok", False)),
                "passed": sum(1 for r in rows if r["pass_ok"]),
            }
        unavail = {
            "track_enrollment_outcome": "UNAVAILABLE_PROCESS_NOT_COMPLETE",
            "estimand_status": "UNAVAILABLE_PROCESS_NOT_COMPLETE",
            "enrolled_count": None,
            "enrolled_ids": [],
        }
        return {
            "schema": "phase5_card5_gate1_full_window_result_v6",
            "window_process_state": "INCOMPLETE_QUERY_HALTED",
            "expected_pre_query_track1": "STRUCTURAL_EMPTY_SET_IF_UNBOUNDED_GAPS_APPLY",
            "evaluation_state": "NOT_YET_EXECUTED",
            "receipt_validity": "FAILED_QUERY_NOT_A_VALID_COHORT_LEDGER",
            "overall_pass": False,
            "error_code": err_code,
            "consistency_mode": "TWO_PASS_OBSERVED_ID_AND_REVISION_CONSISTENCY_ONLY",
            "window_utc": [LOCKED_WINDOW_START_UTC, LOCKED_WINDOW_END_UTC],
            "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256,
            "enriched56_supplement_sha256": enriched56_sha256,
            "frozen_queries_manifest_sha256": compute_frozen_queries_manifest_sha256(page_size),
            "first_full_window_attempt_utc": first_attempt_utc[0],
            "first_full_window_request_utc": first_req_sent_utc[0],
            "request_delivery_status": _delivery_status(),
            "first_window_candidate_visible_utc": first_cand_visible_utc[0],
            "total_attempts": n_att,
            "total_posts_sent": n_posts,
            "total_response_bytes": total_resp_bytes[0],
            "per_stage_accounting": per_stage,
            "request_logs": request_logs,
            "track1_strict_clean": {"track_name": "track1_strict_clean", **unavail},
            "track2_ledger56_desc": {"track_name": "track2_ledger56_desc", **unavail},
            "overlap_track1_and_track2_enrolled_count": None,
            "per_entry_audit": [],
        }

    try:
        validate_proxy_environment(env)
    except Gate1SafeError as e:
        return _build_failure_receipt(e.code), []

    deadline = clock_fn() + total_budget_s
    old_handler = None
    if arm_os_hard_watchdog:
        def _sigalrm_abort(signum: int, frame: Any) -> None:
            raise Gate1SafeError("ERR_WALLCLOCK_HARD_ABORT")

        old_handler = signal.signal(signal.SIGALRM, _sigalrm_abort)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    def call_checked(stage: str, stage_seq: int, host: str, path: str, payload: Dict[str, Any], kind: str) -> Tuple[Any, str, str, str, Dict[str, Any]]:
        _check_deadline(deadline, clock_fn)
        if len(request_logs) + 1 > max_total_requests:
            raise Gate1SafeError("ERR_MAX_TOTAL_REQUESTS_EXCEEDED")
        rem_bytes = max_total_response_bytes - total_resp_bytes[0]
        if rem_bytes <= 0:
            raise Gate1SafeError("ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP")
        gseq = global_seq[0]
        global_seq[0] += 1
        req_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        req_sha = hashlib.sha256(req_bytes).hexdigest()
        log_row: Dict[str, Any] = {
            "global_seq_idx": gseq,
            "stage": stage,
            "stage_seq_idx": stage_seq,
            "host": host,
            "path": path,
            "req_bytes_len": len(req_bytes),
            "req_sha256": req_sha,
            "write_started": False,
            "post_sent": False,
            "http_status": None,
            "raw_bytes_len": 0,
            "raw_sha256": None,
            "canon_sha256": None,
            "response_parsed_ok": False,
            "pass_ok": False,
            "error_code": "OK",
        }
        if first_attempt_utc[0] is None:
            first_attempt_utc[0] = _now_utc()
        try:
            status, raw_bytes, sent_flag, sent_utc = _execute_single_clash_request(
                conn_factory, "POST", host, path, req_bytes, deadline, clock_fn,
                remaining_total_bytes=rem_bytes, wall_utc_fn=wall_utc_fn,
            )
            log_row["write_started"] = True
            log_row["post_sent"] = bool(log_row["post_sent"] or sent_flag)
            if log_row["post_sent"] and first_req_sent_utc[0] is None and sent_utc is not None:
                first_req_sent_utc[0] = sent_utc
            log_row["http_status"] = status
            log_row["raw_bytes_len"] = len(raw_bytes)
            log_row["raw_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
            total_resp_bytes[0] += len(raw_bytes)

            parsed = strict_json_loads(raw_bytes)
            _check_deadline(deadline, clock_fn)
            if kind == "search":
                def _on_first_id(_cid: str) -> None:
                    if first_cand_visible_utc[0] is None:
                        first_cand_visible_utc[0] = _now_utc()
                tot, ids_out = validate_and_extract_search_response(parsed, on_first_valid_id=_on_first_id)
                validated: Any = {"total_count": tot, "ids": ids_out}
            elif kind == "gql_detail":
                validate_strict_schema(parsed, RAW_GRAPHQL_DETAIL_RESPONSE_SCHEMA)
                validated = parsed
            elif kind == "gql_rev":
                validate_strict_schema(parsed, RAW_GRAPHQL_REV_PASS2_SCHEMA)
                validated = parsed
            else:
                raise Gate1SafeError("ERR_INTERNAL_VALIDATOR_KIND")
            canon_sha = hashlib.sha256(json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            log_row["canon_sha256"] = canon_sha
            log_row["response_parsed_ok"] = True
            # Note: `pass_ok` stays False until caller verifies batch/page semantic checks (§220.3)!
            request_logs.append(log_row)
            if retain_raw_bytes_for_synth_replay:
                synth_exchanges.append({
                    "global_seq_idx": gseq,
                    "stage": stage,
                    "stage_seq_idx": stage_seq,
                    "host": host,
                    "path": path,
                    "req_payload": payload,
                    "req_sha256": req_sha,
                    "http_status": status,
                    "raw_response_b64": base64.b64encode(raw_bytes).decode("ascii"),
                    "raw_sha256": log_row["raw_sha256"],
                    "canon_sha256": canon_sha,
                })
            return validated, req_sha, str(log_row["raw_sha256"]), canon_sha, log_row
        except Gate1SafeError as e:
            if getattr(e, "write_started", False):
                log_row["write_started"] = True
            if getattr(e, "post_sent", False):
                log_row["post_sent"] = True
                err_sent_utc = getattr(e, "post_sent_utc", None)
                if first_req_sent_utc[0] is None and err_sent_utc is not None:
                    first_req_sent_utc[0] = err_sent_utc
            st_err = getattr(e, "http_status", None)
            if st_err is not None and log_row["http_status"] is None:
                log_row["http_status"] = int(st_err)
            b_read = int(getattr(e, "bytes_read", 0))
            if b_read > 0 and log_row["raw_bytes_len"] == 0:
                log_row["raw_bytes_len"] = b_read
                total_resp_bytes[0] += b_read
            log_row["error_code"] = e.code
            request_logs.append(log_row)
            raise

    def enumerate_search(pass_tag: str) -> Dict[str, Any]:
        ids: List[str] = []
        seen: Set[str] = set()
        pages_meta: List[Dict[str, Any]] = []
        expected_total: Optional[int] = None
        term_proof = ""
        start = 0
        for p_idx in range(LOCKED_MAX_PAGES):
            payload = build_frozen_search_payload(start=start, rows=page_size)
            val, req_sha, raw_sha, canon_sha, lrow = call_checked(f"{pass_tag}_search", p_idx, LOCKED_SEARCH_HOST, LOCKED_SEARCH_PATH, payload, "search")
            tot: int = val["total_count"]
            rset: List[str] = val["ids"]
            try:
                if len(rset) > page_size:
                    raise Gate1SafeError("ERR_PAGE_EXCEEDS_PAGE_SIZE")
                if expected_total is None:
                    expected_total = tot
                    req_needed = compute_required_two_pass_requests(expected_total, page_size, graphql_batch_size)
                    if req_needed > max_total_requests:
                        raise Gate1SafeError("ERR_WINDOW_EXCEEDS_MAX_REQUEST_BUDGET")
                elif tot != expected_total:
                    raise Gate1SafeError("ERR_SEARCH_TOTAL_DRIFT")
                pages_meta.append({
                    "page": p_idx, "start": start, "count": len(rset), "total_count": tot,
                    "req_sha256": req_sha, "raw_sha256": raw_sha, "canon_sha256": canon_sha,
                })
                if expected_total == 0:
                    if len(rset) != 0:
                        raise Gate1SafeError("ERR_NONEMPTY_PAGE_WHEN_TOTAL_0")
                    lrow["pass_ok"] = True
                    term_proof = "EMPTY_WINDOW_TOTAL_0"
                    break
                for cid in rset:
                    if cid in seen:
                        raise Gate1SafeError("ERR_DUPLICATE_ID_ACROSS_PAGES")
                    seen.add(cid)
                    ids.append(cid)
                if len(ids) > expected_total:
                    raise Gate1SafeError("ERR_SEARCH_RETURNED_MORE_THAN_TOTAL")
                if len(rset) < page_size:
                    if len(ids) != expected_total:
                        raise Gate1SafeError("ERR_TRUNCATED_OR_MISSING_PAGE")
                    lrow["pass_ok"] = True
                    term_proof = "SHORT_FINAL_PAGE"
                    break
                if p_idx == LOCKED_MAX_PAGES - 1 and len(ids) != expected_total:
                    raise Gate1SafeError("ERR_MAX_PAGES_EXCEEDED")
                lrow["pass_ok"] = True
            except Gate1SafeError as e:
                lrow["error_code"] = e.code
                raise
            start += page_size
            if start >= expected_total:
                ex_val, ex_req, ex_raw, ex_can, ex_lrow = call_checked(
                    f"{pass_tag}_search", p_idx + 1, LOCKED_SEARCH_HOST, LOCKED_SEARCH_PATH,
                    build_frozen_search_payload(start=start, rows=page_size), "search",
                )
                try:
                    if ex_val["total_count"] != expected_total:
                        raise Gate1SafeError("ERR_SEARCH_TOTAL_DRIFT_ON_TERMINATION_PROBE")
                    if len(ex_val["ids"]) != 0:
                        raise Gate1SafeError("ERR_EXTRA_PAGE_BEYOND_TOTAL_COUNT")
                    ex_lrow["pass_ok"] = True
                except Gate1SafeError as e:
                    ex_lrow["error_code"] = e.code
                    raise
                pages_meta.append({
                    "page": p_idx + 1, "start": start, "count": 0, "total_count": ex_val["total_count"],
                    "is_termination_probe": True, "req_sha256": ex_req, "raw_sha256": ex_raw, "canon_sha256": ex_can,
                })
                term_proof = "EXACT_MULTIPLE_EMPTY_PROBE_VERIFIED"
                break
        else:
            raise Gate1SafeError("ERR_MAX_PAGES_EXCEEDED")
        if expected_total is None or len(ids) != expected_total:
            raise Gate1SafeError("ERR_TRUNCATED_OR_MISSING_PAGE")
        return {"ids": ids, "total_count": expected_total, "termination_proof": term_proof, "pages": pages_meta}

    try:
        s1 = enumerate_search("pass1")
        p1_ids: List[str] = s1["ids"]
        p1_raw_by_id: Dict[str, Dict[str, Any]] = {}
        p1_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]] = {}
        p1_gql_batches: List[Dict[str, Any]] = []
        for b_idx, b0 in enumerate(range(0, len(p1_ids), graphql_batch_size)):
            batch = p1_ids[b0 : b0 + graphql_batch_size]
            parsed, req_sha, raw_sha, canon_sha, lrow = call_checked(
                "pass1_gql", b_idx, LOCKED_GRAPHQL_HOST, LOCKED_GRAPHQL_PATH,
                {"query": FROZEN_GRAPHQL_DETAIL_QUERY, "variables": {"ids": batch}}, "gql_detail",
            )
            try:
                entries = parsed["data"]["entries"]
                got_ids = [normalize_pdb_id(e["rcsb_id"]) for e in entries]
                if len(got_ids) != len(batch) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch):
                    raise Gate1SafeError("ERR_GRAPHQL_PASS1_BATCH_1TO1_MISMATCH")
                p1_gql_batches.append({"batch_idx": b_idx, "count": len(entries), "req_sha256": req_sha, "raw_sha256": raw_sha, "canon_sha256": canon_sha})
                for ent, cid in zip(entries, got_ids):
                    if cid in p1_raw_by_id:
                        raise Gate1SafeError("ERR_DUPLICATE_ID_ACROSS_GQL_BATCHES")
                    acc = ent["rcsb_accession_info"]
                    init_dt = parse_strict_utc_timestamp(acc["initial_release_date"])
                    rev_dt = parse_strict_utc_timestamp(acc["revision_date"])
                    if rev_dt < init_dt:
                        raise Gate1SafeError("ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE")
                    st_obj = ent["pdbx_database_status"]
                    p1_raw_by_id[cid] = ent
                    p1_rev_map[cid] = (st_obj["status_code"] if st_obj is not None else None, acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"])
                lrow["pass_ok"] = True
            except Gate1SafeError as e:
                lrow["error_code"] = e.code
                raise

        s2 = enumerate_search("pass2")
        p2_ids: List[str] = s2["ids"]
        if p2_ids != p1_ids or s2["total_count"] != s1["total_count"]:
            raise Gate1SafeError("ERR_BATCH_REVISION_OR_WINDOW_DRIFT")
        p2_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]] = {}
        p2_gql_batches: List[Dict[str, Any]] = []
        for b_idx, b0 in enumerate(range(0, len(p2_ids), graphql_batch_size)):
            batch = p2_ids[b0 : b0 + graphql_batch_size]
            parsed, req_sha, raw_sha, canon_sha, lrow = call_checked(
                "pass2_gql", b_idx, LOCKED_GRAPHQL_HOST, LOCKED_GRAPHQL_PATH,
                {"query": FROZEN_GRAPHQL_REVISION_PASS2_QUERY, "variables": {"ids": batch}}, "gql_rev",
            )
            try:
                entries = parsed["data"]["entries"]
                got_ids = [normalize_pdb_id(e["rcsb_id"]) for e in entries]
                if len(got_ids) != len(batch) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch):
                    raise Gate1SafeError("ERR_GRAPHQL_PASS2_BATCH_1TO1_MISMATCH")
                p2_gql_batches.append({"batch_idx": b_idx, "count": len(entries), "req_sha256": req_sha, "raw_sha256": raw_sha, "canon_sha256": canon_sha})
                for ent, cid in zip(entries, got_ids):
                    if cid in p2_rev_map:
                        raise Gate1SafeError("ERR_DUPLICATE_ID_ACROSS_PASS2_BATCHES")
                    acc = ent["rcsb_accession_info"]
                    p2_init_dt = parse_strict_utc_timestamp(acc["initial_release_date"])
                    p2_rev_dt = parse_strict_utc_timestamp(acc["revision_date"])
                    if p2_rev_dt < p2_init_dt:
                        raise Gate1SafeError("ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE")
                    st_obj = ent["pdbx_database_status"]
                    p2_rev_map[cid] = (st_obj["status_code"] if st_obj is not None else None, acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"])
                lrow["pass_ok"] = True
            except Gate1SafeError as e:
                lrow["error_code"] = e.code
                raise

        _check_deadline(deadline, clock_fn)
        res = _evaluate_dual_track_cohort_main(
            s1=s1, s2=s2, p1_gql_batches=p1_gql_batches, p2_gql_batches=p2_gql_batches,
            p1_raw_by_id=p1_raw_by_id, p1_rev_map=p1_rev_map, p2_rev_map=p2_rev_map,
            request_logs=request_logs, total_response_bytes=total_resp_bytes[0],
            enriched56_records=enriched56_records, enriched56_sha256=enriched56_sha256,
            taxonomy_resolver=taxonomy_resolver, proven_ba1_evidence_by_id=proven_ba1_evidence_by_id,
            has_unbounded_out_of_scope_gaps=has_unbounded_out_of_scope_gaps,
            strict_server_order=strict_server_order, n_cap=n_cap,
        )
        res["first_full_window_attempt_utc"] = first_attempt_utc[0]
        res["first_full_window_request_utc"] = first_req_sent_utc[0]
        res["request_delivery_status"] = _delivery_status()
        res["first_window_candidate_visible_utc"] = first_cand_visible_utc[0]
        return res, synth_exchanges
    except Gate1SafeError as e:
        return _build_failure_receipt(e.code), []
    finally:
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


# =============================================================================
# FULL SEMANTIC REPLAY VERIFIER (SHARES PURE BA1/CONTRAPOSITIVE HELPERS ONLY; §220.3)
# =============================================================================
def independent_replay_verify_gate1_v6(
    bundle_bytes: bytes,
    *,
    expected_bundle_sha256: str,
    expected_inputs_sha256: str,
    expected_queries_sha256: str,
) -> str:
    """Verify a synthetic Gate 1 v6 replay bundle from external SHA pins + complete exact-equality semantic reconstruction.

    Explicit Verification Scope Declaration (§222.3.3):
    - Independently reconstructed from raw exchanges + frozen inputs and verified by EXACT EQUALITY:
      * 100% of `per_entry_audit` (all 16 keys per row, including `release_day_utc`, `alias_component_id`,
        all 7 `raw_exposure_flags`, `unknown_reasons_identity_56`, `unknown_reasons_composition_56`,
        `ba1_proof_mode`, `total_ba1_len`, `composition_sig_sha256`, `eligibility_status`, both primaries, both final dispositions);
      * 100% of `track1_strict_clean` & `track2_ledger56_desc` (all 15 keys per track, including `track_name`, `n_cap`,
        counts, IDs, cutoff, same-day overflow, `disposition_counts`, `dedup_map`);
      * `overlap_track1_and_track2_enrolled_count`, `server_order_audit`, `pass1_audit`, `pass2_audit`,
        `per_stage_accounting`, `request_logs`, `total_window_candidates`, and all static top-level keys (closed keyset).
    - Non-byte-derivable runtime provenance fields (checked for presence/type only, NOT derivable from raw response bytes):
      * `first_full_window_attempt_utc`, `first_full_window_request_utc`, `first_window_candidate_visible_utc`.
    - Shared low-level pure helpers: `_resolve_candidate_proven_ba1` and `_eval_ba1_collision_contrapositives`.
    """
    if len(bundle_bytes) > LOCKED_MAX_BUNDLE_BYTES:
        raise Gate1SafeError("REPLAY_ERR_BUNDLE_EXCEEDS_64MIB_CAP")
    actual_bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    if actual_bundle_sha != expected_bundle_sha256.lower():
        raise Gate1SafeError("REPLAY_ERR_EXTERNAL_BUNDLE_SHA_MISMATCH")

    bundle = json.loads(bundle_bytes.decode("utf-8", errors="strict"))
    if bundle.get("schema") != "phase5_card5_gate1_v6_full_synth_105_replay_bundle":
        raise Gate1SafeError("REPLAY_ERR_BUNDLE_SCHEMA")

    fi = bundle["frozen_inputs"]
    actual_inputs_sha = hashlib.sha256(json.dumps(fi, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if actual_inputs_sha != expected_inputs_sha256.lower():
        raise Gate1SafeError("REPLAY_ERR_EXTERNAL_INPUTS_SHA_MISMATCH")

    page_size = int(fi["page_size"])
    batch_size = int(fi["graphql_batch_size"])
    n_cap = int(fi["n_cap"])
    actual_q_sha = compute_frozen_queries_manifest_sha256(page_size)
    if actual_q_sha != expected_queries_sha256.lower():
        raise Gate1SafeError("REPLAY_ERR_EXTERNAL_QUERIES_SHA_MISMATCH")

    out_art = bundle["output_artifact"]
    exchanges = bundle["raw_exchange_records"]
    if type(exchanges) is not list or len(exchanges) == 0:
        raise Gate1SafeError("REPLAY_ERR_EMPTY_EXCHANGES")

    expected_top_keys = {
        "schema", "window_process_state", "expected_pre_query_track1", "evaluation_state",
        "receipt_validity", "overall_pass", "error_code", "consistency_mode", "window_utc",
        "base_exposure_ledger_sha256", "enriched56_supplement_sha256", "frozen_queries_manifest_sha256",
        "raw_sequences_or_responses_persisted", "total_attempts", "total_posts_sent", "total_response_bytes",
        "per_stage_accounting", "request_logs", "server_order_audit", "pass1_audit", "pass2_audit",
        "total_window_candidates", "track1_strict_clean", "track2_ledger56_desc",
        "overlap_track1_and_track2_enrolled_count", "per_entry_audit",
        "first_full_window_attempt_utc", "first_full_window_request_utc",
        "request_delivery_status", "first_window_candidate_visible_utc",
    }
    if type(out_art) is not dict or set(out_art.keys()) != expected_top_keys:
        raise Gate1SafeError("REPLAY_ERR_TOP_LEVEL_KEYS_MISMATCH")

    # 1. Verify strict GLOBAL monotonic sequence index AND strict monotonic stage progression!
    stage_rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    prev_stage_rank = -1
    stage_seq_counters = {s: 0 for s in STAGE_ORDER}
    parsed_by_stage: Dict[str, List[Dict[str, Any]]] = {s: [] for s in STAGE_ORDER}
    tot_resp_bytes = 0
    exp_req_logs: List[Dict[str, Any]] = []

    for idx, ex in enumerate(exchanges):
        if ex.get("global_seq_idx") != idx:
            raise Gate1SafeError("REPLAY_ERR_GLOBAL_SEQ_NON_MONOTONIC")
        stg = ex.get("stage")
        if stg not in stage_rank:
            raise Gate1SafeError("REPLAY_ERR_UNKNOWN_STAGE")
        rk = stage_rank[stg]
        if rk < prev_stage_rank:
            raise Gate1SafeError("REPLAY_ERR_STAGE_ORDER_VIOLATION")
        prev_stage_rank = rk
        if ex.get("stage_seq_idx") != stage_seq_counters[stg]:
            raise Gate1SafeError("REPLAY_ERR_STAGE_SEQ_MISMATCH")
        stage_seq_counters[stg] += 1
        if ex.get("http_status") != 200:
            raise Gate1SafeError("REPLAY_ERR_NON_200")
        req_b = json.dumps(ex["req_payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(req_b).hexdigest() != ex["req_sha256"]:
            raise Gate1SafeError("REPLAY_ERR_REQ_SHA_MISMATCH")
        raw_b = base64.b64decode(ex["raw_response_b64"].encode("ascii"), validate=True)
        tot_resp_bytes += len(raw_b)
        if hashlib.sha256(raw_b).hexdigest() != ex["raw_sha256"]:
            raise Gate1SafeError("REPLAY_ERR_RAW_SHA_MISMATCH")
        p_obj = strict_json_loads(raw_b)
        if hashlib.sha256(json.dumps(p_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest() != ex["canon_sha256"]:
            raise Gate1SafeError("REPLAY_ERR_CANON_SHA_MISMATCH")
        parsed_by_stage[stg].append({**ex, "_parsed": p_obj})
        exp_req_logs.append({
            "global_seq_idx": idx,
            "stage": stg,
            "stage_seq_idx": ex["stage_seq_idx"],
            "host": ex["host"],
            "path": ex["path"],
            "req_bytes_len": len(req_b),
            "req_sha256": ex["req_sha256"],
            "write_started": True,
            "post_sent": True,
            "http_status": 200,
            "raw_bytes_len": len(raw_b),
            "raw_sha256": ex["raw_sha256"],
            "canon_sha256": ex["canon_sha256"],
            "response_parsed_ok": True,
            "pass_ok": True,
            "error_code": "OK",
        })

    if out_art.get("total_attempts") != len(exchanges) or out_art.get("total_posts_sent") != len(exchanges) or out_art.get("total_response_bytes") != tot_resp_bytes:
        raise Gate1SafeError("REPLAY_ERR_TOP_LEVEL_ACCOUNTING_MISMATCH")
    exp_per_stage = {
        s: {"attempts": stage_seq_counters[s], "posts_sent": stage_seq_counters[s], "parsed_ok": stage_seq_counters[s], "passed": stage_seq_counters[s]}
        for s in STAGE_ORDER
    }
    if out_art.get("per_stage_accounting") != exp_per_stage:
        raise Gate1SafeError("REPLAY_ERR_PER_STAGE_ACCOUNTING_MISMATCH")
    if out_art.get("request_logs") != exp_req_logs:
        raise Gate1SafeError("REPLAY_ERR_REQUEST_LOG_ROW_MISMATCH")

    # 2. Independently replay Search Pass 1 & Pass 2
    def _replay_search_indep(stg: str) -> Dict[str, Any]:
        rows = parsed_by_stage[stg]
        if not rows:
            raise Gate1SafeError("REPLAY_ERR_NO_SEARCH_ROWS")
        ids: List[str] = []
        seen: Set[str] = set()
        pages_meta: List[Dict[str, Any]] = []
        exp_tot: Optional[int] = None
        exp_start = 0
        term_proof = ""
        for r_i, row in enumerate(rows):
            if row["req_payload"] != build_frozen_search_payload(exp_start, page_size):
                raise Gate1SafeError("REPLAY_ERR_SEARCH_REQ_PAYLOAD")
            t, rids = validate_and_extract_search_response(row["_parsed"])
            if exp_tot is None:
                exp_tot = t
            elif t != exp_tot:
                raise Gate1SafeError("REPLAY_ERR_SEARCH_TOTAL_DRIFT")
            if exp_tot == 0:
                if rids or r_i != len(rows) - 1:
                    raise Gate1SafeError("REPLAY_ERR_EMPTY_SEARCH_INVALID")
                pages_meta.append({
                    "page": r_i, "start": exp_start, "count": 0, "total_count": t,
                    "req_sha256": row["req_sha256"], "raw_sha256": row["raw_sha256"], "canon_sha256": row["canon_sha256"],
                })
                term_proof = "EMPTY_WINDOW_TOTAL_0"
                break
            if exp_start >= exp_tot:
                if rids or r_i != len(rows) - 1:
                    raise Gate1SafeError("REPLAY_ERR_EXTRA_TERMINATION_PAGE")
                pages_meta.append({
                    "page": r_i, "start": exp_start, "count": 0, "total_count": t,
                    "is_termination_probe": True,
                    "req_sha256": row["req_sha256"], "raw_sha256": row["raw_sha256"], "canon_sha256": row["canon_sha256"],
                })
                term_proof = "EXACT_MULTIPLE_EMPTY_PROBE_VERIFIED"
                break
            pages_meta.append({
                "page": r_i, "start": exp_start, "count": len(rids), "total_count": t,
                "req_sha256": row["req_sha256"], "raw_sha256": row["raw_sha256"], "canon_sha256": row["canon_sha256"],
            })
            for cid in rids:
                if cid in seen:
                    raise Gate1SafeError("REPLAY_ERR_DUP_SEARCH_ID")
                seen.add(cid)
                ids.append(cid)
            if len(rids) < page_size:
                if r_i != len(rows) - 1:
                    raise Gate1SafeError("REPLAY_ERR_TRAILING_SEARCH_ROWS")
                term_proof = "SHORT_FINAL_PAGE"
                break
            exp_start += page_size
        if exp_tot is None or len(ids) != exp_tot:
            raise Gate1SafeError("REPLAY_ERR_SEARCH_COUNT_INCOMPLETE")
        return {"ids": ids, "total_count": exp_tot, "termination_proof": term_proof, "pages": pages_meta}

    s1_rec = _replay_search_indep("pass1_search")
    s2_rec = _replay_search_indep("pass2_search")
    ids1, tot1 = s1_rec["ids"], s1_rec["total_count"]
    ids2, tot2 = s2_rec["ids"], s2_rec["total_count"]
    if ids1 != ids2 or tot1 != tot2:
        raise Gate1SafeError("REPLAY_ERR_TWO_PASS_SEARCH_DRIFT")
    if len(exchanges) != compute_required_two_pass_requests(tot1, page_size, batch_size):
        raise Gate1SafeError("REPLAY_ERR_EXCHANGE_COUNT_FORMULA")

    # 3. Independently replay GQL Pass 1 & Pass 2 (INCLUDING rev_dt >= init_dt in BOTH passes! §222.3.2)
    exp_batches = [ids1[i : i + batch_size] for i in range(0, len(ids1), batch_size)]
    if len(parsed_by_stage["pass1_gql"]) != len(exp_batches) or len(parsed_by_stage["pass2_gql"]) != len(exp_batches):
        raise Gate1SafeError("REPLAY_ERR_GQL_BATCH_COUNT_MISMATCH")

    raw_by_id: Dict[str, Dict[str, Any]] = {}
    rev1: Dict[str, List[Any]] = {}
    exp_p1_batches: List[Dict[str, Any]] = []
    for b_idx, (row, eb) in enumerate(zip(parsed_by_stage["pass1_gql"], exp_batches)):
        if row["req_payload"] != {"query": FROZEN_GRAPHQL_DETAIL_QUERY, "variables": {"ids": eb}}:
            raise Gate1SafeError("REPLAY_ERR_P1_GQL_REQ")
        validate_strict_schema(row["_parsed"], RAW_GRAPHQL_DETAIL_RESPONSE_SCHEMA)
        ents = row["_parsed"]["data"]["entries"]
        gids = [normalize_pdb_id(e["rcsb_id"]) for e in ents]
        if set(gids) != set(eb) or len(gids) != len(eb):
            raise Gate1SafeError("REPLAY_ERR_P1_GQL_1TO1")
        exp_p1_batches.append({"batch_idx": b_idx, "count": len(ents), "req_sha256": row["req_sha256"], "raw_sha256": row["raw_sha256"], "canon_sha256": row["canon_sha256"]})
        for e, c in zip(ents, gids):
            raw_by_id[c] = e
            acc = e["rcsb_accession_info"]
            idt = parse_strict_utc_timestamp(acc["initial_release_date"])
            rdt = parse_strict_utc_timestamp(acc["revision_date"])
            if rdt < idt:
                raise Gate1SafeError("REPLAY_ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE")
            st = e["pdbx_database_status"]["status_code"] if e["pdbx_database_status"] else None
            rev1[c] = [st, acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"]]

    rev2: Dict[str, List[Any]] = {}
    exp_p2_batches: List[Dict[str, Any]] = []
    for b_idx, (row, eb) in enumerate(zip(parsed_by_stage["pass2_gql"], exp_batches)):
        if row["req_payload"] != {"query": FROZEN_GRAPHQL_REVISION_PASS2_QUERY, "variables": {"ids": eb}}:
            raise Gate1SafeError("REPLAY_ERR_P2_GQL_REQ")
        validate_strict_schema(row["_parsed"], RAW_GRAPHQL_REV_PASS2_SCHEMA)
        ents = row["_parsed"]["data"]["entries"]
        gids = [normalize_pdb_id(e["rcsb_id"]) for e in ents]
        if set(gids) != set(eb) or len(gids) != len(eb):
            raise Gate1SafeError("REPLAY_ERR_P2_GQL_1TO1")
        exp_p2_batches.append({"batch_idx": b_idx, "count": len(ents), "req_sha256": row["req_sha256"], "raw_sha256": row["raw_sha256"], "canon_sha256": row["canon_sha256"]})
        for e, c in zip(ents, gids):
            acc = e["rcsb_accession_info"]
            idt = parse_strict_utc_timestamp(acc["initial_release_date"])
            rdt = parse_strict_utc_timestamp(acc["revision_date"])
            if rdt < idt:
                raise Gate1SafeError("REPLAY_ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE")
            st = e["pdbx_database_status"]["status_code"] if e["pdbx_database_status"] else None
            rev2[c] = [st, acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"]]

    if rev1 != rev2:
        raise Gate1SafeError("REPLAY_ERR_TWO_PASS_REVISION_DRIFT")
    if out_art["pass1_audit"]["revision_bindings"] != rev1 or out_art["pass2_audit"]["revision_bindings"] != rev2:
        raise Gate1SafeError("REPLAY_ERR_STORED_REVISION_BINDINGS_MISMATCH")
    if out_art["pass1_audit"] != {"search": s1_rec, "graphql_batches": exp_p1_batches, "revision_bindings": dict(sorted(rev1.items()))}:
        raise Gate1SafeError("REPLAY_ERR_STORED_PASS1_AUDIT_MISMATCH")
    if out_art["pass2_audit"] != {"search": s2_rec, "graphql_batches": exp_p2_batches, "revision_bindings": dict(sorted(rev2.items()))}:
        raise Gate1SafeError("REPLAY_ERR_STORED_PASS2_AUDIT_MISMATCH")

    # 4. Independently reconstruct server order audit, alias closure, canonical BA1, ALL per-entry & per-track fields!
    invs_list: List[Dict[str, Any]] = []
    for i in range(len(ids1) - 1):
        a_id, b_id = ids1[i], ids1[i + 1]
        a_k = (rev1[a_id][1], a_id)
        b_k = (rev1[b_id][1], b_id)
        if a_k > b_k:
            invs_list.append({"pos": i, "prev": [a_id, rev1[a_id][1]], "next": [b_id, rev1[b_id][1]]})
    exp_srv_audit = {
        "exact_asc_release_id_order": len(invs_list) == 0,
        "inversion_count": len(invs_list),
        "first_inversions_sample": invs_list[:10],
    }
    if out_art.get("server_order_audit") != exp_srv_audit:
        raise Gate1SafeError("REPLAY_ERR_SERVER_ORDER_AUDIT_MISMATCH")

    hist_recs = fi["enriched56_records"]
    tax_map = {int(k): v for k, v in fi["taxonomy_viral_lookup"].items()}
    has_unb = bool(fi["has_unbounded_out_of_scope_gaps"])
    hist_unres_sorted = sorted(h["canonical_pdb_id"] for h in hist_recs if not h.get("alias_metadata_resolved", True))

    # Independent union-find with lexicographically minimal root = ALIAS_COMP_<min(nodes)>
    parent_uf: Dict[str, str] = {}
    def uf_find(x: str) -> str:
        parent_uf.setdefault(x, x)
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x
    def uf_union(a: str, b: str) -> None:
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            if ra < rb:
                parent_uf[rb] = ra
            else:
                parent_uf[ra] = rb

    hist_nodes_ind: Set[str] = set()
    for h in hist_recs:
        hc = normalize_pdb_id(h["canonical_pdb_id"])
        hist_nodes_ind.add(hc)
        uf_find(hc)
        for ha in h["obs_spr_alias_edges"]:
            nh = normalize_pdb_id(ha)
            hist_nodes_ind.add(nh)
            uf_union(hc, nh)

    cand_al_ok: Dict[str, bool] = {}
    for c in ids1:
        uf_find(c)
        als, ok_al = _extract_obs_spr_aliases_checked(c, raw_by_id[c]["pdbx_database_PDB_obs_spr"])
        cand_al_ok[c] = ok_al
        for a in als:
            uf_union(c, a)

    exp_roots = {uf_find(n) for n in hist_nodes_ind}
    root_win_cnt: Dict[str, int] = {}
    for c in ids1:
        r = uf_find(c)
        root_win_cnt[r] = root_win_cnt.get(r, 0) + 1

    w_start = parse_strict_utc_timestamp(LOCKED_WINDOW_START_UTC)
    w_end = parse_strict_utc_timestamp(LOCKED_WINDOW_END_UTC)
    ordered = sorted(ids1, key=lambda c: (rev1[c][1], c))

    t1_qual_pre: List[Tuple[str, str, str]] = []
    t2_qual_pre: List[Tuple[str, str, str]] = []
    exp_per_entry: Dict[str, Dict[str, Any]] = {}

    for c in ordered:
        e = raw_by_id[c]
        st_c, rel_s, rev_s, maj_r, min_r = rev1[c]
        rel_dt = parse_strict_utc_timestamp(rel_s)
        cids = e["rcsb_entry_container_identifiers"]
        c_asm = cids["assembly_ids"]
        c_pe = cids["polymer_entity_ids"]
        asms = e["assemblies"] or []
        pes = e["polymer_entities"] or []

        el = "ELIGIBLE"
        ba1_pm = "NOT_EVALUATED"
        ba1_prof = None
        csig = None
        tot_len_rec: Optional[int] = None
        if st_c != "REL" or not (w_start <= rel_dt < w_end):
            el = "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
        elif normalize_pdb_id(cids["entry_id"]) != c:
            el = "ELIGIBILITY_UNKNOWN_CONTAINER_ID_MISMATCH"
        elif c_asm is None or e["assemblies"] is None:
            el = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISSING"
        elif len(c_asm) != len(set(c_asm)):
            el = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
        else:
            asm_act = [a["rcsb_assembly_container_identifiers"]["assembly_id"] for a in asms]
            if len(asm_act) != len(set(asm_act)):
                el = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
            elif set(asm_act) != set(c_asm):
                el = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISMATCH"
            elif c_pe is None or e["polymer_entities"] is None:
                el = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISSING"
            elif len(c_pe) != len(set(c_pe)):
                el = "ELIGIBILITY_UNKNOWN_DUPLICATE_ENTITY_ID"
            else:
                pe_act = [p["rcsb_polymer_entity_container_identifiers"]["entity_id"] for p in pes]
                if len(pe_act) != len(set(pe_act)) or set(pe_act) != set(c_pe):
                    el = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISMATCH"
                else:
                    all_as: List[str] = []
                    for pe in pes:
                        al = pe["rcsb_polymer_entity_container_identifiers"]["asym_ids"]
                        if al is None or len(al) == 0 or len(al) != len(set(al)):
                            el = "ELIGIBILITY_UNKNOWN_INVALID_ASYM_IDS"
                            break
                        all_as.extend(al)
                    if el == "ELIGIBLE" and len(all_as) != len(set(all_as)):
                        el = "ELIGIBILITY_UNKNOWN_SHARED_ASYM_ACROSS_ENTITIES"

        if el == "ELIGIBLE":
            a1 = [a for a in asms if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
            if "1" not in (c_asm or []) or len(a1) != 1:
                el = "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
            else:
                ok_b, copies_b, ba1_pm = _resolve_candidate_proven_ba1(a1[0], pes, None)
                if not ok_b or copies_b is None:
                    el = ba1_pm
                else:
                    cc_map: Dict[Tuple[str, str], int] = {}
                    tot_l = 0
                    sf = False
                    ts = None
                    tp = tr = 0
                    for pe in pes:
                        eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
                        cnt = copies_b[eid]
                        if cnt == 0:
                            continue
                        ep = pe["entity_poly"]
                        fc = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code"] if ep else None)
                        cc = strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"] if ep else None)
                        if cc is None:
                            el = "ELIGIBILITY_UNKNOWN_MISSING_SEQUENCE"
                            break
                        pt = ep["type"]
                        if pt == "polypeptide(L)":
                            npt = "proteinChain"
                            tp += cnt
                            if fc is None or fc != cc or not set(cc).issubset(ALLOWED_CANONICAL_AA):
                                sf = True
                        elif pt == "polyribonucleotide":
                            npt = "rnaSequence"
                            tr += cnt
                            if fc is None or fc != cc or not set(cc).issubset(ALLOWED_CANONICAL_RNA):
                                sf = True
                        else:
                            el = "EXCLUDED_FORBIDDEN_POLYMER_OR_COMPOSITION"
                            break
                        tot_l += cnt * len(cc)
                        hsh = hashlib.sha256(cc.encode("utf-8")).hexdigest()
                        cc_map[(npt, hsh)] = cc_map.get((npt, hsh), 0) + cnt
                        pm = pe["rcsb_polymer_entity"]
                        ogs = pe["rcsb_entity_source_organism"]
                        if pm is None or pm["rcsb_source_part_count"] != 1 or not ogs:
                            ts = ts or "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                        else:
                            for og in ogs:
                                tid = og["ncbi_taxonomy_id"]
                                if tid is None:
                                    ts = ts or "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                                else:
                                    vf = tax_map.get(tid)
                                    if vf is True:
                                        ts = "EXCLUDED_VIRAL"
                                    elif vf is None:
                                        ts = ts or "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                    if el == "ELIGIBLE":
                        tot_len_rec = tot_l
                        ms = sorted([[k[0], k[1], v] for k, v in cc_map.items()])
                        csig = hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode("utf-8")).hexdigest()
                        ba1_prof = {"comp_sig_sha256": csig, "protein_instances": tp, "rna_instances": tr, "total_instances": tp + tr, "active_canonical_entity_set": sorted(cc_map.keys())}
                        if tot_l > LOCKED_MAX_BA1_RESIDUES:
                            el = "EXCLUDED_BA1_LEN_EXCEEDS_1024"
                        elif sf:
                            el = "EXCLUDED_NONCANONICAL_OR_AMBIGUOUS_SEQ"
                        elif ts is not None:
                            el = ts

        comp_root = uf_find(c)
        comp_lbl = f"ALIAS_COMP_{comp_root}"
        is_dir = comp_root in exp_roots
        is_amb = root_win_cnt[comp_root] > 1
        unk_id_rsns: List[str] = []
        if not cand_al_ok[c]:
            unk_id_rsns.append("CANDIDATE_ALIAS_METADATA_UNRESOLVED")
        if is_amb:
            unk_id_rsns.append("WINDOW_ALIAS_IDENTITY_AMBIGUITY")
        for hid in hist_unres_sorted:
            unk_id_rsns.append(f"HIST56_ALIAS_METADATA_UNRESOLVED:{hid}")
        idp = "HIT" if is_dir else ("UNKNOWN" if unk_id_rsns else "RULED_OUT_WITHIN_DECLARED_OBS_SPR_SCOPE")

        c_hit = False
        unk_comp_rsns: List[str] = []
        if ba1_prof is None:
            unk_comp_rsns.append("CANDIDATE_BA1_UNPROVEN")
        else:
            for hr in hist_recs:
                st_h, rsn_h = _eval_ba1_collision_contrapositives(ba1_prof, hr)
                if st_h == "EXACT_MATCH":
                    c_hit = True
                elif st_h == "UNKNOWN":
                    unk_comp_rsns.append(f"{hr['canonical_pdb_id']}:{rsn_h}")
        cmpp = "HIT" if c_hit else ("UNKNOWN" if unk_comp_rsns else "RULED_OUT_WITHIN_56")

        if idp == "HIT":
            p1, p2 = "EXPOSED_DIRECT_ID_OR_ALIAS", "EXPOSED_DIRECT_ID_OR_ALIAS"
        elif cmpp == "HIT":
            p1, p2 = "EXPOSED_EXACT_COMPOSITION_DERIVED", "EXPOSED_EXACT_COMPOSITION_DERIVED"
        elif idp == "UNKNOWN" or cmpp == "UNKNOWN":
            p1, p2 = "ISOLATED_EXPOSURE_UNKNOWN", "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER56"
        else:
            p2 = "NOT_DETECTED_IN_AUDITED_56ID_LEDGER"
            p1 = "ISOLATED_EXPOSURE_UNKNOWN" if has_unb else "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER"

        def _pd(ep: str, nd: str) -> str:
            if el == "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE":
                return "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
            if ep == "EXPOSED_DIRECT_ID_OR_ALIAS":
                return "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS"
            if ep == "EXPOSED_EXACT_COMPOSITION_DERIVED":
                return "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED"
            if ep != nd:
                return ep
            if el != "ELIGIBLE":
                return el
            return "QUALIFIED_PRE_DEDUP"

        d1 = _pd(p1, "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER")
        d2 = _pd(p2, "NOT_DETECTED_IN_AUDITED_56ID_LEDGER")
        if d1 == "QUALIFIED_PRE_DEDUP":
            assert csig is not None
            t1_qual_pre.append((c, rel_s, csig))
        if d2 == "QUALIFIED_PRE_DEDUP":
            assert csig is not None
            t2_qual_pre.append((c, rel_s, csig))
        exp_per_entry[c] = {
            "pdb_id": c,
            "initial_release_utc": rel_s,
            "release_day_utc": rel_s[:10],
            "revision": f"{maj_r}.{min_r}",
            "alias_component_id": comp_lbl,
            "raw_exposure_flags": {
                "identity_path_within_56": idp,
                "composition_path_within_56": cmpp,
                "flag_direct_id_or_alias": is_dir,
                "flag_exact_composition_derived_56": c_hit,
                "flag_alias_window_ambiguity": is_amb,
                "flag_candidate_alias_metadata_resolved": cand_al_ok[c],
                "flag_out_of_scope_unbounded_gaps_present": has_unb,
            },
            "unknown_reasons_identity_56": sorted(unk_id_rsns),
            "unknown_reasons_composition_56": sorted(unk_comp_rsns),
            "track1_exposure_primary": p1,
            "track2_exposure_primary": p2,
            "ba1_proof_mode": ba1_pm,
            "total_ba1_len": tot_len_rec,
            "composition_sig_sha256": csig,
            "eligibility_status": el,
            "track1_final_disposition": d1,
            "track2_final_disposition": d2,
        }

    def _verify_track_full(t_name: str, t_obj: Dict[str, Any], q_pre: List[Tuple[str, str, str]], d_key: str) -> Set[str]:
        seen_s: Dict[str, str] = {}
        dedup_l: List[Tuple[str, str]] = []
        d_map: Dict[str, Dict[str, Any]] = {}
        for c, r_ts, cs in q_pre:
            if cs in seen_s:
                d_map[c] = {"status": "REMOVED_EXACT_COMPOSITION_DUPLICATE", "duplicate_of": seen_s[cs]}
                exp_per_entry[c][d_key] = "DEDUP_REMOVED_CROSS_CANDIDATE_EXACT_COMPOSITION"
            else:
                seen_s[cs] = c
                d_map[c] = {"status": "UNIQUE_KEPT", "duplicate_of": None}
                dedup_l.append((c, r_ts))
        enr = [x[0] for x in dedup_l[:n_cap]]
        ovf = [x[0] for x in dedup_l[n_cap:]]
        for c in enr:
            exp_per_entry[c][d_key] = "ENROLLED_FINAL"
        for c in ovf:
            exp_per_entry[c][d_key] = "OVERFLOW_EXCEEDS_N_CAP"
        exp_disp_counts: Dict[str, int] = {}
        for c in ordered:
            dv = exp_per_entry[c][d_key]
            exp_disp_counts[dv] = exp_disp_counts.get(dv, 0) + 1
        cts = dedup_l[len(enr) - 1][1] if enr else None
        cday = cts[:10] if cts else None
        sdo = sum(1 for _, r_ts in dedup_l[n_cap:] if cday is not None and r_ts[:10] == cday)
        exp_out = "COMPLETE_ENUMERATION_NONEMPTY_ENROLLED" if len(enr) > 0 else "COMPLETE_ENUMERATION_ZERO_ENROLLED"
        exp_est = "ENROLLED_PENDING_GATE2_GATE3" if len(enr) > 0 else "NO_ESTIMAND"

        exp_track_obj = {
            "track_name": t_name,
            "track_enrollment_outcome": exp_out,
            "estimand_status": exp_est,
            "n_cap": n_cap,
            "pre_cap_qualified_pre_dedup": len(q_pre),
            "pre_cap_qualified_dedup": len(dedup_l),
            "enrolled_count": len(enr),
            "overflow_count": len(ovf),
            "cutoff_boundary_release_utc": cts,
            "cutoff_boundary_day_utc": cday,
            "same_day_overflow_at_cutoff_day": sdo,
            "disposition_counts": dict(sorted(exp_disp_counts.items())),
            "enrolled_ids": enr,
            "overflow_ids": ovf,
            "dedup_map": dict(sorted(d_map.items())),
        }
        if t_obj.get("track_name") != t_name or t_obj.get("n_cap") != n_cap:
            raise Gate1SafeError("REPLAY_ERR_TRACK_NAME_OR_NCAP_MISMATCH")
        if t_obj.get("track_enrollment_outcome") != exp_out or t_obj.get("estimand_status") != exp_est:
            raise Gate1SafeError("REPLAY_ERR_TRACK_OUTCOME_OR_ESTIMAND_MISMATCH")
        if t_obj.get("pre_cap_qualified_pre_dedup") != len(q_pre) or t_obj.get("pre_cap_qualified_dedup") != len(dedup_l):
            raise Gate1SafeError("REPLAY_ERR_PRE_CAP_QUALIFIED_COUNT_MISMATCH")
        if t_obj.get("enrolled_count") != len(enr) or t_obj.get("enrolled_ids") != enr:
            raise Gate1SafeError("REPLAY_ERR_ENROLLED_LIST_OR_COUNT_MISMATCH")
        if t_obj.get("overflow_count") != len(ovf) or t_obj.get("overflow_ids") != ovf:
            raise Gate1SafeError("REPLAY_ERR_OVERFLOW_LIST_OR_COUNT_MISMATCH")
        if t_obj.get("cutoff_boundary_release_utc") != cts or t_obj.get("cutoff_boundary_day_utc") != cday or t_obj.get("same_day_overflow_at_cutoff_day") != sdo:
            raise Gate1SafeError("REPLAY_ERR_CUTOFF_OR_SAMEDAY_OVERFLOW_MISMATCH")
        if t_obj.get("disposition_counts") != dict(sorted(exp_disp_counts.items())):
            raise Gate1SafeError("REPLAY_ERR_DISPOSITION_COUNTS_MISMATCH")
        if t_obj.get("dedup_map") != dict(sorted(d_map.items())):
            raise Gate1SafeError("REPLAY_ERR_DEDUP_MAP_MISMATCH")
        if t_obj != exp_track_obj:
            raise Gate1SafeError("REPLAY_ERR_TRACK_OBJECT_EXACT_MISMATCH")
        return set(enr)

    t1_enr_set = _verify_track_full("track1_strict_clean", out_art["track1_strict_clean"], t1_qual_pre, "track1_final_disposition")
    t2_enr_set = _verify_track_full("track2_ledger56_desc", out_art["track2_ledger56_desc"], t2_qual_pre, "track2_final_disposition")
    if out_art.get("overlap_track1_and_track2_enrolled_count") != len(t1_enr_set.intersection(t2_enr_set)):
        raise Gate1SafeError("REPLAY_ERR_OVERLAP_COUNT_MISMATCH")
    if out_art.get("total_window_candidates") != len(ordered):
        raise Gate1SafeError("REPLAY_ERR_TOTAL_CANDIDATES_MISMATCH")

    # Full exact-equality per-row verification across ALL 16 keys (including ALL 7 raw_exposure_flags & both unknown_reasons lists! §222.3.3)
    if len(out_art["per_entry_audit"]) != len(ordered):
        raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_LEN")
    for row, c in zip(out_art["per_entry_audit"], ordered):
        exp_r = exp_per_entry[c]
        if row.get("pdb_id") != exp_r["pdb_id"] or row.get("initial_release_utc") != exp_r["initial_release_utc"] or row.get("release_day_utc") != exp_r["release_day_utc"] or row.get("revision") != exp_r["revision"] or row.get("alias_component_id") != exp_r["alias_component_id"]:
            raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_IDENTITY_OR_REV")
        if row.get("composition_sig_sha256") != exp_r["composition_sig_sha256"] or row.get("total_ba1_len") != exp_r["total_ba1_len"] or row.get("eligibility_status") != exp_r["eligibility_status"] or row.get("ba1_proof_mode") != exp_r["ba1_proof_mode"]:
            raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_SIG_OR_ELIGIBILITY")
        if row.get("raw_exposure_flags") != exp_r["raw_exposure_flags"]:
            raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_EXPOSURE_FLAGS")
        if row.get("unknown_reasons_identity_56") != exp_r["unknown_reasons_identity_56"] or row.get("unknown_reasons_composition_56") != exp_r["unknown_reasons_composition_56"]:
            raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_UNKNOWN_REASONS")
        if row.get("track1_exposure_primary") != exp_r["track1_exposure_primary"] or row.get("track2_exposure_primary") != exp_r["track2_exposure_primary"]:
            raise Gate1SafeError("REPLAY_ERR_EXPOSURE_PRIMARY_MISMATCH")
        if row.get("track1_final_disposition") != exp_r["track1_final_disposition"] or row.get("track2_final_disposition") != exp_r["track2_final_disposition"]:
            raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_FINAL_DISPOSITION")
        if row != exp_r:
            raise Gate1SafeError("REPLAY_ERR_PER_ENTRY_EXACT_MISMATCH")

    # Static top-level governance & structural checks + type/presence check on non-byte-derivable timestamps
    if (
        out_art["schema"] != "phase5_card5_gate1_full_window_result_v6"
        or out_art["window_process_state"] != "COMPLETE_ENUMERATION_COMPLETED"
        or out_art["expected_pre_query_track1"] != "STRUCTURAL_EMPTY_SET_IF_UNBOUNDED_GAPS_APPLY"
        or out_art["evaluation_state"] != "NOT_YET_EXECUTED"
        or out_art["receipt_validity"] != "VALID_DUAL_TRACK_GATE1_COHORT_LEDGER"
        or out_art["overall_pass"] is not True
        or out_art["error_code"] != "OK"
        or out_art["consistency_mode"] != "TWO_PASS_OBSERVED_ID_AND_REVISION_CONSISTENCY_ONLY"
        or out_art["window_utc"] != [LOCKED_WINDOW_START_UTC, LOCKED_WINDOW_END_UTC]
        or out_art["base_exposure_ledger_sha256"] != PINNED_BASE_LEDGER_SHA256
        or out_art["enriched56_supplement_sha256"] != fi["enriched56_sha256"]
        or out_art["frozen_queries_manifest_sha256"] != actual_q_sha
        or out_art["raw_sequences_or_responses_persisted"] is not False
        or out_art["request_delivery_status"] != "SENT_CONFIRMED"
    ):
        raise Gate1SafeError("REPLAY_ERR_TOP_LEVEL_STATIC_FIELDS_MISMATCH")
    if type(out_art["first_full_window_attempt_utc"]) is not str or type(out_art["first_full_window_request_utc"]) is not str:
        raise Gate1SafeError("REPLAY_ERR_RUNTIME_TIMESTAMPS_TYPE")
    if (len(ordered) > 0 and type(out_art["first_window_candidate_visible_utc"]) is not str) or (len(ordered) == 0 and out_art["first_window_candidate_visible_utc"] is not None):
        raise Gate1SafeError("REPLAY_ERR_VISIBLE_TIMESTAMP_PRESENCE")

    return hashlib.sha256(json.dumps(out_art, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# =============================================================================
# ATOMIC KERNEL os.link() VERIFIED WRITER (§216.3.3)
# =============================================================================
def write_json_atomic_verified(
    out_path: Path,
    obj: Dict[str, Any],
    *,
    write_fn: Callable[[int, bytes], int] = os.write,
    fsync_fn: Callable[[int], None] = os.fsync,
    link_fn: Callable[[str, str], None] = os.link,
    post_link_read_fn: Optional[Callable[[Path], bytes]] = None,
) -> str:
    if out_path.exists() or out_path.is_symlink():
        raise Gate1SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gate1_v6_", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    linked = False
    try:
        view = memoryview(payload)
        written = 0
        total = len(payload)
        while written < total:
            n = write_fn(fd, bytes(view[written:]))
            if type(n) is not int or n < 0:
                raise Gate1SafeError("ERR_ATOMIC_WRITE_FAILED")
            if n == 0:
                raise Gate1SafeError("ERR_ATOMIC_WRITE_ZERO_PROGRESS")
            written += n
        fsync_fn(fd)
        os.close(fd)
        fd = -1
        tmp_bytes = tmp_path.read_bytes()
        if len(tmp_bytes) != total or hashlib.sha256(tmp_bytes).hexdigest() != expected_sha:
            raise Gate1SafeError("ERR_ATOMIC_TMP_VERIFY_MISMATCH")
        try:
            link_fn(str(tmp_path), str(out_path))
        except FileExistsError as e:
            raise Gate1SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS") from e
        linked = True
        tmp_path.unlink()
        reader = post_link_read_fn if post_link_read_fn is not None else (lambda p: p.read_bytes())
        final_bytes = reader(out_path)
        if len(final_bytes) != total or hashlib.sha256(final_bytes).hexdigest() != expected_sha:
            raise Gate1SafeError("ERR_ATOMIC_FINAL_VERIFY_MISMATCH")
        return expected_sha
    except Gate1SafeError:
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
    except OSError as e:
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
        raise Gate1SafeError("ERR_ATOMIC_WRITE_IO_ERROR") from e


# =============================================================================
# COMPREHENSIVE OFFLINE MOCK SELF-TEST SUITE (ALL §216.3 & ERRATA v1.5!)
# =============================================================================
def run_mock_self_test(out_full_synth_bundle_path: Optional[Path] = None) -> Dict[str, Any]:
    _block_network_for_offline_mode()
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise Gate1SafeError("ERR_MUST_RUN_AS_NOBODY")
    net_blocked = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    if not net_blocked:
        raise Gate1SafeError("ERR_NETWORK_NOT_BLOCKED")

    valid_env = {
        "HTTP_PROXY": LOCKED_PROXY_URL,
        "HTTPS_PROXY": LOCKED_PROXY_URL,
        "http_proxy": LOCKED_PROXY_URL,
        "https_proxy": LOCKED_PROXY_URL,
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "no_proxy": "localhost,127.0.0.1,::1",
    }

    # Helper to construct synthetic 56-ID enriched records matching `enrich_phase5_card5_exposed56_v1.py`
    def _mk_hist_rec(cid: str, p_seq: str, r_seq: str, aliases: Sequence[str] = (), unproven: bool = False) -> Dict[str, Any]:
        ps, _ = canonicalize_seq_sha256(p_seq)
        rs, _ = canonicalize_seq_sha256(r_seq)
        assert ps is not None and rs is not None
        ms = sorted([["proteinChain", ps, 1], ["rnaSequence", rs, 1]])
        sig = None if unproven else hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest()
        return {
            "canonical_pdb_id": cid,
            "alias_metadata_resolved": True,
            "obs_spr_alias_edges": list(aliases),
            "ba1_status": "UNPROVEN_BA1" if unproven else "PROVEN_BA1",
            "ba1_composition_sig_sha256": sig,
            "necessary_incompatibility_profile": {
                "has_unique_ba1_info": True,
                "n1_evidence_available": True,
                "ba1_non_prot_rna_positive": False,
                "ba1_protein_instances": 3 if unproven else 1,
                "ba1_rna_instances": 1,
                "ba1_dna_instances": 0,
                "ba1_na_hybrid_instances": 0,
                "ba1_total_instances": 4 if unproven else 2,
                "ba1_conflict_reasons": [],
                "entry_entity_enumeration_proven_complete": True,
                "complete_entry_canonical_entity_set": sorted([["proteinChain", ps], ["rnaSequence", rs]]),
            },
        }

    # Construct deterministic synthetic 56-ID enriched ledger (matching 56-entry contract)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    synth_enriched56: List[Dict[str, Any]] = [
        _mk_hist_rec("9S05", aas[5] * 20, "GGGCUAGCUACC", aliases=["7SHD"]),
        _mk_hist_rec("8UP1", "ACDEFGHIKLMNPQRSTVWY", "GGGCUAGCUAGC", unproven=True),  # 3P+1R=4 -> ruled out by N2 for 1P+1R!
    ]
    for k in range(2, 56):
        synth_enriched56.append(_mk_hist_rec(f"7H{k:02d}", aas[k % 20] * 18 + "MK", "AAAACCCCGGGG"))
    synth_e56_sha = hashlib.sha256(json.dumps(synth_enriched56, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def mk_raw_entry(
        cid: str, rel: str, p_specs: List[Tuple[str, str, List[str]]], r_specs: List[Tuple[str, str, List[str]]],
        *, extra_pe: Optional[List[Dict[str, Any]]] = None, aliases: Optional[List[str]] = None,
        status_code: str = "REL", container_asm_ids: Optional[List[str]] = None, asm_ids_present: Optional[List[str]] = None,
        tax_id: Optional[int] = 562, wrap_multiline: bool = False,
    ) -> Dict[str, Any]:
        pe_list: List[Dict[str, Any]] = []
        tot_p = tot_r = tot_m = 0
        eids: List[str] = []
        for eid, seq, asyms in p_specs:
            eids.append(eid)
            tot_p += len(asyms)
            tot_m += len(asyms) * len(seq)
            s_out = (seq[:10] + "\n" + seq[10:]) if wrap_multiline else seq
            pe_list.append({
                "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": asyms},
                "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": s_out, "pdbx_seq_one_letter_code_can": s_out},
                "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": tax_id, "ncbi_scientific_name": "E. coli"}],
                "rcsb_polymer_entity": {"rcsb_source_part_count": 1},
            })
        for eid, seq, asyms in r_specs:
            eids.append(eid)
            tot_r += len(asyms)
            tot_m += len(asyms) * len(seq)
            s_out = (seq[:6] + "\n" + seq[6:]) if wrap_multiline else seq
            pe_list.append({
                "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": asyms},
                "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": s_out, "pdbx_seq_one_letter_code_can": s_out},
                "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": tax_id, "ncbi_scientific_name": "E. coli"}],
                "rcsb_polymer_entity": {"rcsb_source_part_count": 1},
            })
        for xpe in extra_pe or []:
            eids.append(xpe["rcsb_polymer_entity_container_identifiers"]["entity_id"])
            pe_list.append(xpe)
        ainfo = {
            "polymer_entity_count": len(p_specs) + len(r_specs),
            "polymer_entity_instance_count": tot_p + tot_r,
            "polymer_entity_instance_count_protein": tot_p,
            "polymer_entity_instance_count_RNA": tot_r,
            "polymer_entity_instance_count_DNA": 0,
            "polymer_entity_instance_count_nucleic_acid_hybrid": 0,
            "polymer_monomer_count": tot_m,
        }
        present = asm_ids_present if asm_ids_present is not None else ["1"]
        c_asm = container_asm_ids if container_asm_ids is not None else list(present)
        asms = [{"rcsb_assembly_container_identifiers": {"assembly_id": aid}, "rcsb_assembly_info": copy.deepcopy(ainfo)} for aid in present]
        obs_spr = [{"id": "SPRSDE", "pdb_id": cid, "replace_pdb_id": al} for al in (aliases or [])] or None
        return {
            "rcsb_id": cid,
            "rcsb_entry_container_identifiers": {"entry_id": cid, "assembly_ids": c_asm, "polymer_entity_ids": eids},
            "pdbx_database_status": {"status_code": status_code},
            "pdbx_database_PDB_obs_spr": obs_spr,
            "rcsb_accession_info": {"initial_release_date": rel, "revision_date": rel, "major_revision": 1, "minor_revision": 0},
            "exptl": [{"method": "ELECTRON MICROSCOPY"}],
            "assemblies": asms,
            "polymer_entities": pe_list,
        }

    def make_server(
        entries: Sequence[Dict[str, Any]],
        *,
        override_total: Optional[int] = None,
        fail_on_call_idx: Optional[Tuple[int, Dict[str, Any]]] = None,
        on_req_hook: Optional[Callable[[int], None]] = None,
    ):
        emap = {normalize_pdb_id(e["rcsb_id"]): e for e in entries}
        ids = [normalize_pdb_id(e["rcsb_id"]) for e in entries]
        st = {"opened": 0, "closed": 0, "resp_closed": 0, "getresponse_calls": 0, "req_normal_returns": 0}

        class _Resp:
            def __init__(self, spec: Dict[str, Any]) -> None:
                self.status = spec.get("status", 200)
                self._chunks = list(spec.get("chunks", [b"{}"]))
                self._i = 0
                self._hdrs = spec.get("headers", {"Content-Type": "application/json; charset=utf-8"})
                self._read_err = spec.get("raise_on_read")
                self._sleep_read = spec.get("sleep_on_read", 0.0)
                self.closed = False

            def getheader(self, k: str, default: Any = None) -> Any:
                for hk, hv in self._hdrs.items():
                    if hk.lower() == k.lower():
                        return hv
                return default

            def read(self, n: int) -> bytes:
                if self._sleep_read > 0.0:
                    time.sleep(self._sleep_read)
                if self._read_err is not None and self._i >= self._read_err[0]:
                    raise self._read_err[1]
                if self._i >= len(self._chunks):
                    return b""
                c = self._chunks[self._i]
                if n > 0 and len(c) > n:
                    out = c[:n]
                    self._chunks[self._i] = c[n:]
                    return out
                self._i += 1
                return c

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    st["resp_closed"] += 1

        class _Conn:
            def __init__(self, ph: str, pp: int, timeout: float, context: ssl.SSLContext) -> None:
                assert ph == LOCKED_PROXY_HOST and pp == LOCKED_PROXY_PORT
                assert context.check_hostname is True and context.verify_mode == ssl.CERT_REQUIRED
                self._idx = st["opened"]
                st["opened"] += 1
                self._host = ""
                self._spec: Dict[str, Any] = {}
                self.closed = False

            def set_tunnel(self, host: str, port: int, headers: Optional[Dict[str, str]] = None) -> None:
                assert port == 443 and headers == {"Host": f"{host}:443"}
                self._host = host

            def request(self, method: str, path: str, body: bytes, headers: Dict[str, str]) -> None:
                assert method == "POST" and headers.get("User-Agent") == LOCKED_USER_AGENT
                if fail_on_call_idx is not None and self._idx == fail_on_call_idx[0]:
                    self._spec = dict(fail_on_call_idx[1])
                    if "raise_on_request" in self._spec:
                        raise self._spec["raise_on_request"]
                    st["req_normal_returns"] += 1
                    if on_req_hook is not None:
                        on_req_hook(self._idx)
                    return
                payload = json.loads(body.decode("utf-8"))
                if self._host == LOCKED_SEARCH_HOST:
                    s0 = payload["request_options"]["paginate"]["start"]
                    rw = payload["request_options"]["paginate"]["rows"]
                    ch = ids[s0 : s0 + rw]
                    tot = override_total if override_total is not None else len(ids)
                    raw = json.dumps({"query_id": "q_v4", "result_type": "entry", "total_count": tot, "result_set": [{"identifier": x, "score": 1.0} for x in ch]}).encode("utf-8")
                else:
                    rids = [normalize_pdb_id(x) for x in payload["variables"]["ids"]]
                    if "Gate1EntryDetails" in payload["query"]:
                        raw = json.dumps({"data": {"entries": [emap[i] for i in rids]}}).encode("utf-8")
                    else:
                        revs = [{"rcsb_id": emap[i]["rcsb_id"], "pdbx_database_status": emap[i]["pdbx_database_status"], "rcsb_accession_info": emap[i]["rcsb_accession_info"]} for i in rids]
                        raw = json.dumps({"data": {"entries": revs}}).encode("utf-8")
                self._spec = {"status": 200, "chunks": [raw[: len(raw) // 2], raw[len(raw) // 2 :]] if len(raw) > 1 else [raw], "headers": {"Content-Type": "application/json", "Content-Length": str(len(raw))}}
                st["req_normal_returns"] += 1
                if on_req_hook is not None:
                    on_req_hook(self._idx)

            def getresponse(self) -> _Resp:
                st["getresponse_calls"] += 1
                return _Resp(self._spec)

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    st["closed"] += 1

        return _Conn, st

    dna_pe = {
        "rcsb_polymer_entity_container_identifiers": {"entity_id": "3", "asym_ids": ["C"]},
        "entity_poly": {"type": "polydeoxyribonucleotide", "pdbx_seq_one_letter_code": "ACGTACGT", "pdbx_seq_one_letter_code_can": "ACGTACGT"},
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 562, "ncbi_scientific_name": "E. coli"}],
        "rcsb_polymer_entity": {"rcsb_source_part_count": 1},
    }
    p2_20 = "YWVTSRQPNMLKIHGFEDCA"
    tax_res = dict_taxonomy_resolver({562: False, 9606: False, 2697049: True})

    # === 1. Exact Integer Request Budget Formula Tests (incl. N=10**400 NO OverflowError! §220.3) ===
    assert compute_required_two_pass_requests(0) == 2
    assert compute_required_two_pass_requests(100) == 12
    assert compute_required_two_pass_requests(1999) == 200
    assert compute_required_two_pass_requests(2000) == 202
    assert compute_required_two_pass_requests(10**400) > 200
    cf_2000, st_2000 = make_server([mk_raw_entry("9A01", "2026-01-01T00:00:00Z", [("1", p2_20, ["A"])], [("2", "GGGCUAGCUAGC", ["B"])])], override_total=2000)
    res_2000, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_2000, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, max_total_requests=200,
    )
    assert res_2000["overall_pass"] is False and res_2000["error_code"] == "ERR_WINDOW_EXCEEDS_MAX_REQUEST_BUDGET"
    assert res_2000["window_process_state"] == "INCOMPLETE_QUERY_HALTED"
    assert res_2000["total_attempts"] == 1 and res_2000["total_posts_sent"] == 1 and st_2000["closed"] == 1
    assert res_2000["request_logs"][0]["response_parsed_ok"] is True and res_2000["request_logs"][0]["pass_ok"] is False
    # Huge synthetic total_count=10**400 -> structured receipt, ZERO OverflowError!
    cf_huge, _ = make_server([mk_raw_entry("9A01", "2026-01-01T00:00:00Z", [("1", p2_20, ["A"])], [("2", "GGGCUAGCUAGC", ["B"])])], override_total=10**400)
    res_huge, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_huge, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, max_total_requests=200,
    )
    assert res_huge["overall_pass"] is False and res_huge["error_code"] == "ERR_WINDOW_EXCEEDS_MAX_REQUEST_BUDGET"

    # === 2. CLEAN-ORDERED 105-Entry Positive Test ===
    ents_105_clean: List[Dict[str, Any]] = []
    for i in range(105):
        cid = f"9S{i:02d}" if i < 100 else f"9T{i - 100:02d}"
        seq_p = aas[i % 20] * 14 + aas[(i // 20) % 20] * 6
        seq_r = "GGGCUAGCU" + "ACGU"[i % 4] + "ACGU"[(i // 4) % 4] + "ACGU"[(i // 16) % 4]
        if i <= 6:
            day = "2026-01-01T00:00:00Z"
        elif i <= 13:
            day = "2026-01-02T00:00:00Z"
        elif i <= 18:
            day = "2026-01-03T00:00:00Z"
        else:
            day = f"2026-01-{4 + ((i - 19) // 6):02d}T00:00:00Z"
        if i == 0:
            ents_105_clean.append(mk_raw_entry(cid, day, [("1", seq_p, ["A"])], [("2", seq_r, ["B"])], extra_pe=[dna_pe], wrap_multiline=True))
        elif i == 6:
            ents_105_clean.append(mk_raw_entry(cid, day, [("1", aas[0] * 20, ["A"])], [("2", "GGGCUAGCUAAA", ["B"])]))
        elif i == 12:
            ents_105_clean.append(mk_raw_entry(cid, day, [("1", seq_p, ["A"]), ("3", p2_20, ["C", "D"])], [("2", seq_r, ["B"])]))
        elif i == 13:
            ents_105_clean.append(mk_raw_entry(cid, day, [("1", seq_p, ["A"])], [("2", seq_r, ["B"])], container_asm_ids=["1", "2"], asm_ids_present=["1"]))
        else:
            ents_105_clean.append(mk_raw_entry(cid, day, [("1", seq_p, ["A"])], [("2", seq_r, ["B"])]))

    cf_105, st_105 = make_server(ents_105_clean)
    r_105, ex_105 = execute_gate1_v6_pipeline(
        conn_factory=cf_105, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, has_unbounded_out_of_scope_gaps=True, strict_server_order=True,
        retain_raw_bytes_for_synth_replay=True,
    )
    assert r_105["overall_pass"] is True and r_105["window_process_state"] == "COMPLETE_ENUMERATION_COMPLETED"
    assert r_105["expected_pre_query_track1"] == "STRUCTURAL_EMPTY_SET_IF_UNBOUNDED_GAPS_APPLY"
    assert r_105["evaluation_state"] == "NOT_YET_EXECUTED"
    assert r_105["server_order_audit"]["exact_asc_release_id_order"] is True and r_105["server_order_audit"]["inversion_count"] == 0
    assert st_105["opened"] == st_105["closed"] == st_105["resp_closed"] == 14
    assert r_105["track1_strict_clean"]["enrolled_count"] == 0 and r_105["track2_ledger56_desc"]["enrolled_count"] == 12
    assert r_105["track2_ledger56_desc"]["cutoff_boundary_day_utc"] == "2026-01-03" and r_105["track2_ledger56_desc"]["same_day_overflow_at_cutoff_day"] == 3

    # === 3. Server-Order 5-Inversion NEGATIVE Test ===
    ents_105_inv = copy.deepcopy(ents_105_clean)
    for i in range(19, 105):
        day_inv = f"2026-01-{4 + ((i - 19) % 17):02d}T00:00:00Z"
        ents_105_inv[i]["rcsb_accession_info"]["initial_release_date"] = day_inv
        ents_105_inv[i]["rcsb_accession_info"]["revision_date"] = day_inv
    cf_inv_strict, _ = make_server(ents_105_inv)
    r_inv_strict, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_inv_strict, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, strict_server_order=True,
    )
    assert r_inv_strict["overall_pass"] is False and r_inv_strict["error_code"] == "ERR_SEARCH_SERVER_ORDER_INVERSION"
    cf_inv_audit, _ = make_server(ents_105_inv)
    r_inv_audit, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_inv_audit, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, strict_server_order=False,
    )
    assert r_inv_audit["overall_pass"] is True and r_inv_audit["server_order_audit"]["inversion_count"] == 5

    # === 4. Honest N=0 Dual-Track Tests ===
    cf_empty, _ = make_server([])
    r_empty, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_empty, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res,
    )
    assert r_empty["overall_pass"] is True and r_empty["first_window_candidate_visible_utc"] is None
    assert r_empty["track1_strict_clean"]["track_enrollment_outcome"] == "COMPLETE_ENUMERATION_ZERO_ENROLLED"
    assert r_empty["track2_ledger56_desc"]["track_enrollment_outcome"] == "COMPLETE_ENUMERATION_ZERO_ENROLLED"

    e_vir = mk_raw_entry("9VR1", "2026-01-01T00:00:00Z", [("1", "K" * 20, ["A"])], [("2", "GGGGAAAACCCC", ["B"])], tax_id=2697049)
    e_exp = mk_raw_entry("9EX1", "2026-01-02T00:00:00Z", [("1", "L" * 20, ["A"])], [("2", "CCCCAAAAGGGG", ["B"])], aliases=["7SHD"])
    cf_all0, _ = make_server([e_vir, e_exp])
    r_all0, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_all0, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res,
    )
    assert r_all0["overall_pass"] is True and r_all0["track1_strict_clean"]["enrolled_count"] == 0 and r_all0["track2_ledger56_desc"]["enrolled_count"] == 0

    # === 5. Persist Clean 105-Entry Synthetic Bundle + Full Semantic Replay + 14 Tampering Attacks (ALL 5 §220.3 Semantic Mutations!) ===
    r_105_det = copy.deepcopy(r_105)
    r_105_det["first_full_window_attempt_utc"] = "SYNTHETIC_MOCK_NOT_LIVE"
    r_105_det["first_full_window_request_utc"] = "SYNTHETIC_MOCK_NOT_LIVE"
    r_105_det["first_window_candidate_visible_utc"] = "SYNTHETIC_MOCK_NOT_LIVE"
    frozen_inputs_105 = {
        "enriched56_records": synth_enriched56,
        "enriched56_sha256": synth_e56_sha,
        "has_unbounded_out_of_scope_gaps": True,
        "taxonomy_viral_lookup": {"562": False, "9606": False, "2697049": True},
        "page_size": 100,
        "graphql_batch_size": 25,
        "n_cap": 12,
    }
    inputs_sha_105 = hashlib.sha256(json.dumps(frozen_inputs_105, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    bundle_105 = {
        "schema": "phase5_card5_gate1_v6_full_synth_105_replay_bundle",
        "frozen_inputs": frozen_inputs_105,
        "raw_exchange_records": ex_105,
        "output_artifact": r_105_det,
    }
    if out_full_synth_bundle_path is not None:
        bundle_disk_sha = write_json_atomic_verified(out_full_synth_bundle_path, bundle_105)
        bundle_disk_bytes = out_full_synth_bundle_path.read_bytes()
    else:
        td = Path(tempfile.mkdtemp(prefix="g1v5_b105_"))
        tf = td / "bundle.json"
        try:
            bundle_disk_sha = write_json_atomic_verified(tf, bundle_105)
            bundle_disk_bytes = tf.read_bytes()
        finally:
            if tf.exists():
                tf.unlink()
            td.rmdir()

    verified_canon_sha = independent_replay_verify_gate1_v6(
        bundle_disk_bytes,
        expected_bundle_sha256=bundle_disk_sha,
        expected_inputs_sha256=inputs_sha_105,
        expected_queries_sha256=FROZEN_QUERIES_MANIFEST_SHA256,
    )

    def _tamper(mut_fn: Callable[[Dict[str, Any]], None], *, update_bundle_sha: bool = True) -> str:
        b_copy = json.loads(bundle_disk_bytes.decode("utf-8"))
        mut_fn(b_copy)
        b_bytes = (json.dumps(b_copy, indent=2, sort_keys=True) + "\n").encode("utf-8")
        exp_bsha = hashlib.sha256(b_bytes).hexdigest() if update_bundle_sha else bundle_disk_sha
        try:
            independent_replay_verify_gate1_v6(
                b_bytes, expected_bundle_sha256=exp_bsha,
                expected_inputs_sha256=inputs_sha_105, expected_queries_sha256=FROZEN_QUERIES_MANIFEST_SHA256,
            )
            return "UNEXPECTED_PASS"
        except Gate1SafeError as e:
            return e.code

    def _swap_passes(b: Dict[str, Any]) -> None:
        ex = b["raw_exchange_records"]
        ex[0], ex[7] = ex[7], ex[0]
        ex[0]["global_seq_idx"], ex[7]["global_seq_idx"] = 0, 7

    def _cross_batch_misalign(b: Dict[str, Any]) -> None:
        ex = b["raw_exchange_records"]
        ex[2], ex[3] = ex[3], ex[2]
        ex[2]["global_seq_idx"], ex[3]["global_seq_idx"] = 2, 3

    def _simul_input_output(b: Dict[str, Any]) -> None:
        b["frozen_inputs"]["n_cap"] = 10
        b["output_artifact"]["track2_ledger56_desc"]["enrolled_count"] = 10

    def _swap_12_13(b: Dict[str, Any]) -> None:
        t2 = b["output_artifact"]["track2_ledger56_desc"]
        t2["enrolled_ids"][11], t2["overflow_ids"][0] = t2["overflow_ids"][0], t2["enrolled_ids"][11]

    tamper_tests = {
        "T01_external_bundle_sha_mismatch": _tamper(lambda b: b["output_artifact"].__setitem__("total_attempts", 99), update_bundle_sha=False),
        "T02_swap_pass1_and_pass2_stage_order": _tamper(_swap_passes),
        "T03_cross_batch_misalignment": _tamper(_cross_batch_misalign),
        "T04_simultaneous_input_and_output_edit": _tamper(_simul_input_output),
        "T05_tamper_revision_binding": _tamper(lambda b: b["output_artifact"]["pass2_audit"]["revision_bindings"]["9S00"].__setitem__(4, 9)),
        "T06_flip_direct_exposure_flag": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0]["raw_exposure_flags"].__setitem__("flag_direct_id_or_alias", True)),
        "T07_swap_rank12_rank13": _tamper(_swap_12_13),
        "T08_tamper_same_day_overflow": _tamper(lambda b: b["output_artifact"]["track2_ledger56_desc"].__setitem__("same_day_overflow_at_cutoff_day", 0)),
        "T09_corrupt_dedup_owner": _tamper(lambda b: b["output_artifact"]["track2_ledger56_desc"]["dedup_map"]["9S06"].__setitem__("duplicate_of", "9S01")),
        # ALL FIVE §220.3 semantic mutations with recomputed bundle SHA!
        "T10_semantic_overlap_to_1": _tamper(lambda b: b["output_artifact"].__setitem__("overlap_track1_and_track2_enrolled_count", 1)),
        "T11_semantic_track1_outcome_nonempty": _tamper(lambda b: b["output_artifact"]["track1_strict_clean"].__setitem__("track_enrollment_outcome", "COMPLETE_ENUMERATION_NONEMPTY_ENROLLED")),
        "T12_semantic_precap_dedup_999": _tamper(lambda b: b["output_artifact"]["track2_ledger56_desc"].__setitem__("pre_cap_qualified_dedup", 999)),
        "T13_semantic_row0_comp_sig_null": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0].__setitem__("composition_sig_sha256", None)),
        "T14_semantic_row0_final_disp_overflow": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0].__setitem__("track2_final_disposition", "OVERFLOW_EXCEEDS_N_CAP")),
        # ALL FIVE §222.3.3 single-field mutations (self-rehashed bundle SHA, pinned inputs/queries SHAs) + Pass 2 rev<init!
        "T15_semantic_row0_unbounded_gaps_false": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0]["raw_exposure_flags"].__setitem__("flag_out_of_scope_unbounded_gaps_present", False)),
        "T16_semantic_row0_alias_ambiguity_true": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0]["raw_exposure_flags"].__setitem__("flag_alias_window_ambiguity", True)),
        "T17_semantic_row0_cand_alias_resolved_false": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0]["raw_exposure_flags"].__setitem__("flag_candidate_alias_metadata_resolved", False)),
        "T18_semantic_row0_fake_unknown_id_reason": _tamper(lambda b: b["output_artifact"]["per_entry_audit"][0]["unknown_reasons_identity_56"].append("FAKE_REASON")),
        "T19_semantic_track2_ncap_11": _tamper(lambda b: b["output_artifact"]["track2_ledger56_desc"].__setitem__("n_cap", 11)),
    }
    def _tamper_p2_rev_before_init(b: Dict[str, Any]) -> None:
        # Mutate Pass 2 GQL exchange 0 raw bytes (and its hashes) so entry 0 has revision_date < initial_release_date
        for ex in b["raw_exchange_records"]:
            if ex["stage"] == "pass2_gql" and ex["stage_seq_idx"] == 0:
                p_obj = json.loads(base64.b64decode(ex["raw_response_b64"].encode("ascii")).decode("utf-8"))
                p_obj["data"]["entries"][0]["rcsb_accession_info"]["revision_date"] = "2020-01-01T00:00:00Z"
                nb = json.dumps(p_obj, separators=(",", ":")).encode("utf-8")
                ex["raw_response_b64"] = base64.b64encode(nb).decode("ascii")
                ex["raw_sha256"] = hashlib.sha256(nb).hexdigest()
                ex["canon_sha256"] = hashlib.sha256(json.dumps(p_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                # Also update matching request_log so replay reaches Pass 2 GQL date check!
                rl = b["output_artifact"]["request_logs"][ex["global_seq_idx"]]
                rl["raw_bytes_len"] = len(nb)
                rl["raw_sha256"] = ex["raw_sha256"]
                rl["canon_sha256"] = ex["canon_sha256"]
                b["output_artifact"]["total_response_bytes"] = sum(r["raw_bytes_len"] for r in b["output_artifact"]["request_logs"])
                break

    tamper_tests["T20_pass2_replay_rev_before_init"] = _tamper(_tamper_p2_rev_before_init)
    assert all(v != "UNEXPECTED_PASS" for v in tamper_tests.values()), tamper_tests

    # === 6. Per-Stage Accounting, §220.3 Timestamps, Streaming 50B Cumulative Cap & SIGALRM ===
    e1 = mk_raw_entry("9F01", "2026-01-01T00:00:00Z", [("1", p2_20, ["A"])], [("2", "GGGCUAGCUAGC", ["B"])])
    prev_sig = signal.getsignal(signal.SIGALRM)
    fail_acct_tests: Dict[str, Any] = {}

    def _check_fail(name: str, call_idx: int, spec: Dict[str, Any], exp_err: str, exp_att: int, exp_posts: int, exp_statuses: List[Optional[int]], *, budget: float = 300.0, clock_fn=time.monotonic, on_req=None, arm_sig: bool = True, exp_getresp: Optional[int] = None, max_tot_b: int = LOCKED_MAX_TOTAL_RESPONSE_BYTES) -> Dict[str, Any]:
        cf, st = make_server([e1], fail_on_call_idx=(call_idx, spec), on_req_hook=on_req)
        t0 = time.monotonic()
        rf, _ = execute_gate1_v6_pipeline(
            conn_factory=cf, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
            taxonomy_resolver=tax_res, total_budget_s=budget, clock_fn=clock_fn, arm_os_hard_watchdog=arm_sig,
            max_total_response_bytes=max_tot_b,
        )
        el_s = time.monotonic() - t0
        assert rf["overall_pass"] is False and rf["error_code"] == exp_err, f"{name}: got {rf['error_code']}"
        assert rf["window_process_state"] == "INCOMPLETE_QUERY_HALTED"
        assert rf["total_attempts"] == len(rf["request_logs"]) == exp_att
        assert rf["total_posts_sent"] == sum(1 for r in rf["request_logs"] if r["post_sent"]) == st["req_normal_returns"] == exp_posts
        assert [r["http_status"] for r in rf["request_logs"]] == exp_statuses
        assert st["opened"] == st["closed"] == exp_att
        if exp_getresp is not None:
            assert st["getresponse_calls"] == exp_getresp
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0) and signal.getsignal(signal.SIGALRM) == prev_sig
        if arm_sig and budget < 1.0:
            assert 0.05 <= el_s < 1.0
        fail_acct_tests[name] = {"error_code": rf["error_code"], "attempts": rf["total_attempts"], "posts_sent": rf["total_posts_sent"], "http_statuses": [r["http_status"] for r in rf["request_logs"]], "total_response_bytes": rf["total_response_bytes"]}
        return rf

    _check_fail("F1_p1_gql_truncated_preserves_200", 1, {"status": 200, "chunks": [b'{"data":'], "headers": {"Content-Type": "application/json", "Content-Length": "999"}}, "ERR_TRUNCATED_OR_LENGTH_MISMATCH", 2, 2, [200, 200])
    _check_fail("F2_p1_gql_read_oserror_preserves_200", 1, {"status": 200, "chunks": [b'{"data":'], "raise_on_read": (0, OSError("reset"))}, "ERR_TRANSPORT_IO_FAILED", 2, 2, [200, 200])
    _check_fail("F3_p2_search_read_timeout_preserves_200", 2, {"status": 200, "chunks": [b'{}'], "raise_on_read": (0, TimeoutError("read timeout"))}, "ERR_REQUEST_TIMEOUT", 3, 3, [200, 200, 200])
    _check_fail("F4_p1_gql_5s_sigalrm_preserves_200", 1, {"status": 200, "chunks": [b'{}'], "sleep_on_read": 5.0}, "ERR_WALLCLOCK_HARD_ABORT", 2, 2, [200, 200], budget=0.15)
    clk_t = [0.0]
    _check_fail("F5_post_request_pre_getresponse_timeout", 1, {"status": 200, "chunks": [b'{}']}, "ERR_WALLCLOCK_BUDGET_EXCEEDED", 2, 2, [200, None], clock_fn=lambda: clk_t[0], on_req=lambda i: clk_t.__setitem__(0, 305.0) if i == 1 else None, arm_sig=False, exp_getresp=1)
    # §220.3: proxy refused (0 POST) -> first_full_window_request_utc MUST BE None!
    rf_ref = _check_fail("F6_proxy_refused_zero_posts_null_req_utc", 0, {"raise_on_request": ConnectionRefusedError("down")}, "ERR_PROXY_UNAVAILABLE", 1, 0, [None], exp_getresp=0)
    assert rf_ref["first_full_window_request_utc"] is None and rf_ref["first_full_window_attempt_utc"] is not None and rf_ref["request_delivery_status"] == "PROXY_REFUSED_NOT_SENT"
    # §220.3: first ID valid, second element null -> first_window_candidate_visible_utc MUST BE CAPTURED (non-null) before halt!
    b_vis = b'{"total_count":2,"result_set":["9AA1",null]}'
    rf_vis = _check_fail("F7_first_id_visible_before_null_elem_halt", 0, {"status": 200, "chunks": [b_vis], "headers": {"Content-Type": "application/json", "Content-Length": str(len(b_vis))}}, "ERR_SCHEMA_EXPECTED_OBJECT", 1, 1, [200])
    assert rf_vis["first_window_candidate_visible_utc"] is not None and rf_vis["first_full_window_request_utc"] is not None
    # §220.3: 50B cumulative cap with 36B + 36B (Content-Length present -> pre-rejected at 36B, ZERO extra bytes read!)
    b36 = b'{"total_count":0,"result_set":[]   }'  # exact 36 bytes!
    assert len(b36) == 36
    rf_cap_cl = _check_fail("F8_streaming_50b_cap_with_content_length", 1, {"status": 200, "chunks": [b36], "headers": {"Content-Type": "application/json", "Content-Length": "36"}}, "ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP", 2, 2, [200, 200], max_tot_b=150)
    assert rf_cap_cl["total_response_bytes"] <= 150
    # True 50B test using two exact 36B search responses (Pass 1 empty total=0 [36B] + Pass 2 [36B]):
    cf_50_cl, _ = make_server([], fail_on_call_idx=(0, {"status": 200, "chunks": [b36], "headers": {"Content-Type": "application/json", "Content-Length": "36"}}))
    # Custom 2-call server returning 36B twice (with and without Content-Length) under 50B cap!
    def _test_50b(with_cl: bool) -> Dict[str, Any]:
        call_n = [0]
        class _R50:
            def __init__(self) -> None:
                self.status = 200
                self._buf = b36
            def getheader(self, k: str, default: Any = None) -> Any:
                if k.lower() == "content-type":
                    return "application/json"
                if with_cl and k.lower() == "content-length":
                    return "36"
                return default
            def read(self, n: int) -> bytes:
                out = self._buf[:n]
                self._buf = self._buf[n:]
                return out
            def close(self) -> None:
                pass
        class _C50:
            def __init__(self, *a: Any, **kw: Any) -> None:
                call_n[0] += 1
            def set_tunnel(self, *a: Any, **kw: Any) -> None:
                pass
            def request(self, *a: Any, **kw: Any) -> None:
                pass
            def getresponse(self) -> _R50:
                return _R50()
            def close(self) -> None:
                pass
        rf50, _ = execute_gate1_v6_pipeline(
            conn_factory=_C50, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
            taxonomy_resolver=tax_res, max_total_response_bytes=50,
        )
        return rf50
    rf50_cl = _test_50b(True)
    rf50_nocl = _test_50b(False)
    assert rf50_cl["error_code"] == "ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP" and rf50_cl["total_response_bytes"] == 36
    assert rf50_nocl["error_code"] == "ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP" and rf50_nocl["total_response_bytes"] == 51  # 36 + 15 (14 rem + 1 probe byte), NEVER 72!

    # === §222.3.1 EXACT REQUEST-SENT TIMESTAMP (attempt=0, sent=0, visible=20; write-interrupt=0/None/None) ===
    clk_ts = [0]
    def _fake_utc() -> str:
        return f"2026-06-01T00:00:{clk_ts[0]:02d}Z"

    class _RespT20:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self._b = body
        def getheader(self, k: str, default: Any = None) -> Any:
            if k.lower() == "content-type":
                return "application/json"
            if k.lower() == "content-length":
                return str(len(self._b))
            return default
        def read(self, n: int) -> bytes:
            out, self._b = self._b[:n], self._b[n:]
            return out
        def close(self) -> None:
            pass

    def _make_t0_t20_conn(mode: str):
        class _CT:
            def __init__(self, *a: Any, **kw: Any) -> None:
                pass
            def set_tunnel(self, *a: Any, **kw: Any) -> None:
                pass
            def request(self, *a: Any, **kw: Any) -> None:
                if mode == "write_interrupt":
                    raise OSError("broken pipe mid-write")
            def getresponse(self) -> _RespT20:
                clk_ts[0] = 20
                if mode == "timeout":
                    raise TimeoutError("slow headers")
                return _RespT20(b'{"total_count":2,"result_set":["9AA1",null]}')
            def close(self) -> None:
                pass
        return _CT

    clk_ts[0] = 0
    rf_t0_20, _ = execute_gate1_v6_pipeline(
        conn_factory=_make_t0_t20_conn("null_elem"), env=valid_env, enriched56_records=synth_enriched56,
        enriched56_sha256=synth_e56_sha, taxonomy_resolver=tax_res, wall_utc_fn=_fake_utc, arm_os_hard_watchdog=False,
    )
    assert (
        rf_t0_20["error_code"] == "ERR_SCHEMA_EXPECTED_OBJECT"
        and rf_t0_20["first_full_window_attempt_utc"] == "2026-06-01T00:00:00Z"
        and rf_t0_20["first_full_window_request_utc"] == "2026-06-01T00:00:00Z"
        and rf_t0_20["first_window_candidate_visible_utc"] == "2026-06-01T00:00:20Z"
    ), rf_t0_20

    clk_ts[0] = 0
    rf_t0_to, _ = execute_gate1_v6_pipeline(
        conn_factory=_make_t0_t20_conn("timeout"), env=valid_env, enriched56_records=synth_enriched56,
        enriched56_sha256=synth_e56_sha, taxonomy_resolver=tax_res, wall_utc_fn=_fake_utc, arm_os_hard_watchdog=False,
    )
    assert (
        rf_t0_to["error_code"] == "ERR_REQUEST_TIMEOUT"
        and rf_t0_to["first_full_window_attempt_utc"] == "2026-06-01T00:00:00Z"
        and rf_t0_to["first_full_window_request_utc"] == "2026-06-01T00:00:00Z"
        and rf_t0_to["first_window_candidate_visible_utc"] is None
    ), rf_t0_to

    clk_ts[0] = 0
    rf_t0_wi, _ = execute_gate1_v6_pipeline(
        conn_factory=_make_t0_t20_conn("write_interrupt"), env=valid_env, enriched56_records=synth_enriched56,
        enriched56_sha256=synth_e56_sha, taxonomy_resolver=tax_res, wall_utc_fn=_fake_utc, arm_os_hard_watchdog=False,
    )
    assert (
        rf_t0_wi["first_full_window_attempt_utc"] == "2026-06-01T00:00:00Z"
        and rf_t0_wi["first_full_window_request_utc"] is None
        and rf_t0_wi["request_delivery_status"] == "WRITE_INTERRUPTED_DELIVERY_UNKNOWN"
    ), rf_t0_wi

    # === §222.3.2a: 5 B returned at t=2 past 1s deadline MUST record raw_bytes_len=5 & total_response_bytes=5! ===
    mclk = [0.0]
    class _R5bLate:
        def __init__(self) -> None:
            self.status = 200
        def getheader(self, k: str, default: Any = None) -> Any:
            return "application/json" if k.lower() == "content-type" else default
        def read(self, n: int) -> bytes:
            mclk[0] = 2.0
            return b"12345"
        def close(self) -> None:
            pass
    class _C5bLate:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass
        def set_tunnel(self, *a: Any, **kw: Any) -> None:
            pass
        def request(self, *a: Any, **kw: Any) -> None:
            pass
        def getresponse(self) -> _R5bLate:
            return _R5bLate()
        def close(self) -> None:
            pass
    rf_5b_late, _ = execute_gate1_v6_pipeline(
        conn_factory=_C5bLate, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, total_budget_s=1.0, clock_fn=lambda: mclk[0], arm_os_hard_watchdog=False,
    )
    assert (
        rf_5b_late["error_code"] == "ERR_WALLCLOCK_BUDGET_EXCEEDED"
        and rf_5b_late["request_logs"][0]["http_status"] == 200
        and rf_5b_late["request_logs"][0]["raw_bytes_len"] == 5
        and rf_5b_late["total_response_bytes"] == 5
    ), rf_5b_late

    # === §222.3.2b: Short final page (total=2, page_size=5, returned=1) MUST set pass_ok=False & error_code=ERR_TRUNCATED_OR_MISSING_PAGE! ===
    b_short = b'{"total_count":2,"result_set":["9AA1"]}'
    cf_short, _ = make_server([e1], fail_on_call_idx=(0, {"status": 200, "chunks": [b_short], "headers": {"Content-Type": "application/json", "Content-Length": str(len(b_short))}}))
    rf_short, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_short, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, page_size=5, arm_os_hard_watchdog=False,
    )
    assert (
        rf_short["error_code"] == "ERR_TRUNCATED_OR_MISSING_PAGE"
        and rf_short["request_logs"][0]["response_parsed_ok"] is True
        and rf_short["request_logs"][0]["pass_ok"] is False
        and rf_short["request_logs"][0]["error_code"] == "ERR_TRUNCATED_OR_MISSING_PAGE"
    ), rf_short

    # === §222.3.2c: Huge integer score=10**400 & resolution_combined=[10**400] -> structured ERR_SCHEMA_EXPECTED_NUMBER (no OverflowError)! ===
    b_huge_sc = ('{"total_count":1,"result_set":[{"identifier":"9AA1","score":' + ("1" + "0" * 400) + '}]}').encode("ascii")
    cf_hsc, _ = make_server([e1], fail_on_call_idx=(0, {"status": 200, "chunks": [b_huge_sc], "headers": {"Content-Type": "application/json", "Content-Length": str(len(b_huge_sc))}}))
    rf_hsc, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_hsc, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, arm_os_hard_watchdog=False,
    )
    assert rf_hsc["overall_pass"] is False and rf_hsc["error_code"] == "ERR_SCHEMA_EXPECTED_NUMBER", rf_hsc

    hnum_err = ""
    try:
        validate_strict_schema(10**400, {"type": "number"})
    except Gate1SafeError as e:
        hnum_err = e.code
    assert hnum_err == "ERR_SCHEMA_EXPECTED_NUMBER", hnum_err

    # === §222.3.2d: Pass 2 GQL rev_dt < init_dt halts cleanly with ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE & pass_ok=False! ===
    b_p2_bad = json.dumps({"data": {"entries": [{
        "rcsb_id": "9F01",
        "pdbx_database_status": {"status_code": "REL"},
        "rcsb_accession_info": {"initial_release_date": "2026-01-01T00:00:00Z", "revision_date": "2025-12-31T00:00:00Z", "major_revision": 1, "minor_revision": 0},
    }]}}).encode("utf-8")
    cf_p2d, _ = make_server([e1], fail_on_call_idx=(3, {"status": 200, "chunks": [b_p2_bad], "headers": {"Content-Type": "application/json", "Content-Length": str(len(b_p2_bad))}}))
    rf_p2d, _ = execute_gate1_v6_pipeline(
        conn_factory=cf_p2d, env=valid_env, enriched56_records=synth_enriched56, enriched56_sha256=synth_e56_sha,
        taxonomy_resolver=tax_res, arm_os_hard_watchdog=False,
    )
    assert (
        rf_p2d["overall_pass"] is False
        and rf_p2d["error_code"] == "ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE"
        and rf_p2d["request_logs"][3]["pass_ok"] is False
    ), rf_p2d

    # === 7. Official NCBI nodes.dmp + Enriched-56 v3 Semantic Loader Guards (§220.3) + Atomic os.link() ===
    tmp_d = Path(tempfile.mkdtemp(prefix="g1v5_atom_"))
    e56_loader_guards: Dict[str, str] = {}
    try:
        for g_name, bad_obj in [
            ("failed_receipt", {"schema": "phase5_card5_exposed56_enrichment_result_v4", "overall_pass": False, "receipt_validity": "FAILED_ENRICHMENT_NOT_A_VALID_LEDGER", "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256, "sorted_56_ids_sha256": LOCKED_SORTED_56_IDS_SHA256, "enriched_entries": []}),
            ("count_55", {"schema": "phase5_card5_exposed56_enrichment_result_v4", "overall_pass": True, "receipt_validity": "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY", "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256, "sorted_56_ids_sha256": LOCKED_SORTED_56_IDS_SHA256, "enriched_entries": synth_enriched56[:-1]}),
            ("proven_ba1_null_sig", {"schema": "phase5_card5_exposed56_enrichment_result_v4", "overall_pass": True, "receipt_validity": "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY", "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256, "sorted_56_ids_sha256": LOCKED_SORTED_56_IDS_SHA256, "enriched_entries": [{**synth_enriched56[0], "ba1_composition_sig_sha256": None}] + synth_enriched56[1:]}),
            ("complete_set_empty", {"schema": "phase5_card5_exposed56_enrichment_result_v4", "overall_pass": True, "receipt_validity": "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY", "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256, "sorted_56_ids_sha256": LOCKED_SORTED_56_IDS_SHA256, "enriched_entries": [{**synth_enriched56[0], "necessary_incompatibility_profile": {**synth_enriched56[0]["necessary_incompatibility_profile"], "complete_entry_canonical_entity_set": []}}] + synth_enriched56[1:]}),
            ("conflict_inconsistent", {"schema": "phase5_card5_exposed56_enrichment_result_v4", "overall_pass": True, "receipt_validity": "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY", "base_exposure_ledger_sha256": PINNED_BASE_LEDGER_SHA256, "sorted_56_ids_sha256": LOCKED_SORTED_56_IDS_SHA256, "enriched_entries": [{**synth_enriched56[1], "necessary_incompatibility_profile": {**synth_enriched56[1]["necessary_incompatibility_profile"], "ba1_conflict_reasons": ["X"]}}] + [synth_enriched56[0]] + synth_enriched56[2:]}),
        ]:
            bf = tmp_d / f"bad_{g_name}.json"
            bb = json.dumps(bad_obj).encode("utf-8")
            bf.write_bytes(bb)
            try:
                load_pinned_enriched56_supplement(bf, hashlib.sha256(bb).hexdigest())
                raise AssertionError(f"Expected reject {g_name}")
            except Gate1SafeError as e:
                e56_loader_guards[g_name] = e.code

        dmp_f = tmp_d / "nodes.dmp"
        dmp_txt = "1\t|\t1\t|\tno rank\t|\n131567\t|\t1\t|\tno rank\t|\n2759\t|\t131567\t|\tsuperkingdom\t|\n9606\t|\t2759\t|\tspecies\t|\n10239\t|\t1\t|\tsuperkingdom\t|\n2697049\t|\t10239\t|\tspecies\t|\n28384\t|\t1\t|\tno rank\t|\n32630\t|\t28384\t|\tspecies\t|\n"
        dmp_f.write_text(dmp_txt, encoding="utf-8")
        dmp_sha = hashlib.sha256(dmp_f.read_bytes()).hexdigest()
        res_dmp = load_ncbi_nodes_dmp_viral_resolver(dmp_f, dmp_sha)
        assert res_dmp(9606) is False and res_dmp(2697049) is True and res_dmp(32630) is None and res_dmp(99999999) is None

        p_ok = tmp_d / "ok.json"
        s_ok = write_json_atomic_verified(p_ok, {"k": 1}, write_fn=lambda fd, b: os.write(fd, b[:3]))
        assert hashlib.sha256(p_ok.read_bytes()).hexdigest() == s_ok
        p_race = tmp_d / "race.json"
        def _race(src: str, dst: str) -> None:
            Path(dst).write_bytes(b"first")
            os.link(src, dst)
        r_ec = ""
        try:
            write_json_atomic_verified(p_race, {"k": 2}, link_fn=_race)
        except Gate1SafeError as e:
            r_ec = e.code
        assert r_ec == "ERR_OUTPUT_PATH_ALREADY_EXISTS" and p_race.read_bytes() == b"first"
        p_cor = tmp_d / "cor.json"
        c_ec = ""
        try:
            write_json_atomic_verified(p_cor, {"k": 3}, post_link_read_fn=lambda p: b"corrupt")
        except Gate1SafeError as e:
            c_ec = e.code
        assert c_ec == "ERR_ATOMIC_FINAL_VERIFY_MISMATCH" and not p_cor.exists()
    finally:
        for f in tmp_d.iterdir():
            f.unlink()
        tmp_d.rmdir()

    return {
        "schema": "phase5_card5_gate1_cohort_mock_audit_v6",
        "runtime": {"uid": uid, "gid": gid, "python": sys.version.split()[0], "network_hard_blocked": net_blocked},
        "frozen_queries_manifest_sha256": FROZEN_QUERIES_MANIFEST_SHA256,
        "request_budget_formula_tests": {
            "n0": 2, "n100": 12, "n1999": 200, "n2000": 202,
            "n2000_hard_whole_batch_stop_err": res_2000["error_code"],
            "n_10pow400_no_overflow_err": res_huge["error_code"],
        },
        "codex1_220_3_streaming_and_timestamp_tests": {
            "proxy_refused_req_utc_is_none": rf_ref["first_full_window_request_utc"] is None,
            "proxy_refused_delivery_status": rf_ref["request_delivery_status"],
            "first_id_visible_preserved_on_null_elem_halt": rf_vis["first_window_candidate_visible_utc"] is not None,
            "cap_50b_with_cl_bytes_read": rf50_cl["total_response_bytes"],
            "cap_50b_without_cl_bytes_read": rf50_nocl["total_response_bytes"],
            "n2000_parsed_ok_vs_pass_ok": [res_2000["request_logs"][0]["response_parsed_ok"], res_2000["request_logs"][0]["pass_ok"]],
        },
        "clean_105_dual_track_positive_test": {
            "server_order_inversions": r_105["server_order_audit"]["inversion_count"],
            "track1_outcome": r_105["track1_strict_clean"]["track_enrollment_outcome"],
            "track1_enrolled": r_105["track1_strict_clean"]["enrolled_count"],
            "track2_outcome": r_105["track2_ledger56_desc"]["track_enrollment_outcome"],
            "track2_enrolled": r_105["track2_ledger56_desc"]["enrolled_count"],
            "track2_cutoff_day": r_105["track2_ledger56_desc"]["cutoff_boundary_day_utc"],
            "track2_same_day_overflow": r_105["track2_ledger56_desc"]["same_day_overflow_at_cutoff_day"],
            "overlap_enrolled": r_105["overlap_track1_and_track2_enrolled_count"],
            "bundle_disk_sha256": bundle_disk_sha,
            "frozen_inputs_sha256": inputs_sha_105,
            "verified_output_canon_sha256": verified_canon_sha,
        },
        "server_order_5_inversion_negative_test": {
            "strict_mode_err": r_inv_strict["error_code"],
            "audit_mode_inversions": r_inv_audit["server_order_audit"]["inversion_count"],
        },
        "honest_n0_dual_track_tests": {
            "empty_window_t1": r_empty["track1_strict_clean"]["track_enrollment_outcome"],
            "empty_window_t2": r_empty["track2_ledger56_desc"]["track_enrollment_outcome"],
            "empty_window_first_cand_visible": r_empty["first_window_candidate_visible_utc"],
            "all_isolated_t1": r_all0["track1_strict_clean"]["enrolled_count"],
            "all_isolated_t2": r_all0["track2_ledger56_desc"]["enrolled_count"],
        },
        "independent_replay_tamper_tests": tamper_tests,
        "codex1_222_3_regressions": {
            "t0_t20_null_elem_timestamps": [
                rf_t0_20["first_full_window_attempt_utc"],
                rf_t0_20["first_full_window_request_utc"],
                rf_t0_20["first_window_candidate_visible_utc"],
            ],
            "t0_t20_timeout_timestamps": [
                rf_t0_to["first_full_window_attempt_utc"],
                rf_t0_to["first_full_window_request_utc"],
                rf_t0_to["first_window_candidate_visible_utc"],
            ],
            "write_interrupt_timestamps_and_status": [
                rf_t0_wi["first_full_window_attempt_utc"],
                rf_t0_wi["first_full_window_request_utc"],
                rf_t0_wi["request_delivery_status"],
            ],
            "late_5b_read_past_deadline": {
                "error_code": rf_5b_late["error_code"],
                "http_status": rf_5b_late["request_logs"][0]["http_status"],
                "raw_bytes_len": rf_5b_late["request_logs"][0]["raw_bytes_len"],
                "total_response_bytes": rf_5b_late["total_response_bytes"],
            },
            "short_final_page_audit": {
                "error_code": rf_short["error_code"],
                "response_parsed_ok": rf_short["request_logs"][0]["response_parsed_ok"],
                "pass_ok": rf_short["request_logs"][0]["pass_ok"],
                "row_error_code": rf_short["request_logs"][0]["error_code"],
            },
            "huge_int_score_10pow400_err": rf_hsc["error_code"],
            "huge_int_schema_number_10pow400_err": hnum_err,
            "pass2_gql_rev_before_init_err": rf_p2d["error_code"],
            "pass2_gql_rev_before_init_pass_ok": rf_p2d["request_logs"][3]["pass_ok"],
        },
        "per_stage_status_and_sigalrm_tests": fail_acct_tests,
        "ncbi_nodes_dmp_and_os_link_tests": {"dmp_verified": True, "enriched56_loader_guards": e56_loader_guards, "os_link_eexist": r_ec, "post_link_revoked": c_ec},
        "ALL_TESTS_PASS": True,
    }


def run_live_gate1_full_window(
    *,
    expected_script_sha256: str,
    enriched56_json: Path,
    expected_enriched56_sha256: str,
    taxonomy_nodes_dmp: Path,
    expected_taxonomy_sha256: str,
    out_path: Path,
) -> Tuple[str, bool, str]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise Gate1SafeError("ERR_MUST_RUN_AS_NOBODY")
    actual_self_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    if actual_self_sha != expected_script_sha256.lower():
        raise Gate1SafeError("ERR_SCRIPT_SELF_SHA_MISMATCH")
    if out_path.exists() or out_path.is_symlink():
        raise Gate1SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    if not out_path.parent.is_dir() or any(out_path.parent.iterdir()):
        raise Gate1SafeError("ERR_LIVE_OUTPUT_DIR_NOT_EMPTY_OR_MISSING")

    env_map = dict(os.environ)
    validate_proxy_environment(env_map)
    e56_recs = load_pinned_enriched56_supplement(enriched56_json, expected_enriched56_sha256)
    tax_res = load_ncbi_nodes_dmp_viral_resolver(taxonomy_nodes_dmp, expected_taxonomy_sha256)

    report, _ = execute_gate1_v6_pipeline(
        conn_factory=http.client.HTTPSConnection,
        env=env_map,
        enriched56_records=e56_recs,
        enriched56_sha256=expected_enriched56_sha256.lower(),
        taxonomy_resolver=tax_res,
        has_unbounded_out_of_scope_gaps=True,
        strict_server_order=False,
        retain_raw_bytes_for_synth_replay=False,
        total_budget_s=LOCKED_TOTAL_BUDGET_S,
        arm_os_hard_watchdog=True,
    )
    report["live_execution_metadata"] = {
        "uid": uid, "gid": gid, "python": sys.version.split()[0],
        "script_sha256": actual_self_sha,
        "taxonomy_nodes_dmp_sha256": expected_taxonomy_sha256.lower(),
        "proxy_host": LOCKED_PROXY_HOST, "proxy_port": LOCKED_PROXY_PORT,
        "tls_ca_certs_loaded": len(build_strict_tls_context().get_ca_certs()),
    }
    sha = write_json_atomic_verified(out_path, report)
    return sha, bool(report["overall_pass"]), str(report["error_code"])


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GATE1_V6_ERROR:ERR_INVALID_CLI_ARGS", file=sys.stderr)
        sys.exit(2)


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("GATE1_V6_ERROR:ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY", file=sys.stderr)
        sys.exit(2)
    parser = _SafeArgumentParser(add_help=False)
    parser.add_argument("--mock_self_test", action="store_true")
    parser.add_argument("--verify_bundle_json", type=str, default=None)
    parser.add_argument("--expected_bundle_sha256", type=str, default=None)
    parser.add_argument("--expected_inputs_sha256", type=str, default=None)
    parser.add_argument("--expected_queries_sha256", type=str, default=None)
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--out_full_synth_bundle_json", type=str, default=None)
    parser.add_argument("--run_gate1_real", action="store_true")
    parser.add_argument("--confirm_gate1_real_clash_only", action="store_true")
    parser.add_argument("--expected_script_sha256", type=str, default=None)
    parser.add_argument("--enriched56_json", type=str, default=None)
    parser.add_argument("--expected_enriched56_sha256", type=str, default=None)
    parser.add_argument("--taxonomy_nodes_dmp", type=str, default=None)
    parser.add_argument("--expected_taxonomy_sha256", type=str, default=None)
    args = parser.parse_args()

    try:
        modes = sum(bool(x) for x in (args.mock_self_test, args.verify_bundle_json, args.run_gate1_real))
        if modes != 1:
            raise Gate1SafeError("ERR_EXACTLY_ONE_MODE_REQUIRED")

        if args.verify_bundle_json:
            _block_network_for_offline_mode()
            if not (args.expected_bundle_sha256 and args.expected_inputs_sha256 and args.expected_queries_sha256):
                raise Gate1SafeError("ERR_EXTERNAL_VERIFY_SHAS_REQUIRED")
            b_bytes = Path(args.verify_bundle_json).read_bytes()
            csha = independent_replay_verify_gate1_v6(
                b_bytes,
                expected_bundle_sha256=args.expected_bundle_sha256,
                expected_inputs_sha256=args.expected_inputs_sha256,
                expected_queries_sha256=args.expected_queries_sha256,
            )
            print(f"GATE1_V6_REPLAY_OK canon_sha256={csha}")
            return

        if args.mock_self_test:
            if not args.out_json:
                raise Gate1SafeError("ERR_OUT_JSON_REQUIRED")
            b_out = Path(args.out_full_synth_bundle_json) if args.out_full_synth_bundle_json else None
            res = run_mock_self_test(out_full_synth_bundle_path=b_out)
            sha = write_json_atomic_verified(Path(args.out_json), res)
            print(f"GATE1_V6_MOCK_OK sha256={sha}")
            return

        if args.run_gate1_real:
            if not (
                args.confirm_gate1_real_clash_only and args.expected_script_sha256
                and args.enriched56_json and args.expected_enriched56_sha256
                and args.taxonomy_nodes_dmp and args.expected_taxonomy_sha256 and args.out_json
            ):
                raise Gate1SafeError("ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED")
            sha, ok, ec = run_live_gate1_full_window(
                expected_script_sha256=args.expected_script_sha256,
                enriched56_json=Path(args.enriched56_json),
                expected_enriched56_sha256=args.expected_enriched56_sha256,
                taxonomy_nodes_dmp=Path(args.taxonomy_nodes_dmp),
                expected_taxonomy_sha256=args.expected_taxonomy_sha256,
                out_path=Path(args.out_json),
            )
            if ok:
                print(f"GATE1_V6_LIVE_OK sha256={sha}")
                return
            print(f"GATE1_V6_LIVE_FAILED code={ec} sha256={sha}", file=sys.stderr)
            sys.exit(1)
    except Gate1SafeError as e:
        print(f"GATE1_V6_ERROR:{e.code}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
