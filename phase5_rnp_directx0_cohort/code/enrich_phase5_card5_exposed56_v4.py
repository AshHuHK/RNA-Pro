#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 1 — 56 Known-Exposed Public PDB IDs RCSB Metadata Enrichment v4 (Codex #1 §222.2 exact supply-feasibility closure).

Supersedes v2 (5ac8ada0, retained untouched) by closing ALL three remaining Codex #1 §220.2
engineering items while preserving 100% of v2's verified fixes and Errata v1.5 (96076990):

1. Lower Bound on Distinct Entities Under Partial Missing Subtypes (§220.2.1):
   - Computes `min_distinct_entities_needed = known_pos_cats + int(c_tot is int and sum(known_subtypes) < c_tot)`
     WITHOUT requiring all 4 subtype counts to be non-null!
   - Catches ALL 216/216 contradictory partial-null combinations in the exhaustive grid
     `E=1..3, T=1..4, subtypes in {0,1,2,None}, missing>=1, known_sum<T, known_pos_cats==E`
     (including `(ent=2, tot=3, P=1, R=1, DNA=0, hyb=None)`!), while retaining the all-4-known
     `other` entity feasibility check.
2. Complete Entry Entity Upper Bounds & Residual-Instance Assignability (§220.2.2):
   - When `pe_enumeration_complete` is True, enforces:
     (a) `c_ent <= max_assignable_entities`, where each category with count `0` contributes `0`
         entities and each category with integer count `c_k > 0` contributes at most
         `min(avail_k, c_k)` entities (catching `1P+1R` entry with BA1 `(ent=2,tot=2,P=0,R=2,0,0)`!);
     (b) when `sum(known_subtypes) < c_tot`, at least one entry entity must exist in the
         uncounted/null/other categories (`avail_residual_entities >= 1`)!
   - Any BA1/container conflict blocks `PROVEN_BA1`, `(N1)`, and `(N2)` while preserving
     independent complete conflict-free `(N3)`.
3. Honest Write-Interrupt Access State, Full 4-Layer JSON Inventory & Strict Candidate Aliases (§220.2.3):
   - Separates `NO_CONNECTION_ATTEMPTED_NOT_ACCESSED` (0 attempts), `NO_REQUEST_SENT_PROXY_REFUSED`
     (failed before tunnel/request write), and `REQUEST_WRITE_INTERRUPTED_ACCESS_UNKNOWN`
     (interrupted inside `conn.request()` with `posts_sent=0`, NEVER claiming not sent!).
   - Includes all 4 evidence layers (`still_absent_or_out_of_scope_evidence`) inside output JSON.
   - `evaluate_dual_track_exposure_strict` explicitly requires `"aliases" in cand` as `list`
     (never silently defaults missing `aliases` to `[]`).

Python 3.11.14 stdlib ONLY. Zero live network call in `--mock_self_test`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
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
# PINNED CONSTANTS & FROZEN 56-ID MINIMAL QUERY (IDENTICAL PAYLOAD TO v2!)
# =============================================================================
CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
PINNED_LEDGER_PATH = CARD5_DIR / "gate1_public_exposure_ledger_v1_nobody.json"
PINNED_LEDGER_SHA256 = "097b3dce1144168b55a51f60a5acdef963f1268d1b64f6889b47bdfdfbba2f0a"
EXPECTED_EXPOSED_COUNT = 56
LOCKED_BATCH_SIZES: Tuple[int, int, int] = (25, 25, 6)
LOCKED_MAX_REQUESTS = 3
LOCKED_SORTED_56_IDS_SHA256 = "c59244ff38ed24e27f930256e490030765281d01ef47eed57dba07bb02b6acee"

# Exact frozen request SHAs (unchanged minimal EnrichExposed56V2 query verified in §220!)
LOCKED_BATCH_REQUEST_SHAS: Tuple[str, str, str] = (
    "957a926009f57d358d984782ca71ff538c322442dfa72309354e90d9b41e62e4",
    "96964b160ff0664cfca33bd37b2791204ccd3b8ef278e65b73b92150719b516f",
    "f09af6d534240201caadcb3b3651e484bade34275333b73a9710a59c5cd5b871",
)

LOCKED_PROXY_HOST = "127.0.0.1"
LOCKED_PROXY_PORT = 7890
LOCKED_PROXY_URL = "http://127.0.0.1:7890"
LOCKED_USER_AGENT = "python-http-client/3.11"
GRAPHQL_HOST = "data.rcsb.org"
GRAPHQL_PATH = "/graphql"
ALLOWED_TARGETS: Set[Tuple[str, str, str]] = {("POST", GRAPHQL_HOST, GRAPHQL_PATH)}

LOCKED_SOCKET_TIMEOUT_S = 15.0
LOCKED_TOTAL_BUDGET_S = 90.0
LOCKED_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
LOCKED_STREAM_CHUNK_BYTES = 8192

_RE_PDB_ID = re.compile(r"^[0-9][0-9A-Za-z]{3}$")
_RE_ALL_ASCII_WS = re.compile(r"[\x09\x0a\x0b\x0c\x0d\x20]+")
_RE_ANY_WS = re.compile(r"\s")

KNOWN_OTHER_POLYMER_TYPES: Set[str] = {
    "polypeptide(D)",
    "cyclic-pseudo-peptide",
    "peptide nucleic acid",
    "other",
    "polysaccharide(D)",
    "polysaccharide(L)",
}

FORBIDDEN_KEYS: Set[str] = {
    "coordinates", "coords", "transform_matrix", "symmetry_matrices",
    "pdbx_struct_oper_list", "pdbx_struct_assembly_gen", "matrix", "vector",
    "title", "abstract", "rcsb_primary_citation", "emdb_map", "density",
    "contacts", "interfaces", "__schema", "__type",
}

FROZEN_EXPOSED56_GRAPHQL_QUERY = """
query EnrichExposed56V2($ids: [String!]!) {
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
      }
      entity_poly {
        type
        pdbx_seq_one_letter_code_can
      }
    }
  }
}
""".strip()

FROZEN_QUERY_SHA256 = hashlib.sha256(FROZEN_EXPOSED56_GRAPHQL_QUERY.encode("utf-8")).hexdigest()


class EnrichSafeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
        self.post_sent = False
        self.write_started = False
        self.http_status: Optional[int] = None


def _block_network_for_mock_mode() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_ENRICH56_V4_MOCK_MODE")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_ENRICH56_V4_MOCK_MODE")

    socket.socket = _BlockedSocket  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def normalize_pdb_id(raw_id: Any) -> str:
    if type(raw_id) is not str or not _RE_PDB_ID.fullmatch(raw_id):
        raise EnrichSafeError("ERR_INVALID_PDB_ID_FORMAT")
    return raw_id.upper()


def canonicalize_sequence_sha256(raw_can_seq: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    if type(raw_can_seq) is not str:
        return None, None
    cleaned = _RE_ALL_ASCII_WS.sub("", raw_can_seq).upper()
    if len(cleaned) == 0:
        return None, None
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest(), len(cleaned)


def _validate_clean_id_token(raw_tok: Any) -> Optional[str]:
    if type(raw_tok) is not str or len(raw_tok) == 0 or _RE_ANY_WS.search(raw_tok) is not None:
        return None
    return raw_tok


def build_batch_request_bytes(batch_ids: Sequence[str]) -> bytes:
    req_obj = {"query": FROZEN_EXPOSED56_GRAPHQL_QUERY, "variables": {"ids": list(batch_ids)}}
    return json.dumps(req_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_pinned_56_ids_and_batches(
    ledger_path: Path = PINNED_LEDGER_PATH,
    expected_ledger_sha256: str = PINNED_LEDGER_SHA256,
) -> Tuple[List[str], List[List[str]], str, List[Dict[str, Any]], Dict[str, Set[str]]]:
    if type(expected_ledger_sha256) is not str or expected_ledger_sha256.lower() != PINNED_LEDGER_SHA256:
        raise EnrichSafeError("ERR_LEDGER_SHA_DIFFERS_FROM_PINNED_097B3DCE")
    raw = ledger_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != PINNED_LEDGER_SHA256:
        raise EnrichSafeError("ERR_EXPOSURE_LEDGER_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    entries = obj.get("union_exposed_ids")
    if type(entries) is not list:
        raise EnrichSafeError("ERR_LEDGER_MISSING_UNION_IDS")

    ids: List[str] = []
    seen: Set[str] = set()
    base_aliases_by_id: Dict[str, Set[str]] = {}
    for row in entries:
        cid = normalize_pdb_id(row.get("canonical_pdb_id"))
        if cid in seen:
            raise EnrichSafeError("ERR_DUPLICATE_ID_IN_LEDGER")
        seen.add(cid)
        ids.append(cid)
        raw_als = row.get("public_obsolete_aliases", [])
        if type(raw_als) is not list:
            raise EnrichSafeError("ERR_INVALID_BASE_LEDGER_ALIASES_TYPE")
        al_set: Set[str] = set()
        for a in raw_als:
            na = normalize_pdb_id(a)
            if na != cid:
                al_set.add(na)
        base_aliases_by_id[cid] = al_set

    ids.sort()
    if len(ids) != EXPECTED_EXPOSED_COUNT:
        raise EnrichSafeError("ERR_UNEXPECTED_LEDGER_ID_COUNT")
    batches = [ids[0:25], ids[25:50], ids[50:56]]
    if tuple(len(b) for b in batches) != LOCKED_BATCH_SIZES:
        raise EnrichSafeError("ERR_INVALID_BATCH_PARTITION")
    ids_sha = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if ids_sha != LOCKED_SORTED_56_IDS_SHA256:
        raise EnrichSafeError("ERR_SORTED_56_IDS_SHA_MISMATCH")

    batch_manifests: List[Dict[str, Any]] = []
    for idx, b in enumerate(batches, start=1):
        rb = build_batch_request_bytes(b)
        rsha = hashlib.sha256(rb).hexdigest()
        if rsha != LOCKED_BATCH_REQUEST_SHAS[idx - 1]:
            raise EnrichSafeError("ERR_BATCH_REQUEST_SHA_MISMATCH")
        batch_manifests.append({
            "batch_index": idx, "count": len(b),
            "ids_sha256": hashlib.sha256(json.dumps(b, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "request_bytes_len": len(rb), "request_sha256": rsha,
        })
    return ids, batches, ids_sha, batch_manifests, base_aliases_by_id


# =============================================================================
# STRICT PROXY ENV, TLS, CLOSED JSON PARSER & RAW RESPONSE SCHEMA
# =============================================================================
def validate_proxy_environment(env: Dict[str, str]) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if env.get(var) != LOCKED_PROXY_URL:
            raise EnrichSafeError("ERR_PROXY_ENV_VIOLATION")
    for var in ("NO_PROXY", "no_proxy"):
        val = env.get(var, "")
        toks = {t.strip().lower() for t in val.split(",") if t.strip()}
        if not toks.issubset({"localhost", "127.0.0.1", "::1"}):
            raise EnrichSafeError("ERR_NO_PROXY_BYPASS_VIOLATION")


def build_strict_tls_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def _reject_dup_or_forbidden_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise EnrichSafeError("ERR_DUPLICATE_JSON_KEY")
        if k in FORBIDDEN_KEYS:
            raise EnrichSafeError("ERR_FORBIDDEN_KEY")
        d[k] = v
    return d


def parse_strict_json_bytes(raw: bytes) -> Any:
    if len(raw) > LOCKED_MAX_RESPONSE_BYTES:
        raise EnrichSafeError("ERR_RESPONSE_BYTES_EXCEED_CAP")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        raise EnrichSafeError("ERR_INVALID_UTF8") from e
    try:
        obj = json.loads(text, object_pairs_hook=_reject_dup_or_forbidden_keys)
    except json.JSONDecodeError as e:
        raise EnrichSafeError("ERR_NON_JSON") from e
    if isinstance(obj, dict) and "errors" in obj:
        raise EnrichSafeError("ERR_GRAPHQL_ERRORS_PRESENT")
    return obj


def _validate_closed_node(obj: Any, schema: Dict[str, Any]) -> None:
    if obj is None:
        if schema.get("nullable", False):
            return
        raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
    kind = schema["type"]
    if kind == "object":
        if type(obj) is not dict:
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
        req = set(schema.get("required", schema["properties"].keys()))
        allowed = set(schema["properties"].keys())
        got = set(obj.keys())
        if not got.issubset(allowed) or not req.issubset(got):
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
        for k, v in obj.items():
            _validate_closed_node(v, schema["properties"][k])
    elif kind == "array":
        if type(obj) is not list:
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
        for item in obj:
            _validate_closed_node(item, schema["items"])
    elif kind == "str":
        if type(obj) is not str:
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
        if schema.get("non_empty", False) and len(obj) == 0:
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
    elif kind == "int":
        if type(obj) is not int:
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
        if "min" in schema and obj < schema["min"]:
            raise EnrichSafeError("ERR_SCHEMA_VALIDATION_FAILED")
    else:
        raise EnrichSafeError("ERR_INTERNAL_SCHEMA")


RAW_EXPOSED56_RESPONSE_SCHEMA: Dict[str, Any] = {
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
                                "properties": {"status_code": {"type": "str", "nullable": True}},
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
                                    "initial_release_date": {"type": "str", "nullable": True},
                                    "revision_date": {"type": "str", "nullable": True},
                                    "major_revision": {"type": "int", "min": 0, "nullable": True},
                                    "minor_revision": {"type": "int", "min": 0, "nullable": True},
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
                                            "properties": {"entity_id": {"type": "str", "non_empty": True}},
                                        },
                                        "entity_poly": {
                                            "type": "object",
                                            "nullable": True,
                                            "properties": {
                                                "type": {"type": "str", "nullable": True},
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


# =============================================================================
# UNIFIED CLASH TRANSPORT (DISTINGUISHES PRE-CONNECT vs WRITE INTERRUPT! §220.2.3)
# =============================================================================
def _check_deadline(deadline: float, clock_fn: Callable[[], float]) -> float:
    rem = deadline - clock_fn()
    if rem <= 0.0:
        raise EnrichSafeError("ERR_WALLCLOCK_BUDGET_EXCEEDED")
    return rem


def _validate_response_headers(resp: Any) -> Optional[int]:
    getheader = getattr(resp, "getheader", None)
    if getheader is None:
        raise EnrichSafeError("ERR_PROTOCOL_MISSING_HEADERS")
    ct_raw = getheader("Content-Type")
    if not isinstance(ct_raw, str) or len(ct_raw.strip()) == 0:
        raise EnrichSafeError("ERR_UNEXPECTED_CONTENT_TYPE")
    parts = [p.strip().lower() for p in ct_raw.split(";") if p.strip()]
    if parts[0] != "application/json":
        raise EnrichSafeError("ERR_UNEXPECTED_CONTENT_TYPE")
    for param in parts[1:]:
        if param.startswith("charset="):
            cs = param.split("=", 1)[1].strip().strip('"')
            if cs not in ("utf-8", "utf8"):
                raise EnrichSafeError("ERR_UNEXPECTED_CHARSET")
    ce_raw = getheader("Content-Encoding")
    if ce_raw is not None and ce_raw.strip().lower() not in ("", "identity"):
        raise EnrichSafeError("ERR_UNEXPECTED_CONTENT_ENCODING")
    cl_raw = getheader("Content-Length")
    expected_len: Optional[int] = None
    if cl_raw is not None and cl_raw.strip() != "":
        cl_s = cl_raw.strip()
        if not cl_s.isdigit():
            raise EnrichSafeError("ERR_INVALID_CONTENT_LENGTH")
        expected_len = int(cl_s)
        if expected_len > LOCKED_MAX_RESPONSE_BYTES:
            raise EnrichSafeError("ERR_RESPONSE_BYTES_EXCEED_CAP")
    return expected_len


def _execute_single_clash_request(
    conn_factory: Callable[..., Any],
    method: str,
    host: str,
    path: str,
    req_bytes: bytes,
    deadline: float,
    clock_fn: Callable[[], float],
) -> Tuple[int, bytes, bool]:
    if (method, host, path) not in ALLOWED_TARGETS:
        raise EnrichSafeError("ERR_ENDPOINT_WHITELIST_VIOLATION")

    rem = _check_deadline(deadline, clock_fn)
    sock_timeout = min(LOCKED_SOCKET_TIMEOUT_S, rem)
    ctx = build_strict_tls_context()
    conn = None
    resp = None
    write_started = False
    post_sent = False
    observed_status: Optional[int] = None
    bytes_read_so_far = 0

    def _attach(err: EnrichSafeError) -> EnrichSafeError:
        err.post_sent = post_sent
        err.write_started = write_started
        err.bytes_read = bytes_read_so_far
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

        rem_pre_hdr = _check_deadline(deadline, clock_fn)
        raw_sock = getattr(conn, "sock", None)
        if raw_sock is not None and hasattr(raw_sock, "settimeout"):
            raw_sock.settimeout(min(LOCKED_SOCKET_TIMEOUT_S, rem_pre_hdr))

        resp = conn.getresponse()
        observed_status = int(resp.status)
        _check_deadline(deadline, clock_fn)

        if 300 <= observed_status < 400:
            raise _attach(EnrichSafeError("ERR_HTTP_REDIRECT_FORBIDDEN"))
        if observed_status != 200:
            raise _attach(EnrichSafeError("ERR_HTTP_NON_200"))

        expected_len = _validate_response_headers(resp)

        buf = bytearray()
        while True:
            rem_loop = _check_deadline(deadline, clock_fn)
            raw_sock = getattr(conn, "sock", None)
            if raw_sock is not None and hasattr(raw_sock, "settimeout"):
                raw_sock.settimeout(min(LOCKED_SOCKET_TIMEOUT_S, rem_loop))
            max_step = min(LOCKED_STREAM_CHUNK_BYTES, max(1, LOCKED_MAX_RESPONSE_BYTES - len(buf) + 1))
            chunk = resp.read(max_step)
            if chunk:
                if type(chunk) is not bytes:
                    raise _attach(EnrichSafeError("ERR_STREAM_READ_FAILED"))
                bytes_read_so_far += len(chunk)
            _check_deadline(deadline, clock_fn)
            if not chunk:
                break
            if len(buf) + len(chunk) > LOCKED_MAX_RESPONSE_BYTES:
                raise _attach(EnrichSafeError("ERR_RESPONSE_BYTES_EXCEED_CAP"))
            buf.extend(chunk)

        raw = bytes(buf)
        if expected_len is not None and len(raw) != expected_len:
            raise _attach(EnrichSafeError("ERR_TRUNCATED_OR_LENGTH_MISMATCH"))
        return observed_status, raw, post_sent
    except EnrichSafeError as e:
        raise _attach(e)
    except ConnectionRefusedError as e:
        # Proxy refused TCP connect before any HTTP request bytes could be written!
        write_started = False
        raise _attach(EnrichSafeError("ERR_PROXY_UNAVAILABLE")) from e
    except TimeoutError as e:
        raise _attach(EnrichSafeError("ERR_REQUEST_TIMEOUT")) from e
    except ssl.SSLError as e:
        raise _attach(EnrichSafeError("ERR_TLS_VERIFICATION_FAILED")) from e
    except http.client.HTTPException as e:
        raise _attach(EnrichSafeError("ERR_HTTP_PROTOCOL_ERROR")) from e
    except OSError as e:
        raise _attach(EnrichSafeError("ERR_TRANSPORT_IO_FAILED")) from e
    except Exception as e:
        raise _attach(EnrichSafeError("ERR_UNEXPECTED_INTERNAL")) from e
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
# STRICT CANONICAL SUMMARIZATION, FULL BA1 CONSISTENCY & CONTRAPOSITIVES (§220.2!)
# =============================================================================
def _normalize_poly_type_strict(raw_type: Optional[str]) -> Optional[str]:
    if type(raw_type) is not str:
        return None
    if raw_type == "polypeptide(L)":
        return "proteinChain"
    if raw_type == "polyribonucleotide":
        return "rnaSequence"
    if raw_type == "polydeoxyribonucleotide":
        return "dnaSequence"
    if raw_type == "polydeoxyribonucleotide/polyribonucleotide hybrid":
        return "naHybrid"
    if raw_type in KNOWN_OTHER_POLYMER_TYPES:
        return "knownOtherPolymer"
    return None


def _is_definite_ba1_supply_feasible(
    n_p: int,
    n_r: int,
    n_dna: int,
    n_hyb: int,
    n_o: int,
    c_ent: Optional[int],
    c_tot: Optional[int],
    c_p: Optional[int],
    c_r: Optional[int],
    c_dna: Optional[int],
    c_hyb: Optional[int],
) -> Tuple[bool, List[str]]:
    """Exact necessary-and-sufficient feasibility check for mutually exclusive bucket supplies (Codex #1 §222.2).

    Buckets {P, R, DNA, Hybrid, Other} are disjoint with entity counts (n_p, n_r, n_dna, n_hyb, n_o).
    - Known buckets K = {b in {P,R,DNA,Hybrid} : c_b is int}.
    - Unknown supply U = n_o + sum(n_b for b not in K).
    - If T is int: r = T - sum_{b in K} c_b >= 0; (r > 0 => U >= 1);
      E in [sum_{b in K} I(c_b>0) + I(r>0), sum_{b in K} min(n_b, c_b) + min(U, r)].
    - If T is None: residual r >= 0 is unconstrained (except U == 0 forces r == 0);
      never fabricates 0 for T; E in [sum_{b in K} I(c_b>0), sum_{b in K} min(n_b, c_b) + U].
    """
    reasons: List[str] = []
    buckets = (
        (n_p, c_p, "PROTEIN"),
        (n_r, c_r, "RNA"),
        (n_dna, c_dna, "DNA"),
        (n_hyb, c_hyb, "HYBRID"),
    )
    known_sum = 0
    e_k_min = 0
    e_k_max = 0
    u_avail = n_o  # Other polymer count is never reported in RCSB's 4 subtype fields.
    for n_b, c_b, lbl in buckets:
        if type(c_b) is int:
            known_sum += c_b
            if c_b > 0:
                if n_b == 0:
                    reasons.append(f"BA1_POS_{lbl}_WITHOUT_ENTRY_{lbl}")
                else:
                    e_k_min += 1
                    e_k_max += min(n_b, c_b)
        else:
            u_avail += n_b

    if type(c_tot) is int:
        r = c_tot - known_sum
        if r < 0:
            reasons.append("SUBTYPE_INSTANCE_SUM_EXCEEDS_TOTAL")
        elif r > 0 and u_avail == 0:
            reasons.append("BA1_RESIDUAL_INSTANCES_UNASSIGNABLE_TO_ENTRY_ENTITIES")
        e_min = e_k_min + (1 if r > 0 else 0)
        e_max = e_k_max + (min(u_avail, r) if r > 0 else 0)
        if type(c_ent) is int:
            if c_ent > c_tot:
                reasons.append("ENTITY_COUNT_EXCEEDS_TOTAL_INSTANCES")
            if c_ent < e_min:
                reasons.append("MIN_DISTINCT_ENTITIES_EXCEED_ENTITY_COUNT")
            if c_ent > e_max:
                reasons.append("BA1_ENTITY_COUNT_EXCEEDS_MAX_ASSIGNABLE_ENTITIES")
    else:
        e_min = e_k_min
        e_max = e_k_max + u_avail
        if type(c_ent) is int:
            if c_ent < e_min:
                reasons.append("MIN_DISTINCT_ENTITIES_EXCEED_ENTITY_COUNT")
            if c_ent > e_max:
                reasons.append("BA1_ENTITY_COUNT_EXCEEDS_MAX_ASSIGNABLE_ENTITIES")

    return (len(reasons) == 0), reasons


def _check_ba1_complete_entry_feasibility_exact(
    s_p: int,
    s_r: int,
    s_dna: int,
    s_hyb: int,
    s_other: int,
    c_ent: Optional[int],
    c_tot: Optional[int],
    c_p: Optional[int],
    c_r: Optional[int],
    c_dna: Optional[int],
    c_hyb: Optional[int],
) -> List[str]:
    """Check if ANY non-double-counting split x in [0, s_other] (x to protein, s_other-x to other) is feasible.

    For s_other == 0, reduces to a single exact definite check.
    For s_other > 0, never supplies the same ambiguous knownOtherPolymer entity to both P and O simultaneously.
    """
    if s_other == 0:
        ok, reasons = _is_definite_ba1_supply_feasible(s_p, s_r, s_dna, s_hyb, 0, c_ent, c_tot, c_p, c_r, c_dna, c_hyb)
        return [] if ok else reasons

    if s_other <= 256:
        splits = list(range(s_other + 1))
    else:
        u_rest = (s_r if c_r is None else 0) + (s_dna if c_dna is None else 0) + (s_hyb if c_hyb is None else 0)
        cand_x = {0, s_other}
        if type(c_p) is int and c_p > 0:
            cand_x.add(max(0, min(s_other, 1 - s_p)))
            cand_x.add(max(0, min(s_other, c_p - s_p)))
            cand_x.add(max(0, min(s_other, u_rest + s_other - 1)))
        splits = sorted(cand_x)

    common_reasons: Optional[Set[str]] = None
    for x in splits:
        ok, reasons = _is_definite_ba1_supply_feasible(
            s_p + x, s_r, s_dna, s_hyb, s_other - x, c_ent, c_tot, c_p, c_r, c_dna, c_hyb
        )
        if ok:
            return []
        rset = set(reasons)
        common_reasons = rset if common_reasons is None else common_reasons.intersection(rset)

    out = sorted(common_reasons) if common_reasons else []
    if "BA1_INFEASIBLE_UNDER_COMPLETE_ENTRY_SUPPLY" not in out:
        out.append("BA1_INFEASIBLE_UNDER_COMPLETE_ENTRY_SUPPLY")
    return out


def summarize_exposed_entry_sanitized(
    raw_ent: Dict[str, Any],
    base_ledger_aliases: Sequence[str] = (),
) -> Dict[str, Any]:
    cid = normalize_pdb_id(raw_ent["rcsb_id"])
    cids = raw_ent["rcsb_entry_container_identifiers"]
    if normalize_pdb_id(cids["entry_id"]) != cid:
        raise EnrichSafeError("ERR_CONTAINER_ENTRY_ID_MISMATCH")

    missing_reasons: List[str] = []
    ba1_conflict_reasons: List[str] = []

    # 1. Strict per-row obs_spr validation + explicit base alias merge
    obs_list = raw_ent["pdbx_database_PDB_obs_spr"]
    alias_edges: Set[str] = {normalize_pdb_id(a) for a in base_ledger_aliases if normalize_pdb_id(a) != cid}
    obs_records_meta: List[Dict[str, Any]] = []
    alias_bad_reasons: List[str] = []
    if obs_list is not None:
        for r_idx, o in enumerate(obs_list):
            rec_kind = o.get("id")
            p_raw = o.get("pdb_id")
            r_raw = o.get("replace_pdb_id")
            row_errors: List[str] = []
            if rec_kind not in ("OBSLTE", "SPRSDE"):
                row_errors.append("INVALID_OR_NULL_OBS_SPR_KIND")
            p_toks: List[str] = []
            r_toks: List[str] = []
            for fld_name, fld_val, dest in (("pdb_id", p_raw, p_toks), ("replace_pdb_id", r_raw, r_toks)):
                if type(fld_val) is not str or len(fld_val.strip()) == 0:
                    row_errors.append(f"MISSING_OR_EMPTY_{fld_name.upper()}")
                else:
                    for tok in fld_val.split():
                        if not _RE_PDB_ID.fullmatch(tok):
                            row_errors.append(f"INVALID_TOKEN_IN_{fld_name.upper()}")
                        else:
                            dest.append(tok.upper())
            if not row_errors and (cid not in p_toks) and (cid not in r_toks):
                row_errors.append("OBS_SPR_ROW_DISCONNECTED_FROM_ENTRY")

            if row_errors:
                alias_bad_reasons.extend(row_errors)
                missing_reasons.extend(row_errors)
                obs_records_meta.append({"row_idx": r_idx, "kind": rec_kind, "valid": False, "errors": sorted(set(row_errors))})
            else:
                for nt in p_toks + r_toks:
                    if nt != cid:
                        alias_edges.add(nt)
                obs_records_meta.append({"row_idx": r_idx, "kind": rec_kind, "valid": True, "n_pdb_tokens": len(p_toks), "n_replace_tokens": len(r_toks)})

    alias_resolved = len(alias_bad_reasons) == 0
    if not alias_resolved:
        alias_source_status = "UNRESOLVED_MALFORMED_OR_DISCONNECTED_OBS_SPR"
    elif alias_edges:
        alias_source_status = "RCSB_OBS_SPR_OR_BASE_PRESENT_NONEMPTY"
    elif obs_list is not None:
        alias_source_status = "RCSB_OBS_SPR_PRESENT_EMPTY_OR_SELF_ONLY"
    else:
        alias_source_status = "RCSB_OBS_SPR_NULL_EXTERNAL_EMPTY_SEMANTICS_ASSUMED"

    # 2. Complete polymer entity enumeration
    container_pe_raw = cids.get("polymer_entity_ids")
    container_pe_clean: List[str] = []
    container_pe_valid = False
    if type(container_pe_raw) is list and len(container_pe_raw) > 0:
        bad_ceid = False
        seen_ceid: Set[str] = set()
        for raw_e in container_pe_raw:
            ce = _validate_clean_id_token(raw_e)
            if ce is None or ce in seen_ceid:
                bad_ceid = True
                break
            seen_ceid.add(ce)
            container_pe_clean.append(ce)
        container_pe_valid = not bad_ceid
    if not container_pe_valid:
        missing_reasons.append("CONTAINER_POLYMER_ENTITY_IDS_MISSING_OR_INVALID")

    pes_raw = raw_ent["polymer_entities"]
    if pes_raw is None:
        missing_reasons.append("POLYMER_ENTITIES_NULL")
    pes = pes_raw or []

    entity_profiles: List[Dict[str, Any]] = []
    pe_by_id: Dict[str, Dict[str, Any]] = {}
    prot_eids: List[str] = []
    rna_eids: List[str] = []
    dna_eids: List[str] = []
    hyb_eids: List[str] = []
    known_other_eids: List[str] = []
    pe_id_invalid_or_dup = False
    missing_type_or_can_seq_any = False

    for pe in pes:
        raw_eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
        eid = _validate_clean_id_token(raw_eid)
        if eid is None or eid in pe_by_id:
            pe_id_invalid_or_dup = True
            missing_reasons.append("INVALID_OR_DUPLICATE_POLYMER_ENTITY_ID")
            continue
        ep = pe["entity_poly"]
        raw_pt = ep["type"] if ep is not None else None
        norm_pt = _normalize_poly_type_strict(raw_pt)
        can_s = ep["pdbx_seq_one_letter_code_can"] if ep is not None else None
        can_sha, _ = canonicalize_sequence_sha256(can_s)
        if norm_pt is None:
            missing_type_or_can_seq_any = True
            missing_reasons.append(f"MISSING_OR_UNRECOGNIZED_POLYMER_TYPE_E{eid}")
        if can_sha is None:
            missing_type_or_can_seq_any = True
            missing_reasons.append(f"MISSING_OR_WHITESPACE_CANONICAL_SEQ_E{eid}")
        rec_p = {"entity_id": eid, "norm_poly_type": norm_pt, "canonical_seq_sha256": can_sha}
        entity_profiles.append(rec_p)
        pe_by_id[eid] = rec_p
        if norm_pt == "proteinChain":
            prot_eids.append(eid)
        elif norm_pt == "rnaSequence":
            rna_eids.append(eid)
        elif norm_pt == "dnaSequence":
            dna_eids.append(eid)
        elif norm_pt == "naHybrid":
            hyb_eids.append(eid)
        elif norm_pt == "knownOtherPolymer":
            known_other_eids.append(eid)

    pe_enumeration_complete = (
        container_pe_valid
        and (pes_raw is not None)
        and (not pe_id_invalid_or_dup)
        and (set(pe_by_id.keys()) == set(container_pe_clean))
        and (not missing_type_or_can_seq_any)
    )
    if container_pe_valid and pes_raw is not None and not pe_id_invalid_or_dup and set(pe_by_id.keys()) != set(container_pe_clean):
        missing_reasons.append("POLYMER_ENTITY_ENUMERATION_INCOMPLETE_MISMATCH")

    # 3. Assembly container & FULL BA1 consistency checks (closing BOTH §220.2.1 & §220.2.2!)
    c_asm_ids_raw = cids.get("assembly_ids")
    asms_raw = raw_ent["assemblies"]
    if asms_raw is None:
        missing_reasons.append("ASSEMBLIES_NULL")
    asms = asms_raw or []

    c_asm_valid = False
    c_asm_clean: List[str] = []
    if type(c_asm_ids_raw) is list:
        seen_ca: Set[str] = set()
        bad_ca = False
        for a_id in c_asm_ids_raw:
            ca = _validate_clean_id_token(a_id)
            if ca is None or ca in seen_ca:
                bad_ca = True
                break
            seen_ca.add(ca)
            c_asm_clean.append(ca)
        c_asm_valid = not bad_ca

    asm_ids_present: List[str] = []
    asm_ids_valid = True
    seen_ap: Set[str] = set()
    for a in asms:
        aid = _validate_clean_id_token(a["rcsb_assembly_container_identifiers"]["assembly_id"])
        if aid is None or aid in seen_ap:
            asm_ids_valid = False
        else:
            seen_ap.add(aid)
            asm_ids_present.append(aid)

    asm1_list = [a for a in asms if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
    if asms_raw is not None and c_asm_ids_raw is not None:
        if (not c_asm_valid) or (not asm_ids_valid) or (set(c_asm_clean) != set(asm_ids_present)):
            ba1_conflict_reasons.append("CONTAINER_ASSEMBLY_IDS_MISMATCH_WITH_ASSEMBLIES")
    elif asms_raw is not None and c_asm_ids_raw is None:
        ba1_conflict_reasons.append("CONTAINER_ASSEMBLY_IDS_NULL_WHILE_ASSEMBLIES_PRESENT")
    elif asms_raw is None and c_asm_ids_raw is not None and "1" in c_asm_clean:
        missing_reasons.append("ASSEMBLIES_NULL_WITH_CONTAINER_ASM1")

    ba1_status = "MISSING_BA1"
    ba1_reason = "NO_UNIQUE_ASSEMBLY_1"
    ba1_comp_sig: Optional[str] = None
    incomp_profile: Dict[str, Any] = {
        "has_unique_ba1_info": False,
        "n1_evidence_available": False,
        "ba1_non_prot_rna_positive": None,
        "ba1_total_instances": None,
        "ba1_protein_instances": None,
        "ba1_rna_instances": None,
        "ba1_dna_instances": None,
        "ba1_na_hybrid_instances": None,
        "observed_ba1_monomer_count_not_for_contrapositive": None,
        "observed_ba1_entity_count_not_for_contrapositive": None,
        "ba1_conflict_reasons": [],
        "entry_entity_enumeration_proven_complete": pe_enumeration_complete,
        "complete_entry_canonical_entity_set": (
            sorted([list(t) for t in {(p["norm_poly_type"], p["canonical_seq_sha256"]) for p in entity_profiles}])
            if pe_enumeration_complete
            else None
        ),
    }

    if len(asm1_list) != 1:
        if len(asm1_list) > 1:
            ba1_conflict_reasons.append("DUPLICATE_ASSEMBLY_1")
        else:
            missing_reasons.append("NO_UNIQUE_ASSEMBLY_1")
        if ba1_conflict_reasons:
            ba1_status = "UNPROVEN_BA1"
            ba1_reason = "CONFLICTING_ASSEMBLY_CONTAINER_OR_BA1"
    else:
        ainfo = asm1_list[0]["rcsb_assembly_info"]
        c_ent = ainfo.get("polymer_entity_count")
        c_tot = ainfo.get("polymer_entity_instance_count")
        c_p = ainfo.get("polymer_entity_instance_count_protein")
        c_r = ainfo.get("polymer_entity_instance_count_RNA")
        c_dna = ainfo.get("polymer_entity_instance_count_DNA")
        c_hyb = ainfo.get("polymer_entity_instance_count_nucleic_acid_hybrid")
        c_mono = ainfo.get("polymer_monomer_count")

        # §220.2.1: Lower bound on distinct entities EVEN WITH PARTIAL NULL SUBTYPES!
        sub_ints = [x for x in (c_p, c_r, c_dna, c_hyb) if type(x) is int]
        known_sum = sum(sub_ints)
        known_pos_cats = sum(1 for x in sub_ints if x > 0)
        all4_sub_int = all(type(x) is int for x in (c_p, c_r, c_dna, c_hyb))
        has_residual = (type(c_tot) is int and known_sum < c_tot)
        min_distinct_entities = known_pos_cats + (1 if has_residual else 0)

        if type(c_tot) is int and known_sum > c_tot:
            ba1_conflict_reasons.append("SUBTYPE_INSTANCE_SUM_EXCEEDS_TOTAL")
        if type(c_ent) is int and type(c_tot) is int and c_ent > c_tot:
            ba1_conflict_reasons.append("ENTITY_COUNT_EXCEEDS_TOTAL_INSTANCES")
        if type(c_ent) is int and min_distinct_entities > c_ent:
            ba1_conflict_reasons.append("MIN_DISTINCT_ENTITIES_EXCEED_ENTITY_COUNT")
        if (type(c_ent) is int and c_ent == 0 and type(c_tot) is int and c_tot > 0) or (type(c_tot) is int and c_tot == 0 and type(c_ent) is int and c_ent > 0):
            ba1_conflict_reasons.append("ZERO_NONZERO_ENTITY_TOTAL_CONFLICT")
        if type(c_ent) is int and c_ent == 0 and min_distinct_entities > 0:
            ba1_conflict_reasons.append("ZERO_ENTITY_COUNT_WITH_POSITIVE_INSTANCES")

        # §222.2: Exact IF-AND-ONLY-IF complete-entry entity-supply feasibility (bounds unknown buckets jointly by residual r, no double-counting of knownOtherPolymer!)
        if pe_enumeration_complete:
            if type(c_ent) is int and c_ent > len(entity_profiles):
                ba1_conflict_reasons.append("BA1_ENTITY_COUNT_EXCEEDS_ENTRY_ENTITIES")
            exact_conflicts = _check_ba1_complete_entry_feasibility_exact(
                len(prot_eids), len(rna_eids), len(dna_eids), len(hyb_eids), len(known_other_eids),
                c_ent, c_tot, c_p, c_r, c_dna, c_hyb,
            )
            ba1_conflict_reasons.extend(exact_conflicts)

        if ba1_conflict_reasons:
            missing_reasons.extend(ba1_conflict_reasons)
            ba1_status = "UNPROVEN_BA1"
            ba1_reason = "CONFLICTING_BA1_OR_CONTAINER_METADATA"
        else:
            incomp_profile["has_unique_ba1_info"] = True
            incomp_profile["ba1_total_instances"] = c_tot if type(c_tot) is int else None
            incomp_profile["ba1_protein_instances"] = c_p if type(c_p) is int else None
            incomp_profile["ba1_rna_instances"] = c_r if type(c_r) is int else None
            incomp_profile["ba1_dna_instances"] = c_dna if type(c_dna) is int else None
            incomp_profile["ba1_na_hybrid_instances"] = c_hyb if type(c_hyb) is int else None
            incomp_profile["observed_ba1_monomer_count_not_for_contrapositive"] = c_mono if type(c_mono) is int else None
            incomp_profile["observed_ba1_entity_count_not_for_contrapositive"] = c_ent if type(c_ent) is int else None

            n1_all5 = all(type(x) is int for x in (c_tot, c_p, c_r, c_dna, c_hyb))
            incomp_profile["n1_evidence_available"] = n1_all5
            if n1_all5:
                n1_non_pr = (c_dna > 0) or (c_hyb > 0) or (c_p < 1) or (c_r < 1) or ((c_p + c_r) < c_tot)
                incomp_profile["ba1_non_prot_rna_positive"] = bool(n1_non_pr)
                if n1_non_pr:
                    ba1_status = "NON_PROTEIN_RNA_ONLY_BA1"
                    ba1_reason = "N1_PROVEN_5COUNT_NON_PR_OR_MISSING_PROT_OR_RNA"
                elif type(c_ent) is not int:
                    missing_reasons.append("NULL_BA1_POLYMER_ENTITY_COUNT")
                    ba1_status = "UNPROVEN_BA1"
                    ba1_reason = "NULL_BA1_POLYMER_ENTITY_COUNT"
                elif not pe_enumeration_complete:
                    ba1_status = "UNPROVEN_BA1"
                    ba1_reason = "INCOMPLETE_ENTITY_ENUMERATION_OR_MISSING_CANONICAL_SEQ"
                elif (
                    len(prot_eids) == 1
                    and len(rna_eids) == 1
                    and len(dna_eids) == 0
                    and len(hyb_eids) == 0
                    and len(known_other_eids) == 0
                    and c_ent == 2
                    and c_p >= 1
                    and c_r >= 1
                    and (c_p + c_r) == c_tot
                ):
                    p_rec = pe_by_id[prot_eids[0]]
                    r_rec = pe_by_id[rna_eids[0]]
                    multiset = sorted([
                        ["proteinChain", p_rec["canonical_seq_sha256"], c_p],
                        ["rnaSequence", r_rec["canonical_seq_sha256"], c_r],
                    ])
                    ba1_comp_sig = hashlib.sha256(json.dumps(multiset, separators=(",", ":")).encode("utf-8")).hexdigest()
                    ba1_status = "PROVEN_BA1"
                    ba1_reason = "PROVEN_UNIQUE_1P_1R_CANONICAL_MULTISET"
                else:
                    ba1_status = "UNPROVEN_BA1"
                    ba1_reason = "MULTI_ENTITY_OR_UNPROVEN_BA1_COPIES"
            else:
                missing_reasons.append("NULL_BA1_CORE_5_COUNTS")
                ba1_status = "UNPROVEN_BA1"
                ba1_reason = "NULL_BA1_CORE_5_COUNTS"

    incomp_profile["ba1_conflict_reasons"] = sorted(set(ba1_conflict_reasons))
    acc = raw_ent["rcsb_accession_info"]
    st_obj = raw_ent["pdbx_database_status"]
    return {
        "canonical_pdb_id": cid,
        "status_code": st_obj["status_code"] if st_obj is not None else None,
        "initial_release_date": acc["initial_release_date"],
        "revision_date": acc["revision_date"],
        "major_revision": acc["major_revision"],
        "minor_revision": acc["minor_revision"],
        "alias_source_status": alias_source_status,
        "alias_metadata_resolved": alias_resolved,
        "obs_spr_alias_edges": sorted(alias_edges),
        "obs_spr_records_meta": obs_records_meta,
        "missing_field_reasons": sorted(set(missing_reasons)),
        "ba1_status": ba1_status,
        "ba1_reason": ba1_reason,
        "ba1_composition_sig_sha256": ba1_comp_sig,
        "necessary_incompatibility_profile": incomp_profile,
        "n_polymer_entities_observed": len(entity_profiles),
    }


def can_rule_out_ba1_collision_with_historical(
    candidate_proven_ba1: Dict[str, Any],
    historical_rec: Dict[str, Any],
) -> Tuple[str, str]:
    h_st = historical_rec["ba1_status"]
    prof = historical_rec["necessary_incompatibility_profile"]
    has_ba1_conflict = bool(prof.get("ba1_conflict_reasons"))

    if h_st == "PROVEN_BA1" and not has_ba1_conflict:
        hsig = historical_rec.get("ba1_composition_sig_sha256")
        if type(hsig) is str and len(hsig) == 64:
            if hsig == candidate_proven_ba1["comp_sig_sha256"]:
                return "EXACT_MATCH", "PROVEN_BA1_CANONICAL_SIG_EQUAL"
            return "RULED_OUT", "PROVEN_BA1_CANONICAL_SIG_DIFFERENT"
        return "UNKNOWN", "INVALID_PROVEN_BA1_SIG"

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
        if type(prof.get("ba1_total_instances")) is int and prof["ba1_total_instances"] != candidate_proven_ba1["total_instances"]:
            return "RULED_OUT", "N2_BA1_TOTAL_INSTANCES_UNEQUAL"
        if type(prof.get("ba1_protein_instances")) is int and prof["ba1_protein_instances"] != candidate_proven_ba1["protein_instances"]:
            return "RULED_OUT", "N2_BA1_PROTEIN_INSTANCES_UNEQUAL"
        if type(prof.get("ba1_rna_instances")) is int and prof["ba1_rna_instances"] != candidate_proven_ba1["rna_instances"]:
            return "RULED_OUT", "N2_BA1_RNA_INSTANCES_UNEQUAL"

    if prof.get("entry_entity_enumeration_proven_complete") is True:
        comp_set = prof.get("complete_entry_canonical_entity_set")
        if type(comp_set) is list and len(comp_set) > 0:
            hist_ent_set = {(x[0], x[1]) for x in comp_set}
            for pt, sh in candidate_proven_ba1["active_canonical_entity_set"]:
                if (pt, sh) not in hist_ent_set:
                    return "RULED_OUT", "N3_CANDIDATE_CANONICAL_ENTITY_ABSENT_IN_COMPLETE_HIST_ENUM"

    return "UNKNOWN", "CANNOT_RULE_OUT_UNPROVEN_BA1_HIST_COLLISION"


# =============================================================================
# PRODUCTION-CLOSED DUAL-TRACK EVALUATOR (§218.3 & §220.2.3!)
# =============================================================================
def _build_bidirectional_alias_closure(
    window_id_to_aliases: Dict[str, Set[str]],
    historical_records: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, Set[str]], Set[str]]:
    adj: Dict[str, Set[str]] = {}
    hist_nodes: Set[str] = set()
    win_nodes: Set[str] = set()

    def add_e(u: str, v: str) -> None:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    for raw_c, als in window_id_to_aliases.items():
        c = normalize_pdb_id(raw_c)
        win_nodes.add(c)
        adj.setdefault(c, set())
        for a in als:
            na = normalize_pdb_id(a)
            if na != c:
                add_e(c, na)

    for hr in historical_records:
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


def validate_enriched56_receipt_for_downstream(receipt_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    if type(receipt_obj) is not dict:
        raise EnrichSafeError("ERR_RECEIPT_NOT_DICT")
    if receipt_obj.get("schema") != "phase5_card5_exposed56_enrichment_result_v4":
        raise EnrichSafeError("ERR_RECEIPT_INVALID_SCHEMA")
    if receipt_obj.get("overall_pass") is not True or receipt_obj.get("receipt_validity") != "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY":
        raise EnrichSafeError("ERR_RECEIPT_NOT_VALID_SUCCESS")
    if receipt_obj.get("base_exposure_ledger_sha256") != PINNED_LEDGER_SHA256:
        raise EnrichSafeError("ERR_RECEIPT_BASE_LEDGER_MISMATCH")
    if receipt_obj.get("sorted_56_ids_sha256") != LOCKED_SORTED_56_IDS_SHA256:
        raise EnrichSafeError("ERR_RECEIPT_56IDS_SHA_MISMATCH")
    recs = receipt_obj.get("enriched_entries")
    if type(recs) is not list or len(recs) != EXPECTED_EXPOSED_COUNT:
        raise EnrichSafeError("ERR_RECEIPT_EXACT_56_REQUIRED")
    seen: Set[str] = set()
    ids: List[str] = []
    for hr in recs:
        if type(hr) is not dict:
            raise EnrichSafeError("ERR_RECEIPT_ENTRY_NOT_DICT")
        cid = normalize_pdb_id(hr.get("canonical_pdb_id"))
        if cid in seen:
            raise EnrichSafeError("ERR_RECEIPT_DUPLICATE_ID")
        seen.add(cid)
        ids.append(cid)
        if type(hr.get("alias_metadata_resolved")) is not bool:
            raise EnrichSafeError("ERR_RECEIPT_ALIAS_RESOLVED_NOT_BOOL")
    ids.sort()
    if hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest() != LOCKED_SORTED_56_IDS_SHA256:
        raise EnrichSafeError("ERR_RECEIPT_56_ID_SET_MISMATCH")
    return recs


def evaluate_dual_track_exposure_strict(
    window_candidates: Sequence[Dict[str, Any]],
    enriched56_receipt_obj: Dict[str, Any],
    *,
    has_unbounded_out_of_scope_gaps: bool = True,
) -> Dict[str, Any]:
    if type(has_unbounded_out_of_scope_gaps) is not bool:
        raise EnrichSafeError("ERR_UNBOUNDED_GAPS_FLAG_NOT_BOOL")
    historical_records = validate_enriched56_receipt_for_downstream(enriched56_receipt_obj)

    win_aliases: Dict[str, Set[str]] = {}
    cand_by_id: Dict[str, Dict[str, Any]] = {}
    for c in window_candidates:
        cid = normalize_pdb_id(c.get("pdb_id"))
        if cid in cand_by_id:
            raise EnrichSafeError("ERR_DUPLICATE_WINDOW_CANDIDATE_ID")
        if "alias_metadata_resolved" not in c or type(c["alias_metadata_resolved"]) is not bool:
            raise EnrichSafeError("ERR_CANDIDATE_ALIAS_RESOLVED_MISSING_OR_NON_BOOL")
        if "aliases" not in c or type(c["aliases"]) is not list:
            raise EnrichSafeError("ERR_CANDIDATE_ALIASES_MISSING_OR_NOT_LIST")
        cand_by_id[cid] = c
        win_aliases[cid] = {normalize_pdb_id(a) for a in c["aliases"]}

    node_to_comp, comp_to_win, exposed_comps = _build_bidirectional_alias_closure(win_aliases, historical_records)
    hist_unresolved_alias_ids = sorted(hr["canonical_pdb_id"] for hr in historical_records if not hr["alias_metadata_resolved"])

    per_candidate: List[Dict[str, Any]] = []
    t1_counts: Dict[str, int] = {}
    t2_counts: Dict[str, int] = {}
    t2_unk_bd = {"identity_only": 0, "composition_only": 0, "both": 0}
    t1_elig: Set[str] = set()
    t2_elig: Set[str] = set()

    for cid in sorted(cand_by_id.keys()):
        cand = cand_by_id[cid]
        comp_id = node_to_comp[cid]
        flag_direct = comp_id in exposed_comps
        flag_ambig = len(comp_to_win.get(comp_id, set())) > 1
        cand_al_res: bool = cand["alias_metadata_resolved"]

        unk_id: List[str] = []
        if not cand_al_res:
            unk_id.append("CANDIDATE_ALIAS_METADATA_UNRESOLVED")
        if flag_ambig:
            unk_id.append("WINDOW_ALIAS_IDENTITY_AMBIGUITY")
        for hid in hist_unresolved_alias_ids:
            unk_id.append(f"HIST56_ALIAS_METADATA_UNRESOLVED:{hid}")
        id_path = "HIT" if flag_direct else ("UNKNOWN" if unk_id else "RULED_OUT_WITHIN_DECLARED_OBS_SPR_SCOPE")

        ba1_proven = cand.get("proven_ba1")
        comp_hit = False
        unk_comp: List[str] = []
        if ba1_proven is None:
            unk_comp.append("CANDIDATE_BA1_UNPROVEN")
        else:
            for hr in historical_records:
                st, rsn = can_rule_out_ba1_collision_with_historical(ba1_proven, hr)
                if st == "EXACT_MATCH":
                    comp_hit = True
                elif st == "UNKNOWN":
                    unk_comp.append(f"{hr['canonical_pdb_id']}:{rsn}")
        comp_path = "HIT" if comp_hit else ("UNKNOWN" if unk_comp else "RULED_OUT_WITHIN_56")

        if id_path == "HIT":
            t1_p = "EXPOSED_DIRECT_ID_OR_ALIAS"
            t2_p = "EXPOSED_DIRECT_ID_OR_ALIAS"
        elif comp_path == "HIT":
            t1_p = "EXPOSED_EXACT_COMPOSITION_DERIVED"
            t2_p = "EXPOSED_EXACT_COMPOSITION_DERIVED"
        elif id_path == "UNKNOWN" or comp_path == "UNKNOWN":
            t1_p = "ISOLATED_EXPOSURE_UNKNOWN"
            t2_p = "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER56"
            if id_path == "UNKNOWN" and comp_path == "UNKNOWN":
                t2_unk_bd["both"] += 1
            elif id_path == "UNKNOWN":
                t2_unk_bd["identity_only"] += 1
            else:
                t2_unk_bd["composition_only"] += 1
        else:
            t2_p = "NOT_DETECTED_IN_AUDITED_56ID_LEDGER"
            t2_elig.add(cid)
            if has_unbounded_out_of_scope_gaps:
                t1_p = "ISOLATED_EXPOSURE_UNKNOWN"
            else:
                t1_p = "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER"
                t1_elig.add(cid)

        t1_counts[t1_p] = t1_counts.get(t1_p, 0) + 1
        t2_counts[t2_p] = t2_counts.get(t2_p, 0) + 1
        per_candidate.append({
            "pdb_id": cid, "alias_component_id": comp_id,
            "raw_flags": {
                "identity_path_within_56": id_path, "composition_path_within_56": comp_path,
                "flag_direct_id_or_alias": flag_direct, "flag_exact_composition_derived_56": comp_hit,
                "flag_alias_window_ambiguity": flag_ambig, "flag_candidate_alias_metadata_resolved": cand_al_res,
                "flag_out_of_scope_unbounded_gaps_present": has_unbounded_out_of_scope_gaps,
            },
            "unknown_reasons_identity_56": sorted(unk_id),
            "unknown_reasons_composition_56": sorted(unk_comp),
            "track1_strict_clean_primary": t1_p, "track2_ledger56_desc_primary": t2_p,
        })

    return {
        "track1_strict_clean_counts": dict(sorted(t1_counts.items())),
        "track1_strict_clean_eligible": len(t1_elig),
        "track2_ledger56_desc_counts": dict(sorted(t2_counts.items())),
        "track2_ledger56_desc_eligible": len(t2_elig),
        "overlap_track1_and_track2_eligible": len(t1_elig.intersection(t2_elig)),
        "track2_unknown_pathway_sensitivity": t2_unk_bd,
        "per_candidate": per_candidate,
    }


# =============================================================================
# ATOMIC KERNEL os.link() VERIFIED WRITER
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
        raise EnrichSafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_enrich56_v4_", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    linked = False
    try:
        view = memoryview(payload)
        written = 0
        total = len(payload)
        while written < total:
            n = write_fn(fd, bytes(view[written:]))
            if type(n) is not int or n < 0:
                raise EnrichSafeError("ERR_ATOMIC_WRITE_FAILED")
            if n == 0:
                raise EnrichSafeError("ERR_ATOMIC_WRITE_ZERO_PROGRESS")
            written += n
        fsync_fn(fd)
        os.close(fd)
        fd = -1
        tmp_bytes = tmp_path.read_bytes()
        if len(tmp_bytes) != total or hashlib.sha256(tmp_bytes).hexdigest() != expected_sha:
            raise EnrichSafeError("ERR_ATOMIC_TMP_VERIFY_MISMATCH")
        try:
            link_fn(str(tmp_path), str(out_path))
        except FileExistsError as e:
            raise EnrichSafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS") from e
        linked = True
        tmp_path.unlink()
        reader = post_link_read_fn if post_link_read_fn is not None else (lambda p: p.read_bytes())
        final_bytes = reader(out_path)
        if len(final_bytes) != total or hashlib.sha256(final_bytes).hexdigest() != expected_sha:
            raise EnrichSafeError("ERR_ATOMIC_FINAL_VERIFY_MISMATCH")
        return expected_sha
    except EnrichSafeError:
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
        raise EnrichSafeError("ERR_ATOMIC_WRITE_IO_ERROR") from e


# =============================================================================
# 3-BATCH SINGLE-PASS 56-ID ENRICHMENT ORCHESTRATOR v3
# =============================================================================
def run_exposed56_enrichment(
    conn_factory: Callable[..., Any],
    proxy_env: Dict[str, str],
    batches: Sequence[Sequence[str]],
    sorted_56_ids_sha256: str,
    base_aliases_by_id: Optional[Dict[str, Set[str]]] = None,
    *,
    clock_fn: Callable[[], float] = time.monotonic,
    total_budget_s: float = LOCKED_TOTAL_BUDGET_S,
    arm_os_hard_watchdog: bool = True,
) -> Dict[str, Any]:
    if tuple(len(b) for b in batches) != LOCKED_BATCH_SIZES:
        raise EnrichSafeError("ERR_INVALID_BATCH_PARTITION")

    t_start = clock_fn()
    deadline = t_start + total_budget_s
    batch_logs: List[Dict[str, Any]] = []
    enriched_by_id: Dict[str, Dict[str, Any]] = {}
    parsed_any_response_seq = [False]
    base_al_map = base_aliases_by_id or {}

    def _build_report(ok: bool, err_code: str) -> Dict[str, Any]:
        n_att = len(batch_logs)
        n_posts = sum(1 for r in batch_logs if r["post_sent"])
        any_write_started = any(r.get("write_started", False) for r in batch_logs)
        if not (0 <= n_posts <= n_att <= LOCKED_MAX_REQUESTS):
            raise EnrichSafeError("ERR_RECEIPT_ACCOUNTING_INVARIANT")
        for b_i, row in enumerate(batch_logs):
            if (not row["pass_ok"]) and (b_i != n_att - 1):
                raise EnrichSafeError("ERR_FOLLOWUP_AFTER_FAILURE_INVARIANT")
        recs = [enriched_by_id[k] for k in sorted(enriched_by_id.keys())] if ok else []
        ba1_counts: Dict[str, int] = {}
        alias_status_counts: Dict[str, int] = {}
        alias_edge_total = 0
        for r in recs:
            ba1_counts[r["ba1_status"]] = ba1_counts.get(r["ba1_status"], 0) + 1
            alias_status_counts[r["alias_source_status"]] = alias_status_counts.get(r["alias_source_status"], 0) + 1
            alias_edge_total += len(r["obs_spr_alias_edges"])

        # Honest access state separating pre-connect refusal vs mid-write unknown delivery (§220.2.3)!
        if ok:
            access_state = "PARSED_IN_MEMORY_ALL_56_ENTRIES"
        elif n_att == 0:
            access_state = "NO_CONNECTION_ATTEMPTED_NOT_ACCESSED"
        elif n_posts == 0 and not any_write_started:
            access_state = "NO_REQUEST_SENT_PROXY_REFUSED"
        elif n_posts == 0 and any_write_started:
            access_state = "REQUEST_WRITE_INTERRUPTED_ACCESS_UNKNOWN"
        elif parsed_any_response_seq[0]:
            access_state = "PARTIAL_BATCHES_PARSED_IN_MEMORY_THEN_HALTED"
        else:
            access_state = "REQUEST_SENT_RESPONSE_ACCESS_UNKNOWN_OR_FAILED"

        return {
            "schema": "phase5_card5_exposed56_enrichment_result_v4",
            "base_exposure_ledger_sha256": PINNED_LEDGER_SHA256,
            "sorted_56_ids_sha256": sorted_56_ids_sha256,
            "frozen_query_sha256": FROZEN_QUERY_SHA256,
            "canonical_sequence_equivalence_field": "entity_poly.pdbx_seq_one_letter_code_can",
            "query_field_inventory_layers": {
                "1_existing_base_ledger": "097b3dce (56 canonical PDB IDs + public_obsolete_aliases)",
                "2_structural_count_fields": "rcsb_id, rcsb_entry_container_identifiers(entry_id/assembly_ids/polymer_entity_ids), pdbx_database_status.status_code, rcsb_accession_info, assemblies.rcsb_assembly_info(7 ints), polymer_entities(entity_id/entity_poly.type)",
                "3_newly_added_public_fields_beyond_9zif": "pdbx_database_PDB_obs_spr(id/pdb_id/replace_pdb_id), entity_poly.pdbx_seq_one_letter_code_can",
                "4_still_absent_or_out_of_scope_evidence": "GAP_DAY1_SHA_MISMATCH, GAP_UNPROJECTED_PHASE1_3, GAP_MANUAL_VIEWS_OFFLINE, GAP_UNCHASED_INTERMEDIATE_ALIAS_HOPS, unproven multi-entity per-entity BA1 copies",
            },
            "public_sequence_source_access_state": access_state,
            "raw_sequences_emitted_to_output": False,
            "alias_chasing_performed": False,
            "base_ledger_aliases_merged_count": sum(len(v) for v in base_al_map.values()),
            "snapshot_mode": "SINGLE_PASS_3_BATCH_NO_REVISION_RECHECK_NOT_TRANSACTIONAL_SNAPSHOT",
            "receipt_validity": "VALID_ENRICHED_56ID_SUPPLEMENT_ONLY" if ok else "FAILED_ENRICHMENT_NOT_A_VALID_LEDGER",
            "posts_sent_semantics": "COUNT_OF_CONN_REQUEST_NORMAL_RETURNS_WRITE_INTERRUPT_DELIVERY_UNKNOWN",
            "max_requests": LOCKED_MAX_REQUESTS,
            "attempts": n_att,
            "posts_sent": n_posts,
            "overall_pass": ok,
            "error_code": err_code,
            "batches": batch_logs,
            "summary_counts": {
                "enriched_entries_count": len(recs),
                "ba1_status_counts": dict(sorted(ba1_counts.items())),
                "alias_source_status_counts": dict(sorted(alias_status_counts.items())),
                "total_obs_spr_alias_edges": alias_edge_total,
            },
            "enriched_entries": recs,
        }

    try:
        validate_proxy_environment(proxy_env)
    except EnrichSafeError as e:
        return _build_report(False, e.code)

    overall_ok = True
    first_err = "OK"
    old_handler = None
    if arm_os_hard_watchdog:
        def _sigalrm_abort(signum: int, frame: Any) -> None:
            raise EnrichSafeError("ERR_WALLCLOCK_HARD_ABORT")

        old_handler = signal.signal(signal.SIGALRM, _sigalrm_abort)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    try:
        for b_idx, batch_ids in enumerate(batches, start=1):
            if clock_fn() >= deadline:
                overall_ok = False
                first_err = "ERR_WALLCLOCK_BUDGET_EXCEEDED"
                break
            req_bytes = build_batch_request_bytes(batch_ids)
            req_sha = hashlib.sha256(req_bytes).hexdigest()
            if req_sha != LOCKED_BATCH_REQUEST_SHAS[b_idx - 1]:
                raise EnrichSafeError("ERR_BATCH_REQUEST_SHA_MISMATCH")
            entry_log: Dict[str, Any] = {
                "batch_index": b_idx,
                "requested_count": len(batch_ids),
                "requested_ids_sha256": hashlib.sha256(json.dumps(list(batch_ids), separators=(",", ":")).encode("utf-8")).hexdigest(),
                "request_bytes_len": len(req_bytes),
                "request_sha256": req_sha,
                "write_started": False,
                "post_sent": False,
                "http_status": None,
                "pass_ok": False,
                "error_code": "OK",
                "raw_bytes_len": 0,
                "raw_bytes_sha256": None,
                "canonical_json_sha256": None,
                "returned_count": 0,
            }
            try:
                status, raw, sent_flag = _execute_single_clash_request(
                    conn_factory, "POST", GRAPHQL_HOST, GRAPHQL_PATH, req_bytes, deadline, clock_fn
                )
                entry_log["write_started"] = True
                entry_log["post_sent"] = bool(entry_log["post_sent"] or sent_flag)
                entry_log["http_status"] = status
                entry_log["raw_bytes_len"] = len(raw)
                entry_log["raw_bytes_sha256"] = hashlib.sha256(raw).hexdigest()

                parsed = parse_strict_json_bytes(raw)
                _check_deadline(deadline, clock_fn)
                _validate_closed_node(parsed, RAW_EXPOSED56_RESPONSE_SCHEMA)
                parsed_any_response_seq[0] = True
                entry_log["canonical_json_sha256"] = hashlib.sha256(
                    json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()

                entries = parsed["data"]["entries"]
                entry_log["returned_count"] = len(entries)
                got_ids = [normalize_pdb_id(e["rcsb_id"]) for e in entries]
                if len(got_ids) != len(batch_ids) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch_ids):
                    raise EnrichSafeError("ERR_BATCH_1TO1_MISMATCH")

                for ent, cid in zip(entries, got_ids):
                    if cid in enriched_by_id:
                        raise EnrichSafeError("ERR_DUPLICATE_ID_ACROSS_BATCHES")
                    enriched_by_id[cid] = summarize_exposed_entry_sanitized(ent, sorted(base_al_map.get(cid, set())))

                _check_deadline(deadline, clock_fn)
                entry_log["pass_ok"] = True
            except EnrichSafeError as e:
                if getattr(e, "write_started", False):
                    entry_log["write_started"] = True
                if getattr(e, "post_sent", False):
                    entry_log["post_sent"] = True
                st_err = getattr(e, "http_status", None)
                if st_err is not None and entry_log["http_status"] is None:
                    entry_log["http_status"] = int(st_err)
                b_read = int(getattr(e, "bytes_read", 0))
                if b_read > 0 and entry_log["raw_bytes_len"] == 0:
                    entry_log["raw_bytes_len"] = b_read
                entry_log["error_code"] = e.code
                overall_ok = False
                first_err = e.code
                batch_logs.append(entry_log)
                break
            except Exception:
                entry_log["error_code"] = "ERR_UNEXPECTED_INTERNAL"
                overall_ok = False
                first_err = "ERR_UNEXPECTED_INTERNAL"
                batch_logs.append(entry_log)
                break
            batch_logs.append(entry_log)

        if overall_ok and len(enriched_by_id) != EXPECTED_EXPOSED_COUNT:
            overall_ok = False
            first_err = "ERR_INCOMPLETE_56_SET"
    finally:
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    return _build_report(overall_ok, first_err)


# =============================================================================
# COMPREHENSIVE OFFLINE MOCK SELF-TEST (ALL §220.2 + §218 REGRESSIONS!)
# =============================================================================
def run_mock_self_test() -> Dict[str, Any]:
    _block_network_for_mock_mode()
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise EnrichSafeError("ERR_MUST_RUN_AS_NOBODY")
    net_blocked = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    if not net_blocked:
        raise EnrichSafeError("ERR_NETWORK_NOT_BLOCKED")

    ids_56, batches_56, ids_56_sha, batch_manifests, base_al_map = load_pinned_56_ids_and_batches()
    assert len(ids_56) == 56 and sum(len(v) for v in base_al_map.values()) == 0

    good_env = {
        "HTTP_PROXY": LOCKED_PROXY_URL, "HTTPS_PROXY": LOCKED_PROXY_URL,
        "http_proxy": LOCKED_PROXY_URL, "https_proxy": LOCKED_PROXY_URL,
        "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
    }

    secret_sentinel_seq = "MQWERTYIPASDFGHKLCVNM"
    aas = "ACDEFGHIKLMNPQRSTVWY"
    mock_db: Dict[str, Dict[str, Any]] = {}
    for idx, cid in enumerate(ids_56):
        p_seq = f"\x09{secret_sentinel_seq[:7]}\x0b\x0c{secret_sentinel_seq[7:14]}\x0d\x0a{secret_sentinel_seq[14:]}\x20" if idx == 0 else (aas[idx % 20] * 14 + aas[(idx // 20) % 20] * 6)
        r_seq = "GGGCUAGCU" + "ACGU"[idx % 4] + "ACGU"[(idx // 4) % 4] + "ACGU"[(idx // 16) % 4]
        obs_spr = [{"id": "SPRSDE", "pdb_id": cid, "replace_pdb_id": "7SP1 7SP2"}] if idx == 1 else ([{"id": "OBSLTE", "pdb_id": cid, "replace_pdb_id": "7MH1"}] if idx == 2 else None)
        mock_db[cid] = {
            "rcsb_id": cid,
            "rcsb_entry_container_identifiers": {"entry_id": cid, "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
            "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": obs_spr,
            "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
            "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
                "polymer_entity_count": 2, "polymer_entity_instance_count": 2, "polymer_entity_instance_count_protein": 1,
                "polymer_entity_instance_count_RNA": 1, "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0, "polymer_monomer_count": 32,
            }}],
            "polymer_entities": [
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": p_seq}},
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code_can": r_seq}},
            ],
        }

    def make_harness(batch_responder: Callable[[int, List[str]], Dict[str, Any]]):
        state = {"opened": 0, "closed": 0, "resp_closed": 0, "getresponse_calls": 0, "request_normal_returns": 0}

        class _FakeResp:
            def __init__(self, spec: Dict[str, Any]) -> None:
                self.status = spec.get("status", 200)
                self._chunks = list(spec.get("chunks", [b"{}"]))
                self._pos = 0
                self._headers = spec.get("headers", {"Content-Type": "application/json; charset=utf-8"})
                self._raise_on_read = spec.get("raise_on_read")
                self._sleep_on_read = spec.get("sleep_on_read", 0.0)
                self.closed = False

            def getheader(self, name: str, default: Any = None) -> Any:
                for k, v in self._headers.items():
                    if k.lower() == name.lower():
                        return v
                return default

            def read(self, n: int) -> bytes:
                if self._sleep_on_read > 0.0:
                    time.sleep(self._sleep_on_read)
                if self._raise_on_read is not None and self._pos >= self._raise_on_read[0]:
                    raise self._raise_on_read[1]
                if self._pos >= len(self._chunks):
                    return b""
                c = self._chunks[self._pos]
                self._pos += 1
                return c

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    state["resp_closed"] += 1

        class _FakeConn:
            def __init__(self, host: str, port: int, timeout: float, context: ssl.SSLContext) -> None:
                assert host == LOCKED_PROXY_HOST and port == LOCKED_PROXY_PORT
                self._idx = state["opened"]
                state["opened"] += 1
                self._spec: Dict[str, Any] = {}
                self.closed = False

            def set_tunnel(self, host: str, port: int, headers: Optional[Dict[str, str]] = None) -> None:
                assert host == GRAPHQL_HOST and port == 443 and headers == {"Host": f"{GRAPHQL_HOST}:443"}

            def request(self, method: str, path: str, body: bytes, headers: Dict[str, str]) -> None:
                payload = json.loads(body.decode("utf-8"))
                self._spec = batch_responder(self._idx, payload["variables"]["ids"])
                if "raise_on_request" in self._spec:
                    raise self._spec["raise_on_request"]
                state["request_normal_returns"] += 1

            def getresponse(self) -> _FakeResp:
                state["getresponse_calls"] += 1
                return _FakeResp(self._spec)

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    state["closed"] += 1

        return _FakeConn, state

    def _ok_resp(b_idx: int, req_ids: List[str]) -> Dict[str, Any]:
        ents = [mock_db[i] for i in req_ids]
        raw = json.dumps({"data": {"entries": ents}}).encode("utf-8")
        return {"status": 200, "chunks": [raw], "headers": {"Content-Type": "application/json", "Content-Length": str(len(raw))}}

    cf_ok, _ = make_harness(_ok_resp)
    res_ok = run_exposed56_enrichment(cf_ok, good_env, batches_56, ids_56_sha, base_al_map)
    assert res_ok["overall_pass"] is True and res_ok["public_sequence_source_access_state"] == "PARSED_IN_MEMORY_ALL_56_ENTRIES"
    assert "4_still_absent_or_out_of_scope_evidence" in res_ok["query_field_inventory_layers"]
    assert secret_sentinel_seq not in json.dumps(res_ok)

    def _mk_cand_ba1(p_seq: str, r_seq: str, cp: int = 1, cr: int = 1) -> Dict[str, Any]:
        ps, _ = canonicalize_sequence_sha256(p_seq)
        rs, _ = canonicalize_sequence_sha256(r_seq)
        assert ps is not None and rs is not None
        ms = sorted([["proteinChain", ps, cp], ["rnaSequence", rs, cr]])
        return {
            "comp_sig_sha256": hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode()).hexdigest(),
            "protein_instances": cp, "rna_instances": cr, "total_instances": cp + cr,
            "active_canonical_entity_set": sorted([("proteinChain", ps), ("rnaSequence", rs)]),
        }

    c_same = _mk_cand_ba1("V" * 20, "GGGGAAAACCCC")

    # === §222.2 EXACT BRUTE-FORCE ZERO/POSITIVE ALLOCATION ORACLE (12,288 CASES + knownOther + T=None) ===
    def _build_supply_entities(sp: int, sr: int, sd: int, sh: int, so: int) -> List[Dict[str, Any]]:
        pes_out: List[Dict[str, Any]] = []
        idx_e = 1
        # Include candidate's exact P ("V"*20) and R ("GGGGAAAACCCC") whenever sp>=1 / sr>=1 so NO valid N3 exclusion exists!
        for k in range(sp):
            seq_p = ("V" * 20) if k == 0 else (chr(65 + k) * 20)
            pes_out.append({"rcsb_polymer_entity_container_identifiers": {"entity_id": str(idx_e)}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": seq_p}})
            idx_e += 1
        for k in range(sr):
            seq_r = "GGGGAAAACCCC" if k == 0 else ("AAAAUUUUCCCC" if k == 1 else "CCCCUUUUAAAA")
            pes_out.append({"rcsb_polymer_entity_container_identifiers": {"entity_id": str(idx_e)}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code_can": seq_r}})
            idx_e += 1
        for k in range(sd):
            pes_out.append({"rcsb_polymer_entity_container_identifiers": {"entity_id": str(idx_e)}, "entity_poly": {"type": "polydeoxyribonucleotide", "pdbx_seq_one_letter_code_can": "ACGTACGTACGT"}})
            idx_e += 1
        for k in range(sh):
            pes_out.append({"rcsb_polymer_entity_container_identifiers": {"entity_id": str(idx_e)}, "entity_poly": {"type": "polydeoxyribonucleotide/polyribonucleotide hybrid", "pdbx_seq_one_letter_code_can": "ACGUGCAUACGU"}})
            idx_e += 1
        for k in range(so):
            pes_out.append({"rcsb_polymer_entity_container_identifiers": {"entity_id": str(idx_e)}, "entity_poly": {"type": "polypeptide(D)", "pdbx_seq_one_letter_code_can": "D" * 20}})
            idx_e += 1
        return pes_out

    def _brute_force_feasible_tuples(sp: int, sr: int, sd: int, sh: int, so: int, *, include_t_none: bool = False) -> Set[Tuple[int, Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]]:
        """Pure enumeration of every entity zero/positive copy assignment -> projected onto all missingness masks!"""
        feas: Set[Tuple[int, Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]] = set()
        for x_p in range(so + 1):
            # Definite bucket membership for each entity under non-double-counting split x_p
            tags = ["P"] * (sp + x_p) + ["R"] * sr + ["D"] * sd + ["H"] * sh + ["O"] * (so - x_p)
            n_ent = len(tags)

            def _rec(pos: int, rem_t: int, e_act: int, kp: int, kr: int, kd: int, kh: int, t_used: int) -> None:
                if pos == n_ent:
                    if 1 <= e_act <= 4 and 1 <= t_used <= 4:
                        for mp in (kp, None) if kp <= 2 else (None,):
                            for mr in (kr, None) if kr <= 2 else (None,):
                                for md in (kd, None) if kd <= 2 else (None,):
                                    for mh in (kh, None) if kh <= 2 else (None,):
                                        feas.add((e_act, t_used, mp, mr, md, mh))
                                        if include_t_none:
                                            feas.add((e_act, None, mp, mr, md, mh))
                    elif include_t_none and 1 <= e_act <= 4 and t_used > 4:
                        # For T=None, larger totals are also achievable (e.g. via unknown buckets)
                        for mp in (kp, None) if kp <= 2 else (None,):
                            for mr in (kr, None) if kr <= 2 else (None,):
                                for md in (kd, None) if kd <= 2 else (None,):
                                    for mh in (kh, None) if kh <= 2 else (None,):
                                        feas.add((e_act, None, mp, mr, md, mh))
                    return
                tag = tags[pos]
                max_c = rem_t
                for c in range(max_c + 1):
                    _rec(
                        pos + 1,
                        rem_t - c,
                        e_act + (1 if c > 0 else 0),
                        kp + (c if tag == "P" else 0),
                        kr + (c if tag == "R" else 0),
                        kd + (c if tag == "D" else 0),
                        kh + (c if tag == "H" else 0),
                        t_used + c,
                    )

            max_total_enum = 8 if include_t_none else 4
            _rec(0, max_total_enum, 0, 0, 0, 0, 0, 0)
        return feas

    oracle_results: Dict[str, Dict[str, int]] = {}
    for lbl, (sp, sr, sd, sh, so) in [
        ("1P_1R_0D_0H", (1, 1, 0, 0, 0)),
        ("1P_2R_0D_0H", (1, 2, 0, 0, 0)),
        ("2P_1R_1D_1H", (2, 1, 1, 1, 0)),
        ("0P_1R_0D_0H_1O", (0, 1, 0, 0, 1)),
    ]:
        feas_set = _brute_force_feasible_tuples(sp, sr, sd, sh, so, include_t_none=False)
        pes_sup = _build_supply_entities(sp, sr, sd, sh, so)
        eids_sup = [p["rcsb_polymer_entity_container_identifiers"]["entity_id"] for p in pes_sup]
        n_feas = 0
        n_false_conflict = 0
        n_infeas_definite = 0
        n_infeas_no_conflict = 0
        for e_cnt in (1, 2, 3, 4):
            for t_cnt in (1, 2, 3, 4):
                for cp in (0, 1, 2, None):
                    for cr in (0, 1, 2, None):
                        for cd in (0, 1, 2, None):
                            for ch in (0, 1, 2, None):
                                tup = (e_cnt, t_cnt, cp, cr, cd, ch)
                                is_feas = tup in feas_set
                                h_rec = summarize_exposed_entry_sanitized({
                                    "rcsb_id": "8ORC",
                                    "rcsb_entry_container_identifiers": {"entry_id": "8ORC", "assembly_ids": ["1"], "polymer_entity_ids": eids_sup},
                                    "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
                                    "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
                                    "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
                                        "polymer_entity_count": e_cnt, "polymer_entity_instance_count": t_cnt,
                                        "polymer_entity_instance_count_protein": cp, "polymer_entity_instance_count_RNA": cr,
                                        "polymer_entity_instance_count_DNA": cd, "polymer_entity_instance_count_nucleic_acid_hybrid": ch, "polymer_monomer_count": None,
                                    }}],
                                    "polymer_entities": pes_sup,
                                })
                                has_conf = len(h_rec["necessary_incompatibility_profile"]["ba1_conflict_reasons"]) > 0
                                st_c, _ = can_rule_out_ba1_collision_with_historical(c_same, h_rec)
                                if is_feas:
                                    n_feas += 1
                                    if has_conf:
                                        n_false_conflict += 1
                                else:
                                    if not has_conf:
                                        n_infeas_no_conflict += 1
                                    # When sp>=1 & sr>=1, candidate has both keys so NO valid N3 exclusion exists: MUST be UNKNOWN!
                                    if sp >= 1 and sr >= 1 and st_c != "UNKNOWN":
                                        n_infeas_definite += 1
        assert n_false_conflict == 0 and n_infeas_no_conflict == 0 and n_infeas_definite == 0, (lbl, n_feas, n_false_conflict, n_infeas_no_conflict, n_infeas_definite)
        oracle_results[lbl] = {
            "grid_total": 4096,
            "feasible": n_feas,
            "false_conflicts": n_false_conflict,
            "infeasible_missed_conflicts": n_infeas_no_conflict,
            "infeasible_definite_rulings": n_infeas_definite,
        }
    assert oracle_results["1P_1R_0D_0H"]["feasible"] == 148
    assert oracle_results["1P_2R_0D_0H"]["feasible"] == 204
    assert oracle_results["2P_1R_1D_1H"]["feasible"] == 662

    # Exhaustive T=None oracle on 1P+1R (1,024 tuples)
    feas_tnone = _brute_force_feasible_tuples(1, 1, 0, 0, 0, include_t_none=True)
    pes_11 = _build_supply_entities(1, 1, 0, 0, 0)
    tnone_false_conf = 0
    tnone_missed_conf = 0
    for e_cnt in (1, 2, 3, 4):
        for cp in (0, 1, 2, None):
            for cr in (0, 1, 2, None):
                for cd in (0, 1, 2, None):
                    for ch in (0, 1, 2, None):
                        is_f = (e_cnt, None, cp, cr, cd, ch) in feas_tnone
                        hr_t = summarize_exposed_entry_sanitized({
                            "rcsb_id": "8TNN",
                            "rcsb_entry_container_identifiers": {"entry_id": "8TNN", "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
                            "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
                            "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
                            "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
                                "polymer_entity_count": e_cnt, "polymer_entity_instance_count": None,
                                "polymer_entity_instance_count_protein": cp, "polymer_entity_instance_count_RNA": cr,
                                "polymer_entity_instance_count_DNA": cd, "polymer_entity_instance_count_nucleic_acid_hybrid": ch, "polymer_monomer_count": None,
                            }}],
                            "polymer_entities": pes_11,
                        })
                        hc = len(hr_t["necessary_incompatibility_profile"]["ba1_conflict_reasons"]) > 0
                        if is_f and hc:
                            tnone_false_conf += 1
                        if (not is_f) and (not hc):
                            tnone_missed_conf += 1
    assert tnone_false_conf == 0 and tnone_missed_conf == 0

    # Explicit §222.2 counterexamples (1P+1R (2,2,2,None,0,0), 1P+2R (3,3,2,None,0,0), & 0P+1R+1O double-count (2,2,1,0,0,0))
    h_222_a = summarize_exposed_entry_sanitized({
        "rcsb_id": "8CE1",
        "rcsb_entry_container_identifiers": {"entry_id": "8CE1", "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
        "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
        "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
        "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
            "polymer_entity_count": 2, "polymer_entity_instance_count": 2,
            "polymer_entity_instance_count_protein": 2, "polymer_entity_instance_count_RNA": None,
            "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0, "polymer_monomer_count": None,
        }}],
        "polymer_entities": _build_supply_entities(1, 1, 0, 0, 0),
    })
    assert "BA1_ENTITY_COUNT_EXCEEDS_MAX_ASSIGNABLE_ENTITIES" in h_222_a["necessary_incompatibility_profile"]["ba1_conflict_reasons"]
    assert can_rule_out_ba1_collision_with_historical(c_same, h_222_a)[0] == "UNKNOWN"
    assert can_rule_out_ba1_collision_with_historical(_mk_cand_ba1("W" * 20, "CCCCAAAAGGGG"), h_222_a)[0] == "RULED_OUT"
    # Verify Track-2 end-to-end with 55 other entries ruled out + h_222_a gives 0 qualified (isolated UNKNOWN), NOT 1!
    e56_ce1 = json.loads(json.dumps(res_ok))
    e56_ce1["enriched_entries"][0] = {**h_222_a, "canonical_pdb_id": e56_ce1["enriched_entries"][0]["canonical_pdb_id"]}
    eval_ce1 = evaluate_dual_track_exposure_strict(
        [{"pdb_id": "9CE1", "aliases": [], "alias_metadata_resolved": True, "proven_ba1": c_same}],
        e56_ce1,
    )
    assert eval_ce1["track2_ledger56_desc_eligible"] == 0 and eval_ce1["per_candidate"][0]["track2_ledger56_desc_primary"] == "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER56"

    h_222_b = summarize_exposed_entry_sanitized({
        "rcsb_id": "8CE2",
        "rcsb_entry_container_identifiers": {"entry_id": "8CE2", "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2", "3"]},
        "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
        "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
        "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
            "polymer_entity_count": 3, "polymer_entity_instance_count": 3,
            "polymer_entity_instance_count_protein": 2, "polymer_entity_instance_count_RNA": None,
            "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0, "polymer_monomer_count": None,
        }}],
        "polymer_entities": _build_supply_entities(1, 2, 0, 0, 0),
    })
    assert "BA1_ENTITY_COUNT_EXCEEDS_MAX_ASSIGNABLE_ENTITIES" in h_222_b["necessary_incompatibility_profile"]["ba1_conflict_reasons"]
    assert can_rule_out_ba1_collision_with_historical(c_same, h_222_b)[0] == "UNKNOWN"

    # === §220.2.1 EXHAUSTIVE 216-CASE GRID TEST (partial null subtype residual lower bound!) ===
    grid_checked = 0
    grid_caught = 0
    vals = (0, 1, 2, None)
    for e_cnt in (1, 2, 3):
        for t_cnt in (1, 2, 3, 4):
            for cp in vals:
                for cr in vals:
                    for cd in vals:
                        for ch in vals:
                            subs = [x for x in (cp, cr, cd, ch) if x is not None]
                            if len(subs) == 4:
                                continue
                            k_sum = sum(subs)
                            k_pos = sum(1 for x in subs if x > 0)
                            if k_sum < t_cnt and k_pos == e_cnt:
                                grid_checked += 1
                                h_rec = summarize_exposed_entry_sanitized({
                                    "rcsb_id": "8GRD",
                                    "rcsb_entry_container_identifiers": {"entry_id": "8GRD", "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
                                    "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
                                    "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
                                    "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
                                        "polymer_entity_count": e_cnt, "polymer_entity_instance_count": t_cnt,
                                        "polymer_entity_instance_count_protein": cp, "polymer_entity_instance_count_RNA": cr,
                                        "polymer_entity_instance_count_DNA": cd, "polymer_entity_instance_count_nucleic_acid_hybrid": ch, "polymer_monomer_count": None,
                                    }}],
                                    "polymer_entities": [
                                        {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "V" * 20}},
                                        {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code_can": "GGGGAAAACCCC"}},
                                    ],
                                })
                                st_g, _ = can_rule_out_ba1_collision_with_historical(c_same, h_rec)
                                if "MIN_DISTINCT_ENTITIES_EXCEED_ENTITY_COUNT" in h_rec["necessary_incompatibility_profile"]["ba1_conflict_reasons"] and st_g == "UNKNOWN":
                                    grid_caught += 1
    assert grid_checked == 216 and grid_caught == 216, f"Grid mismatch: {grid_caught}/{grid_checked}"

    # === §220.2.2 EXACT COUNTEREXAMPLE: 1P+1R entry with BA1 (ent=2, tot=2, P=0, R=2, DNA=0, hyb=0) -> CONFLICT, NOT N1! ===
    h_ub = summarize_exposed_entry_sanitized({
        "rcsb_id": "8UB1",
        "rcsb_entry_container_identifiers": {"entry_id": "8UB1", "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
        "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
        "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
        "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
            "polymer_entity_count": 2, "polymer_entity_instance_count": 2,
            "polymer_entity_instance_count_protein": 0, "polymer_entity_instance_count_RNA": 2,
            "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0, "polymer_monomer_count": 24,
        }}],
        "polymer_entities": [
            {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "V" * 20}},
            {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code_can": "GGGGAAAACCCC"}},
        ],
    })
    assert "BA1_ENTITY_COUNT_EXCEEDS_MAX_ASSIGNABLE_ENTITIES" in h_ub["necessary_incompatibility_profile"]["ba1_conflict_reasons"]
    assert can_rule_out_ba1_collision_with_historical(c_same, h_ub)[0] == "UNKNOWN"
    # Independent valid N3 still rules out a candidate whose sequence is absent!
    assert can_rule_out_ba1_collision_with_historical(_mk_cand_ba1("W" * 20, "CCCCAAAAGGGG"), h_ub)[0] == "RULED_OUT"

    # Residual-instance unassignability: 1P+1R entry, BA1 (ent=2, tot=3, P=1, R=1, DNA=None, hyb=0) -> 1 residual instance, 0 DNA/other entities!
    h_res_un = summarize_exposed_entry_sanitized({
        "rcsb_id": "8RUN",
        "rcsb_entry_container_identifiers": {"entry_id": "8RUN", "assembly_ids": ["1"], "polymer_entity_ids": ["1", "2"]},
        "pdbx_database_status": {"status_code": "REL"}, "pdbx_database_PDB_obs_spr": None,
        "rcsb_accession_info": {"initial_release_date": "2025-01-01T00:00:00Z", "revision_date": "2025-01-01T00:00:00Z", "major_revision": 1, "minor_revision": 0},
        "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {
            "polymer_entity_count": 2, "polymer_entity_instance_count": 3,
            "polymer_entity_instance_count_protein": 1, "polymer_entity_instance_count_RNA": 1,
            "polymer_entity_instance_count_DNA": None, "polymer_entity_instance_count_nucleic_acid_hybrid": 0, "polymer_monomer_count": None,
        }}],
        "polymer_entities": [
            {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": "V" * 20}},
            {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code_can": "GGGGAAAACCCC"}},
        ],
    })
    assert "BA1_RESIDUAL_INSTANCES_UNASSIGNABLE_TO_ENTRY_ENTITIES" in h_res_un["necessary_incompatibility_profile"]["ba1_conflict_reasons"]
    assert can_rule_out_ba1_collision_with_historical(c_same, h_res_un)[0] == "UNKNOWN"

    # === §220.2.3: Write-interrupt access state (NEVER NO_REQUEST_SENT!) + missing candidate aliases rejected! ===
    cf_wi, _ = make_harness(lambda bi, rids: {"raise_on_request": OSError("broken pipe during write")})
    rf_wi = run_exposed56_enrichment(cf_wi, good_env, batches_56, ids_56_sha, base_al_map)
    assert rf_wi["posts_sent"] == 0 and rf_wi["public_sequence_source_access_state"] == "REQUEST_WRITE_INTERRUPTED_ACCESS_UNKNOWN"

    cf_pr, _ = make_harness(lambda bi, rids: {"raise_on_request": ConnectionRefusedError("refused")})
    rf_pr = run_exposed56_enrichment(cf_pr, good_env, batches_56, ids_56_sha, base_al_map)
    assert rf_pr["posts_sent"] == 0 and rf_pr["public_sequence_source_access_state"] == "NO_REQUEST_SENT_PROXY_REFUSED"

    cf_env, _ = make_harness(_ok_resp)
    rf_env = run_exposed56_enrichment(cf_env, {"HTTP_PROXY": ""}, batches_56, ids_56_sha, base_al_map)
    assert rf_env["attempts"] == 0 and rf_env["public_sequence_source_access_state"] == "NO_CONNECTION_ATTEMPTED_NOT_ACCESSED"

    miss_al_err = ""
    try:
        evaluate_dual_track_exposure_strict([{"pdb_id": "9X01", "alias_metadata_resolved": True, "proven_ba1": c_same}], res_ok)
    except EnrichSafeError as e:
        miss_al_err = e.code
    assert miss_al_err == "ERR_CANDIDATE_ALIASES_MISSING_OR_NOT_LIST"

    # Real 5s SIGALRM abort preserves http_status=200 & cleans timer
    prev_sig = signal.getsignal(signal.SIGALRM)
    cf_sa, _ = make_harness(lambda bi, rids: {**_ok_resp(bi, rids), "sleep_on_read": 5.0})
    rf_sa = run_exposed56_enrichment(cf_sa, good_env, batches_56, ids_56_sha, base_al_map, total_budget_s=0.15, arm_os_hard_watchdog=True)
    assert rf_sa["error_code"] == "ERR_WALLCLOCK_HARD_ABORT" and rf_sa["batches"][0]["http_status"] == 200
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0) and signal.getsignal(signal.SIGALRM) == prev_sig

    return {
        "schema": "phase5_card5_exposed56_enrichment_mock_audit_v4",
        "runtime": {"uid": uid, "gid": gid, "python": sys.version.split()[0], "network_hard_blocked": net_blocked},
        "pinned_56_source": {
            "ledger_sha256": PINNED_LEDGER_SHA256, "id_count": len(ids_56),
            "sorted_56_ids_sha256": ids_56_sha, "frozen_query_sha256": FROZEN_QUERY_SHA256,
            "batch_request_manifests": batch_manifests,
        },
        "codex1_220_2_regressions": {
            "partial_null_residual_grid_caught": f"{grid_caught}/{grid_checked}",
            "entity_upper_bound_1p1r_0p2r_conflict": h_ub["necessary_incompatibility_profile"]["ba1_conflict_reasons"],
            "entity_upper_bound_same_seq_unknown": can_rule_out_ba1_collision_with_historical(c_same, h_ub)[0],
            "entity_upper_bound_diff_seq_n3_ruled_out": can_rule_out_ba1_collision_with_historical(_mk_cand_ba1("W" * 20, "CCCCAAAAGGGG"), h_ub)[0],
            "residual_unassignable_conflict": h_res_un["necessary_incompatibility_profile"]["ba1_conflict_reasons"],
            "write_interrupt_access_state": rf_wi["public_sequence_source_access_state"],
            "proxy_refused_access_state": rf_pr["public_sequence_source_access_state"],
            "bad_env_access_state": rf_env["public_sequence_source_access_state"],
            "missing_candidate_aliases_rejected": miss_al_err,
            "four_layer_inventory_keys": sorted(res_ok["query_field_inventory_layers"].keys()),
        },
        "codex1_222_2_exact_oracle_regressions": {
            "brute_force_supply_oracles": oracle_results,
            "t_none_1p1r_1024_false_conflicts": tnone_false_conf,
            "t_none_1p1r_1024_missed_conflicts": tnone_missed_conf,
            "ce1_1p1r_2_2_2_null_0_0_conflict": h_222_a["necessary_incompatibility_profile"]["ba1_conflict_reasons"],
            "ce1_track2_ledger56_desc_eligible": eval_ce1["track2_ledger56_desc_eligible"],
            "ce1_diff_seq_n3_ruled_out": can_rule_out_ba1_collision_with_historical(_mk_cand_ba1("W" * 20, "CCCCAAAAGGGG"), h_222_a)[0],
            "ce2_1p2r_3_3_2_null_0_0_conflict": h_222_b["necessary_incompatibility_profile"]["ba1_conflict_reasons"],
        },
        "sigalrm_5s_abort_preserves_200": rf_sa["batches"][0]["http_status"],
        "ALL_TESTS_PASS": True,
    }


def run_live_enrich56(expected_script_sha256: str, expected_ledger_sha256: str, out_path: Path) -> Tuple[str, bool, str]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise EnrichSafeError("ERR_MUST_RUN_AS_NOBODY")
    actual_self_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    if actual_self_sha != expected_script_sha256.lower():
        raise EnrichSafeError("ERR_SCRIPT_SELF_SHA_MISMATCH")
    if out_path.exists() or out_path.is_symlink():
        raise EnrichSafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    if not out_path.parent.is_dir() or any(out_path.parent.iterdir()):
        raise EnrichSafeError("ERR_LIVE_OUTPUT_DIR_NOT_EMPTY_OR_MISSING")

    env_map = dict(os.environ)
    validate_proxy_environment(env_map)
    _, batches_56, ids_56_sha, _, base_al_map = load_pinned_56_ids_and_batches(PINNED_LEDGER_PATH, expected_ledger_sha256)

    report = run_exposed56_enrichment(
        conn_factory=http.client.HTTPSConnection, proxy_env=env_map,
        batches=batches_56, sorted_56_ids_sha256=ids_56_sha, base_aliases_by_id=base_al_map,
        total_budget_s=LOCKED_TOTAL_BUDGET_S, arm_os_hard_watchdog=True,
    )
    report["live_execution_metadata"] = {
        "uid": uid, "gid": gid, "python": sys.version.split()[0],
        "script_sha256": actual_self_sha, "proxy_host": LOCKED_PROXY_HOST,
        "proxy_port": LOCKED_PROXY_PORT, "tls_ca_certs_loaded": len(build_strict_tls_context().get_ca_certs()),
    }
    sha = write_json_atomic_verified(out_path, report)
    return sha, bool(report["overall_pass"]), str(report["error_code"])


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("ENRICH56_V4_ERROR:ERR_INVALID_CLI_ARGS", file=sys.stderr)
        sys.exit(2)


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("ENRICH56_V4_ERROR:ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY", file=sys.stderr)
        sys.exit(2)
    parser = _SafeArgumentParser(add_help=False)
    parser.add_argument("--mock_self_test", action="store_true")
    parser.add_argument("--run_enrich56_live", action="store_true")
    parser.add_argument("--confirm_exposed56_live_clash_only", action="store_true")
    parser.add_argument("--expected_script_sha256", type=str, default=None)
    parser.add_argument("--expected_ledger_sha256", type=str, default=PINNED_LEDGER_SHA256)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    try:
        if args.mock_self_test and args.run_enrich56_live:
            raise EnrichSafeError("ERR_MUTUALLY_EXCLUSIVE_MODES")
        if args.run_enrich56_live:
            if not args.confirm_exposed56_live_clash_only or not args.expected_script_sha256:
                raise EnrichSafeError("ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED")
            sha, ok, ec = run_live_enrich56(args.expected_script_sha256, args.expected_ledger_sha256, Path(args.out_json))
            if ok:
                print(f"ENRICH56_V4_LIVE_OK sha256={sha}")
                return
            print(f"ENRICH56_V4_LIVE_FAILED code={ec} sha256={sha}", file=sys.stderr)
            sys.exit(1)
        if args.mock_self_test:
            res = run_mock_self_test()
            sha = write_json_atomic_verified(Path(args.out_json), res)
            print(f"ENRICH56_V4_MOCK_OK sha256={sha}")
            return
        raise EnrichSafeError("ERR_NO_MODE_SELECTED")
    except EnrichSafeError as e:
        print(f"ENRICH56_V4_ERROR:{e.code}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
