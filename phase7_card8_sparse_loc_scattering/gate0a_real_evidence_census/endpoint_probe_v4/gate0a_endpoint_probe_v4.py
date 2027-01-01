#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Strictly Bounded, Pure-Introspection &
Partial-Delivery-Accounted Endpoint Probe V4 (`gate0a_endpoint_probe_v4.py`).

Closes 100% of Codex #1 `§417.3` while preserving `v1`/`v2`/`v3` untouched:
  1. Pure GraphQL `__type` introspection (`CoreEntry`, `CoreAssembly`,
     `CorePolymerEntityInstanceContainerIdentifiers`) — ZERO PDB entries, ZERO sequences,
     ZERO associations, ZERO business data!
  2. Strict 4-state `identity_status` enum (`VERIFIED_EXACT`, `UNVERIFIED_NO_ECHO`,
     `MISMATCH`, `UNVERIFIED_PARSE_OR_TRUNCATED`) — NEVER falsely marks empty lists,
     non-echoing lists, wrong/mixed IDs, integer lists, empty dicts, or error dicts as
     verified (`§417.3` #1).
  3. Segmented partial-delivery accounting (`§417.3` #2): `_read_bounded_exact` fills a
     caller-owned `bytearray` chunk-by-chunk, so if `resp.read(rem)` raises mid-stream
     (e.g. after `701 B`), the receipt faithfully records `bytes_delivered = 701`,
     `body_read_status = "READ_PARTIAL_INTERRUPTED"`, `read_completeness =
     "PARTIAL_INTERRUPTED_ON_ERROR"`, `read_sha256 = sha256(partial)`, and `schema_summary = None`.
  4. Two selectable groups via `--probe-names`:
     - Group A (3 zero-body `HEAD`s, `0 B` read): SASBDB `molecular_type/rna`,
       `molecular_type/complex`, `codes/type/rna`.
     - Group B (3 minimal-disclosure fixed-allowlist schema checks): pure RCSB GraphQL
       `__type` introspection (`0` PDBs) + `SASBDB` `summary/SASDA52.json/` (`6,319 B`,
       proven `200 OK` in `v3`) + `SASBDB` `codes/uniprot/P00698.json/` (`1,321 B`, proven
       `200 OK` in `v3`). ZERO string values or dynamic/unlisted keys ever enter output.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import json
import os
import platform
import re
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

PROBE_SCHEMA = "phase7_card8_gate0a_endpoint_probe_v4"
MAX_PROBE_REQUESTS = 6
MAX_READ_BYTES = 65536
DEFAULT_WALL_S = 60.0
DEFAULT_TIMEOUT_S = 15.0

ALLOWED_HOSTS = frozenset({"www.sasbdb.org", "data.rcsb.org"})
ALLOWED_METHODS = frozenset({"HEAD", "GET", "POST"})
ALLOWED_HTTP_ALLOW_TOKENS = frozenset({"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"})

FORBIDDEN_POST_CUTOFF_RE = re.compile(r"(2025-(?:0[7-9]|1[0-2])|2026-\d\d|2027-\d\d)")
MEDIA_TYPE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+$")
STATIC_REDIRECT_ROUTE_RE = re.compile(r"^/rest-api/(?:v[0-9]+/)?[a-z_./-]{0,80}(?:\?format=json)?$")

# Pure GraphQL type-system introspection query (ZERO PDB entries, ZERO business records!)
RCSB_GQL_TYPE_INTROSPECT_QUERY = (
    "query { "
    'e: __type(name: "CoreEntry") { name fields { name } } '
    'a: __type(name: "CoreAssembly") { name fields { name } } '
    'p: __type(name: "CorePolymerEntityInstanceContainerIdentifiers") { name fields { name } } '
    "}"
)

INTROSPECT_EXPECTED_FIELDS: Dict[str, frozenset] = {
    "CoreEntry": frozenset({
        "rcsb_id", "rcsb_accession_info", "exptl", "rcsb_entry_info",
        "rcsb_primary_citation", "pdbx_database_related", "pdbx_database_PDB_obs_spr",
        "assemblies", "polymer_entities", "branched_entities", "nonpolymer_entities",
    }),
    "CoreAssembly": frozenset({
        "rcsb_assembly_container_identifiers", "rcsb_assembly_info", "pdbx_struct_assembly_gen",
        "polymer_entity_instances", "nonpolymer_entity_instances", "branched_entity_instances",
    }),
    "CorePolymerEntityInstanceContainerIdentifiers": frozenset({
        "entity_id", "asym_id", "auth_asym_id", "entry_id",
    }),
}

SASBDB_TOP_KEY_ALLOWLIST = frozenset({
    "code", "title", "status", "experiment_type", "exp_type", "radiation_type",
    "pdbs", "pdb_ids", "pdb", "related_entries", "uniprot", "uniprot_ids",
    "publications", "publication", "dois", "pmids", "doi", "pubmed_id",
    "molecules", "molecule_types", "molecular_type", "entities", "macromolecules",
    "experimental_data", "data", "models", "fits", "summary",
    "q_min", "q_max", "s_min", "s_max", "rg", "dmax", "i0", "mw", "porod_volume",
    "release_date", "deposition_date", "url", "cif_url", "p_of_r", "guinier",
    "error", "detail",
})
SASBDB_SUB_KEY_ALLOWLIST = frozenset({
    "id", "code", "name", "type", "molecule_type", "molecular_type", "pdb_id", "pdb", "chain",
    "uniprot", "uniprot_id", "uniprot_accession", "accession",
    "doi", "pmid", "pubmed_id", "pubmed", "title", "year",
    "q_min", "q_max", "s_min", "s_max", "rg", "dmax", "units", "experiment_type",
})

FIXED_PROBE_PLAN: Tuple[Dict[str, Any], ...] = (
    # Group A: 3 zero-body HEAD status checks (0 B body read!)
    {"name": "sasbdb_molecular_type_rna_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/codes/molecular_type/rna.json/", "json_body": None, "schema_kind": None},
    {"name": "sasbdb_molecular_type_complex_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/codes/molecular_type/complex.json/", "json_body": None, "schema_kind": None},
    {"name": "sasbdb_codes_type_rna_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/codes/type/rna.json/", "json_body": None, "schema_kind": None},
    # Group B: 3 minimal-disclosure fixed-allowlist schema checks (pure GraphQL introspection + 2 v3-proven SASBDB 200 OK endpoints)
    {"name": "rcsb_gql_type_introspect_post", "group": "B_SCHEMA_ONLY", "category": "RCSB_GQL_TYPE_INTROSPECTION", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"query": RCSB_GQL_TYPE_INTROSPECT_QUERY}, "schema_kind": "RCSB_INTROSPECT"},
    {"name": "sasbdb_summary_sasda52_schema_get", "group": "B_SCHEMA_ONLY", "category": "SASBDB_SINGLE_SCHEMA", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/summary/SASDA52.json/", "json_body": None, "schema_kind": "SASBDB_SASDA52"},
    {"name": "sasbdb_uniprot_p00698_schema_get", "group": "B_SCHEMA_ONLY", "category": "SASBDB_UNIPROT_SCHEMA", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/codes/uniprot/P00698.json/", "json_body": None, "schema_kind": "SASBDB_UNIPROT_P00698"},
)


def _canon_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_json_strict_no_dup(raw: bytes) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"ERR_DUP_JSON_KEY:{k}")
            out[k] = v
        return out

    def _no_const(s: str) -> Any:
        raise ValueError(f"ERR_NONFINITE_JSON:{s}")

    return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_no_dup, parse_constant=_no_const)


def _write_immutable_excl_json(path: Path, obj: Dict[str, Any]) -> str:
    raw = _canon_bytes(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o444)
    return _sha256_bytes(raw)


def _verify_bootstrap_env(mode: str) -> Dict[str, Any]:
    real_exe = os.path.realpath(sys.executable)
    if real_exe != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(f"ERR_BAD_PYTHON_EXECUTABLE:{real_exe}")
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError("ERR_BAD_PYTHON_FLAGS:require_-I_-B")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("ERR_CUDA_NOT_HIDDEN")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(k) != "1":
            raise RuntimeError(f"ERR_THREAD_ENV_NOT_ONE:{k}")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("ERR_HF_HUB_OFFLINE_NOT_ONE")
    uid, euid, gid, egid = os.getuid(), os.geteuid(), os.getgid(), os.getegid()
    groups = sorted(os.getgroups())
    if (uid, euid, gid, egid) == (0, 0, 0, 0):
        role = "root_controller"
    elif (uid, euid, gid, egid) == (65534, 65534, 65534, 65534) and groups == []:
        role = "unprivileged_nobody"
    else:
        raise RuntimeError(f"ERR_UNEXPECTED_UID_IDENTITY:{uid}:{gid}:{groups}")
    return {
        "mode": mode, "python_executable": real_exe, "python_version": sys.version.split()[0],
        "platform": platform.platform(), "role": role, "uid": uid, "gid": gid, "groups": groups,
        "sys_flags_isolated": bool(sys.flags.isolated),
        "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
    }


def _install_seccomp_deny() -> Dict[str, Any]:
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]; lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]; lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]; lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]; lib.seccomp_release.restype = None
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]; lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("ERR_SECCOMP_INIT_FAILED")
    denied: List[str] = []
    try:
        for name in ("socket", "connect", "sendto", "sendmsg", "sendmmsg", "io_uring_setup"):
            nr = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if nr >= 0:
                if lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0) != 0:
                    raise RuntimeError(f"ERR_SECCOMP_RULE:{name}")
                denied.append(name)
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("ERR_SECCOMP_LOAD_FAILED")
    finally:
        lib.seccomp_release(ctx)
    probes: Dict[str, Any] = {}
    for label, fam in (("AF_INET", socket.AF_INET), ("AF_INET6", socket.AF_INET6)):
        try:
            s = socket.socket(fam, socket.SOCK_STREAM); s.close()
            probes[label] = {"blocked_eperm": False, "errno": None}
        except OSError as exc:
            probes[label] = {"blocked_eperm": (exc.errno == errno.EPERM), "errno": exc.errno}
    if not all(v["blocked_eperm"] for v in probes.values()):
        raise RuntimeError(f"ERR_SECCOMP_PROBE_FAILED:{probes}")
    return {"installed": True, "denied_syscalls": denied, "probes": probes}


def _verify_clash_env_and_tcp(*, probe_tcp: bool = True) -> Dict[str, str]:
    for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        if os.environ.get(pk) != "http://127.0.0.1:7890":
            raise RuntimeError(f"ERR_CLASH_PROXY_REQUIRED:{pk}")
    for sk in ("all_proxy", "ALL_PROXY"):
        val = os.environ.get(sk)
        if val is not None and val != "socks5h://127.0.0.1:7891":
            raise RuntimeError(f"ERR_CLASH_BAD_SOCKS_PROXY:{sk}")
    allowed_np = frozenset({"localhost", "127.0.0.1", "::1"})
    for nk in ("no_proxy", "NO_PROXY"):
        nv = os.environ.get(nk)
        if nv:
            toks = {t.strip().lower() for t in nv.split(",") if t.strip()}
            if not toks.issubset(allowed_np):
                raise RuntimeError(f"ERR_CLASH_FORBIDDEN_NO_PROXY:{nk}")
    if probe_tcp:
        try:
            with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
                pass
        except OSError as exc:
            raise RuntimeError("ERR_CLASH_PROXY_UNREACHABLE") from exc
    return {"http_proxy": "http://127.0.0.1:7890", "socks5": "socks5h://127.0.0.1:7891"}


def _is_local_proxy_conn_error(exc: BaseException) -> bool:
    stack: List[Any] = [exc]
    seen: Set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, OSError) and getattr(cur, "errno", None) in (
            errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH,
        ):
            return True
        if isinstance(cur, BaseException):
            for nxt in (getattr(cur, "reason", None), cur.__cause__, cur.__context__):
                if nxt is not None:
                    stack.append(nxt)
            for arg in getattr(cur, "args", ()):
                if isinstance(arg, BaseException):
                    stack.append(arg)
    return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


def _validate_probe_item(item: Dict[str, Any]) -> Tuple[str, str, Optional[bytes], Optional[str]]:
    url = str(item["url"])
    method = str(item["method"]).upper()
    skind = item.get("schema_kind")
    if method not in ALLOWED_METHODS:
        raise RuntimeError(f"ERR_PROBE_BAD_METHOD:{method}")
    if method == "HEAD" and skind is not None:
        raise RuntimeError("ERR_PROBE_HEAD_MUST_NOT_READ_BODY")
    pr = urllib.parse.urlparse(url)
    if pr.scheme != "https" or (pr.hostname or "").lower() not in ALLOWED_HOSTS:
        raise RuntimeError(f"ERR_PROBE_HOST_OR_SCHEME_FORBIDDEN:{item.get('name')}")
    if FORBIDDEN_POST_CUTOFF_RE.search(url):
        raise RuntimeError(f"ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN_URL:{item.get('name')}")
    body_obj = item.get("json_body")
    body_bytes: Optional[bytes] = None
    if body_obj is not None:
        body_bytes = _canon_bytes(body_obj)
        if FORBIDDEN_POST_CUTOFF_RE.search(body_bytes.decode("utf-8")):
            raise RuntimeError(f"ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN_BODY:{item.get('name')}")
    return url, method, body_bytes, (str(skind) if skind is not None else None)


def select_probe_plan(selected_names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    by_name = {it["name"]: dict(it) for it in FIXED_PROBE_PLAN}
    if selected_names is None or len(selected_names) == 0:
        plan = [dict(it) for it in FIXED_PROBE_PLAN]
    else:
        seen: Set[str] = set()
        plan = []
        for nm in selected_names:
            if nm not in by_name or nm in seen:
                raise RuntimeError(f"ERR_PROBE_INVALID_OR_DUP_NAME:{nm}")
            seen.add(nm)
            plan.append(by_name[nm])
    if len(plan) == 0 or len(plan) > MAX_PROBE_REQUESTS:
        raise RuntimeError(f"ERR_PROBE_BAD_PLAN_LEN:{len(plan)}")
    for it in plan:
        _validate_probe_item(it)
    return plan


def _prim_type(v: Any) -> str:
    if v is None: return "null"
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    return "other"


def _sanitize_media_type(raw_ct: Optional[str]) -> str:
    if not raw_ct: return "ABSENT"
    mt = str(raw_ct).split(";")[0].strip().lower()
    return mt if MEDIA_TYPE_RE.fullmatch(mt) else "NON_STANDARD_REDACTED"


def _sanitize_content_length(raw_cl: Optional[str]) -> Optional[int]:
    if raw_cl is None: return None
    s = str(raw_cl).strip()
    return int(s) if s.isdigit() else None


def _sanitize_allow(raw_allow: Optional[str]) -> Optional[List[str]]:
    if not raw_allow: return None
    return sorted({t.strip().upper() for t in str(raw_allow).split(",") if t.strip().upper() in ALLOWED_HTTP_ALLOW_TOKENS})


def _sanitize_redirect_location(raw_loc: Optional[str]) -> Dict[str, Any]:
    if not raw_loc:
        return {"has_location": False, "same_host_https": False, "static_route": None}
    pr = urllib.parse.urlparse(str(raw_loc).strip())
    same_host = (
        (pr.scheme == "" and pr.netloc == "")
        or (pr.scheme == "https" and (pr.hostname or "").lower() in ALLOWED_HOSTS and pr.port in (None, 443))
    )
    route = pr.path + (f"?{pr.query}" if pr.query else "")
    if same_host and STATIC_REDIRECT_ROUTE_RE.fullmatch(route) and not FORBIDDEN_POST_CUTOFF_RE.search(route):
        return {"has_location": True, "same_host_https": True, "static_route": route}
    return {"has_location": True, "same_host_https": bool(same_host), "static_route": "REDACTED_NON_STATIC_REDIRECT"}


def _read_bounded_exact(resp: Any, max_bytes: int, out_buf: bytearray) -> str:
    """
    Appends AT MOST `max_bytes` bytes into caller-owned `out_buf` (NEVER reads byte `max_bytes + 1`!).
    Because chunks are appended into `out_buf` as received, any mid-stream exception preserves
    exact partial bytes delivered and SHA-256 (`Codex #1 §417.3`).
    """
    eof_seen = False
    while len(out_buf) < max_bytes:
        rem = max_bytes - len(out_buf)
        chunk = resp.read(rem)
        if not chunk:
            eof_seen = True
            break
        if len(chunk) > rem:
            out_buf.extend(chunk[:rem])
            break
        out_buf.extend(chunk)
    if eof_seen and len(out_buf) < max_bytes:
        return "EOF_CONFIRMED_UNDER_CAP"
    return "AT_CAP_EOF_UNKNOWN"


def _allowlist_dict_types(d: Dict[str, Any], allowlist: frozenset) -> Tuple[Dict[str, str], int]:
    present = {k: _prim_type(d[k]) for k in sorted(d.keys()) if k in allowlist}
    n_unlisted = sum(1 for k in d.keys() if k not in allowlist)
    return present, n_unlisted


def _summarize_fixed_allowlist_schema(raw: bytes, completeness: str, media_type: str, schema_kind: str) -> Dict[str, Any]:
    """
    Strict 4-state identity_status + fixed-allowlist structural schema summary (`§417.3`):
      - `identity_status` in {`VERIFIED_EXACT`, `UNVERIFIED_NO_ECHO`, `MISMATCH`, `UNVERIFIED_PARSE_OR_TRUNCATED`}
      - ZERO string values, ZERO unlisted/dynamic keys, ZERO error messages, ZERO raw text!
    """
    out: Dict[str, Any] = {
        "schema_kind": schema_kind,
        "bytes_delivered": len(raw),
        "read_completeness": completeness,
        "read_sha256": _sha256_bytes(raw),
        "parsed_strict_json": False,
        "top_type": None,
        "identity_status": "UNVERIFIED_PARSE_OR_TRUNCATED",
        "allowlisted_top_key_types": {},
        "n_unlisted_top_keys": None,
        "allowlisted_nested_key_types": {},
        "introspect_field_presence": None,
        "graphql_has_errors": None,
        "n_records_returned": None,
    }
    if completeness != "EOF_CONFIRMED_UNDER_CAP" or media_type != "application/json":
        return out
    try:
        obj = _load_json_strict_no_dup(raw)
    except Exception:
        return out
    out["parsed_strict_json"] = True
    out["top_type"] = _prim_type(obj)

    if schema_kind == "RCSB_INTROSPECT":
        if not isinstance(obj, dict):
            out["identity_status"] = "MISMATCH"
            return out
        out["graphql_has_errors"] = bool(obj.get("errors"))
        data = obj.get("data")
        if not isinstance(data, dict) or out["graphql_has_errors"]:
            out["identity_status"] = "MISMATCH"
            return out
        presence: Dict[str, Dict[str, bool]] = {}
        all_names_exact = True
        for alias, exp_tname in (("e", "CoreEntry"), ("a", "CoreAssembly"), ("p", "CorePolymerEntityInstanceContainerIdentifiers")):
            trec = data.get(alias)
            if not isinstance(trec, dict) or trec.get("name") != exp_tname or not isinstance(trec.get("fields"), list):
                all_names_exact = False
                continue
            fnames = {str(f.get("name")) for f in trec["fields"] if isinstance(f, dict) and isinstance(f.get("name"), str)}
            presence[exp_tname] = {fn: (fn in fnames) for fn in sorted(INTROSPECT_EXPECTED_FIELDS[exp_tname])}
        out["introspect_field_presence"] = presence
        out["n_records_returned"] = len(presence)
        out["identity_status"] = "VERIFIED_EXACT" if (all_names_exact and len(presence) == 3) else "MISMATCH"
        return out

    if schema_kind == "SASBDB_SASDA52":
        if isinstance(obj, dict):
            out["n_records_returned"] = 1
            pres, unl = _allowlist_dict_types(obj, SASBDB_TOP_KEY_ALLOWLIST)
            out["allowlisted_top_key_types"] = pres
            out["n_unlisted_top_keys"] = unl
            if "error" in obj or "detail" in obj:
                out["identity_status"] = "MISMATCH"
            elif "code" not in obj:
                out["identity_status"] = "UNVERIFIED_NO_ECHO"
            elif isinstance(obj["code"], str) and obj["code"].strip().upper() == "SASDA52":
                out["identity_status"] = "VERIFIED_EXACT"
            else:
                out["identity_status"] = "MISMATCH"
            nested: Dict[str, Dict[str, str]] = {}
            for nk in sorted(pres.keys()):
                nv = obj[nk]
                sub_d = nv[0] if (isinstance(nv, list) and nv and isinstance(nv[0], dict)) else (nv if isinstance(nv, dict) else None)
                if isinstance(sub_d, dict):
                    sp, _ = _allowlist_dict_types(sub_d, SASBDB_SUB_KEY_ALLOWLIST)
                    if sp:
                        nested[nk] = sp
            out["allowlisted_nested_key_types"] = nested
        elif isinstance(obj, list):
            out["n_records_returned"] = len(obj)
            out["identity_status"] = "UNVERIFIED_NO_ECHO" if len(obj) == 0 else "MISMATCH"
        else:
            out["identity_status"] = "MISMATCH"
        return out

    if schema_kind == "SASBDB_UNIPROT_P00698":
        if isinstance(obj, list):
            out["n_records_returned"] = len(obj)
            if len(obj) == 0:
                out["identity_status"] = "UNVERIFIED_NO_ECHO"
                return out
            elem_types = sorted({_prim_type(x) for x in obj})
            if elem_types != ["dict"]:
                out["allowlisted_top_key_types"] = {"_elem0_type": _prim_type(obj[0])}
                out["n_unlisted_top_keys"] = 0
                out["identity_status"] = "UNVERIFIED_NO_ECHO" if elem_types == ["str"] else "MISMATCH"
                return out
            pres, unl = _allowlist_dict_types(obj[0], SASBDB_TOP_KEY_ALLOWLIST)
            out["allowlisted_top_key_types"] = pres
            out["n_unlisted_top_keys"] = unl
            # Check every element in list for consistent echo of P00698 (if uniprot field exists)
            saw_uniprot_field = False
            any_mismatch = False
            for row in obj:
                if "error" in row or "detail" in row:
                    any_mismatch = True
                uv = row.get("uniprot") or row.get("uniprot_id") or row.get("uniprot_accession")
                if uv is not None:
                    saw_uniprot_field = True
                    if isinstance(uv, str):
                        if uv.strip().upper() != "P00698":
                            any_mismatch = True
                    elif isinstance(uv, list):
                        if "P00698" not in {str(x).strip().upper() for x in uv}:
                            any_mismatch = True
                    else:
                        any_mismatch = True
            if any_mismatch:
                out["identity_status"] = "MISMATCH"
            elif saw_uniprot_field:
                out["identity_status"] = "VERIFIED_EXACT"
            else:
                out["identity_status"] = "UNVERIFIED_NO_ECHO"
        elif isinstance(obj, dict):
            out["n_records_returned"] = 1
            pres, unl = _allowlist_dict_types(obj, SASBDB_TOP_KEY_ALLOWLIST)
            out["allowlisted_top_key_types"] = pres
            out["n_unlisted_top_keys"] = unl
            out["identity_status"] = "MISMATCH" if ("error" in obj or "detail" in obj) else "UNVERIFIED_NO_ECHO"
        else:
            out["identity_status"] = "MISMATCH"
        return out

    return out


def execute_probe_plan(
    *,
    plan: List[Dict[str, Any]],
    proxy_check_fn: Callable[..., Dict[str, str]] = _verify_clash_env_and_tcp,
    opener_open_fn: Optional[Callable[..., Any]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    max_wall_s: float = DEFAULT_WALL_S,
) -> Dict[str, Any]:
    t0 = float(clock_fn())
    deadline = t0 + float(max_wall_s)
    proxy_hard_stopped = False
    wall_exceeded = False
    init_error_category: Optional[str] = None
    try:
        proxy_check_fn(probe_tcp=True)
    except Exception:
        init_error_category = "CLASH_PROXY_INIT_UNAVAILABLE"
        proxy_hard_stopped = True
    if not proxy_hard_stopped and float(clock_fn()) >= deadline:
        init_error_category = "WALL_TIME_EXCEEDED_DURING_INIT"
        wall_exceeded = True

    if opener_open_fn is None:
        ctx = ssl.create_default_context()
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}),
            urllib.request.HTTPHandler(),
            urllib.request.HTTPSHandler(context=ctx),
            _NoRedirectHandler(),
        )
        open_call = opener.open
    else:
        open_call = opener_open_fn

    results: List[Dict[str, Any]] = []
    n_sent = 0
    n_observed_http = 0
    n_transport_failed = 0
    n_skipped = 0
    for item in plan:
        url, method, body_bytes, skind = _validate_probe_item(item)
        req_sha = _sha256_bytes(_canon_bytes({"name": item["name"], "method": method, "url": url, "body_sha256": (_sha256_bytes(body_bytes) if body_bytes is not None else None)}))
        if proxy_hard_stopped or wall_exceeded or float(clock_fn()) >= deadline or n_sent >= MAX_PROBE_REQUESTS:
            if float(clock_fn()) >= deadline:
                wall_exceeded = True
            n_skipped += 1
            results.append({
                "name": item["name"], "group": item["group"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "outcome": "SKIPPED_ABORTED",
                "http_status": None, "error_category": ("PROXY_HARD_STOPPED" if proxy_hard_stopped else "WALL_TIME_EXCEEDED"),
                "bytes_delivered": 0, "body_read_status": "NOT_READ", "read_completeness": "NOT_READ",
                "read_sha256": None, "schema_summary": None,
            })
            continue

        rem = deadline - float(clock_fn())
        eff_to = min(DEFAULT_TIMEOUT_S, rem)
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-EndpointProbe/4.0"}
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        n_sent += 1
        t_req_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        partial_buf = bytearray()
        obs_status: Optional[int] = None
        obs_mt: Optional[str] = None
        obs_cl: Optional[int] = None
        obs_allow: Optional[List[str]] = None
        obs_redir: Dict[str, Any] = {"has_location": False, "same_host_https": False, "static_route": None}
        try:
            with open_call(req, timeout=eff_to) as resp:
                obs_status = int(getattr(resp, "status", 200))
                obs_mt = _sanitize_media_type(resp.headers.get("Content-Type"))
                obs_cl = _sanitize_content_length(resp.headers.get("Content-Length"))
                obs_allow = _sanitize_allow(resp.headers.get("Allow"))
                obs_redir = _sanitize_redirect_location(resp.headers.get("Location"))
                if skind is not None:
                    comp = _read_bounded_exact(resp, MAX_READ_BYTES, partial_buf)
                    raw_b = bytes(partial_buf)
                    s_sum = _summarize_fixed_allowlist_schema(raw_b, comp, obs_mt, skind)
                    b_deliv = s_sum["bytes_delivered"]
                    b_stat = "READ_NONEMPTY" if b_deliv > 0 else "READ_EMPTY"
                    r_sha = s_sum["read_sha256"]
                else:
                    s_sum = None
                    comp = "NOT_READ_HEAD_ONLY"
                    b_deliv = 0
                    b_stat = "NOT_READ"
                    r_sha = None
                over = float(clock_fn()) > deadline
                if over:
                    wall_exceeded = True
                n_observed_http += 1
                results.append({
                    "name": item["name"], "group": item["group"], "category": item["category"], "method": method,
                    "request_sha256": req_sha, "utc": t_req_utc,
                    "outcome": ("OBSERVED_HTTP_LATE_OVER_DEADLINE" if over else "OBSERVED_HTTP"),
                    "http_status": obs_status, "media_type": obs_mt, "content_length_header": obs_cl,
                    "allow_methods": obs_allow, "redirect": obs_redir,
                    "error_category": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over else None),
                    "bytes_delivered": b_deliv, "body_read_status": b_stat,
                    "read_completeness": comp, "read_sha256": r_sha,
                    "schema_summary": s_sum,
                })
        except urllib.error.HTTPError as he:
            hdrs = getattr(he, "headers", None)
            mt = _sanitize_media_type(hdrs.get("Content-Type") if hdrs else None)
            cl = _sanitize_content_length(hdrs.get("Content-Length") if hdrs else None)
            allow = _sanitize_allow(hdrs.get("Allow") if hdrs else None)
            redir = _sanitize_redirect_location(hdrs.get("Location") if hdrs else None)
            over = float(clock_fn()) > deadline
            if over:
                wall_exceeded = True
            n_observed_http += 1
            results.append({
                "name": item["name"], "group": item["group"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": ("OBSERVED_HTTP_ERROR_LATE_OVER_DEADLINE" if over else "OBSERVED_HTTP_STATUS"),
                "http_status": int(he.code), "media_type": mt, "content_length_header": cl,
                "allow_methods": allow, "redirect": redir,
                "error_category": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over else f"REMOTE_HTTP_{int(he.code)}"),
                "bytes_delivered": 0, "body_read_status": "NOT_READ",
                "read_completeness": "NOT_READ", "read_sha256": None,
                "schema_summary": None,
            })
        except Exception as exc:
            n_transport_failed += 1
            if _is_local_proxy_conn_error(exc):
                proxy_hard_stopped = True
                ecat = "CLASH_PROXY_CONNECTION_REFUSED"
            else:
                try:
                    proxy_check_fn(probe_tcp=True)
                    ecat = "TRANSPORT_ERROR_PROXY_ALIVE"
                except Exception:
                    proxy_hard_stopped = True
                    ecat = "CLASH_PROXY_UNREACHABLE_AFTER_TRANSPORT_ERROR"
            if float(clock_fn()) > deadline:
                wall_exceeded = True
            # Preserve exact partial delivered bytes & prefix SHA-256 on mid-stream error (`§417.3 #2`)!
            part_n = len(partial_buf)
            results.append({
                "name": item["name"], "group": item["group"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": "TRANSPORT_FAILURE",
                "http_status": obs_status, "media_type": obs_mt, "content_length_header": obs_cl,
                "allow_methods": obs_allow, "redirect": obs_redir,
                "error_category": ecat,
                "bytes_delivered": part_n,
                "body_read_status": ("READ_PARTIAL_INTERRUPTED" if part_n > 0 else "NOT_READ"),
                "read_completeness": ("PARTIAL_INTERRUPTED_ON_ERROR" if part_n > 0 else "NOT_READ"),
                "read_sha256": (_sha256_bytes(bytes(partial_buf)) if part_n > 0 else None),
                "schema_summary": None,
            })

    incomplete_or_aborted = bool(
        proxy_hard_stopped or wall_exceeded or init_error_category is not None
        or n_skipped > 0 or n_transport_failed > 0 or n_observed_http != len(plan)
    )
    return {
        "schema": PROBE_SCHEMA,
        "selected_names": [it["name"] for it in plan],
        "plan_sha256": _sha256_bytes(_canon_bytes(plan)),
        "n_planned": len(plan),
        "n_sent": n_sent,
        "n_observed_http": n_observed_http,
        "n_transport_failed": n_transport_failed,
        "n_skipped": n_skipped,
        "max_read_bytes": MAX_READ_BYTES,
        "init_error_category": init_error_category,
        "proxy_hard_stopped": proxy_hard_stopped,
        "wall_exceeded": wall_exceeded,
        "probe_run_outcome": ("COMPLETED_WITH_ABORT_OR_ERROR" if incomplete_or_aborted else "COMPLETED_ALL_OBSERVED"),
        "results": results,
    }


def verify_probe_receipt(out_obj: Dict[str, Any], *, expected_plan: List[Dict[str, Any]]) -> Tuple[str, str]:
    if not isinstance(out_obj, dict) or not isinstance(out_obj.get("probe_payload"), dict):
        raise RuntimeError("ERR_PROBE_RECEIPT_BAD_STRUCTURE")
    pl = out_obj["probe_payload"]
    calc_sha = _sha256_bytes(_canon_bytes(pl))
    if out_obj.get("probe_payload_sha256") != calc_sha:
        raise RuntimeError("ERR_PROBE_RECEIPT_SHA_MISMATCH")
    if pl.get("schema") != PROBE_SCHEMA:
        raise RuntimeError("ERR_PROBE_RECEIPT_BAD_SCHEMA")
    exp_names = [it["name"] for it in expected_plan]
    if pl.get("selected_names") != exp_names or pl.get("plan_sha256") != _sha256_bytes(_canon_bytes(expected_plan)):
        raise RuntimeError("ERR_PROBE_RECEIPT_PLAN_MISMATCH")
    n_p = pl.get("n_planned"); n_s = pl.get("n_sent"); n_o = pl.get("n_observed_http")
    n_t = pl.get("n_transport_failed"); n_k = pl.get("n_skipped")
    res = pl.get("results")
    if not isinstance(res, list) or len(res) != len(expected_plan):
        raise RuntimeError("ERR_PROBE_RECEIPT_LEN_MISMATCH")
    if n_p != len(expected_plan) or n_s + n_k != n_p or n_o + n_t != n_s or n_s > MAX_PROBE_REQUESTS:
        raise RuntimeError("ERR_PROBE_RECEIPT_CONSERVATION_FAILED")
    for idx_i, (r, exp_it) in enumerate(zip(res, expected_plan)):
        if r.get("name") != exp_it["name"] or r.get("method") != exp_it["method"]:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_ROW_ORDER_MISMATCH:{idx_i}")
        bd = r.get("bytes_delivered")
        if not isinstance(bd, int) or isinstance(bd, bool) or bd < 0 or bd > MAX_READ_BYTES:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_BYTES_EXCEEDED:{bd}")
        if r.get("method") == "HEAD" and bd != 0:
            raise RuntimeError("ERR_PROBE_RECEIPT_HEAD_NONZERO_BYTES")
        if any(badk in r for badk in ("preview_utf8_512", "error_preview_512", "raw_text")):
            raise RuntimeError("ERR_PROBE_RECEIPT_FORBIDDEN_PREVIEW_KEY")
    incomplete = bool(
        pl.get("proxy_hard_stopped") or pl.get("wall_exceeded") or pl.get("init_error_category") is not None
        or n_k > 0 or n_t > 0 or n_o != n_p
    )
    if incomplete:
        if pl.get("probe_run_outcome") != "COMPLETED_WITH_ABORT_OR_ERROR":
            raise RuntimeError("ERR_PROBE_RECEIPT_ABORT_OUTCOME_MISMATCH")
        return "COMPLETED_WITH_ABORT_OR_ERROR", calc_sha
    if pl.get("probe_run_outcome") != "COMPLETED_ALL_OBSERVED":
        raise RuntimeError("ERR_PROBE_RECEIPT_OK_OUTCOME_MISMATCH")
    return "COMPLETED_ONCE_VERIFIED", calc_sha


def run_offline_ut(out_json: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    plan_all = select_probe_plan()
    plan_a = select_probe_plan([it["name"] for it in plan_all if it["group"] == "A_HEAD_ONLY"])
    plan_b = select_probe_plan([it["name"] for it in plan_all if it["group"] == "B_SCHEMA_ONLY"])

    sent_u = "SECRET_SENTINEL_UPPER_999"
    sent_l = "/rest-api/secret_leak_path/"

    class _MockResp:
        def __init__(self, body: bytes, status: int = 200, headers: Optional[Dict[str, str]] = None) -> None:
            self._buf = io.BytesIO(body); self.status = status
            self.headers = headers or {"Content-Type": "application/json; charset=utf-8"}
        def read(self, n: int = -1) -> bytes: return self._buf.read(n)
        def __enter__(self) -> "_MockResp": return self
        def __exit__(self, *a: Any) -> None: pass

    # 1. Full 6-item happy path + zero-leakage check + introspection verification
    def _op_ok(req: Any, timeout: float = 15.0) -> Any:
        u = req.full_url
        if req.get_method() == "HEAD":
            return _MockResp(b"", status=200, headers={"Content-Type": "application/json", "Content-Length": "512", "Allow": "GET, OPTIONS"})
        if "graphql" in u:
            return _MockResp(json.dumps({
                "data": {
                    "e": {"name": "CoreEntry", "fields": [{"name": "rcsb_id"}, {"name": "exptl"}, {"name": "pdbx_database_related"}, {"name": sent_l}]},
                    "a": {"name": "CoreAssembly", "fields": [{"name": "pdbx_struct_assembly_gen"}, {"name": "branched_entity_instances"}]},
                    "p": {"name": "CorePolymerEntityInstanceContainerIdentifiers", "fields": [{"name": "entity_id"}, {"name": "asym_id"}, {"name": "auth_asym_id"}]},
                }
            }).encode())
        if "SASDA52" in u:
            return _MockResp(json.dumps({"code": "SASDA52", "experiment_type": sent_u, sent_l: 1, "molecules": [{"molecular_type": sent_u}]}).encode())
        if "P00698" in u:
            return _MockResp(json.dumps([{"code": "SASDA52", "uniprot": "P00698", sent_l: sent_u}]).encode())
        raise AssertionError(u)

    res_all = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ok, clock_fn=lambda: 0.0)
    out_s = _canon_bytes(res_all).decode("utf-8")
    ver_ok, _ = verify_probe_receipt({"probe_payload": res_all, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_all))}, expected_plan=plan_all)
    by_nm = {r["name"]: r for r in res_all["results"]}
    happy_and_redaction_ok = (
        ver_ok == "COMPLETED_ONCE_VERIFIED"
        and sent_u not in out_s and sent_l not in out_s
        and by_nm["rcsb_gql_type_introspect_post"]["schema_summary"]["identity_status"] == "VERIFIED_EXACT"
        and by_nm["rcsb_gql_type_introspect_post"]["schema_summary"]["introspect_field_presence"]["CoreAssembly"]["branched_entity_instances"] is True
        and by_nm["sasbdb_summary_sasda52_schema_get"]["schema_summary"]["identity_status"] == "VERIFIED_EXACT"
        and by_nm["sasbdb_uniprot_p00698_schema_get"]["schema_summary"]["identity_status"] == "VERIFIED_EXACT"
    )

    # 2. All 6 identity counterexamples (`§417.3 #1`): NONE may be VERIFIED_EXACT!
    id_ce_statuses: List[str] = []
    for raw_obj, sk in (
        ([], "SASBDB_UNIPROT_P00698"),
        ([{"code": "SASDA52", "uniprot": "Q99999"}], "SASBDB_UNIPROT_P00698"),
        ([{"code": "SASDA52", "uniprot": "P00698"}, {"code": "SASDA53", "uniprot": "Q99999"}], "SASBDB_UNIPROT_P00698"),
        ([123, 456], "SASBDB_UNIPROT_P00698"),
        ({}, "SASBDB_SASDA52"),
        ({"error": "bad"}, "SASBDB_SASDA52"),
        ([{"code": "SASDA52"}], "SASBDB_UNIPROT_P00698"),  # no uniprot echo -> UNVERIFIED_NO_ECHO
    ):
        sm = _summarize_fixed_allowlist_schema(_canon_bytes(raw_obj), "EOF_CONFIRMED_UNDER_CAP", "application/json", sk)
        id_ce_statuses.append(sm["identity_status"])
    identity_ce_ok = (
        all(st != "VERIFIED_EXACT" for st in id_ce_statuses)
        and id_ce_statuses == ["UNVERIFIED_NO_ECHO", "MISMATCH", "MISMATCH", "MISMATCH", "UNVERIFIED_NO_ECHO", "MISMATCH", "UNVERIFIED_NO_ECHO"]
    )

    # 3. Partial-delivery 701 B + TimeoutError mid-stream (`§417.3 #2`): exact 701 B & prefix SHA-256 preserved!
    partial_701 = b'{"code":"SASDA52","pad":"' + (b"x" * (701 - 25))
    assert len(partial_701) == 701
    class _PartialCrashResp:
        def __init__(self) -> None:
            self.status = 200; self.headers = {"Content-Type": "application/json"}; self._step = 0
        def read(self, n: int = -1) -> bytes:
            self._step += 1
            if self._step == 1:
                return partial_701[:n]
            raise TimeoutError(sent_u)
        def __enter__(self) -> "_PartialCrashResp": return self
        def __exit__(self, *a: Any) -> None: pass
    plan_s52 = select_probe_plan(["sasbdb_summary_sasda52_schema_get"])
    res_p701 = execute_probe_plan(plan=plan_s52, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: _PartialCrashResp(), clock_fn=lambda: 0.0)
    st_p701, _ = verify_probe_receipt({"probe_payload": res_p701, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_p701))}, expected_plan=plan_s52)
    r0 = res_p701["results"][0]
    partial_701_ok = (
        st_p701 == "COMPLETED_WITH_ABORT_OR_ERROR"
        and res_p701["n_transport_failed"] == 1 and res_p701["n_observed_http"] == 0
        and r0["bytes_delivered"] == 701
        and r0["body_read_status"] == "READ_PARTIAL_INTERRUPTED"
        and r0["read_completeness"] == "PARTIAL_INTERRUPTED_ON_ERROR"
        and r0["read_sha256"] == _sha256_bytes(partial_701)
        and r0["schema_summary"] is None
        and sent_u not in _canon_bytes(res_p701).decode("utf-8")
    )

    all_pass = bool(happy_and_redaction_ok and identity_ce_ok and partial_701_ok)
    det = {
        "schema": f"{PROBE_SCHEMA}_offline_ut",
        "plan_all_len": len(plan_all), "plan_all_sha256": _sha256_bytes(_canon_bytes(plan_all)),
        "plan_a_len": len(plan_a), "plan_a_sha256": _sha256_bytes(_canon_bytes(plan_a)),
        "plan_b_len": len(plan_b), "plan_b_sha256": _sha256_bytes(_canon_bytes(plan_b)),
        "happy_and_redaction_ok": happy_and_redaction_ok,
        "identity_ce_ok": identity_ce_ok,
        "partial_701_ok": partial_701_ok,
        "all_pass": all_pass,
    }
    out = {
        "deterministic_payload": det,
        "det_payload_sha256": _sha256_bytes(_canon_bytes(det)),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "env": ctrl_env, "seccomp": seccomp_info},
    }
    _write_immutable_excl_json(out_json, out)
    print(f"ENDPOINT_PROBE_V4_OFFLINE_UT_DONE all_pass={all_pass} det_sha={out['det_payload_sha256']}")
    return 0 if all_pass else 1


def run_live_controller(
    lock_dir: Path,
    out_json: Path,
    auth_record: str,
    ctrl_env: Dict[str, Any],
    selected_names: Optional[List[str]] = None,
) -> int:
    if ctrl_env["role"] != "root_controller":
        raise RuntimeError("ERR_PROBE_LIVE_REQUIRES_ROOT")
    if not auth_record or len(auth_record.strip()) < 8:
        raise RuntimeError("ERR_PROBE_MISSING_AUTH_RECORD")
    script_p = Path(__file__).resolve()
    st = script_p.stat()
    if (st.st_uid, st.st_gid) != (0, 0) or stat.S_IMODE(st.st_mode) != 0o444:
        raise RuntimeError("ERR_PROBE_SCRIPT_MUST_BE_0444_ROOT")
    plan = select_probe_plan(selected_names)
    _verify_clash_env_and_tcp(probe_tcp=True)

    res_lock = lock_dir.resolve()
    res_out = out_json.resolve()
    if res_out.exists() or res_out.is_symlink():
        raise RuntimeError(f"ERR_PROBE_OUT_EXISTS:{res_out}")
    for fn in ("PROBE_START_LOCK.json", "PROBE_TERMINAL_STATE.json"):
        if (res_lock / fn).exists() or (res_lock / fn).is_symlink():
            raise RuntimeError(f"ERR_PROBE_LOCK_CONSUMED:{res_lock / fn}")

    res_lock.mkdir(parents=True, exist_ok=True)
    start_sha = _write_immutable_excl_json(
        res_lock / "PROBE_START_LOCK.json",
        {
            "schema": f"{PROBE_SCHEMA}_start_lock",
            "script_sha256": _sha256_file(script_p),
            "selected_names": [it["name"] for it in plan],
            "plan_sha256": _sha256_bytes(_canon_bytes(plan)),
            "auth_record": auth_record.strip(),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "out_json": str(res_out),
        },
    )

    out_dir = res_out.parent
    tmp_holder: Dict[str, Optional[Path]] = {"tw": None}
    term_state = "FAILED_HALTED"
    term_err: Optional[str] = None
    worker_rc: Optional[int] = None
    payload_sha: Optional[str] = None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chown(out_dir, 65534, 65534); os.chmod(out_dir, 0o755)
        tw = Path(tempfile.mkdtemp(prefix="card8_probe_v4_"))
        tmp_holder["tw"] = tw
        os.chown(tw, 65534, 65534); os.chmod(tw, 0o700)
        wenv = {
            "PATH": "/usr/bin:/bin", "HOME": str(tw), "TMPDIR": str(tw), "LC_ALL": "C",
            "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "http_proxy": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890",
            "HTTP_PROXY": "http://127.0.0.1:7890", "HTTPS_PROXY": "http://127.0.0.1:7890",
            "all_proxy": "socks5h://127.0.0.1:7891", "ALL_PROXY": "socks5h://127.0.0.1:7891",
            "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1",
        }
        cmd = [
            "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--",
            PROTENIX_PY, "-I", "-B", str(script_p),
            "--mode", "live_worker", "--out-json", str(res_out),
            "--probe-names", ",".join(it["name"] for it in plan),
        ]
        proc = subprocess.run(cmd, shell=False, env=wenv, capture_output=True, timeout=DEFAULT_WALL_S + 30.0, close_fds=True, check=False)
        worker_rc = int(proc.returncode)
        if not res_out.is_file():
            term_state = "FAILED_HALTED"; term_err = f"WORKER_NO_OUTPUT:rc={worker_rc}"
        else:
            rec_obj = _load_json_strict_no_dup(res_out.read_bytes())
            ver_st, payload_sha = verify_probe_receipt(rec_obj, expected_plan=plan)
            if ver_st == "COMPLETED_ONCE_VERIFIED" and worker_rc == 0:
                term_state = "COMPLETED_ONCE_VERIFIED"
            elif ver_st == "COMPLETED_WITH_ABORT_OR_ERROR" and worker_rc in (0, 3):
                term_state = "COMPLETED_WITH_ABORT_OR_ERROR"
            else:
                term_state = "FAILED_HALTED"; term_err = f"STATE_RC_MISMATCH:ver={ver_st},rc={worker_rc}"
    except subprocess.TimeoutExpired:
        term_state = "FAILED_HALTED"; term_err = "WORKER_SUPERVISOR_TIMEOUT"; worker_rc = 124
    except Exception as exc:
        term_state = "FAILED_HALTED"; term_err = f"CONTROLLER_EXCEPTION:{type(exc).__name__}"
    finally:
        if tmp_holder["tw"] is not None:
            shutil.rmtree(tmp_holder["tw"], ignore_errors=True)
        try:
            if out_dir.is_dir():
                os.chmod(out_dir, 0o555)
        except OSError:
            pass
        _write_immutable_excl_json(
            res_lock / "PROBE_TERMINAL_STATE.json",
            {
                "schema": f"{PROBE_SCHEMA}_terminal_state",
                "state": term_state,
                "error_category": term_err,
                "worker_returncode": worker_rc,
                "start_lock_sha256": start_sha,
                "receipt_file_sha256": (_sha256_file(res_out) if res_out.is_file() else None),
                "probe_payload_sha256": payload_sha,
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
    return 0 if term_state == "COMPLETED_ONCE_VERIFIED" else (3 if term_state == "COMPLETED_WITH_ABORT_OR_ERROR" else 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-Introspection & Partial-Delivery-Accounted Endpoint Probe V4")
    ap.add_argument("--mode", choices=["offline_ut", "live_probe", "live_worker"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--lock-dir", default=None)
    ap.add_argument("--auth-record", default=None)
    ap.add_argument("--probe-names", default=None)
    args = ap.parse_args()
    ctrl_env = _verify_bootstrap_env(args.mode)
    out_p = Path(args.out_json).resolve()
    sel = [s.strip() for s in args.probe_names.split(",") if s.strip()] if args.probe_names else None
    if args.mode == "offline_ut":
        seccomp_info = _install_seccomp_deny()
        return run_offline_ut(out_p, ctrl_env, seccomp_info)
    if args.mode == "live_worker":
        if ctrl_env["role"] != "unprivileged_nobody":
            raise RuntimeError("ERR_PROBE_WORKER_REQUIRES_NOBODY")
        plan = select_probe_plan(sel)
        res = execute_probe_plan(plan=plan)
        out = {
            "probe_payload": res,
            "probe_payload_sha256": _sha256_bytes(_canon_bytes(res)),
            "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "worker_env": ctrl_env},
        }
        _write_immutable_excl_json(out_p, out)
        return 0 if res["probe_run_outcome"] == "COMPLETED_ALL_OBSERVED" else 3
    if not args.lock_dir or not args.auth_record:
        raise RuntimeError("ERR_PROBE_LIVE_MISSING_ARGS")
    return run_live_controller(Path(args.lock_dir), out_p, args.auth_record, ctrl_env, selected_names=sel)


if __name__ == "__main__":
    raise SystemExit(main())
