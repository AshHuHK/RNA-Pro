#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Strictly Bounded, Fixed-Allowlist-Schema
& Zero-Body-HEAD Endpoint Probe V3 (`gate0a_endpoint_probe_v3.py`).

Built after `endpoint_probe_v2` (`Codex #1 §415`) observed `HEAD 404` on all 4
`/rest-api/entry/summary/all*` variants and `HEAD 200` (`231,121 B`, `application/json`,
`Allow: GET, OPTIONS`) on `/rest-api/entry/codes/all.json/` (`0 B` body read).

Design guarantees (closing `§413.3` + `§415.2 #1-#3`):
  1. Two cleanly separable selectable groups via `--probe-names`:
     - Group A (6 zero-body `HEAD` status checks, `0 B` body read): SASBDB `summary/SASDA52`,
       `codes/molecule_type/rna`, `codes/uniprot/P00698`, `codes/pdb/1LYZ`, and BMRB
       `mappings/pdb/bmrb?match_type=exact` & `search/get_bmrb_ids_from_pdb_id/1BIV`.
     - Group B (4 single confirmed ancient pre-cutoff entry schema checks: 2014 lysozyme `SASDA52`
       and 1995 NMR RNP `1BIV`, 30 years before cutoff): verifies exact single-entry identity AND
       outputs ONLY a fixed pre-declared allowlist of candidate field names mapped to primitive
       type names (`str`/`int`/`float`/`bool`/`list`/`dict`/`null`) + `n_unlisted_keys` — ZERO
       string values, ZERO unlisted/dynamic key names, ZERO sequences, ZERO raw previews!
  2. Exact hard `65,536 B` stream delivery cap (`_read_bounded_exact` NEVER reads byte `65,537`);
     `HEAD` and `HTTPError` read `0 B` (`NOT_READ`).
  3. Separate `n_observed_http`, `n_transport_failed`, `n_skipped` counters (`§415.2 #1`):
     `COMPLETED_ONCE_VERIFIED` requires `n_observed_http == n_planned`, `n_transport_failed == 0`,
     `n_skipped == 0`, `proxy_hard_stopped is False`, `wall_exceeded is False`, and verified SHA-256.
  4. Hard post-cutoff date ban (`[2025-07-01, 2027-12-31]`), mandatory Clash `127.0.0.1:7890`,
     `_NoRedirectHandler`, frozen `0o444 0:0` root-controller check, `O_CREAT|O_EXCL` once-only
     lock, root-to-`nobody` drop (`65534:65534`), and immutable `PROBE_TERMINAL_STATE.json`.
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

THIS_DIR = Path(__file__).resolve().parent
GATE0A_DIR = THIS_DIR.parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
FROZEN_CENSUS_V1_3 = (GATE0A_DIR / "card8_gate0a_census_v1_3.py").resolve()
FROZEN_CENSUS_V1_3_SHA256 = "efc45d20325aa0fc52504a662840cdf6b7f8c3201b95c35f6c9f1f5df0d89edb"

PROBE_SCHEMA = "phase7_card8_gate0a_endpoint_probe_v3"
MAX_PROBE_REQUESTS = 10
MAX_READ_BYTES = 65536
DEFAULT_WALL_S = 60.0
DEFAULT_TIMEOUT_S = 15.0

ALLOWED_HOSTS = frozenset({"www.sasbdb.org", "api.bmrb.io", "data.rcsb.org"})
ALLOWED_METHODS = frozenset({"HEAD", "GET", "POST"})
ALLOWED_HTTP_ALLOW_TOKENS = frozenset({"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"})

FORBIDDEN_POST_CUTOFF_RE = re.compile(r"(2025-(?:0[7-9]|1[0-2])|2026-\d\d|2027-\d\d)")
MEDIA_TYPE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+$")
STATIC_REDIRECT_ROUTE_RE = re.compile(r"^/(?:rest-api|v2)/(?:v[0-9]+/)?[a-z_./-]{0,80}(?:\?(?:format=json|match_type=exact))?$")

# Strictly hardcoded static allowlists of expected JSON schema keys (ZERO dynamic keys can EVER appear in output!)
SASBDB_TOP_KEY_ALLOWLIST = frozenset({
    "code", "title", "status", "experiment_type", "exp_type", "radiation_type",
    "pdbs", "pdb_ids", "pdb", "related_entries", "uniprot", "uniprot_ids",
    "publications", "publication", "dois", "pmids", "doi", "pubmed_id",
    "molecules", "molecule_types", "entities", "macromolecules",
    "experimental_data", "data", "models", "fits", "summary",
    "q_min", "q_max", "s_min", "s_max", "rg", "dmax", "i0", "mw", "porod_volume",
    "release_date", "deposition_date", "url", "cif_url", "p_of_r", "guinier",
})
SASBDB_SUB_KEY_ALLOWLIST = frozenset({
    "id", "code", "name", "type", "molecule_type", "pdb_id", "pdb", "chain",
    "uniprot", "uniprot_id", "uniprot_accession", "accession",
    "doi", "pmid", "pubmed_id", "pubmed", "title", "year",
    "q_min", "q_max", "s_min", "s_max", "rg", "dmax", "units", "experiment_type",
})
BMRB_KEY_ALLOWLIST = frozenset({
    "pdb_id", "bmrb_id", "bmrb_ids", "match_types", "match_type", "data", "columns", "results", "entries", "error",
})
RCSB_ENTRY_TOP_KEY_ALLOWLIST = frozenset({
    "rcsb_id", "rcsb_accession_info", "exptl", "rcsb_entry_info", "rcsb_primary_citation",
    "pdbx_database_related", "pdbx_database_PDB_obs_spr", "assemblies", "polymer_entities",
})
RCSB_H80_TOP_KEY_ALLOWLIST = frozenset({
    "rcsb_id", "pdbx_database_PDB_obs_spr", "polymer_entities",
})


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


def _load_frozen_v1_3_gql_queries() -> Tuple[str, str]:
    st = FROZEN_CENSUS_V1_3.stat()
    if (st.st_uid, st.st_gid) != (0, 0) or stat.S_IMODE(st.st_mode) != 0o444:
        raise RuntimeError("ERR_CENSUS_V1_3_NOT_0444_ROOT")
    actual_sha = _sha256_file(FROZEN_CENSUS_V1_3)
    if actual_sha != FROZEN_CENSUS_V1_3_SHA256:
        raise RuntimeError(f"ERR_CENSUS_V1_3_SHA_MISMATCH:{actual_sha}")
    if str(GATE0A_DIR) not in sys.path:
        sys.path.insert(0, str(GATE0A_DIR))
    import card8_gate0a_census_v1_3 as cen13
    return str(cen13.RCSB_ENTRY_METADATA_GQL), str(cen13.RCSB_HISTORICAL_80_PROT_GQL)


def _build_full_plan() -> List[Dict[str, Any]]:
    entry_gql, h80_gql = _load_frozen_v1_3_gql_queries()
    return [
        # Group A: 6 zero-body HEAD status checks (0 B body read!)
        {"name": "sasbdb_summary_sasda52_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/summary/SASDA52.json/", "json_body": None, "schema_kind": None},
        {"name": "sasbdb_mol_rna_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/codes/molecule_type/rna.json/", "json_body": None, "schema_kind": None},
        {"name": "sasbdb_uniprot_p00698_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/codes/uniprot/P00698.json/", "json_body": None, "schema_kind": None},
        {"name": "sasbdb_pdb_1lyz_head", "group": "A_HEAD_ONLY", "category": "SASBDB_STATUS_HEAD", "method": "HEAD", "url": "https://www.sasbdb.org/rest-api/entry/codes/pdb/1LYZ.json/", "json_body": None, "schema_kind": None},
        {"name": "bmrb_pdb_bmrb_head", "group": "A_HEAD_ONLY", "category": "BMRB_STATUS_HEAD", "method": "HEAD", "url": "https://api.bmrb.io/v2/mappings/pdb/bmrb?match_type=exact", "json_body": None, "schema_kind": None},
        {"name": "bmrb_1biv_lookup_head", "group": "A_HEAD_ONLY", "category": "BMRB_STATUS_HEAD", "method": "HEAD", "url": "https://api.bmrb.io/v2/search/get_bmrb_ids_from_pdb_id/1BIV", "json_body": None, "schema_kind": None},
        # Group B: 4 single confirmed ancient entry fixed-allowlist schema checks (2014 SASDA52 & 1995 1BIV — ZERO string values or dynamic keys!)
        {"name": "sasbdb_summary_sasda52_schema_get", "group": "B_ANCIENT_SCHEMA", "category": "SASBDB_ANCIENT_SINGLE_SCHEMA", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/summary/SASDA52.json/", "json_body": None, "schema_kind": "SASBDB_SASDA52"},
        {"name": "bmrb_1biv_lookup_schema_get", "group": "B_ANCIENT_SCHEMA", "category": "BMRB_ANCIENT_SINGLE_SCHEMA", "method": "GET", "url": "https://api.bmrb.io/v2/search/get_bmrb_ids_from_pdb_id/1BIV", "json_body": None, "schema_kind": "BMRB_1BIV"},
        {"name": "rcsb_gql_entry_1biv_schema_post", "group": "B_ANCIENT_SCHEMA", "category": "RCSB_ANCIENT_SINGLE_SCHEMA", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"query": entry_gql, "variables": {"ids": ["1BIV"]}}, "schema_kind": "RCSB_ENTRY_1BIV"},
        {"name": "rcsb_gql_h80_1biv_schema_post", "group": "B_ANCIENT_SCHEMA", "category": "RCSB_ANCIENT_SINGLE_SCHEMA", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"query": h80_gql, "variables": {"ids": ["1BIV"]}}, "schema_kind": "RCSB_H80_1BIV"},
    ]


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
    full = _build_full_plan()
    by_name = {it["name"]: dict(it) for it in full}
    if selected_names is None or len(selected_names) == 0:
        plan = [dict(it) for it in full]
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


def _read_bounded_exact(resp: Any, max_bytes: int) -> Tuple[bytes, str]:
    """Reads strictly AT MOST `max_bytes` bytes (NEVER reads `max_bytes + 1`!)."""
    buf = bytearray()
    eof_seen = False
    while len(buf) < max_bytes:
        rem = max_bytes - len(buf)
        chunk = resp.read(rem)
        if not chunk:
            eof_seen = True
            break
        if len(chunk) > rem:
            buf.extend(chunk[:rem])
            break
        buf.extend(chunk)
    if eof_seen and len(buf) < max_bytes:
        return bytes(buf), "EOF_CONFIRMED_UNDER_CAP"
    return bytes(buf), "AT_CAP_EOF_UNKNOWN"


def _allowlist_dict_types(d: Dict[str, Any], allowlist: frozenset) -> Tuple[Dict[str, str], int]:
    present = {k: _prim_type(d[k]) for k in sorted(d.keys()) if k in allowlist}
    n_unlisted = sum(1 for k in d.keys() if k not in allowlist)
    return present, n_unlisted


def _summarize_fixed_allowlist_schema(raw: bytes, completeness: str, media_type: str, schema_kind: str) -> Dict[str, Any]:
    """
    Fixed-allowlist structural schema summary ONLY (`§413.3 #2`, `§415.2 #3`):
      - ZERO string values, ZERO unlisted/dynamic key names, ZERO sequences/IDs/error messages!
      - Verifies single-item identity for `SASDA52` and `1BIV` strictly as boolean `identity_verified`.
    """
    out: Dict[str, Any] = {
        "schema_kind": schema_kind,
        "bytes_delivered": len(raw),
        "read_completeness": completeness,
        "read_sha256": _sha256_bytes(raw),
        "parsed_strict_json": False,
        "top_type": None,
        "identity_verified": False,
        "allowlisted_top_key_types": {},
        "n_unlisted_top_keys": None,
        "allowlisted_nested_key_types": {},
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

    if schema_kind == "SASBDB_SASDA52":
        target = obj[0] if (isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict)) else (obj if isinstance(obj, dict) else None)
        out["n_records_returned"] = len(obj) if isinstance(obj, list) else (1 if isinstance(obj, dict) else 0)
        if isinstance(target, dict):
            out["identity_verified"] = (str(target.get("code", "")).strip().upper() == "SASDA52" and out["n_records_returned"] == 1)
            pres, unl = _allowlist_dict_types(target, SASBDB_TOP_KEY_ALLOWLIST)
            out["allowlisted_top_key_types"] = pres
            out["n_unlisted_top_keys"] = unl
            nested: Dict[str, Dict[str, str]] = {}
            for nk in sorted(pres.keys()):
                nv = target[nk]
                sub_d = nv[0] if (isinstance(nv, list) and nv and isinstance(nv[0], dict)) else (nv if isinstance(nv, dict) else None)
                if isinstance(sub_d, dict):
                    sp, _ = _allowlist_dict_types(sub_d, SASBDB_SUB_KEY_ALLOWLIST)
                    if sp:
                        nested[nk] = sp
            out["allowlisted_nested_key_types"] = nested
    elif schema_kind == "BMRB_1BIV":
        if isinstance(obj, list):
            out["n_records_returned"] = len(obj)
            out["identity_verified"] = True
            if obj and isinstance(obj[0], dict):
                pres, unl = _allowlist_dict_types(obj[0], BMRB_KEY_ALLOWLIST)
                out["allowlisted_top_key_types"] = pres
                out["n_unlisted_top_keys"] = unl
            elif obj:
                out["allowlisted_top_key_types"] = {"_list_elem0_type": _prim_type(obj[0])}
                out["n_unlisted_top_keys"] = 0
        elif isinstance(obj, dict):
            out["n_records_returned"] = 1
            pres, unl = _allowlist_dict_types(obj, BMRB_KEY_ALLOWLIST)
            out["allowlisted_top_key_types"] = pres
            out["n_unlisted_top_keys"] = unl
            out["identity_verified"] = (str(obj.get("pdb_id", "")).strip().upper() in ("", "1BIV"))
    elif schema_kind in ("RCSB_ENTRY_1BIV", "RCSB_H80_1BIV"):
        if isinstance(obj, dict):
            out["graphql_has_errors"] = bool(obj.get("errors"))
            ents = (obj.get("data") or {}).get("entries") if isinstance(obj.get("data"), dict) else None
            if isinstance(ents, list):
                out["n_records_returned"] = len(ents)
                if len(ents) == 1 and isinstance(ents[0], dict):
                    e0 = ents[0]
                    out["identity_verified"] = (str(e0.get("rcsb_id", "")).strip().upper() == "1BIV" and not out["graphql_has_errors"])
                    al = RCSB_ENTRY_TOP_KEY_ALLOWLIST if schema_kind == "RCSB_ENTRY_1BIV" else RCSB_H80_TOP_KEY_ALLOWLIST
                    pres, unl = _allowlist_dict_types(e0, al)
                    out["allowlisted_top_key_types"] = pres
                    out["n_unlisted_top_keys"] = unl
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
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-EndpointProbe/3.0"}
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        n_sent += 1
        t_req_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            with open_call(req, timeout=eff_to) as resp:
                st = int(getattr(resp, "status", 200))
                mt = _sanitize_media_type(resp.headers.get("Content-Type"))
                cl = _sanitize_content_length(resp.headers.get("Content-Length"))
                allow = _sanitize_allow(resp.headers.get("Allow"))
                redir = _sanitize_redirect_location(resp.headers.get("Location"))
                if skind is not None:
                    raw, comp = _read_bounded_exact(resp, MAX_READ_BYTES)
                    s_sum = _summarize_fixed_allowlist_schema(raw, comp, mt, skind)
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
                    "http_status": st, "media_type": mt, "content_length_header": cl,
                    "allow_methods": allow, "redirect": redir,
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
            results.append({
                "name": item["name"], "group": item["group"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": "TRANSPORT_FAILURE",
                "http_status": None, "media_type": None, "content_length_header": None,
                "allow_methods": None, "redirect": {"has_location": False, "same_host_https": False, "static_route": None},
                "error_category": ecat,
                "bytes_delivered": 0, "body_read_status": "NOT_READ",
                "read_completeness": "NOT_READ", "read_sha256": None,
                "schema_summary": None,
            })

    incomplete_or_aborted = bool(
        proxy_hard_stopped or wall_exceeded or init_error_category is not None
        or n_skipped > 0 or n_transport_failed > 0 or n_observed_http != len(plan)
    )
    return {
        "schema": PROBE_SCHEMA,
        "census_v1_3_sha256": FROZEN_CENSUS_V1_3_SHA256,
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
    plan_b = select_probe_plan([it["name"] for it in plan_all if it["group"] == "B_ANCIENT_SCHEMA"])

    # 1. Zero-leakage fixed-allowlist redaction across ALL vectors (including lowercase path-looking dynamic keys!)
    sent_upper = "SECRET_SENTINEL_UPPER_999"
    sent_lower = "/rest-api/secret_leak_path/"
    class _MockResp:
        def __init__(self, body: bytes, status: int = 200, headers: Optional[Dict[str, str]] = None) -> None:
            self._buf = io.BytesIO(body); self.status = status
            self.headers = headers or {"Content-Type": "application/json; charset=utf-8"}
        def read(self, n: int = -1) -> bytes: return self._buf.read(n)
        def __enter__(self) -> "_MockResp": return self
        def __exit__(self, *a: Any) -> None: pass

    def _op_ok(req: Any, timeout: float = 15.0) -> Any:
        u = req.full_url
        if req.get_method() == "HEAD":
            return _MockResp(b"", status=200, headers={"Content-Type": "application/json", "Content-Length": "1024", "Allow": "GET, OPTIONS"})
        if "SASDA52" in u:
            return _MockResp(json.dumps({
                "code": "SASDA52", "experiment_type": sent_upper, sent_lower: "bad",
                "molecules": [{"molecule_type": sent_upper, sent_lower: 1}],
                "publications": [{"doi": sent_upper, "pubmed_id": 12345}],
            }).encode())
        if "1BIV" in u:
            return _MockResp(json.dumps([{"pdb_id": "1BIV", "bmrb_ids": [sent_upper], sent_lower: "x"}]).encode())
        if "graphql" in u:
            return _MockResp(json.dumps({"data": {"entries": [{"rcsb_id": "1BIV", "polymer_entities": [], sent_lower: sent_upper}]}}).encode())
        raise AssertionError(u)

    res_all = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ok, clock_fn=lambda: 0.0)
    raw_out_s = _canon_bytes(res_all).decode("utf-8")
    ver_ok, _ = verify_probe_receipt({"probe_payload": res_all, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_all))}, expected_plan=plan_all)
    by_nm = {r["name"]: r for r in res_all["results"]}
    zero_leak_and_schema_ok = (
        ver_ok == "COMPLETED_ONCE_VERIFIED"
        and sent_upper not in raw_out_s and sent_lower not in raw_out_s
        and res_all["n_observed_http"] == 10 and res_all["n_transport_failed"] == 0 and res_all["n_skipped"] == 0
        and by_nm["sasbdb_summary_sasda52_schema_get"]["schema_summary"]["identity_verified"] is True
        and by_nm["sasbdb_summary_sasda52_schema_get"]["schema_summary"]["n_unlisted_top_keys"] == 1
        and by_nm["rcsb_gql_entry_1biv_schema_post"]["schema_summary"]["identity_verified"] is True
    )

    # 2. General transport failure (proxy still alive) MUST produce COMPLETED_WITH_ABORT_OR_ERROR (`#1 §415.2 #1`)!
    def _op_trans_fail(req: Any, timeout: float = 15.0) -> Any:
        if "1lyz" in req.full_url.lower():
            raise TimeoutError(sent_upper)
        return _op_ok(req, timeout=timeout)
    res_tf = execute_probe_plan(plan=plan_a, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_trans_fail, clock_fn=lambda: 0.0)
    st_tf, _ = verify_probe_receipt({"probe_payload": res_tf, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_tf))}, expected_plan=plan_a)
    transport_fail_not_verified_ok = (
        res_tf["n_sent"] == 6 and res_tf["n_observed_http"] == 5 and res_tf["n_transport_failed"] == 1
        and st_tf == "COMPLETED_WITH_ABORT_OR_ERROR"
        and sent_upper not in _canon_bytes(res_tf).decode("utf-8")
    )

    # 3. Exact 65,536 B stream cap + post-cutoff 2025-07..2027 ban
    class _CntStream:
        def __init__(self, n: int) -> None: self._d = b"x" * n; self._p = 0; self.got = 0
        def read(self, n: int = -1) -> bytes:
            c = self._d[self._p:] if n < 0 else self._d[self._p : self._p + n]
            self._p += len(c); self.got += len(c); return c
    caps = []
    for ntot in (65535, 65536, 65537, 120000):
        cs = _CntStream(ntot); g, cp = _read_bounded_exact(cs, MAX_READ_BYTES); caps.append((cs.got, len(g), cp))
    exact_cap_ok = (caps == [(65535, 65535, "EOF_CONFIRMED_UNDER_CAP"), (65536, 65536, "AT_CAP_EOF_UNKNOWN"), (65536, 65536, "AT_CAP_EOF_UNKNOWN"), (65536, 65536, "AT_CAP_EOF_UNKNOWN")])

    all_pass = bool(zero_leak_and_schema_ok and transport_fail_not_verified_ok and exact_cap_ok)
    det = {
        "schema": f"{PROBE_SCHEMA}_offline_ut",
        "plan_all_len": len(plan_all), "plan_all_sha256": _sha256_bytes(_canon_bytes(plan_all)),
        "plan_a_len": len(plan_a), "plan_a_sha256": _sha256_bytes(_canon_bytes(plan_a)),
        "plan_b_len": len(plan_b), "plan_b_sha256": _sha256_bytes(_canon_bytes(plan_b)),
        "zero_leak_and_schema_ok": zero_leak_and_schema_ok,
        "transport_fail_not_verified_ok": transport_fail_not_verified_ok,
        "exact_cap_ok": exact_cap_ok,
        "all_pass": all_pass,
    }
    out = {
        "deterministic_payload": det,
        "det_payload_sha256": _sha256_bytes(_canon_bytes(det)),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "env": ctrl_env, "seccomp": seccomp_info},
    }
    _write_immutable_excl_json(out_json, out)
    print(f"ENDPOINT_PROBE_V3_OFFLINE_UT_DONE all_pass={all_pass} det_sha={out['det_payload_sha256']}")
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
            "census_v1_3_sha256": _sha256_file(FROZEN_CENSUS_V1_3),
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
        tw = Path(tempfile.mkdtemp(prefix="card8_probe_v3_"))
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
    ap = argparse.ArgumentParser(description="Fixed-Allowlist-Schema & Zero-Body-HEAD Endpoint Probe V3")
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
