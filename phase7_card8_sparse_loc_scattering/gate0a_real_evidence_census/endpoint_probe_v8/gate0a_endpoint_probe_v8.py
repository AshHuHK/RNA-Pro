#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Offline-Proven-1999-Singleton (`1B7F`)
Minimal `rcsb_entry_info` Methodology Schema Probe V8 (`gate0a_endpoint_probe_v8.py`).

Preserves `endpoint_probe_v1`–`v7` 100% untouched and closes 100% of Codex #1 `§435.2` #1–#4:
  1. Separates HTTP status observation from `schema_evidence_admissible` (`Content-Length`
     exact match vs undeclared vs short-read / over-read / malformed-or-conflicting header,
     strict HTTP 200 only [rejecting 206/etc.], timely non-over-deadline, `application/json`,
     and EOF under exact `65,536 B` cap). Undeclared `Content-Length` is explicitly tagged
     `CONTENT_LENGTH_UNDECLARED` (`EOF_UNDER_CAP_LENGTH_UNDECLARED`) without claiming wire
     completeness; contradicted/partial/late responses preserve transport facts ONLY with zero
     schema fields populated.
  2. Multi-chunk reads followed by `IncompleteRead(partial)` accumulate newly delivered prefix
     bytes into the remaining `MAX_READ_BYTES - len(partial_buf)` cap, while a post-chunk
     exception without `.partial` (e.g. `TimeoutError`) preserves previously delivered bytes.
  3. Explicitly classifies GraphQL `errors` field across `MISSING_KEY`, `EMPTY_LIST`,
     `NONEMPTY_LIST`, `NULL`, and `BAD_TYPE:<type>`; ONLY `MISSING_KEY` and `EMPTY_LIST`
     qualify as error-free; all other states (`NONEMPTY_LIST`, `NULL`, `{}`, `""`, `false`,
     `0`, etc.) reject schema interpretation with zero value/error-text echo. Exact literal
     `rcsb_id == "1B7F"` (case- & whitespace-sensitive) is required for `VERIFIED_EXACT`.
  4. `verify_probe_receipt` independently recomputes each frozen `request_sha256`, reconciles
     all top-level counters directly from rows, cross-checks `bytes_delivered`,
     `content_length_header`, `content_length_check_status`, `read_completeness`, `read_sha256`,
     `schema_evidence_admissible`, `identity_status`, and populated field invariants, rejecting
     every intra-row or cross-layer contradiction.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import http.client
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
EXPOSED56_LEDGER_PATH = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase5_card5_rna_msa_2d_directx0/live_enrich56_v4_out/exposed56_enrichment_live_v4_nobody.json"
)
EXPOSED56_LEDGER_SHA256 = "79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f"

PROBE_SCHEMA = "phase7_card8_gate0a_endpoint_probe_v8"
MAX_PROBE_REQUESTS = 1
MAX_READ_BYTES = 65536
DEFAULT_WALL_S = 60.0
DEFAULT_TIMEOUT_S = 15.0

ALLOWED_HOSTS = frozenset({"data.rcsb.org"})
ALLOWED_METHODS = frozenset({"POST"})
ALLOWED_HTTP_ALLOW_TOKENS = frozenset({"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"})
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

FORBIDDEN_POST_CUTOFF_RE = re.compile(r"(2025-(?:0[7-9]|1[0-2])|2026-\d\d|2027-\d\d)")
FORBIDDEN_QUERY_TOKENS = (
    "pdbx_database_related", "polymer_entities", "rcsb_primary_citation",
    "assemblies", "uniprot", "seq_one_letter", "branched",
)
MEDIA_TYPE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+$")
STATIC_REDIRECT_ROUTE_RE = re.compile(r"^/graphql$")

GQL_ENTRY_INFO_METHODOLOGY_1B7F = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_entry_info {
      structure_determination_methodology
      experimental_method
    }
    exptl {
      method
    }
  }
}
""".strip()

GQL_ENTRY_KEY_ALLOWLIST = frozenset({"rcsb_id", "rcsb_entry_info", "exptl"})
GQL_ENTRY_INFO_KEY_ALLOWLIST = frozenset({"structure_determination_methodology", "experimental_method"})
ACCEPTED_GRAPHQL_ERRORS_STATES = frozenset({"MISSING_KEY", "EMPTY_LIST"})
IDENTITY_MATCH_RULE = "EXACT_LITERAL_CASE_AND_WHITESPACE_SENSITIVE"

FIXED_PROBE_PLAN: Tuple[Dict[str, Any], ...] = (
    {
        "name": "rcsb_gql_entry_info_methodology_1b7f_post",
        "category": "RCSB_GQL_ENTRY_INFO_METHODOLOGY_SCHEMA",
        "method": "POST",
        "url": "https://data.rcsb.org/graphql",
        "json_body": {"query": GQL_ENTRY_INFO_METHODOLOGY_1B7F, "variables": {"ids": ["1B7F"]}},
        "schema_kind": "RCSB_1B7F_ENTRY_INFO_METHODOLOGY",
    },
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


def _is_sha256_hex(v: Any) -> bool:
    return isinstance(v, str) and bool(SHA256_HEX_RE.fullmatch(v))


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


def _verify_1b7f_offline_provenance() -> Dict[str, str]:
    """Verifies `1B7F` is a frozen pre-cutoff (1999-05-03) non-target entry in frozen `exposed56_v4` (`79dc8e77...`)."""
    actual_sha = _sha256_file(EXPOSED56_LEDGER_PATH)
    if actual_sha != EXPOSED56_LEDGER_SHA256:
        raise RuntimeError(f"ERR_EXPOSED56_SHA_MISMATCH:{actual_sha}")
    doc = _load_json_strict_no_dup(EXPOSED56_LEDGER_PATH.read_bytes())
    for ent in doc.get("enriched_entries") or []:
        if isinstance(ent, dict) and str(ent.get("canonical_pdb_id", "")).upper() == "1B7F":
            rel = str(ent.get("initial_release_date") or "")[:10]
            if rel < "2025-07-01" and len(rel) == 10:
                return {"canonical_pdb_id": "1B7F", "initial_release_date": rel, "ledger_sha256": actual_sha}
    raise RuntimeError("ERR_1B7F_PROVENANCE_NOT_FOUND")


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


def _validate_probe_item(item: Dict[str, Any]) -> Tuple[str, str, bytes, str]:
    url = str(item["url"])
    method = str(item["method"]).upper()
    skind = str(item.get("schema_kind") or "")
    if method not in ALLOWED_METHODS:
        raise RuntimeError(f"ERR_PROBE_BAD_METHOD:{method}")
    pr = urllib.parse.urlparse(url)
    if pr.scheme != "https" or (pr.hostname or "").lower() not in ALLOWED_HOSTS or pr.path != "/graphql":
        raise RuntimeError(f"ERR_PROBE_HOST_OR_PATH_FORBIDDEN:{item.get('name')}")
    if FORBIDDEN_POST_CUTOFF_RE.search(url):
        raise RuntimeError(f"ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN_URL:{item.get('name')}")
    body_obj = item.get("json_body")
    if not isinstance(body_obj, dict):
        raise RuntimeError("ERR_PROBE_POST_REQUIRES_JSON_BODY")
    q_txt = str(body_obj.get("query") or "")
    for ftok in FORBIDDEN_QUERY_TOKENS:
        if ftok in q_txt.lower():
            raise RuntimeError(f"ERR_PROBE_FORBIDDEN_QUERY_FIELD:{ftok}")
    vars_obj = body_obj.get("variables")
    if not isinstance(vars_obj, dict) or vars_obj.get("ids") != ["1B7F"]:
        raise RuntimeError("ERR_PROBE_MUST_PIN_SINGLETON_1B7F")
    body_bytes = _canon_bytes(body_obj)
    if FORBIDDEN_POST_CUTOFF_RE.search(body_bytes.decode("utf-8")):
        raise RuntimeError(f"ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN_BODY:{item.get('name')}")
    return url, method, body_bytes, skind


def _compute_item_request_sha256(item: Dict[str, Any]) -> str:
    url, method, body_bytes, _ = _validate_probe_item(item)
    return _sha256_bytes(_canon_bytes({
        "name": item["name"], "method": method, "url": url,
        "body_sha256": _sha256_bytes(body_bytes),
    }))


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
    if len(plan) != MAX_PROBE_REQUESTS:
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


def _parse_content_length_headers(headers: Any) -> Tuple[Optional[int], str]:
    """
    Parses Content-Length header(s) strictly:
      - Absent -> `(None, "ABSENT")`
      - Malformed or conflicting multiple values -> `(None, "MALFORMED_OR_CONFLICTING")`
      - Valid single/identical non-negative integer -> `(int_val, "VALID")`
    """
    vals: List[str] = []
    if headers is None:
        return None, "ABSENT"
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        raw_list = get_all("Content-Length") or []
        vals = [str(v) for v in raw_list if v is not None]
    else:
        v0 = headers.get("Content-Length")
        if v0 is not None:
            vals = [str(v0)]
    if not vals:
        return None, "ABSENT"
    if headers.get("Transfer-Encoding") is not None:
        return None, "MALFORMED_OR_CONFLICTING"
    parsed_set: Set[int] = set()
    for raw_v in vals:
        for tok in raw_v.split(","):
            s = tok.strip()
            if not s or not s.isascii() or not s.isdigit():
                return None, "MALFORMED_OR_CONFLICTING"
            parsed_set.add(int(s))
    if len(parsed_set) != 1:
        return None, "MALFORMED_OR_CONFLICTING"
    return next(iter(parsed_set)), "VALID"


def _evaluate_content_length_and_completeness(
    *,
    raw_eof_status: str,
    bytes_delivered: int,
    content_length_header: Optional[int],
    content_length_header_state: str,
) -> Tuple[str, str]:
    """
    Combines bounded-read EOF outcome with declared `Content-Length` (`§435.2 #1`):
      - NEVER labels a short-read (`bytes_delivered < Content-Length`) as EOF_CONFIRMED;
      - Explicitly tags undeclared `Content-Length` as `CONTENT_LENGTH_UNDECLARED` /
        `EOF_UNDER_CAP_LENGTH_UNDECLARED` (wire completeness unknown).
    """
    if content_length_header_state == "MALFORMED_OR_CONFLICTING":
        cl_status = "CONTENT_LENGTH_MALFORMED_OR_CONFLICTING"
    elif content_length_header is None:
        cl_status = "CONTENT_LENGTH_UNDECLARED"
    elif bytes_delivered == content_length_header:
        cl_status = "MATCHED_EXACT"
    elif bytes_delivered < content_length_header:
        cl_status = "MISMATCH_SHORT_READ"
    else:
        cl_status = "MISMATCH_OVER_READ"

    if raw_eof_status == "AT_CAP_EOF_UNKNOWN":
        read_comp = "AT_CAP_EOF_UNKNOWN"
    elif cl_status == "MATCHED_EXACT":
        read_comp = "EOF_UNDER_CAP_LENGTH_MATCHED"
    elif cl_status == "CONTENT_LENGTH_UNDECLARED":
        read_comp = "EOF_UNDER_CAP_LENGTH_UNDECLARED"
    elif cl_status == "MISMATCH_SHORT_READ":
        read_comp = "SHORT_READ_CONTENT_LENGTH_MISMATCH"
    elif cl_status == "MISMATCH_OVER_READ":
        read_comp = "OVER_READ_CONTENT_LENGTH_MISMATCH"
    else:
        read_comp = "EOF_UNDER_CAP_CONTENT_LENGTH_MALFORMED"
    return cl_status, read_comp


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
    route = pr.path
    if same_host and STATIC_REDIRECT_ROUTE_RE.fullmatch(route) and not FORBIDDEN_POST_CUTOFF_RE.search(route):
        return {"has_location": True, "same_host_https": True, "static_route": route}
    return {"has_location": True, "same_host_https": bool(same_host), "static_route": "REDACTED_NON_STATIC_REDIRECT"}


def _read_bounded_exact(resp: Any, max_bytes: int, out_buf: bytearray) -> str:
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
        return "EOF_UNDER_CAP"
    return "AT_CAP_EOF_UNKNOWN"


def _compute_schema_admissibility(
    *,
    outcome: str,
    http_status: Optional[int],
    media_type: Optional[str],
    read_completeness: str,
    content_length_check_status: str,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if outcome != "OBSERVED_HTTP":
        reasons.append(f"OUTCOME_NOT_TIMELY_OBSERVED_HTTP:{outcome}")
    if http_status != 200:
        reasons.append(f"HTTP_STATUS_NOT_200:{http_status}")
    if media_type != "application/json":
        reasons.append(f"MEDIA_TYPE_NOT_APPLICATION_JSON:{media_type}")
    if read_completeness not in ("EOF_UNDER_CAP_LENGTH_MATCHED", "EOF_UNDER_CAP_LENGTH_UNDECLARED"):
        reasons.append(f"READ_COMPLETENESS_NOT_ADMISSIBLE:{read_completeness}")
    if content_length_check_status not in ("MATCHED_EXACT", "CONTENT_LENGTH_UNDECLARED"):
        reasons.append(f"CONTENT_LENGTH_NOT_ADMISSIBLE:{content_length_check_status}")
    return (len(reasons) == 0), sorted(reasons)


def _summarize_rcsb_1b7f_entry_info_methodology(
    raw: bytes,
    *,
    outcome: str,
    http_status: int,
    media_type: str,
    read_completeness: str,
    content_length_check_status: str,
) -> Dict[str, Any]:
    """
    Fixed-allowlist zero-value schema summary for `1B7F` `rcsb_entry_info` methodology probe (`§433.3`, `§435.2`):
      - Evaluates JSON / schema fields ONLY when `schema_evidence_admissible is True` (timely HTTP 200,
        `application/json`, EOF under cap, and NO Content-Length mismatch/malformed header);
      - Explicitly classifies `errors` as `MISSING_KEY`, `EMPTY_LIST`, `NONEMPTY_LIST`, `NULL`, or
        `BAD_TYPE:<type>` — ONLY `MISSING_KEY` and `EMPTY_LIST` pass as error-free;
      - Requires literal exact `rcsb_id == "1B7F"` (`EXACT_LITERAL_CASE_AND_WHITESPACE_SENSITIVE`);
      - NEVER echoes any raw string value, dynamic key name, or GraphQL error text!
    """
    admissible, inad_reasons = _compute_schema_admissibility(
        outcome=outcome,
        http_status=http_status,
        media_type=media_type,
        read_completeness=read_completeness,
        content_length_check_status=content_length_check_status,
    )
    out: Dict[str, Any] = {
        "schema_kind": "RCSB_1B7F_ENTRY_INFO_METHODOLOGY",
        "identity_match_rule": IDENTITY_MATCH_RULE,
        "schema_evidence_admissible": admissible,
        "inadmissible_reasons": inad_reasons,
        "content_length_check_status": content_length_check_status,
        "wire_completeness_status": (
            "MATCHED_DECLARED_CONTENT_LENGTH_UNDER_CAP"
            if content_length_check_status == "MATCHED_EXACT" and read_completeness == "EOF_UNDER_CAP_LENGTH_MATCHED"
            else (
                "CONTENT_LENGTH_UNDECLARED_WIRE_COMPLETENESS_UNKNOWN"
                if content_length_check_status == "CONTENT_LENGTH_UNDECLARED" and read_completeness == "EOF_UNDER_CAP_LENGTH_UNDECLARED"
                else f"INCOMPLETE_OR_CONTRADICTED:{read_completeness}"
            )
        ),
        "bytes_delivered": len(raw),
        "read_completeness": read_completeness,
        "read_sha256": _sha256_bytes(raw),
        "parsed_strict_json": False,
        "graphql_errors_state": "NOT_EVALUATED",
        "graphql_has_errors": None,
        "n_graphql_errors": None,
        "identity_status": "UNVERIFIED_INADMISSIBLE_TRANSPORT",
        "n_entries_returned": None,
        "entry_field_states": {},
        "n_unlisted_entry_keys": None,
        "entry_info_field_states": {},
        "n_unlisted_entry_info_keys": None,
        "exptl_shape_status": "UNVERIFIED",
        "n_exptl_items": None,
    }
    if not admissible:
        return out
    try:
        obj = _load_json_strict_no_dup(raw)
    except Exception:
        out["identity_status"] = "UNVERIFIED_PARSE_ERROR"
        return out
    out["parsed_strict_json"] = True
    if not isinstance(obj, dict):
        out["graphql_errors_state"] = "UNCHECKED_NON_DICT_ROOT"
        out["identity_status"] = "MISMATCH"
        return out

    # Explicit GraphQL `errors` field classification (`§435.2 #3`):
    # ONLY `MISSING_KEY` and `EMPTY_LIST` are accepted as error-free!
    if "errors" not in obj:
        out["graphql_errors_state"] = "MISSING_KEY"
        out["graphql_has_errors"] = False
        out["n_graphql_errors"] = 0
    else:
        errs = obj["errors"]
        if errs is None:
            out["graphql_errors_state"] = "NULL"
            out["graphql_has_errors"] = None
            out["n_graphql_errors"] = None
            out["identity_status"] = "MISMATCH"
            return out
        if isinstance(errs, list):
            if len(errs) == 0:
                out["graphql_errors_state"] = "EMPTY_LIST"
                out["graphql_has_errors"] = False
                out["n_graphql_errors"] = 0
            else:
                out["graphql_errors_state"] = "NONEMPTY_LIST"
                out["graphql_has_errors"] = True
                out["n_graphql_errors"] = len(errs)
                out["identity_status"] = "MISMATCH"
                return out
        else:
            out["graphql_errors_state"] = f"BAD_TYPE:{_prim_type(errs)}"
            out["graphql_has_errors"] = None
            out["n_graphql_errors"] = None
            out["identity_status"] = "MISMATCH"
            return out

    data = obj.get("data")
    ents = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(ents, list):
        out["identity_status"] = "MISMATCH"
        return out
    out["n_entries_returned"] = len(ents)
    if len(ents) == 0:
        out["identity_status"] = "UNVERIFIED_NO_ECHO"
        return out
    if len(ents) != 1 or not isinstance(ents[0], dict):
        out["identity_status"] = "MISMATCH"
        return out
    e0 = ents[0]
    if "rcsb_id" not in e0:
        out["identity_status"] = "UNVERIFIED_NO_ECHO"
        return out
    if not (isinstance(e0["rcsb_id"], str) and e0["rcsb_id"] == "1B7F"):
        out["identity_status"] = "MISMATCH"
        return out

    # Identity is VERIFIED_EXACT (literal `"1B7F"`), admissible transport, strict JSON, error-free!
    out["identity_status"] = "VERIFIED_EXACT"
    expected_entry_types = {"rcsb_id": "str", "rcsb_entry_info": "dict", "exptl": "list"}
    efs: Dict[str, str] = {}
    for k in sorted(GQL_ENTRY_KEY_ALLOWLIST):
        if k not in e0:
            efs[k] = "MISSING_KEY"
        elif e0[k] is None:
            efs[k] = "NULL"
        else:
            pt = _prim_type(e0[k])
            efs[k] = pt if pt == expected_entry_types[k] else f"TYPE_MISMATCH:{pt}"
    out["entry_field_states"] = efs
    out["n_unlisted_entry_keys"] = sum(1 for k in e0.keys() if k not in GQL_ENTRY_KEY_ALLOWLIST)

    ei = e0.get("rcsb_entry_info")
    if isinstance(ei, dict):
        eifs: Dict[str, str] = {}
        for k in sorted(GQL_ENTRY_INFO_KEY_ALLOWLIST):
            if k not in ei:
                eifs[k] = "MISSING_KEY"
            elif ei[k] is None:
                eifs[k] = "NULL"
            elif not isinstance(ei[k], str):
                eifs[k] = f"TYPE_MISMATCH:{_prim_type(ei[k])}"
            elif not ei[k].strip():
                eifs[k] = "EMPTY_STR"
            else:
                eifs[k] = "NONEMPTY_STR"
        out["entry_info_field_states"] = eifs
        out["n_unlisted_entry_info_keys"] = sum(1 for k in ei.keys() if k not in GQL_ENTRY_INFO_KEY_ALLOWLIST)

    if "exptl" not in e0:
        out["exptl_shape_status"] = "MISSING_KEY"
    elif e0["exptl"] is None:
        out["exptl_shape_status"] = "NULL"
    elif not isinstance(e0["exptl"], list):
        out["exptl_shape_status"] = f"TYPE_MISMATCH:{_prim_type(e0['exptl'])}"
    else:
        ex_l = e0["exptl"]
        out["n_exptl_items"] = len(ex_l)
        if len(ex_l) == 0:
            out["exptl_shape_status"] = "EMPTY_LIST"
        elif any(not isinstance(it, dict) for it in ex_l):
            out["exptl_shape_status"] = "HAS_NON_DICT_ELEMENT"
        elif any(("method" not in it) or not isinstance(it["method"], str) or not it["method"].strip() for it in ex_l):
            out["exptl_shape_status"] = "HAS_MISSING_OR_BAD_METHOD"
        else:
            out["exptl_shape_status"] = "VALID_NONEMPTY_METHOD_LIST"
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
    n_schema_admissible = 0
    n_schema_verified = 0
    for item in plan:
        url, method, body_bytes, _ = _validate_probe_item(item)
        req_sha = _compute_item_request_sha256(item)
        if proxy_hard_stopped or wall_exceeded or float(clock_fn()) >= deadline or n_sent >= MAX_PROBE_REQUESTS:
            if float(clock_fn()) >= deadline:
                wall_exceeded = True
            n_skipped += 1
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "outcome": "SKIPPED_ABORTED",
                "http_status": None, "media_type": None, "content_length_header": None,
                "content_length_header_state": "NOT_OBSERVED", "content_length_check_status": "NOT_READ",
                "allow_methods": None, "redirect": {"has_location": False, "same_host_https": False, "static_route": None},
                "error_category": ("PROXY_HARD_STOPPED" if proxy_hard_stopped else "WALL_TIME_EXCEEDED"),
                "bytes_delivered": 0, "body_read_status": "NOT_READ", "read_completeness": "NOT_READ",
                "read_sha256": None, "schema_summary": None,
            })
            continue

        rem = deadline - float(clock_fn())
        eff_to = min(DEFAULT_TIMEOUT_S, rem)
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "TFG-RNP-Card8-Gate0A-EndpointProbe/8.0",
        }
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        n_sent += 1
        t_req_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        partial_buf = bytearray()
        obs_status: Optional[int] = None
        obs_got_headers = False
        obs_mt: Optional[str] = None
        obs_cl: Optional[int] = None
        obs_cl_state: str = "NOT_OBSERVED"
        obs_allow: Optional[List[str]] = None
        obs_redir: Dict[str, Any] = {"has_location": False, "same_host_https": False, "static_route": None}
        try:
            with open_call(req, timeout=eff_to) as resp:
                obs_status = int(getattr(resp, "status", 200))
                obs_got_headers = True
                obs_mt = _sanitize_media_type(resp.headers.get("Content-Type"))
                obs_cl, obs_cl_state = _parse_content_length_headers(resp.headers)
                obs_allow = _sanitize_allow(resp.headers.get("Allow"))
                obs_redir = _sanitize_redirect_location(resp.headers.get("Location"))
                raw_eof_st = _read_bounded_exact(resp, MAX_READ_BYTES, partial_buf)
                raw_b = bytes(partial_buf)
                b_deliv = len(raw_b)
                cl_check_st, comp = _evaluate_content_length_and_completeness(
                    raw_eof_status=raw_eof_st,
                    bytes_delivered=b_deliv,
                    content_length_header=obs_cl,
                    content_length_header_state=obs_cl_state,
                )
                over = float(clock_fn()) > deadline
                if over:
                    wall_exceeded = True
                row_outcome = "OBSERVED_HTTP_LATE_OVER_DEADLINE" if over else "OBSERVED_HTTP"
                s_sum = _summarize_rcsb_1b7f_entry_info_methodology(
                    raw_b,
                    outcome=row_outcome,
                    http_status=obs_status,
                    media_type=obs_mt,
                    read_completeness=comp,
                    content_length_check_status=cl_check_st,
                )
                if s_sum["schema_evidence_admissible"]:
                    n_schema_admissible += 1
                    if s_sum["identity_status"] == "VERIFIED_EXACT":
                        n_schema_verified += 1
                b_stat = "READ_NONEMPTY" if b_deliv > 0 else "READ_EMPTY"
                r_sha = s_sum["read_sha256"]
                n_observed_http += 1
                results.append({
                    "name": item["name"], "category": item["category"], "method": method,
                    "request_sha256": req_sha, "utc": t_req_utc,
                    "outcome": row_outcome,
                    "http_status": obs_status, "media_type": obs_mt,
                    "content_length_header": obs_cl,
                    "content_length_header_state": obs_cl_state,
                    "content_length_check_status": cl_check_st,
                    "allow_methods": obs_allow, "redirect": obs_redir,
                    "error_category": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over else None),
                    "bytes_delivered": b_deliv, "body_read_status": b_stat,
                    "read_completeness": comp, "read_sha256": r_sha,
                    "schema_summary": s_sum,
                })
        except urllib.error.HTTPError as he:
            try:
                hdrs = getattr(he, "headers", None)
                mt = _sanitize_media_type(hdrs.get("Content-Type") if hdrs else None)
                cl, cl_st = _parse_content_length_headers(hdrs)
                allow = _sanitize_allow(hdrs.get("Allow") if hdrs else None)
                redir = _sanitize_redirect_location(hdrs.get("Location") if hdrs else None)
                hcode = int(he.code)
            finally:
                try:
                    he.close()
                except Exception:
                    pass
            over = float(clock_fn()) > deadline
            if over:
                wall_exceeded = True
            n_observed_http += 1
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": ("OBSERVED_HTTP_ERROR_LATE_OVER_DEADLINE" if over else "OBSERVED_HTTP_STATUS"),
                "http_status": hcode, "media_type": mt,
                "content_length_header": cl,
                "content_length_header_state": cl_st,
                "content_length_check_status": "NOT_READ",
                "allow_methods": allow, "redirect": redir,
                "error_category": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over else f"REMOTE_HTTP_{hcode}"),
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
            # Accumulate newly delivered exception prefix into remaining MAX_READ_BYTES cap (`§435.2 #2`)!
            if obs_got_headers:
                rem_cap = MAX_READ_BYTES - len(partial_buf)
                if rem_cap > 0:
                    exc_part = getattr(exc, "partial", None)
                    if isinstance(exc_part, (bytes, bytearray)) and len(exc_part) > 0:
                        partial_buf.extend(bytes(exc_part)[:rem_cap])
            part_n = len(partial_buf)
            if part_n > 0:
                b_stat_e = "READ_PARTIAL_INTERRUPTED"
                r_comp_e = "PARTIAL_INTERRUPTED_ON_ERROR"
                r_sha_e: Optional[str] = _sha256_bytes(bytes(partial_buf))
                cl_chk_e = (
                    "CONTENT_LENGTH_MALFORMED_OR_CONFLICTING"
                    if obs_cl_state == "MALFORMED_OR_CONFLICTING"
                    else ("CONTENT_LENGTH_UNDECLARED" if obs_cl is None else "INTERRUPTED_PARTIAL")
                )
            elif obs_got_headers:
                b_stat_e = "HEADERS_RECEIVED_READ_INTERRUPTED"
                r_comp_e = "HEADERS_ONLY_INTERRUPTED_ON_ERROR"
                r_sha_e = None
                cl_chk_e = "NOT_READ"
            else:
                b_stat_e = "NOT_READ"
                r_comp_e = "NOT_READ"
                r_sha_e = None
                cl_chk_e = "NOT_READ"
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": "TRANSPORT_FAILURE",
                "http_status": obs_status, "media_type": obs_mt,
                "content_length_header": obs_cl,
                "content_length_header_state": obs_cl_state,
                "content_length_check_status": cl_chk_e,
                "allow_methods": obs_allow, "redirect": obs_redir,
                "error_category": ecat,
                "bytes_delivered": part_n,
                "body_read_status": b_stat_e,
                "read_completeness": r_comp_e,
                "read_sha256": r_sha_e,
                "schema_summary": None,
            })

    incomplete = bool(
        proxy_hard_stopped or wall_exceeded or init_error_category is not None
        or n_skipped > 0 or n_transport_failed > 0 or n_observed_http != len(plan)
    )
    schema_obs_status = (
        "VERIFIED_1B7F_SCHEMA_OBSERVED"
        if (not incomplete and n_schema_verified == len(plan) and n_schema_admissible == len(plan))
        else "NO_VERIFIED_SCHEMA_OBSERVED"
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
        "n_schema_evidence_admissible": n_schema_admissible,
        "n_schema_verified_exact": n_schema_verified,
        "schema_observation_status": schema_obs_status,
        "max_read_bytes": MAX_READ_BYTES,
        "init_error_category": init_error_category,
        "proxy_hard_stopped": proxy_hard_stopped,
        "wall_exceeded": wall_exceeded,
        "probe_run_outcome": ("COMPLETED_WITH_ABORT_OR_ERROR" if incomplete else "COMPLETED_ALL_OBSERVED"),
        "results": results,
    }


def _strict_nonneg_int(v: Any, label: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise RuntimeError(f"ERR_PROBE_RECEIPT_BAD_INT:{label}:{v!r}")
    return v


def verify_probe_receipt(out_obj: Dict[str, Any], *, expected_plan: List[Dict[str, Any]]) -> Tuple[str, str]:
    """
    Comprehensive independent receipt verifier (`§435.2 #4`):
      - Recomputes `probe_payload_sha256`, `plan_sha256`, and each frozen item's `request_sha256`;
      - Recomputes all top-level counts directly from `results` rows;
      - Cross-checks every row's `bytes_delivered`, `body_read_status`, `content_length_header`,
        `content_length_check_status`, `read_completeness`, `read_sha256`, and `schema_summary`
        invariants so NO intra-row contradiction can pass verification!
    """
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
    if pl.get("max_read_bytes") != MAX_READ_BYTES:
        raise RuntimeError("ERR_PROBE_RECEIPT_MAX_READ_MISMATCH")

    n_p = _strict_nonneg_int(pl.get("n_planned"), "n_planned")
    n_s = _strict_nonneg_int(pl.get("n_sent"), "n_sent")
    n_o = _strict_nonneg_int(pl.get("n_observed_http"), "n_observed_http")
    n_t = _strict_nonneg_int(pl.get("n_transport_failed"), "n_transport_failed")
    n_k = _strict_nonneg_int(pl.get("n_skipped"), "n_skipped")
    n_adm = _strict_nonneg_int(pl.get("n_schema_evidence_admissible"), "n_schema_evidence_admissible")
    n_ver = _strict_nonneg_int(pl.get("n_schema_verified_exact"), "n_schema_verified_exact")
    res = pl.get("results")
    if not isinstance(res, list) or len(res) != len(expected_plan):
        raise RuntimeError("ERR_PROBE_RECEIPT_LEN_MISMATCH")
    if n_p != len(expected_plan) or n_s + n_k != n_p or n_o + n_t != n_s or n_s > MAX_PROBE_REQUESTS:
        raise RuntimeError("ERR_PROBE_RECEIPT_CONSERVATION_FAILED")
    if n_ver > n_adm or n_adm > n_o:
        raise RuntimeError("ERR_PROBE_RECEIPT_SCHEMA_COUNT_BOUNDS")

    recomp_sent = 0
    recomp_obs = 0
    recomp_tf = 0
    recomp_skip = 0
    recomp_adm = 0
    recomp_ver = 0
    empty_sha = _sha256_bytes(b"")

    for idx_i, (r, exp_it) in enumerate(zip(res, expected_plan)):
        if not isinstance(r, dict):
            raise RuntimeError(f"ERR_PROBE_RECEIPT_ROW_NOT_DICT:{idx_i}")
        if r.get("name") != exp_it["name"] or r.get("method") != exp_it["method"]:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_ROW_ORDER_MISMATCH:{idx_i}")
        exp_req_sha = _compute_item_request_sha256(exp_it)
        if r.get("request_sha256") != exp_req_sha:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_REQUEST_SHA_MISMATCH:{idx_i}")

        bd = _strict_nonneg_int(r.get("bytes_delivered"), f"row[{idx_i}].bytes_delivered")
        if bd > MAX_READ_BYTES:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_BYTES_EXCEEDED:{bd}")
        outc = r.get("outcome")
        bstat = r.get("body_read_status")
        rcomp = r.get("read_completeness")
        rsha = r.get("read_sha256")
        cl_hdr = r.get("content_length_header")
        cl_hdr_st = r.get("content_length_header_state")
        cl_chk = r.get("content_length_check_status")
        hstat = r.get("http_status")
        ssum = r.get("schema_summary")

        if cl_hdr is not None:
            _strict_nonneg_int(cl_hdr, f"row[{idx_i}].content_length_header")
            if cl_hdr_st != "VALID":
                raise RuntimeError(f"ERR_PROBE_RECEIPT_CL_STATE_CONFLICT:{idx_i}")
        elif cl_hdr_st not in ("ABSENT", "MALFORMED_OR_CONFLICTING", "NOT_OBSERVED"):
            raise RuntimeError(f"ERR_PROBE_RECEIPT_CL_STATE_BAD:{idx_i}:{cl_hdr_st}")

        if bstat == "READ_NONEMPTY":
            if bd <= 0 or not _is_sha256_hex(rsha):
                raise RuntimeError(f"ERR_PROBE_RECEIPT_NONEMPTY_INVARIANT:{idx_i}")
        elif bstat == "READ_EMPTY":
            if bd != 0 or rsha != empty_sha:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_EMPTY_INVARIANT:{idx_i}")
        elif bstat == "READ_PARTIAL_INTERRUPTED":
            if bd <= 0 or not _is_sha256_hex(rsha) or rcomp != "PARTIAL_INTERRUPTED_ON_ERROR":
                raise RuntimeError(f"ERR_PROBE_RECEIPT_PARTIAL_INVARIANT:{idx_i}")
        elif bstat in ("NOT_READ", "HEADERS_RECEIVED_READ_INTERRUPTED"):
            if bd != 0 or rsha is not None:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_UNREAD_INVARIANT:{idx_i}")
        else:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_BAD_BODY_READ_STATUS:{idx_i}:{bstat}")

        if outc == "SKIPPED_ABORTED":
            recomp_skip += 1
            if hstat is not None or bstat != "NOT_READ" or rcomp != "NOT_READ" or ssum is not None:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SKIPPED_ROW_BAD:{idx_i}")
        elif outc == "TRANSPORT_FAILURE":
            recomp_sent += 1; recomp_tf += 1
            if ssum is not None:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_TF_MUST_HAVE_NULL_SUMMARY:{idx_i}")
            if bstat == "HEADERS_RECEIVED_READ_INTERRUPTED":
                if rcomp != "HEADERS_ONLY_INTERRUPTED_ON_ERROR" or not isinstance(hstat, int) or isinstance(hstat, bool):
                    raise RuntimeError(f"ERR_PROBE_RECEIPT_TF_HDR_ONLY_BAD:{idx_i}")
            elif bstat == "NOT_READ":
                if rcomp != "NOT_READ" or hstat is not None:
                    raise RuntimeError(f"ERR_PROBE_RECEIPT_TF_NOT_READ_BAD:{idx_i}")
            elif bstat != "READ_PARTIAL_INTERRUPTED":
                raise RuntimeError(f"ERR_PROBE_RECEIPT_TF_BODY_STAT_BAD:{idx_i}")
        elif outc in ("OBSERVED_HTTP_STATUS", "OBSERVED_HTTP_ERROR_LATE_OVER_DEADLINE"):
            recomp_sent += 1; recomp_obs += 1
            if outc == "OBSERVED_HTTP_ERROR_LATE_OVER_DEADLINE" and pl.get("wall_exceeded") is not True:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_LATE_ERR_WALL_FLAG_FALSE:{idx_i}")
            if not isinstance(hstat, int) or isinstance(hstat, bool) or hstat < 300:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_HTTP_ERR_STATUS_BAD:{idx_i}")
            if bstat != "NOT_READ" or rcomp != "NOT_READ" or ssum is not None:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_HTTP_ERR_MUST_BE_UNREAD:{idx_i}")
        elif outc in ("OBSERVED_HTTP", "OBSERVED_HTTP_LATE_OVER_DEADLINE"):
            recomp_sent += 1; recomp_obs += 1
            if outc == "OBSERVED_HTTP_LATE_OVER_DEADLINE" and pl.get("wall_exceeded") is not True:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_LATE_WALL_FLAG_FALSE:{idx_i}")
            if not isinstance(hstat, int) or isinstance(hstat, bool) or not (100 <= hstat < 600):
                raise RuntimeError(f"ERR_PROBE_RECEIPT_HTTP_STATUS_BAD:{idx_i}")
            if bstat not in ("READ_NONEMPTY", "READ_EMPTY"):
                raise RuntimeError(f"ERR_PROBE_RECEIPT_OBS_BODY_STAT_BAD:{idx_i}")
            if (bd == MAX_READ_BYTES) != (rcomp == "AT_CAP_EOF_UNKNOWN"):
                raise RuntimeError(f"ERR_PROBE_RECEIPT_CAP_COMPLETENESS_MISMATCH:{idx_i}")
            raw_eof_inferred = "AT_CAP_EOF_UNKNOWN" if rcomp == "AT_CAP_EOF_UNKNOWN" else "EOF_UNDER_CAP"
            exp_cl_chk, exp_rcomp = _evaluate_content_length_and_completeness(
                raw_eof_status=raw_eof_inferred,
                bytes_delivered=bd,
                content_length_header=cl_hdr,
                content_length_header_state=cl_hdr_st,
            )
            if cl_chk != exp_cl_chk or rcomp != exp_rcomp:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_CL_OR_COMPLETENESS_CONFLICT:{idx_i}:{cl_chk}/{rcomp}!={exp_cl_chk}/{exp_rcomp}")

            if not isinstance(ssum, dict):
                raise RuntimeError(f"ERR_PROBE_RECEIPT_MISSING_SUMMARY:{idx_i}")
            if ssum.get("schema_kind") != exp_it["schema_kind"]:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SUMMARY_KIND_MISMATCH:{idx_i}")
            if ssum.get("identity_match_rule") != IDENTITY_MATCH_RULE:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SUMMARY_ID_RULE_MISMATCH:{idx_i}")
            if ssum.get("bytes_delivered") != bd:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SUMMARY_BYTES_MISMATCH:{idx_i}")
            if ssum.get("read_completeness") != rcomp:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SUMMARY_COMPLETENESS_MISMATCH:{idx_i}")
            if ssum.get("read_sha256") != rsha:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SUMMARY_SHA_MISMATCH:{idx_i}")
            if ssum.get("content_length_check_status") != cl_chk:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_SUMMARY_CL_CHECK_MISMATCH:{idx_i}")
            exp_wire_st = (
                "MATCHED_DECLARED_CONTENT_LENGTH_UNDER_CAP"
                if cl_chk == "MATCHED_EXACT" and rcomp == "EOF_UNDER_CAP_LENGTH_MATCHED"
                else (
                    "CONTENT_LENGTH_UNDECLARED_WIRE_COMPLETENESS_UNKNOWN"
                    if cl_chk == "CONTENT_LENGTH_UNDECLARED" and rcomp == "EOF_UNDER_CAP_LENGTH_UNDECLARED"
                    else f"INCOMPLETE_OR_CONTRADICTED:{rcomp}"
                )
            )
            if ssum.get("wire_completeness_status") != exp_wire_st:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_WIRE_STATUS_MISMATCH:{idx_i}")

            exp_adm, exp_inad_reasons = _compute_schema_admissibility(
                outcome=outc,
                http_status=hstat,
                media_type=r.get("media_type"),
                read_completeness=rcomp,
                content_length_check_status=cl_chk,
            )
            if ssum.get("schema_evidence_admissible") is not exp_adm:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_ADMISSIBILITY_MISMATCH:{idx_i}")
            if ssum.get("inadmissible_reasons") != exp_inad_reasons:
                raise RuntimeError(f"ERR_PROBE_RECEIPT_INADMISSIBLE_REASONS_MISMATCH:{idx_i}")

            id_st = ssum.get("identity_status")
            efs = ssum.get("entry_field_states")
            eifs = ssum.get("entry_info_field_states")
            ex_st = ssum.get("exptl_shape_status")
            gerr_st = ssum.get("graphql_errors_state")
            if not exp_adm:
                if (
                    ssum.get("parsed_strict_json") is not False
                    or gerr_st != "NOT_EVALUATED"
                    or ssum.get("graphql_has_errors") is not None
                    or ssum.get("n_graphql_errors") is not None
                    or id_st != "UNVERIFIED_INADMISSIBLE_TRANSPORT"
                    or efs != {} or eifs != {} or ex_st != "UNVERIFIED"
                    or ssum.get("n_entries_returned") is not None
                    or ssum.get("n_exptl_items") is not None
                    or ssum.get("n_unlisted_entry_keys") is not None
                    or ssum.get("n_unlisted_entry_info_keys") is not None
                ):
                    raise RuntimeError(f"ERR_PROBE_RECEIPT_INADMISSIBLE_POPULATED_FIELDS:{idx_i}")
            else:
                recomp_adm += 1
                if ssum.get("parsed_strict_json") is True:
                    if gerr_st in ACCEPTED_GRAPHQL_ERRORS_STATES:
                        if ssum.get("graphql_has_errors") is not False or ssum.get("n_graphql_errors") != 0:
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_GQL_NOERR_CONFLICT:{idx_i}")
                    elif gerr_st == "NONEMPTY_LIST":
                        if ssum.get("graphql_has_errors") is not True or not isinstance(ssum.get("n_graphql_errors"), int) or ssum["n_graphql_errors"] <= 0 or id_st != "MISMATCH":
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_GQL_ERR_CONFLICT:{idx_i}")
                    elif gerr_st == "NULL" or (isinstance(gerr_st, str) and gerr_st.startswith("BAD_TYPE:")):
                        if ssum.get("graphql_has_errors") is not None or ssum.get("n_graphql_errors") is not None or id_st != "MISMATCH":
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_GQL_BADERR_CONFLICT:{idx_i}")
                    elif gerr_st != "UNCHECKED_NON_DICT_ROOT":
                        raise RuntimeError(f"ERR_PROBE_RECEIPT_GQL_ERR_STATE_UNKNOWN:{idx_i}:{gerr_st}")
                elif ssum.get("parsed_strict_json") is False:
                    if id_st != "UNVERIFIED_PARSE_ERROR" or gerr_st != "NOT_EVALUATED" or ssum.get("graphql_has_errors") is not None or ssum.get("n_graphql_errors") is not None:
                        raise RuntimeError(f"ERR_PROBE_RECEIPT_PARSE_ERR_CONFLICT:{idx_i}")
                else:
                    raise RuntimeError(f"ERR_PROBE_RECEIPT_PARSED_FLAG_NOT_BOOL:{idx_i}")
                if id_st == "VERIFIED_EXACT":
                    recomp_ver += 1
                    if (
                        ssum.get("parsed_strict_json") is not True
                        or gerr_st not in ACCEPTED_GRAPHQL_ERRORS_STATES
                        or ssum.get("graphql_has_errors") is not False
                        or ssum.get("n_graphql_errors") != 0
                        or ssum.get("n_entries_returned") != 1
                        or not isinstance(efs, dict) or set(efs.keys()) != GQL_ENTRY_KEY_ALLOWLIST
                        or efs.get("rcsb_id") != "str"
                        or ex_st == "UNVERIFIED"
                    ):
                        raise RuntimeError(f"ERR_PROBE_RECEIPT_VERIFIED_INVARIANT_FAILED:{idx_i}")
                    if efs.get("rcsb_entry_info") == "dict":
                        if not isinstance(eifs, dict) or set(eifs.keys()) != GQL_ENTRY_INFO_KEY_ALLOWLIST:
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_ENTRY_INFO_KEYS_FAILED:{idx_i}")
                    else:
                        if eifs != {} or ssum.get("n_unlisted_entry_info_keys") is not None:
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_NON_DICT_ENTRY_INFO_POPULATED:{idx_i}")
                    ex_ef = efs.get("exptl")
                    n_ex = ssum.get("n_exptl_items")
                    if ex_ef in ("MISSING_KEY", "NULL") or (isinstance(ex_ef, str) and ex_ef.startswith("TYPE_MISMATCH:")):
                        if ex_st != ex_ef or n_ex is not None:
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_EXPTL_NONLIST_CONFLICT:{idx_i}")
                    elif ex_ef == "list":
                        if ex_st == "EMPTY_LIST":
                            if n_ex != 0:
                                raise RuntimeError(f"ERR_PROBE_RECEIPT_EXPTL_EMPTY_CNT:{idx_i}")
                        elif ex_st in ("HAS_NON_DICT_ELEMENT", "HAS_MISSING_OR_BAD_METHOD", "VALID_NONEMPTY_METHOD_LIST"):
                            if not isinstance(n_ex, int) or isinstance(n_ex, bool) or n_ex <= 0:
                                raise RuntimeError(f"ERR_PROBE_RECEIPT_EXPTL_NONEMPTY_CNT:{idx_i}")
                        else:
                            raise RuntimeError(f"ERR_PROBE_RECEIPT_EXPTL_LIST_BAD_SHAPE:{idx_i}:{ex_st}")
                else:
                    if (
                        efs != {} or eifs != {} or ex_st != "UNVERIFIED"
                        or ssum.get("n_exptl_items") is not None
                        or ssum.get("n_unlisted_entry_keys") is not None
                        or ssum.get("n_unlisted_entry_info_keys") is not None
                    ):
                        raise RuntimeError(f"ERR_PROBE_RECEIPT_UNVERIFIED_POPULATED_FIELDS:{idx_i}")
        else:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_UNKNOWN_OUTCOME:{idx_i}:{outc}")

    if (recomp_sent, recomp_obs, recomp_tf, recomp_skip, recomp_adm, recomp_ver) != (n_s, n_o, n_t, n_k, n_adm, n_ver):
        raise RuntimeError("ERR_PROBE_RECEIPT_ROW_SUMMARY_COUNT_MISMATCH")

    incomplete = bool(
        pl.get("proxy_hard_stopped") or pl.get("wall_exceeded") or pl.get("init_error_category") is not None
        or n_k > 0 or n_t > 0 or n_o != n_p
    )
    exp_schema_obs_st = (
        "VERIFIED_1B7F_SCHEMA_OBSERVED"
        if (not incomplete and n_ver == n_p and n_adm == n_p)
        else "NO_VERIFIED_SCHEMA_OBSERVED"
    )
    if pl.get("schema_observation_status") != exp_schema_obs_st:
        raise RuntimeError("ERR_PROBE_RECEIPT_SCHEMA_OBS_STATUS_MISMATCH")

    if incomplete:
        if pl.get("probe_run_outcome") != "COMPLETED_WITH_ABORT_OR_ERROR":
            raise RuntimeError("ERR_PROBE_RECEIPT_ABORT_OUTCOME_MISMATCH")
        return "COMPLETED_WITH_ABORT_OR_ERROR", calc_sha
    if pl.get("probe_run_outcome") != "COMPLETED_ALL_OBSERVED":
        raise RuntimeError("ERR_PROBE_RECEIPT_OK_OUTCOME_MISMATCH")
    return "COMPLETED_ONCE_VERIFIED", calc_sha


def run_offline_ut(out_json: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    prov = _verify_1b7f_offline_provenance()
    prov_ok = (
        prov["canonical_pdb_id"] == "1B7F"
        and prov["initial_release_date"] == "1999-05-03"
        and prov["ledger_sha256"] == EXPOSED56_LEDGER_SHA256
    )

    plan_all = select_probe_plan()
    sent = "SECRET_SENTINEL_V8_999"

    class _MockResp:
        def __init__(self, body: bytes, status: int = 200, ct: str = "application/json", cl: Optional[Any] = None) -> None:
            self._buf = io.BytesIO(body); self.status = status; self.max_pos = 0
            hdrs: Dict[str, str] = {"Content-Type": ct}
            if cl is not None:
                hdrs["Content-Length"] = str(cl)
            self.headers = hdrs
        def read(self, n: int = -1) -> bytes:
            ch = self._buf.read(n)
            self.max_pos = max(self.max_pos, self._buf.tell())
            return ch
        def __enter__(self) -> "_MockResp": return self
        def __exit__(self, *a: Any) -> None: pass

    def _wrap_verify(res: Dict[str, Any]) -> Tuple[str, str]:
        return verify_probe_receipt({"probe_payload": res, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res))}, expected_plan=plan_all)

    good_body = json.dumps({
        "data": {"entries": [{
            "rcsb_id": "1B7F",
            "rcsb_entry_info": {
                "structure_determination_methodology": sent,
                "experimental_method": sent,
            },
            "exptl": [{"method": sent}],
        }]}
    }).encode()

    # 1. Happy path (matched Content-Length + undeclared Content-Length) + zero value leakage
    res_ok = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _MockResp(good_body, status=200, cl=len(good_body)),
        clock_fn=lambda: 0.0,
    )
    st_ok, _ = _wrap_verify(res_ok)
    s_ok = res_ok["results"][0]["schema_summary"]

    res_undecl = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _MockResp(good_body, status=200, cl=None),
        clock_fn=lambda: 0.0,
    )
    st_und, _ = _wrap_verify(res_undecl)
    s_und = res_undecl["results"][0]["schema_summary"]

    happy_ok = (
        st_ok == "COMPLETED_ONCE_VERIFIED"
        and res_ok["schema_observation_status"] == "VERIFIED_1B7F_SCHEMA_OBSERVED"
        and sent not in _canon_bytes(res_ok).decode("utf-8")
        and s_ok["schema_evidence_admissible"] is True
        and s_ok["content_length_check_status"] == "MATCHED_EXACT"
        and s_ok["read_completeness"] == "EOF_UNDER_CAP_LENGTH_MATCHED"
        and s_ok["wire_completeness_status"] == "MATCHED_DECLARED_CONTENT_LENGTH_UNDER_CAP"
        and s_ok["graphql_errors_state"] == "MISSING_KEY"
        and s_ok["graphql_has_errors"] is False
        and s_ok["identity_status"] == "VERIFIED_EXACT"
        and s_ok["entry_field_states"] == {"exptl": "list", "rcsb_entry_info": "dict", "rcsb_id": "str"}
        and s_ok["entry_info_field_states"] == {"experimental_method": "NONEMPTY_STR", "structure_determination_methodology": "NONEMPTY_STR"}
        and s_ok["exptl_shape_status"] == "VALID_NONEMPTY_METHOD_LIST"
        and s_ok["n_exptl_items"] == 1
        and st_und == "COMPLETED_ONCE_VERIFIED"
        and s_und["content_length_check_status"] == "CONTENT_LENGTH_UNDECLARED"
        and s_und["read_completeness"] == "EOF_UNDER_CAP_LENGTH_UNDECLARED"
        and s_und["wire_completeness_status"] == "CONTENT_LENGTH_UNDECLARED_WIRE_COMPLETENESS_UNKNOWN"
        and s_und["identity_status"] == "VERIFIED_EXACT"
    )

    # 2. Codex #1 §435.2 #1: Real http.client.HTTPResponse short-read (419 vs 386), HTTP 206, over-read, malformed CL, late-over-deadline!
    class _MemSock:
        def __init__(self, wire: bytes) -> None: self._wire = wire
        def makefile(self, mode: str = "rb", buffering: int = -1) -> io.BytesIO: return io.BytesIO(self._wire)

    def _mk_http_resp(status_line: bytes, hdr_lines: List[bytes], body: bytes) -> http.client.HTTPResponse:
        wire = status_line + b"\r\n" + b"\r\n".join(hdr_lines) + b"\r\n\r\n" + body
        hr = http.client.HTTPResponse(_MemSock(wire))
        hr.begin()
        return hr

    r_short = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _mk_http_resp(
            b"HTTP/1.1 200 OK",
            [b"Content-Type: application/json", f"Content-Length: {len(good_body) + 33}".encode()],
            good_body,
        ),
        clock_fn=lambda: 0.0,
    )
    st_short, _ = _wrap_verify(r_short)
    ss_short = r_short["results"][0]["schema_summary"]

    r_206 = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _mk_http_resp(
            b"HTTP/1.1 206 Partial Content",
            [b"Content-Type: application/json", f"Content-Length: {len(good_body)}".encode()],
            good_body,
        ),
        clock_fn=lambda: 0.0,
    )
    st_206, _ = _wrap_verify(r_206)
    ss_206 = r_206["results"][0]["schema_summary"]

    r_badcl = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _MockResp(good_body, status=200, cl="not-a-number"),
        clock_fn=lambda: 0.0,
    )
    st_badcl, _ = _wrap_verify(r_badcl)
    ss_badcl = r_badcl["results"][0]["schema_summary"]

    r_over = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _MockResp(good_body, status=200, cl=len(good_body) - 10),
        clock_fn=lambda: 0.0,
    )
    st_over, _ = _wrap_verify(r_over)
    ss_over = r_over["results"][0]["schema_summary"]

    r_empty200 = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _MockResp(b"", status=200, cl=0),
        clock_fn=lambda: 0.0,
    )
    st_empty200, _ = _wrap_verify(r_empty200)
    ss_empty200 = r_empty200["results"][0]["schema_summary"]

    late_ticks = iter([0.0, 0.0, 1.0, 1.0, 100.0])
    r_late = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: _MockResp(good_body, status=200, cl=len(good_body)),
        clock_fn=lambda: next(late_ticks),
        max_wall_s=50.0,
    )
    st_late, _ = _wrap_verify(r_late)
    ss_late = r_late["results"][0]["schema_summary"]

    short_read_and_status_ok = (
        st_short == "COMPLETED_ONCE_VERIFIED"
        and r_short["schema_observation_status"] == "NO_VERIFIED_SCHEMA_OBSERVED"
        and r_short["n_schema_evidence_admissible"] == 0
        and r_short["results"][0]["content_length_check_status"] == "MISMATCH_SHORT_READ"
        and r_short["results"][0]["read_completeness"] == "SHORT_READ_CONTENT_LENGTH_MISMATCH"
        and ss_short["schema_evidence_admissible"] is False
        and ss_short["identity_status"] == "UNVERIFIED_INADMISSIBLE_TRANSPORT"
        and ss_short["entry_field_states"] == {} and ss_short["entry_info_field_states"] == {}
        and ss_short["exptl_shape_status"] == "UNVERIFIED"
        and st_206 == "COMPLETED_ONCE_VERIFIED"
        and r_206["schema_observation_status"] == "NO_VERIFIED_SCHEMA_OBSERVED"
        and r_206["results"][0]["http_status"] == 206
        and ss_206["schema_evidence_admissible"] is False
        and ss_206["entry_field_states"] == {} and ss_206["entry_info_field_states"] == {}
        and st_badcl == "COMPLETED_ONCE_VERIFIED"
        and r_badcl["results"][0]["content_length_check_status"] == "CONTENT_LENGTH_MALFORMED_OR_CONFLICTING"
        and ss_badcl["schema_evidence_admissible"] is False and ss_badcl["entry_field_states"] == {}
        and st_over == "COMPLETED_ONCE_VERIFIED"
        and r_over["results"][0]["content_length_check_status"] == "MISMATCH_OVER_READ"
        and ss_over["schema_evidence_admissible"] is False and ss_over["entry_field_states"] == {}
        and st_empty200 == "COMPLETED_ONCE_VERIFIED"
        and r_empty200["results"][0]["body_read_status"] == "READ_EMPTY"
        and ss_empty200["schema_evidence_admissible"] is True and ss_empty200["identity_status"] == "UNVERIFIED_PARSE_ERROR"
        and ss_empty200["entry_field_states"] == {}
        and st_late == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r_late["results"][0]["outcome"] == "OBSERVED_HTTP_LATE_OVER_DEADLINE"
        and ss_late["schema_evidence_admissible"] is False and ss_late["entry_field_states"] == {}
    )

    # 3. Codex #1 §435.2 #3: Explicit `errors` states + literal `"1B7F"` identity + field states
    def _sum(obj: Any) -> Dict[str, Any]:
        return _summarize_rcsb_1b7f_entry_info_methodology(
            json.dumps(obj).encode(),
            outcome="OBSERVED_HTTP", http_status=200, media_type="application/json",
            read_completeness="EOF_UNDER_CAP_LENGTH_MATCHED", content_length_check_status="MATCHED_EXACT",
        )

    base_entry = {"rcsb_id": "1B7F", "rcsb_entry_info": {"structure_determination_methodology": sent, "experimental_method": sent}, "exptl": [{"method": sent}]}
    s_empty_errs = _sum({"errors": [], "data": {"entries": [base_entry]}})
    s_err_list = _sum({"errors": [{"message": sent}], "data": {"entries": [base_entry]}})
    s_err_null = _sum({"errors": None, "data": {"entries": [base_entry]}})
    s_err_dict = _sum({"errors": {}, "data": {"entries": [base_entry]}})
    s_err_str = _sum({"errors": "", "data": {"entries": [base_entry]}})
    s_err_false = _sum({"errors": False, "data": {"entries": [base_entry]}})
    s_err_zero = _sum({"errors": 0, "data": {"entries": [base_entry]}})
    s_id_case = _sum({"data": {"entries": [{**base_entry, "rcsb_id": "1b7f"}]}})
    s_id_ws = _sum({"data": {"entries": [{**base_entry, "rcsb_id": " 1B7F "}]}})
    s_wid = _sum({"data": {"entries": [{"rcsb_id": "9ZZZ", "rcsb_entry_info": {}, "exptl": []}]}})
    s_noecho = _sum({"data": {"entries": [{"rcsb_entry_info": {}, "exptl": []}]}})
    s_multi = _sum({"data": {"entries": [base_entry, base_entry]}})
    s_miss_vs_null = _sum({"data": {"entries": [{
        "rcsb_id": "1B7F",
        "rcsb_entry_info": {"structure_determination_methodology": None},
        "exptl": None,
    }]}})
    s_miss_exptl = _sum({"data": {"entries": [{"rcsb_id": "1B7F", "rcsb_entry_info": {"structure_determination_methodology": 123, "experimental_method": "   "}}]}})
    s_bad_exptl = _sum({"data": {"entries": [{"rcsb_id": "1B7F", "rcsb_entry_info": [], "exptl": [123]}]}})
    s_empty_exptl = _sum({"data": {"entries": [{"rcsb_id": "1B7F", "rcsb_entry_info": {}, "exptl": []}]}})

    schema_cases_ok = (
        s_empty_errs["graphql_errors_state"] == "EMPTY_LIST" and s_empty_errs["identity_status"] == "VERIFIED_EXACT"
        and s_err_list["graphql_errors_state"] == "NONEMPTY_LIST" and s_err_list["graphql_has_errors"] is True and s_err_list["identity_status"] == "MISMATCH" and sent not in _canon_bytes(s_err_list).decode("utf-8")
        and s_err_null["graphql_errors_state"] == "NULL" and s_err_null["identity_status"] == "MISMATCH" and s_err_null["entry_field_states"] == {}
        and s_err_dict["graphql_errors_state"] == "BAD_TYPE:dict" and s_err_dict["identity_status"] == "MISMATCH" and s_err_dict["entry_field_states"] == {}
        and s_err_str["graphql_errors_state"] == "BAD_TYPE:str" and s_err_str["identity_status"] == "MISMATCH" and s_err_str["entry_field_states"] == {}
        and s_err_false["graphql_errors_state"] == "BAD_TYPE:bool" and s_err_false["identity_status"] == "MISMATCH" and s_err_false["entry_field_states"] == {}
        and s_err_zero["graphql_errors_state"] == "BAD_TYPE:int" and s_err_zero["identity_status"] == "MISMATCH" and s_err_zero["entry_field_states"] == {}
        and s_id_case["identity_status"] == "MISMATCH" and s_id_case["entry_field_states"] == {}
        and s_id_ws["identity_status"] == "MISMATCH" and s_id_ws["entry_field_states"] == {}
        and s_wid["identity_status"] == "MISMATCH" and s_wid["entry_field_states"] == {}
        and s_noecho["identity_status"] == "UNVERIFIED_NO_ECHO" and s_noecho["entry_field_states"] == {}
        and s_multi["identity_status"] == "MISMATCH" and s_multi["n_entries_returned"] == 2
        and s_miss_vs_null["identity_status"] == "VERIFIED_EXACT"
        and s_miss_vs_null["entry_field_states"]["exptl"] == "NULL"
        and s_miss_vs_null["exptl_shape_status"] == "NULL"
        and s_miss_vs_null["entry_info_field_states"] == {"experimental_method": "MISSING_KEY", "structure_determination_methodology": "NULL"}
        and s_miss_exptl["entry_field_states"]["exptl"] == "MISSING_KEY"
        and s_miss_exptl["exptl_shape_status"] == "MISSING_KEY"
        and s_miss_exptl["entry_info_field_states"] == {"experimental_method": "EMPTY_STR", "structure_determination_methodology": "TYPE_MISMATCH:int"}
        and s_bad_exptl["entry_field_states"]["rcsb_entry_info"] == "TYPE_MISMATCH:list"
        and s_bad_exptl["exptl_shape_status"] == "HAS_NON_DICT_ELEMENT"
        and s_empty_exptl["exptl_shape_status"] == "EMPTY_LIST"
    )

    # 4. Codex #1 §435.2 #2: Exact 65,536 B cap + single-shot 701 B + multi-chunk 300 X + 401 Y = 701 B + 300 X + Timeout = 300 B + cap clamp!
    big_resp = _MockResp(b"a" * (MAX_READ_BYTES + 2048), status=200)
    r_cap = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: big_resp, clock_fn=lambda: 0.0)
    st_cap, _ = _wrap_verify(r_cap)
    cap_ok = (
        st_cap == "COMPLETED_ONCE_VERIFIED"
        and big_resp.max_pos == MAX_READ_BYTES
        and r_cap["results"][0]["bytes_delivered"] == MAX_READ_BYTES
        and r_cap["results"][0]["read_completeness"] == "AT_CAP_EOF_UNKNOWN"
        and r_cap["results"][0]["schema_summary"]["schema_evidence_admissible"] is False
    )

    class _SeqChunkResp:
        def __init__(self, actions: List[Any]) -> None:
            self.status = 200; self.headers = {"Content-Type": "application/json"}; self._actions = list(actions)
        def read(self, n: int = -1) -> bytes:
            act = self._actions.pop(0)
            if isinstance(act, BaseException):
                raise act
            return act
        def __enter__(self) -> "_SeqChunkResp": return self
        def __exit__(self, *a: Any) -> None: pass

    p701 = b'{"data":{"pad":"' + (b"z" * (701 - 16))
    r701 = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: _SeqChunkResp([http.client.IncompleteRead(p701, 100)]), clock_fn=lambda: 0.0)
    s701, _ = _wrap_verify(r701)

    c_300x = b"X" * 300
    c_401y = b"Y" * 401
    r_300_401 = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: _SeqChunkResp([c_300x, http.client.IncompleteRead(c_401y, 50)]), clock_fn=lambda: 0.0)
    s_300_401, _ = _wrap_verify(r_300_401)

    r_300_to = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: _SeqChunkResp([c_300x, TimeoutError("mid_stream_timeout")]), clock_fn=lambda: 0.0)
    s_300_to, _ = _wrap_verify(r_300_to)

    r_cap_clamp = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: _SeqChunkResp([b"A" * (MAX_READ_BYTES - 10), http.client.IncompleteRead(b"B" * 50, 10)]), clock_fn=lambda: 0.0)
    s_cap_clamp, _ = _wrap_verify(r_cap_clamp)

    partial_ok = (
        s701 == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r701["results"][0]["http_status"] == 200
        and r701["results"][0]["bytes_delivered"] == 701
        and r701["results"][0]["read_sha256"] == _sha256_bytes(p701)
        and r701["results"][0]["body_read_status"] == "READ_PARTIAL_INTERRUPTED"
        and s_300_401 == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r_300_401["results"][0]["http_status"] == 200
        and r_300_401["results"][0]["bytes_delivered"] == 701
        and r_300_401["results"][0]["read_sha256"] == _sha256_bytes(c_300x + c_401y)
        and s_300_to == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r_300_to["results"][0]["http_status"] == 200
        and r_300_to["results"][0]["bytes_delivered"] == 300
        and r_300_to["results"][0]["read_sha256"] == _sha256_bytes(c_300x)
        and s_cap_clamp == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r_cap_clamp["results"][0]["bytes_delivered"] == MAX_READ_BYTES
        and r_cap_clamp["results"][0]["read_sha256"] == _sha256_bytes(b"A" * (MAX_READ_BYTES - 10) + b"B" * 10)
    )

    # 5. Proxy down & wall timeout aborts
    r_px = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: (_ for _ in ()).throw(RuntimeError("down")), opener_open_fn=lambda req, timeout=15.0: (_ for _ in ()).throw(AssertionError("no open")), clock_fn=lambda: 0.0)
    st_px, _ = _wrap_verify(r_px)
    clk = {"t": 0.0}
    def _tick() -> float:
        clk["t"] += 100.0
        return clk["t"]
    r_wt = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: (_ for _ in ()).throw(AssertionError("no open")), clock_fn=_tick, max_wall_s=50.0)
    st_wt, _ = _wrap_verify(r_wt)
    abort_ok = (
        st_px == "COMPLETED_WITH_ABORT_OR_ERROR" and r_px["proxy_hard_stopped"] is True and r_px["n_sent"] == 0 and r_px["n_skipped"] == 1
        and st_wt == "COMPLETED_WITH_ABORT_OR_ERROR" and r_wt["wall_exceeded"] is True and r_wt["n_sent"] == 0 and r_wt["n_skipped"] == 1
    )

    # 6. Codex #1 §435.2 #4: All 6 intra-row tampered receipt counterexamples MUST be rejected by verify_probe_receipt!
    def _tamper_rejected(mut_fn: Callable[[Dict[str, Any]], None]) -> bool:
        pl_copy = json.loads(_canon_bytes(res_ok).decode("utf-8"))
        mut_fn(pl_copy)
        try:
            _wrap_verify(pl_copy)
            return False
        except RuntimeError:
            return True

    t1 = _tamper_rejected(lambda p: p["results"][0].__setitem__("request_sha256", "0" * 64))
    t2 = _tamper_rejected(lambda p: p["results"][0]["schema_summary"].__setitem__("bytes_delivered", 1))
    def _mut_cl_conflict(p: Dict[str, Any]) -> None:
        p["results"][0]["content_length_header"] = p["results"][0]["bytes_delivered"] + 10
    t3 = _tamper_rejected(_mut_cl_conflict)
    def _mut_mismatch_fields(p: Dict[str, Any]) -> None:
        p["results"][0]["schema_summary"]["identity_status"] = "MISMATCH"
    t4 = _tamper_rejected(_mut_mismatch_fields)
    t5 = _tamper_rejected(lambda p: p["results"][0]["schema_summary"].__setitem__("read_sha256", "f" * 64))
    def _mut_cap_vs_summary(p: Dict[str, Any]) -> None:
        p["results"][0]["read_completeness"] = "AT_CAP_EOF_UNKNOWN"
    t6 = _tamper_rejected(_mut_cap_vs_summary)
    def _mut_cap_both_under(p: Dict[str, Any]) -> None:
        p["results"][0]["read_completeness"] = "AT_CAP_EOF_UNKNOWN"
        p["results"][0]["schema_summary"]["read_completeness"] = "AT_CAP_EOF_UNKNOWN"
    t7 = _tamper_rejected(_mut_cap_both_under)
    t8 = _tamper_rejected(lambda p: p["results"][0].__setitem__("outcome", "OBSERVED_HTTP_LATE_OVER_DEADLINE"))
    t9 = _tamper_rejected(lambda p: p["results"][0]["schema_summary"].__setitem__("exptl_shape_status", "NULL"))
    t10 = _tamper_rejected(lambda p: p.__setitem__("n_schema_evidence_admissible", 0))
    t11 = _tamper_rejected(lambda p: p.__setitem__("schema_observation_status", "NO_VERIFIED_SCHEMA_OBSERVED"))
    verifier_tamper_ok = bool(t1 and t2 and t3 and t4 and t5 and t6 and t7 and t8 and t9 and t10 and t11)

    # 7. Request validation rejections
    rej_cnt = 0
    for bad_it in (
        {"name": "b1", "method": "GET", "url": "https://data.rcsb.org/graphql", "json_body": {"query": "x", "variables": {"ids": ["1B7F"]}}},
        {"name": "b2", "method": "POST", "url": "https://evil.example.org/graphql", "json_body": {"query": "x", "variables": {"ids": ["1B7F"]}}},
        {"name": "b3", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"query": "x", "variables": {"ids": ["9AA8"]}}},
        {"name": "b4", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"query": "{ entries { pdbx_database_related { db_id } } }", "variables": {"ids": ["1B7F"]}}},
        {"name": "b5", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"query": "2026-01-01", "variables": {"ids": ["1B7F"]}}},
    ):
        try:
            _validate_probe_item(bad_it)
        except RuntimeError:
            rej_cnt += 1
    validation_ok = (rej_cnt == 5)

    all_pass = bool(
        prov_ok and happy_ok and short_read_and_status_ok and schema_cases_ok
        and cap_ok and partial_ok and abort_ok and verifier_tamper_ok and validation_ok
    )
    det = {
        "schema": f"{PROBE_SCHEMA}_offline_ut",
        "offline_provenance_1b7f": prov,
        "plan_all_len": len(plan_all),
        "plan_all_sha256": _sha256_bytes(_canon_bytes(plan_all)),
        "prov_ok": prov_ok,
        "happy_ok": happy_ok,
        "short_read_and_status_ok": short_read_and_status_ok,
        "schema_cases_ok": schema_cases_ok,
        "cap_ok": cap_ok,
        "partial_ok": partial_ok,
        "abort_ok": abort_ok,
        "verifier_tamper_ok": verifier_tamper_ok,
        "validation_ok": validation_ok,
        "all_pass": all_pass,
    }
    out = {
        "deterministic_payload": det,
        "det_payload_sha256": _sha256_bytes(_canon_bytes(det)),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "env": ctrl_env, "seccomp": seccomp_info},
    }
    _write_immutable_excl_json(out_json, out)
    print(f"ENDPOINT_PROBE_V8_OFFLINE_UT_DONE all_pass={all_pass} det_sha={out['det_payload_sha256']}")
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
    prov = _verify_1b7f_offline_provenance()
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
            "offline_provenance_1b7f": prov,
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
        tw = Path(tempfile.mkdtemp(prefix="card8_probe_v8_"))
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
    ap = argparse.ArgumentParser(description="Offline-Proven-1999 1B7F Minimal rcsb_entry_info Methodology Probe V8")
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
