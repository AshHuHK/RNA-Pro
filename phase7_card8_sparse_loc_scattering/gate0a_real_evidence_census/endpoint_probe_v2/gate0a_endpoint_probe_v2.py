#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Strictly Focused, Zero-Business-Data
SASBDB Endpoint Status & Static API-Index Probe (`gate0a_endpoint_probe_v2.py`).

Closes 100% of Codex #1 `§413.3 (#1–#4)` while preserving `V1.3` and `endpoint_probe_v1/` untouched:
  1. Focused strictly on the known `SASBDB` HTTP 404 failure (`5` zero-body `HEAD` status checks +
     `1` pure API-root `GET https://www.sasbdb.org/rest-api/`, ZERO `BMRB`/`RCSB`/`EuropePMC`
     bulk/dynamic requests, ZERO business records, explicit `--probe-names` subset selection,
     full post-cutoff date ban covering `[2025-07-01, 2027-12-31]`);
  2. Strict minimal-disclosure redaction (`§403` / `§413.3 #2`): ZERO raw previews, ZERO error text,
     ZERO dynamic JSON keys, ZERO raw exception strings, ZERO arbitrary redirect targets — outputs
     only fixed enum categories, HTTP status, sanitized MIME token, integer Content-Length,
     allowlisted HTTP methods, same-host static `/rest-api/...` redirect route (else `REDACTED`),
     delivered bytes, completeness enum, SHA-256, and strictly lowercase static `/rest-api/...` routes;
  3. True hard `65,536 B` stream delivery cap (`§413.3 #3`): reads via `while remaining > 0: resp.read(remaining)`
     so delivered bytes NEVER exceed `65,536` (never reads byte `65,537`); `HEAD` and `HTTPError`
     read `0` bytes (`NOT_READ`); distinguishes `EOF_CONFIRMED_UNDER_CAP` vs `AT_CAP_EOF_UNKNOWN`;
  4. Hardened once-only lock & 3-way terminal state machine (`§413.3 #4`): verifies frozen script
     `0o444 0:0`, plan, Clash env+TCP, and unused lock/output BEFORE `PROBE_START_LOCK.json`; wraps
     ALL post-lock prep, worker execution, and receipt audit inside `try/except/finally` so every
     path records immutable `PROBE_TERMINAL_STATE.json` (`COMPLETED_ONCE_VERIFIED` vs
     `COMPLETED_WITH_ABORT_OR_ERROR` vs `FAILED_HALTED`).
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
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

PROBE_SCHEMA = "phase7_card8_gate0a_endpoint_probe_v2"
MAX_PROBE_REQUESTS = 6
MAX_READ_BYTES = 65536  # True hard stream delivery ceiling (NEVER reads byte 65537!)
DEFAULT_WALL_S = 60.0
DEFAULT_TIMEOUT_S = 15.0

ALLOWED_HOSTS = frozenset({"www.sasbdb.org"})
ALLOWED_METHODS = frozenset({"HEAD", "GET"})
ALLOWED_HTTP_ALLOW_TOKENS = frozenset({"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"})

# Covers full governing post-cutoff window 2025-07-01 onward (`Pre-Lock v1.0 §5 L196`, `Codex #1 §413.3 #1`, `Codex #2 §251 #3`)
FORBIDDEN_POST_CUTOFF_RE = re.compile(r"(2025-(?:0[7-9]|1[0-2])|2026-\d\d|2027-\d\d)")
MEDIA_TYPE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+$")
STATIC_REDIRECT_ROUTE_RE = re.compile(r"^/rest-api/(?:v[0-9]+/)?[a-z_./-]{0,80}(?:\?format=json)?$")
STATIC_API_ROUTE_EXTRACT_RE = re.compile(r"/rest-api/(?:v[0-9]+/)?[a-z_./{}-]{1,80}")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

FIXED_PROBE_PLAN: Tuple[Dict[str, Any], ...] = (
    {
        "name": "sasbdb_v1_3_all_json_head",
        "category": "SASBDB_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.sasbdb.org/rest-api/entry/summary/all.json",
        "read_body": False,
    },
    {
        "name": "sasbdb_all_json_slash_head",
        "category": "SASBDB_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.sasbdb.org/rest-api/entry/summary/all.json/",
        "read_body": False,
    },
    {
        "name": "sasbdb_all_format_json_head",
        "category": "SASBDB_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.sasbdb.org/rest-api/entry/summary/all/?format=json",
        "read_body": False,
    },
    {
        "name": "sasbdb_all_bare_head",
        "category": "SASBDB_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.sasbdb.org/rest-api/entry/summary/all/",
        "read_body": False,
    },
    {
        "name": "sasbdb_codes_all_head",
        "category": "SASBDB_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.sasbdb.org/rest-api/entry/codes/all.json/",
        "read_body": False,
    },
    {
        "name": "sasbdb_api_root_index_get",
        "category": "SASBDB_STATIC_API_ROOT_GET",
        "method": "GET",
        "url": "https://www.sasbdb.org/rest-api/",
        "read_body": True,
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


def _validate_probe_item(item: Dict[str, Any]) -> Tuple[str, str, bool]:
    url = str(item["url"])
    method = str(item["method"]).upper()
    read_body = bool(item.get("read_body", False))
    if method not in ALLOWED_METHODS:
        raise RuntimeError(f"ERR_PROBE_BAD_METHOD:{method}")
    if method == "HEAD" and read_body:
        raise RuntimeError("ERR_PROBE_HEAD_MUST_NOT_READ_BODY")
    pr = urllib.parse.urlparse(url)
    if pr.scheme != "https" or (pr.hostname or "").lower() not in ALLOWED_HOSTS:
        raise RuntimeError(f"ERR_PROBE_HOST_OR_SCHEME_FORBIDDEN:{item.get('name')}")
    if FORBIDDEN_POST_CUTOFF_RE.search(url):
        raise RuntimeError(f"ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN:{item.get('name')}")
    return url, method, read_body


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


def _sanitize_media_type(raw_ct: Optional[str]) -> str:
    if not raw_ct:
        return "ABSENT"
    mt = str(raw_ct).split(";")[0].strip().lower()
    return mt if MEDIA_TYPE_RE.fullmatch(mt) else "NON_STANDARD_REDACTED"


def _sanitize_content_length(raw_cl: Optional[str]) -> Optional[int]:
    if raw_cl is None:
        return None
    s = str(raw_cl).strip()
    if s.isdigit():
        return int(s)
    return None


def _sanitize_allow(raw_allow: Optional[str]) -> Optional[List[str]]:
    if not raw_allow:
        return None
    toks = sorted({t.strip().upper() for t in str(raw_allow).split(",") if t.strip().upper() in ALLOWED_HTTP_ALLOW_TOKENS})
    return toks


def _sanitize_redirect_location(raw_loc: Optional[str]) -> Dict[str, Any]:
    if not raw_loc:
        return {"has_location": False, "same_host_https": False, "static_route": None}
    pr = urllib.parse.urlparse(str(raw_loc).strip())
    # Allow relative same-host paths or explicit https://www.sasbdb.org/...
    same_host = (
        (pr.scheme == "" and pr.netloc == "")
        or (pr.scheme == "https" and (pr.hostname or "").lower() in ALLOWED_HOSTS and pr.port in (None, 443))
    )
    route = pr.path + (f"?{pr.query}" if pr.query else "")
    if same_host and STATIC_REDIRECT_ROUTE_RE.fullmatch(route) and not FORBIDDEN_POST_CUTOFF_RE.search(route):
        return {"has_location": True, "same_host_https": True, "static_route": route}
    return {"has_location": True, "same_host_https": bool(same_host), "static_route": "REDACTED_NON_STATIC_REDIRECT"}


def _read_bounded_exact(resp: Any, max_bytes: int) -> Tuple[bytes, str]:
    """
    Reads strictly AT MOST `max_bytes` bytes from `resp` (NEVER reads `max_bytes + 1`!).
    Returns `(data, completeness)` where `completeness` is:
      - `EOF_CONFIRMED_UNDER_CAP` if EOF was observed strictly below `max_bytes`
      - `AT_CAP_EOF_UNKNOWN` if `len(data) == max_bytes` (stopped immediately without extra read!).
    """
    buf = bytearray()
    eof_seen = False
    while len(buf) < max_bytes:
        rem = max_bytes - len(buf)
        chunk = resp.read(rem)
        if not chunk:
            eof_seen = True
            break
        if len(chunk) > rem:
            # Defensive clamp in case a non-compliant mock stream returns more than requested
            buf.extend(chunk[:rem])
            break
        buf.extend(chunk)
    if eof_seen and len(buf) < max_bytes:
        return bytes(buf), "EOF_CONFIRMED_UNDER_CAP"
    return bytes(buf), "AT_CAP_EOF_UNKNOWN"


def _summarize_static_api_root(raw: bytes, completeness: str, media_type: str) -> Dict[str, Any]:
    """
    Minimal-disclosure summary for pure `/rest-api/` index ONLY (`#1 §413.3 #2`):
      - NEVER outputs raw text previews, error strings, or dynamic keys;
      - Extracts ONLY strictly lowercase static `/rest-api/...` path tokens (excluding post-cutoff dates).
    """
    parsed_json = False
    top_type: Optional[str] = None
    n_top_keys: Optional[int] = None
    static_routes: Set[str] = set()
    if completeness == "EOF_CONFIRMED_UNDER_CAP" and media_type == "application/json":
        try:
            obj = _load_json_strict_no_dup(raw)
            parsed_json = True
            top_type = type(obj).__name__
            if isinstance(obj, dict):
                n_top_keys = len(obj)
                for v in obj.values():
                    if isinstance(v, str):
                        for m in STATIC_API_ROUTE_EXTRACT_RE.findall(v):
                            if not FORBIDDEN_POST_CUTOFF_RE.search(m):
                                static_routes.add(m)
            elif isinstance(obj, list):
                n_top_keys = len(obj)
        except Exception:
            parsed_json = False
    # Also scan decoded text strictly for lowercase static `/rest-api/...` endpoint paths (no uppercase IDs, no raw snippets!)
    text = raw.decode("utf-8", errors="ignore")
    for m in STATIC_API_ROUTE_EXTRACT_RE.findall(text):
        if not FORBIDDEN_POST_CUTOFF_RE.search(m):
            static_routes.add(m)
    return {
        "bytes_delivered": len(raw),
        "read_completeness": completeness,
        "read_sha256": _sha256_bytes(raw),
        "parsed_strict_json": parsed_json,
        "top_type": top_type,
        "n_top_entries": n_top_keys,
        "static_api_routes": sorted(static_routes)[:50],
    }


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
    n_skipped = 0
    for item in plan:
        url, method, read_body = _validate_probe_item(item)
        req_sha = _sha256_bytes(_canon_bytes({"name": item["name"], "method": method, "url": url}))
        if proxy_hard_stopped or wall_exceeded or float(clock_fn()) >= deadline or n_sent >= MAX_PROBE_REQUESTS:
            if float(clock_fn()) >= deadline:
                wall_exceeded = True
            n_skipped += 1
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "outcome": "SKIPPED_ABORTED",
                "http_status": None, "error_category": ("PROXY_HARD_STOPPED" if proxy_hard_stopped else "WALL_TIME_EXCEEDED"),
                "bytes_delivered": 0, "body_read_status": "NOT_READ", "read_completeness": "NOT_READ",
                "read_sha256": None,
            })
            continue

        rem = deadline - float(clock_fn())
        eff_to = min(DEFAULT_TIMEOUT_S, rem)
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-EndpointProbe/2.0"}
        req = urllib.request.Request(url, data=None, headers=headers, method=method)
        n_sent += 1
        t_req_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            with open_call(req, timeout=eff_to) as resp:
                st = int(getattr(resp, "status", 200))
                mt = _sanitize_media_type(resp.headers.get("Content-Type"))
                cl = _sanitize_content_length(resp.headers.get("Content-Length"))
                allow = _sanitize_allow(resp.headers.get("Allow"))
                redir = _sanitize_redirect_location(resp.headers.get("Location"))
                if read_body:
                    raw, comp = _read_bounded_exact(resp, MAX_READ_BYTES)
                    body_summary = _summarize_static_api_root(raw, comp, mt)
                    b_deliv = body_summary["bytes_delivered"]
                    b_stat = "READ_NONEMPTY" if b_deliv > 0 else "READ_EMPTY"
                    r_sha = body_summary["read_sha256"]
                else:
                    body_summary = None
                    comp = "NOT_READ_HEAD_ONLY"
                    b_deliv = 0
                    b_stat = "NOT_READ"
                    r_sha = None
                over = float(clock_fn()) > deadline
                if over:
                    wall_exceeded = True
                results.append({
                    "name": item["name"], "category": item["category"], "method": method,
                    "request_sha256": req_sha, "utc": t_req_utc,
                    "outcome": ("OBSERVED_HTTP_LATE_OVER_DEADLINE" if over else "OBSERVED_HTTP"),
                    "http_status": st, "media_type": mt, "content_length_header": cl,
                    "allow_methods": allow, "redirect": redir,
                    "error_category": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over else None),
                    "bytes_delivered": b_deliv, "body_read_status": b_stat,
                    "read_completeness": comp, "read_sha256": r_sha,
                    "static_root_summary": body_summary,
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
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": ("OBSERVED_HTTP_ERROR_LATE_OVER_DEADLINE" if over else "OBSERVED_HTTP_STATUS"),
                "http_status": int(he.code), "media_type": mt, "content_length_header": cl,
                "allow_methods": allow, "redirect": redir,
                "error_category": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over else f"REMOTE_HTTP_{int(he.code)}"),
                "bytes_delivered": 0, "body_read_status": "NOT_READ",
                "read_completeness": "NOT_READ", "read_sha256": None,
                "static_root_summary": None,
            })
        except Exception as exc:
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
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "utc": t_req_utc,
                "outcome": "TRANSPORT_FAILURE",
                "http_status": None, "media_type": None, "content_length_header": None,
                "allow_methods": None, "redirect": {"has_location": False, "same_host_https": False, "static_route": None},
                "error_category": ecat,
                "bytes_delivered": 0, "body_read_status": "NOT_READ",
                "read_completeness": "NOT_READ", "read_sha256": None,
                "static_root_summary": None,
            })

    aborted = bool(proxy_hard_stopped or wall_exceeded or init_error_category is not None or n_skipped > 0)
    return {
        "schema": PROBE_SCHEMA,
        "selected_names": [it["name"] for it in plan],
        "plan_sha256": _sha256_bytes(_canon_bytes(plan)),
        "n_planned": len(plan),
        "n_sent": n_sent,
        "n_skipped": n_skipped,
        "max_read_bytes": MAX_READ_BYTES,
        "init_error_category": init_error_category,
        "proxy_hard_stopped": proxy_hard_stopped,
        "wall_exceeded": wall_exceeded,
        "probe_run_outcome": ("COMPLETED_WITH_ABORT_OR_ERROR" if aborted else "COMPLETED_ALL_PLANNED"),
        "results": results,
    }


def verify_probe_receipt(out_obj: Dict[str, Any], *, expected_plan: List[Dict[str, Any]]) -> Tuple[str, str]:
    """
    Verifies receipt conservation, byte ceiling, redaction invariants, and exact terminal state classification (`§413.3 #4`).
    Returns `(terminal_state, payload_sha256)`.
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
    n_p = pl.get("n_planned"); n_s = pl.get("n_sent"); n_k = pl.get("n_skipped")
    res = pl.get("results")
    if not isinstance(res, list) or len(res) != len(expected_plan):
        raise RuntimeError("ERR_PROBE_RECEIPT_LEN_MISMATCH")
    if n_p != len(expected_plan) or n_s + n_k != n_p or n_s > MAX_PROBE_REQUESTS:
        raise RuntimeError("ERR_PROBE_RECEIPT_COUNT_CONSERVATION_FAILED")
    for r in res:
        bd = r.get("bytes_delivered")
        if not isinstance(bd, int) or isinstance(bd, bool) or bd < 0 or bd > MAX_READ_BYTES:
            raise RuntimeError(f"ERR_PROBE_RECEIPT_BYTES_EXCEEDED:{bd}")
        if r.get("method") == "HEAD" and bd != 0:
            raise RuntimeError("ERR_PROBE_RECEIPT_HEAD_NONZERO_BYTES")
        if any(badk in r for badk in ("preview_utf8_512", "error_preview_512", "raw_text")):
            raise RuntimeError("ERR_PROBE_RECEIPT_FORBIDDEN_PREVIEW_KEY")
    aborted = bool(pl.get("proxy_hard_stopped") or pl.get("wall_exceeded") or pl.get("init_error_category") is not None or n_k > 0)
    if aborted:
        if pl.get("probe_run_outcome") != "COMPLETED_WITH_ABORT_OR_ERROR":
            raise RuntimeError("ERR_PROBE_RECEIPT_ABORT_OUTCOME_MISMATCH")
        return "COMPLETED_WITH_ABORT_OR_ERROR", calc_sha
    if pl.get("probe_run_outcome") != "COMPLETED_ALL_PLANNED":
        raise RuntimeError("ERR_PROBE_RECEIPT_OK_OUTCOME_MISMATCH")
    return "COMPLETED_ONCE_VERIFIED", calc_sha


def run_offline_ut(out_json: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    plan = select_probe_plan()

    # 1. Full post-cutoff date guard (covers 2025-07..12, 2026, 2027) + subset selector
    date_guard_ok = True
    for bad_d in ("2025-07-01", "2025-11-30", "2025-12-01", "2026-03-15", "2027-01-01"):
        try:
            _validate_probe_item({"name": "bad", "method": "HEAD", "url": f"https://www.sasbdb.org/rest-api/{bad_d}", "read_body": False})
            date_guard_ok = False
        except RuntimeError:
            pass
    sub_plan = select_probe_plan(["sasbdb_v1_3_all_json_head", "sasbdb_api_root_index_get"])
    subset_ok = (len(sub_plan) == 2 and [x["name"] for x in sub_plan] == ["sasbdb_v1_3_all_json_head", "sasbdb_api_root_index_get"])

    # 2. Exact hard 65,536 B stream delivery test for 65535 / 65536 / 65537 / 120000 B (`#1 §413.3 #3`)
    class _CountingStream:
        def __init__(self, n_total: int) -> None:
            self._data = b"a" * n_total
            self._pos = 0
            self.actually_delivered = 0
        def read(self, n: int = -1) -> bytes:
            if n < 0:
                chunk = self._data[self._pos:]
            else:
                chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            self.actually_delivered += len(chunk)
            return chunk

    stream_checks: List[Tuple[int, int, str]] = []
    for total_len in (65535, 65536, 65537, 120000):
        st_obj = _CountingStream(total_len)
        got, comp = _read_bounded_exact(st_obj, MAX_READ_BYTES)
        stream_checks.append((st_obj.actually_delivered, len(got), comp))
    exact_64k_stream_ok = (
        stream_checks == [
            (65535, 65535, "EOF_CONFIRMED_UNDER_CAP"),
            (65536, 65536, "AT_CAP_EOF_UNKNOWN"),
            (65536, 65536, "AT_CAP_EOF_UNKNOWN"),
            (65536, 65536, "AT_CAP_EOF_UNKNOWN"),
        ]
    )

    # 3. Minimal-disclosure redaction test (`#1 §413.3 #2`): synthetic sentinel NEVER leaks via body, dynamic key, Location, or error!
    sentinel = "SECRET_SENTINEL_MARKER_999"
    class _MockResp:
        def __init__(self, body: bytes, status: int = 200, headers: Optional[Dict[str, str]] = None) -> None:
            self._buf = io.BytesIO(body); self.status = status
            self.headers = headers or {"Content-Type": "application/json; charset=utf-8"}
        def read(self, n: int = -1) -> bytes: return self._buf.read(n)
        def __enter__(self) -> "_MockResp": return self
        def __exit__(self, *a: Any) -> None: pass

    def _op_redact(req: Any, timeout: float = 15.0) -> Any:
        u = req.full_url
        if u.endswith("all.json"):
            raise urllib.error.HTTPError(u, 404, f"Not Found {sentinel}", {"Content-Type": "text/html"}, io.BytesIO(sentinel.encode()))
        if u.endswith("all.json/"):
            raise urllib.error.HTTPError(u, 301, "Moved", {"Location": f"https://www.sasbdb.org/rest-api/entry/summary/all/?token={sentinel}", "Content-Type": "text/html"}, io.BytesIO(b""))
        if u.endswith("?format=json"):
            return _MockResp(b"", status=200, headers={"Content-Type": "application/json", "Content-Length": "12345", "Allow": "GET, HEAD, OPTIONS"})
        if u.endswith("/rest-api/"):
            payload = json.dumps({f"dyn_{sentinel}": "https://www.sasbdb.org/rest-api/entry/summary/all/", "note": sentinel}).encode()
            return _MockResp(payload, status=200, headers={"Content-Type": "application/json"})
        return _MockResp(b"", status=200, headers={"Content-Type": "application/json"})

    res_red = execute_probe_plan(plan=plan, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_redact, clock_fn=lambda: 0.0)
    red_json = _canon_bytes(res_red).decode("utf-8")
    by_nm = {r["name"]: r for r in res_red["results"]}
    ver_state_ok, _ = verify_probe_receipt({"probe_payload": res_red, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_red))}, expected_plan=plan)
    redaction_and_verify_ok = (
        sentinel not in red_json
        and ver_state_ok == "COMPLETED_ONCE_VERIFIED"
        and by_nm["sasbdb_v1_3_all_json_head"]["http_status"] == 404
        and by_nm["sasbdb_all_json_slash_head"]["redirect"]["static_route"] == "REDACTED_NON_STATIC_REDIRECT"
        and by_nm["sasbdb_api_root_index_get"]["static_root_summary"]["static_api_routes"] == ["/rest-api/entry/summary/all/"]
    )

    # 4. Terminal abort classification on startup proxy failure, local ConnectionRefusedError, & late wall-time (`#1 §413.3 #4`)
    res_init_dead = execute_probe_plan(plan=plan, proxy_check_fn=lambda probe_tcp=True: (_ for _ in ()).throw(RuntimeError("ERR_PROXY")), opener_open_fn=_op_redact, clock_fn=lambda: 0.0)
    st_init_dead, _ = verify_probe_receipt({"probe_payload": res_init_dead, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_init_dead))}, expected_plan=plan)

    clk = {"t": 0.0}
    def _op_late(req: Any, timeout: float = 15.0) -> Any:
        clk["t"] = 61.0
        return _MockResp(b"", status=200)
    res_late = execute_probe_plan(plan=plan, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_late, clock_fn=lambda: clk["t"], max_wall_s=60.0)
    st_late, _ = verify_probe_receipt({"probe_payload": res_late, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_late))}, expected_plan=plan)

    ref_cnt = {"n": 0}
    def _op_ref(req: Any, timeout: float = 15.0) -> Any:
        ref_cnt["n"] += 1
        raise urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, sentinel))
    res_ref = execute_probe_plan(plan=plan, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ref, clock_fn=lambda: 0.0)
    st_ref, _ = verify_probe_receipt({"probe_payload": res_ref, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res_ref))}, expected_plan=plan)
    abort_states_ok = (
        res_init_dead["n_sent"] == 0 and st_init_dead == "COMPLETED_WITH_ABORT_OR_ERROR"
        and res_late["n_sent"] == 1 and res_late["wall_exceeded"] is True and st_late == "COMPLETED_WITH_ABORT_OR_ERROR"
        and ref_cnt["n"] == 1 and res_ref["proxy_hard_stopped"] is True and st_ref == "COMPLETED_WITH_ABORT_OR_ERROR"
        and sentinel not in _canon_bytes(res_ref).decode("utf-8")
    )

    all_pass = bool(date_guard_ok and subset_ok and exact_64k_stream_ok and redaction_and_verify_ok and abort_states_ok)
    det = {
        "schema": f"{PROBE_SCHEMA}_offline_ut",
        "plan_len": len(plan),
        "plan_sha256": _sha256_bytes(_canon_bytes(plan)),
        "date_guard_ok": date_guard_ok,
        "subset_ok": subset_ok,
        "exact_64k_stream_ok": exact_64k_stream_ok,
        "redaction_and_verify_ok": redaction_and_verify_ok,
        "abort_states_ok": abort_states_ok,
        "all_pass": all_pass,
    }
    out = {
        "deterministic_payload": det,
        "det_payload_sha256": _sha256_bytes(_canon_bytes(det)),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "env": ctrl_env, "seccomp": seccomp_info},
    }
    _write_immutable_excl_json(out_json, out)
    print(f"ENDPOINT_PROBE_V2_OFFLINE_UT_DONE all_pass={all_pass} det_sha={out['det_payload_sha256']}")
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
        tw = Path(tempfile.mkdtemp(prefix="card8_probe_v2_"))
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
            term_state = "FAILED_HALTED"
            term_err = f"WORKER_NO_OUTPUT:rc={worker_rc}"
        else:
            rec_obj = _load_json_strict_no_dup(res_out.read_bytes())
            ver_st, payload_sha = verify_probe_receipt(rec_obj, expected_plan=plan)
            if ver_st == "COMPLETED_ONCE_VERIFIED" and worker_rc == 0:
                term_state = "COMPLETED_ONCE_VERIFIED"
            elif ver_st == "COMPLETED_WITH_ABORT_OR_ERROR" and worker_rc in (0, 3):
                term_state = "COMPLETED_WITH_ABORT_OR_ERROR"
            else:
                term_state = "FAILED_HALTED"
                term_err = f"STATE_RC_MISMATCH:ver={ver_st},rc={worker_rc}"
    except subprocess.TimeoutExpired:
        term_state = "FAILED_HALTED"
        term_err = "WORKER_SUPERVISOR_TIMEOUT"
        worker_rc = 124
    except Exception as exc:
        term_state = "FAILED_HALTED"
        term_err = f"CONTROLLER_EXCEPTION:{type(exc).__name__}"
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
    ap = argparse.ArgumentParser(description="Focused Zero-Business-Data SASBDB Endpoint Probe V2")
    ap.add_argument("--mode", choices=["offline_ut", "live_probe", "live_worker"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--lock-dir", default=None)
    ap.add_argument("--auth-record", default=None)
    ap.add_argument("--probe-names", default=None, help="Optional comma-separated subset of frozen probe names")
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
        return 0 if res["probe_run_outcome"] == "COMPLETED_ALL_PLANNED" else 3
    if not args.lock_dir or not args.auth_record:
        raise RuntimeError("ERR_PROBE_LIVE_MISSING_ARGS")
    return run_live_controller(Path(args.lock_dir), out_p, args.auth_record, ctrl_env, selected_names=sel)


if __name__ == "__main__":
    raise SystemExit(main())
