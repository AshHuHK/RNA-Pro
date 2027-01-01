#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Strictly Bounded, Zero-Post-Cutoff-Window
Public API Endpoint & Schema Probe (`gate0a_endpoint_probe_v1.py`).

Purpose:
  Following the sealed single-shot `V1.3` live failure on Request #1
  (`GET https://www.sasbdb.org/rest-api/entry/summary/all.json -> HTTP 404`,
  `0` requests sent to `BMRB`, `RCSB_SEARCH`, `RCSB_GRAPHQL`, `H80`, `EuropePMC`,
  `0` post-cutoff window entries exposed), this frozen single-shot tool verifies
  ONLY the exact live HTTP endpoint URLs, redirect headers, Content-Types, and
  top-level JSON schemas of the 5 public metadata sources using:
    - Public API root/endpoint checks (64 KiB hard read cap — NEVER downloads full dumps)
    - Single pre-cutoff historical PDB `9J8P` (already inside frozen `H80`, `<= 2025-06-30`)
    - Single ancient SASBDB entry `SASDA52` (2014 lysozyme)
    - ZERO post-cutoff window queries (hard-enforced regex ban on 2025-12 / 2026 / 2027 dates)
    - Mandatory Clash proxy (`http://127.0.0.1:7890`), root-to-`nobody` drop, single-shot
      `O_CREAT|O_EXCL` lock, `max_requests = 10`, `max_bytes_per_resp = 65536`, `max_wall_s = 60`.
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
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

THIS_DIR = Path(__file__).resolve().parent
GATE0A_DIR = THIS_DIR.parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
FROZEN_CENSUS_V1_3 = (GATE0A_DIR / "card8_gate0a_census_v1_3.py").resolve()
FROZEN_CENSUS_V1_3_SHA256 = "efc45d20325aa0fc52504a662840cdf6b7f8c3201b95c35f6c9f1f5df0d89edb"

MAX_PROBE_REQUESTS = 10
MAX_READ_BYTES = 65536  # 64 KiB hard cap per response
DEFAULT_WALL_S = 60.0
DEFAULT_TIMEOUT_S = 15.0

ALLOWED_HOSTS = frozenset({
    "www.sasbdb.org",
    "api.bmrb.io",
    "search.rcsb.org",
    "data.rcsb.org",
    "www.ebi.ac.uk",
})
FORBIDDEN_POST_CUTOFF_RE = re.compile(r"(2025-12|2026-\d\d|2027-\d\d)")
PROBE_SCHEMA = "phase7_card8_gate0a_endpoint_probe_v1"


def _canon_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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
    return hashlib.sha256(raw).hexdigest()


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
            raise RuntimeError(f"ERR_CLASH_PROXY_REQUIRED:{pk}={os.environ.get(pk)!r}")
    for sk in ("all_proxy", "ALL_PROXY"):
        val = os.environ.get(sk)
        if val is not None and val != "socks5h://127.0.0.1:7891":
            raise RuntimeError(f"ERR_CLASH_BAD_SOCKS_PROXY:{sk}={val!r}")
    allowed_np = frozenset({"localhost", "127.0.0.1", "::1"})
    for nk in ("no_proxy", "NO_PROXY"):
        nv = os.environ.get(nk)
        if nv:
            toks = {t.strip().lower() for t in nv.split(",") if t.strip()}
            if not toks.issubset(allowed_np):
                raise RuntimeError(f"ERR_CLASH_FORBIDDEN_NO_PROXY:{nk}={nv!r}")
    if probe_tcp:
        try:
            with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
                pass
        except OSError as exc:
            raise RuntimeError(f"ERR_CLASH_PROXY_UNREACHABLE:127.0.0.1:7890:{exc}") from exc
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


def _validate_probe_item(item: Dict[str, Any]) -> Tuple[str, str, Optional[bytes]]:
    url = str(item["url"])
    method = str(item["method"]).upper()
    if method not in ("GET", "POST"):
        raise RuntimeError(f"ERR_PROBE_BAD_METHOD:{method}")
    pr = urllib.parse.urlparse(url)
    if pr.scheme != "https" or (pr.hostname or "").lower() not in ALLOWED_HOSTS:
        raise RuntimeError(f"ERR_PROBE_HOST_OR_SCHEME_FORBIDDEN:{url}")
    if FORBIDDEN_POST_CUTOFF_RE.search(url):
        raise RuntimeError(f"ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN_IN_URL:{url}")
    body_obj = item.get("json_body")
    body_bytes: Optional[bytes] = None
    if body_obj is not None:
        body_bytes = _canon_bytes(body_obj)
        if FORBIDDEN_POST_CUTOFF_RE.search(body_bytes.decode("utf-8")):
            raise RuntimeError("ERR_PROBE_POST_CUTOFF_DATE_FORBIDDEN_IN_BODY")
    return url, method, body_bytes


def _load_frozen_v1_3_gql_queries() -> Tuple[str, str]:
    actual_sha = _sha256_file(FROZEN_CENSUS_V1_3)
    if actual_sha != FROZEN_CENSUS_V1_3_SHA256:
        raise RuntimeError(f"ERR_CENSUS_V1_3_SHA_MISMATCH:{actual_sha}")
    if str(GATE0A_DIR) not in sys.path:
        sys.path.insert(0, str(GATE0A_DIR))
    import card8_gate0a_census_v1_3 as cen13
    return str(cen13.RCSB_ENTRY_METADATA_GQL), str(cen13.RCSB_HISTORICAL_80_PROT_GQL)


def build_probe_plan() -> List[Dict[str, Any]]:
    entry_gql, h80_gql = _load_frozen_v1_3_gql_queries()
    plan = [
        {"name": "sasbdb_all_json_slash", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/summary/all.json/", "json_body": None},
        {"name": "sasbdb_all_format_json", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/summary/all/?format=json", "json_body": None},
        {"name": "sasbdb_api_root", "method": "GET", "url": "https://www.sasbdb.org/rest-api/", "json_body": None},
        {"name": "sasbdb_codes_all", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/codes/all.json/", "json_body": None},
        {"name": "sasbdb_single_entry_sasda52", "method": "GET", "url": "https://www.sasbdb.org/rest-api/entry/summary/SASDA52.json/", "json_body": None},
        {"name": "bmrb_pdb_to_bmrb_prefix", "method": "GET", "url": "https://api.bmrb.io/v2/mappings/pdb/bmrb?match_type=exact", "json_body": None},
        {
            "name": "rcsb_search_hist_9j8p",
            "method": "POST",
            "url": "https://search.rcsb.org/rcsbsearch/v2/query",
            "json_body": {
                "query": {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {"attribute": "rcsb_id", "operator": "exact_match", "value": "9J8P"},
                },
                "return_type": "entry",
                "request_options": {"paginate": {"start": 0, "rows": 1}},
            },
        },
        {
            "name": "rcsb_gql_entry_hist_9j8p",
            "method": "POST",
            "url": "https://data.rcsb.org/graphql",
            "json_body": {"query": entry_gql, "variables": {"ids": ["9J8P"]}},
        },
        {
            "name": "rcsb_gql_h80_hist_9j8p",
            "method": "POST",
            "url": "https://data.rcsb.org/graphql",
            "json_body": {"query": h80_gql, "variables": {"ids": ["9J8P"]}},
        },
        {
            "name": "epmc_hist_9j8p",
            "method": "GET",
            "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%229J8P%22&format=json&resultType=core&pageSize=1&cursorMark=*",
            "json_body": None,
        },
    ]
    if len(plan) > MAX_PROBE_REQUESTS:
        raise RuntimeError(f"ERR_PROBE_PLAN_EXCEEDS_CAP:{len(plan)}")
    for it in plan:
        _validate_probe_item(it)
    return plan


def _summarize_payload(raw: bytes, capped: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "bytes_read": len(raw),
        "capped_at_64kib": capped,
        "read_sha256": hashlib.sha256(raw).hexdigest(),
        "parsed_full_json": False,
        "top_type": None,
        "top_keys": None,
        "sample_item_keys": None,
        "preview_utf8_512": raw[:512].decode("utf-8", errors="replace"),
    }
    if not capped:
        try:
            obj = json.loads(raw.decode("utf-8", errors="strict"))
            out["parsed_full_json"] = True
            out["top_type"] = type(obj).__name__
            if isinstance(obj, dict):
                out["top_keys"] = sorted(str(k) for k in obj.keys())[:40]
                if "errors" in obj:
                    out["graphql_errors"] = obj["errors"]
                if isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("entries"), list):
                    ents = obj["data"]["entries"]
                    out["graphql_entries_len"] = len(ents)
                    if ents and isinstance(ents[0], dict):
                        out["sample_item_keys"] = sorted(str(k) for k in ents[0].keys())[:40]
                if isinstance(obj.get("resultList"), dict) and isinstance(obj["resultList"].get("result"), list):
                    rs = obj["resultList"]["result"]
                    out["epmc_hitCount"] = obj.get("hitCount")
                    out["epmc_nextCursorMark_present"] = ("nextCursorMark" in obj)
                    if rs and isinstance(rs[0], dict):
                        out["sample_item_keys"] = sorted(str(k) for k in rs[0].keys())[:40]
            elif isinstance(obj, list):
                out["list_len"] = len(obj)
                if obj and isinstance(obj[0], dict):
                    out["sample_item_keys"] = sorted(str(k) for k in obj[0].keys())[:40]
        except Exception:
            pass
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
    init_err: Optional[str] = None
    try:
        proxy_check_fn(probe_tcp=True)
    except Exception as exc:
        init_err = f"{type(exc).__name__}:{exc}"
        proxy_hard_stopped = True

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
    for item in plan:
        url, method, body = _validate_probe_item(item)
        if proxy_hard_stopped or wall_exceeded or float(clock_fn()) >= deadline or n_sent >= MAX_PROBE_REQUESTS:
            if float(clock_fn()) >= deadline:
                wall_exceeded = True
            results.append({"name": item["name"], "url": url, "method": method, "status": "SKIPPED_ABORTED"})
            continue
        rem = deadline - float(clock_fn())
        eff_to = min(DEFAULT_TIMEOUT_S, rem)
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-EndpointProbe/1.0"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        n_sent += 1
        try:
            with open_call(req, timeout=eff_to) as resp:
                st = int(getattr(resp, "status", 200))
                ctype = str(resp.headers.get("Content-Type", ""))
                loc = resp.headers.get("Location")
                chunk = resp.read(MAX_READ_BYTES + 1)
                capped = len(chunk) > MAX_READ_BYTES
                if capped:
                    chunk = chunk[:MAX_READ_BYTES]
                rec = {
                    "name": item["name"], "url": url, "method": method,
                    "http_status": st, "content_type": ctype, "location": loc,
                    "error": None, "summary": _summarize_payload(chunk, capped),
                }
                results.append(rec)
        except urllib.error.HTTPError as he:
            loc = he.headers.get("Location") if getattr(he, "headers", None) else None
            ctype = str(he.headers.get("Content-Type", "")) if getattr(he, "headers", None) else ""
            try:
                ebody = he.read(4096)
            except Exception:
                ebody = b""
            results.append({
                "name": item["name"], "url": url, "method": method,
                "http_status": int(he.code), "content_type": ctype, "location": loc,
                "error": f"HTTPError:{he.code}",
                "error_preview_512": ebody[:512].decode("utf-8", errors="replace"),
            })
        except Exception as exc:
            if _is_local_proxy_conn_error(exc):
                proxy_hard_stopped = True
                results.append({"name": item["name"], "url": url, "method": method, "http_status": None, "error": f"PROXY_CONN_REFUSED:{exc}"})
            else:
                try:
                    proxy_check_fn(probe_tcp=True)
                except Exception as pexc:
                    proxy_hard_stopped = True
                    results.append({"name": item["name"], "url": url, "method": method, "http_status": None, "error": f"PROXY_UNREACHABLE_AFTER_ERR:{pexc}"})
                else:
                    results.append({"name": item["name"], "url": url, "method": method, "http_status": None, "error": f"{type(exc).__name__}:{exc}"})
        if float(clock_fn()) > deadline:
            wall_exceeded = True

    return {
        "schema": PROBE_SCHEMA,
        "census_v1_3_sha256": FROZEN_CENSUS_V1_3_SHA256,
        "n_planned": len(plan),
        "n_sent": n_sent,
        "max_read_bytes": MAX_READ_BYTES,
        "init_error": init_err,
        "proxy_hard_stopped": proxy_hard_stopped,
        "wall_exceeded": wall_exceeded,
        "results": results,
    }


def run_offline_ut(out_json: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    plan = build_probe_plan()

    # Test 1: post-cutoff date guard rejects 2025-12 / 2026 / 2027
    date_guard_ok = True
    for bad in (
        {"name": "b1", "method": "GET", "url": "https://www.sasbdb.org/rest-api/2026-01-01", "json_body": None},
        {"name": "b2", "method": "POST", "url": "https://search.rcsb.org/rcsbsearch/v2/query", "json_body": {"d": "2025-12-01"}},
    ):
        try:
            _validate_probe_item(bad)
            date_guard_ok = False
        except RuntimeError:
            pass

    # Test 2: 64 KiB cap + 301 Location capture + remote 404 separation
    class _MockResp:
        def __init__(self, body: bytes, status: int = 200, ctype: str = "application/json", loc: Optional[str] = None) -> None:
            self._buf = io.BytesIO(body); self.status = status
            self.headers = {"Content-Type": ctype}
            if loc:
                self.headers["Location"] = loc
        def read(self, n: int = -1) -> bytes: return self._buf.read(n)
        def __enter__(self) -> "_MockResp": return self
        def __exit__(self, *a: Any) -> None: pass

    def _op_ok(req: Any, timeout: float = 15.0) -> Any:
        u = req.full_url
        if "bmrb" in u:
            return _MockResp(b"[" + (b'{"pdb_id":"1AAA","bmrb_ids":["1"]},' * 4000) + b"]")  # > 120 KiB -> must cap at 64 KiB!
        if "all.json/" in u:
            raise urllib.error.HTTPError(u, 301, "Moved", {"Location": "https://www.sasbdb.org/rest-api/entry/summary/all/?format=json", "Content-Type": "text/html"}, io.BytesIO(b"moved"))
        return _MockResp(b'{"ok":true,"data":{"entries":[{"rcsb_id":"9J8P"}]}}')

    res_ok = execute_probe_plan(plan=plan, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ok, clock_fn=lambda: 0.0)
    by_name = {r["name"]: r for r in res_ok["results"]}
    cap_64k_ok = (
        res_ok["n_sent"] == len(plan)
        and by_name["bmrb_pdb_to_bmrb_prefix"]["summary"]["bytes_read"] == MAX_READ_BYTES
        and by_name["bmrb_pdb_to_bmrb_prefix"]["summary"]["capped_at_64kib"] is True
        and by_name["sasbdb_all_json_slash"]["http_status"] == 301
        and by_name["sasbdb_all_json_slash"]["location"] == "https://www.sasbdb.org/rest-api/entry/summary/all/?format=json"
    )

    # Test 3: local Clash ConnectionRefusedError stops all remaining probes immediately (0 subsequent calls!)
    ref_calls = {"n": 0}
    def _op_ref(req: Any, timeout: float = 15.0) -> Any:
        ref_calls["n"] += 1
        raise urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"))
    res_ref = execute_probe_plan(plan=plan, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ref, clock_fn=lambda: 0.0)
    proxy_stop_ok = (
        ref_calls["n"] == 1
        and res_ref["proxy_hard_stopped"] is True
        and res_ref["n_sent"] == 1
        and sum(1 for r in res_ref["results"] if r.get("status") == "SKIPPED_ABORTED") == len(plan) - 1
    )

    all_pass = bool(date_guard_ok and cap_64k_ok and proxy_stop_ok)
    det = {
        "schema": f"{PROBE_SCHEMA}_offline_ut",
        "plan_len": len(plan),
        "plan_sha256": hashlib.sha256(_canon_bytes(plan)).hexdigest(),
        "date_guard_ok": date_guard_ok,
        "cap_64k_ok": cap_64k_ok,
        "proxy_stop_ok": proxy_stop_ok,
        "all_pass": all_pass,
    }
    out = {
        "deterministic_payload": det,
        "det_payload_sha256": hashlib.sha256(_canon_bytes(det)).hexdigest(),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "env": ctrl_env, "seccomp": seccomp_info},
    }
    _write_immutable_excl_json(out_json, out)
    print(f"ENDPOINT_PROBE_V1_OFFLINE_UT_DONE all_pass={all_pass} det_sha={out['det_payload_sha256']}")
    return 0 if all_pass else 1


def run_live_controller(lock_dir: Path, out_json: Path, auth_record: str, ctrl_env: Dict[str, Any]) -> int:
    if ctrl_env["role"] != "root_controller":
        raise RuntimeError("ERR_PROBE_LIVE_REQUIRES_ROOT")
    if not auth_record or len(auth_record.strip()) < 8:
        raise RuntimeError("ERR_PROBE_MISSING_AUTH_RECORD")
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
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "census_v1_3_sha256": _sha256_file(FROZEN_CENSUS_V1_3),
            "auth_record": auth_record.strip(),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "out_json": str(res_out),
        },
    )
    out_dir = res_out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chown(out_dir, 65534, 65534); os.chmod(out_dir, 0o755)
    tw = Path(tempfile.mkdtemp(prefix="card8_probe_v1_"))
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
    try:
        cmd = [
            "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--",
            PROTENIX_PY, "-I", "-B", str(Path(__file__).resolve()),
            "--mode", "live_worker", "--out-json", str(res_out),
        ]
        proc = subprocess.run(cmd, shell=False, env=wenv, capture_output=True, timeout=DEFAULT_WALL_S + 30.0, close_fds=True, check=False)
        state = "COMPLETED_ONCE" if (proc.returncode == 0 and res_out.is_file()) else "FAILED"
        _write_immutable_excl_json(
            res_lock / "PROBE_TERMINAL_STATE.json",
            {
                "schema": f"{PROBE_SCHEMA}_terminal_state",
                "state": state,
                "returncode": int(proc.returncode),
                "start_lock_sha256": start_sha,
                "receipt_sha256": (_sha256_file(res_out) if res_out.is_file() else None),
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        return 0 if state == "COMPLETED_ONCE" else 2
    finally:
        shutil.rmtree(tw, ignore_errors=True)
        try:
            os.chmod(out_dir, 0o555)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Bounded Zero-Window Gate 0A Endpoint Schema Probe V1")
    ap.add_argument("--mode", choices=["offline_ut", "live_probe", "live_worker"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--lock-dir", default=None)
    ap.add_argument("--auth-record", default=None)
    args = ap.parse_args()
    ctrl_env = _verify_bootstrap_env(args.mode)
    out_p = Path(args.out_json).resolve()
    if args.mode == "offline_ut":
        seccomp_info = _install_seccomp_deny()
        return run_offline_ut(out_p, ctrl_env, seccomp_info)
    if args.mode == "live_worker":
        if ctrl_env["role"] != "unprivileged_nobody":
            raise RuntimeError("ERR_PROBE_WORKER_REQUIRES_NOBODY")
        plan = build_probe_plan()
        res = execute_probe_plan(plan=plan)
        out = {
            "probe_payload": res,
            "probe_payload_sha256": hashlib.sha256(_canon_bytes(res)).hexdigest(),
            "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "worker_env": ctrl_env},
        }
        _write_immutable_excl_json(out_p, out)
        return 0
    if not args.lock_dir or not args.auth_record:
        raise RuntimeError("ERR_PROBE_LIVE_MISSING_ARGS")
    return run_live_controller(Path(args.lock_dir), out_p, args.auth_record, ctrl_env)


if __name__ == "__main__":
    raise SystemExit(main())
