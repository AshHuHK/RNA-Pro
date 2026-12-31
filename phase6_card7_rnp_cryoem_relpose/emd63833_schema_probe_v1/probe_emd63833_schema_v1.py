#!/usr/bin/env python3
"""
Phase 6 Card #7 -> #7B Pre-Drafting Single-Shot Read-Only EMDB REST API v2 Schema Probe.
Authorized strictly by Codex #1 §337.4:
  - Executed ONCE by AGY as nobody (65534:65534), os.setgroups([]), python3 -I -B,
    single-threaded, CUDA_VISIBLE_DEVICES="".
  - Strictly ONE HTTPS GET to fixed URL `https://www.ebi.ac.uk/emdb/api/entry/EMD-63833`
    (no query parameters, no redirects, no retries, no direct fallback, no other URLs).
  - Strictly via Clash HTTP(S) proxy `http://127.0.0.1:7890` with full env verification
    (`http_proxy`/`HTTP_PROXY`/`https_proxy`/`HTTPS_PROXY=http://127.0.0.1:7890`,
     `all_proxy`/`ALL_PROXY=socks5h://127.0.0.1:7891`,
     `no_proxy`/`NO_PROXY=localhost,127.0.0.1,::1`).
  - Zero maps, zero half-maps, zero coordinates, zero other IDs.
  - Strictly metadata schema inspection only; NOT a v1.3 re-screen and confers ZERO
    eligibility status to 9U47 under Pre-Lock v1.3.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

TARGET_EMDB_ID = "EMD-63833"
TARGET_URL = f"https://www.ebi.ac.uk/emdb/api/entry/{TARGET_EMDB_ID}"
EXPECTED_HTTP_PROXY = "http://127.0.0.1:7890"
EXPECTED_SOCKS_PROXY = "socks5h://127.0.0.1:7891"
ALLOWED_NO_PROXY_SET = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_BYTES = 64 * 1024 * 1024
TIMEOUT_S = 60


class SchemaProbeError(RuntimeError):
    pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SchemaProbeError(f"HTTP_REDIRECT_FORBIDDEN: status={code} location={newurl!r}")


def verify_runtime_and_proxy_strict() -> Dict[str, Any]:
    uid = os.getuid()
    gid = os.getgid()
    euid = os.geteuid()
    egid = os.getegid()
    groups = sorted(os.getgroups())
    if uid != 65534 or gid != 65534 or euid != 65534 or egid != 65534:
        raise SchemaProbeError(f"MUST_RUN_AS_NOBODY_65534: uid={uid} gid={gid} euid={euid} egid={egid}")
    if groups not in ([], [65534]):
        raise SchemaProbeError(f"SUPPLEMENTARY_GROUPS_FORBIDDEN: groups={groups}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SchemaProbeError(f"CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY: got={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    proxy_keys_http = ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY")
    proxy_keys_socks = ("all_proxy", "ALL_PROXY")
    proxy_keys_no = ("no_proxy", "NO_PROXY")

    snap: Dict[str, str] = {}
    for k in proxy_keys_http:
        v = os.environ.get(k)
        if v != EXPECTED_HTTP_PROXY:
            raise SchemaProbeError(f"PROXY_ENV_MISMATCH: {k}={v!r} expected={EXPECTED_HTTP_PROXY!r}")
        snap[k] = v
    for k in proxy_keys_socks:
        v = os.environ.get(k)
        if v != EXPECTED_SOCKS_PROXY:
            raise SchemaProbeError(f"SOCKS_PROXY_ENV_MISMATCH: {k}={v!r} expected={EXPECTED_SOCKS_PROXY!r}")
        snap[k] = v
    for k in proxy_keys_no:
        v = os.environ.get(k)
        if v is None:
            raise SchemaProbeError(f"NO_PROXY_MISSING: {k}")
        parts = [p.strip() for p in v.split(",") if p.strip()]
        if set(parts) != ALLOWED_NO_PROXY_SET or len(parts) != len(ALLOWED_NO_PROXY_SET):
            raise SchemaProbeError(f"NO_PROXY_MISMATCH: {k}={v!r} allowed={sorted(ALLOWED_NO_PROXY_SET)}")
        snap[k] = v

    return {
        "uid": uid,
        "gid": gid,
        "groups": groups,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sys_flags_isolated": bool(sys.flags.isolated),
        "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        "proxy_env_snapshot": snap,
    }


def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SchemaProbeError(f"DUPLICATE_JSON_KEY: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite(tok: str) -> Any:
    raise SchemaProbeError(f"NONFINITE_JSON_CONSTANT: {tok!r}")


def describe_schema(obj: Any, depth: int = 0, max_depth: int = 7) -> Any:
    if depth >= max_depth:
        return f"<{type(obj).__name__}:max_depth>"
    if obj is None or isinstance(obj, bool):
        return {"type": type(obj).__name__, "value": obj}
    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return {"type": "nonfinite_float", "value": repr(obj)}
        return {"type": type(obj).__name__, "value": obj}
    if isinstance(obj, str):
        return {"type": "str", "len": len(obj), "value": obj if len(obj) <= 120 else (obj[:117] + "...")}
    if isinstance(obj, list):
        return {
            "type": "list",
            "len": len(obj),
            "items": [describe_schema(x, depth + 1, max_depth) for x in obj[:8]],
            "truncated": len(obj) > 8,
        }
    if isinstance(obj, dict):
        return {k: describe_schema(v, depth + 1, max_depth) for k, v in sorted(obj.items())}
    return {"type": type(obj).__name__}


def single_shot_get_emdb_metadata() -> Tuple[bytes, Dict[str, Any]]:
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = True
    ssl_ctx.verify_mode = ssl.CERT_REQUIRED

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({
            "http": EXPECTED_HTTP_PROXY,
            "https": EXPECTED_HTTP_PROXY,
        }),
        urllib.request.HTTPSHandler(context=ssl_ctx),
        _NoRedirectHandler(),
    )
    req = urllib.request.Request(
        TARGET_URL,
        method="GET",
        headers={
            "Accept": "application/json",
            "User-Agent": "RFMcoFold-Card7B-EMDBSchemaProbe/1.0",
        },
    )

    t0 = time.monotonic()
    utc_req = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with opener.open(req, timeout=TIMEOUT_S) as resp:
            status = int(resp.status)
            final_url = str(resp.geturl())
            ctype_raw = str(resp.headers.get("Content-Type") or "")
            raw = resp.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise SchemaProbeError(f"HTTP_ERROR: code={exc.code} reason={exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise SchemaProbeError(f"URL_OR_PROXY_ERROR: {exc.reason}") from exc
    elapsed_s = round(time.monotonic() - t0, 6)

    if status != 200:
        raise SchemaProbeError(f"UNEXPECTED_HTTP_STATUS: {status}")
    if final_url != TARGET_URL:
        raise SchemaProbeError(f"FINAL_URL_MISMATCH: got={final_url!r} expected={TARGET_URL!r}")
    media_type = ctype_raw.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise SchemaProbeError(f"UNEXPECTED_CONTENT_TYPE: {ctype_raw!r}")
    if len(raw) == 0:
        raise SchemaProbeError("EMPTY_RESPONSE_BODY")
    if len(raw) > MAX_BYTES:
        raise SchemaProbeError(f"RESPONSE_EXCEEDS_64MIB: >{MAX_BYTES}")

    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SchemaProbeError(f"INVALID_UTF8: {exc}") from exc

    parsed = json.loads(
        text,
        object_pairs_hook=_reject_dup_keys,
        parse_constant=_reject_nonfinite,
    )
    if not isinstance(parsed, dict):
        raise SchemaProbeError(f"ROOT_NOT_JSON_OBJECT: got={type(parsed).__name__}")

    got_id = parsed.get("emdb_id")
    if got_id != TARGET_EMDB_ID:
        raise SchemaProbeError(f"EMDB_ID_MISMATCH: got={got_id!r} expected={TARGET_EMDB_ID!r}")

    meta = {
        "request_utc": utc_req,
        "elapsed_s": elapsed_s,
        "url": TARGET_URL,
        "final_url": final_url,
        "http_status": status,
        "content_type": ctype_raw,
        "media_type": media_type,
        "raw_bytes": len(raw),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "parsed": parsed,
    }
    return raw, meta


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: probe_emd63833_schema_v1.py <out_dir>")
    out_dir = Path(sys.argv[1])
    if not out_dir.is_dir():
        raise SchemaProbeError(f"OUT_DIR_MISSING: {out_dir}")

    raw_path = out_dir / "emd63833_raw_metadata.json"
    audit_path = out_dir / "emd63833_schema_audit.json"
    if raw_path.exists() or audit_path.exists():
        raise SchemaProbeError("REFUSING_TO_OVERWRITE_EXISTING_OUTPUT")

    runtime = verify_runtime_and_proxy_strict()
    raw_bytes, meta = single_shot_get_emdb_metadata()
    parsed = meta["parsed"]

    # Write exact raw response bytes using O_CREAT | O_EXCL
    fd = os.open(str(raw_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        os.write(fd, raw_bytes)
    finally:
        os.close(fd)

    map_blk = parsed.get("map")
    interp = parsed.get("interpretation")
    sdet = parsed.get("structure_determination_list")
    xref = parsed.get("crossreferences")
    sample = parsed.get("sample")
    admin = parsed.get("admin")

    audit = {
        "schema": "phase6_card7b_emd63833_single_shot_schema_probe_v1",
        "authorization": "Codex #1 §337.4 single-shot read-only metadata GET for fixed EMD-63833",
        "scope_disclaimer": "Independent public metadata schema verification ONLY; NOT a Pre-Lock v1.3 re-screen and confers ZERO eligibility status to 9U47.",
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": runtime,
        "http_audit": {
            "request_utc": meta["request_utc"],
            "elapsed_s": meta["elapsed_s"],
            "url": meta["url"],
            "final_url": meta["final_url"],
            "http_status": meta["http_status"],
            "content_type": meta["content_type"],
            "media_type": meta["media_type"],
            "raw_bytes": meta["raw_bytes"],
            "raw_sha256": meta["raw_sha256"],
            "attempts": 1,
            "redirects_allowed": False,
            "retries_allowed": False,
        },
        "top_level_keys": sorted(parsed.keys()),
        "emdb_id": parsed.get("emdb_id"),
        "schema_extracts": {
            "admin": describe_schema(admin),
            "map": describe_schema(map_blk),
            "interpretation": describe_schema(interp),
            "structure_determination_list": describe_schema(sdet),
            "crossreferences": describe_schema(xref),
            "sample": describe_schema(sample),
        },
    }
    audit_bytes = (json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    fd2 = os.open(str(audit_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        os.write(fd2, audit_bytes)
    finally:
        os.close(fd2)

    audit_sha = hashlib.sha256(audit_bytes).hexdigest()
    print(
        f"EMD63833_SCHEMA_PROBE_V1_DONE status=200 raw_bytes={meta['raw_bytes']} "
        f"raw_sha256={meta['raw_sha256']} audit_sha256={audit_sha}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
