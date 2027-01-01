#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Offline-Proven-1999-Singleton (`1B7F`)
Minimal RCSB GraphQL BA1-Field, EuropePMC HEAD, & SASBDB Unmapped-UniProt HEAD Probe V5
(`gate0a_endpoint_probe_v5.py`).

Uses strictly:
  - `1B7F` (`canonical_pdb_id = "1B7F"`, `initial_release_date = "1999-05-03T00:00:00Z"`,
    26 years pre-cutoff) whose offline provenance is verified directly against frozen
    `exposed56_enrichment_live_v4_nobody.json` (`sha256 = 79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f`,
    bound in `card8_gate0a_historical80_manifest_v1_0.json` `40b8181d...`);
  - Synthetic non-existent placeholder `A0A000` for zero-body `HEAD` status check of SASBDB's
    unmapped-UniProt HTTP behavior (`200 []` vs `404`).

Plan (4 selectable items via `--probe-names`):
  1. `epmc_1b7f_head`: zero-body `HEAD` (`0 B` read) verifying EuropePMC search URL status on `1B7F`.
  2. `sasbdb_uniprot_unmapped_a0a000_head`: zero-body `HEAD` (`0 B` read) verifying SASBDB
     `/rest-api/entry/codes/uniprot/A0A000.json/` HTTP status (`200` vs `404`) for an unmapped UniProt ID.
  3. `rcsb_gql_ba1_with_asm_branched_1b7f_post`: minimal GraphQL POST on `1B7F` (ZERO sequences,
     ZERO titles, ZERO citations, ZERO UniProt IDs) testing the exact 4 unverified fields in
     `RCSB_ENTRY_METADATA_GQL` (`exptl`, `pdbx_database_related`, `pdbx_struct_assembly_gen`,
     `auth_asym_id`, and `assemblies.branched_entity_instances`).
  4. `rcsb_gql_ba1_with_entry_branched_1b7f_post`: same minimal GraphQL POST on `1B7F` using
     entry-level `branched_entities` instead of `assemblies.branched_entity_instances`.

Retains 100% of `v4` hardening: exact `<= 65,536 B` stream cap (never reads byte 65,537),
mid-stream partial-delivery byte and prefix SHA-256 accounting (`§417.3 #2`), strict 4-state
`identity_status` enum (`§417.3 #1`) with allowlisted field types populated ONLY on
`VERIFIED_EXACT` (`§419.3 #2`), ZERO string values or dynamic keys, mandatory Clash
`127.0.0.1:7890`, root-to-`nobody` drop, single-shot `O_CREAT|O_EXCL` lock, and immutable terminal state.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import itertools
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

PROBE_SCHEMA = "phase7_card8_gate0a_endpoint_probe_v5"
MAX_PROBE_REQUESTS = 4
MAX_READ_BYTES = 65536
DEFAULT_WALL_S = 60.0
DEFAULT_TIMEOUT_S = 15.0

ALLOWED_HOSTS = frozenset({"data.rcsb.org", "www.ebi.ac.uk", "www.sasbdb.org"})
ALLOWED_METHODS = frozenset({"HEAD", "POST"})
ALLOWED_HTTP_ALLOW_TOKENS = frozenset({"GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH", "DELETE"})

FORBIDDEN_POST_CUTOFF_RE = re.compile(r"(2025-(?:0[7-9]|1[0-2])|2026-\d\d|2027-\d\d)")
MEDIA_TYPE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+$")
STATIC_REDIRECT_ROUTE_RE = re.compile(
    r"^/(?:graphql|europepmc/webservices/rest/search|rest-api/entry/codes/uniprot/A0A000\.json/?)$"
)

# Minimal BA1-only GraphQL queries on 1999 pre-cutoff entry 1B7F (ZERO sequences, ZERO citations, ZERO UniProt IDs!)
GQL_BA1_WITH_ASM_BRANCHED = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    exptl { method }
    pdbx_database_related { db_name db_id content_type }
    assemblies {
      rcsb_assembly_container_identifiers { assembly_id }
      pdbx_struct_assembly_gen { asym_id_list oper_expression }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers { entity_id asym_id auth_asym_id }
      }
      nonpolymer_entity_instances {
        rcsb_nonpolymer_entity_instance_container_identifiers { asym_id }
      }
      branched_entity_instances {
        rcsb_branched_entity_instance_container_identifiers { asym_id }
      }
    }
  }
}
""".strip()

GQL_BA1_WITH_ENTRY_BRANCHED = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    exptl { method }
    pdbx_database_related { db_name db_id content_type }
    branched_entities {
      rcsb_branched_entity_container_identifiers { entity_id asym_ids }
    }
    assemblies {
      rcsb_assembly_container_identifiers { assembly_id }
      pdbx_struct_assembly_gen { asym_id_list oper_expression }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers { entity_id asym_id auth_asym_id }
      }
      nonpolymer_entity_instances {
        rcsb_nonpolymer_entity_instance_container_identifiers { asym_id }
      }
    }
  }
}
""".strip()

GQL_ENTRY_KEY_ALLOWLIST = frozenset({
    "rcsb_id", "exptl", "pdbx_database_related", "branched_entities", "assemblies",
})
GQL_ASM_KEY_ALLOWLIST = frozenset({
    "rcsb_assembly_container_identifiers", "pdbx_struct_assembly_gen",
    "polymer_entity_instances", "nonpolymer_entity_instances", "branched_entity_instances",
})

FIXED_PROBE_PLAN: Tuple[Dict[str, Any], ...] = (
    {
        "name": "epmc_1b7f_head",
        "category": "EPMC_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%221B7F%22&format=json&resultType=core&pageSize=1&cursorMark=*",
        "json_body": None,
        "schema_kind": None,
    },
    {
        "name": "sasbdb_uniprot_unmapped_a0a000_head",
        "category": "SASBDB_STATUS_HEAD",
        "method": "HEAD",
        "url": "https://www.sasbdb.org/rest-api/entry/codes/uniprot/A0A000.json/",
        "json_body": None,
        "schema_kind": None,
    },
    {
        "name": "rcsb_gql_ba1_with_asm_branched_1b7f_post",
        "category": "RCSB_GQL_BA1_MINIMAL_SCHEMA",
        "method": "POST",
        "url": "https://data.rcsb.org/graphql",
        "json_body": {"query": GQL_BA1_WITH_ASM_BRANCHED, "variables": {"ids": ["1B7F"]}},
        "schema_kind": "RCSB_1B7F_BA1",
    },
    {
        "name": "rcsb_gql_ba1_with_entry_branched_1b7f_post",
        "category": "RCSB_GQL_BA1_MINIMAL_SCHEMA",
        "method": "POST",
        "url": "https://data.rcsb.org/graphql",
        "json_body": {"query": GQL_BA1_WITH_ENTRY_BRANCHED, "variables": {"ids": ["1B7F"]}},
        "schema_kind": "RCSB_1B7F_BA1",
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
        return "EOF_CONFIRMED_UNDER_CAP"
    return "AT_CAP_EOF_UNKNOWN"


def _allowlist_dict_types(d: Dict[str, Any], allowlist: frozenset) -> Tuple[Dict[str, str], int]:
    present = {k: _prim_type(d[k]) for k in sorted(d.keys()) if k in allowlist}
    n_unlisted = sum(1 for k in d.keys() if k not in allowlist)
    return present, n_unlisted


def _summarize_rcsb_1b7f_ba1(raw: bytes, completeness: str, media_type: str) -> Dict[str, Any]:
    """
    Fixed-allowlist schema summary for `1B7F` minimal BA1 GraphQL query (ZERO string values/dynamic keys!).
    Populates allowlisted key types & boolean subfield checks ONLY when strictly parsed, complete,
    error-free, AND `identity_status == "VERIFIED_EXACT"` (`§419.3 #2`).
    """
    out: Dict[str, Any] = {
        "schema_kind": "RCSB_1B7F_BA1",
        "bytes_delivered": len(raw),
        "read_completeness": completeness,
        "read_sha256": _sha256_bytes(raw),
        "parsed_strict_json": False,
        "graphql_has_errors": None,
        "n_graphql_errors": None,
        "identity_status": "UNVERIFIED_PARSE_OR_TRUNCATED",
        "n_entries_returned": None,
        "allowlisted_entry_key_types": {},
        "n_unlisted_entry_keys": None,
        "allowlisted_asm0_key_types": {},
        "n_unlisted_asm0_keys": None,
        "asm0_poly_inst0_has_auth_asym_id": None,
        "asm0_gen0_has_asym_id_list_and_oper_expr": None,
    }
    if completeness != "EOF_CONFIRMED_UNDER_CAP" or media_type != "application/json":
        return out
    try:
        obj = _load_json_strict_no_dup(raw)
    except Exception:
        return out
    out["parsed_strict_json"] = True
    if not isinstance(obj, dict):
        out["identity_status"] = "MISMATCH"
        return out
    errs = obj.get("errors")
    out["graphql_has_errors"] = bool(errs)
    out["n_graphql_errors"] = len(errs) if isinstance(errs, list) else (1 if errs else 0)
    data = obj.get("data")
    ents = data.get("entries") if isinstance(data, dict) else None
    if out["graphql_has_errors"] or not isinstance(ents, list):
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
    if not (isinstance(e0["rcsb_id"], str) and e0["rcsb_id"].strip().upper() == "1B7F"):
        out["identity_status"] = "MISMATCH"
        return out

    # Identity is VERIFIED_EXACT (`1B7F`), error-free, complete under cap, strict JSON!
    out["identity_status"] = "VERIFIED_EXACT"
    pres, unl = _allowlist_dict_types(e0, GQL_ENTRY_KEY_ALLOWLIST)
    out["allowlisted_entry_key_types"] = pres
    out["n_unlisted_entry_keys"] = unl
    asms = e0.get("assemblies")
    if isinstance(asms, list) and asms and isinstance(asms[0], dict):
        a0 = asms[0]
        ap, au = _allowlist_dict_types(a0, GQL_ASM_KEY_ALLOWLIST)
        out["allowlisted_asm0_key_types"] = ap
        out["n_unlisted_asm0_keys"] = au
        pis = a0.get("polymer_entity_instances")
        if isinstance(pis, list) and pis and isinstance(pis[0], dict):
            cid = pis[0].get("rcsb_polymer_entity_instance_container_identifiers")
            if isinstance(cid, dict):
                out["asm0_poly_inst0_has_auth_asym_id"] = ("auth_asym_id" in cid and cid["auth_asym_id"] is not None)
        gens = a0.get("pdbx_struct_assembly_gen")
        if isinstance(gens, list) and gens and isinstance(gens[0], dict):
            g0 = gens[0]
            out["asm0_gen0_has_asym_id_list_and_oper_expr"] = (
                isinstance(g0.get("asym_id_list"), list)
                and len(g0.get("asym_id_list")) > 0
                and isinstance(g0.get("oper_expression"), str)
                and len(g0.get("oper_expression").strip()) > 0
            )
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
        req_sha = _sha256_bytes(_canon_bytes({
            "name": item["name"], "method": method, "url": url,
            "body_sha256": (_sha256_bytes(body_bytes) if body_bytes is not None else None),
        }))
        if proxy_hard_stopped or wall_exceeded or float(clock_fn()) >= deadline or n_sent >= MAX_PROBE_REQUESTS:
            if float(clock_fn()) >= deadline:
                wall_exceeded = True
            n_skipped += 1
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
                "request_sha256": req_sha, "outcome": "SKIPPED_ABORTED",
                "http_status": None, "error_category": ("PROXY_HARD_STOPPED" if proxy_hard_stopped else "WALL_TIME_EXCEEDED"),
                "bytes_delivered": 0, "body_read_status": "NOT_READ", "read_completeness": "NOT_READ",
                "read_sha256": None, "schema_summary": None,
            })
            continue

        rem = deadline - float(clock_fn())
        eff_to = min(DEFAULT_TIMEOUT_S, rem)
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-EndpointProbe/5.0"}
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
                    s_sum = _summarize_rcsb_1b7f_ba1(raw_b, comp, obs_mt)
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
                    "name": item["name"], "category": item["category"], "method": method,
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
            try:
                hdrs = getattr(he, "headers", None)
                mt = _sanitize_media_type(hdrs.get("Content-Type") if hdrs else None)
                cl = _sanitize_content_length(hdrs.get("Content-Length") if hdrs else None)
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
                "http_status": hcode, "media_type": mt, "content_length_header": cl,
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
            part_n = len(partial_buf)
            results.append({
                "name": item["name"], "category": item["category"], "method": method,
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

    incomplete = bool(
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
        "probe_run_outcome": ("COMPLETED_WITH_ABORT_OR_ERROR" if incomplete else "COMPLETED_ALL_OBSERVED"),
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
    prov = _verify_1b7f_offline_provenance()
    prov_ok = (
        prov["canonical_pdb_id"] == "1B7F"
        and prov["initial_release_date"] == "1999-05-03"
        and prov["ledger_sha256"] == EXPOSED56_LEDGER_SHA256
    )

    plan_all = select_probe_plan()
    sent = "SECRET_SENTINEL_V5_999"

    class _MockResp:
        def __init__(self, body: bytes, status: int = 200, ct: str = "application/json", cl: Optional[str] = None) -> None:
            self._buf = io.BytesIO(body); self.status = status; self.max_pos = 0
            self.headers = {"Content-Type": ct}
            if cl is not None:
                self.headers["Content-Length"] = cl
        def read(self, n: int = -1) -> bytes:
            ch = self._buf.read(n)
            self.max_pos = max(self.max_pos, self._buf.tell())
            return ch
        def __enter__(self) -> "_MockResp": return self
        def __exit__(self, *a: Any) -> None: pass

    def _op_ok(req: Any, timeout: float = 15.0) -> Any:
        if req.get_method() == "HEAD":
            if "A0A000" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {"Content-Type": "application/json", "Content-Length": "75"}, None)
            return _MockResp(b"", status=200)
        body = req.data.decode("utf-8")
        if "branched_entity_instances" in body:
            return _MockResp(json.dumps({"errors": [{"message": sent}]}).encode())
        return _MockResp(json.dumps({
            "data": {"entries": [{
                "rcsb_id": "1B7F", "exptl": [{"method": sent}], "pdbx_database_related": [],
                "branched_entities": [],
                "assemblies": [{
                    "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                    "pdbx_struct_assembly_gen": [{"asym_id_list": ["A"], "oper_expression": "1"}],
                    "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A", "auth_asym_id": "A"}}],
                    "nonpolymer_entity_instances": [],
                }],
            }]}
        }).encode())

    res = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ok, clock_fn=lambda: 0.0)
    st_v, _ = verify_probe_receipt({"probe_payload": res, "probe_payload_sha256": _sha256_bytes(_canon_bytes(res))}, expected_plan=plan_all)
    by_nm = {r["name"]: r for r in res["results"]}
    happy_ok = (
        st_v == "COMPLETED_ONCE_VERIFIED"
        and sent not in _canon_bytes(res).decode("utf-8")
        and by_nm["epmc_1b7f_head"]["http_status"] == 200
        and by_nm["epmc_1b7f_head"]["bytes_delivered"] == 0
        and by_nm["sasbdb_uniprot_unmapped_a0a000_head"]["http_status"] == 404
        and by_nm["sasbdb_uniprot_unmapped_a0a000_head"]["bytes_delivered"] == 0
        and by_nm["rcsb_gql_ba1_with_asm_branched_1b7f_post"]["schema_summary"]["graphql_has_errors"] is True
        and by_nm["rcsb_gql_ba1_with_asm_branched_1b7f_post"]["schema_summary"]["identity_status"] == "MISMATCH"
        and by_nm["rcsb_gql_ba1_with_asm_branched_1b7f_post"]["schema_summary"]["allowlisted_entry_key_types"] == {}
        and by_nm["rcsb_gql_ba1_with_entry_branched_1b7f_post"]["schema_summary"]["identity_status"] == "VERIFIED_EXACT"
        and by_nm["rcsb_gql_ba1_with_entry_branched_1b7f_post"]["schema_summary"]["asm0_poly_inst0_has_auth_asym_id"] is True
        and by_nm["rcsb_gql_ba1_with_entry_branched_1b7f_post"]["schema_summary"]["asm0_gen0_has_asym_id_list_and_oper_expr"] is True
    )

    # Identity-gating matrix: non-VERIFIED_EXACT MUST NOT populate allowlisted types (`§419.3 #2`)!
    s_wrong_id = _summarize_rcsb_1b7f_ba1(
        json.dumps({"data": {"entries": [{"rcsb_id": "9ZZZ", "exptl": [], "assemblies": []}]}}).encode(),
        "EOF_CONFIRMED_UNDER_CAP", "application/json",
    )
    s_no_echo = _summarize_rcsb_1b7f_ba1(
        json.dumps({"data": {"entries": [{"exptl": [], "assemblies": []}]}}).encode(),
        "EOF_CONFIRMED_UNDER_CAP", "application/json",
    )
    s_empty_ents = _summarize_rcsb_1b7f_ba1(
        json.dumps({"data": {"entries": []}}).encode(),
        "EOF_CONFIRMED_UNDER_CAP", "application/json",
    )
    s_multi_ents = _summarize_rcsb_1b7f_ba1(
        json.dumps({"data": {"entries": [{"rcsb_id": "1B7F"}, {"rcsb_id": "1B7F"}]}}).encode(),
        "EOF_CONFIRMED_UNDER_CAP", "application/json",
    )
    s_trunc = _summarize_rcsb_1b7f_ba1(
        json.dumps({"data": {"entries": [{"rcsb_id": "1B7F", "exptl": []}]}}).encode(),
        "AT_CAP_EOF_UNKNOWN", "application/json",
    )
    s_bad_mt = _summarize_rcsb_1b7f_ba1(
        json.dumps({"data": {"entries": [{"rcsb_id": "1B7F", "exptl": []}]}}).encode(),
        "EOF_CONFIRMED_UNDER_CAP", "text/html",
    )
    identity_matrix_ok = (
        s_wrong_id["identity_status"] == "MISMATCH" and s_wrong_id["allowlisted_entry_key_types"] == {} and s_wrong_id["n_unlisted_entry_keys"] is None
        and s_no_echo["identity_status"] == "UNVERIFIED_NO_ECHO" and s_no_echo["allowlisted_entry_key_types"] == {} and s_no_echo["n_unlisted_entry_keys"] is None
        and s_empty_ents["identity_status"] == "UNVERIFIED_NO_ECHO" and s_empty_ents["allowlisted_entry_key_types"] == {}
        and s_multi_ents["identity_status"] == "MISMATCH" and s_multi_ents["allowlisted_entry_key_types"] == {}
        and s_trunc["identity_status"] == "UNVERIFIED_PARSE_OR_TRUNCATED" and s_trunc["allowlisted_entry_key_types"] == {}
        and s_bad_mt["identity_status"] == "UNVERIFIED_PARSE_OR_TRUNCATED" and s_bad_mt["allowlisted_entry_key_types"] == {}
    )

    # Exact 65,536 B stream cap test (must NEVER read byte 65,537!)
    big_resp = _MockResp(b"a" * (MAX_READ_BYTES + 4096), status=200)
    p1 = select_probe_plan(["rcsb_gql_ba1_with_entry_branched_1b7f_post"])
    r_cap = execute_probe_plan(plan=p1, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: big_resp, clock_fn=lambda: 0.0)
    cap_ok = (
        big_resp.max_pos == MAX_READ_BYTES
        and r_cap["results"][0]["bytes_delivered"] == MAX_READ_BYTES
        and r_cap["results"][0]["read_completeness"] == "AT_CAP_EOF_UNKNOWN"
        and r_cap["results"][0]["schema_summary"]["identity_status"] == "UNVERIFIED_PARSE_OR_TRUNCATED"
    )

    # Partial delivery 701 B + TimeoutError test
    p701 = b'{"data":{"pad":"' + (b"z" * (701 - 16))
    class _Crash701:
        def __init__(self) -> None: self.status = 200; self.headers = {"Content-Type": "application/json"}; self._k = 0
        def read(self, n: int = -1) -> bytes:
            self._k += 1
            if self._k == 1: return p701[:n]
            raise TimeoutError(sent)
        def __enter__(self) -> "_Crash701": return self
        def __exit__(self, *a: Any) -> None: pass
    r701 = execute_probe_plan(plan=p1, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=lambda req, timeout=15.0: _Crash701(), clock_fn=lambda: 0.0)
    s701, _ = verify_probe_receipt({"probe_payload": r701, "probe_payload_sha256": _sha256_bytes(_canon_bytes(r701))}, expected_plan=p1)
    partial_ok = (
        s701 == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r701["results"][0]["bytes_delivered"] == 701
        and r701["results"][0]["read_sha256"] == _sha256_bytes(p701)
        and r701["results"][0]["body_read_status"] == "READ_PARTIAL_INTERRUPTED"
        and r701["results"][0]["read_completeness"] == "PARTIAL_INTERRUPTED_ON_ERROR"
        and r701["results"][0]["schema_summary"] is None
    )

    # Proxy ConnectionRefusedError early-stop + wall-time abort tests
    r_px = execute_probe_plan(
        plan=plan_all,
        proxy_check_fn=lambda probe_tcp=True: {"ok": "1"},
        opener_open_fn=lambda req, timeout=15.0: (_ for _ in ()).throw(urllib.error.URLError(ConnectionRefusedError(111, "refused"))),
        clock_fn=lambda: 0.0,
    )
    s_px, _ = verify_probe_receipt({"probe_payload": r_px, "probe_payload_sha256": _sha256_bytes(_canon_bytes(r_px))}, expected_plan=plan_all)
    proxy_stop_ok = (
        s_px == "COMPLETED_WITH_ABORT_OR_ERROR"
        and r_px["proxy_hard_stopped"] is True
        and r_px["n_sent"] == 1 and r_px["n_transport_failed"] == 1 and r_px["n_skipped"] == 3
    )

    clk_vals = iter([0.0, 0.0, 0.0, 0.0, 61.0, 61.0, 61.0, 61.0, 61.0, 61.0])
    r_wt = execute_probe_plan(plan=plan_all, proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_ok, clock_fn=lambda: next(clk_vals, 61.0))
    s_wt, _ = verify_probe_receipt({"probe_payload": r_wt, "probe_payload_sha256": _sha256_bytes(_canon_bytes(r_wt))}, expected_plan=plan_all)
    wall_abort_ok = (s_wt == "COMPLETED_WITH_ABORT_OR_ERROR" and r_wt["wall_exceeded"] is True and r_wt["n_skipped"] == 3)

    # Validation & tamper rejection checks + all 15 non-empty subset checks
    rej_cnt = 0
    for bad_it in (
        {"name": "b1", "method": "GET", "url": "https://data.rcsb.org/graphql", "json_body": None, "schema_kind": None},
        {"name": "b2", "method": "HEAD", "url": "https://data.rcsb.org/graphql", "json_body": None, "schema_kind": "RCSB_1B7F_BA1"},
        {"name": "b3", "method": "HEAD", "url": "https://evil.example.org/x", "json_body": None, "schema_kind": None},
        {"name": "b4", "method": "HEAD", "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=2026-01-01", "json_body": None, "schema_kind": None},
        {"name": "b5", "method": "POST", "url": "https://data.rcsb.org/graphql", "json_body": {"q": "2025-08-01"}, "schema_kind": "RCSB_1B7F_BA1"},
    ):
        try:
            _validate_probe_item(bad_it)
        except RuntimeError:
            rej_cnt += 1
    bad_rec = json.loads(_canon_bytes({"probe_payload": res, "probe_payload_sha256": "0" * 64}))
    try:
        verify_probe_receipt(bad_rec, expected_plan=plan_all)
    except RuntimeError:
        rej_cnt += 1
    bad_mask = json.loads(_canon_bytes(r_px))
    bad_mask["probe_run_outcome"] = "COMPLETED_ALL_OBSERVED"
    try:
        verify_probe_receipt({"probe_payload": bad_mask, "probe_payload_sha256": _sha256_bytes(_canon_bytes(bad_mask))}, expected_plan=plan_all)
    except RuntimeError:
        rej_cnt += 1
    validation_ok = (rej_cnt == 7)

    all_names = [it["name"] for it in FIXED_PROBE_PLAN]
    subset_shas: List[str] = []
    for k in range(1, len(all_names) + 1):
        for comb in itertools.combinations(all_names, k):
            sub_p = select_probe_plan(comb)
            subset_shas.append(_sha256_bytes(_canon_bytes(sub_p)))
    subsets_ok = (len(subset_shas) == 15 and len(set(subset_shas)) == 15)

    all_pass = bool(
        prov_ok and happy_ok and identity_matrix_ok and cap_ok
        and partial_ok and proxy_stop_ok and wall_abort_ok and validation_ok and subsets_ok
    )
    det = {
        "schema": f"{PROBE_SCHEMA}_offline_ut",
        "offline_provenance_1b7f": prov,
        "plan_all_len": len(plan_all),
        "plan_all_sha256": _sha256_bytes(_canon_bytes(plan_all)),
        "prov_ok": prov_ok,
        "happy_ok": happy_ok,
        "identity_matrix_ok": identity_matrix_ok,
        "cap_ok": cap_ok,
        "partial_ok": partial_ok,
        "proxy_stop_ok": proxy_stop_ok,
        "wall_abort_ok": wall_abort_ok,
        "validation_ok": validation_ok,
        "subsets_ok": subsets_ok,
        "n_unique_nonempty_subsets": len(subset_shas),
        "all_pass": all_pass,
    }
    out = {
        "deterministic_payload": det,
        "det_payload_sha256": _sha256_bytes(_canon_bytes(det)),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "env": ctrl_env, "seccomp": seccomp_info},
    }
    _write_immutable_excl_json(out_json, out)
    print(f"ENDPOINT_PROBE_V5_OFFLINE_UT_DONE all_pass={all_pass} det_sha={out['det_payload_sha256']}")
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
        tw = Path(tempfile.mkdtemp(prefix="card8_probe_v5_"))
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
    ap = argparse.ArgumentParser(description="Offline-Proven-1999 1B7F Minimal BA1 GraphQL, EuropePMC HEAD & SASBDB Unmapped-UniProt HEAD Probe V5")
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
