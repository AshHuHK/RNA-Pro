#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC7 / v7`) Trusted Outer Controller & 27-Test
Offline Synthetic-Fixture Adversarial Self-Test Suite (`run_card8_gate0a_controller_v7.py`).

Closes 100% of Codex #1 (§389–§399) & Codex #2 (§227–§237):
  - Pure-stdlib bootstrap + irreversible kernel `seccomp-BPF EPERM` in `--mode offline_ut`;
  - `--mode live_metadata_only` fails closed BEFORE lock creation in `RC7`
    (`ERR_LIVE_GATE0A_RC7_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION`);
  - Hardened once-only ledger verifying BOTH external manifests' FULL CONTENT CONSTRAINTS on disk
    BEFORE `START_LOCK` (`historical_80_manifest`: exact 80 unique canonical PDBs, zero `9U47`,
    non-empty entity maps; `local_assets_manifest`: all 5 pinned assets with valid 64-hex SHA-256),
    AND verifying FULL-PAYLOAD receipt conservation (5-source fetch counts/unique keys, 4 local step
    receipts, full census `4x4` registry/strata/primary-R2/worklist conservation, strict non-negative
    ints, and explicit distinction between `COMPLETED_PROVEN_SCIENTIFIC_STOP`, `COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD`, `COMPLETED_ELIGIBLE_PRELOCK`,
    and `FAILED_RETRIEVAL_OR_LOCAL_STEP`)!
  - 27 comprehensive pure-synthetic offline tests (`u1..u27`) covering EVERY Codex #1 `§393` &
    Codex #2 `§231` counterexample + positive path with 3x cold-start cross-UID bit-exactness!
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
import shutil
import socket
import stat
import sys
import tempfile
import traceback
import urllib.error
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

THIS_DIR = Path(__file__).resolve().parent
PARENT_CARD8_DIR = THIS_DIR.parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
OFFICIAL_ANNEX_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md").resolve()
DEV_ANNEX_DEFAULT_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC7.md").resolve()

LIVE_START_LOCK_NAME = "LIVE_GATE0A_START_LOCK.json"
LIVE_TERMINAL_STATE_NAME = "LIVE_GATE0A_TERMINAL_STATE.json"
LIVE_FAILURE_RECEIPT_NAME = "LIVE_GATE0A_FAILURE_RECEIPT.json"

LIVE_MANIFEST_SCHEMA = "phase7_card8_gate0a_live_manifest_v7"
LIVE_RECEIPT_SCHEMA = "phase7_card8_gate0a_live_receipt_v7"
HISTORICAL_80_MANIFEST_SCHEMA = "phase7_card8_gate0a_historical80_manifest_v7"
LOCAL_ASSETS_MANIFEST_SCHEMA = "phase7_card8_gate0a_local_assets_manifest_v7"
REQUIRED_BOUND_FILE_KEYS: Tuple[str, ...] = ("prelock", "stage2_report", "annex", "power", "registry", "census", "controller")
REQUIRED_LOCAL_ASSET_KEYS: Tuple[str, ...] = ("nodes_dmp", "mmseqs_bin", "cmscan_bin", "rfam_cm_14_9", "protenix_ccd")
REQUIRED_FIVE_SOURCES: Tuple[str, ...] = ("RCSB_SEARCH", "RCSB_GRAPHQL", "SASBDB", "BMRB", "EuropePMC")
REQUIRED_LOCAL_STEPS: Tuple[str, ...] = ("taxonomy_nodes_dmp", "mmseqs_protein_graph", "cmscan_rfam_14_9", "ba1_ccd_accounting")
ALLOWED_SOURCE_STATUSES = frozenset({"COMPLETE", "COMPLETE_ZERO", "COMPLETE_HITS", "TRUNCATED_PAGE_CAP", "NOT_QUERIED", "FAILED"})
COMPLETE_SOURCE_STATUSES = frozenset({"COMPLETE", "COMPLETE_ZERO", "COMPLETE_HITS"})
ALLOWED_RUN_OUTCOMES = frozenset({
    "COMPLETED_PROVEN_SCIENTIFIC_STOP",
    "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD",
    "COMPLETED_ELIGIBLE_PRELOCK",
    "FAILED_RETRIEVAL_OR_LOCAL_STEP",
})
REQUIRED_FRAMEWORK_SOURCES: Tuple[str, ...] = ("RCSB_SEARCH", "RCSB_GRAPHQL")

# Pure-Stdlib Canonical JSON, Strict No-Dup Parser, & Seccomp-BPF Deny
# ============================================================================

def _stdlib_canonical_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _stdlib_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stdlib_load_json_strict_no_dup(raw: bytes) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"ERR_JSON_DUPLICATE_KEY:{k!r}")
            out[k] = v
        return out

    def _reject_const(s: str) -> Any:
        raise ValueError(f"ERR_JSON_NONFINITE_CONST:{s!r}")

    return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_no_dup, parse_constant=_reject_const)


def _stdlib_verify_bootstrap_env(mode: str) -> Dict[str, Any]:
    real_exe = os.path.realpath(sys.executable)
    if real_exe != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(f"ERR_BAD_PYTHON_EXECUTABLE:actual={real_exe},expected={PROTENIX_PY}")
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError(f"ERR_BAD_PYTHON_FLAGS:isolated={sys.flags.isolated},dont_write_bytecode={sys.flags.dont_write_bytecode}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(f"ERR_CUDA_NOT_HIDDEN:CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(k) != "1":
            raise RuntimeError(f"ERR_THREAD_ENV_NOT_ONE:{k}={os.environ.get(k)!r}")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("ERR_HF_HUB_OFFLINE_NOT_ONE")
    uid, euid, gid, egid = os.getuid(), os.geteuid(), os.getgid(), os.getegid()
    groups = sorted(os.getgroups())
    if (uid, euid, gid, egid) == (0, 0, 0, 0):
        role = "root_controller"
    elif (uid, euid, gid, egid) == (65534, 65534, 65534, 65534) and groups == []:
        role = "unprivileged_nobody"
    else:
        raise RuntimeError(f"ERR_UNEXPECTED_UID_IDENTITY:uid={uid},euid={euid},gid={gid},egid={egid},groups={groups}")
    return {
        "mode": mode, "python_executable": real_exe, "python_version": sys.version.split()[0],
        "platform": platform.platform(), "role": role, "uid": uid, "euid": euid, "gid": gid, "egid": egid,
        "groups": groups, "sys_flags_isolated": bool(sys.flags.isolated),
        "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
    }


def _stdlib_install_seccomp_deny() -> Dict[str, Any]:
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int

    SCMP_ACT_ALLOW = 0x7FFF0000
    SCMP_ACT_ERRNO_EPERM = 0x00050000 | errno.EPERM
    ctx = lib.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:
        raise RuntimeError("ERR_SECCOMP_INIT_FAILED")
    denied: List[str] = []
    try:
        for name in ("socket", "connect", "sendto", "sendmsg", "sendmmsg", "io_uring_setup"):
            nr = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if nr >= 0:
                rc = lib.seccomp_rule_add(ctx, SCMP_ACT_ERRNO_EPERM, nr, 0)
                if rc != 0:
                    raise RuntimeError(f"ERR_SECCOMP_RULE_ADD:{name}:rc={rc}")
                denied.append(name)
        rc = lib.seccomp_load(ctx)
        if rc != 0:
            raise RuntimeError(f"ERR_SECCOMP_LOAD_FAILED:rc={rc}")
    finally:
        lib.seccomp_release(ctx)

    probes: Dict[str, Any] = {}
    for label, fam in (("AF_INET", socket.AF_INET), ("AF_INET6", socket.AF_INET6)):
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.close()
            probes[label] = {"blocked_eperm": False, "errno": None}
        except OSError as exc:
            probes[label] = {"blocked_eperm": (exc.errno == errno.EPERM), "errno": exc.errno}
    if not all(v["blocked_eperm"] for v in probes.values()):
        raise RuntimeError(f"ERR_SECCOMP_PROBE_FAILED:{probes}")
    return {"installed": True, "denied_syscalls": denied, "probes": probes}


# ============================================================================
# Hardened Pre-Consumption Once-Only Live Ledger (`Codex #1 §391.6`)
# ============================================================================

def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_immutable_excl_json(path: Path, obj: Dict[str, Any]) -> str:
    raw = _stdlib_canonical_bytes(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(f"ERR_IMMUTABLE_FILE_ALREADY_EXISTS:{path}") from exc
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o444)
    _fsync_dir(path.parent)
    if path.read_bytes() != raw:
        raise RuntimeError(f"ERR_IMMUTABLE_READBACK_MISMATCH:{path}")
    return hashlib.sha256(raw).hexdigest()


def _check_raw_not_symlink(path: Path) -> None:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN:{path}")


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _check_frozen_0444_root(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    _check_raw_not_symlink(path)
    if not path.is_file():
        raise RuntimeError(f"ERR_MISSING_FROZEN_FILE:{path}")
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = _stdlib_sha256_file(path)
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"ERR_SHA_MISMATCH:{path}:{sha}!={expected_sha}")
    if mode != 0o444 or (st.st_uid, st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_NOT_FROZEN_0444_0_0:{path}:mode={oct(mode)},uid={st.st_uid},gid={st.st_gid}")
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}




def _stdlib_strict_nonneg_int(val: Any, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise RuntimeError(f"ERR_LEDGER_NONNEG_INT_REQUIRED:{name}={val!r}")
    return val


def _stdlib_validate_external_manifests_content(la_obj: Any, h80_obj: Any) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    """Pure-stdlib content validation of BOTH external manifests BEFORE START_LOCK (`Codex #1 §393.6`)."""
    # 1. local_assets_manifest
    if not isinstance(la_obj, dict) or la_obj.get("schema") != LOCAL_ASSETS_MANIFEST_SCHEMA:
        raise RuntimeError("ERR_LOCAL_ASSETS_MANIFEST_BAD_SCHEMA")
    assets = la_obj.get("assets")
    if not isinstance(assets, dict):
        raise RuntimeError("ERR_LOCAL_ASSETS_MANIFEST_MISSING_ASSETS")
    validated_assets: Dict[str, Dict[str, str]] = {}
    for k in REQUIRED_LOCAL_ASSET_KEYS:
        info = assets.get(k)
        if not isinstance(info, dict):
            raise RuntimeError(f"ERR_LOCAL_ASSETS_MISSING_KEY:{k}")
        p = info.get("path")
        sha = info.get("sha256")
        ver = info.get("version")
        if not isinstance(p, str) or not p.strip():
            raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_PATH:{k}")
        if not _is_sha256_hex(sha):
            raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_SHA:{k}")
        if not isinstance(ver, str) or not ver.strip():
            raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_VERSION:{k}")
        validated_assets[k] = {"path": p.strip(), "sha256": sha, "version": ver.strip()}

    # 2. historical_80_manifest (EXACT 80 unique canonical IDs, zero 9U47, non-empty entity maps, zero alias collisions!)
    if not isinstance(h80_obj, dict) or h80_obj.get("schema") != HISTORICAL_80_MANIFEST_SCHEMA:
        raise RuntimeError("ERR_HISTORICAL80_MANIFEST_BAD_SCHEMA")
    raw_ids = h80_obj.get("historical_80_pdb_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) != 80:
        raise RuntimeError(f"ERR_HISTORICAL80_COUNT_NOT_80:{len(raw_ids) if isinstance(raw_ids, list) else None}")
    norm_ids = [str(x).strip().upper() for x in raw_ids if isinstance(x, str) and str(x).strip()]
    if len(norm_ids) != 80 or len(set(norm_ids)) != 80:
        raise RuntimeError("ERR_HISTORICAL80_NONUNIQUE_OR_BAD_IDS")
    if "9U47" in set(norm_ids):
        raise RuntimeError("ERR_HISTORICAL80_CONTAINS_9U47")
    ent_raw = h80_obj.get("entry_to_protein_entities")
    if not isinstance(ent_raw, dict):
        raise RuntimeError("ERR_HISTORICAL80_MISSING_ENTITY_MAP")
    canon_ent: Dict[str, List[str]] = {}
    for rk, rv in ent_raw.items():
        if not isinstance(rk, str) or not rk.strip():
            raise RuntimeError("ERR_HISTORICAL80_BAD_ENTITY_KEY")
        ck = rk.strip().upper()
        if ck in canon_ent:
            raise RuntimeError(f"ERR_HISTORICAL80_ALIAS_COLLISION:{ck}")
        if not isinstance(rv, list):
            raise RuntimeError(f"ERR_HISTORICAL80_ENTITY_VAL_NOT_LIST:{ck}")
        cleaned = sorted({str(x).strip().upper() for x in rv if isinstance(x, str) and x.strip()})
        canon_ent[ck] = cleaned
    for pid in norm_ids:
        if len(canon_ent.get(pid, [])) == 0:
            raise RuntimeError(f"ERR_HISTORICAL80_MISSING_OR_EMPTY_ENTITIES:{pid}")
    return validated_assets, {"n_historical": 80, "historical_ids": sorted(norm_ids)}


def verify_live_preconditions_and_acquire_lock(
    *,
    lock_dir: Path,
    out_path: Path,
    annex_path: Path,
    manifest_path: Path,
    ctrl_env: Dict[str, Any],
    expected_bound_paths: Optional[Dict[str, Path]] = None,
    require_root_0444_check: bool = True,
) -> Dict[str, Any]:
    """
    Validate ALL live preconditions — including ON-DISK existence, digest, strict JSON, AND full
    content constraints of BOTH external manifests (`local_assets_manifest` & `historical_80_manifest`) —
    BEFORE creating `START_LOCK` (`Codex #1 §393.6`).
    """
    res_lock = lock_dir.resolve()
    res_out = out_path.resolve()
    if not res_lock.is_dir():
        raise RuntimeError(f"ERR_LOCK_DIR_MISSING:{res_lock}")
    if res_out.exists() or res_out.is_symlink():
        raise RuntimeError(f"ERR_OUT_PATH_ALREADY_EXISTS:{res_out}")

    start_lock_path = res_lock / LIVE_START_LOCK_NAME
    terminal_state_path = res_lock / LIVE_TERMINAL_STATE_NAME
    failure_receipt_path = res_lock / LIVE_FAILURE_RECEIPT_NAME
    for p in (start_lock_path, terminal_state_path, failure_receipt_path):
        if p.exists() or p.is_symlink():
            raise RuntimeError(f"ERR_ONCE_ONLY_LOCK_ALREADY_CONSUMED:{p}")

    bound_paths = expected_bound_paths or {
        "prelock": PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md",
        "stage2_report": PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md",
        "annex": annex_path,
        "power": THIS_DIR / "card8_gate0a_power_v7.py",
        "registry": THIS_DIR / "card8_gate0a_registry_v7.py",
        "census": THIS_DIR / "card8_gate0a_census_v7.py",
        "controller": THIS_DIR / "run_card8_gate0a_controller_v7.py",
    }

    _check_raw_not_symlink(manifest_path)
    if require_root_0444_check:
        man_info = _check_frozen_0444_root(manifest_path)
    else:
        if not manifest_path.is_file():
            raise RuntimeError(f"ERR_MISSING_MANIFEST:{manifest_path}")
        man_info = {"path": str(manifest_path), "sha256": _stdlib_sha256_file(manifest_path)}

    man_obj = _stdlib_load_json_strict_no_dup(manifest_path.read_bytes())
    if not isinstance(man_obj, dict) or man_obj.get("schema") != LIVE_MANIFEST_SCHEMA:
        raise RuntimeError(f"ERR_BAD_LIVE_MANIFEST_SCHEMA:{man_obj.get('schema') if isinstance(man_obj, dict) else None}")
    if "manifest_sha256" in man_obj:
        raise RuntimeError("ERR_LIVE_MANIFEST_SELF_REFERENCE_FORBIDDEN")

    for req_field in (
        "run_id", "snapshot_date_iso", "authorized_capture_date_iso", "approval_ref", "budgets",
        "local_assets_manifest_path", "local_assets_manifest_sha256",
        "historical_80_manifest_path", "historical_80_manifest_sha256",
    ):
        if not man_obj.get(req_field):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_MISSING_FIELD:{req_field}")

    buds = man_obj["budgets"]
    if not isinstance(buds, dict):
        raise RuntimeError("ERR_LIVE_MANIFEST_BUDGETS_NOT_DICT")
    for bk_b in ("max_total_requests", "max_wall_s"):
        bv = buds.get(bk_b)
        if not isinstance(bv, (int, float)) or isinstance(bv, bool) or bv <= 0:
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_BUDGET:{bk_b}={bv!r}")

    ref_manifests: Dict[str, Any] = {}
    parsed_refs: Dict[str, Any] = {}
    for label, p_key, sha_key in (
        ("local_assets", "local_assets_manifest_path", "local_assets_manifest_sha256"),
        ("historical_80", "historical_80_manifest_path", "historical_80_manifest_sha256"),
    ):
        exp_s = man_obj[sha_key]
        if not _is_sha256_hex(exp_s):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_REF_SHA:{sha_key}")
        rp = Path(str(man_obj[p_key]))
        _check_raw_not_symlink(rp)
        if require_root_0444_check:
            ref_manifests[label] = _check_frozen_0444_root(rp, exp_s)
        else:
            if not rp.is_file():
                raise RuntimeError(f"ERR_MISSING_REF_MANIFEST:{rp}")
            act = _stdlib_sha256_file(rp)
            if act != exp_s:
                raise RuntimeError(f"ERR_REF_MANIFEST_SHA_MISMATCH:{label}:{act}!={exp_s}")
            ref_manifests[label] = {"path": str(rp), "sha256": act}
        parsed_refs[label] = _stdlib_load_json_strict_no_dup(rp.read_bytes())

    validated_assets, validated_h80 = _stdlib_validate_external_manifests_content(
        parsed_refs["local_assets"], parsed_refs["historical_80"],
    )

    files_sha = man_obj.get("files_sha256")
    if not isinstance(files_sha, dict) or set(files_sha.keys()) != set(REQUIRED_BOUND_FILE_KEYS):
        raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_KEYS:{list(files_sha.keys()) if isinstance(files_sha, dict) else None}")

    bound_records: Dict[str, Any] = {}
    for bk in REQUIRED_BOUND_FILE_KEYS:
        val = files_sha[bk]
        if not _is_sha256_hex(val):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_SHA_HEX:{bk}:{val!r}")
        if require_root_0444_check:
            bound_records[bk] = _check_frozen_0444_root(bound_paths[bk], val)
        else:
            actual = _stdlib_sha256_file(bound_paths[bk])
            if actual != val:
                raise RuntimeError(f"ERR_SHA_MISMATCH:{bound_paths[bk]}:{actual}!={val}")
            bound_records[bk] = {"path": str(bound_paths[bk]), "sha256": actual}

    start_lock_sha = _write_immutable_excl_json(
        start_lock_path,
        {
            "state": "STARTED",
            "run_id": man_obj["run_id"],
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "out_json": str(res_out),
            "snapshot_date_iso": man_obj["snapshot_date_iso"],
            "authorized_capture_date_iso": man_obj["authorized_capture_date_iso"],
            "approval_ref": man_obj["approval_ref"],
            "budgets": buds,
            "manifest_info": man_info,
            "referenced_manifests": ref_manifests,
            "bound_files": bound_records,
            "controller_env": ctrl_env,
        },
    )
    return {
        "run_id": man_obj["run_id"],
        "start_lock_path": start_lock_path,
        "start_lock_sha256": start_lock_sha,
        "terminal_state_path": terminal_state_path,
        "failure_receipt_path": failure_receipt_path,
        "manifest_info": man_info,
        "referenced_manifests": ref_manifests,
        "validated_local_assets": validated_assets,
        "validated_h80": validated_h80,
        "bound_records": bound_records,
    }



def _verify_live_receipt_before_terminal_pass(
    out_path: Path,
    *,
    lc_state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    FULL-PAYLOAD itemized-recomputation conservation audit (`Codex #1 §395.4`, `Codex #2 §233 #1–#2`):
      - Recomputes `raw_entry_ids_sha256` from `in_frame_records ∪ out_of_frame_excluded` and enforces
        BOTH framework sources (`RCSB_SEARCH` & `RCSB_GRAPHQL`) count/key conservation (`uc == rc == n_tot`,
        optional `unique_keys`/`unique_keys_sha256` equality — NEVER forcing auxiliary sources to equal `n_tot`);
      - Recomputes `4×4` matrix, `nested_verified_summary`, `R1..R4` unexposed/exposed/unknown counts,
        method counts, and worklist `counts_by_kind` directly from itemized records;
      - Enforces 4 mutually exclusive `run_outcome` classes:
          * `FAILED_RETRIEVAL_OR_LOCAL_STEP` -> `COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE`
          * `COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD` -> `COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN`
          * `COMPLETED_PROVEN_SCIENTIFIC_STOP` -> `COMPLETED_ONCE_VERIFIED`
          * `COMPLETED_ELIGIBLE_PRELOCK` -> `COMPLETED_ONCE_VERIFIED`
        NEVER conflating incomplete per-entry/aux/graph coverage or unproven holds with proven scientific stops!
    """
    if not out_path.is_file():
        raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_AFTER_RC0:{out_path}")
    st = out_path.lstat()
    if stat.S_IMODE(st.st_mode) != 0o444:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_NOT_0444:{oct(stat.S_IMODE(st.st_mode))}")
    raw = out_path.read_bytes()
    obj = _stdlib_load_json_strict_no_dup(raw)
    if not isinstance(obj, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_NOT_DICT")
    det = obj.get("deterministic_payload")
    if not isinstance(det, dict) or det.get("schema") != LIVE_RECEIPT_SCHEMA:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_SCHEMA:{det.get('schema') if isinstance(det, dict) else None}")
    recomputed = hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()
    if obj.get("det_payload_sha256") != recomputed:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_DET_SHA_MISMATCH:{obj.get('det_payload_sha256')}!={recomputed}")

    if det.get("run_id") != lc_state["run_id"] or det.get("manifest_sha256") != lc_state["manifest_info"]["sha256"]:
        raise RuntimeError("ERR_LIVE_RECEIPT_RUN_ID_OR_MANIFEST_MISMATCH")
    if det.get("local_assets_manifest_sha256") != lc_state["referenced_manifests"]["local_assets"]["sha256"]:
        raise RuntimeError("ERR_LIVE_RECEIPT_LOCAL_ASSETS_SHA_MISMATCH")
    if det.get("historical_80_manifest_sha256") != lc_state["referenced_manifests"]["historical_80"]["sha256"]:
        raise RuntimeError("ERR_LIVE_RECEIPT_HISTORICAL80_SHA_MISMATCH")

    # 1. Full census payload & itemized record recomputation (`#1 §395.4`)
    census = det.get("census_payload")
    if not isinstance(census, dict) or census.get("schema") != "phase7_card8_gate0a_census_v7":
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_OR_BAD_CENSUS_PAYLOAD")
    rcl = census.get("retrieval_completeness_ledger")
    reg = census.get("cartesian_registry")
    strata_r = census.get("stratified_by_deexposure_rule_R1_to_R4")
    strata_m = census.get("stratified_by_method")
    wl = census.get("bounded_unresolved_adjudication_worklist")
    if not all(isinstance(x, dict) for x in (rcl, reg, strata_r, strata_m, wl)):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_CORE_SECTIONS")

    n_tot = _stdlib_strict_nonneg_int(reg.get("n_total_entries_input"), "n_total_entries_input")
    n_in = _stdlib_strict_nonneg_int(reg.get("n_in_frame_entries"), "n_in_frame_entries")
    n_out = _stdlib_strict_nonneg_int(reg.get("n_out_of_frame_excluded"), "n_out_of_frame_excluded")
    if n_in + n_out != n_tot:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_ENTRY_CONSERVATION:{n_in}+{n_out}!={n_tot}")
    in_recs = reg.get("in_frame_records")
    out_recs = reg.get("out_of_frame_excluded")
    if not isinstance(in_recs, list) or len(in_recs) != n_in:
        raise RuntimeError("ERR_LIVE_RECEIPT_IN_FRAME_LIST_MISMATCH")
    if not isinstance(out_recs, list) or len(out_recs) != n_out:
        raise RuntimeError("ERR_LIVE_RECEIPT_OUT_OF_FRAME_LIST_MISMATCH")
    uniq_in_ids = {str(r.get("entry_id", "")).strip().upper() for r in in_recs if isinstance(r, dict) and r.get("entry_id")}
    uniq_out_ids = {str(r.get("entry_id", "")).strip().upper() for r in out_recs if isinstance(r, dict) and r.get("entry_id")}
    if len(uniq_in_ids) != n_in or len(uniq_out_ids) != n_out or (uniq_in_ids & uniq_out_ids):
        raise RuntimeError("ERR_LIVE_RECEIPT_UNIQUE_ENTRY_IDS_MISMATCH")
    all_raw_sorted = sorted(uniq_in_ids | uniq_out_ids)
    if len(all_raw_sorted) != n_tot:
        raise RuntimeError("ERR_LIVE_RECEIPT_ALL_RAW_IDS_LEN_MISMATCH")
    recomputed_raw_ids_sha = hashlib.sha256(_stdlib_canonical_bytes(all_raw_sorted)).hexdigest()
    if rcl.get("n_raw_entries_reconciled") != n_tot or rcl.get("raw_entry_ids_sha256") != recomputed_raw_ids_sha:
        raise RuntimeError("ERR_LIVE_RECEIPT_RAW_IDS_SHA_MISMATCH_LEDGER")

    # Recompute 4x4 matrix & nested summary directly from `in_frame_records`!
    mat = reg.get("cartesian_4x4_counts")
    if not isinstance(mat, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_4X4_MATRIX")
    recomp_mat: Dict[str, Dict[str, int]] = {ls: {ss: 0 for ss in row.keys()} for ls, row in mat.items() if isinstance(row, dict)}
    recomp_e1_v = 0
    recomp_e2_v = 0
    recomp_meth_cnt: Dict[str, int] = {}
    recomp_rule_cnt: Dict[str, Dict[str, int]] = {r: {"UNEXPOSED": 0, "EXPOSED": 0, "UNKNOWN": 0} for r in ("R1", "R2", "R3", "R4")}
    for rec in in_recs:
        ls = rec.get("localization_status")
        ss = rec.get("scattering_status")
        if ls not in recomp_mat or ss not in recomp_mat[ls]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_RECORD_CELL:{ls},{ss}")
        recomp_mat[ls][ss] += 1
        if rec.get("e1_question_eligibility") == "VERIFIED":
            recomp_e1_v += 1
        if rec.get("e2_question_eligibility") == "VERIFIED":
            recomp_e2_v += 1
        m_name = str(rec.get("method", ""))
        recomp_meth_cnt[m_name] = recomp_meth_cnt.get(m_name, 0) + 1
        gexp = rec.get("graph_exposure_by_rule") or {}
        for rname in ("R1", "R2", "R3", "R4"):
            st_r = gexp.get(f"{rname}_status")
            if st_r == "UNEXPOSED":
                recomp_rule_cnt[rname]["UNEXPOSED"] += 1
            elif st_r == "EXPOSED":
                recomp_rule_cnt[rname]["EXPOSED"] += 1
            else:
                recomp_rule_cnt[rname]["UNKNOWN"] += 1
    if recomp_mat != mat:
        raise RuntimeError("ERR_LIVE_RECEIPT_4X4_MATRIX_RECOMP_MISMATCH")
    ns = reg.get("nested_verified_summary")
    if not isinstance(ns, dict) or ns.get("E1_verified_entries") != recomp_e1_v or ns.get("E2_verified_entries_subset_of_E1") != recomp_e2_v:
        raise RuntimeError("ERR_LIVE_RECEIPT_NESTED_SUMMARY_RECOMP_MISMATCH")
    for m_k, m_obj in strata_m.items():
        if not isinstance(m_obj, dict) or m_obj.get("n_in_frame_entries") != recomp_meth_cnt.get(m_k, 0):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_METHOD_COUNT_MISMATCH:{m_k}")

    # 2. 5-source fetch receipts conservation — BOTH framework sources (`RCSB_SEARCH` & `RCSB_GRAPHQL`)!
    qs = rcl.get("queried_sources")
    s_rec = det.get("source_fetch_receipts")
    if not isinstance(qs, dict) or not isinstance(s_rec, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_SOURCE_RECEIPTS")
    any_source_failed = False
    reconciled_acc = rcl.get("source_accounting_reconciled") or {}
    for src in REQUIRED_FIVE_SOURCES:
        if src not in qs or src not in s_rec or not isinstance(s_rec[src], dict):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_SOURCE:{src}")
        sr = s_rec[src]
        sst = sr.get("status")
        if not isinstance(sst, str) or sst not in ALLOWED_SOURCE_STATUSES or sst != qs[src]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_STATUS_MISMATCH:{src}:{sst}!={qs.get(src)}")
        rc = _stdlib_strict_nonneg_int(sr.get("raw_count"), f"{src}.raw_count")
        uc = _stdlib_strict_nonneg_int(sr.get("unique_count"), f"{src}.unique_count")
        if uc > rc:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_UNIQUE_GT_RAW:{src}:{uc}>{rc}")
        if not _is_sha256_hex(sr.get("payload_sha256")):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_BAD_SHA:{src}")
        if sst == "COMPLETE_ZERO" and (rc != 0 or uc != 0):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_COMPLETE_ZERO_NONZERO:{src}")
        if sst == "COMPLETE_HITS" and (rc == 0 or uc == 0):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_COMPLETE_HITS_ZERO:{src}")
        if sst not in COMPLETE_SOURCE_STATUSES:
            any_source_failed = True
        # Cross-check BOTH framework sources against pre-exclusion unique entries (`#1 §395.4`, `#2 §233 #1`)!
        if src in REQUIRED_FRAMEWORK_SOURCES and sst in COMPLETE_SOURCE_STATUSES:
            if uc != n_tot or rc != n_tot:
                raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_SOURCE_COUNT_MISMATCH:{src}:raw={rc},unique={uc},n_tot={n_tot}")
            if "unique_keys_sha256" in sr and sr["unique_keys_sha256"] is not None:
                if sr["unique_keys_sha256"] != recomputed_raw_ids_sha:
                    raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_KEYS_SHA_MISMATCH:{src}")
            if "unique_keys" in sr and sr["unique_keys"] is not None:
                uk = sr["unique_keys"]
                if not isinstance(uk, list) or sorted({str(x).strip().upper() for x in uk}) != all_raw_sorted or len(uk) != n_tot:
                    raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_KEYS_LIST_MISMATCH:{src}")
        if src in reconciled_acc and isinstance(reconciled_acc[src], dict):
            if reconciled_acc[src].get("raw_count") != rc or reconciled_acc[src].get("unique_count") != uc:
                raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_ACC_CROSS_LAYER_MISMATCH:{src}")

    # 3. Local tool step receipts conservation vs frozen local_assets_manifest
    step_rec = det.get("local_step_receipts")
    if not isinstance(step_rec, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_LOCAL_STEPS")
    step_asset_binding = {
        "taxonomy_nodes_dmp": "nodes_dmp",
        "mmseqs_protein_graph": "mmseqs_bin",
        "cmscan_rfam_14_9": "cmscan_bin",
        "ba1_ccd_accounting": "protenix_ccd",
    }
    any_local_step_failed = False
    for stp in REQUIRED_LOCAL_STEPS:
        sr = step_rec.get(stp)
        if not isinstance(sr, dict):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_LOCAL_STEP:{stp}")
        st_val = sr.get("status")
        if st_val not in ("COMPLETED", "FAILED"):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_STEP_STATUS:{stp}:{st_val!r}")
        rc_s = sr.get("returncode")
        if not isinstance(rc_s, int) or isinstance(rc_s, bool):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_STEP_RC:{stp}:{rc_s!r}")
        expected_asset_sha = lc_state["validated_local_assets"][step_asset_binding[stp]]["sha256"]
        if sr.get("asset_sha256") != expected_asset_sha:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_STEP_ASSET_SHA_MISMATCH:{stp}")
        if not _is_sha256_hex(sr.get("output_sha256")):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_STEP_BAD_OUT_SHA:{stp}")
        if st_val != "COMPLETED" or rc_s != 0:
            any_local_step_failed = True
    if step_rec["mmseqs_protein_graph"]["status"] != "COMPLETED" and rcl.get("protein_graph_complete") is True:
        raise RuntimeError("ERR_LIVE_RECEIPT_MMSEQS_FAILED_BUT_PROT_GRAPH_COMPLETE_TRUE")
    if step_rec["cmscan_rfam_14_9"]["status"] != "COMPLETED" and rcl.get("rna_rfam_complete") is True:
        raise RuntimeError("ERR_LIVE_RECEIPT_CMSCAN_FAILED_BUT_RFAM_COMPLETE_TRUE")

    # 4. Strata R1..R4 recomputation & primary R2 conservation + permanent UNEXECUTED check
    for rname in ("R1", "R2", "R3", "R4"):
        rd = strata_r.get(rname)
        if not isinstance(rd, dict):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_RULE_STRATUM:{rname}")
        nu = _stdlib_strict_nonneg_int(rd.get("n_in_frame_unexposed_entries"), f"{rname}.unexp")
        ne = _stdlib_strict_nonneg_int(rd.get("n_in_frame_exposed_entries"), f"{rname}.exp")
        nk = _stdlib_strict_nonneg_int(rd.get("n_in_frame_exposure_unknown_entries"), f"{rname}.unk")
        if nu != recomp_rule_cnt[rname]["UNEXPOSED"] or ne != recomp_rule_cnt[rname]["EXPOSED"] or nk != recomp_rule_cnt[rname]["UNKNOWN"]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_STRATUM_RECOMP_MISMATCH:{rname}")
        for rkey in ("unexposed_E1_routing", "unexposed_E2_routing"):
            rt = rd.get(rkey)
            if not isinstance(rt, dict) or rt.get("confirmatory_real_data_promoted") is not False or rt.get("downstream_status") != "UNEXECUTED":
                raise RuntimeError(f"ERR_LIVE_RECEIPT_PROMOTION_OR_DOWNSTREAM_VIOLATION:{rname}.{rkey}")

    r2_block = strata_r["R2"]
    if r2_block.get("decision_authority") != "PRIMARY_DECISION_LAYER":
        raise RuntimeError("ERR_LIVE_RECEIPT_R2_NOT_PRIMARY")
    r2_e1_rt = r2_block["unexposed_E1_routing"]
    r2_e2_rt = r2_block["unexposed_E2_routing"]
    r2_e1_dec = r2_e1_rt["routing_decision"]
    r2_e2_dec = r2_e2_rt["routing_decision"]
    r2_e1_cat = r2_e1_rt["stop_category"]
    r2_e2_cat = r2_e2_rt["stop_category"]
    if det.get("primary_r2_e1_routing") != r2_e1_dec or det.get("primary_r2_e2_routing") != r2_e2_dec:
        raise RuntimeError("ERR_LIVE_RECEIPT_PRIMARY_R2_SUMMARY_MISMATCH")

    # 5. Worklist recomputation & conservation
    wl_tot = _stdlib_strict_nonneg_int(wl.get("total_items"), "wl.total_items")
    wl_unem = _stdlib_strict_nonneg_int(wl.get("unemitted_item_count"), "wl.unemitted_item_count")
    wl_items = wl.get("items")
    wl_cbk = wl.get("counts_by_kind")
    if not isinstance(wl_items, list) or not isinstance(wl_cbk, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_BAD_WORKLIST")
    cbk_sum = sum(_stdlib_strict_nonneg_int(v, "wl.kind_cnt") for v in wl_cbk.values())
    if len(wl_items) + wl_unem != wl_tot or cbk_sum != wl_tot or wl.get("truncated") is not (wl_unem > 0):
        raise RuntimeError("ERR_LIVE_RECEIPT_WORKLIST_CONSERVATION_FAILED")
    emitted_by_kind: Dict[str, int] = {}
    for it in wl_items:
        if not isinstance(it, dict) or not isinstance(it.get("item_kind"), str):
            raise RuntimeError("ERR_LIVE_RECEIPT_BAD_WORKLIST_ITEM")
        emitted_by_kind[it["item_kind"]] = emitted_by_kind.get(it["item_kind"], 0) + 1
    if wl_unem == 0:
        if emitted_by_kind != wl_cbk:
            raise RuntimeError("ERR_LIVE_RECEIPT_WORKLIST_COUNTS_BY_KIND_MISMATCH")
    else:
        for k, v in emitted_by_kind.items():
            if v > wl_cbk.get(k, -1):
                raise RuntimeError(f"ERR_LIVE_RECEIPT_WORKLIST_TRUNC_KIND_EXCEEDED:{k}")

    # 6. Four-way outcome classification (`#1 §395.4`, `#2 §233 #2`):
    #    Explicitly separates retrieval/step failure, incomplete-coverage/unproven hold,
    #    proven scientific stop, and eligible-for-prelock!
    has_contras = bool(
        rcl.get("framework_reconciliation_contradictions")
        or rcl.get("auxiliary_loc_reconciliation_contradictions")
        or rcl.get("auxiliary_scat_reconciliation_contradictions")
        or rcl.get("n_rfam_contradictions", 0) > 0
    )
    retrieval_or_step_failed = (
        any_source_failed
        or any_local_step_failed
        or (rcl.get("frame_complete") is not True)
        or has_contras
    )
    miss_pe = list(rcl.get("missing_per_entry_completeness_ids") or [])
    coverage_or_graph_incomplete = (
        (rcl.get("all_in_frame_e1_aux_complete") is not True)
        or (rcl.get("all_in_frame_e2_aux_complete") is not True)
        or (rcl.get("conflict_graph_complete") is not True)
        or (len(miss_pe) > 0)
    )
    any_r2_elig = (
        r2_e1_dec == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        or r2_e2_dec == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
    )
    proven_stop_cats = frozenset({"PROVEN_EMPTY_WITHIN_QUERIED_SCOPE", "PROVEN_FAIL_EXACT_WITNESS"})
    both_r2_proven_stop = (r2_e1_cat in proven_stop_cats) and (r2_e2_cat in proven_stop_cats)

    declared_outcome = det.get("run_outcome")
    if declared_outcome not in ALLOWED_RUN_OUTCOMES:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_RUN_OUTCOME:{declared_outcome!r}")

    if retrieval_or_step_failed:
        expected_outcome = "FAILED_RETRIEVAL_OR_LOCAL_STEP"
    elif any_r2_elig and (not coverage_or_graph_incomplete):
        expected_outcome = "COMPLETED_ELIGIBLE_PRELOCK"
    elif (not coverage_or_graph_incomplete) and both_r2_proven_stop:
        expected_outcome = "COMPLETED_PROVEN_SCIENTIFIC_STOP"
    else:
        expected_outcome = "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD"

    if declared_outcome != expected_outcome:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_RUN_OUTCOME_MISMATCH:declared={declared_outcome},expected={expected_outcome}")

    return {
        "receipt_file_sha256": hashlib.sha256(raw).hexdigest(),
        "receipt_det_payload_sha256": recomputed,
        "run_outcome": declared_outcome,
        "primary_r2_e1_routing": r2_e1_dec,
        "primary_r2_e1_stop_category": r2_e1_cat,
        "primary_r2_e2_routing": r2_e2_dec,
        "primary_r2_e2_stop_category": r2_e2_cat,
        "missing_per_entry_completeness_ids": miss_pe,
        "retrieval_or_step_failed": retrieval_or_step_failed,
        "coverage_or_graph_incomplete": coverage_or_graph_incomplete,
    }


def _execute_live_with_terminal_ledger(
    *,
    out_path: Path,
    ctrl_env: Dict[str, Any],
    lc_state: Dict[str, Any],
    run_fn: Any,
) -> int:
    def _record_failure(err_type: str, err_msg: str, rc_val: int, tb: Optional[str] = None) -> int:
        fail_obj = {
            "deterministic_payload": {
                "schema": "phase7_card8_gate0a_controller_failure_receipt_v7",
                "receipt_kind": "CONTROLLER_FAILURE_RECEIPT",
                "run_id": lc_state["run_id"],
                "error_type": err_type, "error_message": err_msg, "exit_code": rc_val,
            },
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "traceback": tb, "controller_env": ctrl_env,
            },
        }
        fail_obj["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fail_obj["deterministic_payload"])).hexdigest()
        fail_sha = _write_immutable_excl_json(lc_state["failure_receipt_path"], fail_obj)
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": "FAILED_HALTED",
                "run_id": lc_state["run_id"],
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_code": rc_val,
                "error_type": err_type, "error_message": err_msg,
                "start_lock_sha256": lc_state["start_lock_sha256"],
                "manifest_sha256": lc_state["manifest_info"]["sha256"],
                "failure_receipt_path": str(lc_state["failure_receipt_path"]),
                "failure_receipt_sha256": fail_sha,
            },
        )
        return rc_val

    try:
        rc = int(run_fn(out_path=out_path, lc_state=lc_state))
        if rc != 0:
            return _record_failure("NONZERO_EXIT_CODE", f"run_fn returned rc={rc}", rc)
        ver = _verify_live_receipt_before_terminal_pass(out_path, lc_state=lc_state)
        if ver["run_outcome"] == "FAILED_RETRIEVAL_OR_LOCAL_STEP":
            term_state = "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
        elif ver["run_outcome"] == "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD":
            term_state = "COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN"
        else:
            term_state = "COMPLETED_ONCE_VERIFIED"
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": term_state,
                "run_outcome": ver["run_outcome"],
                "primary_r2_e1_routing": ver["primary_r2_e1_routing"],
                "primary_r2_e1_stop_category": ver["primary_r2_e1_stop_category"],
                "primary_r2_e2_routing": ver["primary_r2_e2_routing"],
                "primary_r2_e2_stop_category": ver["primary_r2_e2_stop_category"],
                "missing_per_entry_completeness_ids": ver["missing_per_entry_completeness_ids"],
                "run_id": lc_state["run_id"],
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_code": 0,
                "start_lock_sha256": lc_state["start_lock_sha256"],
                "manifest_sha256": lc_state["manifest_info"]["sha256"],
                "receipt_path": str(out_path),
                "receipt_file_sha256": ver["receipt_file_sha256"],
                "receipt_det_payload_sha256": ver["receipt_det_payload_sha256"],
            },
        )
        return 0
    except BaseException as exc:
        return _record_failure(type(exc).__name__, str(exc), 2, traceback.format_exc())

def _mk_verified_adj(
    entry_id: str,
    modality: str,
    key: str,
    *,
    rec_id: Optional[str] = None,
    construct_ref: str = "BA1_CONSTRUCT_A",
    state_ref: str = "BUFFER_PH7_4",
    paired_loc_key: Optional[str] = None,
    e2_compat: Optional[bool] = True,
    e2_compat_ref: Optional[str] = "COMPAT_REF_SAME_SAMPLE",
    source_ts: str = "2026-01-15T00:00:00Z",
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "entry_id": entry_id,
        "modality": modality,
        "record_id": rec_id or f"ADJ_{key}",
        "stable_record_key": key,
        "source_db": "CURATED_LITERATURE",
        "source_timestamp": source_ts,
        "evidence_origin": ("xlms_curated" if modality == "localization" else "sasbdb_curated"),
        "adjudication_mode": "audited_adjudication_manifest",
        "forward_circular": False,
        "reverse_circular": False,
        "same_construct_verified": True,
        "same_state_verified": True,
        "correspondence_verified": True,
        "reviewer_id": "AUDIT_REVIEWER_SYNTH",
        "evidence_rationale": "Independent wet-lab experiment verified against primary methods.",
        "construct_identity_ref": construct_ref,
        "state_condition_ref": state_ref,
        "correspondence_ref": "ENTITY_1_RES_42_ENTITY_2_NT_10",
    }
    if modality == "scattering":
        rec["auditable_continuous_q_block"] = True
        rec["continuous_q_block_evidence_ref"] = "SAS_Q_0.015_0.28_INV_A_240PTS"
        rec["e2_paired_loc_record_key"] = paired_loc_key
        rec["e2_same_object_state_compatible"] = e2_compat
        rec["e2_compatibility_evidence_ref"] = e2_compat_ref
    return rec


def _mk_ci_att(strata: List[str]) -> Dict[str, Any]:
    return {"justified": True, "evidence_ref": "SYNTH_CI_AUDIT_REF_V7", "applicable_strata": strata}


def _full_comp(eids: List[str]) -> Dict[str, Any]:
    return {
        "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
        "queried_sources": {"RCSB_SEARCH": "COMPLETE_HITS", "RCSB_GRAPHQL": "COMPLETE", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
        "per_entry_modality_complete": {e: {"localization_complete": True, "scattering_complete": True} for e in eids},
    }


def run_offline_ut_suite(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import card8_gate0a_power_v7 as pw
    import card8_gate0a_registry_v7 as reg
    import card8_gate0a_census_v7 as cen

    pw.clear_power_caches()
    tests: Dict[str, Any] = {}
    syn_nodes = cen.parse_ncbi_nodes_lines(["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|", "10239\t|\t1\t|\tsuperkingdom\t|", "2697049\t|\t10239\t|\tspecies\t|"])

    # u1: Kernel seccomp-BPF blocks AF_INET & AF_INET6 with EPERM
    tests["u1_seccomp_blocks_network_eperm"] = {
        "installed": seccomp_info["installed"], "probes": seccomp_info["probes"],
        "pass": bool(seccomp_info["installed"] and all(v["blocked_eperm"] for v in seccomp_info["probes"].values())),
    }

    # u2: Exact Pre-Lock §5.3 power table & Bernstein reproduction (12, 182, 183, k=9/10)
    p183_10 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2)), 10)
    c182 = pw.certify_continuous_power_on_interval(182, k=0)
    c183 = pw.certify_continuous_power_on_interval(183, k=0)
    u2_ok = (
        pw.frac_to_pct_str(pw.exact_power_at_q(12, Fraction(1, 2)), 3) == "3.845%"
        and pw.frac_to_pct_str(pw.exact_power_at_q(182, Fraction(1, 2)), 3) == "79.760%"
        and p183_10 == "80.0025197645%"
        and pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2), k=10), 5) == "31.98123%"
        and (c182["passes_continuous_interval"] is False) and (c183["passes_continuous_interval"] is True)
    )
    tests["u2_exact_prelock_5_3_power_and_bernstein_reproduction"] = {"G183_10dp": p183_10, "pass": u2_ok}

    # u3: 5% stress (479/480/481) + 4,401-digit Fraction serialization safety + post-item 1ms wall budget (`Codex #1 §391.5`)!
    c479 = pw.certify_continuous_power_on_interval(479, k=24)
    c480 = pw.certify_continuous_power_on_interval(480, k=24)
    c481 = pw.certify_continuous_power_on_interval(481, k=25)
    huge_frac = Fraction(10 ** 4400 + 7, 10 ** 4401 + 13)  # >4300 digits -> MUST NOT raise ValueError!
    hf_repr = pw.bounded_frac_repr(huge_frac)
    # Single G=120 under 1e-6s post-item wall budget -> MUST catch & mark evaluation_complete=False!
    pw.clear_power_caches()
    tiny_wall = pw.evaluate_G_range_confirmatory_power(120, 120, max_wall_s=1e-6, max_single_G_wall_s=1e-6, use_cache=False)
    u3_ok = (
        c479["passes_continuous_interval"] is False and c479["endpoint_q_hi_pct"] == "79.8631963116%"
        and c480["passes_continuous_interval"] is True and c480["exact_lower_bound_pct"] == "80.0671442563%"
        and c481["passes_continuous_interval"] is False and c481["endpoint_q_hi_pct"] == "77.9925936239%"
        and hf_repr["truncated"] is True and hf_repr["exact_fraction"] is None and hf_repr["decimal_20dp"].startswith("0.1000000000")
        and (not tiny_wall["evaluation_complete"]) and tiny_wall["any_G_in_range_unproven"]
    )
    tests["u3_5pct_stress_4401digit_safe_repr_and_post_item_wall_budget"] = {
        "G480_lb": c480["exact_lower_bound_pct"], "huge_frac_truncated": hf_repr["truncated"],
        "tiny_wall_caught": (not tiny_wall["evaluation_complete"]), "pass": u3_ok,
    }

    # u4: Full 16-cell 4x4 Cartesian matrix fill + E2 paired compatibility + double-verified cell split
    def _mk_m(eid: str, mod: str, kind: str) -> List[Dict[str, Any]]:
        if kind == "absent":
            return []
        if kind == "verified":
            return [_mk_verified_adj(eid, mod, f"KEY_{eid}_{mod}", paired_loc_key=f"KEY_{eid}_localization")]
        if kind == "unresolved":
            return [{"record_id": f"U_{eid}_{mod}", "stable_record_key": f"KEY_{eid}_{mod}", "source_db": "EPMC", "source_timestamp": "2026-01-01T00:00:00Z", "evidence_origin": "epmc", "adjudication_mode": "automated_metadata_only", "forward_circular": None, "reverse_circular": None, "same_construct_verified": None, "same_state_verified": None, "correspondence_verified": None, "auditable_continuous_q_block": None}]
        return [{"record_id": f"I_{eid}_{mod}", "stable_record_key": f"KEY_{eid}_{mod}", "source_db": "CURATED", "source_timestamp": "2026-01-01T00:00:00Z", "reviewer_id": "R1", "evidence_rationale": "Confirmed circular", "evidence_origin": "curated", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True}]

    kinds = ("verified", "unresolved", "confirmed_ineligible", "absent")
    syn_16 = []
    for i16, (lk, sk) in enumerate(((a, b) for a in kinds for b in kinds), 1):
        eid = f"C{i16:02d}"
        syn_16.append({
            "entry_id": eid, "in_frame": True, "method": "X-ray",
            "loc_retrieval_complete": True, "scat_retrieval_complete": True,
            "control_cluster_id": f"CL_{eid}", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
            "localization_records": _mk_m(eid, "localization", lk),
            "scattering_records": _mk_m(eid, "scattering", sk),
        })
    cart16 = reg.build_cartesian_registry(syn_16)
    ns16 = cart16["nested_verified_summary"]
    u4_ok = all(cart16["cartesian_4x4_counts"][ls][ss] == 1 for ls in reg.LOC_STATUSES for ss in reg.SCAT_STATUSES) and ns16["E1_verified_entries"] == 4 and ns16["E2_verified_entries_subset_of_E1"] == 1 and ns16["E1_only_verified_entries"] == 3
    tests["u4_cartesian_4x4_full_16_cell_fill_and_nesting"] = {"nested": ns16, "pass": u4_ok}

    # u5: Hard Track 2B bar & single-chain auto-pair bar
    t2b_ok = sc_ok = False
    try:
        reg.adjudicate_single_evidence_record({"record_id": "T2B", "evidence_origin": "track_2b"}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        t2b_ok = (exc.code == "ERR_TRACK_2B_FORBIDDEN_IN_GATE0A")
    try:
        reg.adjudicate_single_evidence_record({"record_id": "SC", "evidence_origin": "eclip", "is_separate_single_chain_marks_only": True, "claimed_pairwise_distance": True}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        sc_ok = (exc.code == "ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN")
    tests["u5_track2b_and_single_chain_autopair_hard_rejected"] = {"pass": t2b_ok and sc_ok}

    # u6: Shared-feature 479 vs 480 + mixed-feature split (Codex #1 §389.3.1 preserved!)
    u6_recs = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "INELIGIBLE", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ] + [{"entry_id": f"I{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": f"CI{i:03d}", "representative_sort_key": f"I{i:03d}"} for i in range(478)]
    d_479 = reg.solve_four_denominators_for_question(u6_recs, question="E1", confirmed_feature_groups=[{"group_id": "SCC", "feature_kind": "protein_S_component", "members": ["A", "B", "C"]}])
    r_479 = reg.route_gate0a_question(d_479, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    d_mix = reg.solve_four_denominators_for_question(
        u6_recs[:3], question="E1",
        confirmed_feature_groups=[{"group_id": "F1", "feature_kind": "protein_S_component", "members": ["A", "B"]}, {"group_id": "F2", "feature_kind": "rfam_14_9_family", "members": ["B", "C"]}],
    )
    u6_ok = (d_479["G_min"] == 479 and r_479["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE" and d_mix["G_min"] == 2)
    tests["u6_shared_feature_479_not_480_and_mixed_feature_split"] = {"G_479": d_479["G_min"], "mix_G": d_mix["G_min"], "pass": u6_ok}

    # u7: Codex #1 §391.3.1 & #2 #1: u7 XOR routed end-to-end (`G_verified=3` vs `[2,2]`), cert.py (`G_verified=481` vs `[480,480]` -> ELIGIBLE!), AND stratum projection `{A,C}` -> `[1,2]`!
    u7_abc = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    xor_c = [{"kind": "xor_edge_group", "trigger_node": "C", "edges": [["A", "C"], ["B", "C"]]}]
    d_u7_all = reg.solve_four_denominators_for_question(u7_abc, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_u7_all = reg.route_gate0a_question(d_u7_all, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    # Projected onto stratum `{A, C}` (B outside stratum!) -> MUST be `[1, 2]` (NOT `[1, 1]`!)
    d_u7_ac = reg.solve_four_denominators_for_question(u7_abc, question="E1", stratum_entry_ids=["A", "C"], unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    # cert.py: add 478 independent verified -> G_verified=481 (unfeasible!), exact [480, 480], globally controllable -> ELIGIBLE (still UNEXECUTED)!
    u7_481 = list(u7_abc) + [{"entry_id": f"K{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": f"CK{i:03d}", "representative_sort_key": f"K{i:03d}"} for i in range(478)]
    d_cert = reg.solve_four_denominators_for_question(u7_481, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_cert = reg.route_gate0a_question(d_cert, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    u7_ok = (
        d_u7_all["G_verified"] == 3 and (not d_u7_all["confirmed_baseline_scenario_feasible"])
        and d_u7_all["G_min"] == 2 and d_u7_all["G_max"] == 2
        and r_u7_all["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6"
        and d_u7_ac["G_min"] == 1 and d_u7_ac["G_max"] == 2
        and d_cert["G_verified"] == 481 and d_cert["G_min"] == 480 and d_cert["G_max"] == 480
        and r_cert["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and (not r_cert["confirmatory_real_data_promoted"]) and r_cert["downstream_status"] == "UNEXECUTED"
    )
    tests["u7_xor_end_to_end_routing_cert481_to_480_and_stratum_projection"] = {
        "u7_bounds": [d_u7_all["G_min"], d_u7_all["G_max"]], "u7_route": r_u7_all["routing_decision"],
        "ac_proj": [d_u7_ac["G_min"], d_u7_ac["G_max"]], "cert_route": r_cert["routing_decision"], "pass": u7_ok,
    }

    # u8: Codex #1 §391.3.2 (`core.py`): Cross-method `shared_decision_group` (X-ray + NMR) -> BOTH methods give `[0, 1]` (NOT `[0, 0] / EMPTY`!)
    one_xr = {"entry_id": "XR1", "release_date": "2025-10-01", "exptl_methods": ["X-RAY DIFFRACTION"], "epmc_abstracts": [{"stable_key": "PMX", "pmid": "1", "title": "XL-MS", "abstract": "XL-MS"}], "ba1_polymer_entities": [{"entity_id": "XR1_1", "polymer_type": "polypeptide(L)", "raw_sequence": "ACDEFGHIKL", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": "XR1_2", "polymer_type": "polyribonucleotide", "raw_sequence": "ACGUACGUACGU", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
    one_nm = {"entry_id": "NM1", "release_date": "2025-10-01", "exptl_methods": ["SOLUTION NMR"], "epmc_abstracts": [{"stable_key": "PMN", "pmid": "2", "title": "XL-MS", "abstract": "XL-MS"}], "ba1_polymer_entities": [{"entity_id": "NM1_1", "polymer_type": "polypeptide(L)", "raw_sequence": "MNPQRSTVWY", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": "NM1_2", "polymer_type": "polyribonucleotide", "raw_sequence": "GGGGCCCCAAAA", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
    c_core = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
        retrieval_completeness=_full_comp(["XR1", "NM1"]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["XR1", "NM1"]}],
    )
    xr_d = c_core["stratified_by_method"]["X-ray"]["E1_denominators"]
    nm_d = c_core["stratified_by_method"]["NMR"]["E1_denominators"]
    u8_ok = (xr_d["G_min"] == 0 and xr_d["G_max"] == 1 and nm_d["G_min"] == 0 and nm_d["G_max"] == 1 and c_core["stratified_by_method"]["X-ray"]["E1_routing"]["routing_decision"] != "EMPTY_REAL_ESTIMAND")
    tests["u8_codex1_core_cross_method_shared_decision_group_not_false_empty"] = {
        "xray_bounds": [xr_d["G_min"], xr_d["G_max"]], "nmr_bounds": [nm_d["G_min"], nm_d["G_max"]], "pass": u8_ok,
    }

    # u9: Codex #1 §391.3.3 (`cases.py`): active-induced edge endpoint enforcement + edge-to-edge implication + replayable witnesses & clique members!
    recs_c1 = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    d_c1 = reg.solve_four_denominators_for_question(
        recs_c1, question="E1", confirmed_pairwise_edges=[("B", "C")], unresolved_pairwise_edges=[("A", "B")],
        scenario_constraints=[{"kind": "at_least_one_edge_group", "trigger_node": "A", "edges": [["A", "B"]]}],
    )
    recs_c2 = [
        {"entry_id": x, "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{x}", "representative_sort_key": x}
        for x in ("A", "B", "C", "D")
    ]
    d_c2 = reg.solve_four_denominators_for_question(
        recs_c2, question="E1", unresolved_pairwise_edges=[("A", "B"), ("C", "D")],
        scenario_constraints=[
            {"kind": "at_least_one_edge_group", "edges": [["A", "B"]]},
            {"kind": "implication", "if_edge": ["A", "B"], "then_edge": ["C", "D"]},
        ],
    )
    # Also check star (1 center + 15 leaves -> exact [1,1]) & oversized clique cover has explicit `u_prime_clique_cover_members`!
    u9_big = [{"entry_id": "V0", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CV", "representative_sort_key": "V0"}] + [
        {"entry_id": f"Q{g}_{i:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{g}_{i:02d}", "representative_sort_key": f"Q{g}_{i:02d}"}
        for g in (1, 2) for i in range(13)
    ]
    d_big = reg.solve_four_denominators_for_question(
        u9_big, question="E1",
        confirmed_feature_groups=[{"group_id": "CLQ1", "feature_kind": "protein_S_component", "members": [f"Q1_{i:02d}" for i in range(13)]}, {"group_id": "CLQ2", "feature_kind": "protein_S_component", "members": [f"Q2_{i:02d}" for i in range(13)]}],
        unresolved_pairwise_edges=[("V0", "Q1_00"), ("Q1_00", "Q2_00")],
    )
    bad_c_caught = False
    try:
        reg._validate_and_normalize_constraints([{"kind": "implication", "if_node": "A", "bogus_field": 1}])
    except reg.Gate0ARegistryError:
        bad_c_caught = True
    u9_ok = (
        d_c1["G_min"] == 1 and d_c1["G_max"] == 1 and d_c1["enrolled_min_witness"]["projected_active_unresolved_edges"] == [["A", "B"]]
        and d_c2["G_min"] == 2 and d_c2["G_max"] == 2 and d_c2["n_scenario_constraints_in_coupled_scope"] == 2
        and d_big["G_min"] == 1 and d_big["G_max"] == 3 and len(d_big["component_audits"][0]["u_prime_clique_cover_members"]) == 2
        and bad_c_caught
    )
    tests["u9_codex1_cases_active_endpoints_edge_implication_and_clique_members"] = {
        "c1_G": [d_c1["G_min"], d_c1["G_max"]], "c2_G": [d_c2["G_min"], d_c2["G_max"]],
        "clique_members_len": len(d_big["component_audits"][0]["u_prime_clique_cover_members"]), "pass": u9_ok,
    }

    # u10: Codex #1 §391.3.4 & #2 #4: Exact closed derangeable subset (`A->B, B->C` => matching_edges=2, closed_subset=0!) + separate unknown vs proven-uncontrollable!
    tri = [
        {"entry_id": x, "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{x}", "representative_sort_key": x}
        for x in ("A", "B", "C")
    ]
    ce_chain = reg.evaluate_global_family_derangement(tri, ctrl_state_key="loc_control_state", allowed_control_pairs={("A", "B"), ("B", "C")})
    ce_2cyc = reg.evaluate_global_family_derangement(tri, ctrl_state_key="loc_control_state", allowed_control_pairs={("A", "B"), ("B", "A"), ("B", "C")})
    # Scenario with BOTH one unknown-control scenario AND one proven-uncontrollable scenario -> BOTH witnesses recorded separately!
    u10_both = [
        {"entry_id": "V1", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "SAME", "representative_sort_key": "V1"},
        {"entry_id": "V2", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "SAME", "representative_sort_key": "V2"},
        {"entry_id": "U1", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "UNKNOWN", "scat_control_state": "UNKNOWN", "control_cluster_id": None, "representative_sort_key": "U1"},
    ]
    d_both_ctrl = reg.solve_four_denominators_for_question(u10_both, question="E1")
    u10_ok = (
        ce_chain["G_controlled"] == 0 and ce_chain["max_bipartite_directed_matching_edges"] == 2 and ce_chain["max_closed_derangeable_subset_size"] == 0
        and ce_2cyc["G_controlled"] == 0 and ce_2cyc["max_closed_derangeable_subset_size"] == 2
        and d_both_ctrl["proven_uncontrollable_witness"] is not None and d_both_ctrl["unknown_control_witness"] is not None
        and d_both_ctrl["controlled_bounds_kind"] == "UNPROVEN_UNKNOWN_CONTROL_STATUS_CONDITIONAL_ON_VERIFIED_EDGES"
    )
    tests["u10_exact_closed_derangeable_subset_and_separate_ctrl_witnesses"] = {
        "chain_edges_vs_closed": [ce_chain["max_bipartite_directed_matching_edges"], ce_chain["max_closed_derangeable_subset_size"]],
        "2cyc_closed": ce_2cyc["max_closed_derangeable_subset_size"], "pass": u10_ok,
    }

    # u11: Codex #1 §391.4.1 (`oracle.py`): 480 verified + 2 failed/missing RNA scans -> R2 MUST STOP (`STOP_CONFIRMATORY_UNPROVEN_CONFLICT_GRAPH_INCOMPLETE`), NEVER ELIGIBLE!
    # Also verify explicit clean scan -> R2 ELIGIBLE (still UNEXECUTED) and missing historical entity mapping -> EXPOSURE_UNKNOWN!
    raw_480 = [
        {"entry_id": f"P{i:03d}", "release_date": "2025-10-01", "exptl_methods": ["X-RAY DIFFRACTION"],
         "control_cluster_id": f"CL{i:03d}", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
         "ba1_polymer_entities": [{"entity_id": f"P{i:03d}_1", "polymer_type": "polypeptide(L)", "raw_sequence": "ACDEFGHIKL", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": f"P{i:03d}_2", "polymer_type": "polyribonucleotide", "raw_sequence": "ACGUACGUACGU", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
        for i in range(480)
    ]
    eids_480 = [r["entry_id"] for r in raw_480]
    adj_480 = {"schema": cen.ADJUDICATION_MANIFEST_SCHEMA, "records": [_mk_verified_adj(e, "localization", f"K_{e}") for e in eids_480]}
    h80_ids = [f"H{i:03d}" for i in range(80)]
    ent_map_ok = {h: [f"{h}_1"] for h in h80_ids}
    for e in eids_480:
        ent_map_ok[e] = [f"{e}_1"]
    rfam_st_fail2 = {e: ("RFAM_NOT_RUN_OR_FAILED" if e in ("P000", "P001") else "RFAM_NO_HIT") for e in eids_480}
    c_ora_fail = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480,
        retrieval_completeness=_full_comp(eids_480), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry=rfam_st_fail2, adjudication_manifest=adj_480,
        conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    # Missing historical entity list (empty `[]` for H000) -> R2 exposure_unknown -> STOP_COVERAGE_INCOMPLETE_FRAME!
    ent_map_bad_h = dict(ent_map_ok); ent_map_bad_h["H000"] = []
    c_ora_badh = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_bad_h, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480[:10]},
    )
    r2_fail_dec = c_ora_fail["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"]
    r2_badh_unk = c_ora_badh["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_exposure_unknown_entries"]
    u11_ok = (
        r2_fail_dec == "STOP_CONFIRMATORY_UNPROVEN_CONFLICT_GRAPH_INCOMPLETE"
        and c_ora_fail["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["decision_authority"] == "PRIMARY_DECISION_LAYER"
        and r2_badh_unk == 10 and (not c_ora_badh["exposure_audit_protein_only_R1_to_R4"]["protein_graph_complete"])
    )
    tests["u11_codex1_oracle480_failed_scan_blocks_and_empty_h_mapping_unknown"] = {
        "ora_fail_R2_route": r2_fail_dec, "badh_unknown_cnt": r2_badh_unk, "pass": u11_ok,
    }

    # u12: Codex #1 §391.4.2 & #2 #2: Parse failure downgrades frame (NEVER EMPTY!); BMRB FAILED or missing per-entry completeness overrides claimed True; string "false" rejected!
    gql_no_gen = {"rcsb_id": "8NG1", "rcsb_accession_info": {"initial_release_date": "2025-10-01T00:00:00Z"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 2}, "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDE"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]}
    raw_no_gen = cen.parse_rcsb_graphql_entry_to_raw(gql_no_gen)
    c_pf = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[raw_no_gen],
        retrieval_completeness=_full_comp([]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]}, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # BMRB FAILED despite claimed global_loc_sources_complete=True -> derived aux_e1_complete=False!
    comp_bmrb_fail = _full_comp(["XR1"]); comp_bmrb_fail["queried_sources"]["BMRB"] = "FAILED"
    c_bf = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_bmrb_fail, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]}, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT"},
    )
    str_bool_rej = False
    try:
        cen.derive_retrieval_completeness_strict({"frame_complete": "false", "queried_sources": {}}, in_frame_ids=[], n_parse_failure_entries=0)
    except cen.Gate0AInputError:
        str_bool_rej = True
    u12_ok = (
        c_pf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and (not c_bf["retrieval_completeness_ledger"]["all_in_frame_e1_aux_complete"])
        and c_bf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6"
        and str_bool_rej
    )
    tests["u12_itemized_completeness_parse_fail_downgrade_and_bmrb_override"] = {
        "parse_fail_route": c_pf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "bmrb_fail_route": c_bf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"], "pass": u12_ok,
    }

    # u13: Codex #1 §391.4.4: BA1 missing declared count / unaccounted asym_id rejected; Search dup `X,X,Y` rejected; EPMC drift `26->27` & `0 with rows` rejected; SASBDB/BMRB missing field rejected!
    def _t_err(fn: Any, needle: str) -> bool:
        try:
            fn()
            return False
        except cen.Gate0ATransportError as exc:
            return needle in str(exc)

    gql_no_decl = {"rcsb_id": "8ND1", "rcsb_accession_info": {"initial_release_date": "2025-10-01T00:00:00Z"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "Z_UNK"], "oper_expression": "1"}], "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDE"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]}
    raw_nd = cen.parse_rcsb_graphql_entry_to_raw(gql_no_decl)
    s_dup_rej = _t_err(lambda: cen.fetch_rcsb_post_cutoff_rnp_ids(lambda u, p: {"total_count": 2, "result_set": [{"identifier": "X"}, {"identifier": "X"}, {"identifier": "Y"}]}, snapshot_date_iso="2026-12-31"), "ERR_RCSB_SEARCH_RAW_COUNT_MISMATCH")
    def _epmc_drift(u: str, p: Any = None) -> Any:
        if "cursorMark=%2A" in u:
            return {"hitCount": 26, "nextCursorMark": "C2", "resultList": {"result": [{"id": f"P{i}"} for i in range(25)]}}
        return {"hitCount": 27, "nextCursorMark": "C2", "resultList": {"result": [{"id": "P25"}]}}
    ep_drift_rej = _t_err(lambda: cen.fetch_epmc_mentions_for_pdb(_epmc_drift, "8SY1"), "ERR_EPMC_HITCOUNT_DRIFT")
    ep_zero_rows_rej = _t_err(lambda: cen.fetch_epmc_mentions_for_pdb(lambda u, p: {"hitCount": 0, "nextCursorMark": "*", "resultList": {"result": [{"id": "P0"}]}}, "8SY1"), "ERR_EPMC_ZERO_HITCOUNT_WITH_ROWS")
    sas_miss_rej = _t_err(lambda: cen.index_sasbdb_summaries_metadata(lambda u, p: [{"code": "S1", "pdb_ids": []}]), "ERR_MISSING_REQUIRED_FIELD")
    bmrb_miss_rej = _t_err(lambda: cen.fetch_bmrb_pdb_mapping(lambda u, p: [{"pdb_id": "8SY1"}]), "ERR_MISSING_REQUIRED_FIELD")
    u13_ok = (
        "PARSE_BA1_MISSING_DECLARED_INSTANCE_COUNT" in raw_nd["parse_errors"]
        and any("PARSE_BA1_UNACCOUNTED_GEN_ASYM_ID" in e for e in raw_nd["parse_errors"])
        and s_dup_rej and ep_drift_rej and ep_zero_rows_rej and sas_miss_rej and bmrb_miss_rej
    )
    tests["u13_codex1_ba1_declared_count_unaccounted_asym_search_dup_and_epmc_drift"] = {"pass": u13_ok}

    # u14: Codex #1 §391.5 & #2 #3 (`judge.py`): Permutation-invariant same-key semantic conflict quarantine, no field fallbacks, negative provenance required, & paired E2 compat!
    s_true = _mk_verified_adj("9J1", "scattering", "SAS:1", rec_id="ADJ_SAME", paired_loc_key="LOC:1", e2_compat=True)
    s_false = _mk_verified_adj("9J1", "scattering", "SAS:1", rec_id="ADJ_SAME", paired_loc_key="LOC:1", e2_compat=False)
    r_ord1 = reg.resolve_entry_modality_status([s_true, s_false], modality="scattering", retrieval_complete=True)
    r_ord2 = reg.resolve_entry_modality_status([s_false, s_true], modality="scattering", retrieval_complete=True)
    # Unsubstantiated negative ruling (missing reviewer_id/rationale) CANNOT shrink G_max -> stays unresolved!
    neg_unsub = reg.adjudicate_single_evidence_record({"record_id": "N1", "stable_record_key": "K1", "source_db": "BMRB", "source_timestamp": "2026-01-01", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True}, modality="localization")
    # Invalid/future timestamp or missing stable_record_key cannot verify!
    bad_ts = reg.adjudicate_single_evidence_record(_mk_verified_adj("9J1", "localization", "L1", source_ts="unknown"), modality="localization", authorized_capture_date_iso="2026-12-31")
    fut_ts = reg.adjudicate_single_evidence_record(_mk_verified_adj("9J1", "localization", "L1", source_ts="2027-01-05"), modality="localization", authorized_capture_date_iso="2026-12-31")
    # Scattering flag=True CANNOT override mismatched construct_identity_ref!
    cart_mism = reg.build_cartesian_registry([{
        "entry_id": "9MM", "in_frame": True, "method": "X-ray", "loc_retrieval_complete": True, "scat_retrieval_complete": True,
        "localization_records": [_mk_verified_adj("9MM", "localization", "LOC:1", construct_ref="C_A", state_ref="S_A")],
        "scattering_records": [_mk_verified_adj("9MM", "scattering", "SAS:1", construct_ref="C_B", state_ref="S_B", paired_loc_key="LOC:1", e2_compat=True)],
    }])
    u14_ok = (
        r_ord1["base_status"] == "unresolved" and r_ord2["base_status"] == "unresolved"
        and len(r_ord1["quarantined_conflicts"]) == 1 and len(r_ord2["quarantined_conflicts"]) == 1
        and reg.sha256_canonical(r_ord1) == reg.sha256_canonical(r_ord2)
        and neg_unsub["tier_status"] == "unresolved"
        and bad_ts["tier_status"] == "unresolved" and fut_ts["tier_status"] == "unresolved"
        and cart_mism["in_frame_records"][0]["e1_question_eligibility"] == "VERIFIED"
        and cart_mism["in_frame_records"][0]["e2_question_eligibility"] == "UNRESOLVED"
        and cart_mism["nested_verified_summary"]["double_verified_compat_unverified"] == 1
    )
    tests["u14_codex1_judge_permutation_invariant_neg_prov_and_paired_e2_compat"] = {
        "perm_invariant_sha_eq": (reg.sha256_canonical(r_ord1) == reg.sha256_canonical(r_ord2)),
        "neg_unsub": neg_unsub["tier_status"], "mism_e2": cart_mism["in_frame_records"][0]["e2_question_eligibility"], "pass": u14_ok,
    }

    # u15: Exact `#7B` R1 <= R2 <= R3 <= R4 + production H80 rejects <80, empty entity lists, & 9U47!
    exp15 = cen.compute_exact_card7b_r1_to_r4_exposure(
        target_entry_ids=["E1", "E2", "E3", "E4", "E5"],
        entry_prot_entities={"H1": ["pH"], "E1": ["p1"], "E2": ["p2"], "E3": ["p3"], "B1": ["p3", "pB"], "E4": ["p4"], "E5": []},
        historical_entry_ids=["H1"], s_entity_edges=[("pH", "p1"), ("pB", "p4")], p_entity_edges=[("p1", "p2"), ("p2", "p3")], protein_graph_complete=True,
    )
    pe15 = exp15["per_entry_exposure"]
    prod_lt80_rej = prod_empty_rej = False
    try:
        cen.validate_historical_80_manifest_production({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA, "historical_80_pdb_ids": ["H1"], "entry_to_protein_entities": {"H1": ["H1_1"]}})
    except cen.Gate0AInputError:
        prod_lt80_rej = True
    try:
        cen.validate_historical_80_manifest_production({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA, "historical_80_pdb_ids": [f"H{i:03d}" for i in range(80)], "entry_to_protein_entities": {f"H{i:03d}": [] for i in range(80)}})
    except cen.Gate0AInputError:
        prod_empty_rej = True
    u15_ok = (
        pe15["E1"]["R1_status"] == "EXPOSED" and pe15["E2"]["R1_status"] == "UNEXPOSED" and pe15["E2"]["R2_status"] == "EXPOSED"
        and pe15["E3"]["R2_status"] == "UNEXPOSED" and pe15["E3"]["R3_status"] == "EXPOSED"
        and pe15["E4"]["R3_status"] == "UNEXPOSED" and pe15["E4"]["R4_status"] == "EXPOSED"
        and pe15["E5"]["R2_status"] == "EXPOSURE_UNKNOWN"
        and prod_lt80_rej and prod_empty_rej
    )
    tests["u15_exact_card7b_r1_r4_empty_target_unknown_and_strict_prod_h80"] = {"pass": u15_ok}

    # u16: Hardened Clash transport preserves received `raw_sha256` & `body_read_status` EVEN on JSON parse failure!
    good_env = {"http_proxy": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890", "HTTPS_PROXY": "http://127.0.0.1:7890", "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1"}
    parse_log: List[Dict[str, Any]] = []
    class _BadJsonResp:
        status = 200
        headers = {"Content-Type": "application/json"}
        def read(self, n: int = -1) -> bytes:
            return b'{"a":1,"a":2}'
        def __enter__(self) -> "_BadJsonResp":
            return self
        def __exit__(self, *a: Any) -> None:
            pass
    t_badj = cen.make_clash_metadata_transport(audit_log=parse_log, proxy_check_fn=lambda probe_tcp=True: good_env, sleep_fn=lambda s: None, opener_open_fn=lambda req, timeout=30: _BadJsonResp())
    badj_caught = _t_err(lambda: t_badj(cen.SASBDB_ALL_SUMMARY_URL, batch_key="sas_all"), "ERR_JSON_PARSE_FAILED")
    u16_ok = (
        badj_caught and len(parse_log) == 1
        and parse_log[0]["body_read_status"] == "READ_NONEMPTY"
        and parse_log[0]["raw_bytes"] == 13
        and parse_log[0]["raw_sha256"] == hashlib.sha256(b'{"a":1,"a":2}').hexdigest()
        and _t_err(lambda: cen.validate_metadata_only_request("https://files.rcsb.org/download/9U47.cif", method="GET"), "ERR_RAW_DATA_DOWNLOAD_FORBIDDEN")
    )
    tests["u16_clash_transport_preserves_raw_sha_on_parse_error"] = {"log_status": parse_log[0]["body_read_status"], "pass": u16_ok}

    # u17: BOTH `mock_mmseqs.sh` AND `mock_cmscan.sh` subprocess substitutes + full-length diagonal self-hit check (`Codex #1 §391.4.3 & §391.6`)!
    tmp_t = Path(tempfile.mkdtemp(prefix="c8_g0a_tool3_"))
    try:
        os.chmod(tmp_t, 0o777)
        mock_mm = tmp_t / "mock_mmseqs.sh"
        mock_mm.write_text("#!/bin/sh\nprintf 'P1\\tP1\\t1.0\\t100\\t1\\t100\\t100\\t1\\t100\\t100\\nP2\\tP2\\t1.0\\t100\\t1\\t100\\t100\\t1\\t100\\t100\\nP1\\tP2\\t0.45\\t60\\t1\\t60\\t100\\t1\\t60\\t100\\n' > \"$1\"\n", encoding="utf-8")
        mock_cm = tmp_t / "mock_cmscan.sh"
        mock_cm.write_text("#!/bin/sh\nprintf '# cmscan\\ntRNA RF00005 E001 - cm 1 70 1 70 + no 1 0.5 0.0 80.0 1.2e-18 !\\n' > \"$1\"\n", encoding="utf-8")
        os.chmod(mock_mm, 0o755); os.chmod(mock_cm, 0o755)
        mm_out = tmp_t / "mm.tsv"; cm_out = tmp_t / "cm.tblout"
        mm_rec = cen.run_isolated_local_tool_subprocess(tool_name="mock_mmseqs", binary_path=mock_mm, expected_binary_sha256=_stdlib_sha256_file(mock_mm), argv_args=[str(mm_out)], expected_output_path=mm_out, drop_to_nobody_if_root=True)
        cm_rec = cen.run_isolated_local_tool_subprocess(tool_name="mock_cmscan", binary_path=mock_cm, expected_binary_sha256=_stdlib_sha256_file(mock_cm), argv_args=[str(cm_out)], expected_output_path=cm_out, drop_to_nobody_if_root=True)
        mm_edges, mm_aud = cen.parse_mmseqs_bilateral_hits(mm_out.read_text(encoding="utf-8").splitlines(), valid_entity_ids={"P1", "P2"})
        # Truncated diagonal self-hit MUST fail `complete=False`!
        _, mm_trunc = cen.parse_mmseqs_bilateral_hits(["P1\tP1\t1.0\t50\t1\t50\t100\t1\t50\t100"], valid_entity_ids={"P1"})
        cm_hits, cm_aud = cen.parse_cmscan_rfam_tblout(cm_out.read_text(encoding="utf-8").splitlines())
        u17_ok = (mm_rec["returncode"] == 0 and cm_rec["returncode"] == 0 and mm_edges == [("P1", "P2")] and mm_aud["complete"] and (not mm_trunc["complete"]) and cm_hits == {"E001": ["RF00005"]})
        tests["u17_both_mmseqs_and_cmscan_subprocesses_and_full_self_hit"] = {"mm_ok": mm_aud["complete"], "trunc_rejected": (not mm_trunc["complete"]), "cm_hits": cm_hits, "pass": u17_ok}
    finally:
        shutil.rmtree(tmp_t, ignore_errors=True)

    # u18: Full end-to-end synthetic multi-method offline census + audited adjudication replay
    def _mk_gql(rid: str, rel: str, meth: str, doi: str, pmid: int, up: str, rel_dbs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "rcsb_id": rid, "rcsb_accession_info": {"initial_release_date": f"{rel}T00:00:00Z"},
            "exptl": [{"method": meth}], "rcsb_primary_citation": {"pdbx_database_id_DOI": doi, "pdbx_database_id_PubMed": pmid, "title": rid},
            "pdbx_database_related": rel_dbs,
            "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                            "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B", "L1"], "oper_expression": "1"}],
                            "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}},
                                                         {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}}],
                            "nonpolymer_entity_instances": [{"rcsb_nonpolymer_entity_instance_container_identifiers": {"asym_id": "L1"}}]}],
            "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": [up]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDEFGHIKL"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]},
                                 {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "ACGUACGUACGU"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}],
        }
    gql_e2e = [
        _mk_gql("8SY1", "2025-10-01", "X-RAY DIFFRACTION", "10.1/sy1", 9001, "P11111", []),
        _mk_gql("8SY2", "2025-11-01", "ELECTRON MICROSCOPY", "10.1/sy2", 9002, "P22222", []),
        _mk_gql("8SY3", "2025-12-01", "SOLUTION NMR", "10.1/sy3", 9003, "P33333", [{"db_name": "BMRB", "db_id": "31000", "content_type": "unspecified"}]),
    ]
    def _mock_e2e(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        cen.validate_metadata_only_request(url, method=("POST" if payload is not None else "GET"))
        if url == cen.RCSB_SEARCH_URL:
            return {"total_count": 3, "result_set": [{"identifier": "8SY1"}, {"identifier": "8SY2"}, {"identifier": "8SY3"}]}
        if url == cen.RCSB_GRAPHQL_URL:
            return {"data": {"entries": gql_e2e}}
        if url == cen.SASBDB_ALL_SUMMARY_URL:
            return [{"code": "SASDSY1", "experiment_type": "SAXS", "pdb_ids": [], "uniprot_ids": ["P11111"], "dois": ["10.1/indep"], "pmids": [], "q_min": 0.01, "q_max": 0.35}]
        if url == cen.BMRB_PDB_MAP_URL:
            return [{"pdb_id": "8SY3", "bmrb_ids": ["31000"]}]
        if url.startswith(cen.EPMC_SEARCH_BASE_URL):
            if "8SY1" in url:
                return {"hitCount": 1, "nextCursorMark": "*", "resultList": {"result": [{"id": "PM9999", "pmid": "9999", "doi": "10.1/xl1", "title": "XL-MS", "abstractText": "XL-MS and SAXS"}]}}
            return {"hitCount": 0, "nextCursorMark": "*", "resultList": {"result": []}}
        raise RuntimeError(f"UNEXPECTED:{url}")

    m_ids, m_smeta = cen.fetch_rcsb_post_cutoff_rnp_ids(_mock_e2e, snapshot_date_iso="2026-12-31")
    m_raw = cen.fetch_rcsb_entries_metadata(_mock_e2e, m_ids)
    m_sas = cen.index_sasbdb_summaries_metadata(_mock_e2e)
    m_bmrb = cen.fetch_bmrb_pdb_mapping(_mock_e2e)
    pe_c: Dict[str, Any] = {}
    for r in m_raw:
        r["bmrb_ids"] = m_bmrb.get(r["entry_id"], [])
        r["sasbdb_matches"] = cen.match_sasbdb_for_entry(r, m_sas)
        eps, ep_m = cen.fetch_epmc_mentions_for_pdb(_mock_e2e, r["entry_id"], r.get("primary_doi"))
        r["epmc_abstracts"] = eps
        pe_c[r["entry_id"]] = {"localization_complete": ep_m["complete"], "scattering_complete": ep_m["complete"]}
    syn_census = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=m_raw,
        retrieval_completeness={"frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True, "per_entry_modality_complete": pe_c, "queried_sources": {"RCSB_SEARCH": m_smeta["status"], "RCSB_GRAPHQL": "COMPLETE", "SASBDB": m_sas["status"], "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"}},
        ncbi_parents=syn_nodes, historical_entry_ids=["HIST1"],
        entry_prot_entities={"HIST1": ["HIST1_1"], "8SY1": ["8SY1_1"], "8SY2": ["8SY2_1"], "8SY3": ["8SY3_1"]},
        s_entity_edges=[("HIST1_1", "8SY2_1")], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"8SY1": "RFAM_NO_HIT", "8SY2": "RFAM_NO_HIT", "8SY3": "RFAM_NO_HIT"},
        adjudication_manifest={"schema": cen.ADJUDICATION_MANIFEST_SCHEMA, "records": [
            _mk_verified_adj("8SY1", "localization", "EPMC_LOC:PM9999"),
            _mk_verified_adj("8SY1", "scattering", "SASBDB:SASDSY1", paired_loc_key="EPMC_LOC:PM9999"),
            {"entry_id": "8SY3", "modality": "localization", "record_id": "ADJ_CIRC", "stable_record_key": "BMRB:31000", "source_db": "BMRB", "source_timestamp": "2026-01-01T00:00:00Z", "reviewer_id": "R1", "evidence_rationale": "Used in NMR solve", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True},
        ]},
    )
    r2_e1 = syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_denominators"]
    r2_e2 = syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E2_denominators"]
    u18_ok = (r2_e1["G_min"] == 1 and r2_e1["G_max"] == 1 and r2_e2["G_min"] == 1 and r2_e2["G_max"] == 1 and syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6")
    tests["u18_end_to_end_synthetic_census_and_nonpolymer_accounting"] = {"r2_e1_G": [r2_e1["G_min"], r2_e1["G_max"]], "r2_e2_G": [r2_e2["G_min"], r2_e2["G_max"]], "pass": u18_ok}


    # u19: Full-Payload Itemized-Recomputation Once-Only Ledger (`Codex #1 §395.4`, `Codex #2 §233 #1–#2`):
    #   - Validates BOTH framework sources (`RCSB_SEARCH` & `RCSB_GRAPHQL`) counts & raw ID digest;
    #   - Recomputes 4x4 matrix, R1..R4 strata, method counts, and worklist counts from itemized rows;
    #   - Verifies 4 distinct outcomes: COMPLETED_PROVEN_SCIENTIFIC_STOP, COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD
    #     (missing per-entry completeness!), FAILED_RETRIEVAL_OR_LOCAL_STEP, AND rejects GraphQL 479!=480 /
    #     tampered 4x4 matrix / conflated outcome (`FAILED_HALTED`)!
    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_g0a_lc7_"))
    u19_full_root_0444_checked = (os.geteuid() == 0)
    try:
        is_root = u19_full_root_0444_checked
        bdir = tmp_dir / "bound"; bdir.mkdir()
        fake_bound: Dict[str, Path] = {}
        f_shas: Dict[str, str] = {}
        for bk, fn in (
            ("prelock", "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"),
            ("stage2_report", "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md"),
            ("annex", "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md"),
            ("power", "card8_gate0a_power_v7.py"),
            ("registry", "card8_gate0a_registry_v7.py"),
            ("census", "card8_gate0a_census_v7.py"),
            ("controller", "run_card8_gate0a_controller_v7.py"),
        ):
            fp = bdir / fn
            fp.write_text(f"MOCK_G0A_V7_{bk}\n", encoding="utf-8")
            if is_root:
                os.chown(fp, 0, 0); os.chmod(fp, 0o444)
            fake_bound[bk] = fp; f_shas[bk] = _stdlib_sha256_file(fp)

        la_body = {
            "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
            "assets": {
                k: {"path": f"/synth/assets/{k}", "sha256": hashlib.sha256(f"ASSET_{k}".encode()).hexdigest(), "version": "1.0-synth"}
                for k in REQUIRED_LOCAL_ASSET_KEYS
            },
        }
        la_f = tmp_dir / "local_assets.json"; la_f.write_bytes(_stdlib_canonical_bytes(la_body))
        h80_ids_ok = [f"H{i:03d}" for i in range(80)]
        h80_body = {
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "historical_80_pdb_ids": h80_ids_ok,
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in h80_ids_ok},
        }
        h80_f = tmp_dir / "h80.json"; h80_f.write_bytes(_stdlib_canonical_bytes(h80_body))
        h80_bad9u = tmp_dir / "h80_bad.json"
        h80_bad9u.write_bytes(_stdlib_canonical_bytes({
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "historical_80_pdb_ids": ["9U47"] + h80_ids_ok[1:],
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in (["9U47"] + h80_ids_ok[1:])},
        }))
        if is_root:
            for rf in (la_f, h80_f, h80_bad9u):
                os.chown(rf, 0, 0); os.chmod(rf, 0o444)

        man_body = {
            "schema": LIVE_MANIFEST_SCHEMA, "run_id": "RUN_SYNTH_V7_001",
            "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
            "approval_ref": "SYNTH_APPROVAL_ONLY", "budgets": {"max_total_requests": 100, "max_wall_s": 60},
            "local_assets_manifest_path": str(la_f), "local_assets_manifest_sha256": _stdlib_sha256_file(la_f),
            "historical_80_manifest_path": str(h80_f), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_f),
            "files_sha256": f_shas,
        }
        man_f = tmp_dir / "man.json"; man_f.write_bytes(_stdlib_canonical_bytes(man_body))
        man_bad9u = tmp_dir / "man_bad9u.json"
        man_bad9u.write_bytes(_stdlib_canonical_bytes(dict(man_body, historical_80_manifest_path=str(h80_bad9u), historical_80_manifest_sha256=_stdlib_sha256_file(h80_bad9u))))
        if is_root:
            for mf in (man_f, man_bad9u):
                os.chown(mf, 0, 0); os.chmod(mf, 0o444)

        # (a) Bad H80 manifest (9U47) rejected BEFORE START_LOCK
        ld0 = tmp_dir / "l0"; ld0.mkdir()
        bad9u_caught = False
        try:
            verify_live_preconditions_and_acquire_lock(lock_dir=ld0, out_path=ld0 / "o.json", annex_path=fake_bound["annex"], manifest_path=man_bad9u, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        except RuntimeError as exc:
            bad9u_caught = ("ERR_HISTORICAL80_CONTAINS_9U47" in str(exc))
        zero_cons = not (ld0 / LIVE_START_LOCK_NAME).exists()

        # Synthetic census with 5 sources COMPLETE but missing one per_entry_modality_complete -> INCOMPLETE_OR_UNPROVEN!
        comp_miss_pe = _full_comp(["XR1"])  # NM1 missing from per_entry_modality_complete!
        c_miss_pe = cen.run_gate0a_census_core(
            snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
            retrieval_completeness=comp_miss_pe, ncbi_parents=syn_nodes,
            historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
            s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
            rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        )

        def _mk_full_receipt(lc_s: Dict[str, Any], census_obj: Dict[str, Any], outcome: str, *, bad_gql_cnt: bool = False, tamper_mat: bool = False) -> Dict[str, Any]:
            c_copy = json.loads(json.dumps(census_obj))
            if tamper_mat:
                c_copy["cartesian_registry"]["cartesian_4x4_counts"]["E1_verified"]["E2_scat_verified"] += 99
            qs_c = c_copy["retrieval_completeness_ledger"]["queried_sources"]
            n_tot_c = c_copy["cartesian_registry"]["n_total_entries_input"]
            raw_sha_c = c_copy["retrieval_completeness_ledger"]["raw_entry_ids_sha256"]
            src_r = {}
            for sn in REQUIRED_FIVE_SOURCES:
                st_s = qs_c[sn]
                if sn in REQUIRED_FRAMEWORK_SOURCES:
                    cnt = (0 if st_s == "COMPLETE_ZERO" else (max(0, n_tot_c - 1) if (sn == "RCSB_GRAPHQL" and bad_gql_cnt) else n_tot_c))
                    src_r[sn] = {"status": st_s, "raw_count": cnt, "unique_count": cnt, "unique_keys_sha256": raw_sha_c, "payload_sha256": hashlib.sha256(f"SRC_{sn}".encode()).hexdigest()}
                else:
                    cnt = 0 if st_s == "COMPLETE_ZERO" else 1
                    src_r[sn] = {"status": st_s, "raw_count": cnt, "unique_count": cnt, "payload_sha256": hashlib.sha256(f"SRC_{sn}".encode()).hexdigest()}
            step_bind = {"taxonomy_nodes_dmp": "nodes_dmp", "mmseqs_protein_graph": "mmseqs_bin", "cmscan_rfam_14_9": "cmscan_bin", "ba1_ccd_accounting": "protenix_ccd"}
            stp_r = {
                stp: {
                    "status": "COMPLETED", "returncode": 0,
                    "asset_sha256": lc_s["validated_local_assets"][ak]["sha256"],
                    "output_sha256": hashlib.sha256(f"OUT_{stp}".encode()).hexdigest(),
                }
                for stp, ak in step_bind.items()
            }
            r2_c = c_copy["stratified_by_deexposure_rule_R1_to_R4"]["R2"]
            det = {
                "schema": LIVE_RECEIPT_SCHEMA,
                "run_id": lc_s["run_id"],
                "manifest_sha256": lc_s["manifest_info"]["sha256"],
                "local_assets_manifest_sha256": lc_s["referenced_manifests"]["local_assets"]["sha256"],
                "historical_80_manifest_sha256": lc_s["referenced_manifests"]["historical_80"]["sha256"],
                "run_outcome": outcome,
                "primary_r2_e1_routing": r2_c["unexposed_E1_routing"]["routing_decision"],
                "primary_r2_e2_routing": r2_c["unexposed_E2_routing"]["routing_decision"],
                "source_fetch_receipts": src_r,
                "local_step_receipts": stp_r,
                "census_payload": c_copy,
            }
            return {"deterministic_payload": det, "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()}

        def _run_case(sub: str, census_obj: Dict[str, Any], outcome: str, **kw: Any) -> Tuple[int, Dict[str, Any]]:
            ld = tmp_dir / sub; ld.mkdir()
            lc = verify_live_preconditions_and_acquire_lock(lock_dir=ld, out_path=ld / "r.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
            rc = _execute_live_with_terminal_ledger(
                out_path=ld / "r.json", ctrl_env=ctrl_env, lc_state=lc,
                run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, _mk_full_receipt(lc_state, census_obj, outcome, **kw)) and 0),
            )
            return rc, json.loads(lc["terminal_state_path"].read_text(encoding="utf-8"))

        # (b) Complete clean proven scientific stop -> COMPLETED_ONCE_VERIFIED (`COMPLETED_PROVEN_SCIENTIFIC_STOP`)
        rc1, t1 = _run_case("l1", syn_census, "COMPLETED_PROVEN_SCIENTIFIC_STOP")
        # (c) Missing per_entry_modality_complete (5 sources COMPLETE!) -> COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN!
        rc2, t2 = _run_case("l2", c_miss_pe, "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD")
        # (d) Misclassifying missing per_entry_modality_complete as COMPLETED_PROVEN_SCIENTIFIC_STOP -> FAILED_HALTED!
        rc3, t3 = _run_case("l3", c_miss_pe, "COMPLETED_PROVEN_SCIENTIFIC_STOP")
        # (e) Clean retrieval failure (`c_bf` BMRB=FAILED) -> COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE
        rc4, t4 = _run_case("l4", c_bf, "FAILED_RETRIEVAL_OR_LOCAL_STEP")
        # (f) GraphQL count 2 != 3 mismatch -> FAILED_HALTED!
        rc5, t5 = _run_case("l5", syn_census, "COMPLETED_PROVEN_SCIENTIFIC_STOP", bad_gql_cnt=True)
        # (g) Tampered 4x4 matrix mismatch against itemized records -> FAILED_HALTED!
        rc6, t6 = _run_case("l6", syn_census, "COMPLETED_PROVEN_SCIENTIFIC_STOP", tamper_mat=True)

        u19_ok = (
            bad9u_caught and zero_cons
            and rc1 == 0 and t1["state"] == "COMPLETED_ONCE_VERIFIED" and t1["run_outcome"] == "COMPLETED_PROVEN_SCIENTIFIC_STOP"
            and rc2 == 0 and t2["state"] == "COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN" and t2["missing_per_entry_completeness_ids"] == ["NM1"]
            and rc3 == 2 and t3["state"] == "FAILED_HALTED"
            and rc4 == 0 and t4["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rc5 == 2 and t5["state"] == "FAILED_HALTED"
            and rc6 == 2 and t6["state"] == "FAILED_HALTED"
        )
        tests["u19_full_payload_itemized_recomp_and_4way_outcome_ledger"] = {
            "proven_stop": t1["state"], "missing_pe_state": t2["state"],
            "conflate_pe_rej": t3["state"], "gql_mismatch_rej": t5["state"], "tamper_mat_rej": t6["state"], "pass": u19_ok,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # u20: Complete worklist truncation warning wording (`TRUNCATED_VIEW_ONLY`) + Stage I/II frozen SHA bindings
    pre_sha = _stdlib_sha256_file(PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md")
    s2_sha = _stdlib_sha256_file(PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md")
    c_wl_cap = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
        retrieval_completeness=_full_comp(["XR1", "NM1"]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        max_worklist_items=1,
    )
    wl_s = c_wl_cap["bounded_unresolved_adjudication_worklist"]
    u20_ok = (
        pre_sha == cen.PRELOCK_V1_0_SHA256 and s2_sha == cen.STAGE2_REPORT_V1_0_SHA256
        and wl_s["truncated"] is True and wl_s["unemitted_item_count"] == (wl_s["total_items"] - 1)
        and wl_s["termination_criterion"].startswith("TRUNCATED_VIEW_ONLY:") and len(wl_s["counts_by_kind"]) >= 2
    )
    tests["u20_worklist_truncation_warning_and_stage12_sha_binding"] = {
        "wl_total": wl_s["total_items"], "wl_unemitted": wl_s["unemitted_item_count"],
        "trunc_warn_ok": wl_s["termination_criterion"].startswith("TRUNCATED_VIEW_ONLY:"), "pass": u20_ok,
    }

    # u21: Codex #1 §393.3 #1-2 (`logic.py`, `test.py`, `xor_off`) & Codex #2 §231 #1:
    #   - 15-bit (32768 > 16384) out-of-stratum contradiction (shared_decision_group + at_least_one + mutex) -> REJECTED!
    #   - 15-leaf D+xor+2 implications out-of-stratum contradiction -> REJECTED!
    #   - Feasible out-of-stratum `xor_off` (`{A}` stratum, out-of-stratum `B, C, D` XOR) & empty projection ->
    #     min/max global witnesses contain ALL mandatory verified nodes + chosen out-of-stratum edge!
    #   - Budget-exceeded out-of-stratum component (`exact_feasibility_step_cap=1`) -> UNPROVEN_BUDGET_EXCEEDED ->
    #     STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY (NEVER ELIGIBLE, NEVER EMPTY, NEVER PROVEN_FAIL_EXACT_WITNESS)!
    r480_in = [
        {"entry_id": f"S{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CS{i:03d}", "representative_sort_key": f"S{i:03d}"}
        for i in range(480)
    ]
    s480_ids = [r["entry_id"] for r in r480_in]
    out_logic = (
        [{"entry_id": "VOUT", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CVO", "representative_sort_key": "VOUT"}]
        + [{"entry_id": f"UOUT{j:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CUO{j:02d}", "representative_sort_key": f"UOUT{j:02d}"} for j in range(13)]
    )
    logic_infeas_caught = False
    try:
        reg.solve_four_denominators_for_question(
            r480_in + out_logic, question="E1", stratum_entry_ids=s480_ids,
            unresolved_pairwise_edges=[("VOUT", "UOUT00"), ("VOUT", "UOUT01")],
            scenario_constraints=[
                {"kind": "shared_decision_group", "nodes": ["VOUT"] + [f"UOUT{j:02d}" for j in range(13)]},
                {"kind": "at_least_one_edge_group", "edges": [["VOUT", "UOUT00"]]},
                {"kind": "at_least_one_edge_group", "edges": [["VOUT", "UOUT01"]]},
                {"kind": "mutex_edge_group", "edges": [["VOUT", "UOUT00"], ["VOUT", "UOUT01"]]},
            ],
        )
    except reg.Gate0ARegistryError as exc:
        logic_infeas_caught = (exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS")

    out_c2 = (
        [{"entry_id": "DCEN", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CDC", "representative_sort_key": "DCEN"}]
        + [{"entry_id": f"DLF{j:02d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CDL{j:02d}", "representative_sort_key": f"DLF{j:02d}"} for j in range(15)]
    )
    c2_15leaf_caught = False
    try:
        reg.solve_four_denominators_for_question(
            r480_in + out_c2, question="E1", stratum_entry_ids=s480_ids,
            unresolved_pairwise_edges=[("DCEN", f"DLF{j:02d}") for j in range(15)],
            scenario_constraints=[
                {"kind": "xor_edge_group", "trigger_node": "DCEN", "edges": [["DCEN", f"DLF{j:02d}"] for j in range(15)]},
                {"kind": "implication", "if_node": "DCEN", "then_edge": ["DCEN", "DLF00"]},
                {"kind": "implication", "if_node": "DCEN", "then_edge": ["DCEN", "DLF01"]},
            ],
        )
    except reg.Gate0ARegistryError as exc:
        c2_15leaf_caught = (exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS")

    # Feasible `xor_off`: A,B,C,D all verified, stratum={A}, D XOR {B-D, C-D} -> global_active_nodes MUST contain A,B,C,D + 1 edge!
    abcd = [
        {"entry_id": x, "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{x}", "representative_sort_key": x}
        for x in ("A", "B", "C", "D")
    ]
    d_xoff = reg.solve_four_denominators_for_question(
        abcd, question="E1", stratum_entry_ids=["A"],
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
    )
    d_empty_proj = reg.solve_four_denominators_for_question(
        abcd, question="E1", stratum_entry_ids=[],
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
    )
    # Budget exceeded on ambiguous out-of-stratum component (`exact_feasibility_step_cap=1`) -> conservative hold!
    d_bud = reg.solve_four_denominators_for_question(
        r480_in + abcd[1:], question="E1", stratum_entry_ids=s480_ids,
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
        exact_feasibility_step_cap=1,
    )
    r_bud = reg.route_gate0a_question(d_bud, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    d_bud_empty = reg.solve_four_denominators_for_question(
        abcd[1:], question="E1", stratum_entry_ids=[],
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
        exact_feasibility_step_cap=1,
    )
    r_bud_empty = reg.route_gate0a_question(d_bud_empty, stratum_name="R2_unexposed")
    u21_ok = (
        logic_infeas_caught and c2_15leaf_caught
        and d_xoff["G_min"] == 1 and d_xoff["enrolled_min_witness"]["global_active_nodes"] == ["A", "B", "C", "D"]
        and len(d_xoff["enrolled_min_witness"]["global_active_unresolved_edges"]) == 1
        and d_empty_proj["G_max"] == 0 and d_empty_proj["enrolled_min_witness"]["global_active_nodes"] == ["A", "B", "C", "D"]
        and len(d_empty_proj["enrolled_min_witness"]["global_active_unresolved_edges"]) == 1
        and d_bud["global_feasibility_status"] == "UNPROVEN_BUDGET_EXCEEDED"
        and r_bud["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY"
        and r_bud_empty["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY"
    )
    tests["u21_out_of_stratum_infeasibility_global_witnesses_and_budget_hold"] = {
        "logic_15bit_rej": logic_infeas_caught, "c2_15leaf_rej": c2_15leaf_caught,
        "xoff_g_nodes": len(d_xoff["enrolled_min_witness"]["global_active_nodes"]),
        "bud_route": r_bud["routing_decision"], "pass": u21_ok,
    }

    # u22: Codex #1 §393.3 #3 & Codex #2 §231 #1: Infeasible baseline with C=UNKNOWN (and C=VERIFIED_ILLEGAL)
    #   must NOT pollute compatible-scenario control flags when C never survives as representative in 481->480 XOR!
    u22_base_unk = [dict(r) for r in u7_481]
    u22_base_unk[2]["loc_control_state"] = "UNKNOWN"
    d_22_unk = reg.solve_four_denominators_for_question(u22_base_unk, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_22_unk = reg.route_gate0a_question(d_22_unk, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    u22_base_ill = [dict(r) for r in u7_481]
    u22_base_ill[2]["loc_control_state"] = "VERIFIED_ILLEGAL"
    d_22_ill = reg.solve_four_denominators_for_question(u22_base_ill, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_22_ill = reg.route_gate0a_question(d_22_ill, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    u22_ok = (
        d_22_unk["confirmed_baseline_control_diagnostic"]["has_unknown_control_status"] is True
        and d_22_unk["confirmed_baseline_control_diagnostic"]["confirmed_baseline_scenario_feasible"] is False
        and d_22_unk["any_scenario_has_unknown_control_status"] is False
        and d_22_unk["G_controlled_min"] == 480 and d_22_unk["G_controlled_max"] == 480
        and d_22_unk["all_compatible_scenarios_globally_controllable"] is True
        and r_22_unk["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and d_22_ill["any_scenario_has_verified_illegal_control"] is False
        and r_22_ill["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and d_both_ctrl["proven_uncontrollable_witness"]["scenario_index"] is not None
        and "global_active_nodes" in d_both_ctrl["proven_uncontrollable_witness"]
    )
    tests["u22_infeasible_baseline_control_isolation_and_replayable_ctrl_witnesses"] = {
        "unk_route": r_22_unk["routing_decision"], "ill_route": r_22_ill["routing_decision"],
        "unk_flag": d_22_unk["any_scenario_has_unknown_control_status"], "pass": u22_ok,
    }

    # u23: Codex #1 §393.4 (`oracle.py` 7 variants, `bounds.py` lowercase S/P, `core.py` COMPLETE_HITS+0 rows)
    #      & Codex #2 §231 #3 (per-entry loc_complete=True + non-empty incomplete_sources on 0 records,
    #      `protein_graph_complete="false"` rejected, `protein_graph_complete=None` conservative hold, alias collision rejected)!
    # (1) Lowercase Rfam keys share family -> [479, 479] PROVEN_FAIL (identical to uppercase!)
    rfam_lc = {e: ([] if e not in ("P000", "P001") else ["RF00001"]) for e in eids_480}
    rfam_lc_map = {(e.lower() if e in ("P000", "P001") else e): v for e, v in rfam_lc.items()}
    c_lc_rfam = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480,
        retrieval_completeness=_full_comp(eids_480), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, entry_rfam_families=rfam_lc_map, adjudication_manifest=adj_480,
        conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    # (2) Lowercase protein map keys in direct `build_conflict_feature_groups_and_edges` -> S/P conflict preserved (`[1,1]`)!
    fg_lc, cp_lc, _ = cen.build_conflict_feature_groups_and_edges(
        in_frame_entry_ids=["E1", "E2"], entry_prot_entities={"e1": ["p1"], "e2": ["p2"]},
        s_entity_edges=[("P1", "P2")], p_entity_edges=[],
    )
    # (3) Explicit RFAM_HIT missing family list -> conflict_graph_complete=False -> UNPROVEN stop + worklist >= 2!
    rfam_hit_empty_st = {e: ("RFAM_HIT" if e in ("P000", "P001") else "RFAM_NO_HIT") for e in eids_480}
    c_hit_nofam = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, rna_rfam_status_by_entry={k: v for k, v in rfam_hit_empty_st.items() if k in eids_480[:10]},
    )
    # (4) Unscreened short RNA + explicit RFAM_NO_HIT contradiction -> conflict_graph_complete=False!
    c_short_contra = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480[:10]},
        unscreened_short_rna_entries=["P000", "P001"],
    )
    # (5) Per-entry loc_complete=True + non-empty incomplete_sources=["BMRB"] -> aux_e1_complete=False!
    comp_contra_bmrb = _full_comp(["XR1"])
    comp_contra_bmrb["per_entry_modality_complete"]["XR1"]["localization_incomplete_sources"] = ["BMRB"]
    c_inc_contra = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_contra_bmrb, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True, rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT"},
    )
    # (6) 5 sources COMPLETE + per-entry loc_complete=True with incomplete_sources=["EuropePMC"] + 0 records -> STOP_COVERAGE_INCOMPLETE_AUXILIARY (NEVER EMPTY!)
    comp_zero_contra = {
        "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
        "queried_sources": {"RCSB_SEARCH": "COMPLETE_ZERO", "RCSB_GRAPHQL": "COMPLETE_ZERO", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
        "per_entry_modality_complete": {"GHOST": {"localization_complete": True, "scattering_complete": True, "localization_incomplete_sources": ["EuropePMC"]}},
    }
    c_z_contra = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness=comp_zero_contra, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # (7) RCSB_SEARCH COMPLETE_ZERO with 1 entry AND reverse COMPLETE_HITS with 0 entries -> STOP_COVERAGE_INCOMPLETE_FRAME!
    comp_cz_1 = _full_comp(["XR1"]); comp_cz_1["queried_sources"]["RCSB_SEARCH"] = "COMPLETE_ZERO"
    c_cz_1 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_cz_1, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True, rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT"},
    )
    c_ch_0 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness=_full_comp([]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # (8) protein_graph_complete="false" rejected; None -> conservative EXPOSURE_UNKNOWN; alias collision rejected!
    pg_str_rej = alias_rej = False
    try:
        cen.compute_exact_card7b_r1_to_r4_exposure(target_entry_ids=["E1"], entry_prot_entities={"H1": ["P0"], "E1": ["P1"]}, historical_entry_ids=["H1"], s_entity_edges=[], p_entity_edges=[], protein_graph_complete="false")  # type: ignore[arg-type]
    except cen.Gate0AInputError:
        pg_str_rej = True
    exp_none = cen.compute_exact_card7b_r1_to_r4_exposure(target_entry_ids=["E1"], entry_prot_entities={"H1": ["P0"], "E1": ["P1"]}, historical_entry_ids=["H1"], s_entity_edges=[], p_entity_edges=[])
    try:
        cen.canonicalize_entry_keyed_map({"1abc": ["P1"], "1ABC": ["P2"]}, map_name="test_alias")
    except cen.Gate0AInputError:
        alias_rej = True

    r2_lc_d = c_lc_rfam["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_denominators"]
    r2_lc_r = c_lc_rfam["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]
    u23_ok = (
        r2_lc_d["G_min"] == 479 and r2_lc_d["G_max"] == 479 and r2_lc_r["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE"
        and len(fg_lc) == 1 and fg_lc[0]["members"] == ["E1", "E2"]
        and (not c_hit_nofam["retrieval_completeness_ledger"]["conflict_graph_complete"]) and c_hit_nofam["separate_rna_rfam_audit"]["n_rfam_contradictions"] == 2
        and (not c_short_contra["retrieval_completeness_ledger"]["conflict_graph_complete"]) and c_short_contra["separate_rna_rfam_audit"]["n_rfam_contradictions"] == 2
        and (not c_inc_contra["retrieval_completeness_ledger"]["all_in_frame_e1_aux_complete"])
        and c_z_contra["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_AUXILIARY"
        and c_cz_1["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and c_ch_0["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and pg_str_rej and (not exp_none["protein_graph_complete"]) and exp_none["per_entry_exposure"]["E1"]["R2_status"] == "EXPOSURE_UNKNOWN" and alias_rej
    )
    tests["u23_unified_canonical_maps_rfam_and_coverage_conservation"] = {
        "lc_rfam_G": [r2_lc_d["G_min"], r2_lc_d["G_max"]],
        "zero_contra_route": c_z_contra["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "ch0_route": c_ch_0["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"], "pass": u23_ok,
    }

    # u24: Codex #1 §393.5 (`date.py`) & Codex #2 §231 #2:
    #   - T25:00:00Z, T99:99:99Z, and TZ rollover > authorized_capture_date_iso rejected!
    #   - Unsubstantiated single-chain mark stays unresolved (never shrinks G_max); audited single-chain confirms ineligible!
    #   - E2 negative without paired key, with nonexistent key, or without evidence_ref stays UNRESOLVED ([0, 1], NEVER EMPTY)!
    #   - {L1, L2} verified + S1 verified with negative ONLY on L1 -> E2 UNRESOLVED ([0,1], worklist has L2), E1=VERIFIED;
    #     adding verified negative on L2 via `e2_pair_assessments` -> E2 INELIGIBLE (`E2_COMPAT_CONFIRMED_INCOMPATIBLE`), E1=VERIFIED!
    ts_25 = reg.adjudicate_single_evidence_record(_mk_verified_adj("9D1", "localization", "L1", source_ts="2026-01-01T25:00:00Z"), modality="localization", authorized_capture_date_iso="2026-12-31")
    ts_99 = reg.adjudicate_single_evidence_record(_mk_verified_adj("9D1", "localization", "L1", source_ts="2026-01-01T99:99:99Z"), modality="localization", authorized_capture_date_iso="2026-12-31")
    ts_tz_roll = reg.adjudicate_single_evidence_record(_mk_verified_adj("9D1", "localization", "L1", source_ts="2026-12-31T23:30:00-05:00"), modality="localization", authorized_capture_date_iso="2026-12-31")
    sc_unsub = reg.adjudicate_single_evidence_record({"record_id": "SC1", "is_separate_single_chain_marks_only": True}, modality="localization")
    sc_aud = reg.adjudicate_single_evidence_record({
        "record_id": "SC2", "stable_record_key": "K_SC2", "source_db": "CURATED", "source_timestamp": "2026-01-01T00:00:00Z",
        "reviewer_id": "R1", "evidence_rationale": "Only individual single-chain clips", "adjudication_mode": "audited_adjudication_manifest",
        "is_separate_single_chain_marks_only": True,
    }, modality="localization", authorized_capture_date_iso="2026-12-31")

    def _e2_check(locs: List[Dict[str, Any]], scats: List[Dict[str, Any]]) -> Dict[str, Any]:
        return reg.build_cartesian_registry([{
            "entry_id": "9E2", "in_frame": True, "method": "X-ray", "loc_retrieval_complete": True, "scat_retrieval_complete": True,
            "localization_records": locs, "scattering_records": scats,
        }])["in_frame_records"][0]

    l1 = _mk_verified_adj("9E2", "localization", "L1")
    l2 = _mk_verified_adj("9E2", "localization", "L2")
    e2_nokey = _e2_check([l1], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key=None, e2_compat=False, e2_compat_ref="REF_NEG")])
    e2_badkey = _e2_check([l1], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L_NOPE", e2_compat=False, e2_compat_ref="REF_NEG")])
    e2_noref = _e2_check([l1], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L1", e2_compat=False, e2_compat_ref=None)])
    e2_partial = _e2_check([l1, l2], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L1", e2_compat=False, e2_compat_ref="REF_NEG_L1")])
    s_exh = _mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L1", e2_compat=False, e2_compat_ref="REF_NEG_L1")
    s_exh["e2_pair_assessments"] = [{"loc_record_key": "L2", "compatible": False, "evidence_ref": "REF_NEG_L2"}]
    e2_exh = _e2_check([l1, l2], [s_exh])
    u24_ok = (
        ts_25["tier_status"] == "unresolved" and ts_99["tier_status"] == "unresolved" and ts_tz_roll["tier_status"] == "unresolved"
        and sc_unsub["tier_status"] == "unresolved" and sc_aud["tier_status"] == "confirmed_ineligible"
        and e2_nokey["e2_question_eligibility"] == "UNRESOLVED"
        and e2_badkey["e2_question_eligibility"] == "UNRESOLVED"
        and e2_noref["e2_question_eligibility"] == "UNRESOLVED"
        and e2_partial["e1_question_eligibility"] == "VERIFIED" and e2_partial["e2_question_eligibility"] == "UNRESOLVED"
        and len(e2_partial["e2_unverified_candidate_pairs"]) == 1 and e2_partial["e2_unverified_candidate_pairs"][0]["loc_stable_record_key"] == "L2"
        and e2_exh["e1_question_eligibility"] == "VERIFIED" and e2_exh["e2_question_eligibility"] == "INELIGIBLE"
        and e2_exh["e2_compat_status"] == "E2_COMPAT_CONFIRMED_INCOMPATIBLE"
    )
    tests["u24_e2_pairwise_negative_coverage_single_chain_prov_and_full_iso_time"] = {
        "bad_times_unres": (ts_25["tier_status"] == ts_99["tier_status"] == ts_tz_roll["tier_status"] == "unresolved"),
        "partial_e2": e2_partial["e2_question_eligibility"], "exh_e2": e2_exh["e2_question_eligibility"], "pass": u24_ok,
    }


    # u25: Codex #1 §395.3 (`nest.py`, `scope.py`, `extra.py`):
    #   - Joint nested (`E2 ⊆ E1`) solver closes `nest.py` (`B, C` E1-verified E2-ineligible, `A` E1/E2-unr,
    #     confirmed `AB, BC`, `mutex([AB, BC])` -> E2 MUST be `[0, 0]`, `EMPTY_REAL_ESTIMAND`, invariant to order!);
    #   - Explicit constraint `scope`: `scope.py` (`A` E1/E2-unr, `B` E1-unr E2-inelig, `shared_decision_group([A,B])`):
    #     `scope="E1"`/`"SHARED_GRAPH"` -> `E2=[0,1]`; explicit `scope="BOTH_SEPARATE"` -> `E2=[0,0]`;
    #   - `extra.py`: constraint referencing unregistered ID -> `ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID`;
    #   - Embedded deterministic 216-case 3-node joint nested `(E1, E2)` brute-force cross-check (`0` errors)!
    nest_recs = [
        {"entry_id": "A", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "UNRESOLVED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    nest_c = [{"kind": "mutex_edge_group", "edges": [["A", "B"], ["B", "C"]]}]
    d_nest_e1 = reg.solve_four_denominators_for_question(nest_recs, question="E1", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    d_nest_e2 = reg.solve_four_denominators_for_question(nest_recs, question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    d_nest_e2_rev = reg.solve_four_denominators_for_question(list(reversed(nest_recs)), question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    r_nest_e2 = reg.route_gate0a_question(d_nest_e2, stratum_name="R2_unexposed")
    d_nest_nomutex = reg.solve_four_denominators_for_question(nest_recs, question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=[])
    nest_a_ver = [dict(nest_recs[0], e1_question_eligibility="VERIFIED"), nest_recs[1], nest_recs[2]]
    nest_infeas = False
    try:
        reg.solve_four_denominators_for_question(nest_a_ver, question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    except reg.Gate0ARegistryError as exc:
        nest_infeas = (exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS")

    scope_recs = [
        {"entry_id": "A", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "UNRESOLVED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
    ]
    d_sc_e1 = reg.solve_four_denominators_for_question(scope_recs, question="E2", scenario_constraints=[{"kind": "shared_decision_group", "scope": "E1", "nodes": ["A", "B"]}])
    d_sc_def = reg.solve_four_denominators_for_question(scope_recs, question="E2", scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["A", "B"]}])
    d_sc_both = reg.solve_four_denominators_for_question(scope_recs, question="E2", scenario_constraints=[{"kind": "shared_decision_group", "scope": "BOTH_SEPARATE", "nodes": ["A", "B"]}])

    unreg_rej = False
    try:
        reg.solve_four_denominators_for_question(scope_recs, question="E1", scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["A", "GHOST_999"]}])
    except reg.Gate0ARegistryError as exc:
        unreg_rej = (exc.code == "ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID")
    # Known protocol-excluded out-of-frame ID is NOT rejected as unregistered (treated cleanly as known ineligible False!)
    d_oof_ok = reg.solve_four_denominators_for_question(scope_recs, question="E1", known_out_of_frame_ids=["OOF_EXCL"], scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["A", "OOF_EXCL"]}])

    # Embedded INDEPENDENT 8x8 bitmask brute-force cross-check across ALL 216 joint `(E1, E2)` cases
    # verifying exact infeasibility, exact `[G_min, G_max]`, AND bit-exact outcome-vector SHA-256 (`Codex #2 §235`)!
    import itertools as _it
    joint_states_per_node = [("VERIFIED", "INELIGIBLE"), ("UNRESOLVED", "UNRESOLVED"), ("UNRESOLVED", "INELIGIBLE")]
    joint_bf_checked = 0
    joint_bf_mismatches = 0
    u25_codes: List[str] = []
    u25_counts_by_code: Dict[str, int] = {"X": 0, "00": 0, "01": 0, "02": 0}
    for elig_3 in _it.product(joint_states_per_node, repeat=3):  # 27
        j_recs = [
            {"entry_id": nm, "e1_question_eligibility": e1s, "e2_question_eligibility": e2s,
             "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
             "control_cluster_id": f"C{nm}", "representative_sort_key": nm}
            for nm, (e1s, e2s) in zip(("A", "B", "C"), elig_3)
        ]
        for st_sub in ([], ["A"], ["A", "B"], ["A", "B", "C"]):  # 4
            st_set_bf = set(st_sub)
            for idx_sc, sc_c in enumerate((nest_c, [{"kind": "shared_decision_group", "scope": "E1", "nodes": ["A", "B"]}])):  # 2 -> 216
                # Independent 8x8 mask brute force on chain A--B--C
                bf_gs: List[int] = []
                for m1 in range(8):
                    for m2 in range(8):
                        if (m2 & ~m1) != 0:
                            continue  # E2 must be subset of E1!
                        ok_elig = True
                        for bit_i, (e1s, e2s) in enumerate(elig_3):
                            b1 = bool((m1 >> bit_i) & 1)
                            b2 = bool((m2 >> bit_i) & 1)
                            if (e1s == "VERIFIED" and not b1) or (e1s == "INELIGIBLE" and b1):
                                ok_elig = False; break
                            if (e2s == "VERIFIED" and not b2) or (e2s == "INELIGIBLE" and b2):
                                ok_elig = False; break
                        if not ok_elig:
                            continue
                        a1, b1_v, c1 = bool(m1 & 1), bool(m1 & 2), bool(m1 & 4)
                        if idx_sc == 0:  # mutex([AB, BC]) on E1
                            if (a1 and b1_v) and (b1_v and c1):
                                continue
                        else:  # shared_decision_group(scope="E1", nodes=["A", "B"])
                            if a1 != b1_v:
                                continue
                        proj2 = [nm for bi, nm in enumerate(("A", "B", "C")) if ((m2 >> bi) & 1) and nm in st_set_bf]
                        p2s = set(proj2)
                        internal_edges = int("A" in p2s and "B" in p2s) + int("B" in p2s and "C" in p2s)
                        bf_gs.append(len(proj2) - internal_edges)
                exp_code = "X" if not bf_gs else f"{min(bf_gs)}{max(bf_gs)}"
                try:
                    out_e2 = reg.solve_four_denominators_for_question(j_recs, question="E2", stratum_entry_ids=st_sub, confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=sc_c)
                    w_min = out_e2["enrolled_min_witness"]; w_max = out_e2["enrolled_max_witness"]
                    assert w_min is not None and w_max is not None
                    assert set(w_min["global_e2_active_nodes"]).issubset(set(w_min["global_e1_active_nodes"]))
                    assert set(w_max["global_e2_active_nodes"]).issubset(set(w_max["global_e1_active_nodes"]))
                    act_code = f"{out_e2['G_min']}{out_e2['G_max']}"
                except reg.Gate0ARegistryError as exc:
                    assert exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS"
                    act_code = "X"
                joint_bf_checked += 1
                if act_code != exp_code:
                    joint_bf_mismatches += 1
                u25_codes.append(act_code)
                u25_counts_by_code[act_code] = u25_counts_by_code.get(act_code, 0) + 1

    u25_vec_sha256 = hashlib.sha256(",".join(u25_codes).encode("ascii")).hexdigest()
    u25_ok = (
        d_nest_e1["G_min"] == 1 and d_nest_e1["G_max"] == 1
        and d_nest_e2["G_min"] == 0 and d_nest_e2["G_max"] == 0
        and d_nest_e2["enrolled_min_witness"]["global_e1_active_nodes"] == ["B", "C"]
        and d_nest_e2["enrolled_min_witness"]["global_e2_active_nodes"] == []
        and d_nest_e2_rev["G_min"] == 0 and d_nest_e2_rev["G_max"] == 0
        and r_nest_e2["routing_decision"] == "EMPTY_REAL_ESTIMAND"
        and d_nest_nomutex["G_min"] == 0 and d_nest_nomutex["G_max"] == 1
        and nest_infeas
        and d_sc_e1["G_min"] == 0 and d_sc_e1["G_max"] == 1
        and d_sc_def["G_min"] == 0 and d_sc_def["G_max"] == 1
        and d_sc_both["G_min"] == 0 and d_sc_both["G_max"] == 0
        and unreg_rej and d_oof_ok["G_min"] == 0 and d_oof_ok["G_max"] == 1
        and joint_bf_checked == 216 and joint_bf_mismatches == 0
        and u25_counts_by_code == {"X": 4, "00": 132, "01": 75, "02": 5}
        and u25_vec_sha256 == "863120a6a7da5618956a39c2d29b091e84a3cb149b6abba8ade8e9d95446ec42"
    )
    tests["u25_joint_nested_e2_subset_e1_scope_unreg_id_and_216_bf"] = {
        "nest_e2_bounds": [d_nest_e2["G_min"], d_nest_e2["G_max"]], "nest_e2_route": r_nest_e2["routing_decision"],
        "scope_e1_vs_both": [[d_sc_e1["G_min"], d_sc_e1["G_max"]], [d_sc_both["G_min"], d_sc_both["G_max"]]],
        "unreg_rej": unreg_rej, "joint_bf_checked": joint_bf_checked, "joint_bf_mismatches": joint_bf_mismatches,
        "u25_216_counts": u25_counts_by_code, "u25_216_vector_sha256": u25_vec_sha256, "pass": u25_ok,
    }

    # u26: Codex #1 §395.4 (`range.py`, `frame.py`) & Codex #2 §233 #1, #3:
    #   - GraphQL 479 != 480 WITHOUT `unique_keys` -> STOP_COVERAGE_INCOMPLETE_FRAME (NEVER ELIGIBLE!);
    #   - GraphQL COMPLETE with 0 != 480 -> STOP_COVERAGE_INCOMPLETE_FRAME;
    #   - Search=0, raw=[] while GraphQL=1 -> STOP_COVERAGE_INCOMPLETE_FRAME (NEVER EMPTY!);
    #   - `route_gate0a_question` rejects/holds hand-crafted `denom_report` missing `global_feasibility_status`
    #     or missing `global_feasible_witness` -> STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY;
    #   - Complete coverage + conservative outer bound -> `coverage_and_feasibility_complete=True`,
    #     `bounds_and_control_exact=False`, `observed_counts_conditional_only=True`!
    comp_gql479 = _full_comp(eids_480)
    comp_gql479["source_accounting"] = {
        "RCSB_SEARCH": {"raw_count": 480, "unique_count": 480},
        "RCSB_GRAPHQL": {"raw_count": 479, "unique_count": 479},
    }
    c_gql479 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480,
        retrieval_completeness=comp_gql479, ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480},
        adjudication_manifest=adj_480, conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    comp_gql0_480 = _full_comp(eids_480)
    comp_gql0_480["source_accounting"] = {"RCSB_GRAPHQL": {"raw_count": 0, "unique_count": 0}}
    c_gql0 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:5],
        retrieval_completeness={**_full_comp(eids_480[:5]), "source_accounting": {"RCSB_GRAPHQL": {"raw_count": 0, "unique_count": 0}}},
        ncbi_parents=syn_nodes, historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok,
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480[:5]},
    )
    c_zero_gql1 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness={
            "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
            "queried_sources": {"RCSB_SEARCH": "COMPLETE", "RCSB_GRAPHQL": "COMPLETE", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
            "source_accounting": {"RCSB_SEARCH": {"raw_count": 0, "unique_count": 0}, "RCSB_GRAPHQL": {"raw_count": 1, "unique_count": 1}},
        },
        ncbi_parents=syn_nodes, historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # Missing OR contradictory feasibility credentials (`Codex #2 §233 #3 & §235`) -> ALL STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY!
    stub_no_status = {"question": "E1", "G_min": 0, "G_max": 0, "G_controlled_min": 0, "G_controlled_max": 0, "all_compatible_scenarios_globally_controllable": True, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA", "controlled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA"}
    stub_no_wit = {**stub_no_status, "G_min": 480, "G_max": 480, "G_controlled_min": 480, "G_controlled_max": 480, "global_feasibility_status": "PROVEN_FEASIBLE", "joint_nested_feasibility_verified": True, "global_feasible_witness": None}
    empty_wit = {"G_realized": 0, "global_e1_active_nodes": [], "global_e2_active_nodes": [], "projected_active_nodes": [], "family_partition": [], "representative_ids": []}
    # Contradiction 1: [480,480] with empty G_realized=0 witness from another empty stratum!
    stub_480_empty_wit = {**stub_no_wit, "global_feasible_witness": empty_wit, "enrolled_min_witness": empty_wit, "enrolled_max_witness": empty_wit, "proven_reachable_G_values": [480]}
    # Contradiction 2: [480,480] with G_realized=480 claimed but empty nodes/partition!
    fake_480_empty_nodes = {**empty_wit, "G_realized": 480}
    stub_480_fake_wit = {**stub_no_wit, "global_feasible_witness": fake_480_empty_nodes, "enrolled_min_witness": fake_480_empty_nodes, "enrolled_max_witness": fake_480_empty_nodes, "proven_reachable_G_values": [480]}
    # Contradiction 3: [0,0] paired with G_realized=1 witness (must NEVER claim EMPTY!)
    one_wit = {"G_realized": 1, "global_e1_active_nodes": ["A"], "global_e2_active_nodes": [], "projected_active_nodes": ["A"], "family_partition": [["A"]], "representative_ids": ["A"]}
    stub_0_wit1 = {**stub_no_status, "global_feasibility_status": "PROVEN_FEASIBLE", "joint_nested_feasibility_verified": True, "global_feasible_witness": one_wit, "enrolled_min_witness": one_wit, "enrolled_max_witness": one_wit, "proven_reachable_G_values": [0]}
    # Contradiction 4: valid witnesses for [480,480] + all_ctrl=True but G_ctrl_min=0 != 480!
    stub_480_bad_ctrl = dict(d_cert, G_controlled_min=0)

    r_stub0 = reg.route_gate0a_question(stub_no_status, stratum_name="R2_unexposed")
    r_stub480 = reg.route_gate0a_question(stub_no_wit, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_contra1 = reg.route_gate0a_question(stub_480_empty_wit, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_contra2 = reg.route_gate0a_question(stub_480_fake_wit, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_contra3 = reg.route_gate0a_question(stub_0_wit1, stratum_name="R2_unexposed")
    r_contra4 = reg.route_gate0a_question(stub_480_bad_ctrl, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_outer_disc = reg.route_gate0a_question(d_big, stratum_name="R2_unexposed")
    all_contras_halted = all(
        rr["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY"
        for rr in (r_stub0, r_stub480, r_contra1, r_contra2, r_contra3, r_contra4)
    )
    u26_ok = (
        c_gql479["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and c_gql0["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and c_zero_gql1["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and all_contras_halted
        and r_outer_disc["coverage_and_feasibility_complete"] is True
        and r_outer_disc["bounds_and_control_exact"] is False
        and r_outer_disc["observed_counts_conditional_only"] is True
    )
    tests["u26_framework_graphql_conservation_and_feasibility_credentials"] = {
        "gql479_route": c_gql479["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"],
        "zero_gql1_route": c_zero_gql1["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "all_6_bad_or_contradictory_credentials_halted": all_contras_halted,
        "outer_cond_only": r_outer_disc["observed_counts_conditional_only"], "pass": u26_ok,
    }


    # u27: Codex #1 §399.2 — ALL 7 control-witness / control-flag summary contradictions + 4 native controls + Priority 1 override!
    recs_480_leg = [
        {"entry_id": f"M{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE",
         "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN",
         "control_cluster_id": f"CM{i:03d}", "representative_sort_key": f"M{i:03d}"}
        for i in range(480)
    ]
    recs_480_ill = [dict(recs_480_leg[0], loc_control_state="VERIFIED_ILLEGAL")] + recs_480_leg[1:]
    recs_480_unk = [dict(recs_480_leg[0], loc_control_state="UNKNOWN")] + recs_480_leg[1:]

    d_480_leg = reg.solve_four_denominators_for_question(recs_480_leg, question="E1")
    d_480_ill = reg.solve_four_denominators_for_question(recs_480_ill, question="E1")
    d_480_unk = reg.solve_four_denominators_for_question(recs_480_unk, question="E1")
    d_empty_nat = reg.solve_four_denominators_for_question([], question="E1")

    ci_r2 = _mk_ci_att(["R2_unexposed"])
    # 4 native controls
    rt_nat_leg = reg.route_gate0a_question(d_480_leg, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    rt_nat_ill = reg.route_gate0a_question(d_480_ill, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    rt_nat_unk = reg.route_gate0a_question(d_480_unk, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    rt_nat_emp = reg.route_gate0a_question(d_empty_nat, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    nat_4_ok = (
        rt_nat_leg["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and rt_nat_ill["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE"
        and rt_nat_unk["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_CONSERVATIVE_HOLD"
        and rt_nat_emp["routing_decision"] == "EMPTY_REAL_ESTIMAND"
    )

    # 7 single-field contradictions from Codex #1 §399.2
    contradictory_7 = [
        {**d_480_leg, "proven_uncontrollable_witness": d_480_ill["proven_uncontrollable_witness"]},
        {**d_480_leg, "unknown_control_witness": d_480_unk["unknown_control_witness"]},
        {**d_480_leg, "any_scenario_has_unknown_control_status": True},
        {**d_480_leg, "any_scenario_has_verified_illegal_control": True},
        {**d_480_leg, "exact_ctrl_enumeration_completed": False},
        {**d_empty_nat, "proven_uncontrollable_witness": d_480_ill["proven_uncontrollable_witness"]},
        {**d_480_unk, "proven_uncontrollable_witness": d_480_ill["proven_uncontrollable_witness"]},
    ]
    all_7_halted_p15 = True
    all_7_frame_p1_first = True
    for bad_d in contradictory_7:
        rr = reg.route_gate0a_question(bad_d, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
        if rr["routing_decision"] != "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY" or rr["power_audit"] is not None:
            all_7_halted_p15 = False
        rr_f = reg.route_gate0a_question(bad_d, stratum_name="R2_unexposed", frame_retrieval_complete=False, conditional_independence_attestation=ci_r2)
        if rr_f["routing_decision"] != "STOP_COVERAGE_INCOMPLETE_FRAME":
            all_7_frame_p1_first = False

    # Also confirm native legitimate simultaneous unknown + proven_uncontrollable (`u10`'s `d_both_ctrl`) still passes credentials cleanly!
    rt_both_nat = reg.route_gate0a_question(d_both_ctrl, stratum_name="R2_unexposed")
    u27_ok = nat_4_ok and all_7_halted_p15 and all_7_frame_p1_first and rt_both_nat["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6"
    tests["u27_codex1_399_control_witness_and_flag_self_consistency"] = {
        "nat_4_ok": nat_4_ok, "all_7_halted_p15_no_power": all_7_halted_p15,
        "all_7_frame_p1_first": all_7_frame_p1_first, "both_nat_route": rt_both_nat["routing_decision"], "pass": u27_ok,
    }

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {
        "schema": "phase7_card8_gate0a_offline_ut_v7",
        "mode": "offline_ut",
        "annex_sha256": _stdlib_sha256_file(annex_md),
        "n_tests": len(tests),
        "all_pass": all_pass,
        "tests": tests,
        "synthetic_census_digest_sha256": hashlib.sha256(_stdlib_canonical_bytes(syn_census)).hexdigest(),
    }
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det_payload)).hexdigest(),
        "operational_metadata": {
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "controller_env": ctrl_env,
            "seccomp": seccomp_info,
            "u19_full_root_0444_checked": u19_full_root_0444_checked,
        },
    }
    _write_immutable_excl_json(out_json, out_obj)
    print(f"CARD8_GATE0A_V7_OFFLINE_UT_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Controller v7 for Phase 7 Card #8 Stage III Gate 0A")
    ap.add_argument("--mode", choices=["offline_ut", "live_metadata_only"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=None)
    ap.add_argument("--manifest-json", default=None)
    args = ap.parse_args()

    ctrl_env = _stdlib_verify_bootstrap_env(args.mode)
    out_path = Path(args.out_json).resolve()
    raw_annex_path = Path(args.annex_md) if args.annex_md is not None else (
        OFFICIAL_ANNEX_PATH if args.mode == "live_metadata_only" else DEV_ANNEX_DEFAULT_PATH
    )

    if args.mode == "offline_ut":
        seccomp_info = _stdlib_install_seccomp_deny()
        return run_offline_ut_suite(out_path, raw_annex_path.resolve(), ctrl_env, seccomp_info)

    if ctrl_env["role"] != "root_controller":
        raise RuntimeError("ERR_LIVE_GATE0A_REQUIRES_ROOT_CONTROLLER")
    raise RuntimeError("ERR_LIVE_GATE0A_RC7_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION")


if __name__ == "__main__":
    raise SystemExit(main())

