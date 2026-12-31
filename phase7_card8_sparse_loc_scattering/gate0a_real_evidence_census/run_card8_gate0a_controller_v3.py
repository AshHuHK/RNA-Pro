#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC3 / v3`) Trusted Outer Controller & 20-Test
Offline Synthetic-Fixture Adversarial Self-Test Suite (`run_card8_gate0a_controller_v3.py`).

Closes 100% of Codex #1 (§391.3–391.6) & Codex #2 (§229 #1–#5):
  - Pure-stdlib bootstrap + irreversible kernel `seccomp-BPF EPERM` in `--mode offline_ut`;
  - `--mode live_metadata_only` fails closed BEFORE lock creation in `RC3`
    (`ERR_LIVE_GATE0A_RC3_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION`);
  - Hardened once-only ledger verifying real `local_assets_manifest` & `historical_80_manifest`
    files on disk BEFORE `START_LOCK`, plus full receipt content verification (`run_id`,
    `manifest_sha256`, 5-source & local-step completeness ledger, entry conservation, exact
    recomputed `det_payload_sha256`) BEFORE `COMPLETED_ONCE_VERIFIED`!
  - 20 comprehensive offline tests (`u1..u20`) covering EVERY Codex #1 `§391` & Codex #2 `§229`
    counterexample + positive path with 3x cold-start cross-UID bit-exactness!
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
DEV_ANNEX_DEFAULT_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC3.md").resolve()

LIVE_START_LOCK_NAME = "LIVE_GATE0A_START_LOCK.json"
LIVE_TERMINAL_STATE_NAME = "LIVE_GATE0A_TERMINAL_STATE.json"
LIVE_FAILURE_RECEIPT_NAME = "LIVE_GATE0A_FAILURE_RECEIPT.json"

LIVE_MANIFEST_SCHEMA = "phase7_card8_gate0a_live_manifest_v3"
LIVE_RECEIPT_SCHEMA = "phase7_card8_gate0a_live_receipt_v3"
REQUIRED_BOUND_FILE_KEYS: Tuple[str, ...] = ("prelock", "stage2_report", "annex", "power", "registry", "census", "controller")


# ============================================================================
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
    Verifies ALL files & referenced manifests (`local_assets_manifest_path`, `historical_80_manifest_path`,
    optional `adjudication_manifest_path`) ON DISK before acquiring exclusive `START_LOCK`!
    """
    bound_paths = expected_bound_paths or {
        "prelock": PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md",
        "stage2_report": PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md",
        "annex": THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md",
        "power": THIS_DIR / "card8_gate0a_power_v3.py",
        "registry": THIS_DIR / "card8_gate0a_registry_v3.py",
        "census": THIS_DIR / "card8_gate0a_census_v3.py",
        "controller": Path(__file__),
    }

    _check_raw_not_symlink(annex_path)
    _check_raw_not_symlink(manifest_path)
    for bp in bound_paths.values():
        _check_raw_not_symlink(bp)

    if annex_path.resolve() != bound_paths["annex"].resolve():
        raise RuntimeError(f"ERR_LIVE_ANNEX_PATH_MISMATCH:actual={annex_path.resolve()},expected={bound_paths['annex'].resolve()}")

    start_lock_path = (lock_dir / LIVE_START_LOCK_NAME).resolve()
    terminal_state_path = (lock_dir / LIVE_TERMINAL_STATE_NAME).resolve()
    failure_receipt_path = (lock_dir / LIVE_FAILURE_RECEIPT_NAME).resolve()
    res_out = out_path.resolve()
    res_man = manifest_path.resolve()

    all_distinct = [res_out, start_lock_path, terminal_state_path, failure_receipt_path, res_man]
    if len(set(all_distinct)) != len(all_distinct):
        raise RuntimeError(f"ERR_LIVE_RESERVED_PATHS_COLLIDE:{[str(p) for p in all_distinct]}")

    if start_lock_path.exists():
        if not terminal_state_path.exists():
            raise RuntimeError(f"ERR_LIVE_CONSUMED_UNTERMINATED_MANUAL_REVIEW_REQUIRED:{start_lock_path}")
        raise RuntimeError(f"ERR_LIVE_ALREADY_CONSUMED:{start_lock_path}")
    for tgt in (res_out, terminal_state_path, failure_receipt_path):
        if tgt.exists():
            raise RuntimeError(f"ERR_LIVE_TARGET_ALREADY_EXISTS:{tgt}")

    res_out.parent.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(str(res_out.parent), os.W_OK) or not os.access(str(lock_dir), os.W_OK):
        raise RuntimeError(f"ERR_LIVE_TARGET_PARENT_NOT_WRITABLE:{res_out.parent},{lock_dir}")

    man_info = _check_frozen_0444_root(manifest_path) if require_root_0444_check else {"path": str(res_man), "sha256": _stdlib_sha256_file(res_man)}
    man_obj = _stdlib_load_json_strict_no_dup(res_man.read_bytes())
    if not isinstance(man_obj, dict) or man_obj.get("schema") != LIVE_MANIFEST_SCHEMA:
        raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_SCHEMA:{man_obj.get('schema') if isinstance(man_obj, dict) else None}")
    if "manifest_sha256" in man_obj:
        raise RuntimeError("ERR_LIVE_MANIFEST_SELF_REFERENCE_FORBIDDEN")

    for req_field in (
        "run_id", "snapshot_date_iso", "authorized_capture_date_iso", "approval_ref", "budgets",
        "local_assets_manifest_path", "local_assets_manifest_sha256",
        "historical_80_manifest_path", "historical_80_manifest_sha256",
    ):
        if not man_obj.get(req_field):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_MISSING_FIELD:{req_field}")

    # Validate budgets types & positive bounds
    buds = man_obj["budgets"]
    if not isinstance(buds, dict):
        raise RuntimeError("ERR_LIVE_MANIFEST_BUDGETS_NOT_DICT")
    for bk_b in ("max_total_requests", "max_wall_s"):
        bv = buds.get(bk_b)
        if not isinstance(bv, (int, float)) or isinstance(bv, bool) or bv <= 0:
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_BUDGET:{bk_b}={bv!r}")

    # Verify referenced external manifest files ON DISK BEFORE acquiring START_LOCK (`Codex #1 §391.6`)!
    ref_manifests: Dict[str, Any] = {}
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
        # Also verify strict no-dup JSON parse of referenced manifest!
        _stdlib_load_json_strict_no_dup(rp.read_bytes())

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
        "bound_records": bound_records,
    }


def _verify_live_receipt_before_terminal_pass(out_path: Path, *, expected_run_id: str, expected_manifest_sha: str) -> Tuple[str, str]:
    """
    Full content & consistency audit before writing `COMPLETED_ONCE_VERIFIED` (`Codex #1 §391.6`):
      - Checks existence, `0o444`, strict no-dup JSON, schema `LIVE_RECEIPT_SCHEMA`,
        exact recomputed `det_payload_sha256`, matching `run_id` & `manifest_sha256`,
        full 5-source completeness ledger (`RCSB_SEARCH`, `RCSB_GRAPHQL`, `SASBDB`, `BMRB`, `EuropePMC`),
        and entry conservation (`n_in_frame + n_out_of_frame == n_total_entries_input`)!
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
    if det.get("run_id") != expected_run_id or det.get("manifest_sha256") != expected_manifest_sha:
        raise RuntimeError("ERR_LIVE_RECEIPT_RUN_ID_OR_MANIFEST_MISMATCH")
    rcl = det.get("retrieval_completeness_ledger")
    if not isinstance(rcl, dict) or not isinstance(rcl.get("queried_sources"), dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_COMPLETENESS_LEDGER")
    for req_src in ("RCSB_SEARCH", "RCSB_GRAPHQL", "SASBDB", "BMRB", "EuropePMC"):
        if req_src not in rcl["queried_sources"]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_SOURCE_IN_LEDGER:{req_src}")
    reg = det.get("cartesian_registry")
    if not isinstance(reg, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_REGISTRY")
    if reg.get("n_in_frame_entries", -1) + reg.get("n_out_of_frame_excluded", -1) != reg.get("n_total_entries_input", -2):
        raise RuntimeError("ERR_LIVE_RECEIPT_ENTRY_CONSERVATION_FAILED")
    return hashlib.sha256(raw).hexdigest(), recomputed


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
                "schema": "phase7_card8_gate0a_controller_failure_receipt_v3",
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
        rec_file_sha, rec_det_sha = _verify_live_receipt_before_terminal_pass(
            out_path, expected_run_id=lc_state["run_id"], expected_manifest_sha=lc_state["manifest_info"]["sha256"],
        )
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": "COMPLETED_ONCE_VERIFIED",
                "run_id": lc_state["run_id"],
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_code": 0,
                "start_lock_sha256": lc_state["start_lock_sha256"],
                "manifest_sha256": lc_state["manifest_info"]["sha256"],
                "receipt_path": str(out_path),
                "receipt_file_sha256": rec_file_sha,
                "receipt_det_payload_sha256": rec_det_sha,
            },
        )
        return 0
    except BaseException as exc:
        return _record_failure(type(exc).__name__, str(exc), 2, traceback.format_exc())


# ============================================================================
# 20 Comprehensive Pure-Synthetic Offline Unit & Adversarial Tests (`u1..u20`)
# ============================================================================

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
    return {"justified": True, "evidence_ref": "SYNTH_CI_AUDIT_REF_V3", "applicable_strata": strata}


def _full_comp(eids: List[str]) -> Dict[str, Any]:
    return {
        "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
        "queried_sources": {"RCSB_SEARCH": "COMPLETE_HITS", "RCSB_GRAPHQL": "COMPLETE", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
        "per_entry_modality_complete": {e: {"localization_complete": True, "scattering_complete": True} for e in eids},
    }


def run_offline_ut_suite(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import card8_gate0a_power_v3 as pw
    import card8_gate0a_registry_v3 as reg
    import card8_gate0a_census_v3 as cen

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
        s_entity_edges=[], p_entity_edges=[],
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
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        rna_rfam_status_by_entry=rfam_st_fail2, adjudication_manifest=adj_480,
        conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    # Missing historical entity list (empty `[]` for H000) -> R2 exposure_unknown -> STOP_COVERAGE_INCOMPLETE_FRAME!
    ent_map_bad_h = dict(ent_map_ok); ent_map_bad_h["H000"] = []
    c_ora_badh = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_bad_h, s_entity_edges=[], p_entity_edges=[],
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
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]}, s_entity_edges=[], p_entity_edges=[],
    )
    # BMRB FAILED despite claimed global_loc_sources_complete=True -> derived aux_e1_complete=False!
    comp_bmrb_fail = _full_comp(["XR1"]); comp_bmrb_fail["queried_sources"]["BMRB"] = "FAILED"
    c_bf = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_bmrb_fail, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]}, s_entity_edges=[], p_entity_edges=[],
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
        historical_entry_ids=["H1"], s_entity_edges=[("pH", "p1"), ("pB", "p4")], p_entity_edges=[("p1", "p2"), ("p2", "p3")],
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
        s_entity_edges=[("HIST1_1", "8SY2_1")], p_entity_edges=[],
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

    # u19: Hardened Once-Only Ledger with on-disk external manifests & full 5-source + entry-conservation receipt verification!
    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_g0a_lc3_"))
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
            ("power", "card8_gate0a_power_v3.py"),
            ("registry", "card8_gate0a_registry_v3.py"),
            ("census", "card8_gate0a_census_v3.py"),
            ("controller", "run_card8_gate0a_controller_v3.py"),
        ):
            fp = bdir / fn
            fp.write_text(f"MOCK_G0A_V3_{bk}\n", encoding="utf-8")
            if is_root:
                os.chown(fp, 0, 0); os.chmod(fp, 0o444)
            fake_bound[bk] = fp; f_shas[bk] = _stdlib_sha256_file(fp)
        la_f = tmp_dir / "local_assets.json"; la_f.write_bytes(_stdlib_canonical_bytes({"schema": cen.LOCAL_ASSETS_MANIFEST_SCHEMA}))
        h80_f = tmp_dir / "h80.json"; h80_f.write_bytes(_stdlib_canonical_bytes({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA}))
        if is_root:
            for rf in (la_f, h80_f):
                os.chown(rf, 0, 0); os.chmod(rf, 0o444)
        man_body = {
            "schema": LIVE_MANIFEST_SCHEMA, "run_id": "RUN_SYNTH_001",
            "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
            "approval_ref": "SYNTH_APPROVAL_ONLY", "budgets": {"max_total_requests": 100, "max_wall_s": 60},
            "local_assets_manifest_path": str(la_f), "local_assets_manifest_sha256": _stdlib_sha256_file(la_f),
            "historical_80_manifest_path": str(h80_f), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_f),
            "files_sha256": f_shas,
        }
        man_f = tmp_dir / "man.json"; man_f.write_bytes(_stdlib_canonical_bytes(man_body))
        if is_root:
            os.chown(man_f, 0, 0); os.chmod(man_f, 0o444)

        def _pre_err(needle: str, **kw: Any) -> bool:
            try:
                verify_live_preconditions_and_acquire_lock(**kw)
                return False
            except Exception as exc:
                return needle in str(exc)

        # Missing referenced manifest rejected BEFORE START_LOCK!
        man_miss_ref = tmp_dir / "man_miss.json"
        man_miss_ref.write_bytes(_stdlib_canonical_bytes(dict(man_body, local_assets_manifest_path=str(tmp_dir / "missing.json"))))
        if is_root:
            os.chown(man_miss_ref, 0, 0); os.chmod(man_miss_ref, 0o444)
        ld0 = tmp_dir / "l0"; ld0.mkdir()
        miss_ref_caught = _pre_err("MISSING", lock_dir=ld0, out_path=ld0 / "o.json", annex_path=fake_bound["annex"], manifest_path=man_miss_ref, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        zero_cons = not (ld0 / LIVE_START_LOCK_NAME).exists()

        # Full valid receipt -> COMPLETED_ONCE_VERIFIED; receipt missing 5-source ledger -> FAILED_HALTED!
        ld1 = tmp_dir / "l1"; ld1.mkdir()
        lc1 = verify_live_preconditions_and_acquire_lock(lock_dir=ld1, out_path=ld1 / "ok.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        def _ok_run(out_path: Path, lc_state: Dict[str, Any]) -> int:
            det = {
                "schema": LIVE_RECEIPT_SCHEMA, "run_id": lc_state["run_id"], "manifest_sha256": lc_state["manifest_info"]["sha256"],
                "retrieval_completeness_ledger": syn_census["retrieval_completeness_ledger"],
                "cartesian_registry": {"n_in_frame_entries": 3, "n_out_of_frame_excluded": 0, "n_total_entries_input": 3},
            }
            _write_immutable_excl_json(out_path, {"deterministic_payload": det, "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()})
            return 0
        rc1 = _execute_live_with_terminal_ledger(out_path=ld1 / "ok.json", ctrl_env=ctrl_env, lc_state=lc1, run_fn=_ok_run)
        t1 = json.loads(lc1["terminal_state_path"].read_text(encoding="utf-8"))

        ld2 = tmp_dir / "l2"; ld2.mkdir()
        lc2 = verify_live_preconditions_and_acquire_lock(lock_dir=ld2, out_path=ld2 / "bad_rec.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        def _bad_rec(out_path: Path, lc_state: Dict[str, Any]) -> int:
            det = {"schema": LIVE_RECEIPT_SCHEMA, "run_id": lc_state["run_id"], "manifest_sha256": lc_state["manifest_info"]["sha256"], "retrieval_completeness_ledger": {"queried_sources": {"RCSB_SEARCH": "COMPLETE"}}}
            _write_immutable_excl_json(out_path, {"deterministic_payload": det, "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()})
            return 0
        rc2 = _execute_live_with_terminal_ledger(out_path=ld2 / "bad_rec.json", ctrl_env=ctrl_env, lc_state=lc2, run_fn=_bad_rec)
        t2 = json.loads(lc2["terminal_state_path"].read_text(encoding="utf-8"))

        u19_ok = miss_ref_caught and zero_cons and rc1 == 0 and t1["state"] == "COMPLETED_ONCE_VERIFIED" and rc2 == 2 and t2["state"] == "FAILED_HALTED"
        tests["u19_once_only_ledger_disk_manifests_and_full_receipt_audit"] = {
            "miss_ref_caught": miss_ref_caught, "ok_state": t1["state"], "bad_rec_state": t2["state"], "pass": u19_ok,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # u20: Complete worklist truncation summary accounting + Stage I/II frozen SHA bindings
    pre_sha = _stdlib_sha256_file(PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md")
    s2_sha = _stdlib_sha256_file(PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md")
    c_wl_cap = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
        retrieval_completeness=_full_comp(["XR1", "NM1"]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
        s_entity_edges=[], p_entity_edges=[], rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        max_worklist_items=1,
    )
    wl_s = c_wl_cap["bounded_unresolved_adjudication_worklist"]
    u20_ok = (
        pre_sha == cen.PRELOCK_V1_0_SHA256 and s2_sha == cen.STAGE2_REPORT_V1_0_SHA256
        and wl_s["truncated"] is True and wl_s["unemitted_item_count"] == (wl_s["total_items"] - 1) and len(wl_s["counts_by_kind"]) >= 2
    )
    tests["u20_worklist_truncation_summary_and_stage12_sha_binding"] = {
        "wl_total": wl_s["total_items"], "wl_unemitted": wl_s["unemitted_item_count"], "pass": u20_ok,
    }

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {
        "schema": "phase7_card8_gate0a_offline_ut_v3",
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
    print(f"CARD8_GATE0A_V3_OFFLINE_UT_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Controller v3 for Phase 7 Card #8 Stage III Gate 0A")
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
    raise RuntimeError("ERR_LIVE_GATE0A_RC3_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION")


if __name__ == "__main__":
    raise SystemExit(main())
