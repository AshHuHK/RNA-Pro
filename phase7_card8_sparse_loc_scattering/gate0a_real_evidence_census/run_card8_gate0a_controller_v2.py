#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC2 / v2`) Trusted Outer Controller & 20-Test
Offline Synthetic-Fixture Adversarial Self-Test Suite (`run_card8_gate0a_controller_v2.py`).

STRICT STAGE-GATE & PURE-STDLIB BOOTSTRAP:
  1. Pure-stdlib verification BEFORE importing ANY project module:
       - Exact pinned interpreter (`PROTENIX_PY`), `-I -B`, `CUDA_VISIBLE_DEVICES=""`,
         single-thread env (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), `HF_HUB_OFFLINE=1`;
       - In `--mode offline_ut`: installs irreversible kernel `seccomp-BPF` network deny
         (`socket, connect, sendto, sendmsg, sendmmsg, io_uring_setup -> EPERM`) BEFORE
         importing project code — proving 100% zero network, zero real PDBs, zero GPU!
  2. Complete pre-consumption once-only ledger governance (`Codex #1 §389.5`):
       - Verifies ALL preconditions (raw pre-resolve symlinks, exact frozen annex path, 7 bound
         files `0o444 0:0`, `snapshot_date_iso` & `authorized_capture_date_iso`, `run_dir`,
         `local_assets_manifest_sha256`, `historical_80_manifest_sha256`, optional
         `adjudication_manifest_sha256`, `budgets`, external `approval_ref`, zero self-reference,
         no existing `START_LOCK` or consumed-unterminated state) STRICTLY BEFORE acquiring
         exclusive `0o444` `LIVE_GATE0A_START_LOCK.json`!
       - NEVER marks `COMPLETED_ONCE_VERIFIED` on `rc == 0` alone: validates receipt existence,
         `0o444`, strict no-dup JSON, schema `phase7_card8_gate0a_live_receipt_v2`, exact
         recomputed `det_payload_sha256`, and internal completeness before closing!
       - In `RC2`, `--mode live_metadata_only` fails closed BEFORE touching any lock file
         (`ERR_LIVE_GATE0A_RC2_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION`).
  3. 20 comprehensive offline tests (`u1..u20`) covering EVERY Codex #1 (`§389`) & Codex #2
     (`§227`) counterexample + positive path with 100% bit-exact cross-UID (`2x nobody + 1x root`)
     reproducibility!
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
DEV_ANNEX_DEFAULT_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC2.md").resolve()

LIVE_START_LOCK_NAME = "LIVE_GATE0A_START_LOCK.json"
LIVE_TERMINAL_STATE_NAME = "LIVE_GATE0A_TERMINAL_STATE.json"
LIVE_FAILURE_RECEIPT_NAME = "LIVE_GATE0A_FAILURE_RECEIPT.json"

LIVE_MANIFEST_SCHEMA = "phase7_card8_gate0a_live_manifest_v2"
LIVE_RECEIPT_SCHEMA = "phase7_card8_gate0a_live_receipt_v2"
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
# Immutable File Writer & Hardened Once-Only Live Ledger (`Codex #1 §389.5`)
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
    ALL prechecks execute STRICTLY BEFORE creating `LIVE_GATE0A_START_LOCK.json` (zero consumption
    on any precheck failure!). Also detects consumed-unterminated state (`START_LOCK` without
    `TERMINAL_STATE`) and refuses automatic rerun!
    """
    bound_paths = expected_bound_paths or {
        "prelock": PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md",
        "stage2_report": PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md",
        "annex": THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md",
        "power": THIS_DIR / "card8_gate0a_power_v2.py",
        "registry": THIS_DIR / "card8_gate0a_registry_v2.py",
        "census": THIS_DIR / "card8_gate0a_census_v2.py",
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

    # Explicitly distinguish consumed-unterminated from cleanly terminated rerun!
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

    if require_root_0444_check:
        man_info = _check_frozen_0444_root(manifest_path)
    else:
        man_info = {"path": str(res_man), "sha256": _stdlib_sha256_file(res_man)}
    man_obj = _stdlib_load_json_strict_no_dup(res_man.read_bytes())
    if not isinstance(man_obj, dict) or man_obj.get("schema") != LIVE_MANIFEST_SCHEMA:
        raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_SCHEMA:{man_obj.get('schema') if isinstance(man_obj, dict) else None}")
    if "manifest_sha256" in man_obj:
        raise RuntimeError("ERR_LIVE_MANIFEST_SELF_REFERENCE_FORBIDDEN")

    # Verify required full live scope, budgets, approval ref, and bound files!
    for req_field in ("snapshot_date_iso", "authorized_capture_date_iso", "approval_ref", "budgets", "local_assets_manifest_sha256", "historical_80_manifest_sha256"):
        if not man_obj.get(req_field):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_MISSING_FIELD:{req_field}")
    if not _is_sha256_hex(man_obj["local_assets_manifest_sha256"]) or not _is_sha256_hex(man_obj["historical_80_manifest_sha256"]):
        raise RuntimeError("ERR_LIVE_MANIFEST_BAD_ASSET_OR_H80_SHA")
    adj_sha = man_obj.get("adjudication_manifest_sha256")
    if adj_sha is not None and not _is_sha256_hex(adj_sha):
        raise RuntimeError("ERR_LIVE_MANIFEST_BAD_ADJUDICATION_SHA")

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
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "out_json": str(res_out),
            "snapshot_date_iso": man_obj["snapshot_date_iso"],
            "authorized_capture_date_iso": man_obj["authorized_capture_date_iso"],
            "approval_ref": man_obj["approval_ref"],
            "budgets": man_obj["budgets"],
            "manifest_info": man_info,
            "bound_files": bound_records,
            "controller_env": ctrl_env,
        },
    )
    return {
        "start_lock_path": start_lock_path,
        "start_lock_sha256": start_lock_sha,
        "terminal_state_path": terminal_state_path,
        "failure_receipt_path": failure_receipt_path,
        "manifest_info": man_info,
        "bound_records": bound_records,
    }


def _verify_live_receipt_before_terminal_pass(out_path: Path) -> Tuple[str, str]:
    """
    NEVER trust `rc == 0` alone (`Codex #1 §389.5`): verify actual receipt exists, is `0o444`,
    strict no-dup JSON, matches `LIVE_RECEIPT_SCHEMA`, and recomputed `det_payload_sha256` matches!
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
    if not isinstance(det.get("retrieval_completeness_ledger"), dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_COMPLETENESS_LEDGER")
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
                "schema": "phase7_card8_gate0a_controller_failure_receipt_v2",
                "receipt_kind": "CONTROLLER_FAILURE_RECEIPT",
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
        rec_file_sha, rec_det_sha = _verify_live_receipt_before_terminal_pass(out_path)
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": "COMPLETED_ONCE_VERIFIED",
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

def _make_verified_adj_rec(
    entry_id: str,
    modality: str,
    key: str,
    *,
    construct_ref: str = "BA1_CONSTRUCT_A",
    state_ref: str = "BUFFER_PH7_4",
    e2_compat: Optional[bool] = True,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "entry_id": entry_id,
        "modality": modality,
        "record_id": f"ADJ_{key}",
        "stable_record_key": key,
        "source_db": "CURATED_LITERATURE",
        "source_timestamp": "2026-01-15T00:00:00Z",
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
        rec["e2_same_object_state_compatible"] = e2_compat
    return rec


def run_offline_ut_suite(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import card8_gate0a_power_v2 as pw
    import card8_gate0a_registry_v2 as reg
    import card8_gate0a_census_v2 as cen

    pw.clear_power_caches()
    tests: Dict[str, Any] = {}

    # u1: Kernel seccomp-BPF blocks AF_INET & AF_INET6 with EPERM
    tests["u1_seccomp_blocks_network_eperm"] = {
        "installed": seccomp_info["installed"], "probes": seccomp_info["probes"],
        "pass": bool(seccomp_info["installed"] and all(v["blocked_eperm"] for v in seccomp_info["probes"].values())),
    }

    # u2: Exact reproduction of ALL Pre-Lock v1.0 §5.3 power table values
    p12_50 = pw.frac_to_pct_str(pw.exact_power_at_q(12, Fraction(1, 2)), 3)
    p12_50_2t = pw.frac_to_pct_str(pw.exact_power_at_q(12, Fraction(1, 2), two_tailed=True), 3)
    p182_50 = pw.frac_to_pct_str(pw.exact_power_at_q(182, Fraction(1, 2)), 3)
    p182_100 = pw.frac_to_pct_str(pw.exact_power_at_q(182, Fraction(1, 1)), 3)
    p183_50_10 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2)), 10)
    p183_50_2t_10 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2), two_tailed=True), 10)
    p183_100 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 1)), 3)
    p183_k10 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2), k=10), 5)
    p183_k9 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2), k=9), 5)
    c182 = pw.certify_continuous_power_on_interval(182, k=0)
    c183 = pw.certify_continuous_power_on_interval(183, k=0)
    u2_ok = (
        p12_50 == "3.845%" and p12_50_2t == "3.910%"
        and p182_50 == "79.760%" and p182_100 == "51.047%"
        and p183_50_10 == "80.0025197645%" and p183_50_2t_10 == "80.0025514782%"
        and p183_100 == "48.510%"
        and pw.ceil_missing_stress_k(183) == 10
        and p183_k10 == "31.98123%" and p183_k9 == "36.96381%"
        and (c182["passes_continuous_interval"] is False) and c182["proof_status"] == "PROVEN_FAIL_EXACT_WITNESS"
        and (c183["passes_continuous_interval"] is True) and c183["exact_lower_bound_pct"] == "80.0025197645%"
    )
    tests["u2_exact_prelock_5_3_power_and_bernstein_reproduction"] = {
        "G183_50_10dp": p183_50_10, "G183_k10": p183_k10, "G183_k9": p183_k9,
        "c183_lb": c183["exact_lower_bound_pct"], "pass": u2_ok,
    }

    # u3: Exact 5% stress G=479/480/481 + cache + budget/subdivision cap -> UNPROVEN + bool-as-int rejected
    c479 = pw.certify_continuous_power_on_interval(479, k=24)
    c480 = pw.certify_continuous_power_on_interval(480, k=24)
    c480_comp = pw.certify_continuous_power_on_interval(480, k=0)
    c481 = pw.certify_continuous_power_on_interval(481, k=25)
    # Test range budget cap -> evaluation_complete=False, any_G_in_range_unproven=True (NOT proven fail!)
    rng_cap = pw.evaluate_G_range_confirmatory_power(10, 50, max_range_G_count=5)
    bool_rejected = False
    try:
        pw.exact_power_at_q(True, Fraction(1, 2))  # type: ignore[arg-type]
    except ValueError:
        bool_rejected = True
    u3_ok = (
        c479["passes_continuous_interval"] is False and c479["endpoint_q_hi_pct"] == "79.8631963116%"
        and c480["passes_continuous_interval"] is True and c480["exact_lower_bound_pct"] == "80.0671442563%"
        and c480_comp["passes_continuous_interval"] is True and c480_comp["exact_lower_bound_pct"] == "99.6466672926%"
        and c481["passes_continuous_interval"] is False and c481["endpoint_q_hi_pct"] == "77.9925936239%"
        and (not rng_cap["evaluation_complete"]) and rng_cap["any_G_in_range_unproven"] and (not rng_cap["any_G_in_range_proven_fail_both"])
        and bool_rejected
    )
    tests["u3_5pct_stress_479_480_481_budget_unproven_and_bool_guard"] = {
        "G479_q50": c479["endpoint_q_hi_pct"], "G480_lb": c480["exact_lower_bound_pct"],
        "G480_comp_lb": c480_comp["exact_lower_bound_pct"], "G481_q50": c481["endpoint_q_hi_pct"],
        "budget_cap_unproven": (not rng_cap["evaluation_complete"]), "bool_rejected": bool_rejected, "pass": u3_ok,
    }

    # u4: Full 16-cell 4x4 Cartesian matrix fill (1 per cell -> E1=4, E2=1, E1-only=3)
    def _mk_mod_recs(eid: str, mod: str, kind: str) -> List[Dict[str, Any]]:
        if kind == "absent":
            return []
        if kind == "verified":
            return [_make_verified_adj_rec(eid, mod, f"KEY_{eid}_{mod}")]
        if kind == "unresolved":
            return [{"record_id": f"U_{eid}_{mod}", "stable_record_key": f"KEY_{eid}_{mod}", "source_db": "EPMC", "source_timestamp": "2026-01-01T00:00:00Z", "evidence_origin": "epmc", "adjudication_mode": "automated_metadata_only", "forward_circular": None, "reverse_circular": None, "same_construct_verified": None, "same_state_verified": None, "correspondence_verified": None, "auditable_continuous_q_block": None}]
        return [{"record_id": f"I_{eid}_{mod}", "stable_record_key": f"KEY_{eid}_{mod}", "source_db": "CURATED", "source_timestamp": "2026-01-01T00:00:00Z", "evidence_origin": "curated", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True, "reverse_circular": False, "same_construct_verified": True, "same_state_verified": True, "correspondence_verified": True, "auditable_continuous_q_block": False}]

    kinds = ("verified", "unresolved", "confirmed_ineligible", "absent")
    syn_16: List[Dict[str, Any]] = []
    idx16 = 0
    for lk in kinds:
        for sk in kinds:
            idx16 += 1
            eid = f"C{idx16:02d}"
            syn_16.append({
                "entry_id": eid, "in_frame": True, "method": "X-ray",
                "loc_retrieval_complete": True, "scat_retrieval_complete": True,
                "control_cluster_id": f"CL_{eid}", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
                "localization_records": _mk_mod_recs(eid, "localization", lk),
                "scattering_records": _mk_mod_recs(eid, "scattering", sk),
            })
    cart16 = reg.build_cartesian_registry(syn_16)
    all_ones = all(cart16["cartesian_4x4_counts"][ls][ss] == 1 for ls in reg.LOC_STATUSES for ss in reg.SCAT_STATUSES)
    ns16 = cart16["nested_verified_summary"]
    u4_ok = all_ones and ns16["E1_verified_entries"] == 4 and ns16["E2_verified_entries_subset_of_E1"] == 1 and ns16["E1_only_verified_entries"] == 3
    tests["u4_cartesian_4x4_full_16_cell_fill_and_nesting"] = {"all_16_cells_eq_1": all_ones, "nested": ns16, "pass": u4_ok}

    # u5: Hard Track 2B bar & single-chain auto-pair bar
    t2b_caught = sc_caught = False
    try:
        reg.adjudicate_single_evidence_record({"record_id": "T2B_1", "evidence_origin": "track_2b"}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        t2b_caught = (exc.code == "ERR_TRACK_2B_FORBIDDEN_IN_GATE0A")
    try:
        reg.adjudicate_single_evidence_record({"record_id": "SC_1", "evidence_origin": "eclip", "is_separate_single_chain_marks_only": True, "claimed_pairwise_distance": True}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        sc_caught = (exc.code == "ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN")
    tests["u5_track2b_and_single_chain_autopair_hard_rejected"] = {"pass": t2b_caught and sc_caught}

    # u6: Codex #1 §389.3.1 & #2 #4 counterexamples:
    #   (a) A, B, C share protein_S_component; B ineligible (or E1-only -> E2 ineligible); + 478 independent verified -> MUST be 479 (STOP), NEVER 480 (ELIGIBLE)!
    #   (b) Mixed-feature non-closure: X--Y via F1, Y--Z via F2, Y inactive -> X & Z MUST split into 2 families!
    u6_recs = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CL_A", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "INELIGIBLE", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CL_B", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CL_C", "representative_sort_key": "C"},
    ]
    shared_grp = [{"group_id": "SCC_ABC", "feature_kind": "protein_S_component", "members": ["A", "B", "C"]}]
    d_abc = reg.solve_four_denominators_for_question(u6_recs, question="E1", confirmed_feature_groups=shared_grp)
    # Add 478 independent verified families -> total MUST be 1 + 478 = 479 (STOP), NOT 480!
    u6_479_recs = list(u6_recs) + [
        {"entry_id": f"IND_{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": f"CL_IND_{i:03d}", "representative_sort_key": f"IND_{i:03d}"}
        for i in range(478)
    ]
    d_479 = reg.solve_four_denominators_for_question(u6_479_recs, question="E1", confirmed_feature_groups=shared_grp)
    r_479 = reg.route_gate0a_question(d_479, frame_retrieval_complete=True, auxiliary_retrieval_complete=True, conditional_independence_justified=True)
    # Mixed-feature non-closure: X--Y via F1, Y--Z via F2, Y ineligible -> X, Z MUST be 2 families!
    u6_mix = [
        {"entry_id": "X", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CL_X", "representative_sort_key": "X"},
        {"entry_id": "Y", "e1_question_eligibility": "INELIGIBLE", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CL_Y", "representative_sort_key": "Y"},
        {"entry_id": "Z", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CL_Z", "representative_sort_key": "Z"},
    ]
    d_mix = reg.solve_four_denominators_for_question(
        u6_mix, question="E1",
        confirmed_feature_groups=[
            {"group_id": "F1", "feature_kind": "protein_S_component", "members": ["X", "Y"]},
            {"group_id": "F2", "feature_kind": "rfam_14_9_family", "members": ["Y", "Z"]},
        ],
    )
    u6_ok = (
        d_abc["G_verified"] == 1 and d_abc["G_min"] == 1 and d_abc["G_max"] == 1 and d_abc["G_controlled_verified"] == 0
        and d_479["G_verified"] == 479 and d_479["G_min"] == 479 and d_479["G_max"] == 479
        and r_479["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE"
        and d_mix["G_verified"] == 2 and d_mix["G_min"] == 2 and d_mix["G_max"] == 2
    )
    tests["u6_codex1_shared_feature_479_not_480_and_mixed_feature_split"] = {
        "abc_G": d_abc["G_verified"], "479_G": d_479["G_verified"], "479_route": r_479["routing_decision"],
        "mixed_X_Z_G": d_mix["G_verified"], "pass": u6_ok,
    }

    # u7: Codex #1 §389.3.2-3 & #2 #4:
    #   (a) Joint XOR constraint: A, B verified distinct; C verified with (A,C) XOR (B,C) -> exact G = 2 (NOT [1, 3]!);
    #   (b) range.py: 1 verified center + 15 confirmed-adjacent unresolved -> exact [1, 1] (NOT [1, 16]!);
    #   (c) Oversized U' (>24 nodes) with 2 confirmed cliques of 13 -> clique cover upper bound = 1 + 2 = 3 (NOT 1 + 26 = 27!)
    u7_xor_recs = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    d_xor = reg.solve_four_denominators_for_question(
        u7_xor_recs, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "C", "edges": [["A", "C"], ["B", "C"]]}],
    )
    u7_star = [{"entry_id": "CENTER", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "C0", "representative_sort_key": "CENTER"}] + [
        {"entry_id": f"LEAF_{i:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CL_{i:02d}", "representative_sort_key": f"LEAF_{i:02d}"}
        for i in range(15)
    ]
    d_star = reg.solve_four_denominators_for_question(
        u7_star, question="E1", confirmed_pairwise_edges=[("CENTER", f"LEAF_{i:02d}") for i in range(15)],
    )
    u7_big = [{"entry_id": "V0", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CV", "representative_sort_key": "V0"}] + [
        {"entry_id": f"Q{g}_{i:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{g}_{i:02d}", "representative_sort_key": f"Q{g}_{i:02d}"}
        for g in (1, 2) for i in range(13)
    ]
    d_big = reg.solve_four_denominators_for_question(
        u7_big, question="E1",
        confirmed_feature_groups=[
            {"group_id": "CLQ1", "feature_kind": "protein_S_component", "members": [f"Q1_{i:02d}" for i in range(13)]},
            {"group_id": "CLQ2", "feature_kind": "protein_S_component", "members": [f"Q2_{i:02d}" for i in range(13)]},
        ],
        unresolved_pairwise_edges=[("V0", "Q1_00"), ("Q1_00", "Q2_00")],
    )
    u7_ok = (
        d_xor["G_min"] == 2 and d_xor["G_max"] == 2 and d_xor["enrolled_bounds_kind"] == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"
        and d_star["G_min"] == 1 and d_star["G_max"] == 1 and d_star["enrolled_bounds_kind"] == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"
        and d_big["G_min"] == 1 and d_big["G_max"] == 3 and d_big["enrolled_bounds_kind"] == "CONSERVATIVE_OUTER_BOUND"
    )
    tests["u7_joint_xor_star_exact_1_1_and_clique_cover_outer_bound"] = {
        "xor_bounds": [d_xor["G_min"], d_xor["G_max"]], "star_bounds": [d_star["G_min"], d_star["G_max"]],
        "big_clique_cover_bounds": [d_big["G_min"], d_big["G_max"]], "pass": u7_ok,
    }

    # u8: Codex #1 §389.3.4 & #2 #5 Tri-State Control & General Bipartite Matching
    #   (a) 2 entries with missing control cluster/state -> UNKNOWN, G_controlled_verified == 0 (NEVER 2!);
    #   (b) 3 distinct clusters with allowed_control_pairs ONLY A<->B, A<->C -> NO complete derangement (G_controlled=0, G_verified=3 untouched!);
    #   (c) String "false" for control state raises Gate0ARegistryError!
    u8_unk = [
        {"entry_id": "K1", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "UNKNOWN", "scat_control_state": "UNKNOWN", "control_cluster_id": None, "representative_sort_key": "K1"},
        {"entry_id": "K2", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "UNKNOWN", "scat_control_state": "UNKNOWN", "control_cluster_id": None, "representative_sort_key": "K2"},
    ]
    d_unk = reg.solve_four_denominators_for_question(u8_unk, question="E1")
    u8_tri = [
        {"entry_id": "M1", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "C1", "representative_sort_key": "M1"},
        {"entry_id": "M2", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "C2", "representative_sort_key": "M2"},
        {"entry_id": "M3", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "C3", "representative_sort_key": "M3"},
    ]
    d_tri_fail = reg.solve_four_denominators_for_question(u8_tri, question="E1", allowed_control_pairs=[("M1", "M2"), ("M2", "M1"), ("M1", "M3"), ("M3", "M1")])
    d_tri_ok = reg.solve_four_denominators_for_question(u8_tri, question="E1")
    bad_ctrl_caught = False
    try:
        reg._normalize_control_state("false")
    except reg.Gate0ARegistryError:
        bad_ctrl_caught = True
    # G=480 with only 6 controllable families -> G_controlled_min=0, STOP!
    r_480_sub6 = reg.route_gate0a_question(
        {"question": "E1", "G_verified": 480, "G_min": 480, "G_max": 480, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "G_controlled_min": 0, "G_controlled_max": 0, "controlled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "all_compatible_scenarios_globally_controllable": False,
         "uncontrolled_scenario_witness": {"G_enrolled": 480, "G_controlled": 0, "max_controlled_subset_size": 6, "has_unknown_control_status": False}},
        frame_retrieval_complete=True, auxiliary_retrieval_complete=True, conditional_independence_justified=True,
    )
    # G=480 all controlled EXCEPT conditional_independence_justified=False -> UNPROVEN conservative stop!
    r_480_noci = reg.route_gate0a_question(
        {"question": "E1", "G_verified": 480, "G_min": 480, "G_max": 480, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "G_controlled_min": 480, "G_controlled_max": 480, "controlled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "all_compatible_scenarios_globally_controllable": True},
        frame_retrieval_complete=True, auxiliary_retrieval_complete=True, conditional_independence_justified=False,
    )
    u8_ok = (
        d_unk["G_verified"] == 2 and d_unk["G_controlled_verified"] == 0 and d_unk["any_scenario_has_unknown_control_status"]
        and d_tri_fail["G_verified"] == 3 and d_tri_fail["G_controlled_verified"] == 0 and d_tri_fail["verified_max_controlled_subset_size"] == 2
        and d_tri_ok["G_controlled_verified"] == 3 and d_tri_ok["verified_global_derangement_feasible"]
        and bad_ctrl_caught
        and r_480_sub6["stop_category"] == "PROVEN_FAIL_EXACT_WITNESS"
        and r_480_noci["stop_category"] == "UNPROVEN_CONSERVATIVE_STOP"
    )
    tests["u8_tristate_control_general_bipartite_matching_and_cond_indep"] = {
        "unk_G_ctrl": d_unk["G_controlled_verified"], "tri_restricted_G_ctrl": d_tri_fail["G_controlled_verified"],
        "tri_open_G_ctrl": d_tri_ok["G_controlled_verified"], "noci_cat": r_480_noci["stop_category"], "pass": u8_ok,
    }

    # u9: Codex #1 §389.3.5 & #2 #6 Proven Fail vs Unproven Routing + 480/481 regimes
    # 6 verified + 15 independent optional distinct-cluster controllable -> global control cap exceeded -> UNPROVEN (NOT proven fail!)
    u9_cap_recs = [
        {"entry_id": f"V{i:02d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CV{i:02d}", "representative_sort_key": f"V{i:02d}"}
        for i in range(6)
    ] + [
        {"entry_id": f"U{i:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CU{i:02d}", "representative_sort_key": f"U{i:02d}"}
        for i in range(15)
    ]
    d_cap = reg.solve_four_denominators_for_question(u9_cap_recs, question="E1")
    # Also test a synthetic 480-passing case where global control cap is exceeded -> MUST be UNPROVEN_CONSERVATIVE_STOP (not PROVEN_FAIL!)
    r_480_cap = reg.route_gate0a_question(
        {"question": "E1", "G_verified": 480, "G_min": 480, "G_max": 480, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "G_controlled_min": 0, "G_controlled_max": 480, "controlled_bounds_kind": "CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED",
         "all_compatible_scenarios_globally_controllable": None},
        frame_retrieval_complete=True, auxiliary_retrieval_complete=True, conditional_independence_justified=True,
    )
    r_480_ok = reg.route_gate0a_question(
        {"question": "E1", "G_verified": 480, "G_min": 480, "G_max": 480, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "G_controlled_min": 480, "G_controlled_max": 480, "controlled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "all_compatible_scenarios_globally_controllable": True},
        frame_retrieval_complete=True, auxiliary_retrieval_complete=True, conditional_independence_justified=True,
    )
    r_480_481 = reg.route_gate0a_question(
        {"question": "E1", "G_verified": 480, "G_min": 480, "G_max": 481, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "G_controlled_min": 480, "G_controlled_max": 481, "controlled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA",
         "all_compatible_scenarios_globally_controllable": True},
        frame_retrieval_complete=True, auxiliary_retrieval_complete=True, conditional_independence_justified=True,
    )
    u9_ok = (
        d_cap["G_min"] == 6 and d_cap["G_max"] == 21 and d_cap["all_compatible_scenarios_globally_controllable"] is None
        and r_480_cap["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_CONSERVATIVE_HOLD"
        and r_480_ok["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and (not r_480_ok["confirmatory_real_data_promoted"]) and r_480_ok["downstream_status"] == "UNEXECUTED"
        and r_480_481["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE"
    )
    tests["u9_proven_fail_vs_unproven_routing_and_480_481"] = {
        "cap_all_ctrl_none": (d_cap["all_compatible_scenarios_globally_controllable"] is None),
        "r480_cap": r_480_cap["routing_decision"], "r480_ok": r_480_ok["routing_decision"],
        "r480_481": r_480_481["routing_decision"], "pass": u9_ok,
    }

    # u10: Codex #1 §389.4.1 & #2 #1 Retrieval Completeness Gate & Invalid Snapshot Guard
    syn_nodes = cen.parse_ncbi_nodes_lines(["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|", "10239\t|\t1\t|\tsuperkingdom\t|", "2697049\t|\t10239\t|\tspecies\t|"])
    bad_snap_caught = False
    try:
        cen.validate_snapshot_date_strict("2025-06-30")
    except cen.Gate0AInputError:
        bad_snap_caught = True
    # Empty input with frame_complete=False -> STOP_COVERAGE_INCOMPLETE_FRAME (NEVER EMPTY_REAL_ESTIMAND!)
    c_inc_frame = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness={"frame_complete": False, "global_loc_sources_complete": False, "global_scat_sources_complete": False, "queried_sources": {}},
        ncbi_parents=syn_nodes, historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]}, s_entity_edges=[], p_entity_edges=[],
    )
    # In-frame entry with aux incomplete -> MUST stay E1_unresolved (NEVER absent, NEVER EMPTY!)
    one_ok_raw = {"entry_id": "E001", "release_date": "2025-10-01", "exptl_methods": ["X-RAY DIFFRACTION"], "ba1_polymer_entities": [{"entity_id": "E001_1", "polymer_type": "polypeptide(L)", "raw_sequence": "ACDEFGHIKL", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": "E001_2", "polymer_type": "polyribonucleotide", "raw_sequence": "ACGUACGUACGU", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
    c_inc_aux = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_ok_raw],
        retrieval_completeness={"frame_complete": True, "global_loc_sources_complete": False, "global_scat_sources_complete": False, "queried_sources": {"RCSB": "COMPLETE"}},
        ncbi_parents=syn_nodes, historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "E001": ["E001_1"]}, s_entity_edges=[], p_entity_edges=[],
    )
    e001_rec = c_inc_aux["cartesian_registry"]["in_frame_records"][0]
    u10_ok = (
        bad_snap_caught
        and c_inc_frame["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and e001_rec["localization_status"] == "E1_unresolved" and e001_rec["scattering_status"] == "E2_scat_unresolved"
        and c_inc_aux["overall_in_frame_all_exposure_strata"]["E1_denominators"]["G_max"] == 1
    )
    tests["u10_retrieval_completeness_gate_never_false_absent_or_empty"] = {
        "bad_snap_caught": bad_snap_caught,
        "inc_frame_route": c_inc_frame["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "inc_aux_loc_status": e001_rec["localization_status"], "pass": u10_ok,
    }

    # u11: Codex #1 §389.4.2 Strict Mock API Schema Contracts (Search, GraphQL, EPMC cursor pagination, SASBDB/BMRB)
    def _t_err(fn: Any, needle: str) -> bool:
        try:
            fn()
            return False
        except cen.Gate0ATransportError as exc:
            return needle in str(exc)

    # Search `{}` missing total_count rejected vs explicit 0 accepted
    s_empty_rej = _t_err(lambda: cen.fetch_rcsb_post_cutoff_rnp_ids(lambda u, p: {}, snapshot_date_iso="2026-12-31"), "ERR_RCSB_SEARCH_MISSING_TOTAL_COUNT")
    z_ids, z_meta = cen.fetch_rcsb_post_cutoff_rnp_ids(lambda u, p: {"total_count": 0, "result_set": []}, snapshot_date_iso="2026-12-31")
    # GraphQL errors & mismatched ID set rejected
    gql_err_rej = _t_err(lambda: cen.fetch_rcsb_entries_metadata(lambda u, p: {"errors": [{"message": "bad"}], "data": {"entries": []}}, ["8SY1"]), "ERR_RCSB_GQL_ERRORS_PRESENT")
    gql_wrong_rej = _t_err(lambda: cen.fetch_rcsb_entries_metadata(lambda u, p: {"data": {"entries": [{"rcsb_id": "9XXX", "rcsb_accession_info": {}, "exptl": [], "assemblies": [], "polymer_entities": []}]}}, ["8SY1"]), "ERR_RCSB_GQL_ID_SET_MISMATCH")
    # Europe PMC 2-page cursor pagination (`hitCount=26 -> 2 pages`, 25 + 1 = 26 unique!)
    def _epmc_2page(u: str, p: Any = None) -> Any:
        if "cursorMark=%2A" in u:
            return {"hitCount": 26, "nextCursorMark": "CUR2", "resultList": {"result": [{"id": f"PM{i}", "pmid": str(i), "title": "t", "abstractText": "a"} for i in range(25)]}}
        return {"hitCount": 26, "nextCursorMark": "CUR2", "resultList": {"result": [{"id": "PM25", "pmid": "25", "title": "SAXS", "abstractText": "SAXS"}]}}
    ep_rows, ep_meta = cen.fetch_epmc_mentions_for_pdb(_epmc_2page, "8SY1")
    ep_cap_rows, ep_cap_meta = cen.fetch_epmc_mentions_for_pdb(_epmc_2page, "8SY1", max_pages=1)
    ep_bad_rej = _t_err(lambda: cen.fetch_epmc_mentions_for_pdb(lambda u, p: {}, "8SY1"), "ERR_EPMC_MISSING_HITCOUNT_OR_RESULTLIST")
    # SASBDB string-instead-of-list rejected + 4-key join with match_basis
    sas_str_rej = _t_err(lambda: cen.index_sasbdb_summaries_metadata(lambda u, p: [{"code": "SAS1", "uniprot_ids": "P11111"}]), "ERR_EXPECTED_LIST_OF_STR")
    sas_idx = cen.index_sasbdb_summaries_metadata(lambda u, p: [{"code": "SAS1", "pdb_ids": ["8SY1"], "uniprot_ids": ["P11111"], "dois": ["10.1/a"], "pmids": ["123"]}])
    sas_matched = cen.match_sasbdb_for_entry({"entry_id": "8SY1", "uniprot_ids": ["P11111"], "primary_doi": "10.1/a", "primary_pmid": "123"}, sas_idx)
    u11_ok = (
        s_empty_rej and z_ids == [] and z_meta["status"] == "COMPLETE_ZERO"
        and gql_err_rej and gql_wrong_rej
        and len(ep_rows) == 26 and ep_meta["pages"] == 2 and ep_meta["complete"]
        and ep_cap_meta["status"] == "TRUNCATED_PAGE_CAP" and (not ep_cap_meta["complete"])
        and ep_bad_rej and sas_str_rej
        and len(sas_matched) == 1 and len(sas_matched[0]["match_basis"]) == 4
    )
    tests["u11_strict_mock_api_schema_contracts_and_epmc_cursor"] = {
        "epmc_26_pages": ep_meta["pages"], "epmc_cap_status": ep_cap_meta["status"],
        "sas_4key_basis_len": len(sas_matched[0]["match_basis"]), "pass": u11_ok,
    }

    # u12: Codex #1 §389.4.3 Strict Frame / BA1 / Taxonomy Validation
    # Missing pdbx_struct_assembly_gen MUST fail closed (NOT fall back to 2 instances = 513!)
    gql_no_gen = {"rcsb_id": "8NG1", "rcsb_accession_info": {"initial_release_date": "2025-10-01T00:00:00Z"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 4}, "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}}, {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "A" * 500}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}, {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "A" * 13}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]}
    raw_no_gen = cen.parse_rcsb_graphql_entry_to_raw(gql_no_gen)
    el_no_gen = cen.evaluate_entry_eligibility_frame(raw_no_gen, snapshot_date_iso="2026-12-31", ncbi_parents=syn_nodes)
    # Hybrid two NMR methods rejected BEFORE normalization
    m_hyb, m_hyb_err = cen.normalize_experimental_method(["SOLUTION NMR", "SOLID-STATE NMR"])
    # Bool taxid, broken chain, cycle rejected; bool CCD count raises
    cyc_nodes = {1: 1, 50: 51, 51: 50, 60: 9999}
    st_bool, _ = cen.validate_taxid_lineage(True, syn_nodes)
    st_cyc, _ = cen.validate_taxid_lineage(50, cyc_nodes)
    st_brk, _ = cen.validate_taxid_lineage(60, cyc_nodes)
    ccd_bool_rej = False
    try:
        cen.compute_exact_ba1_tokens([], nonstd_ccd_heavy_atom_counts={"MSE": True})  # type: ignore[dict-item]
    except cen.Gate0AInputError:
        ccd_bool_rej = True
    # Overlapping oper_expression deduplicated: "1-2,2-3" -> 3 unique ops, "(1-2)(3,4)" -> 4
    op_dedup_ok = (cen.count_pdbx_oper_expression("1-2,2-3") == 3 and cen.count_pdbx_oper_expression("(1-2)(3,4)") == 4)
    u12_ok = (
        (not el_no_gen["in_frame"]) and el_no_gen["exclusion_kind"] == "RETRIEVAL_OR_PARSE_FAILURE"
        and "PARSE_BA1_MISSING_ASSEMBLY_GEN" in el_no_gen["retrieval_parse_errors"]
        and m_hyb is None and (m_hyb_err or "").startswith("EXCLUDED_HYBRID_MULTI_METHOD")
        and st_bool == "INVALID_TAXID_TYPE_OR_VALUE" and st_cyc == "NCBI_PARENT_CHAIN_CYCLE" and st_brk == "NCBI_BROKEN_PARENT_CHAIN"
        and ccd_bool_rej and op_dedup_ok
    )
    tests["u12_strict_ba1_gen_crosscheck_taxonomy_chain_and_hybrid_nmr"] = {
        "no_gen_kind": el_no_gen["exclusion_kind"], "hybrid_nmr_err": m_hyb_err,
        "tax_checks": [st_bool, st_cyc, st_brk], "pass": u12_ok,
    }

    # u13: Codex #1 §389.4.4 & #2 #2 Same-Evidence Keyed Adjudication
    #   (a) NMR + BMRB stays E3_unverified without usage proof;
    #   (b) Audited `confirmed_ineligible` on SAME key `BMRB:555` supersedes automated `E3_unverified`!
    #   (c) Contradictory audited records on SAME key `BMRB:555` -> quarantined conflict (`unresolved`, verified does NOT win!);
    #   (d) Audited record missing record_id / timestamp / reviewer_id stays `unresolved`;
    #   (e) E2 requires verified cross-modality compatibility!
    loc_auto, scat_auto = cen.extract_automated_auxiliary_records_for_entry(
        entry_id="9NM1", method="NMR", retrieval_utc="2026-12-31T00:00:00Z", primary_doi="10.1/nmr", primary_pmid="1",
        rcsb_related_dbs=[{"db_name": "BMRB", "db_id": "555"}],
        sasbdb_matches=[{"code": "SAS9", "pdb_ids": ["9NM1"], "dois": ["10.1/nmr"], "pmids": [], "has_q_range_metadata": True}],
        bmrb_ids=[], epmc_abstracts=[],
    )
    r_nmr_auto = reg.resolve_entry_modality_status(loc_auto, modality="localization", retrieval_complete=True)
    r_sas_auto = reg.resolve_entry_modality_status(scat_auto, modality="scattering", retrieval_complete=True)
    adj_circ_555 = {"record_id": "ADJ_C555", "stable_record_key": "BMRB:555", "source_db": "BMRB", "source_timestamp": "2026-01-01T00:00:00Z", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True}
    r_superseded = reg.resolve_entry_modality_status(loc_auto + [adj_circ_555], modality="localization", retrieval_complete=True)
    adj_ver_555 = _make_verified_adj_rec("9NM1", "localization", "BMRB:555")
    r_conflict = reg.resolve_entry_modality_status(loc_auto + [adj_circ_555, adj_ver_555], modality="localization", retrieval_complete=True)
    r_missing_prov = reg.adjudicate_single_evidence_record({"adjudication_mode": "audited_adjudication_manifest", "forward_circular": False, "reverse_circular": False, "same_construct_verified": True, "same_state_verified": True, "correspondence_verified": True}, modality="localization")
    # E2 cross-modality incompatible (loc construct A vs scat construct B, e2_compat=False) -> E1 VERIFIED, E2 UNRESOLVED!
    cart_e2_incomp = reg.build_cartesian_registry([{
        "entry_id": "9E2X", "in_frame": True, "method": "X-ray", "loc_retrieval_complete": True, "scat_retrieval_complete": True,
        "localization_records": [_make_verified_adj_rec("9E2X", "localization", "K_LOC", construct_ref="CONSTRUCT_A", state_ref="STATE_A")],
        "scattering_records": [_make_verified_adj_rec("9E2X", "scattering", "K_SCAT", construct_ref="CONSTRUCT_B", state_ref="STATE_B", e2_compat=False)],
    }])
    e2x = cart_e2_incomp["in_frame_records"][0]
    u13_ok = (
        r_nmr_auto["base_status"] == "unresolved"
        and r_sas_auto["base_status"] == "unresolved" and scat_auto[0]["auditable_continuous_q_block"] is None
        and r_superseded["base_status"] == "confirmed_ineligible"
        and r_conflict["base_status"] == "unresolved" and len(r_conflict["quarantined_conflicts"]) == 1
        and r_missing_prov["tier_status"] == "unresolved" and "MISSING_RECORD_ID" in r_missing_prov["reason"]
        and e2x["e1_question_eligibility"] == "VERIFIED" and e2x["e2_question_eligibility"] == "UNRESOLVED"
    )
    tests["u13_same_evidence_adjudication_supersede_conflict_and_e2_compat"] = {
        "nmr_auto": r_nmr_auto["base_status"], "superseded": r_superseded["base_status"],
        "conflict_quarantined": len(r_conflict["quarantined_conflicts"]),
        "e2_incompat_elig": e2x["e2_question_eligibility"], "pass": u13_ok,
    }

    # u14: Codex #2 #3 & #1 §389.4.5 Exact #7B R1..R4 (R1 <= R2 <= R3 <= R4), Separate RNA, Unknown Exposure, & H80/9U47
    # Build graph: H1 has pH. E1 has p1 (S-edge pH-p1 -> R1). E2 has p2 (P-edge p1-p2 -> R2, NOT R1!).
    # E3 has p3 (P-edge p2-p3 -> R3, NOT R2!). E4 has (p3_alt_none, p4) where bridge B has (p3, pB) and E4 has p4 S-linked to pB -> R4 whole-PDB ONLY!
    # E5 has missing entity map -> EXPOSURE_UNKNOWN!
    exp14 = cen.compute_exact_card7b_r1_to_r4_exposure(
        target_entry_ids=["E1", "E2", "E3", "E4", "E5"],
        entry_prot_entities={"H1": ["pH"], "E1": ["p1"], "E2": ["p2"], "E3": ["p3"], "B1": ["p3", "pB"], "E4": ["p4"]},
        historical_entry_ids=["H1"],
        s_entity_edges=[("pH", "p1"), ("pB", "p4")],
        p_entity_edges=[("p1", "p2"), ("p2", "p3")],
    )
    pe14 = exp14["per_entry_exposure"]
    # Validate H80 rejects 9U47 inside H80
    h80_9u47_rej = False
    try:
        cen.validate_historical_80_manifest({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA, "historical_80_pdb_ids": ["9U47"], "allow_synthetic_non80_for_offline_ut": True, "entry_to_protein_entities": {"9U47": ["9U47_1"]}})
    except cen.Gate0AInputError:
        h80_9u47_rej = True
    h80_ok = cen.validate_historical_80_manifest({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA, "historical_80_pdb_ids": [f"H{i:03d}" for i in range(80)], "entry_to_protein_entities": {f"H{i:03d}": [f"H{i:03d}_1"] for i in range(80)}})
    u14_ok = (
        pe14["E1"] == {"R1_status": "EXPOSED", "R2_status": "EXPOSED", "R3_status": "EXPOSED", "R4_status": "EXPOSED"}
        and pe14["E2"] == {"R1_status": "UNEXPOSED", "R2_status": "EXPOSED", "R3_status": "EXPOSED", "R4_status": "EXPOSED"}
        and pe14["E3"] == {"R1_status": "UNEXPOSED", "R2_status": "UNEXPOSED", "R3_status": "EXPOSED", "R4_status": "EXPOSED"}
        and pe14["E4"] == {"R1_status": "UNEXPOSED", "R2_status": "UNEXPOSED", "R3_status": "UNEXPOSED", "R4_status": "EXPOSED"}
        and pe14["E5"] == {"R1_status": "EXPOSURE_UNKNOWN", "R2_status": "EXPOSURE_UNKNOWN", "R3_status": "EXPOSURE_UNKNOWN", "R4_status": "EXPOSURE_UNKNOWN"}
        and h80_9u47_rej and h80_ok["n_historical_entries"] == 80 and h80_ok["prior_metadata_encounters_separate"] == ["9U47"]
    )
    tests["u14_exact_card7b_r1_r4_hierarchy_unknown_guard_and_h80_9u47"] = {
        "E2_R2_only": pe14["E2"], "E3_R3_only": pe14["E3"], "E4_R4_only": pe14["E4"], "E5_unknown": pe14["E5"]["R2_status"],
        "h80_count": h80_ok["n_historical_entries"], "pass": u14_ok,
    }

    # u15: Complete worklist includes unresolved edge (with 0 unresolved nodes), unresolved secondary record on verified entry, UNKNOWN control, & short RNA!
    raw_w1 = dict(one_ok_raw, entry_id="W001", epmc_abstracts=[{"stable_key": "PM1", "pmid": "1", "title": "XL-MS study", "abstract": "XL-MS"}])
    raw_w2 = dict(one_ok_raw, entry_id="W002")
    adj_w = {"schema": cen.ADJUDICATION_MANIFEST_SCHEMA, "records": [_make_verified_adj_rec("W001", "localization", "XL_OTHER"), _make_verified_adj_rec("W002", "localization", "XL_W2"), _make_verified_adj_rec("ORPHAN1", "localization", "XL_ORPH")]}
    cen_w = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[raw_w1, raw_w2],
        retrieval_completeness={"frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True, "queried_sources": {"ALL": "COMPLETE"}},
        ncbi_parents=syn_nodes, historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "W001": ["W001_1"], "W002": ["W002_1"]},
        s_entity_edges=[], p_entity_edges=[], unscreened_short_rna_entries=["W002"],
        extra_unresolved_pairwise_edges=[("W001", "W002")], adjudication_manifest=adj_w,
    )
    wl_kinds = {it["item_kind"] for it in cen_w["bounded_unresolved_adjudication_worklist"]["items"]}
    u15_ok = (
        {"UNRESOLVED_EVIDENCE_RECORD", "UNRESOLVED_CONFLICT_EDGE", "UNKNOWN_CONTROL_OR_CLUSTER", "UNSCREENED_RNA_HOMOLOGY"}.issubset(wl_kinds)
        and len(cen_w["orphan_or_out_of_frame_adjudications"]) == 1
    )
    tests["u15_complete_worklist_edges_secondary_records_unknown_ctrl_and_orphans"] = {
        "worklist_kinds": sorted(wl_kinds), "n_orphans": len(cen_w["orphan_or_out_of_frame_adjudications"]), "pass": u15_ok,
    }

    # u16: Hardened Clash transport firewall, non-timeout URLError NOT retried, 429 Retry-After capped, raw SHA-256 logged
    good_env = {"http_proxy": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890", "HTTPS_PROXY": "http://127.0.0.1:7890", "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1"}
    fw_ok = (
        cen.validate_metadata_only_request(cen.RCSB_GRAPHQL_URL, method="POST") == cen.RCSB_GRAPHQL_URL
        and _t_err(lambda: cen.validate_metadata_only_request(cen.RCSB_GRAPHQL_URL, method="GET"), "ERR_ENDPOINT_OR_METHOD_NOT_ALLOWLISTED")
        and _t_err(lambda: cen.validate_metadata_only_request("https://files.rcsb.org/download/9U47.cif", method="GET"), "ERR_RAW_DATA_DOWNLOAD_FORBIDDEN")
        and _t_err(lambda: cen.verify_clash_proxy_env(dict(good_env, NO_PROXY="localhost,*.rcsb.org"), probe_tcp=False), "ERR_NO_PROXY_EXPANDED")
    )
    # Test non-timeout URLError -> 1 attempt only!
    log_dns: List[Dict[str, Any]] = []
    t_dns = cen.make_clash_metadata_transport(
        audit_log=log_dns, proxy_check_fn=lambda probe_tcp=True: good_env, sleep_fn=lambda s: None,
        opener_open_fn=lambda req, timeout=30: (_ for _ in ()).throw(urllib.error.URLError("DNS_FAIL")),
    )
    dns_no_retry = _t_err(lambda: t_dns(cen.SASBDB_ALL_SUMMARY_URL), "ERR_NON_RETRYABLE_TRANSPORT") and len(log_dns) == 1
    # Test 429 retry with Retry-After=999 capped to 15.0 -> succeeds on attempt 2!
    sleeps: List[float] = []
    log_429: List[Dict[str, Any]] = []
    calls_429 = {"n": 0}
    class _FakeResp:
        status = 200
        headers = {"Content-Type": "application/json; charset=utf-8"}
        def read(self, n: int = -1) -> bytes:
            return b'[{"code":"SAS1"}]'
        def __enter__(self) -> "_FakeResp":
            return self
        def __exit__(self, *a: Any) -> None:
            pass
    def _open_429(req: Any, timeout: float = 30.0) -> Any:
        calls_429["n"] += 1
        if calls_429["n"] == 1:
            raise urllib.error.HTTPError(cen.SASBDB_ALL_SUMMARY_URL, 429, "Too Many", {"Retry-After": "999"}, io.BytesIO(b""))
        return _FakeResp()
    t_429 = cen.make_clash_metadata_transport(audit_log=log_429, proxy_check_fn=lambda probe_tcp=True: good_env, sleep_fn=lambda s: sleeps.append(s), opener_open_fn=_open_429)
    res_429 = t_429(cen.SASBDB_ALL_SUMMARY_URL)
    u16_ok = fw_ok and dns_no_retry and res_429 == [{"code": "SAS1"}] and sleeps == [cen.MAX_RETRY_AFTER_S] and len(log_429) == 2 and bool(log_429[1]["raw_sha256"])
    tests["u16_hardened_clash_firewall_retry_policy_and_audit_log"] = {
        "fw_ok": fw_ok, "dns_attempts": len(log_dns), "retry_after_capped": sleeps, "pass": u16_ok,
    }

    # u17: Isolated offline substitute subprocess wrappers for `mmseqs` & `cmscan` (pure synthetic mocks!)
    tmp_t = Path(tempfile.mkdtemp(prefix="c8_g0a_tool_"))
    try:
        os.chmod(tmp_t, 0o777)
        mock_mm = tmp_t / "mock_mmseqs.sh"
        mock_mm.write_text("#!/bin/sh\nprintf 'P1\\tP1\\t1.0\\t100\\t1\\t100\\t100\\t1\\t100\\t100\\nP2\\tP2\\t1.0\\t100\\t1\\t100\\t100\\t1\\t100\\t100\\nP1\\tP2\\t0.45\\t60\\t1\\t60\\t100\\t1\\t60\\t100\\n' > \"$1\"\n", encoding="utf-8")
        os.chmod(mock_mm, 0o755)
        mm_out = tmp_t / "mm.tsv"
        mm_rec = cen.run_isolated_local_tool_subprocess(
            tool_name="mock_mmseqs", binary_path=mock_mm, expected_binary_sha256=_stdlib_sha256_file(mock_mm),
            argv_args=[str(mm_out)], expected_output_path=mm_out, drop_to_nobody_if_root=True,
        )
        mm_edges, mm_audit = cen.parse_mmseqs_bilateral_hits(mm_out.read_text(encoding="utf-8").splitlines(), valid_entity_ids={"P1", "P2"})
        tbl_lines = ["# comment", "tRNA RF00005 R1 - cm 1 70 1 70 + no 1 0.5 0.0 80.0 1.2e-18 !"]
        rf_hits, rf_audit = cen.parse_cmscan_rfam_tblout(tbl_lines)
        u17_ok = (mm_rec["returncode"] == 0 and mm_rec["output_exists"] and mm_edges == [("P1", "P2")] and mm_audit["complete"] and rf_hits == {"R1": ["RF00005"]} and rf_audit["n_rows"] == 1)
        tests["u17_isolated_local_tool_subprocess_and_parsers"] = {
            "mm_edges": mm_edges, "mm_complete": mm_audit["complete"], "rfam_hits": rf_hits, "pass": u17_ok,
        }
    finally:
        shutil.rmtree(tmp_t, ignore_errors=True)

    # u18: Full end-to-end synthetic multi-method offline census + audited adjudication replay
    def _mk_gql(rid: str, rel: str, meth: str, doi: str, pmid: int, up: str, rel_dbs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "rcsb_id": rid, "rcsb_accession_info": {"initial_release_date": f"{rel}T00:00:00Z"},
            "exptl": [{"method": meth}], "rcsb_primary_citation": {"pdbx_database_id_DOI": doi, "pdbx_database_id_PubMed": pmid, "title": rid},
            "pdbx_database_related": rel_dbs,
            "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                            "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B"], "oper_expression": "1"}],
                            "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}},
                                                         {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}}]}],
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
        raise RuntimeError(f"UNEXPECTED_MOCK:{url}")

    m_ids, m_smeta = cen.fetch_rcsb_post_cutoff_rnp_ids(_mock_e2e, snapshot_date_iso="2026-12-31")
    m_raw = cen.fetch_rcsb_entries_metadata(_mock_e2e, m_ids)
    m_sas = cen.index_sasbdb_summaries_metadata(_mock_e2e)
    m_bmrb = cen.fetch_bmrb_pdb_mapping(_mock_e2e)
    per_entry_c: Dict[str, Any] = {}
    for r in m_raw:
        r["bmrb_ids"] = m_bmrb.get(r["entry_id"], [])
        r["sasbdb_matches"] = cen.match_sasbdb_for_entry(r, m_sas)
        eps, ep_m = cen.fetch_epmc_mentions_for_pdb(_mock_e2e, r["entry_id"], r.get("primary_doi"))
        r["epmc_abstracts"] = eps
        per_entry_c[r["entry_id"]] = {"localization_complete": ep_m["complete"], "scattering_complete": ep_m["complete"]}
    syn_census = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=m_raw,
        retrieval_completeness={"frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True, "per_entry_modality_complete": per_entry_c, "queried_sources": {"RCSB": m_smeta["status"], "SASBDB": m_sas["status"], "BMRB": "COMPLETE", "EPMC": "COMPLETE"}},
        ncbi_parents=syn_nodes, historical_entry_ids=["HIST1"],
        entry_prot_entities={"HIST1": ["HIST1_1"], "8SY1": ["8SY1_1"], "8SY2": ["8SY2_1"], "8SY3": ["8SY3_1"]},
        s_entity_edges=[("HIST1_1", "8SY2_1")], p_entity_edges=[],
        adjudication_manifest={"schema": cen.ADJUDICATION_MANIFEST_SCHEMA, "records": [
            _make_verified_adj_rec("8SY1", "localization", "EPMC_LOC:PM9999"),
            _make_verified_adj_rec("8SY1", "scattering", "SASBDB:SASDSY1"),
            {"entry_id": "8SY3", "modality": "localization", "record_id": "ADJ_CIRC", "stable_record_key": "BMRB:31000", "source_db": "BMRB", "source_timestamp": "2026-01-01T00:00:00Z", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True},
        ]},
    )
    ov_e1 = syn_census["overall_in_frame_all_exposure_strata"]["E1_denominators"]
    ov_e2 = syn_census["overall_in_frame_all_exposure_strata"]["E2_denominators"]
    u18_ok = (
        ov_e1["N_verified_entries"] == 1 and ov_e1["G_min"] == 1 and ov_e1["G_max"] == 1
        and ov_e2["N_verified_entries"] == 1 and ov_e2["G_min"] == 1 and ov_e2["G_max"] == 1
        and syn_census["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6_AND_NO_POWERED_G_IN_RANGE"
        and syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_exposed_entries"] == 1
        and syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_unexposed_entries"] == 2
    )
    tests["u18_end_to_end_synthetic_multi_method_census_and_adjudication"] = {
        "e1_G": [ov_e1["G_min"], ov_e1["G_max"]], "e2_G": [ov_e2["G_min"], ov_e2["G_max"]],
        "r2_unexp": syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_unexposed_entries"], "pass": u18_ok,
    }

    # u19: Complete Pre-Consumption Once-Only Ledger Lifecycle (success, missing receipt on rc=0, bad receipt, nonzero rc, exception, consumed-unterminated, second run, symlink/dup/collision)
    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_g0a_lc_"))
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
            ("power", "card8_gate0a_power_v2.py"),
            ("registry", "card8_gate0a_registry_v2.py"),
            ("census", "card8_gate0a_census_v2.py"),
            ("controller", "run_card8_gate0a_controller_v2.py"),
        ):
            fp = bdir / fn
            fp.write_text(f"MOCK_G0A_V2_{bk}\n", encoding="utf-8")
            if is_root:
                os.chown(fp, 0, 0); os.chmod(fp, 0o444)
            fake_bound[bk] = fp; f_shas[bk] = _stdlib_sha256_file(fp)
        man_body = {
            "schema": LIVE_MANIFEST_SCHEMA, "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
            "approval_ref": "SYNTH_APPROVAL_ONLY", "budgets": {"max_requests": 100},
            "local_assets_manifest_sha256": "a" * 64, "historical_80_manifest_sha256": "b" * 64,
            "files_sha256": f_shas,
        }
        man_f = tmp_dir / "man.json"
        man_f.write_bytes(_stdlib_canonical_bytes(man_body))
        if is_root:
            os.chown(man_f, 0, 0); os.chmod(man_f, 0o444)
        man_sym = tmp_dir / "man_sym.json"; os.symlink(man_f, man_sym)
        man_dup = tmp_dir / "man_dup.json"; man_dup.write_bytes(b'{"schema":"x","schema":"x"}\n')
        if is_root:
            os.chown(man_dup, 0, 0); os.chmod(man_dup, 0o444)

        def _pre_err(needle: str, **kw: Any) -> bool:
            try:
                verify_live_preconditions_and_acquire_lock(**kw)
                return False
            except Exception as exc:
                return needle in str(exc)

        ld0 = tmp_dir / "l0"; ld0.mkdir()
        bad_annex = _pre_err("ERR_LIVE_ANNEX_PATH_MISMATCH", lock_dir=ld0, out_path=ld0 / "o.json", annex_path=annex_md, manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        sym_ref = _pre_err("ERR_SYMLINK_FORBIDDEN", lock_dir=ld0, out_path=ld0 / "o.json", annex_path=fake_bound["annex"], manifest_path=man_sym, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        dup_ref = _pre_err("ERR_JSON_DUPLICATE_KEY", lock_dir=ld0, out_path=ld0 / "o.json", annex_path=fake_bound["annex"], manifest_path=man_dup, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        col_ref = _pre_err("ERR_LIVE_RESERVED_PATHS_COLLIDE", lock_dir=ld0, out_path=ld0 / LIVE_START_LOCK_NAME, annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        zero_cons = not (ld0 / LIVE_START_LOCK_NAME).exists()

        # Case 1: Verified normal success + second run refused
        ld1 = tmp_dir / "l1"; ld1.mkdir()
        lc1 = verify_live_preconditions_and_acquire_lock(lock_dir=ld1, out_path=ld1 / "ok.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        # Consumed-unterminated check BEFORE terminal state written!
        unterm_ref = _pre_err("ERR_LIVE_CONSUMED_UNTERMINATED_MANUAL_REVIEW_REQUIRED", lock_dir=ld1, out_path=ld1 / "ok2.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        def _ok_run(out_path: Path, **_: Any) -> int:
            det = {"schema": LIVE_RECEIPT_SCHEMA, "retrieval_completeness_ledger": {"frame_complete": True}}
            _write_immutable_excl_json(out_path, {"deterministic_payload": det, "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()})
            return 0
        rc1 = _execute_live_with_terminal_ledger(out_path=ld1 / "ok.json", ctrl_env=ctrl_env, lc_state=lc1, run_fn=_ok_run)
        t1 = json.loads(lc1["terminal_state_path"].read_text(encoding="utf-8"))
        sec_ref = _pre_err("ERR_LIVE_ALREADY_CONSUMED", lock_dir=ld1, out_path=ld1 / "ok2.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)

        # Case 2: Missing receipt despite rc=0 -> MUST fail closed (FAILED_HALTED)!
        ld2 = tmp_dir / "l2"; ld2.mkdir()
        lc2 = verify_live_preconditions_and_acquire_lock(lock_dir=ld2, out_path=ld2 / "miss.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        rc2 = _execute_live_with_terminal_ledger(out_path=ld2 / "miss.json", ctrl_env=ctrl_env, lc_state=lc2, run_fn=lambda **_: 0)
        t2 = json.loads(lc2["terminal_state_path"].read_text(encoding="utf-8"))

        # Case 3: Nonzero rc & Case 4: Post-lock exception leave START_LOCK byte-unchanged!
        ld3 = tmp_dir / "l3"; ld3.mkdir()
        lc3 = verify_live_preconditions_and_acquire_lock(lock_dir=ld3, out_path=ld3 / "nz.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        sl3_b = lc3["start_lock_path"].read_bytes()
        rc3 = _execute_live_with_terminal_ledger(out_path=ld3 / "nz.json", ctrl_env=ctrl_env, lc_state=lc3, run_fn=lambda **_: 3)
        t3 = json.loads(lc3["terminal_state_path"].read_text(encoding="utf-8"))

        ld4 = tmp_dir / "l4"; ld4.mkdir()
        lc4 = verify_live_preconditions_and_acquire_lock(lock_dir=ld4, out_path=ld4 / "ex.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        sl4_b = lc4["start_lock_path"].read_bytes()
        rc4 = _execute_live_with_terminal_ledger(out_path=ld4 / "ex.json", ctrl_env=ctrl_env, lc_state=lc4, run_fn=lambda **_: (_ for _ in ()).throw(RuntimeError("BOOM")))
        sl4_same = (lc4["start_lock_path"].read_bytes() == sl4_b)

        u19_ok = (
            bad_annex and sym_ref and dup_ref and col_ref and zero_cons and unterm_ref
            and rc1 == 0 and t1["state"] == "COMPLETED_ONCE_VERIFIED" and sec_ref
            and rc2 == 2 and t2["state"] == "FAILED_HALTED"
            and rc3 == 3 and t3["state"] == "FAILED_HALTED" and (lc3["start_lock_path"].read_bytes() == sl3_b)
            and rc4 == 2 and sl4_same
        )
        tests["u19_once_only_ledger_full_lifecycle_and_receipt_verification"] = {
            "ok_state": t1["state"], "missing_rc0_state": t2["state"],
            "nonzero_state": t3["state"], "unterm_refused": unterm_ref,
            "start_lock_untouched": sl4_same, "pass": u19_ok,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # u20: Frozen Stage I Pre-Lock & Stage II Official Report SHA-256 Binding + Live CLI Locked Guard
    prelock_p = PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"
    s2_rep_p = PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md"
    pre_sha = _stdlib_sha256_file(prelock_p)
    s2_sha = _stdlib_sha256_file(s2_rep_p)
    u20_ok = (pre_sha == cen.PRELOCK_V1_0_SHA256 and s2_sha == cen.STAGE2_REPORT_V1_0_SHA256)
    tests["u20_stage1_prelock_and_stage2_report_sha_bound"] = {
        "prelock_sha256": pre_sha, "stage2_report_sha256": s2_sha, "pass": u20_ok,
    }

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {
        "schema": "phase7_card8_gate0a_offline_ut_v2",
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
    print(f"CARD8_GATE0A_V2_OFFLINE_UT_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Controller v2 for Phase 7 Card #8 Stage III Gate 0A")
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

    # Strictly disabled in RC2 prior to any lock file creation until dual-Codex approves live freeze!
    if ctrl_env["role"] != "root_controller":
        raise RuntimeError("ERR_LIVE_GATE0A_REQUIRES_ROOT_CONTROLLER")
    raise RuntimeError("ERR_LIVE_GATE0A_RC2_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION")


if __name__ == "__main__":
    raise SystemExit(main())
