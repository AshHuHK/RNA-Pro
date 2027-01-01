#!/usr/bin/env python3
"""
Phase 7 Stage-1A Trusted Controller for Synthetic 1x H800 60 GiB Sentinel (V5).

Pure-stdlib controller closing Codex #1 §467.2 (`Dcap.py`) while preserving all V4
isolation, cleanup, post-exit GPU audit, mandatory 4-file approval manifest, and atomic
one-shot guarantees:
- Strict parent/child identity separation in `--mode gpu-live`: controller MUST run with
  `os.geteuid() == 0` owning `0700 0:0` `--ledger-dir` strictly isolated from the
  `nobody (65534:65534, groups=[])` child (ZERO same-UID `gpu-live` path; non-root callers
  are permitted strictly in `--mode cpu-dryrun` / offline Gate 0).
- Mandatory independent frozen 4-file approval manifest (`§465.2 #3`): `--mode gpu-live`
  REQUIRES BOTH `--authorization-receipt` (`phase7_stage1a_h800_sentinel_gpu_authorization_v5`)
  AND `--approval-manifest` (distinct regular non-symlink file,
  `phase7_stage1a_h800_sentinel_approval_manifest_v5`) verified in BOTH controller and worker
  with ZERO `independent_manifest_file_verified = False` fallback path. Cross-verifies ALL
  bound fields (`run_id`, 40-hex `approved_git_commit`, all 4 live V5 file SHAs, runtime
  versions, asset SHAs, 5-cell feature SHAs, mandatory non-null `expected_gpu_uuid`,
  `fixed_lock_path`, `output_dir`, `ledger_dir`, `worker_uid/gid == 65534`, byte caps,
  `external_drift_tolerance_bytes == 0`, `max_post_cleanup_context_bytes <= 1 GiB`,
  `timeout_s <= 7200`).
- Atomic one-shot `run_id` claim (`claim_<run_id>.json` via `O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW`,
  `0o600`) followed by a full post-claim `try ... except Exception` guarantee ensuring ANY
  post-claim failure writes `terminal_<run_id>.json` (`CONTROLLER_EXCEPTION_AFTER_CLAIM`,
  `rc = 5`, `retry_attempted = False`).
- Kernel `PR_SET_NO_NEW_PRIVS` + `seccomp-bpf` network isolation blocking `AF_INET`, `AF_INET6`,
  `AF_PACKET`, and `AF_VSOCK` (plus non-x86_64 compat arch) with ZERO `socket` Python import
  and ZERO proxy env mutation.
- Independent parent-side read-only post-exit GPU re-check on `expected_gpu_uuid` AFTER child
  exit confirming `child_pid` absent from GPU compute-apps, `post_exit_gpu_free_bytes >= min_free_bytes`,
  and external co-resident PIDs alive with zero byte change (`POST_EXIT_CLEANUP_VERIFICATION_FAILED`,
  `rc = 4` on any failure or telemetry loss).
- Full parent-side independent raw-value recomputation in `verify_worker_report_deep(...)`
  recomputing baseline admission, pre-load `initial_monitor_gate` whole-GPU reconciliation
  (`init_gpu_used_delta_bytes == 0`, `init_unattributed_delta_bytes == 0`,
  `init_gpu_free_delta_bytes >= 0`), strictly non-increasing synchronized caps
  (`synchronized_effective_cap_bytes == min(baseline, init, cuda_pre_load) <= baseline`),
  `allocator_cap_set_after_initial_monitor is True`, `allocator_cap_calls == 1`, exact
  `applied_memory_fraction` (`<= 1e-12`), synchronized `background_monitor["effective_cap_bytes"]`,
  all 6 checkpoints on all 5 cells + `post_load` using `synchronized_effective_cap_bytes`,
  lifecycle-synchronized `background_monitor` (`active_phase_sample_count >= 1`,
  `active_self_missing_count == 0`, `telemetry_error_count == 0`, consistent per-phase
  sample accounting, `discrete_polling_samples_not_continuous_peak is True`), 5-condition
  `post_cleanup_audit`, and all 6 `job_high_water_ledger` aggregates from raw integer bytes.
- ZERO `ast.Assert`, ZERO banned network imports, ZERO forbidden workspace imports, ZERO
  `_v1`/`_v2`/`_v3`/`_v4` imports.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import phase7_h800_synthetic_sentinel_worker_v5 as worker_v5  # noqa: E402

PROTENIX_PY = worker_v5.PROTENIX_PY
PROTENIX_CCD_ROOT = str(worker_v5.PROTENIX_CCD_ROOT)
WORKER_PATH = THIS_DIR / "phase7_h800_synthetic_sentinel_worker_v5.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V5.md"
GATE0_TEST_PATH = THIS_DIR / "test_phase7_h800_sentinel_gate0_v5.py"
DEFAULT_GPU_LOCK_PATH = str(worker_v5.DEFAULT_GPU_LOCK_PATH)

NOBODY_UID = worker_v5.NOBODY_UID
NOBODY_GID = worker_v5.NOBODY_GID

CLAIM_LEDGER_SCHEMA = "phase7_stage1a_h800_sentinel_claim_v5"
TERMINAL_LEDGER_SCHEMA = "phase7_stage1a_h800_sentinel_controller_ledger_v5"
WORKER_REPORT_FILENAME = "worker_report.json"

EXIT_OK = 0
EXIT_VERIFICATION_FAILED = 4
EXIT_CONTROLLER_EXCEPTION_AFTER_CLAIM = 5
EXIT_TIMEOUT_KILLED = 124

# Kernel seccomp-bpf constants (Linux x86_64)
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_K = 0x00
_BPF_RET = 0x06
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
_AUDIT_ARCH_X86_64 = 0xC000003E
_SYS_SOCKET_X86_64 = 41
_SECCOMP_OFFSET_NR = 0
_SECCOMP_OFFSET_ARCH = 4
_SECCOMP_OFFSET_ARG0_LO = 16


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def _bpf_stmt(code: int, k: int) -> bytes:
    return struct.pack("<HBBI", code, 0, 0, k)


def _bpf_jump(code: int, k: int, jt: int, jf: int) -> bytes:
    return struct.pack("<HBBI", code, jt, jf, k)


def build_network_seccomp_bpf_program() -> bytes:
    """
    Build Linux x86_64 seccomp-bpf bytecode blocking `SYS_socket(41)` for
    `AF_INET (2)`, `AF_INET6 (10)`, `AF_PACKET (17)`, and `AF_VSOCK (40)`
    (plus any non-x86_64 compat syscall arch) with `EACCES`, while allowing
    `AF_UNIX (1)` local IPC needed by CUDA/NVML/Python runtime.
    """
    if platform.machine() != "x86_64":
        raise RuntimeError(f"ERR_UNSUPPORTED_ARCH_FOR_SECCOMP_BPF:{platform.machine()!r}")
    return b"".join(
        [
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_OFFSET_ARCH),
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, _AUDIT_ARCH_X86_64, 0, 7),
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_OFFSET_NR),
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_SOCKET_X86_64, 0, 6),
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_OFFSET_ARG0_LO),
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 2, 3, 0),
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 10, 2, 0),
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 17, 1, 0),
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 40, 0, 1),
            _bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.EACCES),
            _bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ALLOW),
        ]
    )


def install_kernel_seccomp_network_isolation() -> None:
    """
    Install `PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` in the child process before exec.
    Fail-closed on any kernel error.
    """
    insns = build_network_seccomp_bpf_program()
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    libc.prctl.restype = ctypes.c_int

    ctypes.set_errno(0)
    rc1 = int(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
    if rc1 != 0:
        raise RuntimeError(f"ERR_PRCTL_NO_NEW_PRIVS_FAILED:rc={rc1},errno={ctypes.get_errno()}")

    buf = ctypes.create_string_buffer(insns)
    prog = _SockFprog(len(insns) // 8, ctypes.addressof(buf))
    ctypes.set_errno(0)
    rc2 = int(libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(prog), 0, 0))
    if rc2 != 0:
        raise RuntimeError(f"ERR_PRCTL_SECCOMP_FAILED:rc={rc2},errno={ctypes.get_errno()}")


def _check_regular_non_symlink(path: Path, label: str) -> None:
    try:
        st = os.lstat(str(path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_MISSING_{label}:{path}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"ERR_NOT_REGULAR_FILE_{label}:{path}")


def _write_excl_json_mode(path: Path, obj: Dict[str, Any], *, mode: int, err_code: str) -> str:
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    except FileExistsError as exc:
        raise RuntimeError(f"{err_code}:{path}") from exc
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(raw).hexdigest()


def _ensure_parent_exclusive_ledger_dir(ledger_dir: Path, *, caller_euid: int) -> Path:
    """
    Verify or create parent-exclusive ledger directory (`0700 0:0` when root).
    NEVER calls `chown` or `chmod` on any pre-existing directory!
    """
    ld = Path(ledger_dir)
    if ld.exists() or os.path.lexists(str(ld)):
        st = os.lstat(str(ld))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"ERR_LEDGER_DIR_NOT_REAL_DIR:{ld}")
        if st.st_uid != caller_euid:
            raise RuntimeError(
                f"ERR_LEDGER_DIR_OWNER_MISMATCH:owner={st.st_uid},caller_euid={caller_euid}"
            )
        if (st.st_mode & 0o077) != 0:
            raise RuntimeError(
                f"ERR_LEDGER_DIR_INSECURE_PERMISSIONS:mode={oct(st.st_mode & 0o777)},required=0o700"
            )
        return ld.resolve()

    parent = ld.parent
    if not parent.is_dir():
        raise RuntimeError(f"ERR_LEDGER_DIR_PARENT_MISSING:{parent}")
    try:
        os.mkdir(str(ld), 0o700)
    except FileExistsError:
        st = os.lstat(str(ld))
        if (
            stat.S_ISLNK(st.st_mode)
            or not stat.S_ISDIR(st.st_mode)
            or st.st_uid != caller_euid
            or (st.st_mode & 0o077) != 0
        ):
            raise RuntimeError(f"ERR_LEDGER_DIR_INSECURE_AFTER_RACE:{ld}")
    return ld.resolve()


def _verify_existing_lock_not_symlink(lock_path: Path) -> None:
    """
    Read-only lstat validation of lock_path if it already exists.
    NEVER mutates permissions or ownership (`chown`/`chmod`) of any existing lockfile!
    """
    lp = Path(lock_path)
    if os.path.lexists(str(lp)):
        st = os.lstat(str(lp))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"ERR_GPU_LOCK_NOT_REGULAR_FILE:{lp}")


def _build_child_env(mode: str, mpl_dir: Path) -> Dict[str, str]:
    """
    Build deterministic offline worker environment while preserving all proxy variables untouched.
    """
    env = dict(os.environ)
    env["LAYERNORM_TYPE"] = "torch"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PROTENIX_ROOT_DIR"] = PROTENIX_CCD_ROOT
    env["MPLCONFIGDIR"] = str(mpl_dir)
    if mode == "cpu-dryrun":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _is_pid_alive(pid: int) -> bool:
    """Check read-only via /proc/<pid> whether a process still exists (non-zombie)."""
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return False
    try:
        txt = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in txt.splitlines():
        if line.startswith("State:"):
            if "Z (" in line or "X (" in line:
                return False
            return True
    return True


def run_parent_post_exit_gpu_audit(
    *,
    expected_gpu_uuid: str,
    child_pid: int,
    min_free_bytes: int,
    baseline_external_apps: Optional[Sequence[Dict[str, Any]]],
    report_initial_apps: Optional[Sequence[Dict[str, Any]]] = None,
    telemetry_fn: Callable[[str], Dict[str, Any]] = worker_v5.query_nvidia_smi_telemetry,
    allow_driver_settle_retries: bool = False,
) -> Dict[str, Any]:
    """
    Parent-side independent read-only post-exit GPU re-check (`Codex #1 §463.2 #1`).

    Runs strictly AFTER child process termination and confirms:
    1. Telemetry on `expected_gpu_uuid` is available and valid.
    2. `child_pid` is NO LONGER present in GPU compute-apps (`child_pid_absent_after_exit == True`).
    3. `post_exit_gpu_free_bytes >= min_free_bytes`.
    4. All external co-resident PIDs remain alive and unchanged (`external_drift_tolerance_bytes == 0`,
       `post_exit_external_ok == True`) compared against both parent pre-spawn snapshot and
       worker's recorded initial snapshot (if present).
    """
    norm_uuid = worker_v5.normalize_gpu_uuid(expected_gpu_uuid)
    min_free_b = worker_v5.require_nonneg_int(min_free_bytes, "min_free_bytes")
    max_attempts = 4 if allow_driver_settle_retries else 1

    last_smi: Optional[Dict[str, Any]] = None
    for attempt in range(max_attempts):
        try:
            smi = telemetry_fn(norm_uuid)
            last_smi = smi
        except Exception as exc:
            return {
                "gpu_uuid": norm_uuid,
                "child_pid": int(child_pid),
                "telemetry_available": False,
                "child_pid_absent_after_exit": False,
                "post_exit_gpu_free_bytes": None,
                "post_exit_gpu_used_bytes": None,
                "post_exit_free_ok": False,
                "post_exit_external_ok": False,
                "audit_ok": False,
                "errors": [f"POST_EXIT_TELEMETRY_UNAVAILABLE:{type(exc).__name__}:{exc}"],
            }

        apps = smi.get("apps")
        if not isinstance(apps, list):
            return {
                "gpu_uuid": norm_uuid,
                "child_pid": int(child_pid),
                "telemetry_available": False,
                "child_pid_absent_after_exit": False,
                "post_exit_gpu_free_bytes": None,
                "post_exit_gpu_used_bytes": None,
                "post_exit_free_ok": False,
                "post_exit_external_ok": False,
                "audit_ok": False,
                "errors": ["POST_EXIT_TELEMETRY_INVALID_APPS_LIST"],
            }
        active_pids = [int(a["pid"]) for a in apps]
        if int(child_pid) not in active_pids:
            break
        if attempt + 1 < max_attempts:
            time.sleep(0.15)

    if last_smi is None:
        return {
            "gpu_uuid": norm_uuid,
            "child_pid": int(child_pid),
            "telemetry_available": False,
            "child_pid_absent_after_exit": False,
            "post_exit_gpu_free_bytes": None,
            "post_exit_gpu_used_bytes": None,
            "post_exit_free_ok": False,
            "post_exit_external_ok": False,
            "audit_ok": False,
            "errors": ["POST_EXIT_TELEMETRY_MISSING"],
        }

    errors: List[str] = []
    try:
        post_free_b = worker_v5.require_nonneg_int(
            last_smi.get("gpu_free_bytes"), "post_exit_gpu_free_bytes"
        )
        post_used_b = worker_v5.require_nonneg_int(
            last_smi.get("gpu_used_bytes"), "post_exit_gpu_used_bytes"
        )
    except ValueError as exc:
        return {
            "gpu_uuid": norm_uuid,
            "child_pid": int(child_pid),
            "telemetry_available": False,
            "child_pid_absent_after_exit": False,
            "post_exit_gpu_free_bytes": None,
            "post_exit_gpu_used_bytes": None,
            "post_exit_free_ok": False,
            "post_exit_external_ok": False,
            "audit_ok": False,
            "errors": [f"POST_EXIT_BAD_TELEMETRY_BYTES:{exc}"],
        }

    apps = last_smi["apps"]
    active_pids = [int(a["pid"]) for a in apps]
    child_absent = int(child_pid) not in active_pids
    if not child_absent:
        errors.append(f"POST_EXIT_CHILD_PID_STILL_ON_GPU:{child_pid}")

    free_ok = post_free_b >= min_free_b
    if not free_ok:
        errors.append(f"POST_EXIT_FREE_BELOW_MIN:{post_free_b}<{min_free_b}")

    # Check external co-resident PIDs unchanged (tolerance == 0) against baseline(s)
    ext_checks: List[Dict[str, Any]] = []
    ext_ok = True
    if baseline_external_apps is None and report_initial_apps is None:
        ext_ok = False
        errors.append("POST_EXIT_MISSING_EXTERNAL_BASELINE_APPS")
    else:
        if baseline_external_apps is not None:
            occ_parent = worker_v5.evaluate_external_gpu_coexistence(
                initial_apps=baseline_external_apps,
                current_apps=apps,
                self_pid=int(child_pid),
                target_gpu_uuid=norm_uuid,
                external_drift_tolerance_bytes=0,
                require_self_present=False,
                self_attribution_context="parent_post_exit_vs_pre_spawn",
            )
            ext_checks.append({"baseline_source": "parent_pre_spawn", **occ_parent})
            if not occ_parent["external_non_interference_ok"]:
                ext_ok = False
                errors.extend(
                    f"POST_EXIT_EXT_PRE_SPAWN:{v}" for v in occ_parent["external_violations"]
                )
        if report_initial_apps is not None:
            occ_rep = worker_v5.evaluate_external_gpu_coexistence(
                initial_apps=report_initial_apps,
                current_apps=apps,
                self_pid=int(child_pid),
                target_gpu_uuid=norm_uuid,
                external_drift_tolerance_bytes=0,
                require_self_present=False,
                self_attribution_context="parent_post_exit_vs_worker_initial",
            )
            ext_checks.append({"baseline_source": "worker_initial_snapshot", **occ_rep})
            if not occ_rep["external_non_interference_ok"]:
                ext_ok = False
                errors.extend(
                    f"POST_EXIT_EXT_WORKER_INIT:{v}" for v in occ_rep["external_violations"]
                )

    audit_ok = bool(child_absent and free_ok and ext_ok and len(errors) == 0)
    return {
        "gpu_uuid": norm_uuid,
        "child_pid": int(child_pid),
        "telemetry_available": True,
        "child_pid_absent_after_exit": child_absent,
        "active_compute_pids": active_pids,
        "post_exit_gpu_free_bytes": post_free_b,
        "post_exit_gpu_used_bytes": post_used_b,
        "min_free_bytes": min_free_b,
        "post_exit_free_ok": free_ok,
        "post_exit_external_ok": ext_ok,
        "external_checks": ext_checks,
        "audit_ok": audit_ok,
        "errors": errors,
    }


def _default_post_kill_audit(
    *,
    mode: str,
    child_pid: int,
    expected_gpu_uuid: Optional[str],
    min_free_bytes: int,
    baseline_external_apps: Optional[Sequence[Dict[str, Any]]],
    child_dead_verified: bool,
    telemetry_fn: Callable[[str], Dict[str, Any]] = worker_v5.query_nvidia_smi_telemetry,
) -> Dict[str, Any]:
    """Parent-side read-only post-kill audit after timeout SIGKILL of child process group."""
    if mode != "gpu-live":
        return {
            "mode": mode,
            "gpu_queried": False,
            "child_pid": child_pid,
            "child_dead_verified": child_dead_verified,
            "audit_ok": child_dead_verified,
        }
    if expected_gpu_uuid is None:
        return {
            "mode": mode,
            "gpu_queried": False,
            "child_pid": child_pid,
            "child_dead_verified": child_dead_verified,
            "audit_ok": False,
            "error": "MISSING_MANDATORY_EXPECTED_GPU_UUID",
        }
    post_exit = run_parent_post_exit_gpu_audit(
        expected_gpu_uuid=expected_gpu_uuid,
        child_pid=child_pid,
        min_free_bytes=min_free_bytes,
        baseline_external_apps=baseline_external_apps,
        telemetry_fn=telemetry_fn,
        allow_driver_settle_retries=(telemetry_fn is worker_v5.query_nvidia_smi_telemetry),
    )
    return {
        "mode": mode,
        "gpu_queried": True,
        "child_dead_verified": child_dead_verified,
        **post_exit,
        "audit_ok": bool(child_dead_verified and post_exit["audit_ok"]),
    }


# ============================================================================
# Full Parent Independent Raw-Value Deep Verification (`Codex #1 §463.2 #3`)
# ============================================================================


def verify_worker_report_deep(
    *,
    report_path: Path,
    expected_mode: str,
    expected_run_id: Optional[str],
    require_nobody_and_eacces: bool,
    require_network_isolation: bool = True,
    auth_info: Optional[Dict[str, Any]] = None,
    expected_5cell_feature_sha256s: Optional[Dict[str, str]] = None,
    expected_opt_flag: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Independently verify EVERY deterministic, security, resource, attribution, coexistence,
    monitor, cleanup, and high-water invariant of `worker_report.json` by recomputing ALL
    aggregates directly from raw integer-byte inputs. Never trusts worker PASS flags alone.
    """
    errors: List[str] = []

    if not Path(report_path).is_file():
        return {
            "verified": False,
            "errors": [f"MISSING_WORKER_REPORT:{report_path}"],
            "recomputed_deterministic_payload_sha256": None,
        }

    try:
        rep = worker_v5.load_json_strict(Path(report_path))
    except Exception as exc:
        return {
            "verified": False,
            "errors": [f"UNPARSEABLE_WORKER_REPORT:{exc}"],
            "recomputed_deterministic_payload_sha256": None,
        }

    if not isinstance(rep, dict):
        return {
            "verified": False,
            "errors": ["WORKER_REPORT_NOT_OBJECT"],
            "recomputed_deterministic_payload_sha256": None,
        }

    expected_top_keys = {
        "deterministic_payload",
        "deterministic_payload_sha256",
        "operational_metadata",
    }
    if set(rep.keys()) != expected_top_keys:
        errors.append(f"TOP_LEVEL_KEYS_MISMATCH:{sorted(rep.keys())}")

    det = rep.get("deterministic_payload")
    reported_sha = rep.get("deterministic_payload_sha256")
    op = rep.get("operational_metadata")

    if not isinstance(det, dict):
        errors.append("DETERMINISTIC_PAYLOAD_NOT_DICT")
        return {
            "verified": False,
            "errors": errors,
            "recomputed_deterministic_payload_sha256": None,
        }
    if not isinstance(op, dict):
        errors.append("OPERATIONAL_METADATA_NOT_DICT")
        return {
            "verified": False,
            "errors": errors,
            "recomputed_deterministic_payload_sha256": None,
        }

    recomputed_sha = worker_v5.canonical_json_sha256(det)
    if reported_sha != recomputed_sha:
        errors.append(
            f"DETERMINISTIC_PAYLOAD_SHA_MISMATCH:reported={reported_sha},recomputed={recomputed_sha}"
        )

    if det.get("schema") != worker_v5.WORKER_OUTPUT_SCHEMA:
        errors.append(f"SCHEMA_MISMATCH:{det.get('schema')!r}")
    if det.get("mode") != expected_mode:
        errors.append(f"MODE_MISMATCH:got={det.get('mode')!r},expected={expected_mode!r}")
    if det.get("synthetic_only") is not True:
        errors.append("SYNTHETIC_ONLY_NOT_TRUE")
    if det.get("zero_real_pdb_access") is not True:
        errors.append("ZERO_REAL_PDB_ACCESS_NOT_TRUE")
    if det.get("gpu_executed") is not (expected_mode == "gpu-live"):
        errors.append(f"GPU_EXECUTED_FLAG_MISMATCH:{det.get('gpu_executed')!r}")

    # Locked Protenix-v2 FP32 config verification
    cfg_sum = det.get("locked_inference_config")
    if not isinstance(cfg_sum, dict):
        errors.append("LOCKED_INFERENCE_CONFIG_MISSING")
    else:
        required_cfg = {
            "all_config_checks_passed": True,
            "model_name": "protenix-v2",
            "dtype": "fp32",
            "enable_tf32": False,
            "N_cycle": 10,
            "diffusion_batches": 2,
            "N_sample_per_batch": 5,
            "total_decoys": 10,
            "N_step": 200,
            "use_template": False,
            "use_rna_msa": False,
            "use_msa": True,
            "msa_pair_as_unpair": True,
            "need_atom_confidence": True,
            "hpolish": "OFF",
        }
        for k, exp_v in required_cfg.items():
            if cfg_sum.get(k) != exp_v:
                errors.append(f"CONFIG_MISMATCH:{k}:got={cfg_sum.get(k)!r},expected={exp_v!r}")

    # Exact 5 cell IDs & order in featurized_cells + unified_feature_sha256 verification
    expected_ids = list(worker_v5.SYNTHETIC_CELL_IDS)
    feat_cells = det.get("featurized_cells")
    feat_shas_expected = (
        expected_5cell_feature_sha256s
        if expected_5cell_feature_sha256s is not None
        else (None if auth_info is None else auth_info.get("expected_5cell_feature_sha256s"))
    )
    if not isinstance(feat_cells, list) or len(feat_cells) != 5:
        errors.append(
            f"FEATURIZED_CELLS_COUNT_INVALID:{None if not isinstance(feat_cells, list) else len(feat_cells)}"
        )
    else:
        got_feat_ids = [c.get("cell_id") if isinstance(c, dict) else None for c in feat_cells]
        if got_feat_ids != expected_ids:
            errors.append(f"FEATURIZED_CELL_IDS_ORDER_MISMATCH:{got_feat_ids}")
        for c in feat_cells:
            if not isinstance(c, dict):
                errors.append("FEATURIZED_CELL_ENTRY_NOT_DICT")
                continue
            cid = str(c.get("cell_id"))
            if c.get("all_features_finite") is not True:
                errors.append(f"CELL_FEATURES_NOT_FINITE:{cid}")
            uf_sha = c.get("unified_feature_sha256")
            if not worker_v5.is_sha256_hex(uf_sha):
                errors.append(f"CELL_BAD_FEATURE_SHA:{cid}:{uf_sha!r}")
            elif feat_shas_expected is not None and uf_sha != feat_shas_expected.get(cid):
                errors.append(
                    f"CELL_FEATURE_SHA_MISMATCH:{cid}:got={uf_sha},expected={feat_shas_expected.get(cid)}"
                )

    # Operational security flags
    sf = op.get("sys_flags")
    if not isinstance(sf, dict):
        errors.append("SYS_FLAGS_MISSING")
    else:
        if sf.get("isolated") != 1 or sf.get("dont_write_bytecode") != 1 or sf.get("ignore_environment") != 1:
            errors.append(f"SYS_FLAGS_NOT_ISOLATED:{sf}")
        if expected_opt_flag is not None and sf.get("optimize") != expected_opt_flag:
            errors.append(f"SYS_FLAGS_OPTIMIZE_MISMATCH:got={sf.get('optimize')},expected={expected_opt_flag}")

    if require_network_isolation:
        net = op.get("network_isolation")
        if not isinstance(net, dict):
            errors.append("NETWORK_ISOLATION_RECORD_MISSING")
        else:
            if (
                net.get("network_isolation_verified") is not True
                or net.get("no_new_privs") != 1
                or net.get("seccomp_mode") != 2
                or net.get("af_inet_blocked") is not True
                or net.get("af_inet6_blocked") is not True
                or net.get("af_packet_blocked") is not True
                or net.get("af_vsock_blocked") is not True
            ):
                errors.append(f"NETWORK_ISOLATION_NOT_VERIFIED:{net}")

    if require_nobody_and_eacces:
        if (
            op.get("uid") != NOBODY_UID
            or op.get("euid") != NOBODY_UID
            or op.get("gid") != NOBODY_GID
            or op.get("egid") != NOBODY_GID
            or op.get("groups") != []
        ):
            errors.append(
                f"WORKER_IDENTITY_NOT_NOBODY:uid={op.get('uid')},gid={op.get('gid')},groups={op.get('groups')}"
            )
        ep = op.get("eacces_probe")
        if not isinstance(ep, dict):
            errors.append("EACCES_PROBE_MISSING")
        elif worker_v5.VAULT_EACCES_PROBE_PATH.exists() or expected_mode == "gpu-live":
            if ep.get("eacces_confirmed") is not True:
                errors.append(f"EACCES_NOT_CONFIRMED:{ep}")

    # Per-cell runtime records exact order & count
    rt_cells = op.get("per_cell_runtime_metrics")
    if not isinstance(rt_cells, list) or len(rt_cells) != 5:
        errors.append(
            f"RUNTIME_CELLS_COUNT_INVALID:{None if not isinstance(rt_cells, list) else len(rt_cells)}"
        )
    else:
        got_rt_ids = [r.get("cell_id") if isinstance(r, dict) else None for r in rt_cells]
        if got_rt_ids != expected_ids:
            errors.append(f"RUNTIME_CELL_IDS_ORDER_MISMATCH:{got_rt_ids}")

    # ========================================================================
    # Strict GPU-Live Raw-Value Independent Recomputation (`Codex #1 §463.2 #3`)
    # ========================================================================
    if expected_mode == "gpu-live":
        if expected_run_id is not None and op.get("run_id") != expected_run_id:
            errors.append(f"RUN_ID_MISMATCH:got={op.get('run_id')!r},expected={expected_run_id!r}")
        if op.get("sentinel_verdict") != "PASS":
            errors.append(f"SENTINEL_VERDICT_NOT_PASS:{op.get('sentinel_verdict')!r}")
        if op.get("exit_code") != 0:
            errors.append(f"WORKER_REPORTED_NONZERO_EXIT_CODE:{op.get('exit_code')!r}")
        if op.get("cells_dispatched") != 5:
            errors.append(f"CELLS_DISPATCHED_NOT_5:{op.get('cells_dispatched')!r}")
        if op.get("first_failure_reason") is not None:
            errors.append(f"NON_NULL_FIRST_FAILURE:{op.get('first_failure_reason')!r}")
        if op.get("first_failure_cell_id") is not None:
            errors.append(f"NON_NULL_FIRST_FAILURE_CELL:{op.get('first_failure_cell_id')!r}")
        if op.get("first_failure_stage") is not None:
            errors.append(f"NON_NULL_FIRST_FAILURE_STAGE:{op.get('first_failure_stage')!r}")

        cln_reasons = op.get("cleanup_failure_reasons")
        if not isinstance(cln_reasons, list) or len(cln_reasons) != 0:
            errors.append(f"CLEANUP_FAILURE_REASONS_NONEMPTY_OR_MISSING:{cln_reasons!r}")
        if op.get("unload_exception") is not None:
            errors.append(f"UNLOAD_EXCEPTION_PRESENT:{op.get('unload_exception')!r}")
        if op.get("final_cleanup_exception") is not None:
            errors.append(f"FINAL_CLEANUP_EXCEPTION_PRESENT:{op.get('final_cleanup_exception')!r}")

        rv = op.get("runtime_versions")
        if not isinstance(rv, dict) or not str(rv.get("torch_version") or "").strip() or not str(rv.get("numpy_version") or "").strip():
            errors.append(f"RUNTIME_VERSIONS_MISSING_OR_EMPTY:{rv!r}")
        elif auth_info is not None:
            if rv.get("torch_version") != auth_info.get("expected_torch_version"):
                errors.append(
                    f"RUNTIME_TORCH_VERSION_MISMATCH:got={rv.get('torch_version')!r},"
                    f"expected={auth_info.get('expected_torch_version')!r}"
                )
            if rv.get("numpy_version") != auth_info.get("expected_numpy_version"):
                errors.append(
                    f"RUNTIME_NUMPY_VERSION_MISMATCH:got={rv.get('numpy_version')!r},"
                    f"expected={auth_info.get('expected_numpy_version')!r}"
                )

        fp32_chk = det.get("fp32_deterministic_checks")
        if not isinstance(fp32_chk, dict) or not fp32_chk or not all(v is True for v in fp32_chk.values()):
            errors.append(f"FP32_DETERMINISTIC_CHECKS_FAILED:{fp32_chk}")

        max_inc_limit = (
            worker_v5.MAX_INCREMENTAL_BYTES
            if auth_info is None
            else int(auth_info["max_incremental_bytes"])
        )
        min_free_limit = (
            worker_v5.MIN_FREE_BYTES
            if auth_info is None
            else int(auth_info["min_free_bytes"])
        )
        margin_limit = (
            worker_v5.DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES
            if auth_info is None
            else int(auth_info["safety_margin_bytes"])
        )
        max_ctx_limit = (
            worker_v5.DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES
            if auth_info is None
            else int(auth_info["max_post_cleanup_context_bytes"])
        )

        # Device identity & mandatory expected_gpu_uuid check
        dev_id = op.get("device_identity")
        if not isinstance(dev_id, dict):
            errors.append("DEVICE_IDENTITY_MISSING")
        else:
            if (
                dev_id.get("device_count") != 1
                or "H800" not in str(dev_id.get("cuda_device_name") or "")
                or "H800" not in str(dev_id.get("smi_gpu_name") or "")
            ):
                errors.append(f"DEVICE_NOT_SINGLE_H800:{dev_id}")
            try:
                worker_v5.normalize_gpu_uuid(dev_id.get("gpu_uuid"))
            except ValueError:
                errors.append(f"DEVICE_INVALID_GPU_UUID:{dev_id.get('gpu_uuid')!r}")
            if auth_info is not None:
                if dev_id.get("gpu_uuid") != auth_info["expected_gpu_uuid"]:
                    errors.append(
                        f"GPU_UUID_MISMATCH:got={dev_id.get('gpu_uuid')},expected={auth_info['expected_gpu_uuid']}"
                    )

        # 1. Admission baseline independent raw-value recomputation
        adm = op.get("admission")
        coex_raw = op.get("external_coexistence_audit")
        b_tot: Optional[int] = None
        b_used: Optional[int] = None
        b_free: Optional[int] = None
        b_smi_free: Optional[int] = None
        b_cuda_free: Optional[int] = None
        b_sum_apps: Optional[int] = None
        b_unattr: Optional[int] = None
        a_max_inc: int = max_inc_limit
        a_min_free: int = min_free_limit
        a_margin: int = margin_limit
        a_min_headroom: int = worker_v5.MIN_REQUIRED_MODEL_HEADROOM_BYTES
        rec_base_eff: Optional[int] = None
        rec_base_hard: Optional[int] = None
        rec_sync_eff: Optional[int] = None
        rec_sync_hard: Optional[int] = None
        dev_uuid_norm: Optional[str] = None
        if isinstance(dev_id, dict):
            try:
                dev_uuid_norm = worker_v5.normalize_gpu_uuid(dev_id.get("gpu_uuid"))
            except ValueError:
                dev_uuid_norm = None

        if not isinstance(adm, dict) or adm.get("admitted") is not True:
            errors.append(f"ADMISSION_NOT_ADMITTED:{adm}")
        else:
            try:
                b_tot = worker_v5.require_nonneg_int(
                    adm.get("baseline_total_bytes"), "baseline_total_bytes"
                )
                b_used = worker_v5.require_nonneg_int(
                    adm.get("baseline_used_bytes"), "baseline_used_bytes"
                )
                b_free = worker_v5.require_nonneg_int(
                    adm.get("baseline_free_bytes"), "baseline_free_bytes"
                )
                b_smi_free = worker_v5.require_nonneg_int(
                    adm.get("baseline_smi_free_bytes"), "baseline_smi_free_bytes"
                )
                b_cuda_free = worker_v5.require_nonneg_int(
                    adm.get("baseline_cuda_free_bytes"), "baseline_cuda_free_bytes"
                )
                b_sum_apps = worker_v5.require_nonneg_int(
                    adm.get("baseline_sum_apps_used_bytes"), "baseline_sum_apps_used_bytes"
                )
                b_unattr = worker_v5.require_int(
                    adm.get("baseline_unattributed_used_bytes"),
                    "baseline_unattributed_used_bytes",
                )
                a_max_inc = worker_v5.require_nonneg_int(
                    adm.get("max_incremental_bytes"), "max_incremental_bytes"
                )
                a_min_free = worker_v5.require_nonneg_int(
                    adm.get("min_free_bytes"), "min_free_bytes"
                )
                a_margin = worker_v5.require_nonneg_int(
                    adm.get("safety_margin_bytes"), "safety_margin_bytes"
                )
                a_min_headroom = worker_v5.require_nonneg_int(
                    adm.get("min_required_model_headroom_bytes"),
                    "min_required_model_headroom_bytes",
                )
                rep_avail = adm.get("available_above_floor_bytes")
                rep_hard = adm.get("hard_incremental_cap_bytes")
                rep_eff = adm.get("effective_total_incremental_cap_bytes")
                rep_base_hard = adm.get("baseline_hard_incremental_cap_bytes")
                rep_base_eff = adm.get("baseline_effective_cap_bytes")

                if b_tot <= 0:
                    errors.append(f"ADMISSION_NONPOSITIVE_BASELINE_TOTAL:{b_tot}")
                if b_used > b_tot:
                    errors.append(f"ADMISSION_BASELINE_USED_EXCEEDS_TOTAL:{b_used}>{b_tot}")
                if b_free > b_tot:
                    errors.append(f"ADMISSION_BASELINE_FREE_EXCEEDS_TOTAL:{b_free}>{b_tot}")
                if b_free != min(b_smi_free, b_cuda_free):
                    errors.append(
                        f"ADMISSION_BASELINE_FREE_MIN_MISMATCH:"
                        f"free={b_free},smi={b_smi_free},cuda={b_cuda_free}"
                    )
                if b_unattr != (b_used - b_sum_apps):
                    errors.append(
                        f"ADMISSION_BASELINE_UNATTRIBUTED_MISMATCH:"
                        f"reported={b_unattr},recomputed={b_used - b_sum_apps}"
                    )
                if isinstance(coex_raw, dict) and isinstance(coex_raw.get("initial_snapshot"), dict):
                    init_snap_raw = coex_raw["initial_snapshot"]
                    if isinstance(init_snap_raw.get("gpu_used_bytes"), int) and not isinstance(
                        init_snap_raw.get("gpu_used_bytes"), bool
                    ):
                        if init_snap_raw["gpu_used_bytes"] != b_used:
                            errors.append(
                                f"ADMISSION_INITIAL_SNAPSHOT_USED_MISMATCH:"
                                f"adm={b_used},snap={init_snap_raw['gpu_used_bytes']}"
                            )
                    if isinstance(init_snap_raw.get("gpu_free_bytes"), int) and not isinstance(
                        init_snap_raw.get("gpu_free_bytes"), bool
                    ):
                        if init_snap_raw["gpu_free_bytes"] != b_smi_free:
                            errors.append(
                                f"ADMISSION_INITIAL_SNAPSHOT_FREE_MISMATCH:"
                                f"adm={b_smi_free},snap={init_snap_raw['gpu_free_bytes']}"
                            )
                    if isinstance(init_snap_raw.get("apps"), list):
                        snap_apps_sum = sum(
                            worker_v5.require_nonneg_int(a.get("used_bytes"), "snap_app_used_bytes")
                            for a in init_snap_raw["apps"]
                            if isinstance(a, dict)
                            and (
                                dev_uuid_norm is None
                                or worker_v5.normalize_gpu_uuid(a.get("gpu_uuid")) == dev_uuid_norm
                            )
                        )
                        if snap_apps_sum != b_sum_apps:
                            errors.append(
                                f"ADMISSION_INITIAL_SNAPSHOT_SUM_APPS_MISMATCH:"
                                f"adm={b_sum_apps},snap={snap_apps_sum}"
                            )

                if a_max_inc <= 0 or a_max_inc > max_inc_limit:
                    errors.append(f"ADMISSION_MAX_INC_INVALID:{a_max_inc},limit={max_inc_limit}")
                if a_min_free < min_free_limit:
                    errors.append(f"ADMISSION_MIN_FREE_BELOW_LIMIT:{a_min_free}<{min_free_limit}")
                if a_margin < margin_limit:
                    errors.append(f"ADMISSION_MARGIN_BELOW_LIMIT:{a_margin}<{margin_limit}")
                if a_min_headroom < worker_v5.MIN_REQUIRED_MODEL_HEADROOM_BYTES:
                    errors.append(f"ADMISSION_HEADROOM_LIMIT_TOO_LOW:{a_min_headroom}")
                if b_free < a_min_free + a_margin:
                    errors.append(
                        f"ADMISSION_BASELINE_FREE_BELOW_FLOOR_PLUS_MARGIN:"
                        f"{b_free}<{a_min_free}+{a_margin}"
                    )

                rec_avail = b_free - a_min_free
                rec_base_hard = min(a_max_inc, rec_avail)
                rec_base_eff = rec_base_hard - a_margin

                if isinstance(rep_avail, bool) or rep_avail != rec_avail:
                    errors.append(
                        f"ADMISSION_AVAIL_RECOMPUTE_MISMATCH:reported={rep_avail!r},recomputed={rec_avail}"
                    )
                if isinstance(rep_hard, bool) or rep_hard != rec_base_hard:
                    errors.append(
                        f"ADMISSION_HARD_CAP_RECOMPUTE_MISMATCH:reported={rep_hard!r},recomputed={rec_base_hard}"
                    )
                if isinstance(rep_eff, bool) or rep_eff != rec_base_eff:
                    errors.append(
                        f"ADMISSION_EFF_CAP_RECOMPUTE_MISMATCH:reported={rep_eff!r},recomputed={rec_base_eff}"
                    )
                if isinstance(rep_base_hard, bool) or rep_base_hard != rec_base_hard:
                    errors.append(
                        f"ADMISSION_BASELINE_HARD_CAP_MISMATCH:reported={rep_base_hard!r},recomputed={rec_base_hard}"
                    )
                if isinstance(rep_base_eff, bool) or rep_base_eff != rec_base_eff:
                    errors.append(
                        f"ADMISSION_BASELINE_EFF_CAP_MISMATCH:reported={rep_base_eff!r},recomputed={rec_base_eff}"
                    )
                if rec_base_eff <= 0 or rec_base_eff < a_min_headroom:
                    errors.append(
                        f"ADMISSION_EFF_CAP_BELOW_HEADROOM:{rec_base_eff}<{a_min_headroom}"
                    )
                if rec_base_eff > max_inc_limit or rec_base_hard > max_inc_limit:
                    errors.append(
                        f"ADMISSION_CAP_EXCEEDS_MAX:eff={rec_base_eff},hard={rec_base_hard},limit={max_inc_limit}"
                    )
            except ValueError as exc:
                errors.append(f"ADMISSION_BAD_RAW_BYTES:{exc}")

        # 1b. Pre-load initial monitor gate, exact whole-GPU reconciliation, &
        #     synchronized stricter cap + allocator check (`Codex #1 §467.2` + `§465.2 #1`)
        img = op.get("initial_monitor_gate")
        if not isinstance(img, dict) or len(img) == 0:
            errors.append("INITIAL_MONITOR_GATE_MISSING_OR_EMPTY")
        else:
            if img.get("checked_before_model_load") is not True:
                errors.append("INITIAL_MONITOR_GATE_NOT_CHECKED_BEFORE_LOAD")
            if img.get("checked_before_allocator_cap") is not True:
                errors.append("INITIAL_MONITOR_GATE_NOT_CHECKED_BEFORE_ALLOCATOR_CAP")
            if img.get("initial_sample_received") is not True:
                errors.append("INITIAL_MONITOR_GATE_SAMPLE_NOT_RECEIVED")
            if img.get("initial_sample_timed_out") is not False:
                errors.append("INITIAL_MONITOR_GATE_TIMED_OUT")
            if img.get("gate_passed") is not True:
                errors.append("INITIAL_MONITOR_GATE_NOT_PASSED")
            if img.get("initial_external_non_interference_ok") is not True:
                errors.append("INITIAL_MONITOR_GATE_EXTERNAL_CHANGED")
            if img.get("whole_gpu_reconciled_ok") is not True:
                errors.append("INITIAL_MONITOR_GATE_WHOLE_GPU_NOT_RECONCILED")
            img_vsc = img.get("valid_sample_count_at_gate")
            if isinstance(img_vsc, bool) or not isinstance(img_vsc, int) or img_vsc < 1:
                errors.append(f"INITIAL_MONITOR_GATE_VALID_SAMPLES_LT_1:{img_vsc!r}")
            img_tec = img.get("telemetry_error_count_at_gate")
            if isinstance(img_tec, bool) or not isinstance(img_tec, int) or img_tec != 0:
                errors.append(f"INITIAL_MONITOR_GATE_TELEMETRY_ERRORS:{img_tec!r}")
            if img.get("first_violation_at_gate") is not None:
                errors.append(f"INITIAL_MONITOR_GATE_VIOLATION_PRESENT:{img.get('first_violation_at_gate')}")
            if img.get("failure_reasons") != []:
                errors.append(f"INITIAL_MONITOR_GATE_FAILURE_REASONS_NONEMPTY:{img.get('failure_reasons')!r}")

            try:
                img_free = worker_v5.require_nonneg_int(
                    img.get("initial_gpu_free_bytes"), "initial_gpu_free_bytes"
                )
                img_used = worker_v5.require_nonneg_int(
                    img.get("initial_gpu_used_bytes"), "initial_gpu_used_bytes"
                )
                img_tot = worker_v5.require_nonneg_int(
                    img.get("initial_gpu_total_bytes"), "initial_gpu_total_bytes"
                )
                img_sum_apps = worker_v5.require_nonneg_int(
                    img.get("init_sum_apps_used_bytes"), "init_sum_apps_used_bytes"
                )
                cuda_pre_free = worker_v5.require_nonneg_int(
                    img.get("pre_load_cuda_free_bytes"), "pre_load_cuda_free_bytes"
                )
                rep_used_delta = worker_v5.require_int(
                    img.get("init_gpu_used_delta_bytes"), "init_gpu_used_delta_bytes"
                )
                rep_free_delta = worker_v5.require_int(
                    img.get("init_gpu_free_delta_bytes"), "init_gpu_free_delta_bytes"
                )
                rep_init_unattr = worker_v5.require_int(
                    img.get("init_unattributed_used_bytes"), "init_unattributed_used_bytes"
                )
                rep_unattr_delta = worker_v5.require_int(
                    img.get("init_unattributed_delta_bytes"), "init_unattributed_delta_bytes"
                )

                if b_tot is not None and img_free > b_tot:
                    errors.append(f"INITIAL_MONITOR_GATE_FREE_EXCEEDS_TOTAL:{img_free}>{b_tot}")
                if b_tot is not None and img_used > b_tot:
                    errors.append(f"INITIAL_MONITOR_GATE_USED_EXCEEDS_TOTAL:{img_used}>{b_tot}")
                if b_tot is not None and img_tot < b_tot:
                    errors.append(f"INITIAL_MONITOR_GATE_TOTAL_BELOW_BASELINE:{img_tot}<{b_tot}")
                if b_tot is not None and cuda_pre_free > b_tot:
                    errors.append(f"PRE_LOAD_CUDA_FREE_EXCEEDS_TOTAL:{cuda_pre_free}>{b_tot}")

                # Independent whole-GPU reconciliation recomputation (`Codex #1 §467.2`)
                if b_used is not None:
                    recomp_used_delta = img_used - b_used
                    if rep_used_delta != recomp_used_delta:
                        errors.append(
                            f"INITIAL_MONITOR_GATE_USED_DELTA_MISMATCH:"
                            f"reported={rep_used_delta},recomputed={recomp_used_delta}"
                        )
                    if recomp_used_delta != 0:
                        errors.append(
                            f"INITIAL_MONITOR_GATE_USED_DELTA_NONZERO:{recomp_used_delta}"
                        )
                if b_smi_free is not None:
                    recomp_free_delta = img_free - b_smi_free
                    if rep_free_delta != recomp_free_delta:
                        errors.append(
                            f"INITIAL_MONITOR_GATE_FREE_DELTA_MISMATCH:"
                            f"reported={rep_free_delta},recomputed={recomp_free_delta}"
                        )
                    if recomp_free_delta < 0:
                        errors.append(
                            f"INITIAL_MONITOR_GATE_FREE_DELTA_NEGATIVE:{recomp_free_delta}"
                        )
                recomp_init_unattr = img_used - img_sum_apps
                if rep_init_unattr != recomp_init_unattr:
                    errors.append(
                        f"INITIAL_MONITOR_GATE_UNATTRIBUTED_MISMATCH:"
                        f"reported={rep_init_unattr},recomputed={recomp_init_unattr}"
                    )
                if b_unattr is not None:
                    recomp_unattr_delta = recomp_init_unattr - b_unattr
                    if rep_unattr_delta != recomp_unattr_delta:
                        errors.append(
                            f"INITIAL_MONITOR_GATE_UNATTRIBUTED_DELTA_MISMATCH:"
                            f"reported={rep_unattr_delta},recomputed={recomp_unattr_delta}"
                        )
                    if recomp_unattr_delta != 0:
                        errors.append(
                            f"INITIAL_MONITOR_GATE_UNATTRIBUTED_DELTA_NONZERO:{recomp_unattr_delta}"
                        )

                if img_free < a_min_free + a_margin:
                    errors.append(
                        f"INITIAL_MONITOR_GATE_FREE_BELOW_FLOOR_PLUS_MARGIN:{img_free}<{a_min_free}+{a_margin}"
                    )
                if cuda_pre_free < a_min_free + a_margin:
                    errors.append(
                        f"PRE_LOAD_CUDA_FREE_BELOW_FLOOR_PLUS_MARGIN:{cuda_pre_free}<{a_min_free}+{a_margin}"
                    )

                recomp_init_hard = min(a_max_inc, img_free - a_min_free)
                recomp_init_eff = recomp_init_hard - a_margin
                if recomp_init_eff < a_min_headroom:
                    errors.append(
                        f"INITIAL_MONITOR_GATE_HEADROOM_BELOW_MIN:{recomp_init_eff}<{a_min_headroom}"
                    )

                recomp_cuda_hard = min(a_max_inc, cuda_pre_free - a_min_free)
                recomp_cuda_eff = recomp_cuda_hard - a_margin
                if recomp_cuda_eff < a_min_headroom:
                    errors.append(
                        f"PRE_LOAD_CUDA_HEADROOM_BELOW_MIN:{recomp_cuda_eff}<{a_min_headroom}"
                    )

                if rec_base_hard is not None and rec_base_eff is not None and b_free is not None:
                    recomp_eff_free_before_load = min(b_free, img_free, cuda_pre_free)
                    rec_sync_hard = min(rec_base_hard, recomp_init_hard, recomp_cuda_hard)
                    rec_sync_eff = min(rec_base_eff, recomp_init_eff, recomp_cuda_eff)

                    if rec_sync_eff > rec_base_eff or rec_sync_hard > rec_base_hard:
                        errors.append(
                            f"SYNCHRONIZED_CAP_RAISED_ABOVE_BASELINE:"
                            f"sync_eff={rec_sync_eff},base_eff={rec_base_eff}"
                        )
                    if rec_sync_eff <= 0 or rec_sync_eff < a_min_headroom:
                        errors.append(
                            f"SYNCHRONIZED_EFF_CAP_BELOW_HEADROOM:{rec_sync_eff}<{a_min_headroom}"
                        )
                    if rec_sync_eff > max_inc_limit or rec_sync_hard > max_inc_limit:
                        errors.append(
                            f"SYNCHRONIZED_CAP_EXCEEDS_MAX:"
                            f"eff={rec_sync_eff},hard={rec_sync_hard},limit={max_inc_limit}"
                        )

                    for container_lbl, container in (("initial_monitor_gate", img), ("admission", adm)):
                        if not isinstance(container, dict):
                            continue
                        checks_int_exact = (
                            ("init_hard_incremental_cap_bytes", recomp_init_hard, "INIT_HARD_CAP_MISMATCH"),
                            ("init_effective_cap_bytes", recomp_init_eff, "INIT_EFF_CAP_MISMATCH"),
                            ("cuda_pre_load_hard_cap_bytes", recomp_cuda_hard, "CUDA_PRE_LOAD_HARD_CAP_MISMATCH"),
                            ("cuda_pre_load_effective_cap_bytes", recomp_cuda_eff, "CUDA_PRE_LOAD_EFF_CAP_MISMATCH"),
                            ("effective_free_before_load_bytes", recomp_eff_free_before_load, "EFFECTIVE_FREE_BEFORE_LOAD_MISMATCH"),
                            ("synchronized_hard_incremental_cap_bytes", rec_sync_hard, "SYNCHRONIZED_HARD_CAP_MISMATCH"),
                            ("synchronized_effective_cap_bytes", rec_sync_eff, "SYNCHRONIZED_EFF_CAP_MISMATCH"),
                            ("monitor_synchronized_effective_cap_bytes", rec_sync_eff, "MONITOR_SYNC_CAP_FIELD_MISMATCH"),
                            ("checkpoints_synchronized_effective_cap_bytes", rec_sync_eff, "CHECKPOINTS_SYNC_CAP_FIELD_MISMATCH"),
                        )
                        for fkey, exp_v, err_tag in checks_int_exact:
                            got_v = container.get(fkey)
                            if isinstance(got_v, bool) or got_v != exp_v:
                                errors.append(
                                    f"{err_tag}:{container_lbl}:{fkey}:reported={got_v!r},recomputed={exp_v}"
                                )
                        if container.get("allocator_cap_set_after_initial_monitor") is not True:
                            errors.append(f"ALLOCATOR_CAP_NOT_SET_AFTER_INITIAL_MONITOR:{container_lbl}")
                        if (
                            isinstance(container.get("allocator_cap_calls"), bool)
                            or container.get("allocator_cap_calls") != 1
                        ):
                            errors.append(
                                f"ALLOCATOR_CAP_CALLS_NOT_1:{container_lbl}:{container.get('allocator_cap_calls')!r}"
                            )
                        if b_tot is not None and b_tot > 0:
                            exp_applied_frac = rec_sync_eff / float(b_tot)
                            got_applied_frac = container.get("applied_memory_fraction")
                            if (
                                isinstance(got_applied_frac, bool)
                                or not isinstance(got_applied_frac, (int, float))
                                or not math.isfinite(float(got_applied_frac))
                                or abs(float(got_applied_frac) - exp_applied_frac) > 1e-12
                            ):
                                errors.append(
                                    f"APPLIED_MEMORY_FRACTION_MISMATCH:{container_lbl}:"
                                    f"reported={got_applied_frac!r},expected={exp_applied_frac!r}"
                                )
                            else:
                                exp_approx = int(round(float(got_applied_frac) * b_tot))
                                got_approx = container.get("applied_memory_fraction_bytes_approx")
                                if isinstance(got_approx, bool) or got_approx != exp_approx:
                                    errors.append(
                                        f"APPLIED_MEMORY_FRACTION_BYTES_APPROX_MISMATCH:{container_lbl}:"
                                        f"reported={got_approx!r},expected={exp_approx}"
                                    )
                    if isinstance(adm, dict):
                        if adm.get("init_gpu_used_delta_bytes") != 0:
                            errors.append(
                                f"ADMISSION_INIT_USED_DELTA_NONZERO:{adm.get('init_gpu_used_delta_bytes')!r}"
                            )
                        if adm.get("init_unattributed_delta_bytes") != 0:
                            errors.append(
                                f"ADMISSION_INIT_UNATTRIBUTED_DELTA_NONZERO:{adm.get('init_unattributed_delta_bytes')!r}"
                            )
                        if b_smi_free is not None and adm.get("init_gpu_free_delta_bytes") != (img_free - b_smi_free):
                            errors.append(
                                f"ADMISSION_INIT_FREE_DELTA_MISMATCH:{adm.get('init_gpu_free_delta_bytes')!r}"
                            )
                        if b_tot is not None and b_tot > 0:
                            rep_frac = adm.get("per_process_memory_fraction")
                            exp_frac_r8 = round(rec_sync_eff / float(b_tot), 8)
                            if (
                                isinstance(rep_frac, bool)
                                or not isinstance(rep_frac, (int, float))
                                or not math.isfinite(float(rep_frac))
                                or abs(float(rep_frac) - exp_frac_r8) > 1e-6
                            ):
                                errors.append(
                                    f"ADMISSION_MEMORY_FRACTION_MISMATCH:reported={rep_frac!r},expected={exp_frac_r8}"
                                )
            except ValueError as exc:
                errors.append(f"INITIAL_MONITOR_GATE_BAD_BYTES:{exc}")

        rec_eff = rec_sync_eff if rec_sync_eff is not None else rec_base_eff
        rec_hard = rec_sync_hard if rec_sync_hard is not None else rec_base_hard

        # Independent running high-water accumulators across ALL raw observations
        recomp_peak_alloc: int = 0
        recomp_peak_res: int = 0
        recomp_peak_self_smi: int = 0
        recomp_peak_gpu_used: int = 0
        recomp_peak_total_inc: int = 0
        recomp_min_free: Optional[int] = None
        recomp_records_count: int = 0

        def _audit_vram_checkpoint(
            label: str,
            ckpt: Any,
            *,
            require_positive_self_smi: bool,
            require_sync_cap: bool = True,
        ) -> Optional[Dict[str, int]]:
            nonlocal recomp_peak_alloc, recomp_peak_res, recomp_peak_self_smi
            nonlocal recomp_peak_gpu_used, recomp_peak_total_inc, recomp_min_free
            nonlocal recomp_records_count

            if not isinstance(ckpt, dict):
                errors.append(f"CHECKPOINT_MISSING_OR_NOT_DICT:{label}")
                return None
            if ckpt.get("passed") is not True:
                errors.append(f"CHECKPOINT_NOT_PASSED:{label}")
            if ckpt.get("oom_triggered") is not False:
                errors.append(f"CHECKPOINT_OOM_TRIGGERED:{label}")
            br = ckpt.get("breach_reasons")
            if not isinstance(br, list) or len(br) != 0:
                errors.append(f"CHECKPOINT_BREACH_REASONS_NONEMPTY:{label}:{br!r}")

            try:
                alloc_b = worker_v5.require_nonneg_int(ckpt.get("allocated_bytes"), "allocated_bytes")
                res_b = worker_v5.require_nonneg_int(ckpt.get("reserved_bytes"), "reserved_bytes")
                peak_res_b = worker_v5.require_nonneg_int(
                    ckpt.get("peak_reserved_bytes"), "peak_reserved_bytes"
                )
                free_b = worker_v5.require_nonneg_int(ckpt.get("free_bytes"), "free_bytes")
                tot_b = worker_v5.require_nonneg_int(ckpt.get("total_bytes"), "total_bytes")
                gpu_used_b = worker_v5.require_nonneg_int(
                    ckpt.get("gpu_used_bytes"), "gpu_used_bytes"
                )
                base_used_b = worker_v5.require_nonneg_int(
                    ckpt.get("baseline_used_bytes"), "baseline_used_bytes"
                )
                gpu_delta_b = worker_v5.require_nonneg_int(
                    ckpt.get("gpu_delta_used_bytes"), "gpu_delta_used_bytes"
                )
                total_inc_b = worker_v5.require_nonneg_int(
                    ckpt.get("total_incremental_used_bytes"), "total_incremental_used_bytes"
                )
                ckpt_eff_cap = worker_v5.require_nonneg_int(
                    ckpt.get("effective_cap_bytes"), "effective_cap_bytes"
                )
                ckpt_hard_cap = worker_v5.require_nonneg_int(
                    ckpt.get("hard_incremental_cap_bytes"), "hard_incremental_cap_bytes"
                )
            except ValueError as exc:
                errors.append(f"CHECKPOINT_BAD_INT_BYTES:{label}:{exc}")
                return None

            if require_sync_cap:
                if rec_eff is not None and ckpt_eff_cap != rec_eff:
                    errors.append(
                        f"CHECKPOINT_EFFECTIVE_CAP_MISMATCH:{label}:"
                        f"reported={ckpt_eff_cap},synchronized={rec_eff}"
                    )
                if rec_hard is not None and ckpt_hard_cap != rec_hard:
                    errors.append(
                        f"CHECKPOINT_HARD_CAP_MISMATCH:{label}:"
                        f"reported={ckpt_hard_cap},synchronized={rec_hard}"
                    )
            else:
                if rec_base_eff is not None and ckpt_eff_cap != rec_base_eff:
                    errors.append(
                        f"CHECKPOINT_BASELINE_EFFECTIVE_CAP_MISMATCH:{label}:"
                        f"reported={ckpt_eff_cap},baseline={rec_base_eff}"
                    )

            if tot_b <= 0 or (b_tot is not None and tot_b != b_tot):
                errors.append(f"CHECKPOINT_TOTAL_BYTES_MISMATCH:{label}:{tot_b}!={b_tot}")
            if b_used is not None and base_used_b != b_used:
                errors.append(f"CHECKPOINT_BASELINE_USED_MISMATCH:{label}:{base_used_b}!={b_used}")
            if alloc_b > res_b:
                errors.append(f"CHECKPOINT_ALLOC_EXCEEDS_RESERVED:{label}:{alloc_b}>{res_b}")
            if res_b > peak_res_b:
                errors.append(f"CHECKPOINT_RESERVED_EXCEEDS_PEAK:{label}:{res_b}>{peak_res_b}")

            if rec_eff is not None and peak_res_b > rec_eff:
                errors.append(f"STAGE_PEAK_EXCEEDS_EFF_CAP:{label}:{peak_res_b}>{rec_eff}")
            if peak_res_b > max_inc_limit:
                errors.append(f"STAGE_PEAK_EXCEEDS_MAX:{label}:{peak_res_b}>{max_inc_limit}")
            if rec_eff is not None and res_b > rec_eff:
                errors.append(f"STAGE_RESERVED_EXCEEDS_EFF_CAP:{label}:{res_b}>{rec_eff}")
            if free_b < a_min_free or free_b < min_free_limit:
                errors.append(
                    f"STAGE_FREE_BELOW_MIN:{label}:{free_b}<{max(a_min_free, min_free_limit)}"
                )

            self_smi_raw = ckpt.get("self_smi_bytes")
            must_have_self = bool(require_positive_self_smi or alloc_b > 0 or res_b > 0)
            if must_have_self:
                if isinstance(self_smi_raw, bool) or not isinstance(self_smi_raw, int) or self_smi_raw <= 0:
                    errors.append(f"STAGE_SELF_SMI_UNATTRIBUTED:{label}:{self_smi_raw!r}")
                    self_smi_calc = 0
                else:
                    self_smi_calc = self_smi_raw
                    if ckpt.get("self_attribution_ok") is not True:
                        errors.append(f"STAGE_SELF_ATTRIBUTION_FLAG_NOT_TRUE:{label}")
                    if rec_eff is not None and self_smi_calc > rec_eff:
                        errors.append(
                            f"STAGE_SELF_SMI_EXCEEDS_EFF_CAP:{label}:{self_smi_calc}>{rec_eff}"
                        )
                    if self_smi_calc > max_inc_limit:
                        errors.append(
                            f"STAGE_SELF_SMI_EXCEEDS_MAX:{label}:{self_smi_calc}>{max_inc_limit}"
                        )
            else:
                if self_smi_raw is None:
                    self_smi_calc = 0
                elif isinstance(self_smi_raw, bool) or not isinstance(self_smi_raw, int) or self_smi_raw < 0:
                    errors.append(f"STAGE_SELF_SMI_INVALID:{label}:{self_smi_raw!r}")
                    self_smi_calc = 0
                else:
                    self_smi_calc = self_smi_raw
                    if rec_eff is not None and self_smi_calc > rec_eff:
                        errors.append(
                            f"STAGE_SELF_SMI_EXCEEDS_EFF_CAP:{label}:{self_smi_calc}>{rec_eff}"
                        )

            exp_gpu_delta = max(0, gpu_used_b - base_used_b)
            if gpu_delta_b != exp_gpu_delta:
                errors.append(
                    f"STAGE_GPU_DELTA_MISMATCH:{label}:reported={gpu_delta_b},recomputed={exp_gpu_delta}"
                )
            if rec_eff is not None and exp_gpu_delta > rec_eff:
                errors.append(
                    f"STAGE_GPU_DELTA_EXCEEDS_EFF_CAP:{label}:{exp_gpu_delta}>{rec_eff}"
                )

            exp_total_inc = max(peak_res_b, self_smi_calc, exp_gpu_delta)
            if total_inc_b != exp_total_inc:
                errors.append(
                    f"STAGE_TOTAL_INCREMENTAL_MISMATCH:{label}:"
                    f"reported={total_inc_b},recomputed={exp_total_inc}"
                )
            if rec_eff is not None and exp_total_inc > rec_eff:
                errors.append(
                    f"STAGE_INC_EXCEEDS_EFF_CAP:{label}:{exp_total_inc}>{rec_eff}"
                )
            if rec_hard is not None and exp_total_inc > rec_hard:
                errors.append(
                    f"STAGE_INC_EXCEEDS_HARD_CAP:{label}:{exp_total_inc}>{rec_hard}"
                )
            if exp_total_inc > max_inc_limit:
                errors.append(f"STAGE_INC_EXCEEDS_MAX:{label}:{exp_total_inc}>{max_inc_limit}")

            recomp_peak_alloc = max(recomp_peak_alloc, alloc_b)
            recomp_peak_res = max(recomp_peak_res, peak_res_b)
            recomp_peak_self_smi = max(recomp_peak_self_smi, self_smi_calc)
            recomp_peak_gpu_used = max(recomp_peak_gpu_used, gpu_used_b)
            recomp_peak_total_inc = max(recomp_peak_total_inc, exp_total_inc)
            recomp_min_free = free_b if recomp_min_free is None else min(recomp_min_free, free_b)
            recomp_records_count += 1

            return {
                "allocated_bytes": alloc_b,
                "reserved_bytes": res_b,
                "peak_reserved_bytes": peak_res_b,
                "free_bytes": free_b,
                "total_bytes": tot_b,
                "gpu_used_bytes": gpu_used_b,
                "self_smi_bytes": self_smi_calc,
                "total_incremental_used_bytes": exp_total_inc,
            }

        # 2. Pre-load baseline + post_load checkpoint + all 5 cells x all 6 checkpoints
        pre_audited = _audit_vram_checkpoint(
            "pre_load_baseline",
            op.get("pre_load_baseline"),
            require_positive_self_smi=False,
            require_sync_cap=False,
        )
        if pre_audited is not None:
            if b_free is not None and pre_audited["free_bytes"] != b_free:
                errors.append(
                    f"PRE_LOAD_FREE_ADMISSION_MISMATCH:{pre_audited['free_bytes']}!={b_free}"
                )
            if b_used is not None and pre_audited["gpu_used_bytes"] != b_used:
                errors.append(
                    f"PRE_LOAD_USED_ADMISSION_MISMATCH:{pre_audited['gpu_used_bytes']}!={b_used}"
                )
        _audit_vram_checkpoint(
            "post_load",
            op.get("post_load_checkpoint"),
            require_positive_self_smi=True,
            require_sync_cap=True,
        )

        if isinstance(rt_cells, list):
            for rec in rt_cells:
                if not isinstance(rec, dict):
                    errors.append("RUNTIME_CELL_NOT_DICT")
                    continue
                cid = str(rec.get("cell_id"))
                if rec.get("status") != worker_v5.STATUS_PASS_WITHIN_CAP_BYTES:
                    errors.append(f"CELL_STATUS_NOT_PASS:{cid}:{rec.get('status')!r}")
                if rec.get("all_outputs_finite") is not True:
                    errors.append(f"CELL_OUTPUTS_NOT_FINITE:{cid}")
                if rec.get("n_decoys_scored") != worker_v5.POOL_TOTAL_DECOYS:
                    errors.append(f"CELL_DECOYS_MISMATCH:{cid}:{rec.get('n_decoys_scored')!r}")
                if rec.get("gpu_occupier_non_interference_ok") is not True:
                    errors.append(f"CELL_COEXISTENCE_FAILED:{cid}")

                stages = rec.get("stage_vram_checkpoints")
                if not isinstance(stages, dict):
                    errors.append(f"CELL_STAGES_MISSING:{cid}")
                else:
                    if set(stages.keys()) != set(worker_v5.REQUIRED_ALL_CELL_CHECKPOINTS):
                        errors.append(
                            f"CELL_STAGE_KEYS_MISMATCH:{cid}:{sorted(stages.keys())}"
                        )
                    conf_audited: Optional[Dict[str, int]] = None
                    for st_name in worker_v5.REQUIRED_ALL_CELL_CHECKPOINTS:
                        st_obj = stages.get(st_name)
                        audited = _audit_vram_checkpoint(
                            f"{cid}:{st_name}",
                            st_obj,
                            require_positive_self_smi=True,
                            require_sync_cap=True,
                        )
                        if st_name == "confidence_head":
                            conf_audited = audited
                    # Verify cell-level summary fields match confidence_head raw values
                    if conf_audited is not None:
                        for fkey, exp_v in conf_audited.items():
                            got_v = rec.get(fkey)
                            if isinstance(got_v, bool) or got_v != exp_v:
                                errors.append(
                                    f"CELL_SUMMARY_MISMATCH:{cid}:{fkey}:got={got_v!r},expected={exp_v}"
                                )

        if op.get("model_load_calls") != 1:
            errors.append(f"MODEL_LOAD_CALLS_NOT_1:{op.get('model_load_calls')!r}")

        # 3. Background monitor full independent verification (`§467.2` + `§465.2 #2`)
        mon = op.get("background_monitor")
        if not isinstance(mon, dict) or len(mon) == 0:
            errors.append("BACKGROUND_MONITOR_MISSING_OR_EMPTY")
        else:
            if mon.get("monitor_thread_started") is not True:
                errors.append("MONITOR_THREAD_NOT_STARTED")
            if mon.get("monitor_thread_exited_cleanly") is not True:
                errors.append("MONITOR_THREAD_NOT_EXITED_CLEANLY")
            if mon.get("discrete_polling_samples_not_continuous_peak") is not True:
                errors.append("MONITOR_DISCRETE_POLLING_DISCLAIMER_MISSING")
            if mon.get("initial_sample_received") is not True:
                errors.append("MONITOR_INITIAL_SAMPLE_NOT_RECEIVED")
            if mon.get("initial_sample_timed_out") is not False:
                errors.append("MONITOR_INITIAL_SAMPLE_TIMED_OUT")
            if rec_eff is not None and (
                isinstance(mon.get("effective_cap_bytes"), bool)
                or mon.get("effective_cap_bytes") != rec_eff
            ):
                errors.append(
                    f"MONITOR_EFFECTIVE_CAP_MISMATCH:"
                    f"reported={mon.get('effective_cap_bytes')!r},synchronized={rec_eff}"
                )
            if rec_hard is not None and (
                isinstance(mon.get("hard_incremental_cap_bytes"), bool)
                or mon.get("hard_incremental_cap_bytes") != rec_hard
            ):
                errors.append(
                    f"MONITOR_HARD_CAP_MISMATCH:"
                    f"reported={mon.get('hard_incremental_cap_bytes')!r},synchronized={rec_hard}"
                )

            pre_cnt = mon.get("pre_load_sample_count")
            act_cnt = mon.get("active_phase_sample_count")
            post_cnt = mon.get("post_cleanup_sample_count")
            miss_cnt = mon.get("active_self_missing_count")
            vsc = mon.get("valid_sample_count")
            tec = mon.get("telemetry_error_count")

            if isinstance(pre_cnt, bool) or not isinstance(pre_cnt, int) or pre_cnt < 1:
                errors.append(f"MONITOR_PRE_LOAD_SAMPLE_COUNT_LT_1:{pre_cnt!r}")
            if isinstance(act_cnt, bool) or not isinstance(act_cnt, int) or act_cnt < 1:
                errors.append(f"MONITOR_ACTIVE_PHASE_SAMPLE_COUNT_LT_1:{act_cnt!r}")
            if isinstance(post_cnt, bool) or not isinstance(post_cnt, int) or post_cnt < 1:
                errors.append(f"MONITOR_POST_CLEANUP_SAMPLE_COUNT_LT_1:{post_cnt!r}")
            if isinstance(miss_cnt, bool) or not isinstance(miss_cnt, int) or miss_cnt != 0:
                errors.append(f"MONITOR_ACTIVE_SELF_MISSING_COUNT_NONZERO:{miss_cnt!r}")
            if isinstance(vsc, bool) or not isinstance(vsc, int) or vsc < 2:
                errors.append(f"MONITOR_VALID_SAMPLE_COUNT_LT_2:{vsc!r}")
            if isinstance(tec, bool) or not isinstance(tec, int) or tec != 0:
                errors.append(f"MONITOR_TELEMETRY_ERROR_COUNT_NONZERO:{tec!r}")
            if (
                all(
                    isinstance(x, int) and not isinstance(x, bool)
                    for x in (vsc, pre_cnt, act_cnt, post_cnt)
                )
            ):
                phase_sum = pre_cnt + act_cnt + post_cnt
                if vsc < phase_sum:
                    errors.append(
                        f"MONITOR_SAMPLE_ACCOUNTING_INCONSISTENT:valid={vsc}<phase_sum={phase_sum}"
                    )
                elif vsc != phase_sum:
                    errors.append(
                        f"MONITOR_SAMPLE_ACCOUNTING_SUM_MISMATCH:valid={vsc}!=phase_sum={phase_sum}"
                    )

            first_utc = mon.get("first_valid_sample_utc")
            last_utc = mon.get("last_valid_sample_utc")
            if not isinstance(first_utc, str) or not first_utc.strip():
                errors.append("MONITOR_FIRST_VALID_SAMPLE_UTC_MISSING")
            if not isinstance(last_utc, str) or not last_utc.strip():
                errors.append("MONITOR_LAST_VALID_SAMPLE_UTC_MISSING")
            cov_s = mon.get("coverage_duration_s")
            if (
                isinstance(cov_s, bool)
                or not isinstance(cov_s, (int, float))
                or not math.isfinite(float(cov_s))
                or float(cov_s) < 0.0
            ):
                errors.append(f"MONITOR_COVERAGE_DURATION_INVALID:{cov_s!r}")

            if mon.get("violation") is not None:
                errors.append(f"MONITOR_VIOLATION_PRESENT:{mon.get('violation')}")
            if mon.get("external_violation") is not None or mon.get("monitor_external_violation") is not None:
                errors.append(f"MONITOR_EXTERNAL_VIOLATION:{mon.get('external_violation')}")
            if mon.get("vram_violation") is not None or mon.get("monitor_vram_violation") is not None:
                errors.append(f"MONITOR_VRAM_VIOLATION:{mon.get('vram_violation')}")
            if mon.get("monitor_telemetry_error") is not None:
                errors.append(f"MONITOR_TELEMETRY_ERROR:{mon.get('monitor_telemetry_error')}")

            try:
                m_free = worker_v5.require_nonneg_int(
                    mon.get("monitor_min_free_bytes"), "monitor_min_free_bytes"
                )
                m_used = worker_v5.require_nonneg_int(
                    mon.get("monitor_max_gpu_used_bytes"), "monitor_max_gpu_used_bytes"
                )
                m_self = worker_v5.require_nonneg_int(
                    mon.get("monitor_max_self_smi_bytes"), "monitor_max_self_smi_bytes"
                )
                m_inc = worker_v5.require_nonneg_int(
                    mon.get("monitor_max_total_incremental_bytes"),
                    "monitor_max_total_incremental_bytes",
                )
                if m_self <= 0:
                    errors.append(f"MONITOR_MAX_SELF_SMI_NONPOSITIVE:{m_self}")
                if m_free < a_min_free or m_free < min_free_limit:
                    errors.append(
                        f"MONITOR_MIN_FREE_BELOW_LIMIT:{m_free}<{max(a_min_free, min_free_limit)}"
                    )
                if b_tot is not None and m_used > b_tot:
                    errors.append(f"MONITOR_MAX_GPU_USED_EXCEEDS_TOTAL:{m_used}>{b_tot}")
                if rec_eff is not None and m_self > rec_eff:
                    errors.append(f"MONITOR_MAX_SELF_SMI_EXCEEDS_EFF_CAP:{m_self}>{rec_eff}")
                if m_self > max_inc_limit:
                    errors.append(f"MONITOR_MAX_SELF_SMI_EXCEEDS_MAX:{m_self}>{max_inc_limit}")
                if rec_eff is not None and m_inc > rec_eff:
                    errors.append(f"MONITOR_MAX_INC_EXCEEDS_EFF_CAP:{m_inc}>{rec_eff}")
                if m_inc > max_inc_limit:
                    errors.append(f"MONITOR_MAX_INC_EXCEEDS_MAX:{m_inc}>{max_inc_limit}")
                if b_used is not None:
                    exp_mon_inc = max(m_self, max(0, m_used - b_used))
                    if m_inc != exp_mon_inc:
                        errors.append(
                            f"MONITOR_MAX_INC_RECOMPUTE_MISMATCH:reported={m_inc},recomputed={exp_mon_inc}"
                        )
                recomp_peak_gpu_used = max(recomp_peak_gpu_used, m_used)
                recomp_peak_self_smi = max(recomp_peak_self_smi, m_self)
                recomp_peak_total_inc = max(recomp_peak_total_inc, m_inc)
                recomp_min_free = m_free if recomp_min_free is None else min(recomp_min_free, m_free)
            except ValueError as exc:
                errors.append(f"MONITOR_BAD_INT_BYTES:{exc}")

        # 4. Post-cleanup audit full 5-condition independent raw-value recomputation
        post_cln = op.get("post_cleanup_audit")
        if not isinstance(post_cln, dict) or len(post_cln) == 0:
            errors.append("POST_CLEANUP_AUDIT_MISSING_OR_EMPTY")
        else:
            if post_cln.get("unload_exception") is not None:
                errors.append(f"POST_CLEANUP_UNLOAD_EXCEPTION:{post_cln.get('unload_exception')}")
            if post_cln.get("final_cleanup_exception") is not None:
                errors.append(
                    f"POST_CLEANUP_FINAL_CLEANUP_EXCEPTION:{post_cln.get('final_cleanup_exception')}"
                )
            if post_cln.get("cleanup_verified_ok") is not True:
                errors.append("POST_CLEANUP_VERIFIED_NOT_TRUE")
            if post_cln.get("external_non_interference_ok") is not True:
                errors.append("POST_CLEANUP_EXTERNAL_NON_INTERFERENCE_FAILED")
            if post_cln.get("non_interference_ok") is not True:
                errors.append("POST_CLEANUP_NON_INTERFERENCE_FAILED")
            if post_cln.get("self_attribution_ok") is not True:
                errors.append("POST_CLEANUP_SELF_ATTRIBUTION_FAILED")
            if post_cln.get("external_drift_tolerance_bytes") != 0:
                errors.append(
                    f"POST_CLEANUP_NONZERO_DRIFT_TOLERANCE:{post_cln.get('external_drift_tolerance_bytes')!r}"
                )
            if post_cln.get("disappeared_external_pids") != []:
                errors.append(
                    f"POST_CLEANUP_DISAPPEARED_EXT_PIDS:{post_cln.get('disappeared_external_pids')!r}"
                )
            if post_cln.get("new_external_pids") != []:
                errors.append(f"POST_CLEANUP_NEW_EXT_PIDS:{post_cln.get('new_external_pids')!r}")
            if post_cln.get("drifted_external_records") != []:
                errors.append(
                    f"POST_CLEANUP_DRIFTED_EXT_RECORDS:{post_cln.get('drifted_external_records')!r}"
                )
            if post_cln.get("max_observed_external_abs_delta_bytes") != 0:
                errors.append(
                    f"POST_CLEANUP_EXT_MAX_DELTA_NONZERO:{post_cln.get('max_observed_external_abs_delta_bytes')!r}"
                )
            if post_cln.get("zero_external_drift_proven") is not True:
                errors.append("POST_CLEANUP_ZERO_DRIFT_NOT_PROVEN")

            try:
                p_alloc = worker_v5.require_nonneg_int(
                    post_cln.get("post_allocated_bytes"), "post_allocated_bytes"
                )
                p_res = worker_v5.require_nonneg_int(
                    post_cln.get("post_reserved_bytes"), "post_reserved_bytes"
                )
                p_self = worker_v5.require_nonneg_int(
                    post_cln.get("self_smi_bytes"), "post_cleanup_self_smi_bytes"
                )
                p_free = worker_v5.require_nonneg_int(
                    post_cln.get("gpu_free_bytes"), "post_cleanup_gpu_free_bytes"
                )
                p_used = worker_v5.require_nonneg_int(
                    post_cln.get("gpu_used_bytes"), "post_cleanup_gpu_used_bytes"
                )
                p_inc = worker_v5.require_nonneg_int(
                    post_cln.get("post_total_incremental_used_bytes"),
                    "post_total_incremental_used_bytes",
                )
                if p_alloc != 0:
                    errors.append(f"POST_CLEANUP_ALLOCATED_NONZERO:{p_alloc}")
                if p_res != 0:
                    errors.append(f"POST_CLEANUP_RESERVED_NONZERO:{p_res}")
                if p_self > max_ctx_limit:
                    errors.append(
                        f"POST_CLEANUP_SELF_RESIDUAL_EXCEEDS_FLOOR:{p_self}>{max_ctx_limit}"
                    )
                if post_cln.get("post_self_smi_bytes") != p_self:
                    errors.append(
                        f"POST_CLEANUP_SELF_ALIAS_MISMATCH:{post_cln.get('post_self_smi_bytes')!r}!={p_self}"
                    )
                if p_free < a_min_free or p_free < min_free_limit:
                    errors.append(
                        f"POST_CLEANUP_FREE_BELOW_MIN:{p_free}<{max(a_min_free, min_free_limit)}"
                    )
                if post_cln.get("post_gpu_free_bytes") != p_free:
                    errors.append(
                        f"POST_CLEANUP_FREE_ALIAS_MISMATCH:{post_cln.get('post_gpu_free_bytes')!r}!={p_free}"
                    )
                if b_tot is not None and p_used > b_tot:
                    errors.append(f"POST_CLEANUP_GPU_USED_EXCEEDS_TOTAL:{p_used}>{b_tot}")
                if b_used is not None:
                    recomp_p_delta = max(0, p_used - b_used)
                    recomp_p_inc = max(p_res, p_self, recomp_p_delta)
                    if p_inc != recomp_p_inc:
                        errors.append(
                            f"POST_CLEANUP_INC_RECOMPUTE_MISMATCH:reported={p_inc},recomputed={recomp_p_inc}"
                        )
                    if recomp_p_inc > max_ctx_limit:
                        errors.append(
                            f"POST_CLEANUP_INC_EXCEEDS_FLOOR:{recomp_p_inc}>{max_ctx_limit}"
                        )
                recomp_peak_alloc = max(recomp_peak_alloc, p_alloc)
                recomp_peak_res = max(recomp_peak_res, p_res)
                recomp_peak_self_smi = max(recomp_peak_self_smi, p_self)
                recomp_peak_gpu_used = max(recomp_peak_gpu_used, p_used)
                recomp_peak_total_inc = max(recomp_peak_total_inc, p_inc)
                recomp_min_free = p_free if recomp_min_free is None else min(recomp_min_free, p_free)
            except ValueError as exc:
                errors.append(f"POST_CLEANUP_BAD_INT_BYTES:{exc}")

        # 5. Cumulative job high-water ledger exact recomputation check (catches `job_peak_reserved_bytes = 0`!)
        hw = op.get("job_high_water_ledger")
        if not isinstance(hw, dict):
            errors.append("JOB_HIGH_WATER_LEDGER_MISSING")
        else:
            try:
                hw_pa = worker_v5.require_nonneg_int(
                    hw.get("job_peak_allocated_bytes"), "job_peak_allocated_bytes"
                )
                hw_pr = worker_v5.require_nonneg_int(
                    hw.get("job_peak_reserved_bytes"), "job_peak_reserved_bytes"
                )
                hw_ps = worker_v5.require_nonneg_int(
                    hw.get("job_peak_self_smi_bytes"), "job_peak_self_smi_bytes"
                )
                hw_gu = worker_v5.require_nonneg_int(
                    hw.get("job_peak_gpu_used_bytes"), "job_peak_gpu_used_bytes"
                )
                hw_inc = worker_v5.require_nonneg_int(
                    hw.get("job_peak_total_incremental_bytes"), "job_peak_total_incremental_bytes"
                )
                hw_free = worker_v5.require_nonneg_int(
                    hw.get("job_min_free_bytes"), "job_min_free_bytes"
                )
                hw_cnt = worker_v5.require_nonneg_int(hw.get("records_count"), "records_count")

                if hw_pa != recomp_peak_alloc:
                    errors.append(
                        f"HIGH_WATER_PEAK_ALLOC_MISMATCH:reported={hw_pa},recomputed={recomp_peak_alloc}"
                    )
                if hw_pr != recomp_peak_res:
                    errors.append(
                        f"HIGH_WATER_PEAK_RESERVED_MISMATCH:reported={hw_pr},recomputed={recomp_peak_res}"
                    )
                if hw_ps != recomp_peak_self_smi:
                    errors.append(
                        f"HIGH_WATER_PEAK_SELF_SMI_MISMATCH:reported={hw_ps},recomputed={recomp_peak_self_smi}"
                    )
                if hw_gu != recomp_peak_gpu_used:
                    errors.append(
                        f"HIGH_WATER_PEAK_GPU_USED_MISMATCH:reported={hw_gu},recomputed={recomp_peak_gpu_used}"
                    )
                if hw_inc != recomp_peak_total_inc:
                    errors.append(
                        f"HIGH_WATER_PEAK_INC_MISMATCH:reported={hw_inc},recomputed={recomp_peak_total_inc}"
                    )
                if recomp_min_free is not None and hw_free != recomp_min_free:
                    errors.append(
                        f"HIGH_WATER_MIN_FREE_MISMATCH:reported={hw_free},recomputed={recomp_min_free}"
                    )
                if hw_cnt != recomp_records_count:
                    errors.append(
                        f"HIGH_WATER_RECORDS_COUNT_MISMATCH:reported={hw_cnt},recomputed={recomp_records_count}"
                    )
                if rec_eff is not None and (hw_pr > rec_eff or hw_ps > rec_eff or hw_inc > rec_eff):
                    errors.append(
                        f"HIGH_WATER_EXCEEDS_EFF_CAP:pr={hw_pr},ps={hw_ps},inc={hw_inc},eff={rec_eff}"
                    )
                if hw_pr > max_inc_limit or hw_ps > max_inc_limit or hw_inc > max_inc_limit:
                    errors.append(
                        f"HIGH_WATER_EXCEEDS_MAX:pr={hw_pr},ps={hw_ps},inc={hw_inc}>{max_inc_limit}"
                    )
                if hw_free < a_min_free or hw_free < min_free_limit:
                    errors.append(
                        f"HIGH_WATER_FREE_BELOW_MIN:{hw_free}<{max(a_min_free, min_free_limit)}"
                    )
            except ValueError as exc:
                errors.append(f"HIGH_WATER_BAD_BYTES:{exc}")

        # 6. External coexistence audit complete verification
        coex = op.get("external_coexistence_audit")
        if not isinstance(coex, dict):
            errors.append("EXTERNAL_COEXISTENCE_AUDIT_MISSING")
        else:
            if coex.get("all_checks_non_interference_ok") is not True:
                errors.append("EXTERNAL_COEXISTENCE_FAILED")
            if coex.get("all_self_attribution_ok") is not True:
                errors.append("EXTERNAL_COEXISTENCE_SELF_ATTRIBUTION_FAILED")
            if coex.get("zero_external_drift_proven") is not True:
                errors.append("EXTERNAL_COEXISTENCE_ZERO_DRIFT_NOT_PROVEN")
            if coex.get("external_drift_tolerance_bytes") != 0:
                errors.append(
                    f"EXTERNAL_COEXISTENCE_NONZERO_TOLERANCE:{coex.get('external_drift_tolerance_bytes')!r}"
                )
            chk_audits = coex.get("checkpoint_audits")
            expected_min_audits = 1 + 5 * len(worker_v5.REQUIRED_ALL_CELL_CHECKPOINTS)
            if not isinstance(chk_audits, list) or len(chk_audits) < expected_min_audits:
                errors.append(
                    f"EXTERNAL_COEXISTENCE_AUDITS_TOO_FEW:"
                    f"{None if not isinstance(chk_audits, list) else len(chk_audits)}<{expected_min_audits}"
                )
            else:
                for idx_a, aud in enumerate(chk_audits):
                    if not isinstance(aud, dict):
                        errors.append(f"COEXISTENCE_AUDIT_ENTRY_NOT_DICT:{idx_a}")
                        continue
                    if (
                        aud.get("non_interference_ok") is not True
                        or aud.get("external_non_interference_ok") is not True
                        or aud.get("self_attribution_ok") is not True
                        or aud.get("external_drift_tolerance_bytes") != 0
                        or aud.get("disappeared_external_pids") != []
                        or aud.get("new_external_pids") != []
                        or aud.get("drifted_external_records") != []
                        or aud.get("max_observed_external_abs_delta_bytes") != 0
                    ):
                        errors.append(f"COEXISTENCE_AUDIT_ENTRY_FAILED:{idx_a}:{aud.get('stage')!r}")

        # 7. Safe operating envelope zero-extrapolation consistency checks
        env_rep = op.get("safe_operating_envelope")
        if not isinstance(env_rep, dict):
            errors.append("SAFE_OPERATING_ENVELOPE_MISSING")
        else:
            if env_rep.get("sentinel_verdict") != "PASS":
                errors.append(f"ENVELOPE_VERDICT_NOT_PASS:{env_rep.get('sentinel_verdict')!r}")
            if env_rep.get("all_5_cells_passed") is not True:
                errors.append("ENVELOPE_ALL_5_CELLS_NOT_TRUE")
            if env_rep.get("cleanup_verified_ok") is not True:
                errors.append("ENVELOPE_CLEANUP_VERIFIED_NOT_TRUE")
            if env_rep.get("initial_monitor_gate_passed") is not True:
                errors.append("ENVELOPE_INITIAL_MONITOR_GATE_NOT_PASSED")
            if env_rep.get("monitor_clean") is not True:
                errors.append("ENVELOPE_MONITOR_CLEAN_NOT_TRUE")
            if env_rep.get("high_water_within_caps") is not True:
                errors.append("ENVELOPE_HIGH_WATER_NOT_WITHIN_CAPS")
            if env_rep.get("observed_completed_cells") != expected_ids:
                errors.append(f"OBSERVED_COMPLETED_CELLS_MISMATCH:{env_rep.get('observed_completed_cells')}")
            if env_rep.get("not_run_cell_ids") != []:
                errors.append(f"NOT_RUN_CELLS_NONEMPTY:{env_rep.get('not_run_cell_ids')}")
            if env_rep.get("failed_cell_ids") != []:
                errors.append(f"FAILED_CELLS_NONEMPTY:{env_rep.get('failed_cell_ids')}")
            if env_rep.get("continuous_upper_bound_claimed") is not False:
                errors.append("CONTINUOUS_UPPER_BOUND_MUST_BE_FALSE")
            if env_rep.get("extrapolation_across_failure_forbidden") is not True:
                errors.append("EXTRAPOLATION_FORBIDDEN_FLAG_MUST_BE_TRUE")
            if rec_eff is not None and env_rep.get("effective_cap_bytes") != rec_eff:
                errors.append(
                    f"ENVELOPE_EFF_CAP_MISMATCH:{env_rep.get('effective_cap_bytes')!r}!={rec_eff}"
                )
            if rec_hard is not None and env_rep.get("hard_incremental_cap_bytes") != rec_hard:
                errors.append(
                    f"ENVELOPE_HARD_CAP_MISMATCH:{env_rep.get('hard_incremental_cap_bytes')!r}!={rec_hard}"
                )

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "recomputed_deterministic_payload_sha256": recomputed_sha,
    }


def validate_gpu_live_authorization_v5(
    *,
    authorization_receipt: Optional[str],
    approval_manifest: Optional[str],
    worker_path: Path,
    controller_path: Path,
    spec_path: Path,
    gate0_test_path: Path,
    expected_run_id: Optional[str],
    expected_output_dir: Path,
    expected_ledger_dir: Path,
    expected_lock_path: Path,
    timeout_s: int,
) -> Dict[str, Any]:
    """
    Fail-closed parent-side validation of BOTH `--authorization-receipt` AND the
    MANDATORY independent frozen `--approval-manifest` (`Codex #1 §465.2 #3`).
    Zero fallback path; `independent_manifest_file_verified` is ALWAYS `True`.
    """
    if not authorization_receipt:
        raise RuntimeError(
            "ERR_GPU_LIVE_MISSING_AUTH_RECEIPT:"
            " controller refuses gpu-live without --authorization-receipt"
        )
    if not approval_manifest:
        raise RuntimeError(
            "ERR_GPU_LIVE_MISSING_APPROVAL_MANIFEST:"
            " controller refuses gpu-live without --approval-manifest"
        )
    raw_rcpt = Path(authorization_receipt)
    raw_mf = Path(approval_manifest)
    _check_regular_non_symlink(raw_rcpt, "AUTH_RECEIPT")
    _check_regular_non_symlink(raw_mf, "APPROVAL_MANIFEST")

    auth_info = worker_v5.validate_gpu_authorization_receipt_v5(
        raw_rcpt,
        worker_path=worker_path,
        controller_path=controller_path,
        spec_path=spec_path,
        gate0_test_path=gate0_test_path,
        approval_manifest_path=raw_mf,
        expected_run_id=expected_run_id,
        expected_output_dir=expected_output_dir,
        expected_ledger_dir=expected_ledger_dir,
        expected_lock_path=expected_lock_path,
        check_installed_runtime_versions=True,
    )
    if (
        not isinstance(auth_info.get("approval_manifest_verification"), dict)
        or auth_info["approval_manifest_verification"].get("independent_manifest_file_verified")
        is not True
    ):
        raise RuntimeError("ERR_APPROVAL_MANIFEST_NOT_INDEPENDENTLY_VERIFIED")
    if timeout_s > int(auth_info["timeout_s"]):
        raise RuntimeError(
            f"ERR_TIMEOUT_EXCEEDS_RECEIPT:requested={timeout_s},receipt={auth_info['timeout_s']}"
        )
    return auth_info


# ============================================================================
# Core Controller Orchestration (Atomic Claim -> Guaranteed Terminal Ledger)
# ============================================================================


def run_controller_programmatic(
    args: argparse.Namespace,
    *,
    _test_worker_override: Optional[Path] = None,
    _test_expected_feature_shas: Optional[Dict[str, str]] = None,
    _test_post_kill_audit_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
    _test_pre_spawn_telemetry_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    _test_post_exit_telemetry_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    _test_gpu_telemetry_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    _test_after_claim_hook: Optional[Callable[[Path, Path], None]] = None,
) -> Tuple[Dict[str, Any], int]:
    """
    Execute single-shot V5 controller lifecycle with strict parent/child separation in
    `gpu-live`, mandatory independent frozen 4-file approval manifest verification,
    atomic parent-owned claim ledger, guaranteed post-claim terminal record, kernel
    seccomp-bpf network isolation, timeout pgid SIGKILL, parent post-exit GPU re-check,
    and full raw-value deep verification. Never auto-retries.
    """
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}"
        )

    worker_path = WORKER_PATH if _test_worker_override is None else Path(_test_worker_override).resolve()
    _check_regular_non_symlink(Path(__file__), "CONTROLLER")
    _check_regular_non_symlink(worker_path, "WORKER")
    _check_regular_non_symlink(SPEC_PATH, "SPEC")
    _check_regular_non_symlink(GATE0_TEST_PATH, "GATE0_TEST")

    controller_sha = worker_v5.sha256_file(Path(__file__).resolve())
    worker_sha = worker_v5.sha256_file(worker_path)
    spec_sha = worker_v5.sha256_file(SPEC_PATH)
    gate0_test_sha = worker_v5.sha256_file(GATE0_TEST_PATH)

    if args.expected_worker_sha256 is not None:
        if not worker_v5.is_sha256_hex(args.expected_worker_sha256):
            raise RuntimeError(
                f"ERR_INVALID_EXPECTED_WORKER_SHA:{args.expected_worker_sha256!r}"
            )
        if worker_sha != args.expected_worker_sha256:
            raise RuntimeError(
                f"ERR_WORKER_SHA_MISMATCH:actual={worker_sha},"
                f"expected={args.expected_worker_sha256}"
            )

    timeout_s = int(args.timeout_s)
    if timeout_s < 1 or timeout_s > 7200:
        raise RuntimeError(f"ERR_INVALID_TIMEOUT_S:{timeout_s}")

    caller_uid = os.getuid()
    caller_euid = os.geteuid()
    caller_gid = os.getgid()
    caller_egid = os.getegid()
    caller_groups = sorted(os.getgroups())

    # Strict Parent/Child Identity Separation in `gpu-live` (`Codex #1 §463.2 #4`):
    # ZERO same-UID fallback in `--mode gpu-live`! Parent MUST be root (euid == 0) owning
    # `0700 0:0` ledger_dir isolated from `nobody (65534:65534)` child.
    if args.mode == "gpu-live":
        if caller_euid != 0:
            raise RuntimeError(
                "ERR_GPU_LIVE_CONTROLLER_REQUIRES_ROOT_FOR_PARENT_CHILD_SEPARATION:"
                f"uid={caller_uid},euid={caller_euid},gid={caller_gid},egid={caller_egid}"
            )
        use_nobody_drop = True
        privilege_mode = "root_parent_0_isolated_from_nobody_65534_child"
    else:
        if caller_euid == 0:
            use_nobody_drop = True
            privilege_mode = "root_dropped_to_nobody_65534_cpu_dryrun"
        elif (
            (caller_uid, caller_euid, caller_gid, caller_egid)
            == (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID)
            and caller_groups == []
        ):
            use_nobody_drop = False
            privilege_mode = "unprivileged_nobody_65534_cpu_dryrun_only"
        else:
            use_nobody_drop = False
            privilege_mode = "non_root_cpu_dryrun_only"

    ledger_dir = _ensure_parent_exclusive_ledger_dir(
        Path(args.ledger_dir), caller_euid=caller_euid
    )
    if args.mode == "gpu-live":
        ld_st = os.lstat(str(ledger_dir))
        if ld_st.st_uid != 0 or (ld_st.st_mode & 0o077) != 0:
            raise RuntimeError(
                f"ERR_GPU_LIVE_LEDGER_DIR_NOT_ROOT_0700:uid={ld_st.st_uid},mode={oct(ld_st.st_mode & 0o777)}"
            )

    out_dir = Path(args.output_dir).resolve()
    lock_path = Path(args.lock_file)
    _verify_existing_lock_not_symlink(lock_path)

    # Validate output_dir MUST NOT pre-exist before claim
    if os.path.lexists(str(out_dir)):
        raise RuntimeError(f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir}")
    if not out_dir.parent.is_dir():
        raise RuntimeError(f"ERR_OUTPUT_DIR_PARENT_MISSING:{out_dir.parent}")

    approval_manifest_arg = getattr(args, "approval_manifest", None)
    auth_info: Optional[Dict[str, Any]] = None
    if args.mode == "gpu-live":
        if args.skip_ckpt_sha:
            raise RuntimeError("ERR_GPU_LIVE_FORBIDS_SKIP_CKPT_SHA")
        auth_info = validate_gpu_live_authorization_v5(
            authorization_receipt=args.authorization_receipt,
            approval_manifest=approval_manifest_arg,
            worker_path=worker_path,
            controller_path=Path(__file__).resolve(),
            spec_path=SPEC_PATH,
            gate0_test_path=GATE0_TEST_PATH,
            expected_run_id=args.run_id,
            expected_output_dir=out_dir,
            expected_ledger_dir=ledger_dir,
            expected_lock_path=lock_path,
            timeout_s=timeout_s,
        )
        run_id = str(auth_info["run_id"])
    else:
        run_id = args.run_id if args.run_id is not None else out_dir.name
        if not worker_v5.is_clean_run_id(run_id):
            raise RuntimeError(f"ERR_INVALID_RUN_ID:{run_id!r}")

    # ATOMIC ONE-SHOT CLAIM BEFORE creating child workspace or spawning any child!
    claim_path = ledger_dir / f"claim_{run_id}.json"
    terminal_path = ledger_dir / f"terminal_{run_id}.json"
    claim_obj: Dict[str, Any] = {
        "schema": CLAIM_LEDGER_SCHEMA,
        "run_id": run_id,
        "mode": args.mode,
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "controller_pid": os.getpid(),
        "controller_path": str(Path(__file__).resolve()),
        "controller_sha256": controller_sha,
        "worker_path": str(worker_path),
        "worker_sha256": worker_sha,
        "spec_sha256": spec_sha,
        "gate0_test_sha256": gate0_test_sha,
        "output_dir": str(out_dir),
        "ledger_dir": str(ledger_dir),
        "lock_file": str(lock_path),
        "authorization_receipt_sha256": (
            None if auth_info is None else auth_info["receipt_sha256"]
        ),
        "approval_manifest_path": (
            None
            if auth_info is None
            else auth_info["approval_manifest_verification"]["approval_manifest_path"]
        ),
        "approval_manifest_sha256": (
            None if auth_info is None else auth_info["approval_manifest_sha256"]
        ),
    }
    claim_sha = _write_excl_json_mode(
        claim_path, claim_obj, mode=0o600, err_code="ERR_RUN_ID_ALREADY_CLAIMED"
    )

    # ========================================================================
    # GUARANTEED TERMINAL RECORD AFTER ATOMIC CLAIM (`Codex #1 §463.2 #4`)
    # Every post-claim operation is wrapped so ANY exception writes
    # `terminal_<run_id>.json` with `retry_attempted = False` and exits non-zero.
    # ========================================================================
    started_at_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    mpl_dir = out_dir / "_mpl_cache"
    worker_report_path = out_dir / WORKER_REPORT_FILENAME
    cmd: List[str] = []
    proc: Optional[subprocess.Popen[str]] = None
    pre_spawn_gpu_snapshot: Optional[Dict[str, Any]] = None
    post_exit_gpu_audit: Optional[Dict[str, Any]] = None
    post_kill_audit: Optional[Dict[str, Any]] = None
    timed_out = False
    killed_pgid: Optional[int] = None
    child_dead_verified = True
    worker_rc: Optional[int] = None
    stdout_text = ""
    stderr_text = ""
    deep_verify: Optional[Dict[str, Any]] = None
    det_payload_sha: Optional[str] = None

    pre_spawn_telem_fn: Callable[[str], Dict[str, Any]] = (
        _test_pre_spawn_telemetry_fn
        if _test_pre_spawn_telemetry_fn is not None
        else (
            _test_gpu_telemetry_fn
            if _test_gpu_telemetry_fn is not None
            else worker_v5.query_nvidia_smi_telemetry
        )
    )
    post_exit_telem_fn: Callable[[str], Dict[str, Any]] = (
        _test_post_exit_telemetry_fn
        if _test_post_exit_telemetry_fn is not None
        else (
            _test_gpu_telemetry_fn
            if _test_gpu_telemetry_fn is not None
            else worker_v5.query_nvidia_smi_telemetry
        )
    )

    try:
        if _test_after_claim_hook is not None:
            _test_after_claim_hook(claim_path, out_dir)

        # In gpu-live mode, capture parent-independent pre-spawn read-only GPU snapshot
        if args.mode == "gpu-live" and auth_info is not None:
            pre_spawn_gpu_snapshot = pre_spawn_telem_fn(str(auth_info["expected_gpu_uuid"]))

        # Create fresh child workspace owned by nobody (atomic os.mkdir — fails if pre-existing!)
        try:
            os.mkdir(str(out_dir), 0o755)
        except FileExistsError as exc:
            raise RuntimeError(f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir}") from exc

        os.mkdir(str(mpl_dir), 0o755)
        if use_nobody_drop:
            os.chown(out_dir, NOBODY_UID, NOBODY_GID)
            os.chown(mpl_dir, NOBODY_UID, NOBODY_GID)

        opt_flags: List[str] = ["-O"] if not __debug__ else []
        expected_opt_flag = 1 if not __debug__ else 0

        cmd = [
            PROTENIX_PY,
            "-I",
            "-B",
            *opt_flags,
            str(worker_path),
            "--mode",
            args.mode,
            "--output",
            str(worker_report_path),
            "--lock-file",
            str(lock_path),
            "--run-id",
            run_id,
        ]
        if args.mode == "gpu-live":
            if auth_info is None:
                raise RuntimeError("ERR_GPU_LIVE_AUTH_INFO_MISSING")
            cmd.extend(["--authorization-receipt", str(auth_info["receipt_path"])])
            cmd.extend(
                [
                    "--approval-manifest",
                    str(auth_info["approval_manifest_verification"]["approval_manifest_path"]),
                ]
            )
        else:
            if args.authorization_receipt:
                cmd.extend(["--authorization-receipt", str(Path(args.authorization_receipt))])
            if approval_manifest_arg:
                cmd.extend(["--approval-manifest", str(Path(approval_manifest_arg))])
        if args.skip_ckpt_sha:
            cmd.append("--skip-ckpt-sha")

        child_env = _build_child_env(args.mode, mpl_dir)

        def _child_preexec() -> None:
            if use_nobody_drop:
                os.setgroups([])
                os.setgid(NOBODY_GID)
                os.setuid(NOBODY_UID)
            install_kernel_seccomp_network_isolation()

        proc = subprocess.Popen(
            cmd,
            env=child_env,
            start_new_session=True,
            preexec_fn=_child_preexec,
            close_fds=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            stdout_text, stderr_text = proc.communicate(timeout=timeout_s)
            worker_rc = int(proc.returncode)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            killed_pgid = int(proc.pid)
            child_dead_verified = False
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                stdout_part, stderr_part = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                stdout_part, stderr_part = "", ""
            stdout_text = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr_text = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            if stdout_part:
                stdout_text += stdout_part
            if stderr_part:
                stderr_text += stderr_part
            worker_rc = int(proc.returncode) if proc.returncode is not None else -signal.SIGKILL
            for _ in range(20):
                if not _is_pid_alive(proc.pid):
                    child_dead_verified = True
                    break
                time.sleep(0.05)
            if not child_dead_verified:
                child_dead_verified = not _is_pid_alive(proc.pid)

            if _test_post_kill_audit_fn is not None:
                post_kill_audit = _test_post_kill_audit_fn(proc.pid)
            else:
                post_kill_audit = _default_post_kill_audit(
                    mode=args.mode,
                    child_pid=proc.pid,
                    expected_gpu_uuid=None if auth_info is None else auth_info["expected_gpu_uuid"],
                    min_free_bytes=(
                        worker_v5.MIN_FREE_BYTES
                        if auth_info is None
                        else int(auth_info["min_free_bytes"])
                    ),
                    baseline_external_apps=(
                        None if pre_spawn_gpu_snapshot is None else pre_spawn_gpu_snapshot.get("apps")
                    ),
                    child_dead_verified=child_dead_verified,
                    telemetry_fn=post_exit_telem_fn,
                )

        elapsed_s = round(time.perf_counter() - t0, 4)
        finished_at_utc = datetime.now(timezone.utc).isoformat()
        shutil.rmtree(mpl_dir, ignore_errors=True)

        worker_report_exists = worker_report_path.is_file()
        worker_report_sha = (
            worker_v5.sha256_file(worker_report_path) if worker_report_exists else None
        )

        # Extract worker's recorded initial_snapshot apps (if report exists & parses cleanly)
        report_initial_apps: Optional[List[Dict[str, Any]]] = None
        if worker_report_exists:
            try:
                loaded_for_init = worker_v5.load_json_strict(worker_report_path)
                if isinstance(loaded_for_init, dict):
                    op_tmp = loaded_for_init.get("operational_metadata")
                    if isinstance(op_tmp, dict):
                        coex_tmp = op_tmp.get("external_coexistence_audit")
                        if isinstance(coex_tmp, dict):
                            init_snap = coex_tmp.get("initial_snapshot")
                            if isinstance(init_snap, dict) and isinstance(init_snap.get("apps"), list):
                                report_initial_apps = init_snap["apps"]
            except Exception:
                report_initial_apps = None

        # Independent Parent Post-Exit GPU Re-Check (`Codex #1 §463.2 #1`)
        run_post_exit_check = (args.mode == "gpu-live") or (
            _test_post_exit_telemetry_fn is not None
        )
        if run_post_exit_check and not timed_out:
            exp_uuid_for_audit = (
                str(auth_info["expected_gpu_uuid"])
                if auth_info is not None
                else (
                    str(pre_spawn_gpu_snapshot["gpu_uuid"])
                    if isinstance(pre_spawn_gpu_snapshot, dict)
                    and pre_spawn_gpu_snapshot.get("gpu_uuid")
                    else None
                )
            )
            min_free_for_audit = (
                int(auth_info["min_free_bytes"])
                if auth_info is not None
                else worker_v5.MIN_FREE_BYTES
            )
            if exp_uuid_for_audit is None:
                post_exit_gpu_audit = {
                    "telemetry_available": False,
                    "child_pid": int(proc.pid),
                    "child_pid_absent_after_exit": False,
                    "post_exit_free_ok": False,
                    "post_exit_external_ok": False,
                    "audit_ok": False,
                    "errors": ["POST_EXIT_MISSING_EXPECTED_GPU_UUID"],
                }
            else:
                post_exit_gpu_audit = run_parent_post_exit_gpu_audit(
                    expected_gpu_uuid=exp_uuid_for_audit,
                    child_pid=int(proc.pid),
                    min_free_bytes=min_free_for_audit,
                    baseline_external_apps=(
                        None
                        if pre_spawn_gpu_snapshot is None
                        else pre_spawn_gpu_snapshot.get("apps")
                    ),
                    report_initial_apps=report_initial_apps,
                    telemetry_fn=post_exit_telem_fn,
                    allow_driver_settle_retries=(
                        post_exit_telem_fn is worker_v5.query_nvidia_smi_telemetry
                    ),
                )

        final_rc: int
        status: str

        if timed_out:
            status = "TIMEOUT_KILLED"
            final_rc = EXIT_TIMEOUT_KILLED
        elif post_exit_gpu_audit is not None and not post_exit_gpu_audit.get("audit_ok"):
            status = "POST_EXIT_CLEANUP_VERIFICATION_FAILED"
            final_rc = EXIT_VERIFICATION_FAILED
            if worker_report_exists:
                try:
                    loaded = worker_v5.load_json_strict(worker_report_path)
                    if isinstance(loaded, dict) and isinstance(
                        loaded.get("deterministic_payload_sha256"), str
                    ):
                        det_payload_sha = loaded["deterministic_payload_sha256"]
                except Exception:
                    det_payload_sha = None
        elif worker_rc != 0:
            status = "WORKER_FAILED"
            final_rc = int(worker_rc) if (worker_rc is not None and worker_rc > 0) else 2
            if worker_report_exists:
                try:
                    loaded = worker_v5.load_json_strict(worker_report_path)
                    if isinstance(loaded, dict) and isinstance(
                        loaded.get("deterministic_payload_sha256"), str
                    ):
                        det_payload_sha = loaded["deterministic_payload_sha256"]
                except Exception:
                    det_payload_sha = None
        else:
            require_nobody = (
                use_nobody_drop
                or (args.mode == "gpu-live")
                or (caller_uid == NOBODY_UID and caller_gid == NOBODY_GID and caller_groups == [])
            )
            deep_verify = verify_worker_report_deep(
                report_path=worker_report_path,
                expected_mode=args.mode,
                expected_run_id=run_id,
                require_nobody_and_eacces=require_nobody,
                require_network_isolation=True,
                auth_info=auth_info,
                expected_5cell_feature_sha256s=_test_expected_feature_shas,
                expected_opt_flag=expected_opt_flag,
            )
            det_payload_sha = deep_verify["recomputed_deterministic_payload_sha256"]
            if deep_verify["verified"]:
                status = "VERIFIED_PASS"
                final_rc = EXIT_OK
            else:
                status = "VERIFICATION_FAILED"
                final_rc = EXIT_VERIFICATION_FAILED

        terminal_ledger: Dict[str, Any] = {
            "schema": TERMINAL_LEDGER_SCHEMA,
            "run_id": run_id,
            "mode": args.mode,
            "status": status,
            "final_exit_code": final_rc,
            "retry_attempted": False,
            "auto_retry_forbidden": True,
            "controller_exception": None,
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "external_wallclock_s": elapsed_s,
            "worker_returncode": worker_rc,
            "timed_out": timed_out,
            "killed_pgid": killed_pgid,
            "child_dead_verified": child_dead_verified,
            "pre_spawn_gpu_snapshot": pre_spawn_gpu_snapshot,
            "post_exit_gpu_audit": post_exit_gpu_audit,
            "post_kill_audit": post_kill_audit,
            "privilege_mode": privilege_mode,
            "network_isolation_mechanism": (
                "prctl_no_new_privs_seccomp_bpf_block_af_inet_af_inet6_af_packet_af_vsock"
            ),
            "caller_identity": {
                "uid": caller_uid,
                "euid": caller_euid,
                "gid": caller_gid,
                "egid": caller_egid,
                "groups": caller_groups,
            },
            "hostname": platform.node(),
            "controller_path": str(Path(__file__).resolve()),
            "controller_sha256": controller_sha,
            "worker_path": str(worker_path),
            "worker_sha256": worker_sha,
            "spec_sha256": spec_sha,
            "gate0_test_sha256": gate0_test_sha,
            "expected_worker_sha256": args.expected_worker_sha256,
            "claim_path": str(claim_path),
            "claim_sha256": claim_sha,
            "terminal_path": str(terminal_path),
            "output_dir": str(out_dir),
            "ledger_dir": str(ledger_dir),
            "worker_cmd": cmd,
            "worker_report_path": str(worker_report_path),
            "worker_report_exists": worker_report_exists,
            "worker_report_sha256": worker_report_sha,
            "deterministic_payload_sha256": det_payload_sha,
            "deep_verification": deep_verify,
            "worker_stdout_tail": stdout_text[-2000:],
            "worker_stderr_tail": stderr_text[-2000:],
        }
        _write_excl_json_mode(
            terminal_path,
            terminal_ledger,
            mode=0o600,
            err_code="ERR_TERMINAL_LEDGER_ALREADY_EXISTS",
        )
        return terminal_ledger, final_rc

    except Exception as post_claim_exc:
        # Ensure child process group is terminated if spawned before exception
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=15)
            except Exception:
                pass
        shutil.rmtree(mpl_dir, ignore_errors=True)
        elapsed_s = round(time.perf_counter() - t0, 4)
        finished_at_utc = datetime.now(timezone.utc).isoformat()
        err_ledger: Dict[str, Any] = {
            "schema": TERMINAL_LEDGER_SCHEMA,
            "run_id": run_id,
            "mode": args.mode,
            "status": "CONTROLLER_EXCEPTION_AFTER_CLAIM",
            "final_exit_code": EXIT_CONTROLLER_EXCEPTION_AFTER_CLAIM,
            "retry_attempted": False,
            "auto_retry_forbidden": True,
            "controller_exception": f"{type(post_claim_exc).__name__}:{post_claim_exc}",
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "external_wallclock_s": elapsed_s,
            "worker_returncode": worker_rc,
            "timed_out": timed_out,
            "killed_pgid": killed_pgid,
            "child_dead_verified": True if proc is None else (not _is_pid_alive(proc.pid)),
            "pre_spawn_gpu_snapshot": pre_spawn_gpu_snapshot,
            "post_exit_gpu_audit": post_exit_gpu_audit,
            "post_kill_audit": post_kill_audit,
            "privilege_mode": privilege_mode,
            "network_isolation_mechanism": (
                "prctl_no_new_privs_seccomp_bpf_block_af_inet_af_inet6_af_packet_af_vsock"
            ),
            "caller_identity": {
                "uid": caller_uid,
                "euid": caller_euid,
                "gid": caller_gid,
                "egid": caller_egid,
                "groups": caller_groups,
            },
            "hostname": platform.node(),
            "controller_path": str(Path(__file__).resolve()),
            "controller_sha256": controller_sha,
            "worker_path": str(worker_path),
            "worker_sha256": worker_sha,
            "spec_sha256": spec_sha,
            "gate0_test_sha256": gate0_test_sha,
            "expected_worker_sha256": args.expected_worker_sha256,
            "claim_path": str(claim_path),
            "claim_sha256": claim_sha,
            "terminal_path": str(terminal_path),
            "output_dir": str(out_dir),
            "ledger_dir": str(ledger_dir),
            "worker_cmd": cmd,
            "worker_report_path": str(worker_report_path),
            "worker_report_exists": worker_report_path.is_file(),
            "worker_report_sha256": None,
            "deterministic_payload_sha256": None,
            "deep_verification": None,
            "worker_stdout_tail": stdout_text[-2000:],
            "worker_stderr_tail": stderr_text[-2000:],
        }
        if not os.path.lexists(str(terminal_path)):
            _write_excl_json_mode(
                terminal_path,
                err_ledger,
                mode=0o600,
                err_code="ERR_TERMINAL_LEDGER_ALREADY_EXISTS",
            )
        return err_ledger, EXIT_CONTROLLER_EXCEPTION_AFTER_CLAIM


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1A Trusted Controller for Synthetic 1x H800 Sentinel (V5)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("cpu-dryrun", "gpu-live"),
        help="Execution mode forwarded to pinned sentinel worker.",
    )
    parser.add_argument(
        "--ledger-dir",
        required=True,
        type=str,
        help="Parent-exclusive ledger directory (0700 0:0 in gpu-live, unreachable by nobody).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Fresh child workspace directory (MUST NOT pre-exist).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique clean run slug [A-Za-z0-9._-]+ (bound to receipt and approval manifest in gpu-live).",
    )
    parser.add_argument(
        "--expected-worker-sha256",
        type=str,
        default=None,
        help="Optional pinned SHA-256 hex digest of worker script (fail-closed on mismatch).",
    )
    parser.add_argument(
        "--authorization-receipt",
        type=str,
        default=None,
        help="Cryptographic V5 authorization receipt JSON (mandatory in --mode gpu-live).",
    )
    parser.add_argument(
        "--approval-manifest",
        type=str,
        default=None,
        help="Mandatory independent frozen V5 4-file approval manifest JSON (required in --mode gpu-live).",
    )
    parser.add_argument(
        "--lock-file",
        type=str,
        default=DEFAULT_GPU_LOCK_PATH,
        help="Fixed exclusive H800 flock path (never chown/chmod-mutated).",
    )
    parser.add_argument(
        "--skip-ckpt-sha",
        action="store_true",
        help="Optional fast-test flag (cpu-dryrun ONLY).",
    )
    parser.add_argument(
        "--timeout-s",
        type=int,
        default=1800,
        help="Subprocess timeout in seconds (1..7200, default 1800).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    ledger, rc = run_controller_programmatic(args)
    if rc != EXIT_OK:
        sys.stderr.write(
            f"ERR_CONTROLLER_TERMINAL_FAILURE:status={ledger['status']},rc={rc}\n"
            f"controller_exception={ledger.get('controller_exception')}\n"
            f"post_exit_gpu_audit={ledger.get('post_exit_gpu_audit')}\n"
            f"deep_verification={ledger.get('deep_verification')}\n"
            f"{ledger.get('worker_stderr_tail', '')}\n"
        )
        return rc
    if ledger.get("deterministic_payload_sha256"):
        sys.stdout.write(ledger["deterministic_payload_sha256"] + "\n")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
