#!/usr/bin/env python3
"""
Phase 7 Stage-1A Trusted Controller for Synthetic 1x H800 60 GiB Sentinel (V2).

Pure-stdlib controller closing all Codex #1 §461.2–§461.3 findings:
- Parent-exclusive `--ledger-dir` (`0700 0:0` when root — kernel-unreachable by `nobody` child!)
  and freshly created child workspace `--output-dir` (MUST NOT pre-exist; never calls
  `chown`/`chmod` on any existing directory or lockfile!).
- Atomic one-shot `run_id` claim (`<ledger_dir>/claim_<run_id>.json` via `O_WRONLY|O_CREAT|O_EXCL`,
  `0o600`) BEFORE creating child workspace or spawning any child. Concurrent or repeat invocations
  with the same `run_id` immediately fail closed with `ERR_RUN_ID_ALREADY_CLAIMED`.
- Cryptographic V2 authorization receipt validation (`phase7_stage1a_h800_sentinel_gpu_authorization_v2`)
  binding `run_id`, `approved_git_commit`, worker/controller/spec/ckpt/cif SHA-256s,
  `protenix_py_realpath`, exact 5-cell feature SHA-256s, `fixed_lock_path`, `output_dir`,
  `ledger_dir`, `worker_uid/gid == 65534`, exact integer-byte bounds, and `timeout_s`.
- Spawns pinned worker in its own process group (`start_new_session=True`), drops privileges
  to `nobody (65534:65534, extra_groups=[])`, and installs kernel `PR_SET_NO_NEW_PRIVS` +
  `seccomp-bpf` network isolation blocking `AF_INET`, `AF_INET6`, `AF_PACKET`, and `AF_VSOCK`
  (plus non-x86_64 compat arch) with ZERO `socket` Python import and ZERO proxy env mutation.
- Deep parent-side verification of `worker_report.json` (NEVER treats `rc == 0` as sufficient!).
- On timeout: kills ONLY its own child process group (`os.killpg(proc.pid, signal.SIGKILL)`),
  verifies termination, runs parent-side post-kill cleanup audit, persists `TIMEOUT_KILLED`
  terminal ledger, NEVER retries, and exits non-zero.
- ZERO `ast.Assert`, ZERO banned network imports, ZERO forbidden workspace imports.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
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

import phase7_h800_synthetic_sentinel_worker_v2 as worker_v2  # noqa: E402

PROTENIX_PY = worker_v2.PROTENIX_PY
PROTENIX_CCD_ROOT = str(worker_v2.PROTENIX_CCD_ROOT)
WORKER_PATH = THIS_DIR / "phase7_h800_synthetic_sentinel_worker_v2.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V2.md"
DEFAULT_GPU_LOCK_PATH = str(worker_v2.DEFAULT_GPU_LOCK_PATH)

NOBODY_UID = worker_v2.NOBODY_UID
NOBODY_GID = worker_v2.NOBODY_GID

CLAIM_LEDGER_SCHEMA = "phase7_stage1a_h800_sentinel_claim_v2"
TERMINAL_LEDGER_SCHEMA = "phase7_stage1a_h800_sentinel_terminal_ledger_v2"
WORKER_REPORT_FILENAME = "worker_report.json"

EXIT_OK = 0
EXIT_VERIFICATION_FAILED = 4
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
            # 0: load arch
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_OFFSET_ARCH),
            # 1: if arch == AUDIT_ARCH_X86_64 -> next, else -> deny (idx 9)
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, _AUDIT_ARCH_X86_64, 0, 7),
            # 2: load syscall nr
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_OFFSET_NR),
            # 3: if nr == SYS_socket(41) -> next, else -> allow (idx 10)
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_SOCKET_X86_64, 0, 6),
            # 4: load args[0] (socket domain low 32 bits)
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_OFFSET_ARG0_LO),
            # 5: AF_INET (2) -> deny (idx 9)
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 2, 3, 0),
            # 6: AF_INET6 (10) -> deny (idx 9)
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 10, 2, 0),
            # 7: AF_PACKET (17) -> deny (idx 9)
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 17, 1, 0),
            # 8: AF_VSOCK (40) -> deny (idx 9), else -> allow (idx 10)
            _bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, 40, 0, 1),
            # 9: RET ERRNO | EACCES
            _bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.EACCES),
            # 10: RET ALLOW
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

    # Create only missing leaf directory with 0o700; parent must already exist.
    parent = ld.parent
    if not parent.is_dir():
        raise RuntimeError(f"ERR_LEDGER_DIR_PARENT_MISSING:{parent}")
    try:
        os.mkdir(str(ld), 0o700)
    except FileExistsError:
        # Race: re-verify without mutating!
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


def _default_post_kill_audit(
    *,
    mode: str,
    child_pid: int,
    expected_gpu_uuid: Optional[str],
    child_dead_verified: bool,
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
    try:
        gpus = worker_v2.query_nvidia_smi_gpus()
        target_uuid = expected_gpu_uuid
        if target_uuid is None and len(gpus) == 1:
            target_uuid = gpus[0]["gpu_uuid"]
        if target_uuid is None:
            return {
                "mode": mode,
                "gpu_queried": True,
                "child_pid": child_pid,
                "child_dead_verified": child_dead_verified,
                "audit_ok": False,
                "error": "UNABLE_TO_DETERMINE_SINGLE_GPU_UUID",
            }
        smi = worker_v2.query_nvidia_smi_telemetry(target_uuid)
        active_pids = [int(a["pid"]) for a in smi["apps"]]
        child_absent_from_gpu = child_pid not in active_pids
        return {
            "mode": mode,
            "gpu_queried": True,
            "gpu_uuid": target_uuid,
            "child_pid": child_pid,
            "child_dead_verified": child_dead_verified,
            "child_absent_from_gpu": child_absent_from_gpu,
            "gpu_used_bytes": smi["gpu_used_bytes"],
            "gpu_free_bytes": smi["gpu_free_bytes"],
            "active_compute_pids": active_pids,
            "audit_ok": bool(child_dead_verified and child_absent_from_gpu),
        }
    except Exception as exc:
        return {
            "mode": mode,
            "gpu_queried": True,
            "child_pid": child_pid,
            "child_dead_verified": child_dead_verified,
            "audit_ok": False,
            "error": str(exc),
        }


# ============================================================================
# Deep Parent-Side Report Verification (NEVER trusts worker rc == 0 alone!)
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
    Independently verify every deterministic, security, resource, coexistence, monitor, and
    high-water invariant of `worker_report.json` from the parent controller.
    """
    errors: List[str] = []

    if not Path(report_path).is_file():
        return {
            "verified": False,
            "errors": [f"MISSING_WORKER_REPORT:{report_path}"],
            "recomputed_deterministic_payload_sha256": None,
        }

    try:
        rep = worker_v2.load_json_strict(Path(report_path))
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

    recomputed_sha = worker_v2.canonical_json_sha256(det)
    if reported_sha != recomputed_sha:
        errors.append(
            f"DETERMINISTIC_PAYLOAD_SHA_MISMATCH:reported={reported_sha},recomputed={recomputed_sha}"
        )

    if det.get("schema") != worker_v2.WORKER_OUTPUT_SCHEMA:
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
    expected_ids = list(worker_v2.SYNTHETIC_CELL_IDS)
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
            if not worker_v2.is_sha256_hex(uf_sha):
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
        elif worker_v2.VAULT_EACCES_PROBE_PATH.exists() or expected_mode == "gpu-live":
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

    # Strict GPU-live deep verification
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

        fp32_chk = det.get("fp32_deterministic_checks")
        if not isinstance(fp32_chk, dict) or not fp32_chk or not all(v is True for v in fp32_chk.values()):
            errors.append(f"FP32_DETERMINISTIC_CHECKS_FAILED:{fp32_chk}")

        max_inc_limit = (
            worker_v2.MAX_INCREMENTAL_BYTES
            if auth_info is None
            else int(auth_info["max_incremental_bytes"])
        )
        min_free_limit = (
            worker_v2.MIN_FREE_BYTES
            if auth_info is None
            else int(auth_info["min_free_bytes"])
        )

        # Device identity & expected_gpu_uuid
        dev_id = op.get("device_identity")
        if not isinstance(dev_id, dict):
            errors.append("DEVICE_IDENTITY_MISSING")
        else:
            if dev_id.get("device_count") != 1 or "H800" not in str(dev_id.get("cuda_device_name") or ""):
                errors.append(f"DEVICE_NOT_SINGLE_H800:{dev_id}")
            if auth_info is not None and auth_info.get("expected_gpu_uuid") is not None:
                if dev_id.get("gpu_uuid") != auth_info["expected_gpu_uuid"]:
                    errors.append(
                        f"GPU_UUID_MISMATCH:got={dev_id.get('gpu_uuid')},expected={auth_info['expected_gpu_uuid']}"
                    )

        # Admission verification
        adm = op.get("admission")
        eff_cap_b: Optional[int] = None
        hard_cap_b: Optional[int] = None
        if not isinstance(adm, dict) or adm.get("admitted") is not True:
            errors.append(f"ADMISSION_NOT_ADMITTED:{adm}")
        else:
            try:
                eff_cap_b = worker_v2.require_nonneg_int(
                    adm.get("effective_total_incremental_cap_bytes"), "effective_cap_bytes"
                )
                hard_cap_b = worker_v2.require_nonneg_int(
                    adm.get("hard_incremental_cap_bytes"), "hard_incremental_cap_bytes"
                )
                if eff_cap_b > max_inc_limit or hard_cap_b > max_inc_limit:
                    errors.append(
                        f"ADMISSION_CAP_EXCEEDS_LIMIT:eff={eff_cap_b},hard={hard_cap_b},limit={max_inc_limit}"
                    )
            except ValueError as exc:
                errors.append(f"ADMISSION_BAD_BYTES:{exc}")

        # Envelope zero-extrapolation checks
        env_rep = op.get("safe_operating_envelope")
        if not isinstance(env_rep, dict):
            errors.append("SAFE_OPERATING_ENVELOPE_MISSING")
        else:
            if env_rep.get("sentinel_verdict") != "PASS":
                errors.append(f"ENVELOPE_VERDICT_NOT_PASS:{env_rep.get('sentinel_verdict')!r}")
            if env_rep.get("all_5_cells_passed") is not True:
                errors.append("ENVELOPE_ALL_5_CELLS_NOT_TRUE")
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

        # Every cell's raw integer-byte VRAM & stage checkpoints
        if isinstance(rt_cells, list):
            for rec in rt_cells:
                if not isinstance(rec, dict):
                    errors.append("RUNTIME_CELL_NOT_DICT")
                    continue
                cid = str(rec.get("cell_id"))
                if rec.get("status") != worker_v2.STATUS_PASS_WITHIN_CAP_BYTES:
                    errors.append(f"CELL_STATUS_NOT_PASS:{cid}:{rec.get('status')!r}")
                if rec.get("all_outputs_finite") is not True:
                    errors.append(f"CELL_OUTPUTS_NOT_FINITE:{cid}")
                if rec.get("n_decoys_scored") != worker_v2.POOL_TOTAL_DECOYS:
                    errors.append(f"CELL_DECOYS_MISMATCH:{cid}:{rec.get('n_decoys_scored')!r}")
                if rec.get("gpu_occupier_non_interference_ok") is not True:
                    errors.append(f"CELL_COEXISTENCE_FAILED:{cid}")

                stages = rec.get("stage_vram_checkpoints")
                if not isinstance(stages, dict):
                    errors.append(f"CELL_STAGES_MISSING:{cid}")
                else:
                    for st_name in worker_v2.REQUIRED_STAGE_CHECKPOINTS:
                        st_obj = stages.get(st_name)
                        if not isinstance(st_obj, dict):
                            errors.append(f"CELL_STAGE_MISSING:{cid}:{st_name}")
                            continue
                        if st_obj.get("passed") is not True:
                            errors.append(f"CELL_STAGE_NOT_PASSED:{cid}:{st_name}")
                        try:
                            pr_b = worker_v2.require_nonneg_int(
                                st_obj.get("peak_reserved_bytes"), "peak_reserved_bytes"
                            )
                            ti_b = worker_v2.require_nonneg_int(
                                st_obj.get("total_incremental_used_bytes"),
                                "total_incremental_used_bytes",
                            )
                            fr_b = worker_v2.require_nonneg_int(
                                st_obj.get("free_bytes"), "free_bytes"
                            )
                            if eff_cap_b is not None and pr_b > eff_cap_b:
                                errors.append(f"STAGE_PEAK_EXCEEDS_EFF_CAP:{cid}:{st_name}:{pr_b}>{eff_cap_b}")
                            if pr_b > max_inc_limit:
                                errors.append(f"STAGE_PEAK_EXCEEDS_MAX:{cid}:{st_name}:{pr_b}>{max_inc_limit}")
                            if hard_cap_b is not None and ti_b > hard_cap_b:
                                errors.append(f"STAGE_INC_EXCEEDS_HARD_CAP:{cid}:{st_name}:{ti_b}>{hard_cap_b}")
                            if ti_b > max_inc_limit:
                                errors.append(f"STAGE_INC_EXCEEDS_MAX:{cid}:{st_name}:{ti_b}>{max_inc_limit}")
                            if fr_b < min_free_limit:
                                errors.append(f"STAGE_FREE_BELOW_MIN:{cid}:{st_name}:{fr_b}<{min_free_limit}")
                        except ValueError as exc:
                            errors.append(f"STAGE_BAD_INT_BYTES:{cid}:{st_name}:{exc}")

        # Cumulative high-water ledger verification
        hw = op.get("job_high_water_ledger")
        if not isinstance(hw, dict):
            errors.append("JOB_HIGH_WATER_LEDGER_MISSING")
        else:
            try:
                hw_pr = worker_v2.require_nonneg_int(
                    hw.get("job_peak_reserved_bytes"), "job_peak_reserved_bytes"
                )
                hw_inc = worker_v2.require_nonneg_int(
                    hw.get("job_peak_total_incremental_bytes"), "job_peak_total_incremental_bytes"
                )
                hw_free = worker_v2.require_nonneg_int(
                    hw.get("job_min_free_bytes"), "job_min_free_bytes"
                )
                if eff_cap_b is not None and hw_pr > eff_cap_b:
                    errors.append(f"HIGH_WATER_PEAK_EXCEEDS_EFF_CAP:{hw_pr}>{eff_cap_b}")
                if hw_pr > max_inc_limit or hw_inc > max_inc_limit:
                    errors.append(f"HIGH_WATER_EXCEEDS_MAX:{hw_pr},{hw_inc}>{max_inc_limit}")
                if hard_cap_b is not None and hw_inc > hard_cap_b:
                    errors.append(f"HIGH_WATER_INC_EXCEEDS_HARD_CAP:{hw_inc}>{hard_cap_b}")
                if hw_free < min_free_limit:
                    errors.append(f"HIGH_WATER_FREE_BELOW_MIN:{hw_free}<{min_free_limit}")
            except ValueError as exc:
                errors.append(f"HIGH_WATER_BAD_BYTES:{exc}")

        # Background monitor verification
        mon = op.get("background_monitor")
        if not isinstance(mon, dict):
            errors.append("BACKGROUND_MONITOR_SUMMARY_MISSING")
        else:
            if mon.get("violation") is not None:
                errors.append(f"MONITOR_VIOLATION_PRESENT:{mon.get('violation')}")
            if mon.get("monitor_telemetry_error") is not None:
                errors.append(f"MONITOR_TELEMETRY_ERROR:{mon.get('monitor_telemetry_error')}")
            if mon.get("monitor_external_violation") is not None:
                errors.append(f"MONITOR_EXTERNAL_VIOLATION:{mon.get('monitor_external_violation')}")
            m_free = mon.get("monitor_min_free_bytes")
            if m_free is not None and (isinstance(m_free, bool) or not isinstance(m_free, int) or m_free < min_free_limit):
                errors.append(f"MONITOR_MIN_FREE_BELOW_LIMIT:{m_free}<{min_free_limit}")
            m_inc = mon.get("monitor_max_total_incremental_bytes")
            if m_inc is not None and (isinstance(m_inc, bool) or not isinstance(m_inc, int) or m_inc > max_inc_limit):
                errors.append(f"MONITOR_MAX_INC_EXCEEDS_LIMIT:{m_inc}>{max_inc_limit}")

        # External coexistence & post-cleanup verification
        coex = op.get("external_coexistence_audit")
        if not isinstance(coex, dict) or coex.get("all_checks_non_interference_ok") is not True:
            errors.append(f"EXTERNAL_COEXISTENCE_FAILED:{coex}")
        post_cln = op.get("post_cleanup_audit")
        if (
            not isinstance(post_cln, dict)
            or post_cln.get("cleanup_verified_ok") is not True
            or post_cln.get("non_interference_ok") is not True
        ):
            errors.append(f"POST_CLEANUP_AUDIT_FAILED:{post_cln}")

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "recomputed_deterministic_payload_sha256": recomputed_sha,
    }


# ============================================================================
# Core Controller Orchestration (Atomic Claim, Isolation, Timeout, Deep Verify)
# ============================================================================


def run_controller_programmatic(
    args: argparse.Namespace,
    *,
    _test_worker_override: Optional[Path] = None,
    _test_expected_feature_shas: Optional[Dict[str, str]] = None,
    _test_post_kill_audit_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], int]:
    """
    Execute single-shot controller lifecycle with atomic parent-owned claim ledger,
    isolated child workspace, kernel seccomp-bpf network isolation, timeout pgid SIGKILL,
    and deep parent-side verification. Never auto-retries.
    """
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}"
        )

    worker_path = WORKER_PATH if _test_worker_override is None else Path(_test_worker_override).resolve()
    _check_regular_non_symlink(Path(__file__), "CONTROLLER")
    _check_regular_non_symlink(worker_path, "WORKER")
    _check_regular_non_symlink(SPEC_PATH, "SPEC")

    controller_sha = worker_v2.sha256_file(Path(__file__).resolve())
    worker_sha = worker_v2.sha256_file(worker_path)
    if args.expected_worker_sha256 is not None:
        if not worker_v2.is_sha256_hex(args.expected_worker_sha256):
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

    use_nobody_drop = False
    if caller_euid == 0:
        use_nobody_drop = True
        privilege_mode = "root_dropped_to_nobody_65534"
    elif (
        args.mode == "cpu-dryrun"
        and (caller_uid, caller_euid, caller_gid, caller_egid)
        == (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID)
        and caller_groups == []
    ):
        privilege_mode = "already_unprivileged_nobody_65534_cpu_dryrun"
    elif args.mode == "cpu-dryrun":
        privilege_mode = "non_root_cpu_dryrun_fallback"
    else:
        raise RuntimeError(
            "ERR_GPU_LIVE_CONTROLLER_REQUIRES_ROOT_FOR_PARENT_EXCLUSIVE_LEDGER:"
            f"uid={caller_uid},euid={caller_euid},gid={caller_gid},egid={caller_egid}"
        )

    ledger_dir = _ensure_parent_exclusive_ledger_dir(
        Path(args.ledger_dir), caller_euid=caller_euid
    )
    out_dir = Path(args.output_dir).resolve()
    lock_path = Path(args.lock_file)
    _verify_existing_lock_not_symlink(lock_path)

    # Validate output_dir MUST NOT pre-exist (never mutates existing directory!)
    if os.path.lexists(str(out_dir)):
        raise RuntimeError(f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir}")
    if not out_dir.parent.is_dir():
        raise RuntimeError(f"ERR_OUTPUT_DIR_PARENT_MISSING:{out_dir.parent}")

    auth_info: Optional[Dict[str, Any]] = None
    if args.mode == "gpu-live":
        if args.skip_ckpt_sha:
            raise RuntimeError("ERR_GPU_LIVE_FORBIDS_SKIP_CKPT_SHA")
        if not args.authorization_receipt:
            raise RuntimeError(
                "ERR_GPU_LIVE_MISSING_AUTH_RECEIPT:"
                " controller refuses gpu-live without --authorization-receipt"
            )
        auth_info = worker_v2.validate_gpu_authorization_receipt_v2(
            Path(args.authorization_receipt),
            worker_path=worker_path,
            controller_path=Path(__file__).resolve(),
            spec_path=SPEC_PATH,
            expected_run_id=args.run_id,
            expected_output_dir=out_dir,
            expected_ledger_dir=ledger_dir,
            expected_lock_path=lock_path,
        )
        run_id = str(auth_info["run_id"])
        if timeout_s > int(auth_info["timeout_s"]):
            raise RuntimeError(
                f"ERR_TIMEOUT_EXCEEDS_RECEIPT:requested={timeout_s},receipt={auth_info['timeout_s']}"
            )
    else:
        run_id = args.run_id if args.run_id is not None else out_dir.name
        if not worker_v2.is_clean_run_id(run_id):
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
        "output_dir": str(out_dir),
        "ledger_dir": str(ledger_dir),
        "lock_file": str(lock_path),
        "authorization_receipt_sha256": (
            None if auth_info is None else auth_info["receipt_sha256"]
        ),
    }
    claim_sha = _write_excl_json_mode(
        claim_path, claim_obj, mode=0o600, err_code="ERR_RUN_ID_ALREADY_CLAIMED"
    )

    # Create fresh child workspace owned by nobody (atomic os.mkdir — fails if pre-existing!)
    try:
        os.mkdir(str(out_dir), 0o755)
    except FileExistsError as exc:
        raise RuntimeError(f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir}") from exc

    mpl_dir = out_dir / "_mpl_cache"
    os.mkdir(str(mpl_dir), 0o755)
    if use_nobody_drop:
        os.chown(out_dir, NOBODY_UID, NOBODY_GID)
        os.chown(mpl_dir, NOBODY_UID, NOBODY_GID)

    worker_report_path = out_dir / WORKER_REPORT_FILENAME
    opt_flags: List[str] = ["-O"] if not __debug__ else []
    expected_opt_flag = 1 if not __debug__ else 0

    cmd: List[str] = [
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
    if args.authorization_receipt:
        cmd.extend(["--authorization-receipt", str(Path(args.authorization_receipt).resolve())])
    if args.skip_ckpt_sha:
        cmd.append("--skip-ckpt-sha")

    child_env = _build_child_env(args.mode, mpl_dir)

    def _child_preexec() -> None:
        if use_nobody_drop:
            os.setgroups([])
            os.setgid(NOBODY_GID)
            os.setuid(NOBODY_UID)
        install_kernel_seccomp_network_isolation()

    started_at_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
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

    timed_out = False
    killed_pgid: Optional[int] = None
    child_dead_verified = False
    post_kill_audit: Optional[Dict[str, Any]] = None
    stdout_text = ""
    stderr_text = ""

    try:
        stdout_text, stderr_text = proc.communicate(timeout=timeout_s)
        worker_rc = int(proc.returncode)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        killed_pgid = int(proc.pid)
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
        # Wait briefly for kernel reap and verify dead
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
                child_dead_verified=child_dead_verified,
            )

    elapsed_s = round(time.perf_counter() - t0, 4)
    finished_at_utc = datetime.now(timezone.utc).isoformat()
    shutil.rmtree(mpl_dir, ignore_errors=True)

    worker_report_exists = worker_report_path.is_file()
    worker_report_sha = (
        worker_v2.sha256_file(worker_report_path) if worker_report_exists else None
    )

    deep_verify: Optional[Dict[str, Any]] = None
    det_payload_sha: Optional[str] = None
    final_rc: int
    status: str

    if timed_out:
        status = "TIMEOUT_KILLED"
        final_rc = EXIT_TIMEOUT_KILLED
    elif worker_rc != 0:
        status = "WORKER_FAILED"
        final_rc = worker_rc if worker_rc > 0 else 2
        if worker_report_exists:
            try:
                loaded = worker_v2.load_json_strict(worker_report_path)
                if isinstance(loaded, dict) and isinstance(
                    loaded.get("deterministic_payload_sha256"), str
                ):
                    det_payload_sha = loaded["deterministic_payload_sha256"]
            except Exception:
                det_payload_sha = None
    else:
        require_nobody = use_nobody_drop or (args.mode == "gpu-live") or (
            caller_uid == NOBODY_UID and caller_gid == NOBODY_GID and caller_groups == []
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
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "external_wallclock_s": elapsed_s,
        "worker_returncode": worker_rc,
        "timed_out": timed_out,
        "killed_pgid": killed_pgid,
        "child_dead_verified": child_dead_verified if timed_out else True,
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1A Trusted Controller for Synthetic 1x H800 Sentinel (V2)"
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
        help="Parent-exclusive ledger directory (0700 0:0 when root, unreachable by nobody).",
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
        help="Unique clean run slug [A-Za-z0-9._-]+ (bound to receipt in gpu-live).",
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
        help="Cryptographic V2 authorization receipt JSON (mandatory in --mode gpu-live).",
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
            f"deep_verification={ledger.get('deep_verification')}\n"
            f"{ledger.get('worker_stderr_tail', '')}\n"
        )
        return rc
    if ledger.get("deterministic_payload_sha256"):
        sys.stdout.write(ledger["deterministic_payload_sha256"] + "\n")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
