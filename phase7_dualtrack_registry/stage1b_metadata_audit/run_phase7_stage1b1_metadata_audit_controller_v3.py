#!/usr/bin/env python3
"""
Phase 7 Stage-1B-1 Trusted Controller for Offline Pure-CPU Metadata Audit (V3).

Pure-stdlib trusted controller closing all `Codex #1 s461.3`, `Codex #1 s463.3 #1-#3`,
and `Codex #1 s465.3 #1-#2` requirements:
- Authorize-Before-Touch + Mandatory External Frozen `--approval-manifest` in `--mode live-offline`:
  1. Validates `--authorization-receipt` (`phase7_stage1b1_metadata_audit_authorization_v3`) AND
     mandatory independent external frozen `--approval-manifest`
     (`phase7_stage1b1_metadata_audit_approval_manifest_v3`, zero optional fallback) FIRST,
     binding `run_id`, 40-hex `approved_git_commit`, ALL 4 V3 file SHA-256s +
     `dualtrack_registry_v3_sha256`, 3 manifest SHA-256s, `output_dir`, `ledger_dir`, and all 5
     resource limits — BEFORE touching ANY of the 3 run manifests, tool binaries, or payloads!
  2. Enforces `os.geteuid() == 0` in controller (`0700 0:0` ledger dir kernel-unreachable by
     `nobody` child; non-root fallback strictly restricted to `--mode synthetic-gate0`).
  3. Reads ONLY the 3 manifest files' raw bytes (`lstat` + `O_NOFOLLOW` + `fstat` dev/ino match)
     and verifies ALL THREE SHA-256 digests against the receipt BEFORE touching ANY tool asset,
     ANY payload member, or creating any claim/output dir (`ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS`,
     `tool_asset_reads == 0`, `payload_member_reads == 0`).
  4. Forwards BOTH `--authorization-receipt` AND `--approval-manifest` to the `nobody` worker so
     parent and child verify the EXACT SAME external frozen approval manifest!
- Atomic one-shot `claim_<run_id>.json` (`O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW`, `0o600`)
  written BEFORE creating `--output-dir` or spawning any child.
- Everything after `claim_<run_id>.json` is wrapped inside `try ... except` guaranteeing
  `terminal_<run_id>.json` on ANY post-claim error with `retry_attempted = False` and non-zero exit.
- Linux x86_64 `ctypes` `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `SECCOMP_MODE_FILTER` blocking
  `SYS_socket(41)` for `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_VSOCK` & non-x86_64 compat arch
  with `EACCES (13)`, preserving `AF_UNIX`, with ZERO Python `socket` import and ZERO proxy mutation.
- On timeout: kills `worker_pgid` (`SIGKILL`), reaps child, AND scans `/proc/[0-9]*/stat` confirming
  zero non-zombie processes remain in `worker_pgid` (`descendants_reaped_verified == True`).
- Deep parent-side verification of `worker_report.json` V3 (including global identity & query-key
  uniqueness audit and zero-TOCTOU pre-member-access manifest verification; NEVER accepts `rc=0` alone!).
- ZERO `ast.Assert`, ZERO banned imports, ZERO cross-version `_v1`/`_v2` imports.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import platform
import re
import signal
import stat
import struct
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REGISTRY_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(REGISTRY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase7_stage1b1_metadata_audit_worker_v3 as worker_v3  # noqa: E402

PROTENIX_PY = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/"
    "miniconda/envs/protenix/bin/python"
)
WORKER_PATH = THIS_DIR / "phase7_stage1b1_metadata_audit_worker_v3.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V3.md"
GATE0_TEST_PATH = THIS_DIR / "test_phase7_stage1b1_metadata_audit_gate0_v3.py"
FROZEN_REGISTRY_V3_PATH = REGISTRY_DIR / "dualtrack_registry_v3.py"
EXPECTED_REGISTRY_V3_SHA256 = worker_v3.EXPECTED_REGISTRY_V3_SHA256
VAULT_EACCES_PROBE_PATH = worker_v3.VAULT_EACCES_PROBE_PATH

NOBODY_UID = worker_v3.NOBODY_UID
NOBODY_GID = worker_v3.NOBODY_GID
LOCKED_TOKEN_CAP = worker_v3.LOCKED_TOKEN_CAP
PARTITIONS_ORDER = ("A_DEV", "B_DEV", "B_TEST", "A_TEST", "QUARANTINED")

CLAIM_SCHEMA = "phase7_stage1b1_controller_claim_v3"
LEDGER_SCHEMA = "phase7_stage1b1_controller_terminal_ledger_v3"
WORKER_REPORT_SCHEMA = worker_v3.WORKER_REPORT_SCHEMA
WORKER_REPORT_FILENAME = "worker_report.json"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{3,128}$")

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
    (plus any non-x86_64 compat syscall arch) with `EACCES (13)`, while allowing
    `AF_UNIX (1)` local IPC.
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
    """Install `PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` in child pre-exec."""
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


def canonical_json_bytes(obj: Any) -> bytes:
    return worker_v3.canonical_json_bytes(obj)


def canonical_json_sha256(obj: Any) -> str:
    return worker_v3.canonical_json_sha256(obj)


def sha256_file(path: Path) -> str:
    return worker_v3.sha256_file(path)


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value) is not None


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _check_regular_non_symlink(path: Path, label: str) -> os.stat_result:
    try:
        st = os.lstat(str(path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_MISSING_{label}:{path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN_{label}:{path}")
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"ERR_NOT_REGULAR_FILE_{label}:{path}")
    return st


def _write_excl_json(path: Path, obj: Dict[str, Any], mode: int = 0o600) -> str:
    raw = (
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(raw).hexdigest()


def _prepare_and_verify_ledger_dir(ledger_dir: Path, caller_euid: int) -> Path:
    """
    Verify or create parent-exclusive ledger directory (`0700 0:0` when root, non-symlink).
    NEVER mutates permissions or ownership of a pre-existing directory!
    """
    if os.path.lexists(str(ledger_dir)):
        st = os.lstat(str(ledger_dir))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"ERR_LEDGER_DIR_INVALID_TYPE:{ledger_dir}")
        if (st.st_mode & 0o777) != 0o700:
            raise RuntimeError(
                f"ERR_LEDGER_DIR_INSECURE_MODE:{ledger_dir}:mode={oct(st.st_mode & 0o777)}"
            )
        if caller_euid == 0 and (st.st_uid != 0 or st.st_gid != 0):
            raise RuntimeError(
                f"ERR_LEDGER_DIR_NOT_ROOT_OWNED:{ledger_dir}:uid={st.st_uid},gid={st.st_gid}"
            )
        if caller_euid != 0 and st.st_uid != caller_euid:
            raise RuntimeError(
                f"ERR_LEDGER_DIR_NOT_CALLER_OWNED:{ledger_dir}:uid={st.st_uid},caller={caller_euid}"
            )
        return ledger_dir.resolve()

    ledger_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(str(ledger_dir), 0o700)
    except FileExistsError:
        pass
    st = os.lstat(str(ledger_dir))
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"ERR_LEDGER_DIR_INVALID_TYPE:{ledger_dir}")
    if (st.st_mode & 0o777) != 0o700:
        raise RuntimeError(
            f"ERR_LEDGER_DIR_INSECURE_MODE:{ledger_dir}:mode={oct(st.st_mode & 0o777)}"
        )
    if caller_euid == 0 and (st.st_uid != 0 or st.st_gid != 0):
        raise RuntimeError(
            f"ERR_LEDGER_DIR_NOT_ROOT_OWNED:{ledger_dir}:uid={st.st_uid},gid={st.st_gid}"
        )
    if caller_euid != 0 and st.st_uid != caller_euid:
        raise RuntimeError(
            f"ERR_LEDGER_DIR_NOT_CALLER_OWNED:{ledger_dir}:uid={st.st_uid},caller={caller_euid}"
        )
    return ledger_dir.resolve()


def find_live_pids_in_pgid(pgid: int) -> List[int]:
    """Scan `/proc/[0-9]*/stat` and return all live non-zombie PIDs belonging to `pgid`."""
    live: List[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return live
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        info = worker_v3._read_proc_stat_entry(pid)
        if info is None:
            continue
        state, _ppid, pgrp = info
        if state in ("Z", "X", "x"):
            continue
        if pgrp == pgid:
            live.append(pid)
    live.sort()
    return live


def kill_pgid_and_verify_reaped(
    proc: subprocess.Popen[str],
    worker_pgid: int,
) -> Tuple[bool, List[int], str, str]:
    """
    Send `SIGKILL` to `worker_pgid`, reap worker process, and scan `/proc` confirming
    zero live non-zombie processes remain in `worker_pgid` (`descendants_reaped_verified == True`).
    """
    try:
        os.killpg(worker_pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass

    stdout_s = ""
    stderr_s = ""
    try:
        stdout_s, stderr_s = proc.communicate(timeout=15)
    except Exception:
        stdout_s, stderr_s = "", "child process group killed on timeout"

    surviving: List[int] = []
    for _ in range(30):
        surviving = find_live_pids_in_pgid(worker_pgid)
        if not surviving and not worker_v3._is_pid_alive_nonzombie(proc.pid):
            break
        try:
            os.killpg(worker_pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for spid in surviving:
            try:
                os.kill(spid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.05)

    surviving = find_live_pids_in_pgid(worker_pgid)
    reaped_ok = len(surviving) == 0 and (not worker_v3._is_pid_alive_nonzombie(proc.pid))
    return reaped_ok, surviving, stdout_s, stderr_s


def _check_no_forbidden_keys(obj: Any, errors: List[str], path: str = "deterministic_payload") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in worker_v3.FORBIDDEN_DETERMINISTIC_KEYS:
                errors.append(f"FORBIDDEN_DETERMINISTIC_KEY:{path}.{k}")
            _check_no_forbidden_keys(v, errors, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_forbidden_keys(item, errors, f"{path}[{idx}]")


def verify_worker_report_deep(
    report_path: Path,
    *,
    expected_mode: str,
    expected_run_id: str,
    expected_registry_v3_sha256: str,
    require_eacces_confirmed: bool,
    require_nobody_child_identity: bool,
    require_network_isolation: bool = True,
    expected_opt_flag: Optional[int] = None,
) -> Tuple[bool, List[str], Optional[str], Optional[str]]:
    """
    Deep parent-side independent verification of `worker_report.json` (V3).
    NEVER accepts child `rc=0` alone!
    """
    errors: List[str] = []
    try:
        _check_regular_non_symlink(report_path, "WORKER_REPORT")
    except RuntimeError as exc:
        return False, [str(exc)], None, None

    report_sha = sha256_file(report_path)
    try:
        report = worker_v3.load_json_strict(report_path)
    except Exception as exc:
        return False, [f"ERR_REPORT_JSON_PARSE:{exc}"], report_sha, None

    if not isinstance(report, Mapping):
        return False, ["ERR_REPORT_NOT_MAPPING"], report_sha, None

    expected_top_keys = {
        "deterministic_payload",
        "deterministic_payload_sha256",
        "operational_metadata",
    }
    if set(report.keys()) != expected_top_keys:
        errors.append(f"ERR_REPORT_TOP_KEYS_MISMATCH:actual={sorted(report.keys())}")
        return False, errors, report_sha, None

    det = report["deterministic_payload"]
    claimed_sha = report["deterministic_payload_sha256"]
    op = report["operational_metadata"]

    if not isinstance(det, Mapping) or not isinstance(op, Mapping):
        errors.append("ERR_REPORT_SECTIONS_NOT_MAPPINGS")
        return False, errors, report_sha, None

    # 1. Independently recompute deterministic_payload_sha256
    try:
        recomputed_sha = canonical_json_sha256(det)
    except Exception as exc:
        errors.append(f"ERR_DETERMINISTIC_PAYLOAD_SERIALIZE:{exc}")
        return False, errors, report_sha, None

    if not is_sha256_hex(claimed_sha) or claimed_sha != recomputed_sha:
        errors.append(
            f"ERR_DETERMINISTIC_SHA_MISMATCH:claimed={claimed_sha!r},recomputed={recomputed_sha}"
        )

    # 2. Scan for forbidden operational keys inside deterministic_payload
    _check_no_forbidden_keys(det, errors)

    # 3. Core schema, mode, verdict, resource limits, and V3 SHA binding
    if det.get("schema") != WORKER_REPORT_SCHEMA:
        errors.append(f"ERR_REPORT_SCHEMA_MISMATCH:{det.get('schema')!r}")
    if det.get("mode") != expected_mode:
        errors.append(
            f"ERR_REPORT_MODE_MISMATCH:actual={det.get('mode')!r},expected={expected_mode!r}"
        )
    if det.get("audit_verdict") != "AUDIT_PASS_CLEAN":
        errors.append(f"ERR_AUDIT_VERDICT_NOT_CLEAN:{det.get('audit_verdict')!r}")
    if det.get("resource_limit_violation_codes") != []:
        errors.append(f"ERR_RESOURCE_LIMIT_VIOLATIONS:{det.get('resource_limit_violation_codes')!r}")
    if det.get("registry_v3_sha256") != expected_registry_v3_sha256:
        errors.append(
            f"ERR_REGISTRY_V3_SHA_MISMATCH:report={det.get('registry_v3_sha256')!r},"
            f"expected={expected_registry_v3_sha256!r}"
        )
    if not is_sha256_hex(det.get("registry_v3_deterministic_payload_sha256")):
        errors.append("ERR_INVALID_V3_DET_SHA")

    # 4. V3 Closure #1: Global Identity & Query-Key Uniqueness Audit (`Codex #1 s465.3 #1`)
    gia = det.get("global_identity_uniqueness_audit")
    if not isinstance(gia, Mapping):
        errors.append("ERR_MISSING_GLOBAL_IDENTITY_UNIQUENESS_AUDIT")
    else:
        if gia.get("identity_uniqueness_verified") is not True:
            errors.append(f"ERR_GLOBAL_IDENTITY_UNIQUENESS_FAILED:{gia.get('collision_kinds')!r}")
        if gia.get("checked_before_screening_tools") is not True:
            errors.append("ERR_GLOBAL_IDENTITY_NOT_CHECKED_BEFORE_TOOLS")
        if gia.get("violation_count") != 0:
            errors.append(f"ERR_GLOBAL_IDENTITY_VIOLATION_COUNT_NONZERO:{gia.get('violation_count')!r}")
        for lkey in (
            "collision_kinds",
            "offending_h80_ids",
            "offending_entry_ids",
            "offending_canonical_chain_ids",
            "offending_query_keys",
            "alias_mismatches",
            "violations",
        ):
            if gia.get(lkey) != []:
                errors.append(f"ERR_GLOBAL_IDENTITY_NONEMPTY:{lkey}")

    # 5. Candidate Graph Completeness Audit verification
    cgc = det.get("candidate_graph_completeness_audit")
    if not isinstance(cgc, Mapping):
        errors.append("ERR_MISSING_CANDIDATE_GRAPH_COMPLETENESS_AUDIT")
    else:
        if cgc.get("graph_complete") is not True:
            errors.append(f"ERR_CANDIDATE_GRAPH_NOT_COMPLETE:{cgc.get('conflict_graph_edge_audit')!r}")
        if cgc.get("conflict_graph_edge_audit") != "AUDITED_COMPLETE":
            errors.append(
                f"ERR_CONFLICT_GRAPH_EDGE_AUDIT_NOT_COMPLETE:{cgc.get('conflict_graph_edge_audit')!r}"
            )
        if cgc.get("global_identity_uniqueness_verified") is not True:
            errors.append("ERR_CANDIDATE_GRAPH_IDENTITY_UNIQUENESS_NOT_VERIFIED")
        if cgc.get("global_identity_violation_count") != 0:
            errors.append("ERR_CANDIDATE_GRAPH_IDENTITY_VIOLATIONS_NONZERO")
        if cgc.get("every_candidate_has_protein_and_rna_verified") is not True:
            errors.append("ERR_CANDIDATE_PROTEIN_RNA_NOT_VERIFIED")
        for gkey in (
            "missing_candidate_protein_entries",
            "unaudited_protein_entries",
            "missing_candidate_rna_entries",
            "unaudited_rna_entries",
            "missing_bridge_audit_entries",
            "global_candidate_chain_collisions",
            "global_candidate_query_key_collisions",
            "global_alias_mismatch_entries",
        ):
            if cgc.get(gkey) != []:
                errors.append(f"ERR_CANDIDATE_GRAPH_GAP_NONEMPTY:{gkey}")

    # 6. Exact 5-partition conservation at entry, component, and enrolled levels
    pc = det.get("partition_conservation")
    if not isinstance(pc, Mapping):
        errors.append("ERR_MISSING_PARTITION_CONSERVATION")
    else:
        entry_lvl = pc.get("entry_level")
        comp_lvl = pc.get("component_level")
        enr_lvl = pc.get("enrolled_representative_level")

        total_entries: Optional[int] = None
        total_components: Optional[int] = None

        if not isinstance(entry_lvl, Mapping) or not isinstance(entry_lvl.get("by_partition"), Mapping):
            errors.append("ERR_MISSING_ENTRY_LEVEL_CONSERVATION")
        else:
            eb = entry_lvl["by_partition"]
            if set(eb.keys()) != set(PARTITIONS_ORDER):
                errors.append(f"ERR_ENTRY_PARTITIONS_SET:{sorted(eb.keys())}")
            elif not all(_is_nonneg_int(eb[p]) for p in PARTITIONS_ORDER):
                errors.append("ERR_ENTRY_PARTITION_NONINT")
            elif not _is_nonneg_int(entry_lvl.get("total_entries")):
                errors.append("ERR_TOTAL_ENTRIES_NONINT")
            else:
                total_entries = int(entry_lvl["total_entries"])
                if sum(int(eb[p]) for p in PARTITIONS_ORDER) != total_entries:
                    errors.append(
                        f"ERR_ENTRY_CONSERVATION_SUM_MISMATCH:sum={sum(int(eb[p]) for p in PARTITIONS_ORDER)},total={total_entries}"
                    )

        if not isinstance(comp_lvl, Mapping) or not isinstance(comp_lvl.get("by_partition"), Mapping):
            errors.append("ERR_MISSING_COMPONENT_LEVEL_CONSERVATION")
        else:
            cb = comp_lvl["by_partition"]
            if set(cb.keys()) != set(PARTITIONS_ORDER):
                errors.append(f"ERR_COMPONENT_PARTITIONS_SET:{sorted(cb.keys())}")
            elif not all(_is_nonneg_int(cb[p]) for p in PARTITIONS_ORDER):
                errors.append("ERR_COMPONENT_PARTITION_NONINT")
            elif not _is_nonneg_int(comp_lvl.get("total_components")):
                errors.append("ERR_TOTAL_COMPONENTS_NONINT")
            else:
                total_components = int(comp_lvl["total_components"])
                if sum(int(cb[p]) for p in PARTITIONS_ORDER) != total_components:
                    errors.append(
                        f"ERR_COMPONENT_CONSERVATION_SUM_MISMATCH:sum={sum(int(cb[p]) for p in PARTITIONS_ORDER)},total={total_components}"
                    )

        if not isinstance(enr_lvl, Mapping) or not isinstance(enr_lvl.get("by_partition"), Mapping):
            errors.append("ERR_MISSING_ENROLLED_LEVEL_CONSERVATION")
        else:
            if enr_lvl.get("token_cap") != LOCKED_TOKEN_CAP:
                errors.append(f"ERR_TOKEN_CAP_MISMATCH:{enr_lvl.get('token_cap')!r}")
            enb = enr_lvl["by_partition"]
            if set(enb.keys()) != set(PARTITIONS_ORDER):
                errors.append(f"ERR_ENROLLED_PARTITIONS_SET:{sorted(enb.keys())}")
            else:
                enr_sum = 0
                ovc_sum = 0
                q_sum = 0
                for p in PARTITIONS_ORDER:
                    prow = enb.get(p)
                    if not isinstance(prow, Mapping):
                        errors.append(f"ERR_ENROLLED_PARTITION_NOT_MAPPING:{p}")
                        continue
                    ec = prow.get("enrolled_components_count")
                    oc = prow.get("not_enrolled_over_token_cap_components_count")
                    qc = prow.get("quarantined_components_count")
                    reps = prow.get("enrolled_representative_entry_ids")
                    if not (_is_nonneg_int(ec) and _is_nonneg_int(oc) and _is_nonneg_int(qc)):
                        errors.append(f"ERR_ENROLLED_COUNTS_NONINT:{p}")
                        continue
                    if not isinstance(reps, list) or len(reps) != ec:
                        errors.append(f"ERR_ENROLLED_REPS_LEN_MISMATCH:{p}")
                    if p == "QUARANTINED" and ec != 0:
                        errors.append("ERR_QUARANTINED_HAS_ENROLLED_COMPONENTS")
                    if isinstance(comp_lvl, Mapping) and isinstance(comp_lvl.get("by_partition"), Mapping):
                        if p in comp_lvl["by_partition"] and _is_nonneg_int(comp_lvl["by_partition"][p]):
                            if ec + oc + qc != int(comp_lvl["by_partition"][p]):
                                errors.append(f"ERR_PARTITION_ENROLLED_SPLIT_MISMATCH:{p}")
                    enr_sum += int(ec)
                    ovc_sum += int(oc)
                    q_sum += int(qc)
                if enr_lvl.get("total_enrolled_components") != enr_sum:
                    errors.append("ERR_TOTAL_ENROLLED_SUM_MISMATCH")
                if enr_lvl.get("total_over_cap_components") != ovc_sum:
                    errors.append("ERR_TOTAL_OVERCAP_SUM_MISMATCH")
                if enr_lvl.get("total_quarantined_components") != q_sum:
                    errors.append("ERR_TOTAL_QUARANTINED_SUM_MISMATCH")
                if total_components is not None and (enr_sum + ovc_sum + q_sum) != total_components:
                    errors.append(
                        f"ERR_ENROLLED_TOTAL_COMPONENT_CONSERVATION:{enr_sum}+{ovc_sum}+{q_sum}!={total_components}"
                    )

    # 7. H80 Roster Equality, Global Chain Uniqueness, Denominator Conservation, & STOP_AT_ADAPTER
    h80 = det.get("h80_reconciliation")
    gap_m = det.get("stage1b2_gap_manifest")
    tb_adm = det.get("track_b_pretest_admissibility")
    ta_disc = det.get("track_a_exposure_disclosure")
    cand_aud = det.get("candidate_screening_audit")

    if not isinstance(h80, Mapping):
        errors.append("ERR_MISSING_H80_RECONCILIATION")
    else:
        n_h80 = h80.get("total_h80_items")
        if not _is_nonneg_int(n_h80) or n_h80 == 0:
            errors.append(f"ERR_INVALID_H80_TOTAL:{n_h80!r}")
        if expected_mode == "live-offline" and n_h80 != 80:
            errors.append(f"ERR_LIVE_H80_TOTAL_NOT_80:{n_h80!r}")
        if h80.get("contradiction_count") != 0:
            errors.append(f"ERR_H80_CONTRADICTIONS_NONZERO:{h80.get('contradiction_count')!r}")
        if h80.get("tool_execution_failure_count") != 0:
            errors.append(f"ERR_H80_TOOL_FAILURES_NONZERO:{h80.get('tool_execution_failure_count')!r}")
        if h80.get("global_chain_uniqueness_verified") is not True:
            errors.append("ERR_H80_GLOBAL_CHAIN_UNIQUENESS_NOT_VERIFIED")
        if h80.get("global_chain_collision_count") != 0:
            errors.append(f"ERR_H80_GLOBAL_CHAIN_COLLISIONS:{h80.get('global_chain_collision_count')!r}")
        rea = h80.get("roster_equality_audit")
        if not isinstance(rea, Mapping) or rea.get("roster_equality_verified") is not True:
            errors.append(f"ERR_H80_ROSTER_EQUALITY_NOT_VERIFIED:{rea!r}")

        for mod_key in ("h80_protein", "h80_rna_rfam"):
            mblock = h80.get(mod_key)
            if not isinstance(mblock, Mapping):
                errors.append(f"ERR_MISSING_{mod_key.upper()}")
                continue
            ass = mblock.get("assessed_count")
            unr = mblock.get("unresolved_count")
            tot = mblock.get("total_count")
            sc = mblock.get("entry_status_counts")
            if not (_is_nonneg_int(ass) and _is_nonneg_int(unr) and _is_nonneg_int(tot)):
                errors.append(f"ERR_NONINT_COUNTS_{mod_key.upper()}")
                continue
            if tot != n_h80:
                errors.append(f"ERR_TOTAL_MISMATCH_{mod_key.upper()}:{tot}!={n_h80}")
            if ass + unr != tot:
                errors.append(f"ERR_DENOM_CONSERVATION_{mod_key.upper()}:{ass}+{unr}!={tot}")
            if not isinstance(sc, Mapping) or not all(_is_nonneg_int(v) for v in sc.values()):
                errors.append(f"ERR_STATUS_COUNTS_INVALID_{mod_key.upper()}")
            elif sum(int(v) for v in sc.values()) != tot:
                errors.append(
                    f"ERR_STATUS_COUNTS_SUM_{mod_key.upper()}:{sum(int(v) for v in sc.values())}!={tot}"
                )

        rna_block = h80.get("h80_rna_rfam")
        if isinstance(rna_block, Mapping) and isinstance(gap_m, Mapping):
            rna_gaps = gap_m.get("h80_rna_rfam_gaps")
            if not isinstance(rna_gaps, Mapping) or not isinstance(
                rna_gaps.get("all_unresolved_h80_rna_ids"), list
            ):
                errors.append("ERR_MISSING_STAGE1B2_GAP_MANIFEST_RNA_IDS")
            elif len(rna_gaps["all_unresolved_h80_rna_ids"]) != rna_block.get("unresolved_count"):
                errors.append(
                    f"ERR_GAP_MANIFEST_RNA_COUNT_MISMATCH:"
                    f"{len(rna_gaps['all_unresolved_h80_rna_ids'])}!={rna_block.get('unresolved_count')}"
                )
            if rna_block.get("effective_coverage") != "COMPLETE":
                if not isinstance(tb_adm, Mapping):
                    errors.append("ERR_MISSING_TRACK_B_ADMISSIBILITY")
                else:
                    if tb_adm.get("pretest_adapter_status") != "STOP_AT_ADAPTER":
                        errors.append("ERR_INCOMPLETE_H80_MUST_STOP_AT_ADAPTER")
                    if tb_adm.get("b_dev_admissible_components_count") != 0:
                        errors.append("ERR_INCOMPLETE_H80_B_DEV_NONZERO")
                    if tb_adm.get("b_test_admissible_components_count") != 0:
                        errors.append("ERR_INCOMPLETE_H80_B_TEST_NONZERO")
                    if tb_adm.get("track_a_borrowing_permitted") is not False:
                        errors.append("ERR_TRACK_A_BORROWING_NOT_FALSE")
                if isinstance(pc, Mapping) and isinstance(pc.get("component_level"), Mapping):
                    cb = pc["component_level"].get("by_partition", {})
                    if cb.get("B_DEV", 0) != 0 or cb.get("B_TEST", 0) != 0:
                        errors.append("ERR_INCOMPLETE_H80_PARTITION_B_NONZERO")
                if not isinstance(ta_disc, Mapping) or ta_disc.get(
                    "confirmatory_rna_independence_claim_permitted"
                ) is not False:
                    errors.append("ERR_INCOMPLETE_H80_A_TEST_CONFIRMATORY_NOT_FALSE")

    if not isinstance(cand_aud, Mapping):
        errors.append("ERR_MISSING_CANDIDATE_SCREENING_AUDIT")
    else:
        if cand_aud.get("contradiction_count") != 0:
            errors.append(f"ERR_CANDIDATE_CONTRADICTIONS_NONZERO:{cand_aud.get('contradiction_count')!r}")
        if cand_aud.get("tool_execution_failure_count") != 0:
            errors.append(
                f"ERR_CANDIDATE_TOOL_FAILURES_NONZERO:{cand_aud.get('tool_execution_failure_count')!r}"
            )

    # 8. Operational checks: run_id, zero-GPU, sys_flags, pre-member manifest verification,
    #    seccomp-bpf, nobody, EACCES, resource accounting, tool receipts
    if op.get("run_id") != expected_run_id:
        errors.append(
            f"ERR_OP_RUN_ID_MISMATCH:actual={op.get('run_id')!r},expected={expected_run_id!r}"
        )
    if op.get("cuda_visible_devices") != "":
        errors.append(f"ERR_OP_CUDA_VISIBLE_DEVICES_NOT_EMPTY:{op.get('cuda_visible_devices')!r}")

    sf = op.get("sys_flags")
    if not isinstance(sf, Mapping):
        errors.append("ERR_OP_SYS_FLAGS_MISSING")
    else:
        if sf.get("isolated") != 1 or sf.get("dont_write_bytecode") != 1 or sf.get("ignore_environment") != 1:
            errors.append(f"ERR_OP_SYS_FLAGS_NOT_ISOLATED:{dict(sf)}")
        if expected_opt_flag is not None and sf.get("optimize") != expected_opt_flag:
            errors.append(
                f"ERR_OP_SYS_FLAGS_OPTIMIZE_MISMATCH:actual={sf.get('optimize')},expected={expected_opt_flag}"
            )

    pmv = op.get("preauthorized_manifest_verification")
    if not isinstance(pmv, Mapping):
        errors.append("ERR_OP_MISSING_PREAUTHORIZED_MANIFEST_VERIFICATION")
    else:
        if pmv.get("parsed_from_verified_raw_bytes_only") is not True:
            errors.append("ERR_OP_MANIFESTS_NOT_PARSED_FROM_VERIFIED_BYTES_ONLY")
        mrc = pmv.get("member_read_counters")
        if not isinstance(mrc, Mapping) or mrc.get("manifest_raw_reads") != 3:
            errors.append(f"ERR_OP_MANIFEST_RAW_READS_NOT_3:{mrc!r}")
        if expected_mode == "live-offline" and pmv.get("manifest_digests_verified_pre_member_access") is not True:
            errors.append("ERR_OP_LIVE_MANIFEST_DIGESTS_NOT_VERIFIED_PRE_MEMBER_ACCESS")

    if expected_mode == "live-offline":
        av = op.get("authorization_receipt_verification")
        if (
            not isinstance(av, Mapping)
            or not isinstance(av.get("approval_manifest_verification"), Mapping)
            or av["approval_manifest_verification"].get("independent_manifest_file_verified") is not True
        ):
            errors.append("ERR_OP_LIVE_APPROVAL_MANIFEST_NOT_INDEPENDENTLY_VERIFIED")

    if require_network_isolation:
        net = op.get("network_isolation")
        if not isinstance(net, Mapping):
            errors.append("ERR_OP_NETWORK_ISOLATION_MISSING")
        else:
            if (
                net.get("network_isolation_verified") is not True
                or net.get("no_new_privs") != 1
                or net.get("seccomp_mode") != 2
                or not _is_nonneg_int(net.get("seccomp_filters"))
                or int(net.get("seccomp_filters", 0)) < 1
                or net.get("af_inet_blocked") is not True
                or net.get("af_inet_errno") != errno.EACCES
                or net.get("af_inet6_blocked") is not True
                or net.get("af_inet6_errno") != errno.EACCES
                or net.get("af_packet_blocked") is not True
                or net.get("af_packet_errno") != errno.EACCES
                or net.get("af_vsock_blocked") is not True
                or net.get("af_vsock_errno") != errno.EACCES
            ):
                errors.append(f"ERR_OP_NETWORK_ISOLATION_NOT_VERIFIED:{dict(net)}")

    if require_nobody_child_identity:
        ident = op.get("identity")
        if not isinstance(ident, Mapping):
            errors.append("ERR_OP_MISSING_IDENTITY")
        else:
            if (
                ident.get("uid") != NOBODY_UID
                or ident.get("euid") != NOBODY_UID
                or ident.get("gid") != NOBODY_GID
                or ident.get("egid") != NOBODY_GID
                or ident.get("groups") != []
            ):
                errors.append(f"ERR_OP_CHILD_NOT_NOBODY:{dict(ident)}")

    if require_eacces_confirmed:
        ep = op.get("eacces_probe")
        if not isinstance(ep, Mapping) or ep.get("eacces_confirmed") is not True:
            errors.append(
                f"ERR_OP_EACCES_NOT_CONFIRMED:{ep.get('reason') if isinstance(ep, Mapping) else None!r}"
            )

    ra = op.get("resource_accounting")
    if not isinstance(ra, Mapping):
        errors.append("ERR_OP_MISSING_RESOURCE_ACCOUNTING")
    else:
        if ra.get("total_wall_clock_exceeded") is not False:
            errors.append("ERR_OP_TOTAL_WALL_CLOCK_EXCEEDED")
        if ra.get("memory_ceiling_exceeded") is not False:
            errors.append("ERR_OP_MEMORY_CEILING_EXCEEDED")
        cb_rss = ra.get("combined_peak_rss_bytes")
        mb_max = ra.get("max_mem_bytes")
        if not (_is_nonneg_int(cb_rss) and _is_nonneg_int(mb_max)) or int(cb_rss) > int(mb_max):
            errors.append(f"ERR_OP_RSS_ACCOUNTING_INVALID:rss={cb_rss},max={mb_max}")

    receipts = op.get("tool_execution_receipts")
    if not isinstance(receipts, list) or len(receipts) == 0:
        errors.append("ERR_OP_MISSING_TOOL_RECEIPTS")
    else:
        for r in receipts:
            if not isinstance(r, Mapping):
                errors.append("ERR_OP_TOOL_RECEIPT_NOT_MAPPING")
                continue
            if r.get("completed") is not True or r.get("returncode") != 0:
                errors.append(f"ERR_OP_TOOL_RECEIPT_NOT_COMPLETED:{r.get('tool')!r}")
            if r.get("output_eof_verified") is not True:
                errors.append(f"ERR_OP_TOOL_RECEIPT_EOF_NOT_VERIFIED:{r.get('tool')!r}")

    return len(errors) == 0, errors, report_sha, recomputed_sha


def _build_child_env() -> Dict[str, str]:
    """Build deterministic pure-CPU offline env while preserving proxy variables untouched."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    return env


def run_controller(
    args: argparse.Namespace,
    *,
    _test_post_claim_hook: Optional[Callable[[Path], None]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """
    Execute V3 single-shot controller lifecycle:
      Step 1 (`live-offline`): Validate `--authorization-receipt` + mandatory external frozen
             `--approval-manifest` FIRST (ZERO touching of the 3 manifests, tool assets, or payloads!).
      Step 2 (`live-offline`): Enforce `os.geteuid() == 0` parent/child privilege separation.
      Step 3 (`live-offline`): Verify ONLY the 3 manifests' raw bytes SHA-256 digests BEFORE
             touching ANY tool asset, ANY payload member, or creating claim/output dir!
      Step 4: Atomic one-shot `claim_<run_id>.json` + full post-claim `try...except` guaranteeing
             `terminal_<run_id>.json`, `seccomp-bpf`, `/proc` PGID reap, and deep V3 verification.
    """
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}"
        )
    if not isinstance(args.run_id, str) or _RUN_ID_RE.fullmatch(args.run_id) is None:
        raise RuntimeError(f"ERR_INVALID_RUN_ID:{args.run_id!r}")

    timeout_s = int(args.timeout_s)
    if timeout_s < 1 or timeout_s > 86400:
        raise RuntimeError(f"ERR_INVALID_TIMEOUT_S:{timeout_s}")

    limits = worker_v3.ToolResourceLimits(
        max_cmscan_wall_s=int(args.max_cmscan_wall_s),
        max_mmseqs_wall_s=int(args.max_mmseqs_wall_s),
        max_total_wall_s=int(args.max_total_wall_s),
        threads=int(args.threads),
        max_mem_mib=int(args.max_mem_mib),
    )
    limits.validate()

    _check_regular_non_symlink(Path(__file__), "CONTROLLER_V3")
    _check_regular_non_symlink(FROZEN_REGISTRY_V3_PATH, "DUALTRACK_REGISTRY_V3")
    reg_v3_sha = sha256_file(FROZEN_REGISTRY_V3_PATH)
    if reg_v3_sha != args.expected_registry_v3_sha256:
        raise RuntimeError(
            f"ERR_REGISTRY_V3_SHA_MISMATCH:actual={reg_v3_sha},"
            f"expected={args.expected_registry_v3_sha256}"
        )

    if args.worker_script:
        if args.mode == "live-offline":
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_CUSTOM_WORKER_SCRIPT")
        worker_path = Path(args.worker_script).resolve()
    else:
        worker_path = WORKER_PATH.resolve()

    _check_regular_non_symlink(worker_path, "WORKER_V3")
    controller_sha = sha256_file(Path(__file__).resolve())
    worker_sha = sha256_file(worker_path)

    if args.expected_worker_sha256 is not None:
        if not is_sha256_hex(args.expected_worker_sha256):
            raise RuntimeError(
                f"ERR_INVALID_EXPECTED_WORKER_SHA:{args.expected_worker_sha256!r}"
            )
        if worker_sha != args.expected_worker_sha256:
            raise RuntimeError(
                f"ERR_WORKER_SHA_MISMATCH:actual={worker_sha},expected={args.expected_worker_sha256}"
            )

    out_dir_norm = Path(os.path.normpath(os.path.abspath(str(args.output_dir))))
    ledger_dir_norm = Path(os.path.normpath(os.path.abspath(str(args.ledger_dir))))

    # =========================================================================
    # STEP 1 (LIVE-OFFLINE AUTHORIZE-BEFORE-TOUCH — RECEIPT + MANDATORY APPROVAL MANIFEST!)
    # =========================================================================
    auth_pretouch: Optional[Dict[str, Any]] = None
    if args.mode == "live-offline":
        if args.synthetic_bundle:
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_BUNDLE")
        if args.allow_synthetic_tool_stubs:
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_STUBS")
        if args.allow_non_80_h80_panel:
            raise RuntimeError("ERR_LIVE_MODE_REQUIRES_EXACT_H80")
        if Path(args.vault_probe_path).resolve() != VAULT_EACCES_PROBE_PATH.resolve():
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_CUSTOM_VAULT_PROBE_PATH")

        auth_pretouch = worker_v3.validate_live_offline_authorization_receipt_v3(
            Path(args.authorization_receipt) if args.authorization_receipt else None,
            approval_manifest_path=(
                Path(args.approval_manifest) if args.approval_manifest else None
            ),
            run_id=args.run_id,
            worker_path=worker_path,
            controller_path=Path(__file__).resolve(),
            spec_path=SPEC_PATH.resolve(),
            gate0_test_path=GATE0_TEST_PATH.resolve(),
            registry_v3_sha256=reg_v3_sha,
            output_dir=out_dir_norm,
            ledger_dir=ledger_dir_norm,
            limits=limits,
        )
        if timeout_s > int(auth_pretouch["max_total_wall_s"]):
            raise RuntimeError(
                f"ERR_TIMEOUT_EXCEEDS_RECEIPT:requested={timeout_s},"
                f"receipt={auth_pretouch['max_total_wall_s']}"
            )
        if not args.whitelist_manifest or not args.tools_manifest or not args.expected_h80_roster:
            raise RuntimeError(
                "ERR_LIVE_MODE_REQUIRES_WHITELIST_TOOLS_AND_ROSTER_MANIFESTS"
            )

    # =========================================================================
    # STEP 2 (STRICT PARENT/CHILD IDENTITY SEPARATION IN LIVE-OFFLINE)
    # =========================================================================
    caller_uid = os.getuid()
    caller_euid = os.geteuid()
    caller_gid = os.getgid()
    caller_egid = os.getegid()
    caller_groups = sorted(os.getgroups())

    use_nobody_drop = False
    child_is_nobody = False
    if caller_euid == 0:
        use_nobody_drop = True
        child_is_nobody = True
        privilege_mode = "root_dropped_to_nobody_65534"
    elif args.mode == "live-offline":
        raise RuntimeError(
            "ERR_LIVE_MODE_CONTROLLER_REQUIRES_ROOT_PARENT_SEPARATION:"
            f"uid={caller_uid},euid={caller_euid},gid={caller_gid},egid={caller_egid}"
        )
    elif (
        (caller_uid, caller_euid, caller_gid, caller_egid)
        == (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID)
        and caller_groups == []
    ):
        child_is_nobody = True
        privilege_mode = "already_unprivileged_nobody_65534_synthetic_gate0"
    else:
        privilege_mode = "non_root_synthetic_gate0"

    # =========================================================================
    # STEP 3 (LIVE-OFFLINE ZERO-TOCTOU PRE-MEMBER-ACCESS 3-MANIFEST RAW DIGEST CHECK!)
    #   Reads ONLY the 3 manifest files' raw bytes; ZERO tool asset or payload reads!
    # =========================================================================
    if args.mode == "live-offline" and auth_pretouch is not None:
        parent_counters = worker_v3.MemberReadCounters()
        worker_v3.verify_three_manifest_raw_digests_only(
            whitelist_manifest_path=Path(args.whitelist_manifest),
            tools_manifest_path=Path(args.tools_manifest),
            expected_h80_roster_path=Path(args.expected_h80_roster),
            expected_manifest_digests=auth_pretouch["expected_manifest_digests"],
            read_counters=parent_counters,
        )

    # Prepare parent-exclusive ledger directory (`0700 0:0` when root)
    ledger_dir = _prepare_and_verify_ledger_dir(Path(args.ledger_dir), caller_euid)

    # Enforce strict separation between ledger_dir and output_dir
    try:
        out_dir_norm.relative_to(ledger_dir)
        raise RuntimeError("ERR_OUTPUT_DIR_INSIDE_LEDGER_DIR")
    except ValueError:
        pass
    try:
        ledger_dir.relative_to(out_dir_norm)
        raise RuntimeError("ERR_LEDGER_DIR_INSIDE_OUTPUT_DIR")
    except ValueError:
        pass

    # =========================================================================
    # STEP 4 (ATOMIC ONE-SHOT CLAIM BEFORE CREATING OUTPUT DIR OR SPAWNING CHILD)
    # =========================================================================
    claim_path = ledger_dir / f"claim_{args.run_id}.json"
    terminal_ledger_path = ledger_dir / f"terminal_{args.run_id}.json"
    claim_payload = {
        "schema": CLAIM_SCHEMA,
        "run_id": args.run_id,
        "mode": args.mode,
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "controller_pid": os.getpid(),
        "hostname": platform.node(),
        "controller_sha256": controller_sha,
        "worker_sha256": worker_sha,
        "registry_v3_sha256": reg_v3_sha,
        "output_dir": str(out_dir_norm),
        "ledger_dir": str(ledger_dir),
        "privilege_mode": privilege_mode,
        "authorization_receipt_sha256": (
            None if auth_pretouch is None else auth_pretouch["receipt_sha256"]
        ),
        "approval_manifest_sha256": (
            None if auth_pretouch is None else auth_pretouch["approval_manifest_sha256"]
        ),
        "retry_attempted": False,
        "auto_retry_forbidden": True,
        "zero_auto_retry": True,
    }
    try:
        claim_sha = _write_excl_json(claim_path, claim_payload, mode=0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            f"ERR_RUN_ID_ALREADY_CLAIMED:run_id={args.run_id}:claim={claim_path}"
        ) from exc

    # =========================================================================
    # STEP 5 (ALL POST-CLAIM WORK WRAPPED IN try...except GUARANTEEING terminal_<run_id>.json!)
    # =========================================================================
    started_at_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    proc: Optional[subprocess.Popen[str]] = None
    child_spawned = False
    worker_report_path = out_dir_norm / WORKER_REPORT_FILENAME

    try:
        if _test_post_claim_hook is not None:
            _test_post_claim_hook(out_dir_norm)

        if os.path.lexists(str(out_dir_norm)):
            fail_ledger: Dict[str, Any] = {
                "schema": LEDGER_SCHEMA,
                "run_id": args.run_id,
                "mode": args.mode,
                "terminal_status": "OUTPUT_DIR_ALREADY_EXISTS",
                "claim_sha256": claim_sha,
                "started_at_utc": started_at_utc,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "external_wallclock_s": round(time.perf_counter() - t0, 4),
                "child_spawned": False,
                "retry_attempted": False,
                "auto_retry_forbidden": True,
                "zero_auto_retry": True,
                "privilege_mode": privilege_mode,
                "output_dir": str(out_dir_norm),
                "verification_errors": [f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir_norm}"],
            }
            _write_excl_json(terminal_ledger_path, fail_ledger, mode=0o600)
            return 2, fail_ledger

        out_dir_norm.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(str(out_dir_norm), 0o755)
        except FileExistsError:
            fail_ledger = {
                "schema": LEDGER_SCHEMA,
                "run_id": args.run_id,
                "mode": args.mode,
                "terminal_status": "OUTPUT_DIR_ALREADY_EXISTS",
                "claim_sha256": claim_sha,
                "started_at_utc": started_at_utc,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "external_wallclock_s": round(time.perf_counter() - t0, 4),
                "child_spawned": False,
                "retry_attempted": False,
                "auto_retry_forbidden": True,
                "zero_auto_retry": True,
                "privilege_mode": privilege_mode,
                "output_dir": str(out_dir_norm),
                "verification_errors": [f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir_norm}"],
            }
            _write_excl_json(terminal_ledger_path, fail_ledger, mode=0o600)
            return 2, fail_ledger

        if use_nobody_drop:
            os.chown(str(out_dir_norm), NOBODY_UID, NOBODY_GID)
            os.chmod(str(out_dir_norm), 0o755)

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
            "--run-id",
            args.run_id,
            "--output",
            str(worker_report_path),
            "--vault-probe-path",
            str(args.vault_probe_path),
            "--max-cmscan-wall-s",
            str(limits.max_cmscan_wall_s),
            "--max-mmseqs-wall-s",
            str(limits.max_mmseqs_wall_s),
            "--max-total-wall-s",
            str(limits.max_total_wall_s),
            "--threads",
            str(limits.threads),
            "--max-mem-mib",
            str(limits.max_mem_mib),
            "--require-network-isolation",
        ]
        if args.synthetic_bundle:
            cmd.extend(["--synthetic-bundle", str(os.path.abspath(str(args.synthetic_bundle)))])
        if args.whitelist_manifest:
            cmd.extend(["--whitelist-manifest", str(os.path.abspath(str(args.whitelist_manifest)))])
        if args.tools_manifest:
            cmd.extend(["--tools-manifest", str(os.path.abspath(str(args.tools_manifest)))])
        if args.expected_h80_roster:
            cmd.extend(["--expected-h80-roster", str(os.path.abspath(str(args.expected_h80_roster)))])
        if args.authorization_receipt:
            cmd.extend(["--authorization-receipt", str(Path(args.authorization_receipt).resolve())])
        if args.approval_manifest:
            cmd.extend(["--approval-manifest", str(Path(args.approval_manifest).resolve())])
        if args.mode == "live-offline":
            cmd.extend(["--ledger-dir", str(ledger_dir)])
        if args.allow_synthetic_tool_stubs:
            cmd.append("--allow-synthetic-tool-stubs")
        if args.allow_non_80_h80_panel:
            cmd.append("--allow-non-80-h80-panel")

        child_env = _build_child_env()

        def _child_preexec() -> None:
            if use_nobody_drop:
                os.setgroups([])
                os.setgid(NOBODY_GID)
                os.setuid(NOBODY_UID)
            install_kernel_seccomp_network_isolation()

        proc = subprocess.Popen(
            cmd,
            env=child_env,
            preexec_fn=_child_preexec,
            close_fds=True,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child_spawned = True
        worker_pgid = int(proc.pid)

        timed_out = False
        reaped_ok = True
        surviving_pids: List[int] = []
        try:
            stdout_s, stderr_s = proc.communicate(timeout=timeout_s)
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            reaped_ok, surviving_pids, stdout_s, stderr_s = kill_pgid_and_verify_reaped(
                proc, worker_pgid
            )
            rc = -signal.SIGKILL

        elapsed_s = round(time.perf_counter() - t0, 4)
        finished_at_utc = datetime.now(timezone.utc).isoformat()

        if timed_out:
            timeout_ledger: Dict[str, Any] = {
                "schema": LEDGER_SCHEMA,
                "run_id": args.run_id,
                "mode": args.mode,
                "terminal_status": "TIMEOUT_KILLED",
                "claim_sha256": claim_sha,
                "started_at_utc": started_at_utc,
                "finished_at_utc": finished_at_utc,
                "external_wallclock_s": elapsed_s,
                "timeout_s": timeout_s,
                "child_spawned": True,
                "child_pid": proc.pid,
                "worker_pgid": worker_pgid,
                "worker_returncode": rc,
                "timed_out": True,
                "process_group_killed": True,
                "descendants_reaped_verified": reaped_ok,
                "surviving_pgid_pids": surviving_pids,
                "retry_attempted": False,
                "auto_retry_forbidden": True,
                "zero_auto_retry": True,
                "privilege_mode": privilege_mode,
                "network_isolation_mechanism": (
                    "prctl_no_new_privs_seccomp_bpf_block_af_inet_af_inet6_af_packet_af_vsock"
                ),
                "controller_sha256": controller_sha,
                "worker_sha256": worker_sha,
                "registry_v3_sha256": reg_v3_sha,
                "output_dir": str(out_dir_norm),
                "worker_report_path": str(worker_report_path),
                "worker_stdout_tail": stdout_s[-2000:],
                "worker_stderr_tail": stderr_s[-2000:],
                "verification_errors": [f"ERR_WORKER_TIMEOUT_KILLED:{timeout_s}s"],
            }
            _write_excl_json(terminal_ledger_path, timeout_ledger, mode=0o600)
            return 124, timeout_ledger

        require_eacces = (
            (args.mode == "live-offline") or bool(args.require_eacces_probe) or child_is_nobody
        )
        verified_ok = False
        verification_errors: List[str] = []
        report_sha: Optional[str] = None
        det_sha: Optional[str] = None

        if rc == 0:
            verified_ok, verification_errors, report_sha, det_sha = verify_worker_report_deep(
                worker_report_path,
                expected_mode=args.mode,
                expected_run_id=args.run_id,
                expected_registry_v3_sha256=args.expected_registry_v3_sha256,
                require_eacces_confirmed=require_eacces,
                require_nobody_child_identity=(args.mode == "live-offline" or child_is_nobody),
                require_network_isolation=True,
                expected_opt_flag=expected_opt_flag,
            )
            if verified_ok:
                terminal_status = "VERIFIED_PASS"
                exit_code = 0
            else:
                terminal_status = "PARENT_VERIFICATION_FAILED"
                exit_code = 2
        else:
            terminal_status = "WORKER_NONZERO_EXIT"
            verification_errors = [f"ERR_WORKER_NONZERO_EXIT:rc={rc}"]
            if worker_report_path.is_file() and not worker_report_path.is_symlink():
                report_sha = sha256_file(worker_report_path)
            exit_code = rc if rc > 0 else 1

        ledger: Dict[str, Any] = {
            "schema": LEDGER_SCHEMA,
            "run_id": args.run_id,
            "mode": args.mode,
            "terminal_status": terminal_status,
            "claim_sha256": claim_sha,
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "external_wallclock_s": elapsed_s,
            "timeout_s": timeout_s,
            "child_spawned": True,
            "child_pid": proc.pid,
            "worker_pgid": worker_pgid,
            "worker_returncode": rc,
            "timed_out": False,
            "descendants_reaped_verified": True,
            "retry_attempted": False,
            "auto_retry_forbidden": True,
            "zero_auto_retry": True,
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
            "registry_v3_sha256": reg_v3_sha,
            "output_dir": str(out_dir_norm),
            "worker_report_path": str(worker_report_path),
            "worker_report_sha256": report_sha,
            "deterministic_payload_sha256": det_sha,
            "parent_deep_verification_passed": verified_ok,
            "verification_errors": verification_errors,
            "worker_stdout_tail": stdout_s[-2000:],
            "worker_stderr_tail": stderr_s[-2000:],
        }
        _write_excl_json(terminal_ledger_path, ledger, mode=0o600)
        return exit_code, ledger

    except BaseException as exc:
        reaped_on_exc = True
        if proc is not None and proc.poll() is None:
            reaped_on_exc, _surv, _so, _se = kill_pgid_and_verify_reaped(proc, int(proc.pid))
        exc_ledger: Dict[str, Any] = {
            "schema": LEDGER_SCHEMA,
            "run_id": args.run_id,
            "mode": args.mode,
            "terminal_status": "POST_CLAIM_CONTROLLER_EXCEPTION",
            "claim_sha256": claim_sha,
            "started_at_utc": started_at_utc,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "external_wallclock_s": round(time.perf_counter() - t0, 4),
            "child_spawned": child_spawned,
            "child_pid": int(proc.pid) if proc is not None else None,
            "descendants_reaped_verified": reaped_on_exc,
            "retry_attempted": False,
            "auto_retry_forbidden": True,
            "zero_auto_retry": True,
            "privilege_mode": privilege_mode,
            "controller_sha256": controller_sha,
            "worker_sha256": worker_sha,
            "registry_v3_sha256": reg_v3_sha,
            "output_dir": str(out_dir_norm),
            "verification_errors": [f"ERR_POST_CLAIM_EXCEPTION:{type(exc).__name__}:{exc}"],
        }
        if not terminal_ledger_path.exists():
            _write_excl_json(terminal_ledger_path, exc_ledger, mode=0o600)
        return 2, exc_ledger


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1B-1 Trusted Controller for Offline Pure-CPU Metadata Audit (V3)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("synthetic-gate0", "live-offline"),
        help="Execution mode forwarded to pinned metadata audit worker V3.",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        type=str,
        help="Unique one-shot run_id atomically claimed in --ledger-dir before spawning child.",
    )
    parser.add_argument(
        "--ledger-dir",
        required=True,
        type=str,
        help="Parent-exclusive ledger directory (`0700 0:0` when root).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Fresh non-existing output directory created by controller for worker_report.json.",
    )
    parser.add_argument("--synthetic-bundle", type=str, default=None)
    parser.add_argument("--whitelist-manifest", type=str, default=None)
    parser.add_argument("--tools-manifest", type=str, default=None)
    parser.add_argument("--expected-h80-roster", type=str, default=None)
    parser.add_argument("--authorization-receipt", type=str, default=None)
    parser.add_argument("--approval-manifest", type=str, default=None)
    parser.add_argument("--expected-worker-sha256", type=str, default=None)
    parser.add_argument(
        "--expected-registry-v3-sha256",
        type=str,
        default=EXPECTED_REGISTRY_V3_SHA256,
    )
    parser.add_argument(
        "--vault-probe-path",
        type=str,
        default=str(VAULT_EACCES_PROBE_PATH),
    )
    parser.add_argument(
        "--worker-script",
        type=str,
        default=None,
        help="Optional worker script override for Gate 0 negative tests (FORBIDDEN in live-offline).",
    )
    parser.add_argument("--allow-synthetic-tool-stubs", action="store_true")
    parser.add_argument("--allow-non-80-h80-panel", action="store_true")
    parser.add_argument("--require-eacces-probe", action="store_true")
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--max-cmscan-wall-s", type=int, default=1800)
    parser.add_argument("--max-mmseqs-wall-s", type=int, default=900)
    parser.add_argument("--max-total-wall-s", type=int, default=3600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-mem-mib", type=int, default=16384)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        exit_code, ledger = run_controller(args)
    except Exception as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    if exit_code != 0:
        sys.stderr.write(
            f"ERR_CONTROLLER_TERMINAL_STATUS:{ledger['terminal_status']}:{ledger['verification_errors']}\n"
        )
        return int(exit_code)
    if ledger.get("deterministic_payload_sha256"):
        sys.stdout.write(ledger["deterministic_payload_sha256"] + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
