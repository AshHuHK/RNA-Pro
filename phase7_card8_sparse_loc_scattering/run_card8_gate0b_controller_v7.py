#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Trusted Outer Offline Controller (`run_card8_gate0b_controller_v7.py`).

PURE-STDLIB BOOTSTRAP & PRE-CONSUMPTION GOVERNANCE (Closing Codex #1 §383.2):
  1. Pure-stdlib verification BEFORE importing ANY project module or NumPy:
       - Exact pinned interpreter path (`PROTENIX_PY`), `-I -B`, `CUDA_VISIBLE_DEVICES=""`,
         single-thread env (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), UID/groups identity;
       - Installs irreversible kernel `seccomp-BPF` network-deny filter via pure-stdlib `ctypes`
         (`socket, connect, sendto, sendmsg, sendmmsg, io_uring_setup -> EPERM`) and verifies
         `AF_INET` & `AF_INET6` `socket()` fail with `EPERM` BEFORE importing `common_v7`/`harness_v7`!
  2. Strict pre-consumption `official_sealed` governance (ALL verified BEFORE creating START_LOCK!):
       - Enforces `uid == euid == gid == egid == 0` (`root_sealed_vault` ONLY!);
       - Strict no-duplicate-key JSON parser (`_stdlib_load_json_strict_no_dup`);
       - Verifies exact frozen annex path (`PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md`, zero `RC*` fallback),
         pairwise distinctness of output/ledger/manifest/seed-commit paths, target non-existence & writability;
       - Verifies manifest schema/6 exact SHA-256 hex bindings, seed-commit schema & cross-bind
         `seed_commit["manifest_sha256"] == sha256(manifest)`, strict `str` non-whitespace `>=24`-char
         non-`DEV_UT` namespace (NEVER casting non-str!), all 6 real files `0o444 0:0`, AND direct
         `0o700 0:0` seed-commit parent dir + live `nobody (65534:65534, groups=[])` `EACCES` probe on
         the actual seed-commit file itself!
       - Immutable append-only consumption ledger (`OFFICIAL_SEALED_START_LOCK.json` `0o444` NEVER overwritten,
         plus `OFFICIAL_SEALED_TERMINAL_STATE.json` `0o444` and separate `OFFICIAL_SEALED_FAILURE_RECEIPT.json` `0o444`).
  3. `--self-test-faults` (`dev_ut` ONLY): executes 20 negative/fault/lifecycle regression tests (`t1..t20`)
     directly proving every Codex #1 §373–§383 and Codex #2 §211–§221 requirement.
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
import socket
import stat
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
OFFICIAL_ANNEX_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md").resolve()
DEV_ANNEX_DEFAULT_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC7.md").resolve()
OFFICIAL_OUT_DIR = THIS_DIR / "gate0b_official_sealed_v7_out"
OFFICIAL_START_LOCK_NAME = "OFFICIAL_SEALED_START_LOCK.json"
OFFICIAL_TERMINAL_STATE_NAME = "OFFICIAL_SEALED_TERMINAL_STATE.json"
OFFICIAL_FAILURE_RECEIPT_NAME = "OFFICIAL_SEALED_FAILURE_RECEIPT.json"
OFFICIAL_MANIFEST_SCHEMA = "phase7_card8_gate0b_official_manifest_v1"
OFFICIAL_SEED_COMMIT_SCHEMA = "phase7_card8_gate0b_official_seed_commit_v1"
REQUIRED_BOUND_FILE_KEYS = ("prelock", "annex", "common", "worker", "harness", "controller")


# ============================================================================
# Pure-Stdlib Bootstrap (ZERO project or NumPy imports prior to seccomp!)
# ============================================================================

def _stdlib_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _stdlib_canonical_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _stdlib_load_json_strict_no_dup(raw: bytes) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        d: Dict[str, Any] = {}
        for k, v in pairs:
            if k in d:
                raise RuntimeError(f"ERR_JSON_DUPLICATE_KEY:{k}")
            d[k] = v
        return d

    def _reject_const(tok: str) -> Any:
        raise RuntimeError(f"ERR_JSON_NONFINITE_CONSTANT:{tok}")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup, parse_constant=_reject_const)


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _stdlib_install_seccomp_deny() -> Dict[str, Any]:
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None

    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("ERR_SECCOMP_INIT_FAILED")
    resolved: Dict[str, int] = {}
    try:
        for name in ("socket", "connect", "sendto", "sendmsg", "sendmmsg", "io_uring_setup"):
            nr = int(lib.seccomp_syscall_resolve_name(name.encode("ascii")))
            if nr < 0:
                raise RuntimeError(f"ERR_SECCOMP_SYSCALL_UNRESOLVED:{name}")
            if int(lib.seccomp_rule_add(ctx, 0x00050000 | int(errno.EPERM), nr, 0)) != 0:
                raise RuntimeError(f"ERR_SECCOMP_RULE_ADD_FAILED:{name}")
            resolved[name] = nr
        if int(lib.seccomp_load(ctx)) != 0:
            raise RuntimeError("ERR_SECCOMP_LOAD_FAILED")
    finally:
        lib.seccomp_release(ctx)

    ver: Dict[str, Any] = {}
    for lbl, fam in (("af_inet", socket.AF_INET), ("af_inet6", socket.AF_INET6)):
        blocked, eno = False, None
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.close()
        except OSError as exc:
            eno = exc.errno
            blocked = (exc.errno == errno.EPERM)
        ver[lbl] = {"blocked_eperm": blocked, "errno": eno}
    ver["all_blocked_eperm"] = bool(ver["af_inet"]["blocked_eperm"] and ver["af_inet6"]["blocked_eperm"])
    if not ver["all_blocked_eperm"]:
        raise RuntimeError(f"ERR_SECCOMP_VERIFY_FAILED:{ver}")
    return {"denied_syscalls": resolved, "verify": ver}


def _stdlib_verify_bootstrap_env(mode: str) -> Dict[str, Any]:
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}")
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise RuntimeError(f"ERR_CONTROLLER_MUST_RUN_WITH_I_B:isolated={sys.flags.isolated},no_pyc={sys.flags.dont_write_bytecode}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(f"ERR_CUDA_NOT_HIDDEN:{os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(k) != "1":
            raise RuntimeError(f"ERR_THREAD_ENV_NOT_1:{k}={os.environ.get(k)!r}")
    uid, euid, gid, egid = os.getuid(), os.geteuid(), os.getgid(), os.getegid()
    groups = sorted(os.getgroups())
    if (uid, euid, gid, egid) == (0, 0, 0, 0):
        uid_mode = "root_sealed_vault"
    elif (uid, euid, gid, egid) == (65534, 65534, 65534, 65534) and groups == []:
        uid_mode = "unprivileged_nobody_replay"
    else:
        raise RuntimeError(f"ERR_UNSUPPORTED_CONTROLLER_UID:uid={uid},euid={euid},gid={gid},egid={egid},groups={groups}")
    if mode == "official_sealed" and uid_mode != "root_sealed_vault":
        raise RuntimeError(f"ERR_OFFICIAL_SEALED_REQUIRES_ROOT_SEALED_VAULT:{uid_mode}")
    return {
        "controller_uid_mode": uid_mode,
        "python_executable": sys.executable,
        "python_realpath": os.path.realpath(sys.executable),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "uid": uid, "euid": euid, "gid": gid, "egid": egid, "groups": groups,
    }


def _write_immutable_excl_json(path: Path, obj: Dict[str, Any]) -> str:
    """Create an immutable 0o444 JSON file via O_CREAT|O_EXCL, fsync, chmod 0o444, and readback-verify."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _stdlib_canonical_bytes(obj)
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
    if path.read_bytes() != raw:
        raise RuntimeError(f"ERR_IMMUTABLE_READBACK_MISMATCH:{path}")
    return hashlib.sha256(raw).hexdigest()


def _check_raw_not_symlink(raw_path: Path) -> None:
    """Reject symlinks on the RAW passed-in path BEFORE calling .resolve() (closing Codex #1 §379.3 #4!)."""
    try:
        st = os.lstat(str(raw_path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_MISSING_FILE:{raw_path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN:{raw_path}")


def _check_frozen_0444_root(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    _check_raw_not_symlink(path)
    if not path.is_file():
        raise RuntimeError(f"ERR_MISSING_FILE:{path}")
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = _stdlib_sha256_file(path)
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"ERR_SHA_MISMATCH:{path}:{sha}!={expected_sha}")
    if mode != 0o444 or (st.st_uid, st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_NOT_FROZEN_0444_0_0:{path}:mode={oct(mode)},uid={st.st_uid},gid={st.st_gid}")
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}


def _verify_nobody_cannot_read_path(secret_path: Path) -> Dict[str, Any]:
    """Verify raw parent dir is non-symlink 0o700 0:0 AND live unprivileged nobody gets PermissionError."""
    _check_raw_not_symlink(secret_path)
    _check_raw_not_symlink(secret_path.parent)
    p_st = secret_path.parent.lstat()
    p_mode = stat.S_IMODE(p_st.st_mode)
    if p_mode != 0o700 or (p_st.st_uid, p_st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_SEED_COMMIT_PARENT_NOT_0700_ROOT:{secret_path.parent}:mode={oct(p_mode)},uid={p_st.st_uid},gid={p_st.st_gid}")

    def _drop_nobody() -> None:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)

    proc = subprocess.run(
        [PROTENIX_PY, "-I", "-B", "-c", f"open({str(secret_path)!r}, 'rb').read()"],
        preexec_fn=_drop_nobody,
        close_fds=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode == 0 or "PermissionError" not in proc.stderr:
        raise RuntimeError(f"ERR_SEED_COMMIT_READABLE_BY_NOBODY:rc={proc.returncode},stderr={proc.stderr[-300:]!r}")
    return {"parent_mode": oct(p_mode), "parent_uid_gid": [p_st.st_uid, p_st.st_gid], "nobody_rc": proc.returncode, "nobody_permission_error": True}


def _verify_official_preconditions_and_acquire_lock(
    *,
    lock_dir: Path,
    out_path: Path,
    annex_path: Path,
    manifest_path: Path,
    seed_commit_path: Path,
    ctrl_env: Dict[str, Any],
    expected_bound_paths: Optional[Dict[str, Path]] = None,
    require_root_0444_check: bool = True,
) -> Dict[str, Any]:
    """
    PRE-CONSUMPTION validation + immutable append-only START lock acquisition (closing Codex #1 §377.4 #1–#2!).
    ALL path, schema, duplicate-key, strict-type, cross-bind, 6-file 0o444/SHA-256, AND seed-commit 0o700/EACCES
    checks execute STRICTLY BEFORE creating `OFFICIAL_SEALED_START_LOCK.json` (zero consumption on precheck fail!).
    """
    bound_paths = expected_bound_paths or {
        "prelock": THIS_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md",
        "annex": THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md",
        "common": THIS_DIR / "card8_gate0b_common_v7.py",
        "worker": THIS_DIR / "card8_gate0b_worker_v7.py",
        "harness": THIS_DIR / "card8_gate0b_harness_v7.py",
        "controller": Path(__file__),
    }

    # 0. Raw pre-resolve symlink rejection on ALL passed-in input files AND seed_commit_path.parent BEFORE .resolve()! (§381.2 #3)
    _check_raw_not_symlink(annex_path)
    _check_raw_not_symlink(manifest_path)
    _check_raw_not_symlink(seed_commit_path)
    _check_raw_not_symlink(seed_commit_path.parent)
    for bp in bound_paths.values():
        _check_raw_not_symlink(bp)

    # 1. Exact annex path check BEFORE lock (rejects any RC* or stray path!)
    if annex_path.resolve() != bound_paths["annex"].resolve():
        raise RuntimeError(f"ERR_OFFICIAL_ANNEX_PATH_MISMATCH:actual={annex_path.resolve()},expected={bound_paths['annex'].resolve()}")

    # 2. Pairwise distinctness & non-existence of output + all reserved ledger files BEFORE lock!
    start_lock_path = (lock_dir / OFFICIAL_START_LOCK_NAME).resolve()
    terminal_state_path = (lock_dir / OFFICIAL_TERMINAL_STATE_NAME).resolve()
    failure_receipt_path = (lock_dir / OFFICIAL_FAILURE_RECEIPT_NAME).resolve()
    res_out = out_path.resolve()
    res_man = manifest_path.resolve()
    res_sc = seed_commit_path.resolve()

    all_distinct = [res_out, start_lock_path, terminal_state_path, failure_receipt_path, res_man, res_sc]
    if len(set(all_distinct)) != len(all_distinct):
        raise RuntimeError(f"ERR_OFFICIAL_RESERVED_PATHS_COLLIDE:{[str(p) for p in all_distinct]}")
    if start_lock_path.exists():
        raise RuntimeError(f"ERR_OFFICIAL_ALREADY_CONSUMED:{start_lock_path}")
    for tgt in (res_out, terminal_state_path, failure_receipt_path):
        if tgt.exists():
            raise RuntimeError(f"ERR_OFFICIAL_TARGET_ALREADY_EXISTS:{tgt}")
    res_out.parent.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(str(res_out.parent), os.W_OK) or not os.access(str(lock_dir), os.W_OK):
        raise RuntimeError(f"ERR_OFFICIAL_TARGET_PARENT_NOT_WRITABLE:{res_out.parent},{lock_dir}")

    # 3. Manifest & seed-commit file integrity (0o444 0:0) + strict no-dup JSON parse
    if require_root_0444_check:
        man_info = _check_frozen_0444_root(manifest_path)
        sc_info = _check_frozen_0444_root(seed_commit_path)
        seed_vault_audit = _verify_nobody_cannot_read_path(seed_commit_path)
    else:
        man_info = {"path": str(res_man), "sha256": _stdlib_sha256_file(res_man)}
        sc_info = {"path": str(res_sc), "sha256": _stdlib_sha256_file(res_sc)}
        seed_vault_audit = {"tested": False, "reason": "NON_ROOT_FIXTURE"}

    man_obj = _stdlib_load_json_strict_no_dup(res_man.read_bytes())
    sc_obj = _stdlib_load_json_strict_no_dup(res_sc.read_bytes())
    if not isinstance(man_obj, dict) or man_obj.get("schema") != OFFICIAL_MANIFEST_SCHEMA:
        raise RuntimeError(f"ERR_OFFICIAL_MANIFEST_BAD_SCHEMA:{man_obj.get('schema') if isinstance(man_obj, dict) else type(man_obj).__name__}")
    if not isinstance(sc_obj, dict) or sc_obj.get("schema") != OFFICIAL_SEED_COMMIT_SCHEMA:
        raise RuntimeError(f"ERR_OFFICIAL_SEED_COMMIT_BAD_SCHEMA:{sc_obj.get('schema') if isinstance(sc_obj, dict) else type(sc_obj).__name__}")

    # 4. Cross-bind seed commitment to exact approved manifest SHA-256 & strict str namespace
    if sc_obj.get("manifest_sha256") != man_info["sha256"]:
        raise RuntimeError(f"ERR_SEED_COMMIT_MANIFEST_CROSSBIND_MISMATCH:{sc_obj.get('manifest_sha256')}!={man_info['sha256']}")

    ns = sc_obj.get("official_seed_namespace")
    if not isinstance(ns, str) or ns != ns.strip() or any(ch.isspace() for ch in ns) or len(ns) < 24 or "DEV_UT" in ns.upper():
        raise RuntimeError(f"ERR_OFFICIAL_SEED_NAMESPACE_INVALID:{ns!r}")

    # 5. Validate exact 6 bound file hashes & 0o444 0:0 permissions BEFORE lock!
    files_sha = man_obj.get("files_sha256")
    if not isinstance(files_sha, dict) or set(files_sha.keys()) != set(REQUIRED_BOUND_FILE_KEYS):
        raise RuntimeError(f"ERR_OFFICIAL_MANIFEST_BAD_KEYS:{list(files_sha.keys()) if isinstance(files_sha, dict) else None}")
    expected_manifest: Dict[str, str] = {}
    for bk in REQUIRED_BOUND_FILE_KEYS:
        val = files_sha[bk]
        if not _is_sha256_hex(val):
            raise RuntimeError(f"ERR_OFFICIAL_MANIFEST_BAD_SHA_HEX:{bk}:{val!r}")
        expected_manifest[bk] = val

    bound_file_records: Dict[str, Any] = {}
    for bk in REQUIRED_BOUND_FILE_KEYS:
        if require_root_0444_check:
            bound_file_records[bk] = _check_frozen_0444_root(bound_paths[bk], expected_manifest[bk])
        else:
            actual_sha = _stdlib_sha256_file(bound_paths[bk])
            if actual_sha != expected_manifest[bk]:
                raise RuntimeError(f"ERR_SHA_MISMATCH:{bound_paths[bk]}:{actual_sha}!={expected_manifest[bk]}")
            bound_file_records[bk] = {"path": str(bound_paths[bk]), "sha256": actual_sha}

    # 6. ALL prechecks passed! Atomically acquire immutable append-only START_LOCK (NEVER overwritten!)
    try:
        start_lock_sha = _write_immutable_excl_json(
            start_lock_path,
            {
                "state": "STARTED",
                "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "out_json": str(res_out),
                "manifest_info": man_info,
                "seed_commit_info": sc_info,
                "seed_commit_vault_audit": seed_vault_audit,
                "bound_files": bound_file_records,
                "official_seed_namespace_sha256": hashlib.sha256(ns.encode("utf-8")).hexdigest(),
                "controller_env": ctrl_env,
            },
        )
    except RuntimeError as exc:
        if "ERR_IMMUTABLE_FILE_ALREADY_EXISTS" in str(exc):
            raise RuntimeError(f"ERR_OFFICIAL_ALREADY_CONSUMED:{start_lock_path}") from exc
        raise

    return {
        "expected_manifest": expected_manifest,
        "official_seed_namespace": ns,
        "seed_commit_vault_audit": seed_vault_audit,
        "start_lock_path": start_lock_path,
        "start_lock_sha256": start_lock_sha,
        "terminal_state_path": terminal_state_path,
        "failure_receipt_path": failure_receipt_path,
    }


def _execute_official_or_dev_pipeline(
    *,
    mode: str,
    out_path: Path,
    annex_path: Path,
    ctrl_env: Dict[str, Any],
    lc_state: Optional[Dict[str, Any]] = None,
    pipeline_fn: Optional[Any] = None,
) -> int:
    """Shared execution + terminal/failure-ledger wrapper (directly exercisable in t8 lifecycle tests!)."""
    vault_dir: Optional[Path] = None
    sentinel_path: Optional[Path] = None
    try:
        if os.geteuid() == 0:
            vault_dir = Path(tempfile.mkdtemp(prefix="c8_sealed_vault_v7_"))
            os.chmod(vault_dir, 0o700)
            os.chown(vault_dir, 0, 0)
            sentinel_path = vault_dir / "sealed_sentinel.secret"
            sentinel_path.write_text("SEALED_ROOT_VAULT_SENTINEL_V7\n", encoding="utf-8")
            os.chmod(sentinel_path, 0o600)
            os.chown(sentinel_path, 0, 0)

        if pipeline_fn is None:
            import card8_gate0b_harness_v7 as h7
            rc = h7.run_harness_pipeline(
                mode=mode,
                out_json=out_path,
                annex_md=annex_path,
                seed_namespace=(lc_state["official_seed_namespace"] if lc_state else None),
                sealed_vault_sentinel=sentinel_path,
                expected_manifest=(lc_state["expected_manifest"] if lc_state else None),
                controller_info=ctrl_env,
            )
        else:
            rc = int(pipeline_fn(out_path=out_path, annex_path=annex_path, lc_state=lc_state))

        if lc_state is not None:
            final_state = "COMPLETED_ONCE_PASS" if rc == 0 else ("FAILED_HALTED" if rc == 2 else "COMPLETED_ONCE_FAIL")
            _write_immutable_excl_json(
                lc_state["terminal_state_path"],
                {
                    "state": final_state,
                    "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "exit_code": rc,
                    "start_lock_sha256": lc_state["start_lock_sha256"],
                    "receipt_path": str(out_path),
                    "receipt_sha256": _stdlib_sha256_file(out_path) if out_path.is_file() else None,
                },
            )
        return rc
    except Exception as exc:
        fail_obj = {
            "deterministic_payload": {
                "schema": "phase7_card8_gate0b_controller_failure_receipt_v7",
                "receipt_kind": "CONTROLLER_EXCEPTION_FAILURE_RECEIPT",
                "mode": mode, "hard_stop_triggered": True,
                "error_type": type(exc).__name__, "error_message": str(exc), "global_gate0b_pass": False,
            },
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "traceback": traceback.format_exc(), "controller_env": ctrl_env,
            },
        }
        fail_obj["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fail_obj["deterministic_payload"])).hexdigest()
        if lc_state is not None:
            fail_sha = _write_immutable_excl_json(lc_state["failure_receipt_path"], fail_obj)
            _write_immutable_excl_json(
                lc_state["terminal_state_path"],
                {
                    "state": "FAILED_HALTED",
                    "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "error_type": type(exc).__name__, "error_message": str(exc),
                    "start_lock_sha256": lc_state["start_lock_sha256"],
                    "failure_receipt_path": str(lc_state["failure_receipt_path"]),
                    "failure_receipt_sha256": fail_sha,
                },
            )
        else:
            fail_target = out_path if not out_path.exists() else out_path.with_suffix(".controller_failure.json")
            if not fail_target.exists():
                _write_immutable_excl_json(fail_target, fail_obj)
        print(f"CARD8_GATE0B_V7_CONTROLLER_ABORTED error={type(exc).__name__}:{exc}", file=sys.stderr)
        return 2
    finally:
        if vault_dir is not None:
            shutil.rmtree(vault_dir, ignore_errors=True)


# ============================================================================
# 20 Executable Negative, Fault, & Lifecycle Self-Tests (dev_ut ONLY!)
# ============================================================================

def run_fault_and_negative_self_tests(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any]) -> int:
    import numpy as np
    import card8_gate0b_common_v7 as c4
    import card8_gate0b_harness_v7 as h4
    import card8_gate0b_worker_v7 as w5

    tests: Dict[str, Any] = {}

    # t1: Kernel seccomp-BPF blocks AF_INET & AF_INET6 sockets with EPERM
    sc = c4.verify_seccomp_network_blocked()
    tests["t1_seccomp_blocks_af_inet_and_af_inet6_eperm"] = {"detail": sc, "pass": bool(sc["all_blocked_eperm"])}

    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_fault_v7_"))
    try:
        # t2: Section 1 failure immediately halts WITHOUT running Gates 0B-1/2/3 & writes 0o444 receipt
        fail_receipt = tmp_dir / "sec1_halt_receipt.json"
        rc_halt = h4.run_harness_pipeline(mode="dev_ut", out_json=fail_receipt, annex_md=annex_md, controller_info=ctrl_env, inject_sec1_fault=True)
        dp = c4.load_json_strict_no_dup(fail_receipt.read_bytes())["deterministic_payload"]
        st_mode = oct(stat.S_IMODE(fail_receipt.lstat().st_mode))
        tests["t2_sec1_failure_immediate_hard_stop"] = {
            "exit_code": rc_halt, "hard_stop_triggered": dp["hard_stop_triggered"],
            "gates_executed": dp["gates_executed"], "receipt_mode": st_mode,
            "receipt_kind": dp.get("receipt_kind"),
            "pass": rc_halt == 2 and dp["hard_stop_triggered"] is True and dp["gates_executed"] == [] and dp["gate_0b1"] is None and dp["gate_0b2"] is None and dp["gate_0b3"] is None and st_mode == "0o444",
        }

        # t3: Layer 2 contradictory 0.003/0.001 refused + boundary 5.0 vs 5.002000001 alignment
        rng = np.random.default_rng(777)
        P, R_loc = h4.gen_nondegenerate_phantom(rng)
        R_t, t_t = c4.random_so3(rng), np.array([1.0, -2.0, 1.5], dtype=np.float64)
        rests_12 = [{"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": c4.evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t), "tol": 0.001} for pi in range(4) for rj in range(3)]
        d00 = rests_12[0]["value"]
        out_contra = h4.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": list(rests_12) + [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": d00 + 0.003, "tol": 0.001}]})["deterministic_result"]
        bnd_no_false_contra = (c4.check_analytical_restraint_contradiction([{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.0, "tol": 0.001}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.002000001, "tol": 0.001}], P, R_loc, feas_eps=c4.FEAS_EPS) is None)
        tests["t3_l2_contradictory_0p003_refused_and_boundary_aligned"] = {
            "status": out_contra["status"], "infeasibility_kind": out_contra.get("infeasibility_kind"),
            "boundary_5_vs_5p002000001_aligned": bnd_no_false_contra,
            "pass": out_contra["status"] == "REFUSED_INFEASIBLE" and out_contra.get("infeasibility_kind") == "PROVEN_PAIRWISE_CONTRADICTION" and bnd_no_false_contra,
        }

        # t4: Layer 2 exhausted budget distinguished from proven contradiction + exact trajectory_digest readback & outer budget check (§381.2 #1!)
        P_ex = np.array([[0., 0., 0.], [5., 0., 0.], [0., 5., 0.], [0., 0., 5.]], dtype=np.float64)
        R_ex = np.array([[0., 0., 0.], [8., 0., 0.], [0., 8., 0.]], dtype=np.float64)
        ex_rests = [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.01}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 1, "value": 1.0, "tol": 0.01}]
        ex_pkt = {"task": "gate0b1_layer2", "P_coords": P_ex.tolist(), "R_local_coords": R_ex.tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": ex_rests}
        out_ex_wrap = h4.invoke_blind_worker(ex_pkt)
        out_ex = out_ex_wrap["deterministic_result"]
        ex_bud = out_ex.get("budget") or {}
        ex_outer_sha_ok = (out_ex_wrap["det_result_sha256"] == c4.sha256_canonical(out_ex))
        captured_ex_payloads: List[Any] = []
        orig_w5_sha = w5.sha256_canonical
        def _spy_sha(obj: Any) -> str:
            captured_ex_payloads.append(obj)
            return orig_w5_sha(obj)
        try:
            w5.sha256_canonical = _spy_sha
            out_ex_inproc = w5.solve_gate0b1_layer2(ex_pkt)
        finally:
            w5.sha256_canonical = orig_w5_sha
        ex_payload_ok = (
            len(captured_ex_payloads) == 1
            and isinstance(captured_ex_payloads[0], dict)
            and set(captured_ex_payloads[0].keys()) == {"exhausted", "start_trace"}
            and captured_ex_payloads[0]["exhausted"] is True
            and isinstance(captured_ex_payloads[0]["start_trace"], list)
            and len(captured_ex_payloads[0]["start_trace"]) == ex_bud.get("n_lm_runs")
            and c4.sha256_canonical(captured_ex_payloads[0]) == out_ex.get("trajectory_digest")
            and out_ex_inproc == out_ex
        )
        ex_bud_ok = (
            h4._is_exact_int(ex_bud.get("n_grid_starts"), c4.L2_GRID_N_ROT)
            and h4._is_exact_int(ex_bud.get("n_feasible_raw"), 0)
            and isinstance(ex_bud.get("n_lm_runs"), int) and not isinstance(ex_bud.get("n_lm_runs"), bool) and ex_bud["n_lm_runs"] >= c4.L2_GRID_N_ROT
        )
        tests["t4_l2_exhausted_search_distinguished_from_proven"] = {
            "status": out_ex["status"], "infeasibility_kind": out_ex.get("infeasibility_kind"),
            "outer_budget_n_lm_runs": ex_bud.get("n_lm_runs"), "outer_sha_bound": ex_outer_sha_ok,
            "exhausted_traj_digest": out_ex.get("trajectory_digest"),
            "exhausted_traj_readback_exact": ex_payload_ok, "outer_budget_exact": ex_bud_ok,
            "pass": out_ex["status"] == "REFUSED_INFEASIBLE" and out_ex.get("infeasibility_kind") == "NO_FEASIBLE_SOLUTION_FOUND_WITHIN_BUDGET" and ex_outer_sha_ok and ex_payload_ok and ex_bud_ok,
        }

        # t5: Gate 0B-2 single compatible loc class + bad scattering refused
        cands, _, R_1, t_1, _ = h4.gen_uniform_candidate_library_first(rng, 16)
        rests_1c = [{"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": c4.evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P, R_loc, R_1, t_1), "tol": 1e-4 * c4.SCALE_L} for k in range(6)]
        w_all = np.ones(P.shape[0] + R_loc.shape[0], dtype=np.float64)
        I_clean_1 = c4.debye_scattering(np.vstack([P, c4.apply_pose(R_loc, R_1, t_1)]), w_all, c4.Q_WORK, c4.SIGMA_WORK_FF)
        out_g2_1c = h4.invoke_blind_worker({"task": "gate0b2_scat", "P_coords": P.tolist(), "P_weights": np.ones(P.shape[0]).tolist(), "R_local_coords": R_loc.tolist(), "R_weights": np.ones(R_loc.shape[0]).tolist(), "scale_L": c4.SCALE_L, "candidates": cands, "loc_restraints": rests_1c, "q_work": c4.Q_WORK.tolist(), "I_work": (I_clean_1 * (1.0 + 0.70 * np.sin(11.0 * c4.Q_WORK))).tolist(), "cov_work": c4.build_ar1_cov(I_clean_1).tolist(), "tau_infeas": c4.TAU_INFEAS_CHI2_DOF, "tau_near_deg": c4.TAU_NEAR_DEG_SEP, "tau_chi2_gap": c4.TAU_CHI2_GAP})["deterministic_result"]
        tests["t5_g2_single_loc_class_bad_scattering_refused"] = {
            "status": out_g2_1c["status"], "reason": out_g2_1c.get("reason"), "chi2_per_dof": out_g2_1c.get("chi2_per_dof"),
            "pass": out_g2_1c["status"] == "REFUSED_INFEASIBLE" and out_g2_1c.get("reason") == "SCAT_INFEASIBLE_CHI2",
        }

        # t6: Gate 0B-3 exact rational partition preserves open segment between 1.0 and nextafter(1.0, +inf)
        f1, f2 = c4.to_fraction(1.0), c4.to_fraction(math.nextafter(1.0, math.inf))
        part = c4.enumerate_interval_partition_exact([(f1, f2)])
        tests["t6_g3_nextafter_open_segment_not_dropped"] = {
            "n_points": len(part), "mid_strictly_between": (len(part) == 3 and part[1]["kind"] == "open_segment_mid" and f1 < part[1]["y"] < f2),
            "pass": len(part) == 3 and part[1]["kind"] == "open_segment_mid" and f1 < part[1]["y"] < f2,
        }

        # t7: Gate 0B-3 rogue abstention on branch #2 triggers IMMEDIATE hard stop at calls == 2
        r_ivs = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(3), Fraction(4)), "cand_02": (Fraction(1), Fraction(2))}
        r_c2c = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}
        r_fs = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(r_c2c.items())], "cand_intervals": {k: [c4.rat_to_str(v[0]), c4.rat_to_str(v[1])] for k, v in sorted(r_ivs.items())}}
        r_sha = c4.sha256_canonical(r_fs)
        call_cnt = {"n": 0}

        def _abstain_on_2nd(req: Dict[str, Any]) -> Dict[str, Any]:
            call_cnt["n"] += 1
            y = c4.to_fraction(req["y_obs"])
            cc = h4._independent_verifier_compat_classes(r_ivs, r_c2c, y)
            if call_cnt["n"] == 2:
                return {"status": "REFUSED_INFEASIBLE", "selected_class": None, "compatible_classes": [], "committed_probe_id": "probe_00", "commit_sha256": r_sha, "y_obs_rat": c4.rat_to_str(y), "budget": {"n_cand_intervals_checked": len(r_ivs), "n_compat_classes": 0}}
            d = c4.exact_decoder_decision(cc); d["committed_probe_id"] = "probe_00"; d["commit_sha256"] = r_sha; d["y_obs_rat"] = c4.rat_to_str(y); d["budget"] = {"n_cand_intervals_checked": len(r_ivs), "n_compat_classes": len(cc)}
            return d

        halted_early = False
        try:
            h4._eval_0b3_probe_via_isolated_worker_branches(r_fs, r_sha, r_ivs, r_c2c, "EC_00", "EC_01", (Fraction(0), Fraction(1)), (Fraction(3), Fraction(4)), decoder_fn=_abstain_on_2nd, immediate_hard_stop=True)
        except h4.HardStopError:
            halted_early = True
        tests["t7_g3_immediate_hard_stop_on_branch2"] = {
            "halted_early": halted_early, "calls_executed_before_abort": call_cnt["n"],
            "pass": halted_early and call_cnt["n"] == 2,
        }

        # t8: FULL realistic official_sealed precheck + 6-file 0o444 + 0o700 seed vault + zero-consume on precheck fail + live exception failure receipt! (Codex #1 §377.4 #1–#2)
        lc_dir = tmp_dir / "official_lc_v4"
        lc_dir.mkdir(mode=0o755)
        os.chmod(tmp_dir, 0o755)  # allow nobody to traverse tmp_dir up to vault dir so vault 0o700 is what blocks nobody!
        bound_dir = lc_dir / "bound_files"
        bound_dir.mkdir(mode=0o755)
        fake_bound: Dict[str, Path] = {}
        fake_hashes: Dict[str, str] = {}
        for bk, fname in (
            ("prelock", "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"),
            ("annex", "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md"),
            ("common", "card8_gate0b_common_v7.py"),
            ("worker", "card8_gate0b_worker_v7.py"),
            ("harness", "card8_gate0b_harness_v7.py"),
            ("controller", "run_card8_gate0b_controller_v7.py"),
        ):
            fp = bound_dir / fname
            fp.write_text(f"MOCK_FROZEN_{bk}\n", encoding="utf-8")
            os.chmod(fp, 0o444)
            if os.geteuid() == 0:
                os.chown(fp, 0, 0)
            fake_bound[bk] = fp.resolve()
            fake_hashes[bk] = _stdlib_sha256_file(fp)

        man_f = lc_dir / "manifest.json"
        man_f.write_bytes(_stdlib_canonical_bytes({"schema": OFFICIAL_MANIFEST_SCHEMA, "files_sha256": fake_hashes}))
        os.chmod(man_f, 0o444)
        if os.geteuid() == 0:
            os.chown(man_f, 0, 0)
        man_sha = _stdlib_sha256_file(man_f)

        sc_vault = lc_dir / "sealed_seed_vault"
        sc_vault.mkdir(mode=0o700)
        if os.geteuid() == 0:
            os.chown(sc_vault, 0, 0)
        sc_good = sc_vault / "seed_commit.json"
        sc_good.write_bytes(_stdlib_canonical_bytes({"schema": OFFICIAL_SEED_COMMIT_SCHEMA, "manifest_sha256": man_sha, "official_seed_namespace": "OFFICIAL_TEST_NS_1234567890_V4"}))
        os.chmod(sc_good, 0o444)
        if os.geteuid() == 0:
            os.chown(sc_good, 0, 0)

        sc_dup = sc_vault / "seed_dup.json"
        sc_dup.write_bytes(b'{"schema":"phase7_card8_gate0b_official_seed_commit_v1","manifest_sha256":"' + man_sha.encode() + b'","official_seed_namespace":"OFFICIAL_TEST_NS_1234567890_V4","official_seed_namespace":"OFFICIAL_TEST_NS_1234567890_V4"}\n')
        os.chmod(sc_dup, 0o444)
        if os.geteuid() == 0:
            os.chown(sc_dup, 0, 0)

        sc_nonstr = sc_vault / "seed_nonstr.json"
        sc_nonstr.write_bytes(_stdlib_canonical_bytes({"schema": OFFICIAL_SEED_COMMIT_SCHEMA, "manifest_sha256": man_sha, "official_seed_namespace": 1234567890123456789012345}))
        os.chmod(sc_nonstr, 0o444)
        if os.geteuid() == 0:
            os.chown(sc_nonstr, 0, 0)

        is_root = (os.geteuid() == 0)
        lock_sub = lc_dir / "official_out"
        lock_sub.mkdir()

        def _expect_precheck_err(err_sub: str, **kw: Any) -> bool:
            try:
                _verify_official_preconditions_and_acquire_lock(**kw)
                return False
            except RuntimeError as exc:
                return err_sub in str(exc)

        sc_symlink = sc_vault / "seed_symlink.json"
        os.symlink(sc_good, sc_symlink)
        sc_vault_symlink = lc_dir / "sealed_seed_vault_symlink"
        os.symlink(sc_vault, sc_vault_symlink)

        bad_annex_ok = _expect_precheck_err("ERR_OFFICIAL_ANNEX_PATH_MISMATCH", lock_dir=lock_sub, out_path=lock_sub / "out.json", annex_path=annex_md, manifest_path=man_f, seed_commit_path=sc_good, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        symlink_refused_ok = _expect_precheck_err("ERR_SYMLINK_FORBIDDEN", lock_dir=lock_sub, out_path=lock_sub / "out.json", annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_symlink, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        parent_symlink_refused_ok = _expect_precheck_err("ERR_SYMLINK_FORBIDDEN", lock_dir=lock_sub, out_path=lock_sub / "out.json", annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_vault_symlink / "seed_commit.json", ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        dup_key_ok = _expect_precheck_err("ERR_JSON_DUPLICATE_KEY", lock_dir=lock_sub, out_path=lock_sub / "out.json", annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_dup, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        nonstr_ns_ok = _expect_precheck_err("ERR_OFFICIAL_SEED_NAMESPACE_INVALID", lock_dir=lock_sub, out_path=lock_sub / "out.json", annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_nonstr, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        collide_ok = _expect_precheck_err("ERR_OFFICIAL_RESERVED_PATHS_COLLIDE", lock_dir=lock_sub, out_path=lock_sub / OFFICIAL_START_LOCK_NAME, annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_good, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        no_lock_after_precheck_fail = not (lock_sub / OFFICIAL_START_LOCK_NAME).exists()

        # Now acquire REAL lock with full 6-file 0o444 + 0o700 seed vault EACCES check!
        lc_state = _verify_official_preconditions_and_acquire_lock(lock_dir=lock_sub, out_path=lock_sub / "out1.json", annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_good, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        start_mode = oct(stat.S_IMODE(lc_state["start_lock_path"].lstat().st_mode))
        second_refused = _expect_precheck_err("ERR_OFFICIAL_ALREADY_CONSUMED", lock_dir=lock_sub, out_path=lock_sub / "out2_diff.json", annex_path=fake_bound["annex"], manifest_path=man_f, seed_commit_path=sc_good, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)

        # Exercise REAL controller exception handler post-lock!
        def _boom_pipeline(**_kw: Any) -> int:
            raise RuntimeError("SIMULATED_POST_LOCK_EXCEPTION")

        rc_boom = _execute_official_or_dev_pipeline(mode="official_sealed", out_path=lock_sub / "out1.json", annex_path=fake_bound["annex"], ctrl_env=ctrl_env, lc_state=lc_state, pipeline_fn=_boom_pipeline)
        start_untouched = (_stdlib_sha256_file(lc_state["start_lock_path"]) == lc_state["start_lock_sha256"])
        fail_exists_0444 = lc_state["failure_receipt_path"].is_file() and oct(stat.S_IMODE(lc_state["failure_receipt_path"].lstat().st_mode)) == "0o444"
        term_exists_0444 = lc_state["terminal_state_path"].is_file() and oct(stat.S_IMODE(lc_state["terminal_state_path"].lstat().st_mode)) == "0o444"
        tests["t8_official_sealed_full_precheck_and_exception_lifecycle"] = {
            "full_root_0444_and_vault_eacces_checked": is_root,
            "bad_annex_refused": bad_annex_ok, "raw_symlink_refused_pre_resolve": symlink_refused_ok,
            "raw_parent_symlink_refused_pre_resolve": parent_symlink_refused_ok,
            "dup_key_refused": dup_key_ok, "nonstr_ns_refused": nonstr_ns_ok,
            "path_collision_refused": collide_ok, "zero_consumption_on_precheck_fail": no_lock_after_precheck_fail,
            "start_lock_mode": start_mode, "second_run_refused": second_refused,
            "post_lock_exception_rc": rc_boom, "start_lock_never_overwritten": start_untouched,
            "failure_receipt_0444": fail_exists_0444, "terminal_state_0444": term_exists_0444,
            "pass": bad_annex_ok and symlink_refused_ok and parent_symlink_refused_ok and dup_key_ok and nonstr_ns_ok and collide_ok and no_lock_after_precheck_fail and start_mode == "0o444" and second_refused and rc_boom == 2 and start_untouched and fail_exists_0444 and term_exists_0444,
        }

        # t9: Cross-UID root sealed vault EACCES probe
        if is_root:
            vdir = tmp_dir / "root_vault_test"
            vdir.mkdir(mode=0o700); os.chown(vdir, 0, 0)
            vfile = vdir / "secret.bin"
            vfile.write_bytes(b"SEALED_SECRET\n"); os.chmod(vfile, 0o600); os.chown(vfile, 0, 0)
            va = _verify_nobody_cannot_read_path(vfile)
            tests["t9_root_sealed_vault_unreadable_by_nobody_eacces"] = {"status": "TESTED_AS_ROOT", **va, "pass": bool(va["nobody_permission_error"])}
        else:
            tests["t9_root_sealed_vault_unreadable_by_nobody_eacces"] = {"status": "SKIPPED_NOT_ROOT", "pass": True}

        # t10: Injected det=-1 reflection mode inside Layer 2 counterexample proposed_modes caught IMMEDIATELY
        oxy = h4.build_coplanar_oxy_counterexample()
        forged_l2_res = {
            "status": "AMBIGUOUS_MULTI_CLASS", "R": None, "t": None, "n_clusters": 2,
            "budget": {"max_grid_starts_ceiling": c4.L2_GRID_N_ROT, "max_lm_iters_per_start": c4.L2_LM_STAGE1_ITERS + c4.L2_LM_STAGE2_POLISH_ITERS, "n_grid_starts": c4.L2_GRID_N_ROT, "n_trilateration_proposals": 0, "n_nullspace_probes": 0, "n_lm_runs": c4.L2_GRID_N_ROT, "n_feasible_raw": 2},
            "proposed_modes": [
                {"R": oxy["R_pos"].tolist(), "t": oxy["t_pos"].tolist(), "cost": 0.0, "max_viol": 0.0},
                {"R": np.diag([1.0, 1.0, -1.0]).tolist(), "t": oxy["t_neg"].tolist(), "cost": 0.0, "max_viol": 0.0},
            ],
        }
        det_neg1_caught = False
        try:
            h4.verify_full_0b1_output(forged_l2_res, layer=2, P=oxy["P"], R_local=oxy["R_local"], restraints=oxy["restraints"], context_tag="t10_forged_det_neg1")
        except h4.HardStopError as exc:
            det_neg1_caught = (exc.code == "ERR_0B1_L2_MODE_INVALID_SO3")
        tests["t10_l2_injected_det_neg1_in_counterexample_modes_caught"] = {"caught_hard_stop": det_neg1_caught, "pass": det_neg1_caught}

        # t11: All three Gate 0B-3 tampers caught immediately!
        sealed_cat = {"probe_00": {"cand_intervals_str": r_fs["cand_intervals"]}, "probe_01": {"cand_intervals_str": r_fs["cand_intervals"]}}
        cands_t11 = r_fs["compat_candidates"]
        t11_zero_sha = t11_swap_pid = t11_bad_echo = False
        try:
            h4.verify_0b3_commitment_strict({"committed_probe_id": "probe_00", "frozen_state": r_fs, "commit_sha256": "0" * 64, "budget": {"n_catalog_probes": 2, "n_compat_candidates": len(cands_t11)}}, compat_candidates=cands_t11, sealed_catalog=sealed_cat)
        except h4.HardStopError as exc:
            t11_zero_sha = (exc.code == "ERR_0B3_COMMIT_SHA_MISMATCH")
        fs_bad_pid = dict(r_fs, committed_probe_id="probe_01")
        try:
            h4.verify_0b3_commitment_strict({"committed_probe_id": "probe_00", "frozen_state": fs_bad_pid, "commit_sha256": c4.sha256_canonical(fs_bad_pid), "budget": {"n_catalog_probes": 2, "n_compat_candidates": len(cands_t11)}}, compat_candidates=cands_t11, sealed_catalog=sealed_cat)
        except h4.HardStopError as exc:
            t11_swap_pid = (exc.code == "ERR_0B3_FROZEN_STATE_TAMPER")
        try:
            bad_echo_dec = {"status": "UNIQUE_CLASS", "selected_class": "EC_00", "compatible_classes": ["EC_00"], "committed_probe_id": "probe_00", "commit_sha256": r_sha, "y_obs_rat": "-1/1", "budget": {"n_cand_intervals_checked": len(r_ivs), "n_compat_classes": 1}}
            h4.verify_and_adjudicate_0b3_branch_response(bad_echo_dec, expected_pid="probe_00", expected_commit_sha=r_sha, expected_y_rat_str="0/1", sealed_cand_ivs=r_ivs, sealed_cand_to_class=r_c2c, y_rat=Fraction(0), true_world_class="EC_00", immediate_hard_stop=True)
        except h4.HardStopError as exc:
            t11_bad_echo = (exc.code == "ERR_0B3_BRANCH_VERIFIER_HARD_STOP" and exc.detail.get("y_echo_ok") is False)
        tests["t11_g3_three_commit_and_echo_tampers_caught"] = {
            "zero_sha_caught": t11_zero_sha, "swapped_fs_pid_caught": t11_swap_pid, "forged_y_echo_caught": t11_bad_echo,
            "pass": t11_zero_sha and t11_swap_pid and t11_bad_echo,
        }

        # t12: S0 twin-centroid cid-swap invariance AND Layer 2 S0 large translation u=(30,0,0) SE(3) equivariance!
        c_tw1 = [{"cid": "cand_00", "equiv_class": "EC_00", "priority_rank": 0, "R": np.eye(3).tolist(), "t": [1.5, 0., 0.]}, {"cid": "cand_01", "equiv_class": "EC_01", "priority_rank": 1, "R": np.eye(3).tolist(), "t": [-1.5, 0., 0.]}]
        c_tw2 = [{"cid": "cand_00", "equiv_class": "EC_01", "priority_rank": 1, "R": np.eye(3).tolist(), "t": [-1.5, 0., 0.]}, {"cid": "cand_01", "equiv_class": "EC_00", "priority_rank": 0, "R": np.eye(3).tolist(), "t": [1.5, 0., 0.]}]
        r_tw1 = h4.invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "candidates": c_tw1, "restraints": None})["deterministic_result"]
        r_tw2 = h4.invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "candidates": c_tw2, "restraints": None})["deterministic_result"]
        u30 = np.array([30.0, 0.0, 0.0], dtype=np.float64)
        s0_orig = h4.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
        s0_sh30 = h4.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": (P + u30[None, :]).tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
        err_u30 = float(np.linalg.norm((np.asarray(s0_sh30["t"]) - u30) - np.asarray(s0_orig["t"])))
        tests["t12_s0_cid_swap_and_u30_translation_equivariance"] = {
            "cid_swap_same_pose": (r_tw1["t"] == r_tw2["t"] == [1.5, 0.0, 0.0]),
            "u30_inv_t_err": err_u30,
            "pass": (r_tw1["t"] == r_tw2["t"] == [1.5, 0.0, 0.0]) and err_u30 <= 1e-12,
        }

        # t13: Closing Codex #1 §377.2 #1 — Forged L2 S0 top-level (R, t) from S_loc while keeping S0 proposed_modes caught IMMEDIATELY!
        forged_s0 = dict(s0_orig, R=R_t.tolist(), t=t_t.tolist())
        t13_s0_caught = False
        t13_code = None
        try:
            h4.verify_full_0b1_output(forged_s0, layer=2, P=P, R_local=R_loc, restraints=None, omega_radius=c4.OMEGA_L2_RADIUS, context_tag="t13_forged_s0_top")
        except h4.HardStopError as exc:
            t13_s0_caught = (exc.code in ("ERR_0B1_L2_TOP_MODE_MISMATCH", "ERR_0B1_L2_S0_ANCHOR_MISMATCH"))
            t13_code = exc.code
        tests["t13_l2_forged_s0_top_pose_mismatch_caught"] = {"caught": t13_s0_caught, "code": t13_code, "pass": t13_s0_caught}

        # t14: Closing Codex #1 §377.2 #2 — ALL THREE 0B-2 faults caught IMMEDIATELY!
        c4_axis = np.array([0.0, 0.0, 1.0])
        R_b = c4.random_so3(rng)
        t_b = np.array([0.3 * c4.SCALE_L, -0.2 * c4.SCALE_L, 0.1 * c4.SCALE_L])
        p_c = np.mean(P, axis=0)
        r_c = np.mean(R_loc, axis=0)
        orb_poses = [(c4.axis_angle_to_so3(c4_axis, k * 0.5 * math.pi) @ R_b, t_b + (R_b - (c4.axis_angle_to_so3(c4_axis, k * 0.5 * math.pi) @ R_b)) @ r_c, f"c4_{k}") for k in range(4)]
        cands_t14, _ = h4.gen_disjoint_candidate_library_with_forced(rng, 12, orb_poses, t_box=c4.G2_DRAW_T_BOX)
        loc_t14 = [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": c4.evaluate_restraint_value({"kind": "dist_exact", "p_idx": 0, "r_idx": 0}, P, R_loc, orb_poses[0][0], orb_poses[0][1]), "tol": 1e-4 * c4.SCALE_L}]
        # Use 2-point COM-like loose loc so all 4 orb poses are loc-compat
        loc_t14 = [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 50.0, "tol": 0.0}]
        Pw14, Rw14 = np.ones(P.shape[0]), np.ones(R_loc.shape[0])
        I_t14_clean = h4._compute_noisefree_hetero_curve(P, Pw14, R_loc, Rw14, orb_poses[0][0], orb_poses[0][1], c4.Q_FULL)
        sim14 = h4._draw_noisy_scattering_from_clean(rng, I_t14_clean)
        Iw14, Cw14 = sim14["I_obs"][:c4.Q_WORK_N], sim14["cov_work_obs"]
        out_jnt14 = h4.invoke_blind_worker({"task": "gate0b2_scat", "P_coords": P.tolist(), "P_weights": Pw14.tolist(), "R_local_coords": R_loc.tolist(), "R_weights": Rw14.tolist(), "scale_L": c4.SCALE_L, "candidates": cands_t14, "loc_restraints": loc_t14, "q_work": c4.Q_WORK.tolist(), "I_work": Iw14.tolist(), "cov_work": Cw14.tolist(), "tau_infeas": c4.TAU_INFEAS_CHI2_DOF, "tau_near_deg": c4.TAU_NEAR_DEG_SEP, "tau_chi2_gap": c4.TAU_CHI2_GAP})["deterministic_result"]
        # Fault A: S_loc returning 1 valid class out of multiple compatible classes (with valid budget so status check fires!)
        c0_14 = cands_t14[0]
        n_comp_14 = sum(1 for c in cands_t14 if max(c4.restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in loc_t14) <= c4.FEAS_EPS)
        f14_sloc_1cls = {"status": "UNIQUE_POSE", "selected_cid": c0_14["cid"], "selected_class": c0_14["equiv_class"], "R": c0_14["R"], "t": c0_14["t"], "compatible_classes": [c0_14["equiv_class"]], "budget": {"n_candidates_evaluated": len(cands_t14), "n_loc_compat_candidates": n_comp_14, "n_scat_fits": 0}}
        t14_a = t14_b = t14_c = False
        try:
            h4.verify_full_0b2_output(f14_sloc_1cls, P=P, P_w=Pw14, R_local=R_loc, R_w=Rw14, candidates=cands_t14, loc_restraints=loc_t14, I_work=None, cov_work=None, context_tag="t14_a")
        except h4.HardStopError as exc:
            t14_a = (exc.code == "ERR_0B2_SLOC_MULTI_CLASS_MUST_BE_AMBIGUOUS")
        # Fault B: Joint zeroing delta_pair & chi2_gap while keeping UNIQUE_POSE
        f14_zero_sep = dict(out_jnt14, delta_pair=0.0, chi2_gap=0.0)
        try:
            h4.verify_full_0b2_output(f14_zero_sep, P=P, P_w=Pw14, R_local=R_loc, R_w=Rw14, candidates=cands_t14, loc_restraints=loc_t14, I_work=Iw14, cov_work=Cw14, context_tag="t14_b")
        except h4.HardStopError as exc:
            t14_b = (exc.code in ("ERR_0B2_DELTA_PAIR_MISMATCH", "ERR_0B2_CHI2_GAP_MISMATCH"))
        # Fault C: Joint doubling fitted_alpha before q_hold freeze!
        f14_dbl_alpha = dict(out_jnt14, fitted_alpha=2.0 * float(out_jnt14.get("fitted_alpha", 1.0)))
        try:
            h4.verify_full_0b2_output(f14_dbl_alpha, P=P, P_w=Pw14, R_local=R_loc, R_w=Rw14, candidates=cands_t14, loc_restraints=loc_t14, I_work=Iw14, cov_work=Cw14, context_tag="t14_c")
        except h4.HardStopError as exc:
            t14_c = (exc.code == "ERR_0B2_FITTED_NUISANCE_PARAM_MISMATCH")
        tests["t14_g2_three_verifier_faults_caught"] = {
            "jnt14_base_status": out_jnt14["status"],
            "sloc_forged_single_class_caught": t14_a,
            "joint_zeroed_sep_caught": t14_b,
            "joint_doubled_alpha_caught": t14_c,
            "pass": out_jnt14["status"] == "UNIQUE_POSE" and t14_a and t14_b and t14_c,
        }

        # t15: Closing Codex #1 §377.2 #3 — prob_stress immediate abort in BOTH directions (pos at calls==1, neg at calls==2)!
        ps_calls_pos = {"n": 0}
        def _bad_pos_worker(req: Dict[str, Any]) -> Dict[str, Any]:
            ps_calls_pos["n"] += 1
            y = c4.to_fraction(req["y_obs"])
            cc = h4._independent_verifier_compat_classes(r_ivs, r_c2c, y)
            d = c4.exact_decoder_decision(cc); d["committed_probe_id"] = "probe_00"; d["commit_sha256"] = r_sha
            d["y_obs_rat"] = "-99/1" if ps_calls_pos["n"] == 1 else c4.rat_to_str(y)
            d["budget"] = {"n_cand_intervals_checked": len(r_ivs), "n_compat_classes": len(cc)}
            return {"deterministic_result": d, "input_sha256": "0" * 64, "det_result_sha256": "0" * 64}

        t15_pos_halted = False
        try:
            h4._eval_0b3_prob_stress_pair_immediate(
                verified_fs=r_fs, verified_commit_sha=r_sha, committed_probe_id="probe_00",
                sealed_cand_ivs=r_ivs, sealed_cand_to_class=r_c2c, world_pos_class="EC_00", world_neg_class="EC_01",
                world_pos_full_iv=(Fraction(0), Fraction(1)), world_neg_full_iv=(Fraction(3), Fraction(4)),
                y_p=Fraction(1, 2), y_n=Fraction(7, 2), worker_fn=_bad_pos_worker,
            )
        except h4.HardStopError:
            t15_pos_halted = True

        ps_calls_neg = {"n": 0}
        def _bad_neg_worker(req: Dict[str, Any]) -> Dict[str, Any]:
            ps_calls_neg["n"] += 1
            y = c4.to_fraction(req["y_obs"])
            cc = h4._independent_verifier_compat_classes(r_ivs, r_c2c, y)
            d = c4.exact_decoder_decision(cc); d["committed_probe_id"] = "probe_00"; d["commit_sha256"] = r_sha
            d["y_obs_rat"] = "-99/1" if ps_calls_neg["n"] == 2 else c4.rat_to_str(y)
            d["budget"] = {"n_cand_intervals_checked": len(r_ivs), "n_compat_classes": len(cc)}
            return {"deterministic_result": d, "input_sha256": "0" * 64, "det_result_sha256": "0" * 64}

        t15_neg_halted = False
        try:
            h4._eval_0b3_prob_stress_pair_immediate(
                verified_fs=r_fs, verified_commit_sha=r_sha, committed_probe_id="probe_00",
                sealed_cand_ivs=r_ivs, sealed_cand_to_class=r_c2c, world_pos_class="EC_00", world_neg_class="EC_01",
                world_pos_full_iv=(Fraction(0), Fraction(1)), world_neg_full_iv=(Fraction(3), Fraction(4)),
                y_p=Fraction(1, 2), y_n=Fraction(7, 2), worker_fn=_bad_neg_worker,
            )
        except h4.HardStopError:
            t15_neg_halted = True

        tests["t15_g3_prob_stress_immediate_abort_both_directions"] = {
            "pos_halted_at_calls": ps_calls_pos["n"], "neg_halted_at_calls": ps_calls_neg["n"],
            "pass": t15_pos_halted and ps_calls_pos["n"] == 1 and t15_neg_halted and ps_calls_neg["n"] == 2,
        }

        # t16: Closing Codex #1 §377.4 #3 — Mid-run HardStopError preserves completed gates AND partial prefix in 0o444 receipt!
        mid_receipt = tmp_dir / "midrun_halt_receipt.json"
        rc_mid = h4.run_harness_pipeline(mode="dev_ut", out_json=mid_receipt, annex_md=annex_md, controller_info=ctrl_env, inject_midrun_0b1_fault=True)
        dp_mid = c4.load_json_strict_no_dup(mid_receipt.read_bytes())["deterministic_payload"]
        mid_mode = oct(stat.S_IMODE(mid_receipt.lstat().st_mode))
        has_l1_prefix = isinstance(dp_mid.get("partial_progress_prefix"), dict) and isinstance(dp_mid["partial_progress_prefix"].get("gate_0b1_partial"), dict) and dp_mid["partial_progress_prefix"]["gate_0b1_partial"].get("layer1") is not None
        tests["t16_midrun_hard_stop_preserves_partial_prefix_0444"] = {
            "exit_code": rc_mid, "receipt_kind": dp_mid.get("receipt_kind"), "receipt_mode": mid_mode,
            "gates_executed": dp_mid["gates_executed"], "has_l1_partial_prefix": has_l1_prefix,
            "pass": rc_mid == 2 and dp_mid["hard_stop_triggered"] is True and dp_mid["gates_executed"] == ["section1"] and has_l1_prefix and dp_mid["gate_0b2"] is None and dp_mid["gate_0b3"] is None and mid_mode == "0o444",
        }

        # t17: Closing Codex #1 §379.3 #1 — Non-unique non-null selected_cid (AMBIGUOUS & REFUSED) AND 0B-2 n_scat_fits=0 budget forgery caught IMMEDIATELY!
        out_sloc14 = h4.invoke_blind_worker({"task": "gate0b2_scat", "P_coords": P.tolist(), "P_weights": Pw14.tolist(), "R_local_coords": R_loc.tolist(), "R_weights": Rw14.tolist(), "scale_L": c4.SCALE_L, "candidates": cands_t14, "loc_restraints": loc_t14, "I_work": None})["deterministic_result"]
        t17_amb_cid = t17_ref_cid = t17_bad_budget = False
        try:
            h4.verify_full_0b2_output(dict(out_sloc14, selected_cid=c0_14["cid"]), P=P, P_w=Pw14, R_local=R_loc, R_w=Rw14, candidates=cands_t14, loc_restraints=loc_t14, I_work=None, cov_work=None, context_tag="t17_amb_cid")
        except h4.HardStopError as exc:
            t17_amb_cid = (exc.code == "ERR_0B2_NONUNIQUE_HAS_SELECTION_OR_POSE")
        try:
            h4.verify_full_0b2_output(dict(out_g2_1c, selected_cid=cands[0]["cid"]), P=P, P_w=np.ones(P.shape[0]), R_local=R_loc, R_w=np.ones(R_loc.shape[0]), candidates=cands, loc_restraints=rests_1c, I_work=(I_clean_1 * (1.0 + 0.70 * np.sin(11.0 * c4.Q_WORK))), cov_work=c4.build_ar1_cov(I_clean_1), context_tag="t17_ref_cid")
        except h4.HardStopError as exc:
            t17_ref_cid = (exc.code == "ERR_0B2_NONUNIQUE_HAS_SELECTION_OR_POSE")
        bad_bud_jnt = dict(out_jnt14, budget=dict(out_jnt14["budget"], n_scat_fits=0))
        try:
            h4.verify_full_0b2_output(bad_bud_jnt, P=P, P_w=Pw14, R_local=R_loc, R_w=Rw14, candidates=cands_t14, loc_restraints=loc_t14, I_work=Iw14, cov_work=Cw14, context_tag="t17_bad_budget")
        except h4.HardStopError as exc:
            t17_bad_budget = (exc.code == "ERR_0B2_BUDGET_MISMATCH")
        tests["t17_g2_nonunique_selected_cid_and_budget_forgery_caught"] = {
            "ambiguous_nonnull_selected_cid_caught": t17_amb_cid,
            "refused_nonnull_selected_cid_caught": t17_ref_cid,
            "joint_forged_n_scat_fits_zero_caught": t17_bad_budget,
            "pass": t17_amb_cid and t17_ref_cid and t17_bad_budget,
        }

        # t18: Closing Codex #1 §379.3 #2 — Mid-run prob_stress HardStop preserves ALL completed 0B-3 subbooks (ana/main/pi1/4a/4b/4c) + prob_stress gen_log prefix!
        def _fast_inproc_0b3_worker(req: Dict[str, Any]) -> Dict[str, Any]:
            det_r = w5.dispatch_task(req)
            return {"deterministic_result": det_r, "input_sha256": c4.sha256_canonical(req), "det_result_sha256": c4.sha256_canonical(det_r)}

        pp_g3: Dict[str, Any] = {}
        t18_halted = False
        try:
            h4.run_gate0b3(h4.DEV_SEED_NAMESPACE, partial_progress=pp_g3, _worker_fn=_fast_inproc_0b3_worker, inject_prob_stress_pos_fault=True)
        except h4.HardStopError as exc:
            t18_halted = (exc.code == "ERR_0B3_BRANCH_VERIFIER_HARD_STOP")
        g3p = pp_g3.get("gate_0b3_partial") or {}
        req_g3_keys = ("analytical_20", "main_hetero_20", "pi1_sanity_6", "subbook_4a_everywhere_indist", "subbook_4b_partial_overlap_and_touch", "subbook_4c_empty_intersection", "unbounded_noise_prob_stress_partial")
        all_g3_prefix_present = all(k in g3p for k in req_g3_keys)
        ps_gl_ok = isinstance((g3p.get("unbounded_noise_prob_stress_partial") or {}).get("generation_log"), dict) and len(g3p["unbounded_noise_prob_stress_partial"]["generation_log"]["attempt_events"]) >= 1
        tests["t18_g3_prob_stress_halt_preserves_4a_4b_4c_and_genlog_prefix"] = {
            "halted_hard_stop": t18_halted, "preserved_subbooks": sorted(g3p.keys()),
            "all_6_completed_subbooks_plus_ps_genlog_preserved": all_g3_prefix_present and ps_gl_ok,
            "pass": t18_halted and all_g3_prefix_present and ps_gl_ok,
        }

        # t19: Closing Codex #1 §381.2 #2 & §383.2 — Exhaustive per-field strict exact-int & algebraic-identity budget check across L1 (S0 + observed), L2 (all 5 paths & all 7 fields + n_clusters), 0B-2, AND 0B-3!
        out_l1_1c = h4.invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "candidates": cands, "restraints": rests_1c})["deterministic_result"]
        out_l1_s0 = h4.invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "candidates": cands, "restraints": None})["deterministic_result"]
        out_l2_s0 = h4.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
        out_l2_empty = h4.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": []})["deterministic_result"]
        out_l2_oxy = h4.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": oxy["P"].tolist(), "R_local_coords": oxy["R_local"].tolist(), "scale_L": c4.SCALE_L, "domain_radius": c4.OMEGA_L2_RADIUS, "restraints": oxy["restraints"]})["deterministic_result"]

        def _mut_budget_rejects(verify_fn: Any, base_res: Dict[str, Any], k: str, bad_val: Any) -> bool:
            b = dict(base_res["budget"])
            if bad_val is None:
                b.pop(k, None)
            else:
                b[k] = bad_val
            try:
                verify_fn(dict(base_res, budget=b))
                return False
            except h4.HardStopError:
                return True

        def _check_all_bad_types(verify_fn: Any, base_res: Dict[str, Any], keys: Tuple[str, ...], check_plus1: bool = True) -> bool:
            for k in keys:
                orig = base_res["budget"][k]
                bads: List[Any] = [orig + 0.5, True, False, str(orig), None, -1]
                if check_plus1:
                    bads.append(orig + 1)
                if not all(_mut_budget_rejects(verify_fn, base_res, k, bv) for bv in bads):
                    return False
            return True

        v_l1_obs = lambda r: h4.verify_full_0b1_output(r, layer=1, P=P, R_local=R_loc, restraints=rests_1c, candidates=cands, context_tag="t19_l1_obs")
        v_l1_s0 = lambda r: h4.verify_full_0b1_output(r, layer=1, P=P, R_local=R_loc, restraints=None, candidates=cands, context_tag="t19_l1_s0")
        v_l2_s0 = lambda r: h4.verify_full_0b1_output(r, layer=2, P=P, R_local=R_loc, restraints=None, candidates=None, context_tag="t19_l2_s0")
        v_l2_emp = lambda r: h4.verify_full_0b1_output(r, layer=2, P=P, R_local=R_loc, restraints=[], candidates=None, context_tag="t19_l2_emp")
        rests_con_t19 = list(rests_12) + [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": d00 + 0.003, "tol": 0.001}]
        v_l2_con = lambda r: h4.verify_full_0b1_output(r, layer=2, P=P, R_local=R_loc, restraints=rests_con_t19, candidates=None, context_tag="t19_l2_con")
        v_l2_exh = lambda r: h4.verify_full_0b1_output(r, layer=2, P=P_ex, R_local=R_ex, restraints=ex_rests, candidates=None, context_tag="t19_l2_exh")
        v_l2_oxy = lambda r: h4.verify_full_0b1_output(r, layer=2, P=oxy["P"], R_local=oxy["R_local"], restraints=oxy["restraints"], candidates=None, context_tag="t19_l2_oxy")
        v_g2 = lambda r: h4.verify_full_0b2_output(r, P=P, P_w=Pw14, R_local=R_loc, R_w=Rw14, candidates=cands_t14, loc_restraints=loc_t14, I_work=Iw14, cov_work=Cw14, context_tag="t19_g2")

        l1_keys = ("max_candidates_ceiling", "n_candidates_evaluated", "n_restraints_evaluated", "n_compatible_candidates")
        l2_keys = ("max_grid_starts_ceiling", "max_lm_iters_per_start", "n_grid_starts", "n_trilateration_proposals", "n_nullspace_probes", "n_lm_runs", "n_feasible_raw")
        g2_keys = ("n_candidates_evaluated", "n_loc_compat_candidates", "n_scat_fits")

        t19_l1_obs_all = (out_l1_1c["budget"]["n_compatible_candidates"] == 1) and _check_all_bad_types(v_l1_obs, out_l1_1c, l1_keys, check_plus1=True)
        t19_l1_s0_all = _check_all_bad_types(v_l1_s0, out_l1_s0, l1_keys, check_plus1=True)
        t19_l2_s0_all = _check_all_bad_types(v_l2_s0, out_l2_s0, l2_keys, check_plus1=True)
        t19_l2_emp_all = _check_all_bad_types(v_l2_emp, out_l2_empty, l2_keys, check_plus1=True)
        t19_l2_con_all = _check_all_bad_types(v_l2_con, out_contra, l2_keys, check_plus1=True)
        t19_l2_exh_all = _check_all_bad_types(v_l2_exh, out_ex, l2_keys, check_plus1=True)
        t19_l2_oxy_types = _check_all_bad_types(v_l2_oxy, out_l2_oxy, l2_keys, check_plus1=False)
        t19_l2_oxy_ident = (
            all(_mut_budget_rejects(v_l2_oxy, out_l2_oxy, k, out_l2_oxy["budget"][k] + 1) for k in ("max_grid_starts_ceiling", "max_lm_iters_per_start", "n_grid_starts", "n_trilateration_proposals", "n_nullspace_probes", "n_lm_runs"))
            and _mut_budget_rejects(v_l2_oxy, out_l2_oxy, "n_feasible_raw", out_l2_oxy["budget"]["n_lm_runs"] + 1)
            and _mut_budget_rejects(v_l2_oxy, out_l2_oxy, "n_feasible_raw", out_l2_oxy["n_clusters"] - 1)
        )
        t19_l2_ncl = (out_l2_s0["n_clusters"] == 1)
        for bv in (1.5, True, "1", None, 2):
            try:
                v_l2_s0(dict(out_l2_s0, n_clusters=bv))
                t19_l2_ncl = False
            except h4.HardStopError:
                pass
        t19_g2_all = _check_all_bad_types(v_g2, out_jnt14, g2_keys, check_plus1=True)
        t19_g2_dof = True
        for bv in (out_jnt14["dof_work"] + 0.5, True, str(out_jnt14["dof_work"]), None, out_jnt14["dof_work"] + 1):
            try:
                v_g2(dict(out_jnt14, dof_work=bv))
                t19_g2_dof = False
            except h4.HardStopError:
                pass

        good_com_t19 = {"committed_probe_id": "probe_00", "frozen_state": r_fs, "commit_sha256": r_sha, "budget": {"n_catalog_probes": 2, "n_compat_candidates": len(cands_t11)}}
        v_g3_com = lambda c: h4.verify_0b3_commitment_strict(c, compat_candidates=cands_t11, sealed_catalog=sealed_cat)
        t19_g3_com = _check_all_bad_types(v_g3_com, good_com_t19, ("n_compat_candidates",), check_plus1=True) and _check_all_bad_types(v_g3_com, good_com_t19, ("n_catalog_probes",), check_plus1=False)
        good_dec_t19 = {"status": "UNIQUE_CLASS", "selected_class": "EC_00", "compatible_classes": ["EC_00"], "committed_probe_id": "probe_00", "commit_sha256": r_sha, "y_obs_rat": "0/1", "budget": {"n_cand_intervals_checked": len(r_ivs), "n_compat_classes": 1}}
        v_g3_dec = lambda d: h4.verify_and_adjudicate_0b3_branch_response(d, expected_pid="probe_00", expected_commit_sha=r_sha, expected_y_rat_str="0/1", sealed_cand_ivs=r_ivs, sealed_cand_to_class=r_c2c, y_rat=Fraction(0), true_world_class="EC_00", immediate_hard_stop=True)
        t19_g3_dec = _check_all_bad_types(v_g3_dec, good_dec_t19, ("n_cand_intervals_checked", "n_compat_classes"), check_plus1=True)

        tests["t19_exhaustive_strict_int_and_identity_budget_checks_all_gates"] = {
            "l1_obs_all_4_fields": t19_l1_obs_all, "l1_s0_all_4_fields": t19_l1_s0_all,
            "l2_s0_all_7_fields": t19_l2_s0_all, "l2_empty_all_7_fields": t19_l2_emp_all,
            "l2_contradiction_all_7_fields": t19_l2_con_all, "l2_exhausted_all_7_fields": t19_l2_exh_all,
            "l2_feasible_all_7_types": t19_l2_oxy_types, "l2_feasible_algebraic_identities": t19_l2_oxy_ident,
            "l2_nclusters_strict": t19_l2_ncl, "g2_all_3_budget_fields": t19_g2_all, "g2_dof_strict": t19_g2_dof,
            "g3_commit_and_decode_budgets": t19_g3_com and t19_g3_dec,
            "pass": t19_l1_obs_all and t19_l1_s0_all and t19_l2_s0_all and t19_l2_emp_all and t19_l2_con_all and t19_l2_exh_all and t19_l2_oxy_types and t19_l2_oxy_ident and t19_l2_ncl and t19_g2_all and t19_g2_dof and t19_g3_com and t19_g3_dec,
        }

        # t20: Closing Codex #1 §383.2 — Full-gate run_gate0b1 immediate-halt replay on ALL THREE exact forged-budget cases (L1 S0 64->64.5, L2 S_loc 48->48.5, L2 mirror tril->tril+0.5)!
        def _run_g1_tamper(mode_name: str) -> Tuple[bool, Optional[str], int]:
            st = {"calls": 0, "tampered": False}
            def _w(req: Dict[str, Any]) -> Dict[str, Any]:
                st["calls"] += 1
                dr = w5.dispatch_task(req)
                if not st["tampered"]:
                    if mode_name == "l1_s0_64p5" and req["task"] == "gate0b1_layer1" and req.get("restraints") is None:
                        dr = dict(dr, budget=dict(dr["budget"], n_compatible_candidates=dr["budget"]["n_compatible_candidates"] + 0.5))
                        st["tampered"] = True
                    elif mode_name == "l2_sloc_48p5" and req["task"] == "gate0b1_layer2" and req.get("restraints") and dr["budget"].get("n_grid_starts") == c4.L2_GRID_N_ROT:
                        dr = dict(dr, budget=dict(dr["budget"], n_grid_starts=dr["budget"]["n_grid_starts"] + 0.5))
                        st["tampered"] = True
                    elif mode_name == "l2_mirror_tril_p5" and req["task"] == "gate0b1_layer2" and len(req["P_coords"]) == 3 and req.get("restraints") and len(req["restraints"]) == 9 and dr["budget"].get("n_trilateration_proposals", 0) >= 2:
                        dr = dict(dr, budget=dict(dr["budget"], n_trilateration_proposals=dr["budget"]["n_trilateration_proposals"] + 0.5))
                        st["tampered"] = True
                return {"deterministic_result": dr, "input_sha256": c4.sha256_canonical(req), "det_result_sha256": c4.sha256_canonical(dr)}
            try:
                h4.run_gate0b1(h4.DEV_SEED_NAMESPACE, _worker_fn=_w)
                return False, None, st["calls"]
            except h4.HardStopError as exc:
                return st["tampered"], exc.code, st["calls"]

        t20_a_ok, t20_a_code, t20_a_calls = _run_g1_tamper("l1_s0_64p5")
        t20_b_ok, t20_b_code, t20_b_calls = _run_g1_tamper("l2_sloc_48p5")
        t20_c_ok, t20_c_code, t20_c_calls = _run_g1_tamper("l2_mirror_tril_p5")
        tests["t20_full_gate0b1_replay_immediate_halt_on_budget_forgery"] = {
            "l1_s0_64p5_halted": t20_a_ok, "l1_s0_code": t20_a_code, "l1_s0_calls": t20_a_calls,
            "l2_sloc_48p5_halted": t20_b_ok, "l2_sloc_code": t20_b_code, "l2_sloc_calls": t20_b_calls,
            "l2_mirror_tril_p5_halted": t20_c_ok, "l2_mirror_code": t20_c_code, "l2_mirror_calls": t20_c_calls,
            "pass": (
                t20_a_ok and t20_a_code == "ERR_0B1_L1_S0_BUDGET_COMPAT_MISMATCH" and t20_a_calls < 117
                and t20_b_ok and t20_b_code == "ERR_0B1_L2_BUDGET_INVALID_INT_FIELD" and t20_b_calls < 225
                and t20_c_ok and t20_c_code == "ERR_0B1_L2_BUDGET_INVALID_INT_FIELD" and t20_c_calls < 225
            ),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {"schema": "phase7_card8_gate0b_fault_negative_tests_v7", "n_tests": len(tests), "all_pass": all_pass, "tests": tests}
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det_payload)).hexdigest(),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "controller_env": ctrl_env},
    }
    _write_immutable_excl_json(out_json, out_obj)
    print(f"CARD8_GATE0B_V7_FAULT_TESTS_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Offline Controller v7 for Phase 7 Card #8 Gate 0B")
    ap.add_argument("--mode", choices=["dev_ut", "official_sealed"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=None)
    ap.add_argument("--manifest-json", default=None)
    ap.add_argument("--seed-commit-json", default=None)
    ap.add_argument("--self-test-faults", action="store_true")
    args = ap.parse_args()

    # Step 1 (PURE STDLIB ONLY!): verify interpreter/flags/env/UID & install kernel seccomp-BPF network deny!
    ctrl_env = _stdlib_verify_bootstrap_env(args.mode)
    ctrl_env["seccomp"] = _stdlib_install_seccomp_deny()

    # Only AFTER seccomp is active do we import numpy or project modules!
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import numpy as np
    ctrl_env["numpy_version"] = np.__version__

    out_path = Path(args.out_json).resolve()
    raw_annex_path = Path(args.annex_md) if args.annex_md is not None else (THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md" if args.mode == "official_sealed" else THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC7.md")

    if args.self_test_faults:
        if args.mode != "dev_ut":
            raise RuntimeError("ERR_FAULT_TESTS_DEV_UT_ONLY")
        return run_fault_and_negative_self_tests(out_path, raw_annex_path.resolve(), ctrl_env)

    lc_state: Optional[Dict[str, Any]] = None
    if args.mode == "official_sealed":
        if not args.manifest_json or not args.seed_commit_json:
            raise RuntimeError("ERR_OFFICIAL_SEALED_REQUIRES_MANIFEST_AND_SEED_COMMIT")
        lc_state = _verify_official_preconditions_and_acquire_lock(
            lock_dir=OFFICIAL_OUT_DIR,
            out_path=out_path,
            annex_path=raw_annex_path,
            manifest_path=Path(args.manifest_json),
            seed_commit_path=Path(args.seed_commit_json),
            ctrl_env=ctrl_env,
            require_root_0444_check=True,
        )

    return _execute_official_or_dev_pipeline(
        mode=args.mode,
        out_path=out_path,
        annex_path=raw_annex_path.resolve(),
        ctrl_env=ctrl_env,
        lc_state=lc_state,
    )


if __name__ == "__main__":
    raise SystemExit(main())
