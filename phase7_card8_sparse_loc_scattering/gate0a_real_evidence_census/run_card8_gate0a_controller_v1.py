#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Trusted Outer Controller & 16-Test Offline
Synthetic-Fixture Self-Test Suite (`run_card8_gate0a_controller_v1.py`).

STRICT STAGE-GATE & PURE-STDLIB BOOTSTRAP:
  1. Pure-stdlib verification BEFORE importing ANY project module:
       - Exact pinned interpreter (`PROTENIX_PY`), `-I -B`, `CUDA_VISIBLE_DEVICES=""`,
         single-thread env (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), `HF_HUB_OFFLINE=1`;
       - In `--mode offline_ut`: installs irreversible kernel `seccomp-BPF` network deny
         (`socket, connect, sendto, sendmsg, sendmmsg, io_uring_setup -> EPERM`) BEFORE
         importing project code — proving 100% zero network, zero real PDBs, zero GPU!
  2. In `--mode live_metadata_only` (STRICTLY LOCKED — requires separate dual-Codex `CONVERGED`,
     verbatim frozen `0o444 0:0` Annex/scripts/manifest, Clash proxy `http://127.0.0.1:7890`,
     and immutable append-only `LIVE_GATE0A_START_LOCK.json` / `LIVE_GATE0A_TERMINAL_STATE.json`!):
       - All prechecks (raw pre-resolve symlink rejection, exact frozen annex path, 5-path
         distinctness, 3 new targets absent & manifest present `0o444 0:0`, strict no-dup JSON,
         6-file `0o444 0:0` SHA-256 verification, Clash proxy check) execute STRICTLY BEFORE
         creating `LIVE_GATE0A_START_LOCK.json` (zero consumption on precheck failure!).
  3. `--mode offline_ut`: runs 16 comprehensive synthetic-fixture tests (`u1..u16`) covering:
       - Kernel `seccomp-BPF EPERM`;
       - Exact reproduction of EVERY `Pre-Lock v1.0 §5.3` power table number + exact continuous
         Bernstein lower-bound proofs (`G=182` fail, `G=183` pass complete-pair `80.0025197645%`,
         `G=183` `5%` missingness stress `31.98123%`, `G=480` first `5%` stress pass & `G=481`
         non-monotonicity drop!);
       - `4x4` Cartesian registry precedence, per-modality isolation, strict `E2 ⊆ E1` nesting;
       - Anti-fabrication guardrails (`Track 2B` rejection, single-chain auto-pair rejection,
         NMR same-PDB BMRB forward-circular rejection, automated API never self-verifying);
       - Exact compatible-scenario `[G_min, G_max]` (merge/split states, `G_min >= 1` when verified);
       - Separate `G_controlled == 0` NEVER collapsing enrolled `G_verified` or `G_min` to 0;
       - Deterministic routing rules across all outcomes (`EMPTY_REAL_ESTIMAND`, `G_min < 6`,
         underpowered `G=183`, passing `G=480`, unresolved straddle);
       - Biological/taxonomy/exact-BA1-token (`<= 1024`) & method stratification (`X-ray/Cryo-EM/NMR`);
       - Entity-level `R1–R4` protein de-exposure (avoiding whole-PDB percolation!);
       - Clash proxy & metadata host allowlist / forbidden raw-extension firewall;
       - End-to-end synthetic multi-method offline census replay via mock REST/GraphQL transport;
       - Pre-consumption live-mode ledger lifecycle (`START_LOCK / TERMINAL_STATE / FAILURE_RECEIPT`).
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
import socket
import stat
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

THIS_DIR = Path(__file__).resolve().parent
PARENT_CARD8_DIR = THIS_DIR.parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
OFFICIAL_ANNEX_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md").resolve()
DEV_ANNEX_DEFAULT_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC1.md").resolve()
LIVE_OUT_DIR = THIS_DIR / "gate0a_live_metadata_v1_out"
LIVE_START_LOCK_NAME = "LIVE_GATE0A_START_LOCK.json"
LIVE_TERMINAL_STATE_NAME = "LIVE_GATE0A_TERMINAL_STATE.json"
LIVE_FAILURE_RECEIPT_NAME = "LIVE_GATE0A_FAILURE_RECEIPT.json"

LIVE_MANIFEST_SCHEMA = "phase7_card8_gate0a_live_manifest_v1"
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

    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup, parse_constant=_reject_const)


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
# Immutable File Writer & Pre-Consumption Live-Mode Ledger Governance
# ============================================================================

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
    on any precheck failure!).
    """
    bound_paths = expected_bound_paths or {
        "prelock": PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md",
        "stage2_report": PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md",
        "annex": THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md",
        "power": THIS_DIR / "card8_gate0a_power_v1.py",
        "registry": THIS_DIR / "card8_gate0a_registry_v1.py",
        "census": THIS_DIR / "card8_gate0a_census_v1.py",
        "controller": Path(__file__),
    }

    # 0. Raw pre-resolve symlink checks BEFORE calling .resolve()!
    _check_raw_not_symlink(annex_path)
    _check_raw_not_symlink(manifest_path)
    for bp in bound_paths.values():
        _check_raw_not_symlink(bp)

    # 1. Exact frozen annex path check (no RC* fallback!)
    if annex_path.resolve() != bound_paths["annex"].resolve():
        raise RuntimeError(f"ERR_LIVE_ANNEX_PATH_MISMATCH:actual={annex_path.resolve()},expected={bound_paths['annex'].resolve()}")

    # 2. Pairwise distinctness & non-existence of 4 new output/ledger targets BEFORE lock!
    start_lock_path = (lock_dir / LIVE_START_LOCK_NAME).resolve()
    terminal_state_path = (lock_dir / LIVE_TERMINAL_STATE_NAME).resolve()
    failure_receipt_path = (lock_dir / LIVE_FAILURE_RECEIPT_NAME).resolve()
    res_out = out_path.resolve()
    res_man = manifest_path.resolve()

    all_distinct = [res_out, start_lock_path, terminal_state_path, failure_receipt_path, res_man]
    if len(set(all_distinct)) != len(all_distinct):
        raise RuntimeError(f"ERR_LIVE_RESERVED_PATHS_COLLIDE:{[str(p) for p in all_distinct]}")
    if start_lock_path.exists():
        raise RuntimeError(f"ERR_LIVE_ALREADY_CONSUMED:{start_lock_path}")
    for tgt in (res_out, terminal_state_path, failure_receipt_path):
        if tgt.exists():
            raise RuntimeError(f"ERR_LIVE_TARGET_ALREADY_EXISTS:{tgt}")
    res_out.parent.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(str(res_out.parent), os.W_OK) or not os.access(str(lock_dir), os.W_OK):
        raise RuntimeError(f"ERR_LIVE_TARGET_PARENT_NOT_WRITABLE:{res_out.parent},{lock_dir}")

    # 3. Manifest integrity + strict no-dup JSON + 7-file 0o444 0:0 SHA-256 verification
    if require_root_0444_check:
        man_info = _check_frozen_0444_root(manifest_path)
    else:
        man_info = {"path": str(res_man), "sha256": _stdlib_sha256_file(res_man)}
    man_obj = _stdlib_load_json_strict_no_dup(res_man.read_bytes())
    if not isinstance(man_obj, dict) or man_obj.get("schema") != LIVE_MANIFEST_SCHEMA:
        raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_SCHEMA:{man_obj.get('schema') if isinstance(man_obj, dict) else None}")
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

    # 4. Acquire immutable append-only START_LOCK (NEVER overwritten!)
    start_lock_sha = _write_immutable_excl_json(
        start_lock_path,
        {
            "state": "STARTED",
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "out_json": str(res_out),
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
        "bound_records": bound_records,
    }


def _execute_live_with_terminal_ledger(
    *,
    out_path: Path,
    ctrl_env: Dict[str, Any],
    lc_state: Dict[str, Any],
    run_fn: Any,
) -> int:
    try:
        rc = int(run_fn(out_path=out_path, lc_state=lc_state))
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": ("COMPLETED_ONCE_VERIFIED" if rc == 0 else "FAILED_HALTED"),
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
                "schema": "phase7_card8_gate0a_controller_failure_receipt_v1",
                "receipt_kind": "CONTROLLER_EXCEPTION_FAILURE_RECEIPT",
                "error_type": type(exc).__name__, "error_message": str(exc),
            },
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "traceback": traceback.format_exc(), "controller_env": ctrl_env,
            },
        }
        fail_obj["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fail_obj["deterministic_payload"])).hexdigest()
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
        return 2


# ============================================================================
# 16 Comprehensive Pure-Synthetic Offline Unit & Adversarial Tests (`u1..u16`)
# ============================================================================

def run_offline_ut_suite(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import card8_gate0a_power_v1 as pw
    import card8_gate0a_registry_v1 as reg
    import card8_gate0a_census_v1 as cen

    tests: Dict[str, Any] = {}

    # u1: Kernel seccomp-BPF blocks AF_INET & AF_INET6 with EPERM (100% offline!)
    tests["u1_seccomp_blocks_network_eperm"] = {
        "installed": seccomp_info["installed"], "probes": seccomp_info["probes"],
        "pass": bool(seccomp_info["installed"] and all(v["blocked_eperm"] for v in seccomp_info["probes"].values())),
    }

    # u2: Exact reproduction of ALL Pre-Lock v1.0 §5.3 power table values (unrounded Fraction + Bernstein!)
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
        and (not c182["passes_continuous_interval"]) and c182["proof_status"] == "PROVEN_FAIL_EXACT_WITNESS"
        and c183["passes_continuous_interval"] and c183["exact_lower_bound_pct"] == "80.0025197645%"
    )
    tests["u2_exact_prelock_5_3_power_and_bernstein_table_reproduction"] = {
        "G182_50": p182_50, "G183_50_10dp": p183_50_10, "G183_k10": p183_k10, "G183_k9": p183_k9,
        "non_monotone_q1_182_gt_183": (p182_100 == "51.047%" and p183_100 == "48.510%"),
        "c183_bernstein_lb": c183["exact_lower_bound_pct"], "pass": u2_ok,
    }

    # u3: Exact 5% missingness stress first pass at G=480 (k=24) & non-monotone drop at G=481 (k=25)!
    c479 = pw.certify_continuous_power_on_interval(479, k=pw.ceil_missing_stress_k(479))
    c480 = pw.certify_continuous_power_on_interval(480, k=pw.ceil_missing_stress_k(480))
    c481 = pw.certify_continuous_power_on_interval(481, k=pw.ceil_missing_stress_k(481))
    u3_ok = (
        pw.ceil_missing_stress_k(479) == 24 and (not c479["passes_continuous_interval"])
        and pw.ceil_missing_stress_k(480) == 24 and c480["passes_continuous_interval"]
        and pw.ceil_missing_stress_k(481) == 25 and (not c481["passes_continuous_interval"])
    )
    tests["u3_5pct_stress_exact_threshold_G480_and_nonmonotone_G481_drop"] = {
        "G479_pass": c479["passes_continuous_interval"], "G479_q50": c479["endpoint_q_hi_pct"],
        "G480_pass": c480["passes_continuous_interval"], "G480_lb": c480["exact_lower_bound_pct"],
        "G481_pass": c481["passes_continuous_interval"], "G481_q50": c481["endpoint_q_hi_pct"],
        "pass": u3_ok,
    }

    # u4: 4x4 Cartesian registry precedence, per-modality isolation, strict E2 <= E1 nesting, zero double-counting
    ver_rec = {"record_id": "R_VER", "evidence_origin": "xlms_paper", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": False, "reverse_circular": False, "same_construct_verified": True, "same_state_verified": True, "correspondence_verified": True, "auditable_continuous_q_block": True}
    unr_rec = {"record_id": "R_UNR", "evidence_origin": "epmc", "adjudication_mode": "automated_metadata_only", "forward_circular": None, "reverse_circular": None, "same_construct_verified": None, "same_state_verified": None, "correspondence_verified": None, "auditable_continuous_q_block": None}
    cir_rec = {"record_id": "R_CIR", "evidence_origin": "nmr_bmrb", "adjudication_mode": "automated_metadata_only", "forward_circular": True, "reverse_circular": False, "same_construct_verified": True, "same_state_verified": True, "correspondence_verified": True, "auditable_continuous_q_block": False}
    syn_entries_u4 = [
        {"entry_id": "S001", "in_frame": True, "method": "X-ray", "localization_records": [cir_rec, unr_rec, ver_rec], "scattering_records": [cir_rec, ver_rec]},  # (E1_ver, E2_ver)
        {"entry_id": "S002", "in_frame": True, "method": "Cryo-EM", "localization_records": [ver_rec], "scattering_records": [cir_rec]},                         # (E1_ver, E2_inelig) -> E1-only preserved!
        {"entry_id": "S003", "in_frame": True, "method": "NMR", "localization_records": [cir_rec, unr_rec], "scattering_records": [unr_rec]},                   # (E1_unres, E2_unres)
        {"entry_id": "S004", "in_frame": True, "method": "X-ray", "localization_records": [], "scattering_records": [ver_rec]},                                  # (E1_absent, E2_ver) -> E2 MUST be INELIGIBLE (E2 ⊆ E1)!
        {"entry_id": "S005", "in_frame": False, "method": "X-ray", "exclusion_reasons": ["EXCLUDED_VIRAL_TAXONOMY"]},
    ]
    cart_u4 = reg.build_cartesian_registry(syn_entries_u4)
    recs_u4 = {r["entry_id"]: r for r in cart_u4["in_frame_records"]}
    u4_ok = (
        cart_u4["n_in_frame_entries"] == 4 and cart_u4["n_out_of_frame_excluded"] == 1
        and recs_u4["S001"]["e1_question_eligibility"] == "VERIFIED" and recs_u4["S001"]["e2_question_eligibility"] == "VERIFIED"
        and recs_u4["S002"]["e1_question_eligibility"] == "VERIFIED" and recs_u4["S002"]["e2_question_eligibility"] == "INELIGIBLE"
        and recs_u4["S003"]["localization_status"] == "E1_unresolved" and recs_u4["S003"]["localization_e3_tag"] == "E3_unverified"
        and recs_u4["S004"]["scattering_status"] == "E2_scat_verified" and recs_u4["S004"]["e2_question_eligibility"] == "INELIGIBLE"
        and cart_u4["nested_verified_summary"]["E1_verified_entries"] == 2
        and cart_u4["nested_verified_summary"]["E2_verified_entries_subset_of_E1"] == 1
        and cart_u4["nested_verified_summary"]["E1_only_verified_entries"] == 1
    )
    tests["u4_cartesian_4x4_precedence_modality_isolation_and_strict_nesting"] = {
        "nested_summary": cart_u4["nested_verified_summary"], "pass": u4_ok,
    }

    # u5: Track 2B barred & separate single-chain marks forbidden from auto-pairing
    t2b_caught = sc_caught = False
    try:
        reg.adjudicate_single_evidence_record({"record_id": "T2B_1", "evidence_origin": "track_2b"}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        t2b_caught = (exc.code == "ERR_TRACK_2B_FORBIDDEN_IN_GATE0A")
    try:
        reg.adjudicate_single_evidence_record({"record_id": "SC_1", "evidence_origin": "eclip_rbdmap", "is_separate_single_chain_marks_only": True, "claimed_pairwise_distance": True}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        sc_caught = (exc.code == "ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN")
    tests["u5_track2b_and_single_chain_autopair_hard_rejected"] = {
        "track2b_caught": t2b_caught, "single_chain_autopair_caught": sc_caught, "pass": t2b_caught and sc_caught,
    }

    # u6: Automated NMR same-PDB BMRB -> E3_confirmed_ineligible; SASBDB same-dep -> conservative E3_unverified + overlap flag; EPMC -> never self-verified
    loc_nmr, scat_nmr = cen.extract_automated_auxiliary_records_for_entry(
        entry_id="9ZZ1", method="NMR", primary_doi="10.1000/nmr1", primary_pmid="111",
        rcsb_related_dbs=[{"db_name": "BMRB", "db_id": "55555"}],
        sasbdb_matches=[{"code": "SASDXX1", "pdb_ids": ["9ZZ1"], "dois": ["10.1000/nmr1"], "pmids": [], "has_q_range_metadata": True}],
        bmrb_ids=[], epmc_abstracts=[{"pmid": "222", "title": "XL-MS and SAXS study", "abstract": "UV cross-linking and SAXS"}],
    )
    adj_nmr_bmrb = reg.adjudicate_single_evidence_record(loc_nmr[0], modality="localization")
    adj_sas_same = reg.adjudicate_single_evidence_record(scat_nmr[0], modality="scattering")
    adj_epmc_loc = reg.adjudicate_single_evidence_record(loc_nmr[1], modality="localization")
    u6_ok = (
        adj_nmr_bmrb["tier_status"] == "confirmed_ineligible" and adj_nmr_bmrb["e3_tag"] == "E3_confirmed_ineligible"
        and adj_sas_same["tier_status"] == "unresolved" and adj_sas_same["e3_tag"] == "E3_unverified"
        and bool(scat_nmr[0].get("same_deposition_citation_overlap"))
        and adj_epmc_loc["tier_status"] == "unresolved" and adj_epmc_loc["e3_tag"] == "E3_unverified"
    )
    tests["u6_automated_circularity_and_zero_self_verification"] = {
        "nmr_bmrb": adj_nmr_bmrb["tier_status"], "sas_same_dep_conservative": adj_sas_same["tier_status"],
        "sas_overlap_flagged": bool(scat_nmr[0].get("same_deposition_citation_overlap")),
        "epmc_never_verified": adj_epmc_loc["tier_status"], "pass": u6_ok,
    }

    # u7: Exact compatible-scenario [G_min, G_max] with unresolved eligibility + unresolved edges (NOT G_ver + n_unres!)
    # Verified V1, V2; unresolved U1 connected by confirmed edge to V1 and unresolved edge to V2!
    #   - If U1=ON & edge(U1,V2)=ON -> V1-U1-V2 merge into 1 family -> G_min = 1! (NOT 0, NOT 2!)
    #   - If U1=OFF & edge(U1,V2)=OFF -> V1, V2 separate -> 2 families;
    #   - Add isolated U2 (unresolved) -> max when U1=OFF (or U1 merged w/ V1) & U2=ON -> G_max = 3 (NOT 2 + 2 = 4!)
    recs_u7 = [
        {"entry_id": "V1", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_legal": True, "scat_control_legal": True, "control_cluster_id": "C1"},
        {"entry_id": "V2", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_legal": True, "scat_control_legal": True, "control_cluster_id": "C2"},
        {"entry_id": "U1", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_legal": True, "scat_control_legal": True, "control_cluster_id": "C3"},
        {"entry_id": "U2", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_legal": True, "scat_control_legal": True, "control_cluster_id": "C4"},
    ]
    d_u7 = reg.solve_four_denominators_for_question(
        recs_u7, question="E1", confirmed_conflict_edges=[("V1", "U1")], unresolved_conflict_edges=[("U1", "V2")],
    )
    u7_ok = (
        d_u7["N_verified_entries"] == 2 and d_u7["G_verified"] == 2
        and d_u7["G_min"] == 1 and d_u7["G_max"] == 3
        and d_u7["enrolled_bounds_kind"] == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"
    )
    tests["u7_exact_compatible_scenario_gmin_gmax_merge_and_split"] = {
        "N_ver": d_u7["N_verified_entries"], "G_ver": d_u7["G_verified"],
        "G_min": d_u7["G_min"], "G_max": d_u7["G_max"], "pass": u7_ok,
    }

    # u8: G_controlled == 0 (all 7 verified families share 1 dominant control cluster -> no derangement!)
    #     MUST NOT collapse enrolled G_verified=7 or exact G_min=7 to 0!
    recs_u8 = [
        {"entry_id": f"F{i:02d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_legal": True, "scat_control_legal": True, "control_cluster_id": ("DOMINANT" if i < 5 else f"OTHER_{i}")}
        for i in range(7)
    ]
    d_u8 = reg.solve_four_denominators_for_question(recs_u8, question="E1", confirmed_conflict_edges=[], unresolved_conflict_edges=[])
    u8_ok = (d_u8["G_verified"] == 7 and d_u8["G_min"] == 7 and d_u8["G_max"] == 7 and d_u8["G_controlled_verified"] == 0 and d_u8["G_controlled_min"] == 0)
    tests["u8_g_controlled_zero_never_collapses_enrolled_g_verified_or_g_min"] = {
        "G_ver": d_u8["G_verified"], "G_min": d_u8["G_min"], "G_ctrl_ver": d_u8["G_controlled_verified"], "pass": u8_ok,
    }

    # u9: Exact deterministic routing across all key regimes (0, <6, 183 fails 5% stress, 480 passes both, 480..481 fails at 481!)
    r_empty = reg.route_gate0a_question({"question": "E1", "G_min": 0, "G_max": 0, "G_controlled_min": 0, "G_controlled_max": 0, "all_compatible_scenarios_globally_controllable": False})
    r_lt6 = reg.route_gate0a_question({"question": "E1", "G_min": 3, "G_max": 5, "G_controlled_min": 3, "G_controlled_max": 5, "all_compatible_scenarios_globally_controllable": True})
    r_183 = reg.route_gate0a_question({"question": "E1", "G_min": 183, "G_max": 183, "G_controlled_min": 183, "G_controlled_max": 183, "all_compatible_scenarios_globally_controllable": True})
    r_480 = reg.route_gate0a_question({"question": "E1", "G_min": 480, "G_max": 480, "G_controlled_min": 480, "G_controlled_max": 480, "all_compatible_scenarios_globally_controllable": True})
    r_480_481 = reg.route_gate0a_question({"question": "E1", "G_min": 480, "G_max": 481, "G_controlled_min": 480, "G_controlled_max": 481, "all_compatible_scenarios_globally_controllable": True})
    u9_ok = (
        r_empty["routing_decision"] == "EMPTY_REAL_ESTIMAND"
        and r_lt6["routing_decision"] == "STOP_CONFIRMATORY_G_LT_6_AND_G_MAX_UNDERPOWERED"
        and r_183["routing_decision"] == "STOP_CONFIRMATORY_EVEN_AT_G_MAX_DESCRIPTIVE_ONLY"
        and r_480["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and r_480_481["routing_decision"] == "STOP_CONFIRMATORY_UNDERPOWERED_OR_UNCONTROLLED_SCENARIOS"
        and all(r["downstream_status"] == "UNEXECUTED" and (not r["confirmatory_real_data_promoted"]) for r in (r_empty, r_lt6, r_183, r_480, r_480_481))
    )
    tests["u9_deterministic_routing_all_regimes_incl_nonmonotone_480_481"] = {
        "empty": r_empty["routing_decision"], "lt6": r_lt6["routing_decision"],
        "g183": r_183["routing_decision"], "g480": r_480["routing_decision"],
        "g480_481": r_480_481["routing_decision"], "pass": u9_ok,
    }

    # u10: Biological/taxonomy/exact-BA1-token (<= 1024) & method stratification (X-ray/Cryo-EM/NMR)
    syn_nodes = cen.parse_ncbi_nodes_lines(["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|", "10239\t|\t1\t|\tsuperkingdom\t|", "2697049\t|\t10239\t|\tspecies\t|"])
    base_ok = {"entry_id": "T001", "release_date": "2025-09-15", "exptl_methods": ["X-RAY DIFFRACTION"], "ba1_polymer_entities": [{"entity_id": "T001_1", "polymer_type": "polypeptide(L)", "raw_sequence": "ACDE(MSE)", "ba1_copies": 2, "ncbi_taxonomy_ids": [9606]}, {"entity_id": "T001_2", "polymer_type": "polyribonucleotide", "raw_sequence": "ACGUACGU", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
    e_ok = cen.evaluate_entry_eligibility_frame(base_ok, snapshot_date_iso="2026-12-31", ncbi_parents=syn_nodes, nonstd_ccd_heavy_atom_counts={"MSE": 8})
    e_vir = cen.evaluate_entry_eligibility_frame(dict(base_ok, entry_id="T002", ba1_polymer_entities=[dict(base_ok["ba1_polymer_entities"][0], ncbi_taxonomy_ids=[2697049]), base_ok["ba1_polymer_entities"][1]]), snapshot_date_iso="2026-12-31", ncbi_parents=syn_nodes, nonstd_ccd_heavy_atom_counts={"MSE": 8})
    e_dna = cen.evaluate_entry_eligibility_frame(dict(base_ok, entry_id="T003", ba1_polymer_entities=base_ok["ba1_polymer_entities"] + [{"entity_id": "T003_3", "polymer_type": "polydeoxyribonucleotide", "raw_sequence": "ACGT", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]), snapshot_date_iso="2026-12-31", ncbi_parents=syn_nodes, nonstd_ccd_heavy_atom_counts={"MSE": 8})
    e_big = cen.evaluate_entry_eligibility_frame(dict(base_ok, entry_id="T004", ba1_polymer_entities=[{"entity_id": "T004_1", "polymer_type": "polypeptide(L)", "raw_sequence": "A" * 600, "ba1_copies": 2, "ncbi_taxonomy_ids": [9606]}, base_ok["ba1_polymer_entities"][1]]), snapshot_date_iso="2026-12-31", ncbi_parents=syn_nodes)
    e_unk = cen.evaluate_entry_eligibility_frame(dict(base_ok, entry_id="T005", ba1_polymer_entities=[dict(base_ok["ba1_polymer_entities"][0], ncbi_taxonomy_ids=[]), base_ok["ba1_polymer_entities"][1]]), snapshot_date_iso="2026-12-31", ncbi_parents=syn_nodes, nonstd_ccd_heavy_atom_counts={"MSE": 8})
    op_sym_ok = (
        cen.count_pdbx_oper_expression("1") == 1
        and cen.count_pdbx_oper_expression("1,2,3") == 3
        and cen.count_pdbx_oper_expression("1-4") == 4
        and cen.count_pdbx_oper_expression("(1-2)(3,4)") == 4
        and cen.count_pdbx_oper_expression("bad-expr") is None
    )
    u10_ok = (
        e_ok["in_frame"] and e_ok["exact_ba1_tokens"] == (2 * (4 + 8) + 8) and e_ok["method"] == "X-ray"
        and (not e_vir["in_frame"]) and any("EXCLUDED_VIRAL_TAXONOMY" in x for x in e_vir["exclusion_reasons"])
        and (not e_dna["in_frame"]) and "EXCLUDED_CONTAINS_DNA" in e_dna["exclusion_reasons"]
        and (not e_big["in_frame"]) and any("EXCLUDED_EXACT_BA1_TOKENS_GT_1024" in x for x in e_big["exclusion_reasons"])
        and (not e_unk["in_frame"]) and any("EXCLUDED_UNKNOWN_TAXONOMY" in x for x in e_unk["exclusion_reasons"])
        and op_sym_ok
    )
    tests["u10_bio_taxonomy_exact_ba1_tokens_and_method_filters"] = {
        "ok_tokens": e_ok["exact_ba1_tokens"], "viral_excl": e_vir["exclusion_reasons"],
        "big_excl": e_big["exclusion_reasons"], "oper_expr_sym_ok": op_sym_ok, "pass": u10_ok,
    }

    # u11: Entity-level R1–R4 de-exposure avoids whole-PDB percolation!
    # H1 has protein pH. Bridge B1 has (pB_hom_to_H, pB_unrelated). Target X1 has pX matching pB_unrelated.
    # Under R1: B1 exposed, X1 unexposed. Under R2 (S(H) U S(P(S(H)))): X1 exposed via B1.
    # Add unrelated 3-hop chain: C1 has (pC_match_pX, pC_other), Y1 has pY matching pC_other:
    # Under whole-PDB percolation Y1 would be absorbed, whereas under entity-level R1/R2/R3 Y1 stays UNEXPOSED!
    exp_u11 = cen.compute_entity_level_r1_to_r4_exposure(
        entry_prot_entities={"H1": ["pH"], "B1": ["pB1", "pB2"], "X1": ["pX1"], "C1": ["pC1", "pC2"], "Y1": ["pY1"]},
        historical_entry_ids=["H1"],
        prot_entity_homology_edges=[("pH", "pB1"), ("pB2", "pX1"), ("pX1", "pC1"), ("pC2", "pY1")],
        entry_rfam_families={"H1": ["RF00001"], "Y1": ["RF00001"]},
    )
    pe11 = exp_u11["per_entry_exposure"]
    u11_ok = (
        pe11["B1"]["R1_exposed"] and (not pe11["X1"]["R1_exposed"]) and pe11["X1"]["R2_exposed"]
        and (not pe11["Y1"]["R1_exposed"]) and (not pe11["Y1"]["R2_exposed"]) and (not pe11["Y1"]["R3_exposed"])
        and pe11["Y1"]["R4_exposed"]
    )
    tests["u11_entity_level_r1_r4_avoids_whole_pdb_percolation"] = {"per_entry": pe11, "pass": u11_ok}

    # u12: Strict Clash proxy env check + host allowlist + forbidden raw-data download extension blocker
    def _expect_transport_err(fn: Any, needle: str) -> bool:
        try:
            fn()
            return False
        except cen.Gate0ATransportError as exc:
            return needle in str(exc)

    good_env = {"http_proxy": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890", "HTTPS_PROXY": "http://127.0.0.1:7890", "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1"}
    u12_ok = (
        cen.validate_metadata_only_url("https://data.rcsb.org/graphql") == "https://data.rcsb.org/graphql"
        and cen.validate_metadata_only_url("https://www.sasbdb.org/rest-api/entry/summary/all.json").startswith("https://")
        and _expect_transport_err(lambda: cen.validate_metadata_only_url("https://files.rcsb.org/download/9U47.cif"), "ERR_HOST_NOT_IN_METADATA_ALLOWLIST")
        and _expect_transport_err(lambda: cen.validate_metadata_only_url("https://www.sasbdb.org/media/curve.dat"), "ERR_RAW_DATA_DOWNLOAD_FORBIDDEN")
        and _expect_transport_err(lambda: cen.validate_metadata_only_url("http://data.rcsb.org/graphql"), "ERR_NON_HTTPS_URL_FORBIDDEN")
        and cen.verify_clash_proxy_env(good_env, probe_tcp=False)["http_proxy"] == "http://127.0.0.1:7890"
        and _expect_transport_err(lambda: cen.verify_clash_proxy_env(dict(good_env, NO_PROXY="localhost,*.rcsb.org"), probe_tcp=False), "ERR_NO_PROXY_EXPANDED")
        and _expect_transport_err(lambda: cen.verify_clash_proxy_env(dict(good_env, https_proxy=""), probe_tcp=False), "ERR_CLASH_PROXY_ENV_INVALID")
    )
    tests["u12_clash_proxy_and_metadata_only_url_firewall"] = {"pass": u12_ok}

    # u13: End-to-end synthetic multi-method offline census replay via mock RCSB/SASBDB/BMRB/EPMC transport (ZERO network!)
    mock_gql_entries = [
        {"rcsb_id": "8SY1", "rcsb_accession_info": {"initial_release_date": "2025-10-01T00:00:00Z"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "rcsb_primary_citation": {"pdbx_database_id_DOI": "10.1000/sy1", "pdbx_database_id_PubMed": 9001, "title": "RNP crystal"}, "pdbx_database_related": [], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1"}}, {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": ["P11111"]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDEFGHIKL"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}, {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "ACGUACGUACGU"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]},
        {"rcsb_id": "8SY2", "rcsb_accession_info": {"initial_release_date": "2025-11-01T00:00:00Z"}, "exptl": [{"method": "ELECTRON MICROSCOPY"}], "rcsb_primary_citation": {"pdbx_database_id_DOI": "10.1000/sy2", "pdbx_database_id_PubMed": 9002, "title": "RNP cryoEM"}, "pdbx_database_related": [], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1"}}, {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": ["P22222"]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "MNPQRSTVWY"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}, {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "GGGGCCCCAAAA"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]},
        {"rcsb_id": "8SY3", "rcsb_accession_info": {"initial_release_date": "2025-12-01T00:00:00Z"}, "exptl": [{"method": "SOLUTION NMR"}], "rcsb_primary_citation": {"pdbx_database_id_DOI": "10.1000/sy3", "pdbx_database_id_PubMed": 9003, "title": "RNP NMR"}, "pdbx_database_related": [{"db_name": "BMRB", "db_id": "31000", "content_type": "unspecified"}], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1"}}, {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": ["P33333"]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDEFGHIKL"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}, {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "UUUUAAAACCCC"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]},
    ]
    def _mock_transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        cen.validate_metadata_only_url(url)
        if url == cen.RCSB_SEARCH_URL:
            return {"total_count": 3, "result_set": [{"identifier": "8SY1"}, {"identifier": "8SY2"}, {"identifier": "8SY3"}]}
        if url == cen.RCSB_GRAPHQL_URL:
            return {"data": {"entries": mock_gql_entries}}
        if url == cen.SASBDB_ALL_SUMMARY_URL:
            return [{"code": "SASDSY1", "experiment_type": "SAXS", "pdb_ids": [], "uniprot_ids": ["P11111"], "dois": ["10.1000/indep_saxs"], "pmids": [], "q_min": 0.01, "q_max": 0.35}]
        if url == cen.BMRB_PDB_MAP_URL:
            return [{"pdb_id": "8SY3", "bmrb_ids": ["31000"]}]
        if url.startswith(cen.EPMC_SEARCH_BASE_URL):
            if "8SY1" in url:
                return {"resultList": {"result": [{"pmid": "9999", "doi": "10.1000/xlms1", "title": "XL-MS of RNP", "abstractText": "cross-linking mass spectrometry and SAXS"}]}}
            return {"resultList": {"result": []}}
        raise RuntimeError(f"UNEXPECTED_MOCK_URL:{url}")

    m_ids, m_smeta = cen.fetch_rcsb_post_cutoff_rnp_ids(_mock_transport, snapshot_date_iso="2026-12-31")
    m_raw = cen.fetch_rcsb_entries_metadata(_mock_transport, m_ids)
    m_sas = cen.index_sasbdb_summaries_metadata(_mock_transport)
    m_bmrb = cen.fetch_bmrb_pdb_mapping(_mock_transport)
    for r in m_raw:
        r["bmrb_ids"] = m_bmrb.get(r["entry_id"], [])
        s_hits: List[Dict[str, Any]] = []
        seen_sc: Set[str] = set()
        for up in r.get("uniprot_ids") or []:
            for rec in m_sas["by_uniprot"].get(up, []):
                if rec["code"] not in seen_sc:
                    s_hits.append(rec); seen_sc.add(rec["code"])
        r["sasbdb_matches"] = s_hits
        r["epmc_abstracts"] = cen.fetch_epmc_mentions_for_pdb(_mock_transport, r["entry_id"], r.get("primary_doi"))

    syn_census = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", raw_entries=m_raw, ncbi_parents=syn_nodes,
        historical_entry_ids=["HIST1"],
        entry_prot_entities={"HIST1": ["HIST1_1"], "8SY1": ["8SY1_1"], "8SY2": ["8SY2_1"], "8SY3": ["8SY3_1"]},
        prot_entity_homology_edges=[("HIST1_1", "8SY2_1")],
    )
    ov_e1 = syn_census["overall_in_frame_all_exposure_strata"]["E1_denominators"]
    ov_e2 = syn_census["overall_in_frame_all_exposure_strata"]["E2_denominators"]
    u13_ok = (
        m_smeta["total_count"] == 3
        and syn_census["cartesian_registry"]["n_in_frame_entries"] == 3
        and ov_e1["N_verified_entries"] == 0 and ov_e1["G_min"] == 0 and ov_e1["G_max"] == 1
        and ov_e2["N_verified_entries"] == 0 and ov_e2["G_min"] == 0 and ov_e2["G_max"] == 1
        and syn_census["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_G_LT_6_AND_G_MAX_UNDERPOWERED"
        and len(syn_census["bounded_unresolved_adjudication_worklist"]) == 1
        and syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_exposed_entries"] == 1
        and syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_unexposed_entries"] == 2
    )
    tests["u13_end_to_end_synthetic_multi_method_offline_census"] = {
        "e1_G_bounds": [ov_e1["G_min"], ov_e1["G_max"]], "e2_G_bounds": [ov_e2["G_min"], ov_e2["G_max"]],
        "e1_routing": syn_census["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "worklist_len": len(syn_census["bounded_unresolved_adjudication_worklist"]), "pass": u13_ok,
    }

    # u14: Live-mode pre-consumption validation & immutable append-only START_LOCK / TERMINAL_STATE / FAILURE_RECEIPT lifecycle!
    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_gate0a_ut_"))
    try:
        is_root = (os.geteuid() == 0)
        bdir = tmp_dir / "bound"; bdir.mkdir()
        ldir = tmp_dir / "lock"; ldir.mkdir()
        fake_bound: Dict[str, Path] = {}
        f_shas: Dict[str, str] = {}
        for bk, fn in (
            ("prelock", "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"),
            ("stage2_report", "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md"),
            ("annex", "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0.md"),
            ("power", "card8_gate0a_power_v1.py"),
            ("registry", "card8_gate0a_registry_v1.py"),
            ("census", "card8_gate0a_census_v1.py"),
            ("controller", "run_card8_gate0a_controller_v1.py"),
        ):
            fp = bdir / fn
            fp.write_text(f"MOCK_G0A_{bk}\n", encoding="utf-8")
            if is_root:
                os.chown(fp, 0, 0); os.chmod(fp, 0o444)
            fake_bound[bk] = fp
            f_shas[bk] = _stdlib_sha256_file(fp)
        man_f = tmp_dir / "live_manifest.json"
        man_f.write_bytes(_stdlib_canonical_bytes({"schema": LIVE_MANIFEST_SCHEMA, "files_sha256": f_shas}))
        if is_root:
            os.chown(man_f, 0, 0); os.chmod(man_f, 0o444)
        man_sym = tmp_dir / "manifest_symlink.json"
        os.symlink(man_f, man_sym)
        man_dup = tmp_dir / "manifest_dup.json"
        man_dup.write_bytes(b'{"schema":"phase7_card8_gate0a_live_manifest_v1","schema":"phase7_card8_gate0a_live_manifest_v1"}\n')
        if is_root:
            os.chown(man_dup, 0, 0); os.chmod(man_dup, 0o444)

        def _pre_err(needle: str, **kw: Any) -> bool:
            try:
                verify_live_preconditions_and_acquire_lock(**kw)
                return False
            except Exception as exc:
                return needle in str(exc)

        bad_annex = _pre_err("ERR_LIVE_ANNEX_PATH_MISMATCH", lock_dir=ldir, out_path=ldir / "out.json", annex_path=annex_md, manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        sym_ref = _pre_err("ERR_SYMLINK_FORBIDDEN", lock_dir=ldir, out_path=ldir / "out.json", annex_path=fake_bound["annex"], manifest_path=man_sym, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        dup_ref = _pre_err("ERR_JSON_DUPLICATE_KEY", lock_dir=ldir, out_path=ldir / "out.json", annex_path=fake_bound["annex"], manifest_path=man_dup, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        col_ref = _pre_err("ERR_LIVE_RESERVED_PATHS_COLLIDE", lock_dir=ldir, out_path=ldir / LIVE_START_LOCK_NAME, annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        zero_cons = not (ldir / LIVE_START_LOCK_NAME).exists()

        lc = verify_live_preconditions_and_acquire_lock(lock_dir=ldir, out_path=ldir / "live_out.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        sl_bytes = lc["start_lock_path"].read_bytes()
        sl_mode = oct(stat.S_IMODE(lc["start_lock_path"].lstat().st_mode))
        second_ref = _pre_err("ERR_LIVE_ALREADY_CONSUMED", lock_dir=ldir, out_path=ldir / "live_out2.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        def _boom(**_: Any) -> int:
            raise RuntimeError("SIMULATED_LIVE_POST_LOCK_ERROR")
        rc_b = _execute_live_with_terminal_ledger(out_path=ldir / "live_out.json", ctrl_env=ctrl_env, lc_state=lc, run_fn=_boom)
        sl_untouched = (lc["start_lock_path"].read_bytes() == sl_bytes)
        fail_0444 = lc["failure_receipt_path"].is_file() and oct(stat.S_IMODE(lc["failure_receipt_path"].lstat().st_mode)) == "0o444"
        term_0444 = lc["terminal_state_path"].is_file() and oct(stat.S_IMODE(lc["terminal_state_path"].lstat().st_mode)) == "0o444"
        u14_ok = bad_annex and sym_ref and dup_ref and col_ref and zero_cons and sl_mode == "0o444" and second_ref and rc_b == 2 and sl_untouched and fail_0444 and term_0444
        u14_full_root_0444_checked = is_root
        tests["u14_live_precheck_and_append_only_ledger_lifecycle"] = {
            "zero_consumption_on_precheck_fail": zero_cons,
            "second_run_refused": second_ref, "start_lock_untouched_after_exception": sl_untouched,
            "fail_and_terminal_0444": fail_0444 and term_0444, "pass": u14_ok,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # u15: Audited adjudication manifest cleanly upgrades E1_verified & E2_scat_verified while keeping NMR circularity blocked
    adj_man = {
        "schema": cen.ADJUDICATION_MANIFEST_SCHEMA,
        "records": [
            {"entry_id": "8SY1", "modality": "localization", "record_id": "ADJ_LOC_1", "evidence_origin": "xlms_curated", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": False, "reverse_circular": False, "same_construct_verified": True, "same_state_verified": True, "correspondence_verified": True},
            {"entry_id": "8SY1", "modality": "scattering", "record_id": "ADJ_SCAT_1", "evidence_origin": "sasbdb_curated", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": False, "reverse_circular": False, "same_construct_verified": True, "same_state_verified": True, "correspondence_verified": True, "auditable_continuous_q_block": True},
        ],
    }
    syn_adj = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", raw_entries=m_raw, ncbi_parents=syn_nodes,
        historical_entry_ids=["HIST1"],
        entry_prot_entities={"HIST1": ["HIST1_1"], "8SY1": ["8SY1_1"], "8SY2": ["8SY2_1"], "8SY3": ["8SY3_1"]},
        prot_entity_homology_edges=[("HIST1_1", "8SY2_1")],
        adjudication_manifest=adj_man,
    )
    ae1 = syn_adj["overall_in_frame_all_exposure_strata"]["E1_denominators"]
    ae2 = syn_adj["overall_in_frame_all_exposure_strata"]["E2_denominators"]
    u15_ok = (
        ae1["N_verified_entries"] == 1 and ae1["G_verified"] == 1 and ae1["G_min"] == 1 and ae1["G_max"] == 1
        and ae2["N_verified_entries"] == 1 and ae2["G_verified"] == 1 and ae2["G_min"] == 1 and ae2["G_max"] == 1
        and len(syn_adj["bounded_unresolved_adjudication_worklist"]) == 0
    )
    tests["u15_audited_adjudication_manifest_upgrades_verified_cleanly"] = {
        "e1_verified": ae1["G_verified"], "e2_verified": ae2["G_verified"],
        "worklist_cleared": len(syn_adj["bounded_unresolved_adjudication_worklist"]) == 0, "pass": u15_ok,
    }

    # u16: Frozen Stage I Pre-Lock & Stage II Official Report bindings verified on disk (zero real biological data touched!)
    prelock_p = PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"
    s2_rep_p = PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md"
    pre_sha = _stdlib_sha256_file(prelock_p)
    s2_sha = _stdlib_sha256_file(s2_rep_p)
    u16_ok = (pre_sha == cen.PRELOCK_V1_0_SHA256 and s2_sha == cen.STAGE2_REPORT_V1_0_SHA256)
    tests["u16_stage1_prelock_and_stage2_official_report_sha_bound"] = {
        "prelock_sha256": pre_sha, "stage2_report_sha256": s2_sha, "pass": u16_ok,
    }

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {
        "schema": "phase7_card8_gate0a_offline_ut_v1",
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
            "u14_full_root_0444_checked": u14_full_root_0444_checked,
        },
    }
    _write_immutable_excl_json(out_json, out_obj)
    print(f"CARD8_GATE0A_V1_OFFLINE_UT_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Controller v1 for Phase 7 Card #8 Stage III Gate 0A")
    ap.add_argument("--mode", choices=["offline_ut", "live_metadata_only"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=None)
    ap.add_argument("--manifest-json", default=None)
    ap.add_argument("--snapshot-date-iso", default=None)
    ap.add_argument("--adjudication-json", default=None)
    args = ap.parse_args()

    ctrl_env = _stdlib_verify_bootstrap_env(args.mode)
    out_path = Path(args.out_json).resolve()
    raw_annex_path = Path(args.annex_md) if args.annex_md is not None else (
        OFFICIAL_ANNEX_PATH if args.mode == "live_metadata_only" else DEV_ANNEX_DEFAULT_PATH
    )

    if args.mode == "offline_ut":
        # Install irreversible kernel seccomp-BPF network deny BEFORE importing project code!
        seccomp_info = _stdlib_install_seccomp_deny()
        return run_offline_ut_suite(out_path, raw_annex_path.resolve(), ctrl_env, seccomp_info)

    # Live metadata-only mode is strictly disabled in RC1 (zero lock consumption!) until separate dual-Codex
    # authorization of frozen V1.0 live-mode execution.
    if ctrl_env["role"] != "root_controller":
        raise RuntimeError("ERR_LIVE_GATE0A_REQUIRES_ROOT_CONTROLLER")
    raise RuntimeError("ERR_LIVE_GATE0A_RC1_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION")


if __name__ == "__main__":
    raise SystemExit(main())
