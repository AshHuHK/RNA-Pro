#!/usr/bin/env python3
"""
Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Addendum External Launcher (`launch_card6_addendum_v7.py`)
(Closes 100% of Codex #1 `§321.4` & `§325.4 #1–#3`):
  1. Stdlib-only preflight SHA verification of `eval_v7`, `worker_v3`, and `Protocol v2` BEFORE importing
     `eval_v7` or installing kernel `seccomp-BPF` (any import/seccomp/preflight failure emits an immutable
     `0444` failure external ledger via `O_CREAT | O_EXCL` — NEVER overwrites an existing external ledger!);
  2. ZERO filesystem stat/exists/resolve on `refs_v4_dir` during preflight or ANY failure path (`§325.4 #2`);
  3. Strict post-run acceptance audit before marking `COMPLETED_ONCE_FROZEN` (`§325.4 #1`):
     `rc == 0` alone is NEVER sufficient — MUST verify frozen lock (`0444`, `COMPLETED_ONCE`, matching
     `batch_id`, `addendum_script_sha256`, 64-hex `report_sha256`), frozen `out_dir` (`0555`), and frozen
     report (`0444`, exact SHA == `lock["report_sha256"]`, matching `batch_id`, valid reconciliation &
     side-by-side summary)! Missing ANY item marks `HALTED_FAILED_NO_AUTO_RETRY` and exits `rc = 1`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from typing import Any, Dict, Optional

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

PINNED_EVAL_V7 = BASE / "eval_phase5_card6_c6_1_addendum_v7.py"
PINNED_EVAL_V7_SHA256 = "2079f3117ffc22dd14c6a653a9c9ce572bdb78c52c3ebaa3fe46f0d4af976c7b"
PINNED_WORKER_V3 = BASE / "dockq_card6_full_iface_worker_v3.py"
PINNED_WORKER_V3_SHA256 = "13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2"
PINNED_PROTOCOL_V2 = BASE / "PHASE5_CARD6_OPTION_B_ADDENDUM_PROTOCOL_V2.md"
PINNED_PROTOCOL_V2_SHA256 = "3da08c39ce08b3f4e7ce73264da5b5ef85c1d0ecb922242d8f435687b7b71f70"

DEFAULT_BATCH_ID = "PHASE5_CARD6_C6_1_POST_HOC_ADDENDUM_V7_20261231"
REPORT_FILENAME = "card6_gate3c_c6_1_post_hoc_addendum_v7_root.json"

FIXED_OUT_DIR = BASE / "live_gate3c_c6_1_addendum_v7_out"
FIXED_LOCK_PATH = BASE / "card6_gate3c_c6_1_global_addendum_v7_ledger.json"
FIXED_EXT_LEDGER = BASE / "live_gate3c_c6_1_addendum_v7_external_ledger.json"
FIXED_BLIND_DIR = BASE / "live_gate3b_c6_1_blind_v4_out"
FIXED_BLIND_AUDIT = BASE / "live_gate3b_blind_audit_v3_out" / "card6_gate3b_blind_lock_audit_v2_nobody.json"
FIXED_REFS_V4_DIR_STR = str(BASE / "live_gate3c_c6_1_refs_v4_root")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_exclusive_frozen_json(path: Path, payload: Dict[str, Any], *, freeze_root_owner: bool) -> None:
    """Atomically creates `path` via `O_CREAT | O_EXCL` (NEVER overwrites an existing ledger!) and freezes 0444."""
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        raise
    if freeze_root_owner and os.getuid() == 0:
        os.chown(path, 0, 0)
    os.chmod(path, 0o444)


def _check_non_symlink_mode_owner(
    p: Path,
    *,
    expect_dir: bool,
    exp_mode: int,
    require_root_owner: bool,
    label: str,
) -> None:
    st = os.lstat(str(p))
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:{label}_IS_SYMLINK")
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:{label}_NOT_DIR")
    if (not expect_dir) and not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:{label}_NOT_FILE")
    if (st.st_mode & 0o777) != exp_mode:
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:{label}_MODE_{oct(st.st_mode & 0o777)}!=_{oct(exp_mode)}")
    if require_root_owner and (st.st_uid != 0 or st.st_gid != 0):
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:{label}_OWNER_{st.st_uid}:{st.st_gid}!=0:0")


def verify_post_run_acceptance(
    *,
    lock_path: Path,
    out_dir: Path,
    expected_batch_id: str,
    expected_eval_sha: str,
    require_root_owner: bool,
) -> Dict[str, Any]:
    """Verifies lock, report, SHAs, permissions, ownership, batch binding, reconciliation & side-by-side (`§325.4 #1`)."""
    if not lock_path.exists():
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:LOCK_MISSING")
    _check_non_symlink_mode_owner(
        lock_path, expect_dir=False, exp_mode=0o444, require_root_owner=require_root_owner, label="LOCK",
    )
    lock_sha = sha256_file(lock_path)
    lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock_obj.get("state") != "COMPLETED_ONCE":
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:LOCK_STATE_{lock_obj.get('state')!r}")
    if lock_obj.get("batch_id") != expected_batch_id:
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:LOCK_BATCH_MISMATCH")
    if lock_obj.get("addendum_script_sha256") != expected_eval_sha:
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:LOCK_EVAL_SHA_MISMATCH")
    exp_rep_sha = lock_obj.get("report_sha256")
    if not isinstance(exp_rep_sha, str) or len(exp_rep_sha) != 64:
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:LOCK_REPORT_SHA_INVALID")

    _check_non_symlink_mode_owner(
        out_dir, expect_dir=True, exp_mode=0o555, require_root_owner=require_root_owner, label="OUT_DIR",
    )
    rep_p = out_dir / REPORT_FILENAME
    if not rep_p.exists():
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:REPORT_MISSING")
    _check_non_symlink_mode_owner(
        rep_p, expect_dir=False, exp_mode=0o444, require_root_owner=require_root_owner, label="REPORT",
    )
    got_rep_sha = sha256_file(rep_p)
    if got_rep_sha != exp_rep_sha:
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:REPORT_SHA_MISMATCH:{got_rep_sha}!={exp_rep_sha}")

    rep_obj = json.loads(rep_p.read_text(encoding="utf-8"))
    if rep_obj.get("batch_id") != expected_batch_id:
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:REPORT_BATCH_MISMATCH")
    if rep_obj.get("evaluation_state") != "POST_HOC_ADDENDUM_COMPLETED_ONCE":
        raise RuntimeError(f"POST_RUN_ACCEPTANCE_FAILED:REPORT_EVAL_STATE_{rep_obj.get('evaluation_state')!r}")
    recon = rep_obj.get("reconciliation_against_eval_v4")
    if not isinstance(recon, dict) or not str(recon.get("reconciliation_status", "")).startswith("PR_AND_ENDPOINTS_ZERO_DRIFT_"):
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:REPORT_RECON_INVALID")
    sbs = rep_obj.get("side_by_side_vs_eval_v4")
    if not isinstance(sbs, dict) or "eval_v4_primary_preserved" not in sbs or "addendum_v7_post_hoc" not in sbs:
        raise RuntimeError("POST_RUN_ACCEPTANCE_FAILED:REPORT_SBS_MISSING")
    return {
        "acceptance_verified": True,
        "lock_sha256": lock_sha,
        "report_sha256": got_rep_sha,
        "reconciliation_status": recon["reconciliation_status"],
        "n_pp_diagnostic_key_diffs": recon.get("n_pp_diagnostic_key_diffs"),
    }


def _load_eval_v7_after_sha(eval_script: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_card6_addendum_v7_verified", str(eval_script))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_IMPORT_EVAL_V7_SPEC_NONE")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_launcher_once(
    *,
    eval_script: Path,
    expected_eval_sha: str,
    worker_script: Path,
    expected_worker_sha: str,
    protocol_md: Path,
    expected_protocol_sha: str,
    blind_dir: Path,
    blind_audit_json: Path,
    refs_v4_dir_str: str,
    out_dir: Path,
    lock_path: Path,
    ext_ledger_path: Path,
    batch_id: str = DEFAULT_BATCH_ID,
    child_cmd_override: Optional[list] = None,
    freeze_root_owner: bool = True,
) -> int:
    """
    Executes single-shot addendum with stdlib-first SHA verification, kernel seccomp-BPF network
    isolation, ZERO `refs_v4_dir` filesystem access before verified completion, strict post-run
    acceptance gating, and guaranteed exclusive `O_CREAT | O_EXCL` frozen `0444` external ledger!
    """
    # Refuse immediately if external ledger already exists (NEVER overwrite!)
    try:
        os.lstat(str(ext_ledger_path))
        raise RuntimeError(f"ERR_EXTERNAL_LEDGER_ALREADY_EXISTS:{ext_ledger_path}")
    except FileNotFoundError:
        pass

    start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()
    rc = 1
    err_str: Optional[str] = None
    phase = "PREFLIGHT_STDLIB"
    seccomp_installed = False
    acceptance: Optional[Dict[str, Any]] = None
    refs_post_mode: Optional[str] = None
    child_ran = False

    try:
        # 1. Pure stdlib preflight BEFORE importing `eval_v7` or touching `refs_v4_dir` (§325.4 #2)!
        if not isinstance(refs_v4_dir_str, str) or not refs_v4_dir_str:
            raise RuntimeError("ERR_PREFLIGHT_INVALID_REFS_PATH_STR")
        for lbl, p, exp in [
            ("eval_v7", eval_script, expected_eval_sha),
            ("worker_v3", worker_script, expected_worker_sha),
            ("protocol_v2", protocol_md, expected_protocol_sha),
        ]:
            try:
                st = os.lstat(str(p))
            except FileNotFoundError:
                raise RuntimeError(f"ERR_PREFLIGHT_MISSING_{lbl}")
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"ERR_PREFLIGHT_SYMLINK_OR_NONFILE_{lbl}")
            got = sha256_file(p)
            if got != exp:
                raise RuntimeError(f"ERR_PREFLIGHT_SHA_MISMATCH_{lbl}:{got}!={exp}")

        # Check existing lock & out_dir BEFORE touching anything else (ZERO refs_v4_dir syscalls!)
        try:
            os.lstat(str(lock_path))
            raise RuntimeError(f"ERR_PREFLIGHT_GLOBAL_LOCK_ALREADY_EXISTS:{lock_path}")
        except FileNotFoundError:
            pass
        try:
            os.lstat(str(out_dir))
            raise RuntimeError(f"ERR_PREFLIGHT_OUT_DIR_ALREADY_EXISTS:{out_dir}")
        except FileNotFoundError:
            pass

        # 2. Import verified `eval_v7` & install kernel seccomp-BPF INSIDE try/finally!
        phase = "IMPORT_AND_SECCOMP"
        add_v7 = _load_eval_v7_after_sha(eval_script)
        add_v7.install_kernel_seccomp_no_network()
        seccomp_installed = True

        # 3. Create empty output directory & launch child strictly ONCE
        phase = "SUBPROCESS_EXEC"
        out_dir.mkdir(mode=0o755, exist_ok=False)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["PYTHONHASHSEED"] = "0"

        cmd = child_cmd_override if child_cmd_override is not None else [
            PROTENIX_PY, "-I", "-B", str(eval_script),
            "--mode", "run_addendum_v7_locked_once",
            "--confirm_post_hoc_addendum_authorized",
            "--blind_dir", str(blind_dir),
            "--blind_audit_json", str(blind_audit_json),
            "--refs_v4_dir", refs_v4_dir_str,
            "--protocol_md", str(protocol_md),
            "--protocol_sha256", str(expected_protocol_sha),
            "--batch_id", str(batch_id),
            "--out_dir", str(out_dir),
        ]
        child_ran = True
        proc = subprocess.run(cmd, env=env)
        child_rc = int(proc.returncode)
        if child_rc != 0:
            rc = child_rc
            err_str = f"CHILD_EXITED_RC_{child_rc}"
        else:
            # 4. Strict post-run acceptance gate: rc==0 alone NEVER suffices (§325.4 #1)!
            phase = "POST_RUN_ACCEPTANCE"
            acceptance = verify_post_run_acceptance(
                lock_path=lock_path,
                out_dir=out_dir,
                expected_batch_id=batch_id,
                expected_eval_sha=expected_eval_sha,
                require_root_owner=freeze_root_owner,
            )
            # Only AFTER verified lock+report completion inspect refs_v4_dir mode!
            try:
                rst = os.lstat(refs_v4_dir_str)
                refs_post_mode = oct(rst.st_mode & 0o777)
            except FileNotFoundError:
                refs_post_mode = None
            rc = 0
    except Exception as exc:
        rc = 1
        err_str = repr(exc)
    finally:
        wall_s = round(time.perf_counter() - t0, 6)
        end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rep_p = out_dir / REPORT_FILENAME
        # On failure, NEVER touch `refs_v4_dir_str`!
        lock_exists = lock_path.is_file()
        lock_state_obs = None
        if lock_exists:
            try:
                lock_state_obs = json.loads(lock_path.read_text(encoding="utf-8")).get("state")
            except Exception:
                lock_state_obs = "UNPARSEABLE"
        rep_exists = rep_p.is_file()
        accepted_ok = bool(rc == 0 and acceptance is not None and acceptance.get("acceptance_verified") is True)
        ledger: Dict[str, Any] = {
            "schema": "phase5_card6_gate3c_c6_1_addendum_v7_external_ledger",
            "post_hoc_status": "POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING",
            "batch_id": batch_id,
            "seccomp_kernel_network_blocked": seccomp_installed,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "external_wall_s": wall_s,
            "phase_reached": phase,
            "child_ran": child_ran,
            "returncode": rc,
            "error": err_str,
            "status": "COMPLETED_ONCE_FROZEN" if accepted_ok else "HALTED_FAILED_NO_AUTO_RETRY",
            "launcher_sha256": sha256_file(Path(__file__).resolve()),
            "eval_v7_sha256": expected_eval_sha,
            "worker_v3_sha256": expected_worker_sha,
            "protocol_v2_sha256": expected_protocol_sha,
            "global_lock_exists": lock_exists,
            "global_lock_state": lock_state_obs,
            "global_lock_sha256": (sha256_file(lock_path) if lock_exists else None),
            "output_report_exists": rep_exists,
            "output_report_sha256": (sha256_file(rep_p) if rep_exists else None),
            "post_run_acceptance": acceptance,
            "refs_v4_dir_mode_post_acceptance_only": refs_post_mode,
        }
        _write_exclusive_frozen_json(ext_ledger_path, ledger, freeze_root_owner=freeze_root_owner)
        print(json.dumps(ledger, indent=2, sort_keys=True), flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm_launch_card6_addendum_v7_once", action="store_true")
    args = ap.parse_args()
    if not args.confirm_launch_card6_addendum_v7_once:
        raise RuntimeError("ERR_LAUNCHER_REQUIRES_CONFIRM_FLAG")
    if os.getuid() != 0:
        raise RuntimeError("ERR_LAUNCHER_PRODUCTION_MUST_RUN_AS_ROOT")
    rc = run_launcher_once(
        eval_script=PINNED_EVAL_V7,
        expected_eval_sha=PINNED_EVAL_V7_SHA256,
        worker_script=PINNED_WORKER_V3,
        expected_worker_sha=PINNED_WORKER_V3_SHA256,
        protocol_md=PINNED_PROTOCOL_V2,
        expected_protocol_sha=PINNED_PROTOCOL_V2_SHA256,
        blind_dir=FIXED_BLIND_DIR,
        blind_audit_json=FIXED_BLIND_AUDIT,
        refs_v4_dir_str=FIXED_REFS_V4_DIR_STR,
        out_dir=FIXED_OUT_DIR,
        lock_path=FIXED_LOCK_PATH,
        ext_ledger_path=FIXED_EXT_LEDGER,
        batch_id=DEFAULT_BATCH_ID,
        freeze_root_owner=True,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
