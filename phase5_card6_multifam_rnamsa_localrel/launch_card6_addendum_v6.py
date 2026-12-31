#!/usr/bin/env python3
"""
Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Addendum External Launcher (`launch_card6_addendum_v6.py`)
(Closes Codex #1 `§321.4 #1, #3, #4`: installs kernel `seccomp-BPF` network block before execution,
verifies exact SHAs of `eval_v6`, `worker_v3`, and `Protocol v2`, creates empty output directory,
runs `eval_v6` strictly ONCE with ZERO auto-retry, and writes & freezes immutable external ledger
`0444` on BOTH success AND failure — including pre-lock preflight errors!)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, Optional

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

PINNED_EVAL_V6 = BASE / "eval_phase5_card6_c6_1_addendum_v6.py"
PINNED_EVAL_V6_SHA256 = "d4f2427a3b20247648b048a9b2f20b9ca17cbad6c88db72606d620129bbcc0c8"
PINNED_WORKER_V3 = BASE / "dockq_card6_full_iface_worker_v3.py"
PINNED_WORKER_V3_SHA256 = "13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2"
PINNED_PROTOCOL_V2 = BASE / "PHASE5_CARD6_OPTION_B_ADDENDUM_PROTOCOL_V2.md"
PINNED_PROTOCOL_V2_SHA256 = "3da08c39ce08b3f4e7ce73264da5b5ef85c1d0ecb922242d8f435687b7b71f70"

FIXED_OUT_DIR = BASE / "live_gate3c_c6_1_addendum_v6_out"
FIXED_LOCK_PATH = BASE / "card6_gate3c_c6_1_global_addendum_v6_ledger.json"
FIXED_EXT_LEDGER = BASE / "live_gate3c_c6_1_addendum_v6_external_ledger.json"
FIXED_BLIND_DIR = BASE / "live_gate3b_c6_1_blind_v4_out"
FIXED_BLIND_AUDIT = BASE / "live_gate3b_blind_audit_v3_out" / "card6_gate3b_blind_lock_audit_v2_nobody.json"
FIXED_REFS_V4_DIR = BASE / "live_gate3c_c6_1_refs_v4_root"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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
    refs_v4_dir: Path,
    out_dir: Path,
    lock_path: Path,
    ext_ledger_path: Path,
    child_cmd_override: Optional[list] = None,
    freeze_root_owner: bool = True,
) -> int:
    """
    Executes single-shot addendum with kernel seccomp-BPF network isolation and guarantees
    immutable external ledger emission (`0444`) on BOTH success AND preflight/runtime failure!
    """
    sys.path.insert(0, str(BASE))
    import eval_phase5_card6_c6_1_addendum_v6 as add_v6

    add_v6.install_kernel_seccomp_no_network()

    if ext_ledger_path.exists() or ext_ledger_path.is_symlink():
        raise RuntimeError(f"ERR_EXTERNAL_LEDGER_ALREADY_EXISTS:{ext_ledger_path}")

    start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()
    rc = 1
    err_str: Optional[str] = None
    phase = "PREFLIGHT"
    out_created = False

    try:
        for lbl, p, exp in [
            ("eval_v6", eval_script, expected_eval_sha),
            ("worker_v3", worker_script, expected_worker_sha),
            ("protocol_v2", protocol_md, expected_protocol_sha),
        ]:
            if p.is_symlink() or not p.is_file():
                raise RuntimeError(f"ERR_PREFLIGHT_MISSING_OR_SYMLINK_{lbl}")
            got = sha256_file(p)
            if got != exp:
                raise RuntimeError(f"ERR_PREFLIGHT_SHA_MISMATCH_{lbl}:{got}!={exp}")

        if lock_path.exists() or lock_path.is_symlink():
            raise RuntimeError(f"ERR_PREFLIGHT_GLOBAL_LOCK_ALREADY_EXISTS:{lock_path}")
        if out_dir.exists() or out_dir.is_symlink():
            raise RuntimeError(f"ERR_PREFLIGHT_OUT_DIR_ALREADY_EXISTS:{out_dir}")

        out_dir.mkdir(mode=0o755, exist_ok=False)
        out_created = True
        phase = "SUBPROCESS_EXEC"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["PYTHONHASHSEED"] = "0"

        cmd = child_cmd_override if child_cmd_override is not None else [
            PROTENIX_PY, "-I", "-B", str(eval_script),
            "--mode", "run_addendum_v6_locked_once",
            "--confirm_post_hoc_addendum_authorized",
            "--blind_dir", str(blind_dir),
            "--blind_audit_json", str(blind_audit_json),
            "--refs_v4_dir", str(refs_v4_dir),
            "--protocol_md", str(protocol_md),
            "--protocol_sha256", str(expected_protocol_sha),
            "--out_dir", str(out_dir),
        ]
        proc = subprocess.run(cmd, env=env)
        rc = int(proc.returncode)
        if rc != 0:
            err_str = f"CHILD_EXITED_RC_{rc}"
    except Exception as exc:
        rc = 1
        err_str = repr(exc)
    finally:
        wall_s = round(time.perf_counter() - t0, 6)
        end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rep_p = out_dir / "card6_gate3c_c6_1_post_hoc_addendum_v6_root.json"
        if rc != 0 and out_created and out_dir.is_dir() and not any(out_dir.iterdir()):
            pass  # keep empty failed out_dir untouched as forensic evidence
        ledger: Dict[str, Any] = {
            "schema": "phase5_card6_gate3c_c6_1_addendum_v6_external_ledger",
            "post_hoc_status": "POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING",
            "seccomp_kernel_network_blocked": True,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "external_wall_s": wall_s,
            "phase_reached": phase,
            "returncode": rc,
            "error": err_str,
            "status": "COMPLETED_ONCE_FROZEN" if rc == 0 else "HALTED_FAILED_NO_AUTO_RETRY",
            "launcher_sha256": sha256_file(Path(__file__).resolve()),
            "eval_v6_sha256": expected_eval_sha,
            "worker_v3_sha256": expected_worker_sha,
            "protocol_v2_sha256": expected_protocol_sha,
            "global_lock_exists": lock_path.is_file(),
            "global_lock_sha256": sha256_file(lock_path) if lock_path.is_file() else None,
            "output_report_exists": rep_p.is_file(),
            "output_report_sha256": sha256_file(rep_p) if rep_p.is_file() else None,
            "refs_v4_dir_mode": oct(refs_v4_dir.stat().st_mode & 0o777) if refs_v4_dir.exists() else None,
        }
        ext_ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if freeze_root_owner and os.getuid() == 0:
            os.chown(ext_ledger_path, 0, 0)
        os.chmod(ext_ledger_path, 0o444)
        print(json.dumps(ledger, indent=2, sort_keys=True), flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm_launch_card6_addendum_v6_once", action="store_true")
    args = ap.parse_args()
    if not args.confirm_launch_card6_addendum_v6_once:
        raise RuntimeError("ERR_LAUNCHER_REQUIRES_CONFIRM_FLAG")
    if os.getuid() != 0:
        raise RuntimeError("ERR_LAUNCHER_PRODUCTION_MUST_RUN_AS_ROOT")
    rc = run_launcher_once(
        eval_script=PINNED_EVAL_V6,
        expected_eval_sha=PINNED_EVAL_V6_SHA256,
        worker_script=PINNED_WORKER_V3,
        expected_worker_sha=PINNED_WORKER_V3_SHA256,
        protocol_md=PINNED_PROTOCOL_V2,
        expected_protocol_sha=PINNED_PROTOCOL_V2_SHA256,
        blind_dir=FIXED_BLIND_DIR,
        blind_audit_json=FIXED_BLIND_AUDIT,
        refs_v4_dir=FIXED_REFS_V4_DIR,
        out_dir=FIXED_OUT_DIR,
        lock_path=FIXED_LOCK_PATH,
        ext_ledger_path=FIXED_EXT_LEDGER,
        freeze_root_owner=True,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
