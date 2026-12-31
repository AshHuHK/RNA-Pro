#!/usr/bin/env python3
"""
Hardened Minimal Trusted Controller (root 0:0) for Phase 6 Card #7B Stage III Gate 1 v7 — SINGLE-SHOT LIVE RUN.
Closes 100% of Codex #1 §351.3 & §353.4:
  - Verifies 0444 0:0 frozen protocol (`fda23a4f...`) & v7 scripts (`16d2c465...`, `d1558224...`) before launch.
  - Pre-claims external ledger & run log via O_CREAT|O_EXCL before spawning worker (zero overwrite / zero auto-rerun).
  - Explicitly computes & passes consistent `snapshot_date_utc` to `--snapshot-date` and external ledger.
  - Spawns unprivileged worker `nobody (65534:65534, groups=[], close_fds=True, -I -B, single-thread env,
    CUDA_VISIBLE_DEVICES="", private 0700 work/HOME/TMPDIR/MPLCONFIGDIR, strict Clash 127.0.0.1:7890 proxy env)`.
  - ALWAYS finalizes run log (`0444 0:0`), external ledger (`0444 0:0`), temp cleanup, and output dir (`0555 65534:65534`)
    even on `subprocess.TimeoutExpired` (preserving partial stdout/stderr & returning rc=124) or any unexpected exception!
  - Returns NON-ZERO (`rc = 2`) if ANY post-run consistency check fails (NEVER returns 0 on verification failure!).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

CARD7_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose")
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

PRELOCK_MD = CARD7_DIR / "PHASE6_CARD7B_PRELOCK_V2_0.md"
PRELOCK_SHA = "fda23a4fc5bdc6590de2818615ec0f24115dddbf5fbc167dd8f6029ef578df0d"

GATE1_V7_PY = CARD7_DIR / "gate1_card7b_cohort_screen_v7.py"
GATE1_V7_SHA = "16d2c4653eaf1812577df88180f12837cd6efbc896629a15709103d5b0cec958"

TEST_V7_PY = CARD7_DIR / "test_gate1_card7b_cohort_screen_v7.py"
TEST_V7_SHA = "d1558224c53837f11adbb11980fcd613cc168c5bc528696757acbabfe7ac03cf"

OUT_DIR = CARD7_DIR / "live_gate1_card7b_v7_out"
OUT_JSON = OUT_DIR / "card7b_stage3_gate1_cohort_screen_v7_nobody.json"
LEDGER_JSON = CARD7_DIR / "live_gate1_card7b_v7_external_ledger.json"
RUN_LOG = CARD7_DIR / "live_gate1_card7b_v7_run.log"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def verify_frozen_0444(p: Path, want_sha: str) -> Dict[str, Any]:
    if not p.is_file():
        raise RuntimeError(f"ERR_MISSING_FROZEN_FILE:{p}")
    st = p.stat()
    mode = st.st_mode & 0o777
    if mode != 0o444 or (st.st_uid, st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_BAD_FROZEN_PERM:{p}:mode={oct(mode)},uid={st.st_uid},gid={st.st_gid}")
    got_sha = sha256_file(p)
    if got_sha != want_sha:
        raise RuntimeError(f"ERR_FROZEN_SHA_MISMATCH:{p}:{got_sha}!={want_sha}")
    return {"path": str(p), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": got_sha}


def write_all_fsync_fd(fd: int, data: bytes) -> None:
    mv = memoryview(data)
    written = 0
    while written < len(data):
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise RuntimeError("ERR_SHORT_WRITE")
        written += n
    os.fsync(fd)


def overwrite_existing_preclaimed_verify(path: Path, data: bytes, final_mode: int = 0o444) -> str:
    want_sha = sha256_bytes(data)
    fd = os.open(str(path), os.O_WRONLY | os.O_TRUNC)
    try:
        write_all_fsync_fd(fd, data)
    finally:
        os.close(fd)
    os.chmod(path, final_mode)
    rb = path.read_bytes()
    got_sha = sha256_bytes(rb)
    if rb != data or got_sha != want_sha:
        raise RuntimeError(f"ERR_READBACK_MISMATCH:{path}:{got_sha}!={want_sha}")
    return got_sha


def _extract_fail_transport_audit(stderr_txt: str) -> Optional[Dict[str, Any]]:
    for ln in stderr_txt.splitlines():
        if ln.startswith("CARD7B_GATE1_V7_TRANSPORT_AUDIT_ON_FAIL "):
            try:
                return json.loads(ln.split(" ", 1)[1])
            except Exception:
                return {"raw_line": ln}
    return None


def verify_live_output_consistency(
    out_json_path: Path,
    *,
    expected_snap_utc: str,
    expected_prelock_sha: str = PRELOCK_SHA,
    expected_schema: str = "phase6_card7b_stage3_gate1_cohort_screen_v7",
) -> Dict[str, Any]:
    """Post-run output consistency check; any False value forces non-zero controller exit (rc=2)."""
    if not out_json_path.is_file():
        return {"ok": False, "error": f"MISSING_OUT_JSON:{out_json_path}", "checks": {}}
    st_out = out_json_path.stat()
    out_sha = sha256_file(out_json_path)
    try:
        out_obj = json.loads(out_json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"INVALID_OUT_JSON:{exc}", "checks": {}}

    checks = {
        "out_mode_0444": (st_out.st_mode & 0o777) == 0o444,
        "out_owner_65534": (st_out.st_uid, st_out.st_gid) == (65534, 65534),
        "schema_matches_v7": out_obj.get("schema") == expected_schema,
        "snapshot_date_matches_ledger": out_obj.get("snapshot_date_utc") == expected_snap_utc,
        "prelock_sha_matches_frozen": (out_obj.get("prelock_binding") or {}).get("sha256") == expected_prelock_sha,
        "worker_uid_65534_groups_empty": (
            (out_obj.get("runtime_env_audit") or {}).get("uid") == 65534
            and (out_obj.get("runtime_env_audit") or {}).get("groups") == []
        ),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "output_json": {
            "path": str(out_json_path),
            "bytes": st_out.st_size,
            "mode": oct(st_out.st_mode & 0o777),
            "uid": st_out.st_uid,
            "gid": st_out.st_gid,
            "sha256": out_sha,
        },
        "out_obj": out_obj,
    }


def execute_single_shot_controlled(
    *,
    cmd: List[str],
    out_dir: Path,
    out_json: Path,
    ledger_json: Path,
    run_log: Path,
    pinned_inputs: Dict[str, Any],
    snap_utc: str,
    timeout_s: int = 7200,
    authorization_label: str = "PENDING_CODEX1_V7_AUTHORIZATION",
    drop_to_nobody: bool = True,
) -> int:
    if out_dir.exists():
        raise RuntimeError(f"ERR_OUT_DIR_ALREADY_EXISTS_REFUSING_RERUN:{out_dir}")

    start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    init_ledger: Dict[str, Any] = {
        "schema": "phase6_card7b_stage3_gate1_v7_external_ledger",
        "authorization": authorization_label,
        "status": "IN_PROGRESS",
        "single_shot_whole_run_zero_auto_rerun": True,
        "snapshot_date_utc": snap_utc,
        "start_utc": start_utc,
        "timeout_s": timeout_s,
        "pinned_inputs": pinned_inputs,
        "worker_invocation": {
            "argv": cmd,
            "uid": 65534 if drop_to_nobody else os.geteuid(),
            "gid": 65534 if drop_to_nobody else os.getegid(),
            "groups": [],
            "close_fds": True,
            "cuda_visible_devices": "",
            "single_thread_env": {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
            "proxy_env": {
                "http_proxy": "http://127.0.0.1:7890",
                "HTTP_PROXY": "http://127.0.0.1:7890",
                "https_proxy": "http://127.0.0.1:7890",
                "HTTPS_PROXY": "http://127.0.0.1:7890",
                "all_proxy": "socks5h://127.0.0.1:7891",
                "ALL_PROXY": "socks5h://127.0.0.1:7891",
                "no_proxy": "localhost,127.0.0.1,::1",
                "NO_PROXY": "localhost,127.0.0.1,::1",
            },
        },
    }

    # Pre-claim ledger & log via O_CREAT|O_EXCL BEFORE spawning worker (close both FDs before exec!)
    fd_led = os.open(str(ledger_json), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        write_all_fsync_fd(fd_led, (json.dumps(init_ledger, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    finally:
        os.close(fd_led)

    fd_log = os.open(str(run_log), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd_log)

    out_dir.mkdir(mode=0o755)
    if drop_to_nobody:
        os.chown(out_dir, 65534, 65534)

    priv_root = Path(tempfile.mkdtemp(prefix="card7b_g1v7_nobody_"))
    priv_home = priv_root / "home"
    priv_tmp = priv_root / "tmp"
    priv_mpl = priv_root / "mpl"
    priv_cwd = priv_root / "cwd"
    for d in (priv_home, priv_tmp, priv_mpl, priv_cwd):
        d.mkdir(mode=0o700)
        if drop_to_nobody:
            os.chown(d, 65534, 65534)
    if drop_to_nobody:
        os.chown(priv_root, 65534, 65534)
    os.chmod(priv_root, 0o700)

    worker_env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": str(priv_home),
        "TMPDIR": str(priv_tmp),
        "MPLCONFIGDIR": str(priv_mpl),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "http_proxy": "http://127.0.0.1:7890",
        "HTTP_PROXY": "http://127.0.0.1:7890",
        "https_proxy": "http://127.0.0.1:7890",
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "all_proxy": "socks5h://127.0.0.1:7891",
        "ALL_PROXY": "socks5h://127.0.0.1:7891",
        "no_proxy": "localhost,127.0.0.1,::1",
        "NO_PROXY": "localhost,127.0.0.1,::1",
    }

    def drop_privs() -> None:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)

    t0 = time.monotonic()
    stdout_txt = ""
    stderr_txt = ""
    worker_rc: Optional[int] = None
    final_rc = 1
    status = "FAILED_CONTROLLER_EXCEPTION_ZERO_AUTORERUN"
    exc_detail: Optional[str] = None

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(priv_cwd),
            env=worker_env,
            preexec_fn=(drop_privs if drop_to_nobody else None),
            close_fds=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stdout_txt = _as_text(proc.stdout)
        stderr_txt = _as_text(proc.stderr)
        worker_rc = int(proc.returncode)
    except subprocess.TimeoutExpired as exc:
        stdout_txt = _as_text(exc.stdout)
        stderr_txt = _as_text(exc.stderr)
        worker_rc = 124
        status = "FAILED_TIMEOUT_ZERO_AUTORERUN"
        exc_detail = f"TimeoutExpired(timeout={timeout_s}s)"
    except Exception as exc:
        worker_rc = 1
        status = "FAILED_CONTROLLER_EXCEPTION_ZERO_AUTORERUN"
        exc_detail = f"{type(exc).__name__}:{exc}"
    finally:
        wall_s = round(time.monotonic() - t0, 4)
        end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        shutil.rmtree(priv_root, ignore_errors=True)
        if out_dir.exists():
            os.chmod(out_dir, 0o555)

        log_txt = (
            f"=== PHASE 6 CARD #7B STAGE III GATE 1 V7 SINGLE-SHOT LIVE LOG ===\n"
            f"start_utc={start_utc}\nend_utc={end_utc}\nwall_s={wall_s}\n"
            f"snapshot_date_utc={snap_utc}\nworker_returncode={worker_rc}\n"
            f"exception={exc_detail}\n"
            f"--- STDOUT ---\n{stdout_txt}\n"
            f"--- STDERR ---\n{stderr_txt}\n"
        )
        log_sha = overwrite_existing_preclaimed_verify(run_log, log_txt.encode("utf-8"), final_mode=0o444)

        final_ledger = dict(init_ledger)
        final_ledger["end_utc"] = end_utc
        final_ledger["wall_s"] = wall_s
        final_ledger["returncode"] = worker_rc
        final_ledger["exception"] = exc_detail
        final_ledger["run_log"] = {
            "path": str(run_log),
            "bytes": run_log.stat().st_size,
            "mode": oct(run_log.stat().st_mode & 0o777),
            "sha256": log_sha,
        }
        final_ledger["out_dir"] = {
            "path": str(out_dir),
            "mode": oct(out_dir.stat().st_mode & 0o777),
            "uid": out_dir.stat().st_uid,
            "gid": out_dir.stat().st_gid,
        }

        if worker_rc == 0 and exc_detail is None:
            vinfo = verify_live_output_consistency(out_json, expected_snap_utc=snap_utc)
            final_ledger["consistency_checks"] = vinfo["checks"]
            if vinfo["ok"]:
                out_obj = vinfo["out_obj"]
                status = "COMPLETED_VERIFIED"
                final_rc = 0
                final_ledger["output_json"] = vinfo["output_json"]
                final_ledger["track1_summary"] = out_obj.get("track1_summary")
                final_ledger["four_rule_summary_G"] = {
                    k: {
                        "G_verified_eligible": v.get("G_verified_eligible"),
                        "G_upper_bound_if_unavail_passed": v.get("G_upper_bound_if_unavail_passed"),
                        "n_vcand_entries": v.get("n_vcand_entries"),
                        "n_conflict_components": v.get("n_conflict_components"),
                        "enrolled_rep_pdb_ids": v.get("enrolled_rep_pdb_ids"),
                    }
                    for k, v in sorted((out_obj.get("four_rule_same_snapshot_sensitivity") or {}).items())
                }
                final_ledger["mismap_status"] = (out_obj.get("mismap_derangement_feasibility") or {}).get("status")
                final_ledger["cmscan_status"] = ((out_obj.get("separate_rna_homology_annotation") or {}).get("cmscan_audit") or {}).get("status")
                final_ledger["transport_audit"] = out_obj.get("transport_audit")
            else:
                status = "COMPLETED_VERIFY_FAILED"
                final_rc = 2
                final_ledger["verify_error"] = vinfo.get("error")
                if "output_json" in vinfo:
                    final_ledger["output_json"] = vinfo["output_json"]
        else:
            if exc_detail is None:
                status = "FAILED_NONZERO_EXIT_ZERO_AUTORERUN"
            final_rc = int(worker_rc if (worker_rc is not None and worker_rc != 0) else 1)
            final_ledger["output_json_exists"] = out_json.exists()
            final_ledger["fail_path_transport_audit"] = _extract_fail_transport_audit(stderr_txt)

        final_ledger["status"] = status
        final_ledger["controller_exit_code"] = final_rc
        led_sha = overwrite_existing_preclaimed_verify(
            ledger_json,
            (json.dumps(final_ledger, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
            final_mode=0o444,
        )
        print(f"CONTROLLER_DONE status={status} worker_rc={worker_rc} controller_rc={final_rc} wall_s={wall_s} ledger_sha256={led_sha}")
        if final_rc == 0:
            print("TRACK1_SUMMARY:", json.dumps(final_ledger["track1_summary"], ensure_ascii=False))
            print("FOUR_RULE_G:", json.dumps(final_ledger["four_rule_summary_G"], indent=2, ensure_ascii=False))
            print("MISMAP_STATUS:", final_ledger["mismap_status"], "CMSCAN_STATUS:", final_ledger["cmscan_status"])
            print("TRANSPORT_AUDIT:", json.dumps(final_ledger["transport_audit"], ensure_ascii=False))
        else:
            print("FAIL_STDERR_TAIL:", stderr_txt[-1500:])

    return final_rc


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("ERR_TRUSTED_CONTROLLER_MUST_BE_ROOT")
    f_prelock = verify_frozen_0444(PRELOCK_MD, PRELOCK_SHA)
    f_gate1 = verify_frozen_0444(GATE1_V7_PY, GATE1_V7_SHA)
    f_test = verify_frozen_0444(TEST_V7_PY, TEST_V7_SHA)
    with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
        pass
    snap_utc = datetime.now(timezone.utc).date().isoformat()
    cmd = [PROTENIX_PY, "-I", "-B", str(GATE1_V7_PY), "--out-json", str(OUT_JSON), "--snapshot-date", snap_utc]
    return execute_single_shot_controlled(
        cmd=cmd,
        out_dir=OUT_DIR,
        out_json=OUT_JSON,
        ledger_json=LEDGER_JSON,
        run_log=RUN_LOG,
        pinned_inputs={"prelock_v2_0": f_prelock, "gate1_v7_script": f_gate1, "test_v7_script": f_test},
        snap_utc=snap_utc,
        timeout_s=7200,
        authorization_label="Codex #1 v7 Single-Shot Gate 1 Authorization + Frozen Pre-Lock v2.0 (fda23a4f...)",
        drop_to_nobody=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
