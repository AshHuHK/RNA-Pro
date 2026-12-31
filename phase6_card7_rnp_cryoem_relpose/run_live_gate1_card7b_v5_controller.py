#!/usr/bin/env python3
"""
Minimal Trusted Controller (root 0:0) for Phase 6 Card #7B Stage III Gate 1 v5 — SINGLE-SHOT LIVE RUN.
Authorized strictly by Codex #1 §351 CONVERGED (2026-12-31) under Frozen Pre-Lock v2.0 (`fda23a4f...`).

Enforces §351.3:
  - Verifies 0444 0:0 frozen protocol & v5 scripts and exact SHA-256 digests before launch.
  - Pre-claims external ledger & run log via O_CREAT|O_EXCL before spawning worker (zero overwrite / zero auto-rerun).
  - Explicitly computes & passes consistent `snapshot_date_utc` to `--snapshot-date` and external ledger.
  - Spawns unprivileged worker `nobody (65534:65534, groups=[], close_fds=True, -I -B, single-thread env,
    CUDA_VISIBLE_DEVICES="", private 0700 work/HOME/TMPDIR/MPLCONFIGDIR, strict Clash 127.0.0.1:7890 proxy env)`.
  - Captures complete stdout & stderr (preserving any `CARD7B_GATE1_V5_TRANSPORT_AUDIT_ON_FAIL` on failure).
  - Verifies readback JSON & SHA-256, freezes output dir `0555 65534:65534` and ledger/log `0444 0:0`.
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
from typing import Any, Dict, Optional

CARD7_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose")
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

PRELOCK_MD = CARD7_DIR / "PHASE6_CARD7B_PRELOCK_V2_0.md"
PRELOCK_SHA = "fda23a4fc5bdc6590de2818615ec0f24115dddbf5fbc167dd8f6029ef578df0d"

GATE1_V5_PY = CARD7_DIR / "gate1_card7b_cohort_screen_v5.py"
GATE1_V5_SHA = "976dcebe9c0a7a9428ccaad6c6fec8a09bc6687b0eb05af17547cb6263a34047"

TEST_V5_PY = CARD7_DIR / "test_gate1_card7b_cohort_screen_v5.py"
TEST_V5_SHA = "d511b9d66998fbcedc7a36fca36f053ed2954f08f2d1c70b3d1134888d801682"

OUT_DIR = CARD7_DIR / "live_gate1_card7b_v5_out"
OUT_JSON = OUT_DIR / "card7b_stage3_gate1_cohort_screen_v5_nobody.json"
LEDGER_JSON = CARD7_DIR / "live_gate1_card7b_v5_external_ledger.json"
RUN_LOG = CARD7_DIR / "live_gate1_card7b_v5_run.log"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def main() -> int:
    if os.geteuid() != 0:
        raise RuntimeError("ERR_TRUSTED_CONTROLLER_MUST_BE_ROOT")

    # 1. Verify frozen 0444 0:0 artifacts & Clash TCP 127.0.0.1:7890 BEFORE claiming single-shot ledger!
    f_prelock = verify_frozen_0444(PRELOCK_MD, PRELOCK_SHA)
    f_gate1 = verify_frozen_0444(GATE1_V5_PY, GATE1_V5_SHA)
    f_test = verify_frozen_0444(TEST_V5_PY, TEST_V5_SHA)
    with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
        pass

    if OUT_DIR.exists():
        raise RuntimeError(f"ERR_OUT_DIR_ALREADY_EXISTS_REFUSING_RERUN:{OUT_DIR}")

    start_dt = datetime.now(timezone.utc)
    start_utc = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    snap_utc = start_dt.date().isoformat()
    cmd = [PROTENIX_PY, "-I", "-B", str(GATE1_V5_PY), "--out-json", str(OUT_JSON), "--snapshot-date", snap_utc]

    # 2. Pre-claim external ledger & run log via O_CREAT|O_EXCL BEFORE spawning worker (close FDs before exec!)
    init_ledger: Dict[str, Any] = {
        "schema": "phase6_card7b_stage3_gate1_v5_external_ledger",
        "authorization": "Codex #1 §351 CONVERGED + Frozen Pre-Lock v2.0 (Codex #1 §343.1, Codex #2 §192–§193 CONVERGED)",
        "status": "IN_PROGRESS",
        "single_shot_whole_run_zero_auto_rerun": True,
        "snapshot_date_utc": snap_utc,
        "start_utc": start_utc,
        "pinned_inputs": {
            "prelock_v2_0": f_prelock,
            "gate1_v5_script": f_gate1,
            "test_v5_script": f_test,
        },
        "worker_invocation": {
            "argv": cmd,
            "uid": 65534,
            "gid": 65534,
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

    fd_led = os.open(str(LEDGER_JSON), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        write_all_fsync_fd(fd_led, (json.dumps(init_ledger, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    finally:
        os.close(fd_led)

    fd_log = os.open(str(RUN_LOG), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd_log)

    OUT_DIR.mkdir(mode=0o755)
    os.chown(OUT_DIR, 65534, 65534)

    priv_root = Path(tempfile.mkdtemp(prefix="card7b_g1v5_nobody_"))
    priv_home = priv_root / "home"
    priv_tmp = priv_root / "tmp"
    priv_mpl = priv_root / "mpl"
    priv_cwd = priv_root / "cwd"
    for d in (priv_home, priv_tmp, priv_mpl, priv_cwd):
        d.mkdir(mode=0o700)
        os.chown(d, 65534, 65534)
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
    proc = subprocess.run(
        cmd,
        cwd=str(priv_cwd),
        env=worker_env,
        preexec_fn=drop_privs,
        close_fds=True,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    wall_s = round(time.monotonic() - t0, 4)
    end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    shutil.rmtree(priv_root, ignore_errors=True)
    os.chmod(OUT_DIR, 0o555)

    log_txt = (
        f"=== PHASE 6 CARD #7B STAGE III GATE 1 V5 SINGLE-SHOT LIVE LOG ===\n"
        f"start_utc={start_utc}\nend_utc={end_utc}\nwall_s={wall_s}\n"
        f"snapshot_date_utc={snap_utc}\nreturncode={proc.returncode}\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )
    log_sha = overwrite_existing_preclaimed_verify(RUN_LOG, log_txt.encode("utf-8"), final_mode=0o444)

    # Parse any fail-path transport audit line from stderr
    fail_transport_audit: Optional[Dict[str, Any]] = None
    for ln in proc.stderr.splitlines():
        if ln.startswith("CARD7B_GATE1_V5_TRANSPORT_AUDIT_ON_FAIL "):
            try:
                fail_transport_audit = json.loads(ln.split(" ", 1)[1])
            except Exception:
                fail_transport_audit = {"raw_line": ln}

    final_ledger = dict(init_ledger)
    final_ledger["end_utc"] = end_utc
    final_ledger["wall_s"] = wall_s
    final_ledger["returncode"] = proc.returncode
    final_ledger["run_log"] = {
        "path": str(RUN_LOG),
        "bytes": RUN_LOG.stat().st_size,
        "mode": oct(RUN_LOG.stat().st_mode & 0o777),
        "sha256": log_sha,
    }
    final_ledger["out_dir"] = {
        "path": str(OUT_DIR),
        "mode": oct(OUT_DIR.stat().st_mode & 0o777),
        "uid": OUT_DIR.stat().st_uid,
        "gid": OUT_DIR.stat().st_gid,
    }

    if proc.returncode == 0:
        if not OUT_JSON.is_file():
            raise RuntimeError(f"ERR_ZERO_RC_BUT_MISSING_OUT_JSON:{OUT_JSON}")
        st_out = OUT_JSON.stat()
        out_sha = sha256_file(OUT_JSON)
        out_obj = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        # Cross-verify consistency checks required by §351.3
        checks = {
            "out_mode_0444": (st_out.st_mode & 0o777) == 0o444,
            "out_owner_65534": (st_out.st_uid, st_out.st_gid) == (65534, 65534),
            "schema_is_v5": out_obj.get("schema") == "phase6_card7b_stage3_gate1_cohort_screen_v5",
            "snapshot_date_matches_ledger": out_obj.get("snapshot_date_utc") == snap_utc,
            "prelock_sha_matches_frozen": (out_obj.get("prelock_binding") or {}).get("sha256") == PRELOCK_SHA,
            "worker_uid_65534_groups_empty": (
                (out_obj.get("runtime_env_audit") or {}).get("uid") == 65534
                and (out_obj.get("runtime_env_audit") or {}).get("groups") == []
            ),
        }
        final_ledger["status"] = "COMPLETED_VERIFIED" if all(checks.values()) else "COMPLETED_VERIFY_FAILED"
        final_ledger["output_json"] = {
            "path": str(OUT_JSON),
            "bytes": st_out.st_size,
            "mode": oct(st_out.st_mode & 0o777),
            "uid": st_out.st_uid,
            "gid": st_out.st_gid,
            "sha256": out_sha,
        }
        final_ledger["consistency_checks"] = checks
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
        final_ledger["transport_audit"] = out_obj.get("transport_audit")
    else:
        final_ledger["status"] = "FAILED_NONZERO_EXIT_ZERO_AUTORERUN"
        final_ledger["output_json_exists"] = OUT_JSON.exists()
        final_ledger["fail_path_transport_audit"] = fail_transport_audit

    led_sha = overwrite_existing_preclaimed_verify(
        LEDGER_JSON,
        (json.dumps(final_ledger, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
        final_mode=0o444,
    )
    print(f"CONTROLLER_DONE status={final_ledger['status']} rc={proc.returncode} wall_s={wall_s} ledger_sha256={led_sha}")
    if proc.returncode == 0:
        print("TRACK1_SUMMARY:", json.dumps(final_ledger["track1_summary"], ensure_ascii=False))
        print("FOUR_RULE_G:", json.dumps(final_ledger["four_rule_summary_G"], indent=2, ensure_ascii=False))
        print("MISMAP_STATUS:", final_ledger["mismap_status"])
        print("TRANSPORT_AUDIT:", json.dumps(final_ledger["transport_audit"], ensure_ascii=False))
    else:
        print("FAIL_STDERR_TAIL:", proc.stderr[-1500:])
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
