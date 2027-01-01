#!/usr/bin/env python3
"""
Phase 7 Stage-1A Trusted Controller for Synthetic 1x H800 60 GiB Sentinel (`run_phase7_h800_sentinel_controller_v1.py`).

Pure-stdlib controller enforcing privilege separation, single-shot non-overwrite output ledger,
worker SHA-256 pinning, and strict `-I -B` subprocess isolation:
- Verifies SHA-256 of pinned `phase7_h800_synthetic_sentinel_worker_v1.py` when
  `--expected-worker-sha256` is provided (fail-closed on mismatch or symlink).
- Creates output directory owned by `nobody (65534:65534)` when running as root (`0:0`),
  enforces non-overwrite single-shot ledger (`controller_ledger.json` and `worker_report.json`
  written via `O_CREAT | O_EXCL`).
- Spawns `phase7_h800_synthetic_sentinel_worker_v1.py` as unprivileged `nobody`
  (`uid=65534, gid=65534, extra_groups=[]`) under `["-I", "-B"]` (+ `["-O"]` when optimized),
  `close_fds=True`, `LAYERNORM_TYPE=torch`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
  `NVIDIA_TF32_OVERRIDE=0`, `HF_HUB_OFFLINE=1`, and single-threaded BLAS/OMP settings.
- Preserves existing proxy environment variables untouched (never unsets or overrides proxy vars).
- ZERO `ast.Assert` statements and ZERO banned network imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

PROTENIX_PY = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/"
    "miniconda/envs/protenix/bin/python"
)
PROTENIX_CCD_ROOT = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase3_rnp_wetlab/protenix_ccd_root"
)
WORKER_PATH = THIS_DIR / "phase7_h800_synthetic_sentinel_worker_v1.py"
DEFAULT_GPU_LOCK_PATH = "/tmp/phase7_dualtrack_h800_gpu_exclusive.lock"
NOBODY_UID = 65534
NOBODY_GID = 65534
CONTROLLER_LEDGER_SCHEMA = "phase7_stage1a_h800_sentinel_controller_ledger_v1"
LEDGER_FILENAME = "controller_ledger.json"
WORKER_REPORT_FILENAME = "worker_report.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha256_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val)
    )


def _check_regular_non_symlink(path: Path, label: str) -> None:
    try:
        st = os.lstat(str(path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_MISSING_{label}:{path}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"ERR_NOT_REGULAR_FILE_{label}:{path}")


def _write_excl_json(path: Path, obj: Dict[str, Any]) -> str:
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(f"ERR_LEDGER_ALREADY_EXISTS:{path}") from exc
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(raw).hexdigest()


def _prepare_lockfile_for_nobody(lock_path: Path) -> None:
    """Ensure the shared GPU flock path can be opened by nobody under sticky /tmp."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not lock_path.exists():
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            os.fchmod(fd, 0o666)
            if os.geteuid() == 0:
                os.fchown(fd, NOBODY_UID, NOBODY_GID)
        finally:
            os.close(fd)
    elif os.geteuid() == 0:
        os.chmod(lock_path, 0o666)
        os.chown(lock_path, NOBODY_UID, NOBODY_GID)


def _build_child_env(mode: str, mpl_dir: Path) -> Dict[str, str]:
    """
    Build deterministic offline worker environment while preserving any proxy variables untouched.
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


def run_controller(args: argparse.Namespace) -> Dict[str, Any]:
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}"
        )

    _check_regular_non_symlink(Path(__file__), "CONTROLLER")
    _check_regular_non_symlink(WORKER_PATH, "WORKER")

    controller_sha = sha256_file(Path(__file__).resolve())
    worker_sha = sha256_file(WORKER_PATH)
    if args.expected_worker_sha256 is not None:
        if not is_sha256_hex(args.expected_worker_sha256):
            raise RuntimeError(
                f"ERR_INVALID_EXPECTED_WORKER_SHA:{args.expected_worker_sha256!r}"
            )
        if worker_sha != args.expected_worker_sha256:
            raise RuntimeError(
                f"ERR_WORKER_SHA_MISMATCH:actual={worker_sha},"
                f"expected={args.expected_worker_sha256}"
            )

    if args.mode == "gpu-live":
        if args.skip_ckpt_sha:
            raise RuntimeError("ERR_GPU_LIVE_FORBIDS_SKIP_CKPT_SHA")
        if not args.authorization_receipt:
            raise RuntimeError(
                "ERR_GPU_LIVE_MISSING_AUTH_RECEIPT:"
                " controller refuses gpu-live without --authorization-receipt"
            )
        _check_regular_non_symlink(Path(args.authorization_receipt), "AUTH_RECEIPT")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / LEDGER_FILENAME
    worker_report_path = out_dir / WORKER_REPORT_FILENAME
    if ledger_path.exists() or worker_report_path.exists():
        raise RuntimeError(
            f"ERR_SINGLE_SHOT_OUTPUT_EXISTS:out_dir={out_dir}"
        )

    caller_uid = os.getuid()
    caller_euid = os.geteuid()
    caller_gid = os.getgid()
    caller_egid = os.getegid()
    caller_groups = sorted(os.getgroups())

    use_nobody_drop = False
    if caller_euid == 0:
        use_nobody_drop = True
        privilege_mode = "root_dropped_to_nobody_65534"
        os.chown(out_dir, NOBODY_UID, NOBODY_GID)
        os.chmod(out_dir, 0o755)
    elif (
        (caller_uid, caller_euid, caller_gid, caller_egid)
        == (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID)
        and caller_groups == []
    ):
        privilege_mode = "already_unprivileged_nobody_65534"
    elif args.mode == "cpu-dryrun":
        privilege_mode = "non_root_cpu_dryrun_fallback"
    else:
        raise RuntimeError(
            f"ERR_GPU_LIVE_REQUIRES_ROOT_OR_NOBODY:"
            f"uid={caller_uid},euid={caller_euid},gid={caller_gid},egid={caller_egid},groups={caller_groups}"
        )

    mpl_dir = out_dir / "_mpl_cache"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    if use_nobody_drop:
        os.chown(mpl_dir, NOBODY_UID, NOBODY_GID)
        os.chmod(mpl_dir, 0o755)

    lock_path = Path(args.lock_file)
    if args.mode == "gpu-live":
        _prepare_lockfile_for_nobody(lock_path)

    opt_flags: List[str] = ["-O"] if not __debug__ else []
    cmd: List[str] = [
        PROTENIX_PY,
        "-I",
        "-B",
        *opt_flags,
        str(WORKER_PATH),
        "--mode",
        args.mode,
        "--output",
        str(worker_report_path),
        "--lock-file",
        str(lock_path),
    ]
    if args.authorization_receipt:
        cmd.extend(["--authorization-receipt", str(Path(args.authorization_receipt).resolve())])
    if args.skip_ckpt_sha:
        cmd.append("--skip-ckpt-sha")

    child_env = _build_child_env(args.mode, mpl_dir)

    def _drop_to_nobody() -> None:
        os.setgroups([])
        os.setgid(NOBODY_GID)
        os.setuid(NOBODY_UID)

    started_at_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=child_env,
        preexec_fn=_drop_to_nobody if use_nobody_drop else None,
        close_fds=True,
        capture_output=True,
        text=True,
        timeout=int(args.timeout_s),
        check=False,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    finished_at_utc = datetime.now(timezone.utc).isoformat()

    shutil.rmtree(mpl_dir, ignore_errors=True)

    worker_report_exists = worker_report_path.is_file()
    worker_report_sha = sha256_file(worker_report_path) if worker_report_exists else None
    det_payload_sha: Optional[str] = None
    if worker_report_exists:
        try:
            loaded = json.loads(worker_report_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(
                loaded.get("deterministic_payload_sha256"), str
            ):
                det_payload_sha = loaded["deterministic_payload_sha256"]
        except Exception:
            det_payload_sha = None

    ledger: Dict[str, Any] = {
        "schema": CONTROLLER_LEDGER_SCHEMA,
        "mode": args.mode,
        "status": "OK" if proc.returncode == 0 else "WORKER_FAILED",
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "external_wallclock_s": elapsed_s,
        "worker_returncode": int(proc.returncode),
        "privilege_mode": privilege_mode,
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
        "worker_path": str(WORKER_PATH.resolve()),
        "worker_sha256": worker_sha,
        "expected_worker_sha256": args.expected_worker_sha256,
        "worker_cmd": cmd,
        "worker_report_path": str(worker_report_path),
        "worker_report_exists": worker_report_exists,
        "worker_report_sha256": worker_report_sha,
        "deterministic_payload_sha256": det_payload_sha,
        "worker_stdout_tail": proc.stdout[-2000:],
        "worker_stderr_tail": proc.stderr[-2000:],
    }
    _write_excl_json(ledger_path, ledger)
    return ledger


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1A Trusted Controller for Synthetic 1x H800 Sentinel (V1)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("cpu-dryrun", "gpu-live"),
        help="Execution mode forwarded to pinned sentinel worker.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Single-shot output directory for controller_ledger.json and worker_report.json.",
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
        help="Cryptographic authorization receipt JSON (mandatory in --mode gpu-live).",
    )
    parser.add_argument(
        "--lock-file",
        type=str,
        default=DEFAULT_GPU_LOCK_PATH,
        help="Global exclusive H800 flock path.",
    )
    parser.add_argument(
        "--skip-ckpt-sha",
        action="store_true",
        help="Optional fast-test flag (cpu-dryrun ONLY).",
    )
    parser.add_argument(
        "--timeout-s",
        type=int,
        default=1200,
        help="Subprocess timeout in seconds (default 1200).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    ledger = run_controller(args)
    if ledger["worker_returncode"] != 0:
        sys.stderr.write(
            f"ERR_CONTROLLER_WORKER_FAILED:rc={ledger['worker_returncode']}\n"
            f"{ledger['worker_stderr_tail']}\n"
        )
        return int(ledger["worker_returncode"])
    if ledger["deterministic_payload_sha256"]:
        sys.stdout.write(ledger["deterministic_payload_sha256"] + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
