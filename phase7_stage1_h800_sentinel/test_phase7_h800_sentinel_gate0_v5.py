#!/usr/bin/env python3
"""
Gate 0 Pure-CPU Verification Suite for Phase 7 Stage-1A Synthetic 1x H800 Sentinel (V5).

Hard Guarantees:
- 100% pure-CPU (`CUDA_VISIBLE_DEVICES=""` strictly enforced at startup — ZERO GPU execution!).
- ZERO real PDB/mmCIF/metadata/sealed-vault reads (only synthetic `SYN_*` sequences and kernel
  `EACCES` permission probes as unprivileged `nobody`).
- ZERO `ast.Assert` statements (identical execution under `-I -B` and `-O -I -B`).
- ZERO banned network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`),
  ZERO forbidden workspace imports (`ash_proj`, `phase3_rnp_wetlab`, `phase1b_ranking`),
  and ZERO cross-version `_v1`/`_v2`/`_v3`/`_v4` imports.
- Covers ALL V4 Gate 0 tests PLUS explicit regressions for Codex #1 §467.2 (`Dcap.py`):
  - Exact `Dcap.py` `delta = 22 GiB` unattributed whole-GPU jump at initial monitor ->
    `model_load_calls == 0`, `cells_dispatched == 0`, `allocator_calls == []`,
    `first_failure_reason == "UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD"`,
    `sentinel_verdict == "FAILED"`, `exit_code == 2`, clean monitor exit & cleanup!
  - Permitted pre-load tightening (`read_cuda_mem_fn` reports tighter `48 GiB` free vs
    `nvidia-smi` `70 GiB` with `init_gpu_used_delta == 0` and `init_unattributed_delta == 0`
    -> `synchronized_effective_cap_bytes == 38 GiB`, strictly `< 58 GiB` baseline):
    verifies `set_memory_fraction_fn` receives `38/80`, monitor cap tightens to `38 GiB`,
    checkpoints enforce `38 GiB` (`42 GiB` stops at Cell 1, `<= 36 GiB` passes), NEVER raises
    above baseline, and parent `verify_worker_report_deep` verifies `38 GiB` & rejects
    tampering `applied_memory_fraction`, monitor cap, or checkpoint cap back to `58 GiB`!
  - Clean `delta = 0` control -> `PASS`, `rc = 0`, `model_load_calls == 1`, `cells_dispatched == 5`,
    `allocator_calls == [58/80]`, `verify_worker_report_deep` returns `verified == True`!
- Passes 100% under:
    1. `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v5.py`
    2. `PROTENIX_PY -O -I -B test_phase7_h800_sentinel_gate0_v5.py`
    3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v5.py`
"""
from __future__ import annotations

import argparse
import ast
import copy
import errno
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError(
        "ERR_GATE0_MUST_RUN_WITH_EMPTY_CUDA_VISIBLE_DEVICES:"
        f"actual={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
    )

import phase7_h800_synthetic_sentinel_worker_v5 as worker  # noqa: E402
import run_phase7_h800_sentinel_controller_v5 as controller  # noqa: E402

WORKER_PATH = THIS_DIR / "phase7_h800_synthetic_sentinel_worker_v5.py"
CONTROLLER_PATH = THIS_DIR / "run_phase7_h800_sentinel_controller_v5.py"
TEST_PATH = THIS_DIR / "test_phase7_h800_sentinel_gate0_v5.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V5.md"

ALL_V5_PY_FILES = (WORKER_PATH, CONTROLLER_PATH, TEST_PATH)
BANNED_NETWORK_IMPORTS = frozenset(
    {"socket", "urllib", "requests", "http", "httpx", "aiohttp"}
)
FORBIDDEN_WORKSPACE_IMPORTS = frozenset(
    {"ash_proj", "phase3_rnp_wetlab", "phase1b_ranking", "m0_rna_msa_eval", "em_density_ops"}
)
WORKER_FORBIDDEN_TOKENS = (
    "os.kill(",
    "os.killpg(",
    "SIGKILL",
    "SIGTERM",
    "pkill",
    "killall",
    "os.chmod(",
    "os.fchmod(",
    "os.chown(",
    "os.fchown(",
)
CONTROLLER_FORBIDDEN_TOKENS = (
    "os.kill(",
    "pkill",
    "killall",
    "os.chmod(",
    "os.fchmod(",
)

TEST_GPU_UUID = "GPU-11111111-2222-3333-4444-555555555555"
TEST_BARE_UUID = "11111111-2222-3333-4444-555555555555"
TEST_GIT_COMMIT = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
TEST_5CELL_SHAS = {
    cid: f"{idx + 1:064x}" for idx, cid in enumerate(worker.SYNTHETIC_CELL_IDS)
}
INSTALLED_VERSIONS = worker.query_installed_runtime_versions_stdlib()


def _isolated_python_flags() -> List[str]:
    return ["-I", "-B", *(["-O"] if not __debug__ else [])]


def _make_traversable_tmpdir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    td = tempfile.TemporaryDirectory(prefix=prefix)
    os.chmod(td.name, 0o755)
    return td


def _cpu_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LAYERNORM_TYPE"] = "torch"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PROTENIX_ROOT_DIR"] = str(worker.PROTENIX_CCD_ROOT)
    return env


def _build_valid_v5_receipt_and_manifest(
    *,
    run_id: str,
    worker_path: Path,
    output_dir: Path,
    ledger_dir: Path,
    lock_path: Path,
    manifest_file: Path,
    expected_gpu_uuid: Optional[str] = TEST_GPU_UUID,
    feature_shas: Optional[Dict[str, str]] = None,
    timeout_s: int = 120,
    torch_version: Optional[str] = None,
    numpy_version: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a cryptographically consistent V5 receipt + MANDATORY frozen 4-file approval manifest."""
    tv = INSTALLED_VERSIONS["torch_version"] if torch_version is None else torch_version
    nv = INSTALLED_VERSIONS["numpy_version"] if numpy_version is None else numpy_version
    receipt: Dict[str, Any] = {
        "schema": worker.AUTH_RECEIPT_SCHEMA,
        "run_id": run_id,
        "approved_git_commit": TEST_GIT_COMMIT,
        "authorized_by": "GATE0_V5_UNIT_TEST_ONLY",
        "authorization_status": worker.AUTH_STATUS_REQUIRED,
        "synthetic_only_confirmed": True,
        "zero_real_pdb_access_confirmed": True,
        "worker_sha256": worker.sha256_file(worker_path),
        "controller_sha256": worker.sha256_file(CONTROLLER_PATH),
        "spec_sha256": worker.sha256_file(SPEC_PATH),
        "gate0_test_sha256": worker.sha256_file(TEST_PATH),
        "protenix_v2_ckpt_sha256": worker.EXPECTED_PROTENIX_V2_SHA256,
        "components_cif_sha256": worker.EXPECTED_COMPONENTS_CIF_SHA256,
        "protenix_py_realpath": os.path.realpath(worker.PROTENIX_PY),
        "expected_torch_version": tv,
        "expected_numpy_version": nv,
        "expected_5cell_feature_sha256s": dict(feature_shas or TEST_5CELL_SHAS),
        "expected_gpu_uuid": expected_gpu_uuid,
        "fixed_lock_path": str(lock_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "ledger_dir": str(ledger_dir.resolve()),
        "worker_uid": worker.NOBODY_UID,
        "worker_gid": worker.NOBODY_GID,
        "max_incremental_bytes": worker.MAX_INCREMENTAL_BYTES,
        "min_free_bytes": worker.MIN_FREE_BYTES,
        "safety_margin_bytes": worker.DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES,
        "max_post_cleanup_context_bytes": worker.DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES,
        "external_drift_tolerance_bytes": 0,
        "timeout_s": timeout_s,
    }
    if expected_gpu_uuid is not None:
        core = worker.compute_approval_manifest_core_v5(receipt)
    else:
        core = {
            "schema": worker.APPROVAL_MANIFEST_SCHEMA,
            "run_id": run_id,
            "approved_git_commit": TEST_GIT_COMMIT,
        }
    manifest_doc: Dict[str, Any] = {
        **core,
        "approved_by": "GATE0_V5_UNIT_TEST_APPROVER",
    }
    manifest_file.write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(manifest_file, 0o644)
    receipt["approval_manifest_path"] = str(manifest_file.resolve())
    receipt["approval_manifest_sha256"] = worker.sha256_file(manifest_file)
    return receipt, manifest_doc


def _make_anonymous_loop_harness(
    *,
    baseline_free_bytes: int = 70 * worker.GIB_BYTES,
    baseline_used_bytes: int = 10 * worker.GIB_BYTES,
    baseline_total_bytes: int = 80 * worker.GIB_BYTES,
    anomaly: Optional[str] = None,
    anomaly_cell_idx: int = 0,
    anomaly_stage: str = "diff_batch1",
    expected_gpu_uuid: Optional[str] = TEST_GPU_UUID,
    device_count: int = 1,
    device_name: str = "NVIDIA H800 80GB HBM3",
    device_uuid: str = TEST_BARE_UUID,
    monitor_interval_s: float = 0.01,
    initial_monitor_timeout_s: float = worker.DEFAULT_INITIAL_MONITOR_TIMEOUT_S,
    monitor_stop_join_timeout_s: float = 5.0,
    post_cleanup_self_residual_bytes: int = 0,
    external_drift_tolerance_bytes: int = worker.DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
    clean_peaks_gib: Tuple[int, ...] = (22, 42, 34, 38, 36),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Execute the REAL `worker.execute_gpu_sentinel_loop` on anonymous scalar/stub callbacks.
    Zero CUDA/GPU calls! Records exact lifecycle call order (`events`).
    """
    G = worker.GIB_BYTES
    M = worker.MIB_BYTES
    self_pid = 424242
    occ_pid = 10101
    events: List[str] = []
    block_monitor_evt = threading.Event()
    state: Dict[str, Any] = {
        "lock_held": False,
        "cleanup_count": 0,
        "reset_peak_count": 0,
        "memory_fraction_set": None,
        "current_cell_idx": -1,
        "current_stage": "pre_load",
        "cuda_allocated": 0,
        "cuda_reserved": 0,
        "cuda_peak_reserved": 0,
        "cuda_free": baseline_free_bytes,
        "smi_gpu_used": baseline_used_bytes,
        "smi_gpu_free": baseline_free_bytes,
        "smi_self_bytes": 0,
        "hide_self_in_smi": False,
        "ext_apps": [
            {
                "gpu_uuid": TEST_GPU_UUID,
                "pid": occ_pid,
                "process_name": "python /opt/gpu_occupier.py",
                "used_bytes": baseline_used_bytes,
                "cmdline": "python /opt/gpu_occupier.py",
            }
        ],
        "telemetry_broken": False,
        "ending_phase": False,
        "monitor_poll_calls": 0,
        "model_load_calls": 0,
    }
    state_lock = threading.Lock()

    @contextmanager
    def _acquire_lock() -> Iterator[Dict[str, Any]]:
        events.append("lock_acquire")
        state["lock_held"] = True
        try:
            yield {"lock_path": "/tmp/synthetic_test_v5.lock", "pid": self_pid}
        finally:
            state["lock_held"] = False
            events.append("lock_release")

    def _get_cuda_dev_info() -> Dict[str, Any]:
        events.append("cuda_device_info")
        return {
            "device_count": device_count,
            "device_name": device_name,
            "device_uuid": device_uuid,
        }

    def _query_smi_gpus() -> List[Dict[str, Any]]:
        events.append("smi_gpus")
        return [
            {
                "gpu_uuid": TEST_GPU_UUID,
                "name": "NVIDIA H800",
                "total_bytes": baseline_total_bytes,
                "used_bytes": baseline_used_bytes,
                "free_bytes": baseline_free_bytes,
            }
        ]

    def _query_smi_telemetry(gpu_uuid: str) -> Dict[str, Any]:
        if anomaly == "stuck_monitor" and threading.current_thread().name.startswith(
            "phase7-gpu-telemetry-monitor"
        ):
            with state_lock:
                state["monitor_poll_calls"] += 1
                call_n = state["monitor_poll_calls"]
            if call_n >= 2:
                block_monitor_evt.wait(timeout=0.5)
        with state_lock:
            if state["telemetry_broken"]:
                raise worker.TelemetryUnavailableError("TELEMETRY_UNAVAILABLE:simulated_smi_failure")
            apps = [dict(a) for a in state["ext_apps"]]
            if anomaly == "drift64_global" and state["smi_self_bytes"] > 0:
                apps[0] = dict(apps[0])
                apps[0]["used_bytes"] = int(apps[0]["used_bytes"]) + 64 * M
            hide_self = state["hide_self_in_smi"] or (anomaly == "no_self_global")
            if state["smi_self_bytes"] > 0 and not hide_self:
                apps.append(
                    {
                        "gpu_uuid": gpu_uuid,
                        "pid": self_pid,
                        "process_name": "python worker_v5.py",
                        "used_bytes": state["smi_self_bytes"],
                        "cmdline": "python worker_v5.py",
                    }
                )
            return {
                "queried_at_utc": "2027-01-01T00:00:00+00:00",
                "gpu_uuid": gpu_uuid,
                "gpu_name": "NVIDIA H800",
                "gpu_total_bytes": baseline_total_bytes,
                "gpu_used_bytes": state["smi_gpu_used"],
                "gpu_free_bytes": state["smi_gpu_free"],
                "apps": apps,
            }

    def _set_mem_frac(frac: float) -> None:
        events.append("set_memory_fraction")
        state["memory_fraction_set"] = frac

    def _load_model() -> Tuple[Any, float]:
        events.append("load_model")
        with state_lock:
            state["model_load_calls"] += 1
            state["cuda_allocated"] = 4 * G
            state["cuda_reserved"] = 5 * G
            state["cuda_peak_reserved"] = 5 * G
            state["cuda_free"] = baseline_free_bytes - 5 * G
            state["smi_self_bytes"] = 5 * G
            state["smi_gpu_used"] = baseline_used_bytes + 5 * G
            state["smi_gpu_free"] = baseline_free_bytes - 5 * G
        return {"synthetic_model": True}, 0.05

    def _read_cuda_mem() -> Dict[str, int]:
        with state_lock:
            return {
                "allocated_bytes": state["cuda_allocated"],
                "reserved_bytes": state["cuda_reserved"],
                "peak_reserved_bytes": state["cuda_peak_reserved"],
                "free_bytes": state["cuda_free"],
                "total_bytes": baseline_total_bytes,
            }

    def _reset_peak_mem() -> None:
        with state_lock:
            state["reset_peak_count"] += 1
            state["cuda_peak_reserved"] = state["cuda_reserved"]

    def _cleanup_cuda() -> None:
        if anomaly == "pre_cell_cleanup_exc":
            raise RuntimeError("synthetic pre_cell_cleanup failed")
        if anomaly == "final_cleanup_exc" and state["ending_phase"]:
            raise RuntimeError("synthetic final_cleanup failed")
        if anomaly == "unload_and_final_cleanup_exc" and state["ending_phase"]:
            raise RuntimeError("synthetic final_cleanup failed")
        if (
            anomaly == "post_cell_cleanup_exc"
            and state["current_cell_idx"] == anomaly_cell_idx
            and state["current_stage"] == "confidence_head"
        ):
            raise RuntimeError("synthetic post_cell_cleanup failed")
        with state_lock:
            state["cleanup_count"] += 1
            if state["cuda_allocated"] > 4 * G:
                state["cuda_allocated"] = 4 * G
                state["cuda_reserved"] = 5 * G
                state["smi_self_bytes"] = 5 * G
                state["smi_gpu_used"] = baseline_used_bytes + 5 * G
                state["smi_gpu_free"] = baseline_free_bytes - 5 * G
                state["cuda_free"] = baseline_free_bytes - 5 * G

    def _unload_model(_m: Any) -> None:
        events.append("unload_model")
        state["ending_phase"] = True
        if anomaly in ("unload_exc", "unload_and_final_cleanup_exc"):
            raise RuntimeError("synthetic unload failed")
        with state_lock:
            res_b = int(post_cleanup_self_residual_bytes)
            state["cuda_allocated"] = 0
            state["cuda_reserved"] = 0
            state["smi_self_bytes"] = res_b
            state["smi_gpu_used"] = baseline_used_bytes + res_b
            state["smi_gpu_free"] = baseline_free_bytes - res_b
            state["cuda_free"] = baseline_free_bytes - res_b

    def _run_cell(
        cell: worker.SyntheticCellSpec,
        idx: int,
        _model: Any,
        checkpoint_fn: Any,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        events.append(f"dispatch_cell:{idx}:{cell.cell_id}")
        target_peak = clean_peaks_gib[idx] * G

        for st_name in worker.REQUIRED_STAGE_CHECKPOINTS:
            with state_lock:
                state["current_cell_idx"] = idx
                state["current_stage"] = st_name
                state["cuda_allocated"] = target_peak - 2 * G
                state["cuda_reserved"] = target_peak
                state["cuda_peak_reserved"] = max(state["cuda_peak_reserved"], target_peak)
                state["smi_self_bytes"] = target_peak
                state["smi_gpu_used"] = baseline_used_bytes + target_peak
                state["smi_gpu_free"] = baseline_total_bytes - state["smi_gpu_used"]
                state["cuda_free"] = state["smi_gpu_free"]

                if anomaly is not None and idx == anomaly_cell_idx and st_name == anomaly_stage:
                    if anomaly == "peak_61gib":
                        state["cuda_reserved"] = 61 * G
                        state["cuda_peak_reserved"] = 61 * G
                        state["smi_self_bytes"] = 61 * G
                        state["smi_gpu_used"] = baseline_used_bytes + 61 * G
                        state["smi_gpu_free"] = baseline_total_bytes - state["smi_gpu_used"]
                        state["cuda_free"] = state["smi_gpu_free"]
                    elif anomaly == "free_7gib":
                        state["cuda_free"] = 7 * G
                        state["smi_gpu_free"] = 7 * G
                    elif anomaly == "no_self":
                        state["hide_self_in_smi"] = True
                    elif anomaly == "drift64":
                        state["ext_apps"] = [
                            {
                                "gpu_uuid": TEST_GPU_UUID,
                                "pid": occ_pid,
                                "process_name": "python /opt/gpu_occupier.py",
                                "used_bytes": baseline_used_bytes + 64 * M,
                                "cmdline": "python /opt/gpu_occupier.py",
                            }
                        ]
                    elif anomaly == "ext_disappeared":
                        state["ext_apps"] = []
                    elif anomaly == "ext_jump_2gib":
                        state["ext_apps"] = [
                            {
                                "gpu_uuid": TEST_GPU_UUID,
                                "pid": occ_pid,
                                "process_name": "python /opt/gpu_occupier.py",
                                "used_bytes": baseline_used_bytes + 2 * G,
                                "cmdline": "python /opt/gpu_occupier.py",
                            }
                        ]
                    elif anomaly == "ext_new_pid":
                        state["ext_apps"] = [
                            dict(state["ext_apps"][0]),
                            {
                                "gpu_uuid": TEST_GPU_UUID,
                                "pid": 90909,
                                "process_name": "python rogue_job.py",
                                "used_bytes": 2 * G,
                                "cmdline": "python rogue_job.py",
                            },
                        ]
                    elif anomaly == "telemetry_missing":
                        state["telemetry_broken"] = True
                    elif anomaly == "monitor_transient_ext_jump":
                        state["ext_apps"] = [
                            {
                                "gpu_uuid": TEST_GPU_UUID,
                                "pid": occ_pid,
                                "process_name": "python /opt/gpu_occupier.py",
                                "used_bytes": baseline_used_bytes + 64 * M,
                                "cmdline": "python /opt/gpu_occupier.py",
                            }
                        ]

            if anomaly == "oom" and idx == anomaly_cell_idx and st_name == anomaly_stage:
                raise worker.SimulatedCudaOomError("CUDA out of memory (anonymous scalar replay)")
            if anomaly == "numeric_nan" and idx == anomaly_cell_idx and st_name == anomaly_stage:
                raise worker.NumericOrIntegrityError(f"ERR_NONFINITE_TRUNK_OUTPUT:{cell.cell_id}")
            if anomaly == "monitor_transient_ext_jump" and idx == anomaly_cell_idx and st_name == anomaly_stage:
                time.sleep(0.05)
                with state_lock:
                    state["ext_apps"] = [
                        {
                            "gpu_uuid": TEST_GPU_UUID,
                            "pid": occ_pid,
                            "process_name": "python /opt/gpu_occupier.py",
                            "used_bytes": baseline_used_bytes,
                            "cmdline": "python /opt/gpu_occupier.py",
                        }
                    ]

            ckpt = checkpoint_fn(st_name)

        vram_final = ckpt["vram"]
        det = {
            "cell_id": cell.cell_id,
            "n_tokens": cell.n_tokens,
            "n_atoms": cell.n_tokens * 12,
            "n_msa_rows": cell.msa_a3m_rows + 1,
            "chunk_size": cell.expected_chunk_size,
            "unified_feature_sha256": TEST_5CELL_SHAS[cell.cell_id],
            "all_features_finite": True,
        }
        rt = {
            "cell_id": cell.cell_id,
            "status": worker.STATUS_PASS_WITHIN_CAP_BYTES,
            "n_tokens": cell.n_tokens,
            "n_atoms": cell.n_tokens * 12,
            "n_msa_rows": cell.msa_a3m_rows + 1,
            "chunk_size": cell.expected_chunk_size,
            "total_s": float(60 + idx * 20),
            "allocated_bytes": int(vram_final["allocated_bytes"]),
            "reserved_bytes": int(vram_final["reserved_bytes"]),
            "peak_reserved_bytes": int(vram_final["peak_reserved_bytes"]),
            "free_bytes": int(vram_final["free_bytes"]),
            "total_bytes": int(vram_final["total_bytes"]),
            "gpu_used_bytes": int(vram_final["gpu_used_bytes"]),
            "self_smi_bytes": int(vram_final["self_smi_bytes"]),
            "total_incremental_used_bytes": int(vram_final["total_incremental_used_bytes"]),
            "all_outputs_finite": True,
            "n_decoys_scored": 10,
        }
        return det, rt

    try:
        res = worker.execute_gpu_sentinel_loop(
            matrix=worker.SYNTHETIC_STRESS_MATRIX,
            self_pid=self_pid,
            expected_gpu_uuid=expected_gpu_uuid,
            max_incremental_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
            safety_margin_bytes=worker.DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES,
            min_required_model_headroom_bytes=worker.MIN_REQUIRED_MODEL_HEADROOM_BYTES,
            external_drift_tolerance_bytes=external_drift_tolerance_bytes,
            max_post_cleanup_context_bytes=worker.DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES,
            monitor_interval_s=monitor_interval_s,
            initial_monitor_timeout_s=initial_monitor_timeout_s,
            monitor_stop_join_timeout_s=monitor_stop_join_timeout_s,
            acquire_lock_fn=_acquire_lock,
            get_cuda_device_info_fn=_get_cuda_dev_info,
            query_smi_gpus_fn=_query_smi_gpus,
            query_smi_telemetry_fn=_query_smi_telemetry,
            set_memory_fraction_fn=_set_mem_frac,
            load_model_fn=_load_model,
            read_cuda_mem_fn=_read_cuda_mem,
            reset_peak_mem_fn=_reset_peak_mem,
            cleanup_cuda_fn=_cleanup_cuda,
            run_cell_fn=_run_cell,
            unload_model_fn=_unload_model,
        )
    finally:
        block_monitor_evt.set()
    return res, {"events": events, "state": state}


def _wrap_loop_result_as_gpu_report(
    loop_res: Dict[str, Any],
    *,
    run_id: str,
    feature_shas: Dict[str, str],
    expected_opt: int,
) -> Dict[str, Any]:
    """Wrap a REAL `execute_gpu_sentinel_loop` output dict into a complete V3 worker report."""
    feat_cells = []
    for c in loop_res["cell_summaries"]:
        c_copy = dict(c)
        c_copy["unified_feature_sha256"] = feature_shas[c["cell_id"]]
        feat_cells.append(c_copy)

    det_payload = {
        "schema": worker.WORKER_OUTPUT_SCHEMA,
        "mode": "gpu-live",
        "synthetic_only": True,
        "zero_real_pdb_access": True,
        "gpu_executed": True,
        "locked_inference_config": {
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
        },
        "fp32_deterministic_checks": {
            "deterministic_algorithms": True,
            "matmul_tf32_off": True,
            "math_sdp_on": True,
        },
        "featurized_cells": feat_cells,
    }
    det_sha = worker.canonical_json_sha256(det_payload)
    op_meta = {
        "run_id": run_id,
        "sentinel_verdict": loop_res["sentinel_verdict"],
        "exit_code": int(loop_res["exit_code"]),
        "uid": worker.NOBODY_UID,
        "euid": worker.NOBODY_UID,
        "gid": worker.NOBODY_GID,
        "egid": worker.NOBODY_GID,
        "groups": [],
        "runtime_versions": dict(INSTALLED_VERSIONS),
        "sys_flags": {
            "isolated": 1,
            "dont_write_bytecode": 1,
            "ignore_environment": 1,
            "optimize": expected_opt,
        },
        "eacces_probe": {
            "eacces_confirmed": True,
            "errno": errno.EACCES,
            "status": "EACCES_CONFIRMED",
        },
        "network_isolation": {
            "network_isolation_mechanism": (
                "prctl_no_new_privs_seccomp_bpf_block_af_inet_af_inet6_af_packet_af_vsock"
            ),
            "no_new_privs": 1,
            "seccomp_mode": 2,
            "seccomp_filters": 1,
            "af_inet_blocked": True,
            "af_inet6_blocked": True,
            "af_packet_blocked": True,
            "af_vsock_blocked": True,
            "network_isolation_verified": True,
        },
        "device_identity": loop_res["device_identity"],
        "pre_load_baseline": loop_res["pre_load_baseline"],
        "admission": loop_res["admission"],
        "initial_monitor_gate": loop_res["initial_monitor_gate"],
        "post_load_checkpoint": loop_res["post_load_checkpoint"],
        "model_load_calls": loop_res["model_load_calls"],
        "cells_dispatched": loop_res["cells_dispatched"],
        "first_failure_reason": loop_res["first_failure_reason"],
        "first_failure_cell_id": loop_res["first_failure_cell_id"],
        "first_failure_stage": loop_res["first_failure_stage"],
        "cleanup_failure_reasons": loop_res["cleanup_failure_reasons"],
        "unload_exception": loop_res["unload_exception"],
        "final_cleanup_exception": loop_res["final_cleanup_exception"],
        "last_completed_cell_id": loop_res["last_completed_cell_id"],
        "per_cell_runtime_metrics": loop_res["per_cell_runtime_metrics"],
        "job_high_water_ledger": loop_res["job_high_water_ledger"],
        "background_monitor": loop_res["background_monitor"],
        "external_coexistence_audit": loop_res["external_coexistence_audit"],
        "post_cleanup_audit": loop_res["post_cleanup_audit"],
        "safe_operating_envelope": loop_res["safe_operating_envelope"],
        "wallclock_projections": loop_res["wallclock_projections"],
    }
    return {
        "deterministic_payload": det_payload,
        "deterministic_payload_sha256": det_sha,
        "operational_metadata": op_meta,
    }


def _build_clean_synthetic_gpu_report(
    *,
    run_id: str,
    feature_shas: Dict[str, str],
    expected_opt: int,
    gpu_uuid: str = TEST_GPU_UUID,
) -> Dict[str, Any]:
    """Generate a clean V3 gpu-live report directly from a real `execute_gpu_sentinel_loop` run."""
    loop_res, _meta = _make_anonymous_loop_harness(expected_gpu_uuid=gpu_uuid)
    return _wrap_loop_result_as_gpu_report(
        loop_res, run_id=run_id, feature_shas=feature_shas, expected_opt=expected_opt
    )


class TestPhase7H800SentinelGate0V5(unittest.TestCase):
    """Gate 0 pure-CPU verification of Phase 7 Stage-1A H800 Sentinel V5."""

    # ------------------------------------------------------------------
    # TEST 1: Exact 1-byte VRAM boundaries, self-attribution, zero-drift, & UUID checks
    # ------------------------------------------------------------------
    def test_01_exact_1byte_vram_self_attribution_zero_drift_and_admission(self) -> None:
        G = worker.GIB_BYTES
        M = worker.MIB_BYTES

        # Exact 60 GiB / 8 GiB with positive self_smi_bytes -> PASS
        r_exact = worker.evaluate_vram_guard_bytes(
            allocated_bytes=52 * G,
            reserved_bytes=worker.MAX_INCREMENTAL_BYTES,
            peak_reserved_bytes=worker.MAX_INCREMENTAL_BYTES,
            free_bytes=worker.MIN_FREE_BYTES,
            total_bytes=80 * G,
            gpu_used_bytes=worker.MAX_INCREMENTAL_BYTES,
            self_smi_bytes=worker.MAX_INCREMENTAL_BYTES,
            baseline_used_bytes=0,
            effective_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            hard_incremental_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertTrue(r_exact["passed"])
        self.assertTrue(r_exact["self_attribution_ok"])
        self.assertEqual(r_exact["peak_reserved_bytes"], 64_424_509_440)
        self.assertEqual(r_exact["free_bytes"], 8_589_934_592)
        self.assertIs(type(r_exact["peak_reserved_bytes"]), int)

        # 60 GiB + 1 byte -> FAIL
        r_hi1 = worker.evaluate_vram_guard_bytes(
            allocated_bytes=52 * G,
            reserved_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
            peak_reserved_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
            free_bytes=12 * G,
            total_bytes=80 * G,
            gpu_used_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
            self_smi_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
            baseline_used_bytes=0,
            effective_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            hard_incremental_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertFalse(r_hi1["passed"])
        self.assertIn("PEAK_RESERVED_EXCEEDED_CAP_BYTES", r_hi1["breach_reasons"])

        # 8 GiB - 1 byte -> FAIL
        r_lo1 = worker.evaluate_vram_guard_bytes(
            allocated_bytes=45 * G,
            reserved_bytes=50 * G,
            peak_reserved_bytes=50 * G,
            free_bytes=worker.MIN_FREE_BYTES - 1,
            total_bytes=80 * G,
            gpu_used_bytes=72 * G + 1,
            self_smi_bytes=50 * G,
            baseline_used_bytes=0,
            effective_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            hard_incremental_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertFalse(r_lo1["passed"])
        self.assertIn("FREE_VRAM_BELOW_MIN_FREE_BYTES", r_lo1["breach_reasons"])

        # Missing self_smi_bytes when allocated_bytes > 0 -> NEVER coerced to 0, FAILS!
        r_unattr = worker.evaluate_vram_guard_bytes(
            allocated_bytes=4 * G,
            reserved_bytes=5 * G,
            peak_reserved_bytes=5 * G,
            free_bytes=60 * G,
            total_bytes=80 * G,
            gpu_used_bytes=15 * G,
            self_smi_bytes=None,
            baseline_used_bytes=10 * G,
            effective_cap_bytes=58 * G,
            hard_incremental_cap_bytes=60 * G,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertFalse(r_unattr["passed"])
        self.assertIsNone(r_unattr["self_smi_bytes"])
        self.assertFalse(r_unattr["self_attribution_ok"])
        self.assertIn("SELF_GPU_TELEMETRY_UNATTRIBUTED", r_unattr["breach_reasons"])

        # Explicit zero-allocation baseline exception (allocated==0, reserved==0, self_smi==None) -> PASS
        r_zero_exc = worker.evaluate_vram_guard_bytes(
            allocated_bytes=0,
            reserved_bytes=0,
            peak_reserved_bytes=0,
            free_bytes=70 * G,
            total_bytes=80 * G,
            gpu_used_bytes=10 * G,
            self_smi_bytes=None,
            baseline_used_bytes=10 * G,
            effective_cap_bytes=58 * G,
            hard_incremental_cap_bytes=60 * G,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertTrue(r_zero_exc["passed"])
        self.assertTrue(r_zero_exc["self_attribution_ok"])
        self.assertTrue(r_zero_exc["self_attribution_zero_alloc_exception"])

        # Strict zero-change external coexistence (default tolerance == 0; +1 B and +64 MiB BOTH fail!)
        self.assertEqual(worker.DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES, 0)
        init_apps = [{"gpu_uuid": TEST_GPU_UUID, "pid": 1001, "process_name": "occ", "used_bytes": 10 * G}]
        curr_plus1 = [
            {"gpu_uuid": TEST_GPU_UUID, "pid": 1001, "process_name": "occ", "used_bytes": 10 * G + 1},
            {"gpu_uuid": TEST_GPU_UUID, "pid": 2002, "process_name": "self", "used_bytes": 5 * G},
        ]
        curr_plus64m = [
            {"gpu_uuid": TEST_GPU_UUID, "pid": 1001, "process_name": "occ", "used_bytes": 10 * G + 64 * M},
            {"gpu_uuid": TEST_GPU_UUID, "pid": 2002, "process_name": "self", "used_bytes": 5 * G},
        ]
        for bad_curr in (curr_plus1, curr_plus64m):
            occ = worker.evaluate_external_gpu_coexistence(
                initial_apps=init_apps,
                current_apps=bad_curr,
                self_pid=2002,
                target_gpu_uuid=TEST_GPU_UUID,
                require_self_present=True,
            )
            self.assertFalse(occ["external_non_interference_ok"])
            self.assertFalse(occ["zero_external_drift_proven"])
            self.assertIn("EXTERNAL_GPU_MEMORY_CHANGED", occ["external_violations"])

        # Missing self_pid with require_self_present=True -> self_smi_bytes is None, fails!
        occ_noself = worker.evaluate_external_gpu_coexistence(
            initial_apps=init_apps,
            current_apps=init_apps,
            self_pid=2002,
            target_gpu_uuid=TEST_GPU_UUID,
            require_self_present=True,
        )
        self.assertIsNone(occ_noself["self_smi_bytes"])
        self.assertFalse(occ_noself["self_attribution_ok"])
        self.assertIn("SELF_GPU_TELEMETRY_UNATTRIBUTED", occ_noself["violations"])

        # Pre-load admission & mandatory non-null expected_gpu_uuid
        adm_ok = worker.compute_preload_admission(
            baseline_total_bytes=80 * G,
            baseline_used_bytes=10 * G,
            baseline_free_bytes=70 * G,
        )
        self.assertTrue(adm_ok["admitted"])
        self.assertEqual(adm_ok["hard_incremental_cap_bytes"], 60 * G)
        self.assertEqual(adm_ok["effective_total_incremental_cap_bytes"], 58 * G)

        smi_ok = worker.parse_nvidia_smi_gpu_query(
            f"{TEST_GPU_UUID}, NVIDIA H800, 81559, 10240, 71319\n"
        )
        with self.assertRaises(worker.SentinelStopError):
            worker.verify_single_h800_device_and_uuid(
                device_info={"device_count": 1, "device_name": "NVIDIA H800", "device_uuid": TEST_BARE_UUID},
                smi_gpus=smi_ok,
                expected_gpu_uuid=None,
            )

    # ------------------------------------------------------------------
    # TEST 2: 40/40 stop-on-first-anomaly + ALL Dfinal/Dmore lifecycle, cleanup,
    #         self-attribution, zero-drift, and monitor exit regressions
    # ------------------------------------------------------------------
    def test_02_anonymous_gpu_loop_40of40_and_all_v3_dfinal_dmore_regressions(self) -> None:
        G = worker.GIB_BYTES
        M = worker.MIB_BYTES

        # (A) Full 40/40 matrix (8 anomaly types x 5 cell positions)
        matrix_cases = [
            ("peak_61gib", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("free_7gib", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("oom", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("ext_disappeared", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("ext_jump_2gib", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("ext_new_pid", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("telemetry_missing", worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION),
            ("numeric_nan", worker.EXIT_NUMERIC_OR_INTEGRITY),
        ]
        for anomaly_key, expected_rc in matrix_cases:
            for idx in range(5):
                res, meta = _make_anonymous_loop_harness(anomaly=anomaly_key, anomaly_cell_idx=idx)
                env = res["safe_operating_envelope"]
                self.assertEqual(res["sentinel_verdict"], "FAILED", msg=f"{anomaly_key}@{idx}")
                self.assertEqual(res["exit_code"], expected_rc, msg=f"{anomaly_key}@{idx}")
                self.assertEqual(res["cells_dispatched"], idx + 1, msg=f"{anomaly_key}@{idx}")
                self.assertEqual(
                    res["first_failure_cell_id"], worker.SYNTHETIC_CELL_IDS[idx], msg=f"{anomaly_key}@{idx}"
                )
                self.assertEqual(
                    env["observed_completed_cells"], list(worker.SYNTHETIC_CELL_IDS[:idx]), msg=f"{anomaly_key}@{idx}"
                )
                self.assertEqual(
                    env["not_run_cell_ids"], list(worker.SYNTHETIC_CELL_IDS[idx + 1 :]), msg=f"{anomaly_key}@{idx}"
                )
                self.assertFalse(env["continuous_upper_bound_claimed"])
                self.assertTrue(env["extrapolation_across_failure_forbidden"])
                self.assertEqual(meta["events"][-1], "lock_release")
                self.assertFalse(meta["state"]["lock_held"])

        # (B) Clean control: PASS, rc=0, monitor exited cleanly with per-phase coverage, cleanup_verified_ok=True
        res_ok, meta_ok = _make_anonymous_loop_harness(anomaly=None)
        self.assertEqual(res_ok["sentinel_verdict"], "PASS")
        self.assertEqual(res_ok["exit_code"], worker.EXIT_OK)
        self.assertEqual(res_ok["model_load_calls"], 1)
        self.assertEqual(res_ok["cells_dispatched"], 5)
        self.assertEqual(res_ok["cleanup_failure_reasons"], [])
        self.assertIsNone(res_ok["unload_exception"])
        self.assertIsNone(res_ok["final_cleanup_exception"])
        self.assertTrue(res_ok["initial_monitor_gate"]["gate_passed"])
        self.assertTrue(res_ok["initial_monitor_gate"]["checked_before_model_load"])
        self.assertTrue(res_ok["post_cleanup_audit"]["cleanup_verified_ok"])
        self.assertEqual(res_ok["post_cleanup_audit"]["self_smi_bytes"], 0)
        mon_ok = res_ok["background_monitor"]
        self.assertTrue(mon_ok["monitor_thread_exited_cleanly"])
        self.assertGreaterEqual(mon_ok["pre_load_sample_count"], 1)
        self.assertGreaterEqual(mon_ok["active_phase_sample_count"], 1)
        self.assertGreaterEqual(mon_ok["post_cleanup_sample_count"], 1)
        self.assertEqual(mon_ok["active_self_missing_count"], 0)
        self.assertEqual(
            mon_ok["valid_sample_count"],
            mon_ok["pre_load_sample_count"]
            + mon_ok["active_phase_sample_count"]
            + mon_ok["post_cleanup_sample_count"],
        )
        self.assertGreaterEqual(mon_ok["valid_sample_count"], 3)
        self.assertEqual(mon_ok["telemetry_error_count"], 0)
        self.assertTrue(mon_ok["discrete_polling_samples_not_continuous_peak"])
        self.assertTrue(bool(mon_ok["first_valid_sample_utc"]))
        self.assertTrue(bool(mon_ok["last_valid_sample_utc"]))
        self.assertEqual(res_ok["job_high_water_ledger"]["job_peak_reserved_bytes"], 42 * G)
        self.assertLess(meta_ok["events"].index("lock_acquire"), meta_ok["events"].index("cuda_device_info"))
        self.assertLess(meta_ok["events"].index("set_memory_fraction"), meta_ok["events"].index("load_model"))

        # (C) Bounded 512 MiB CUDA driver context floor at post-cleanup (<= 1 GiB, PyTorch zero) -> PASS
        res_ctx_ok, _ = _make_anonymous_loop_harness(
            anomaly=None, post_cleanup_self_residual_bytes=512 * M
        )
        self.assertEqual(res_ctx_ok["sentinel_verdict"], "PASS")
        self.assertEqual(res_ctx_ok["exit_code"], worker.EXIT_OK)
        self.assertTrue(res_ctx_ok["post_cleanup_audit"]["cleanup_verified_ok"])
        self.assertEqual(res_ctx_ok["post_cleanup_audit"]["post_self_smi_bytes"], 512 * M)

        # (D) 5 GiB residual self-allocation at post-cleanup (> 1 GiB floor, even with zero exception!) -> FAILED, rc=2
        res_5gib, _ = _make_anonymous_loop_harness(
            anomaly=None, post_cleanup_self_residual_bytes=5 * G
        )
        self.assertEqual(res_5gib["sentinel_verdict"], "FAILED")
        self.assertEqual(res_5gib["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertFalse(res_5gib["post_cleanup_audit"]["cleanup_verified_ok"])
        self.assertEqual(res_5gib["post_cleanup_audit"]["post_self_smi_bytes"], 5 * G)
        self.assertTrue(
            any("POST_CLEANUP_SELF_RESIDUAL_EXCEEDS_CONTEXT_FLOOR" in r for r in res_5gib["cleanup_failure_reasons"])
        )

        # (E) Dfinal `unload` exception -> FAILED, cleanup_verified_ok=False, rc=2, unload_exception recorded
        res_unload, _ = _make_anonymous_loop_harness(anomaly="unload_exc")
        self.assertEqual(res_unload["sentinel_verdict"], "FAILED")
        self.assertEqual(res_unload["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertFalse(res_unload["post_cleanup_audit"]["cleanup_verified_ok"])
        self.assertIsNotNone(res_unload["unload_exception"])
        self.assertTrue(any("UNLOAD_MODEL_FAILED" in r for r in res_unload["cleanup_failure_reasons"]))

        # (F) `final_cleanup` exception -> FAILED, cleanup_verified_ok=False, rc=2
        res_fcln, _ = _make_anonymous_loop_harness(anomaly="final_cleanup_exc")
        self.assertEqual(res_fcln["sentinel_verdict"], "FAILED")
        self.assertEqual(res_fcln["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertFalse(res_fcln["post_cleanup_audit"]["cleanup_verified_ok"])
        self.assertIsNotNone(res_fcln["final_cleanup_exception"])
        self.assertTrue(any("FINAL_CLEANUP_FAILED" in r for r in res_fcln["cleanup_failure_reasons"]))

        # (G) Dfinal `cleanup` (unload + final_cleanup both fail) -> FAILED, cleanup_verified_ok=False, rc=2
        res_both, _ = _make_anonymous_loop_harness(anomaly="unload_and_final_cleanup_exc")
        self.assertEqual(res_both["sentinel_verdict"], "FAILED")
        self.assertEqual(res_both["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertFalse(res_both["post_cleanup_audit"]["cleanup_verified_ok"])
        self.assertIsNotNone(res_both["unload_exception"])
        self.assertIsNotNone(res_both["final_cleanup_exception"])

        # (H) Dmore1 `pre_cell_cleanup` exception -> structured FAILED (NO uncaught exception!), rc=2, Cells 2-5 NOT_RUN!
        res_dmore, _ = _make_anonymous_loop_harness(anomaly="pre_cell_cleanup_exc")
        self.assertEqual(res_dmore["sentinel_verdict"], "FAILED")
        self.assertEqual(res_dmore["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_dmore["cells_dispatched"], 1)
        self.assertEqual(res_dmore["first_failure_cell_id"], "SYN_512_STD")
        self.assertEqual(res_dmore["first_failure_stage"], "pre_cell_cleanup")
        self.assertIn("PRE_CELL_CLEANUP_FAILED", str(res_dmore["first_failure_reason"]))
        self.assertEqual(
            res_dmore["safe_operating_envelope"]["not_run_cell_ids"],
            ["SYN_700_LO", "SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
        )
        # Secondary cleanup failure in finally did NOT overwrite primary pre_cell_cleanup failure!
        self.assertGreaterEqual(len(res_dmore["cleanup_failure_reasons"]), 1)

        # (I) `post_cell_cleanup` exception on Cell 2 -> structured FAILED, rc=2, Cells 3-5 NOT_RUN!
        res_pcc, _ = _make_anonymous_loop_harness(anomaly="post_cell_cleanup_exc", anomaly_cell_idx=1)
        self.assertEqual(res_pcc["sentinel_verdict"], "FAILED")
        self.assertEqual(res_pcc["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_pcc["cells_dispatched"], 2)
        self.assertEqual(res_pcc["first_failure_cell_id"], "SYN_700_LO")
        self.assertEqual(res_pcc["first_failure_stage"], "post_cell_cleanup")
        self.assertEqual(
            res_pcc["safe_operating_envelope"]["not_run_cell_ids"],
            ["SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
        )

        # (J) Dfinal `no_self`: missing self_pid at post_load AND at Cell 1 -> FAILED, rc=2!
        # In V5, active-phase background monitor syncs immediately after load_model_fn, so
        # global missing self_pid is caught even before foreground post_load checkpoint!
        res_noself_global, _ = _make_anonymous_loop_harness(anomaly="no_self_global")
        self.assertEqual(res_noself_global["sentinel_verdict"], "FAILED")
        self.assertEqual(res_noself_global["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_noself_global["cells_dispatched"], 0)
        self.assertEqual(
            res_noself_global["first_failure_reason"],
            "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED",
        )

        res_noself_c1, _ = _make_anonymous_loop_harness(anomaly="no_self", anomaly_cell_idx=0)
        self.assertEqual(res_noself_c1["sentinel_verdict"], "FAILED")
        self.assertEqual(res_noself_c1["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_noself_c1["cells_dispatched"], 1)
        self.assertEqual(res_noself_c1["first_failure_cell_id"], "SYN_512_STD")
        self.assertIn(
            res_noself_c1["first_failure_reason"],
            ("SELF_GPU_TELEMETRY_UNATTRIBUTED", "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED"),
        )
        self.assertEqual(
            res_noself_c1["safe_operating_envelope"]["not_run_cell_ids"],
            ["SYN_700_LO", "SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
        )

        # (K) Dfinal `drift64` (+64 MiB under default tolerance=0) at post_load AND Cell 1 -> FAILED, rc=2!
        res_drift_global, _ = _make_anonymous_loop_harness(anomaly="drift64_global")
        self.assertEqual(res_drift_global["sentinel_verdict"], "FAILED")
        self.assertEqual(res_drift_global["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_drift_global["first_failure_reason"], "EXTERNAL_GPU_MEMORY_CHANGED")

        res_drift_c1, _ = _make_anonymous_loop_harness(anomaly="drift64", anomaly_cell_idx=0)
        self.assertEqual(res_drift_c1["sentinel_verdict"], "FAILED")
        self.assertEqual(res_drift_c1["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_drift_c1["cells_dispatched"], 1)
        self.assertEqual(res_drift_c1["first_failure_cell_id"], "SYN_512_STD")
        self.assertEqual(res_drift_c1["first_failure_reason"], "EXTERNAL_GPU_MEMORY_CHANGED")
        self.assertEqual(
            res_drift_c1["safe_operating_envelope"]["not_run_cell_ids"],
            ["SYN_700_LO", "SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
        )

        # (L) Monitor fail-to-exit (`stuck_monitor`) -> monitor_thread_exited_cleanly=False, FAILED, rc=2!
        res_stuck, _ = _make_anonymous_loop_harness(
            anomaly="stuck_monitor", monitor_interval_s=0.005, monitor_stop_join_timeout_s=0.03
        )
        self.assertEqual(res_stuck["sentinel_verdict"], "FAILED")
        self.assertEqual(res_stuck["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertFalse(res_stuck["background_monitor"]["monitor_thread_exited_cleanly"])
        self.assertTrue(
            any("MONITOR_THREAD_FAILED_TO_EXIT" in r for r in res_stuck["cleanup_failure_reasons"])
        )

        # (M) Pre-load admission rejection -> 0 cells dispatched, model NEVER loaded, all 5 NOT_RUN
        res_adm, meta_adm = _make_anonymous_loop_harness(
            baseline_free_bytes=10 * G, baseline_used_bytes=70 * G
        )
        self.assertEqual(res_adm["sentinel_verdict"], "FAILED")
        self.assertEqual(res_adm["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_adm["cells_dispatched"], 0)
        self.assertFalse(res_adm["model_loaded"])
        self.assertNotIn("load_model", meta_adm["events"])
        self.assertEqual(res_adm["first_failure_reason"], "ADMISSION_INSUFFICIENT_FREE_VRAM")

        # (N) Background monitor catches transient +64 MiB external drift between checkpoints
        res_mon, _ = _make_anonymous_loop_harness(
            anomaly="monitor_transient_ext_jump", anomaly_cell_idx=0, monitor_interval_s=0.005
        )
        self.assertEqual(res_mon["sentinel_verdict"], "FAILED")
        self.assertEqual(res_mon["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_mon["first_failure_reason"], "EXTERNAL_GPU_MEMORY_CHANGED")
        self.assertIsNotNone(res_mon["background_monitor"]["external_violation"])

    # ------------------------------------------------------------------
    # TEST 2B: Codex #1 §465.2 #1 & #2 closures (Pre-load initial monitor gate +
    #          exact Dtime.py clean/gap/gap_mid_cell active-phase self-attribution)
    # ------------------------------------------------------------------
    def test_02b_v5_initial_monitor_gate_and_dtime_active_self_attribution(self) -> None:
        G = worker.GIB_BYTES
        expected_opt = 1 if not __debug__ else 0
        main_thread = threading.current_thread()
        orig_loop = worker.execute_gpu_sentinel_loop

        def _run_dtime_case(case: str) -> Tuple[Dict[str, Any], Dict[str, Any], List[str], bool]:
            obs = threading.Event()
            pre = threading.Event()
            mid_cell_active = threading.Event()
            order: List[str] = []
            load_calls = {"count": 0}
            active_bg_polls = {"count": 0}
            cuda_reads = {"count": 0}

            def _inject(**kw: Any) -> Dict[str, Any]:
                query = kw["query_smi_telemetry_fn"]
                load = kw["load_model_fn"]
                cell = kw["run_cell_fn"]
                read_cuda = kw["read_cuda_mem_fn"]

                def _telemetry(uuid: str) -> Dict[str, Any]:
                    rec = query(uuid)
                    if threading.current_thread() is main_thread:
                        return rec
                    if not pre.is_set():
                        pre.set()
                        order.append("initial_monitor")
                        if case == "initial_low":
                            rec["gpu_free_bytes"] = 7 * G
                        elif case == "initial_free_drop_unattributed":
                            # 15 GiB dropped unattributably from 70 GiB while compute-apps unchanged!
                            rec["gpu_free_bytes"] = 15 * G
                        elif case == "initial_error":
                            raise worker.TelemetryUnavailableError("fixture only")
                        elif case == "initial_timeout":
                            time.sleep(0.15)
                        return rec
                    if any(x["pid"] == kw["self_pid"] for x in rec["apps"]):
                        active_bg_polls["count"] += 1
                        if case == "gap":
                            rec["apps"] = [x for x in rec["apps"] if x["pid"] != kw["self_pid"]]
                            obs.set()
                        elif case == "gap_mid_cell":
                            if mid_cell_active.is_set():
                                rec["apps"] = [x for x in rec["apps"] if x["pid"] != kw["self_pid"]]
                                obs.set()
                        else:
                            obs.set()
                    return rec

                def _read_cuda_wrap() -> Dict[str, int]:
                    cuda_reads["count"] += 1
                    rec = read_cuda()
                    # On the post-initial-monitor pre-load CUDA query (2nd call), tighten CUDA free to 15 GiB
                    # while nvidia-smi remains unchanged -> synchronized cap = 5 GiB < 12 GiB headroom!
                    if case == "initial_cuda_low_headroom" and cuda_reads["count"] >= 2:
                        rec = dict(rec)
                        rec["free_bytes"] = 15 * G
                    return rec

                def _loadwrap() -> Tuple[Any, float]:
                    load_calls["count"] += 1
                    order.append("load")
                    return load()

                def _cellwrap(spec: Any, idx: int, model: Any, ckpt_fn: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
                    if case in ("clean", "gap") and not obs.wait(2.0):
                        raise RuntimeError("no active sample")
                    if case == "gap_mid_cell" and idx == 1:
                        mid_cell_active.set()
                        if not obs.wait(2.0):
                            raise RuntimeError("no mid-cell active gap sample")
                    return cell(spec, idx, model, ckpt_fn)

                kw.update(
                    query_smi_telemetry_fn=_telemetry,
                    read_cuda_mem_fn=_read_cuda_wrap,
                    load_model_fn=_loadwrap,
                    run_cell_fn=_cellwrap,
                )
                return orig_loop(**kw)

            worker.execute_gpu_sentinel_loop = _inject
            try:
                timeout_arg = 0.04 if case == "initial_timeout" else worker.DEFAULT_INITIAL_MONITOR_TIMEOUT_S
                res, meta = _make_anonymous_loop_harness(
                    monitor_interval_s=0.01,
                    initial_monitor_timeout_s=timeout_arg,
                    monitor_stop_join_timeout_s=5.0,
                )
            finally:
                worker.execute_gpu_sentinel_loop = orig_loop
            meta["load_calls"] = load_calls["count"]
            return res, meta, order, obs.is_set()

        # (A) Closure #1 (`§465.2 #1` + `§467.2`): ALL pre-load initial monitor failures MUST stop
        #     BEFORE `set_memory_fraction_fn` AND BEFORE `load_model_fn`!
        for init_case in (
            "initial_low",
            "initial_free_drop_unattributed",
            "initial_cuda_low_headroom",
            "initial_error",
            "initial_timeout",
        ):
            res, meta, order, _obs = _run_dtime_case(init_case)
            self.assertEqual(meta["load_calls"], 0, msg=f"{init_case}: load_model_fn called!")
            self.assertEqual(res["model_load_calls"], 0, msg=f"{init_case}")
            self.assertFalse(res["model_loaded"], msg=f"{init_case}")
            self.assertNotIn("load", order, msg=f"{init_case}: order={order}")
            self.assertNotIn("load_model", meta["events"], msg=f"{init_case}")
            self.assertNotIn("set_memory_fraction", meta["events"], msg=f"{init_case}")
            self.assertEqual(res["admission"]["allocator_cap_calls"], 0, msg=f"{init_case}")
            self.assertIsNone(res["admission"]["applied_memory_fraction"], msg=f"{init_case}")
            self.assertEqual(res["cells_dispatched"], 0, msg=f"{init_case}")
            self.assertEqual(
                res["safe_operating_envelope"]["not_run_cell_ids"],
                list(worker.SYNTHETIC_CELL_IDS),
                msg=f"{init_case}",
            )
            self.assertEqual(res["sentinel_verdict"], "FAILED", msg=f"{init_case}")
            self.assertEqual(res["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION, msg=f"{init_case}")
            self.assertFalse(res["initial_monitor_gate"]["gate_passed"], msg=f"{init_case}")
            self.assertTrue(res["background_monitor"]["monitor_thread_exited_cleanly"], msg=f"{init_case}")
            self.assertTrue(res["post_cleanup_audit"]["cleanup_verified_ok"], msg=f"{init_case}")
            self.assertEqual(meta["events"][-1], "lock_release", msg=f"{init_case}")
            if init_case == "initial_timeout":
                self.assertEqual(res["first_failure_reason"], "INITIAL_MONITOR_SAMPLE_TIMEOUT")
                self.assertFalse(res["initial_monitor_gate"]["initial_sample_received"])
                self.assertTrue(res["initial_monitor_gate"]["initial_sample_timed_out"])
            elif init_case == "initial_error":
                self.assertEqual(res["first_failure_reason"], "TELEMETRY_UNAVAILABLE")
            elif init_case == "initial_low":
                self.assertEqual(res["first_failure_reason"], "FREE_VRAM_BELOW_MIN_FREE_BYTES")
            elif init_case == "initial_free_drop_unattributed":
                self.assertEqual(
                    res["first_failure_reason"],
                    "UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD",
                )
            elif init_case == "initial_cuda_low_headroom":
                self.assertEqual(
                    res["first_failure_reason"], "INITIAL_MONITOR_INSUFFICIENT_HEADROOM"
                )

        # (B) Closure #2 (`§465.2 #2`): Exact Dtime.py `clean` vs `gap` + `gap_mid_cell`
        with _make_traversable_tmpdir("phase7_v5_dtime_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            # B1: `clean` passes BOTH loop AND verify_worker_report_deep
            res_clean, meta_clean, order_clean, obs_clean = _run_dtime_case("clean")
            self.assertTrue(obs_clean)
            self.assertEqual(order_clean, ["initial_monitor", "load"])
            self.assertEqual(meta_clean["load_calls"], 1)
            self.assertEqual(res_clean["sentinel_verdict"], "PASS")
            self.assertEqual(res_clean["exit_code"], worker.EXIT_OK)
            self.assertEqual(res_clean["cells_dispatched"], 5)
            mon_c = res_clean["background_monitor"]
            self.assertGreaterEqual(mon_c["pre_load_sample_count"], 1)
            self.assertGreaterEqual(mon_c["active_phase_sample_count"], 1)
            self.assertGreaterEqual(mon_c["post_cleanup_sample_count"], 1)
            self.assertEqual(mon_c["active_self_missing_count"], 0)
            self.assertEqual(mon_c["telemetry_error_count"], 0)
            self.assertTrue(mon_c["discrete_polling_samples_not_continuous_peak"])

            rep_clean = _wrap_loop_result_as_gpu_report(
                res_clean, run_id="DTIME_CLEAN", feature_shas=TEST_5CELL_SHAS, expected_opt=expected_opt
            )
            p_clean = tmp_path / "clean.json"
            p_clean.write_text(json.dumps(rep_clean, indent=2), encoding="utf-8")
            dv_clean = controller.verify_worker_report_deep(
                report_path=p_clean,
                expected_mode="gpu-live",
                expected_run_id="DTIME_CLEAN",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_clean["verified"], msg=f"Dtime clean rejected: {dv_clean}")

            # B2: `gap` (active background monitor missing self_pid, foreground normal) -> FAILED + verified=False!
            res_gap, _meta_gap, order_gap, obs_gap = _run_dtime_case("gap")
            self.assertTrue(obs_gap)
            self.assertEqual(order_gap, ["initial_monitor", "load"])
            self.assertEqual(res_gap["sentinel_verdict"], "FAILED")
            self.assertEqual(res_gap["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
            self.assertEqual(
                res_gap["first_failure_reason"], "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED"
            )
            mon_g = res_gap["background_monitor"]
            self.assertGreaterEqual(mon_g["active_self_missing_count"], 1)
            self.assertGreaterEqual(mon_g["telemetry_error_count"], 1)
            self.assertIsNotNone(mon_g["vram_violation"])
            self.assertEqual(
                mon_g["vram_violation"]["reason"], "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED"
            )
            self.assertTrue(mon_g["monitor_thread_exited_cleanly"])
            self.assertTrue(res_gap["post_cleanup_audit"]["cleanup_verified_ok"])

            rep_gap = _wrap_loop_result_as_gpu_report(
                res_gap, run_id="DTIME_GAP", feature_shas=TEST_5CELL_SHAS, expected_opt=expected_opt
            )
            p_gap = tmp_path / "gap.json"
            p_gap.write_text(json.dumps(rep_gap, indent=2), encoding="utf-8")
            dv_gap = controller.verify_worker_report_deep(
                report_path=p_gap,
                expected_mode="gpu-live",
                expected_run_id="DTIME_GAP",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertFalse(dv_gap["verified"], msg=f"Dtime gap unexpectedly verified: {dv_gap}")
            self.assertTrue(
                any("MONITOR_ACTIVE_SELF_MISSING_COUNT_NONZERO" in e for e in dv_gap["errors"]),
                msg=f"Missing active_self_missing error: {dv_gap['errors']}",
            )

            # B3: `gap_mid_cell` (clean active sample after load, then Cell 2 background sample misses self_pid)
            res_mid, _meta_mid, _order_mid, obs_mid = _run_dtime_case("gap_mid_cell")
            self.assertTrue(obs_mid)
            self.assertEqual(res_mid["sentinel_verdict"], "FAILED")
            self.assertEqual(res_mid["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
            self.assertEqual(
                res_mid["first_failure_reason"], "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED"
            )
            self.assertEqual(res_mid["cells_dispatched"], 2)
            self.assertEqual(
                res_mid["safe_operating_envelope"]["not_run_cell_ids"],
                ["SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
            )
            self.assertGreaterEqual(res_mid["background_monitor"]["active_phase_sample_count"], 1)
            self.assertGreaterEqual(res_mid["background_monitor"]["active_self_missing_count"], 1)
            self.assertGreaterEqual(res_mid["background_monitor"]["telemetry_error_count"], 1)

            rep_mid = _wrap_loop_result_as_gpu_report(
                res_mid, run_id="DTIME_GAP_MID", feature_shas=TEST_5CELL_SHAS, expected_opt=expected_opt
            )
            p_mid = tmp_path / "gap_mid.json"
            p_mid.write_text(json.dumps(rep_mid, indent=2), encoding="utf-8")
            dv_mid = controller.verify_worker_report_deep(
                report_path=p_mid,
                expected_mode="gpu-live",
                expected_run_id="DTIME_GAP_MID",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertFalse(dv_mid["verified"])

    # ------------------------------------------------------------------
    # TEST 2C: Codex #1 §467.2 (`Dcap.py`) closure — Exact Pre-Load Whole-GPU
    #          Reconciliation + Strictly Non-Increasing Synchronized Cap across
    #          Allocator, Monitor, Checkpoints, & Parent Verification
    # ------------------------------------------------------------------
    def test_02c_dcap_unattributed_change_and_synchronized_cap(self) -> None:
        G = worker.GIB_BYTES
        expected_opt = 1 if not __debug__ else 0
        orig_loop = worker.execute_gpu_sentinel_loop

        # (1) Exact Dcap.py replay: delta = 22 GiB unattributed whole-GPU jump at initial monitor
        #     -> 0 loads, 0 cells, 0 allocator calls, UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD!
        def _run_dcap(delta_gib: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[float], List[int]]:
            allocator_calls: List[float] = []
            active = threading.Event()
            history: List[int] = []

            def _inject(**kw: Any) -> Dict[str, Any]:
                get = kw["query_smi_telemetry_fn"]
                lim = kw["set_memory_fraction_fn"]
                read = kw["read_cuda_mem_fn"]

                def _query(u: str) -> Dict[str, Any]:
                    rec = get(u)
                    if threading.current_thread() is not threading.main_thread():
                        active.set()
                    if active.is_set():
                        rec["gpu_used_bytes"] += delta_gib * G
                        rec["gpu_free_bytes"] -= delta_gib * G
                        history.append(rec["gpu_free_bytes"])
                    return rec

                def _mem() -> Dict[str, int]:
                    rec = read()
                    if active.is_set():
                        rec["free_bytes"] -= delta_gib * G
                    return rec

                def _set_frac(x: float) -> None:
                    allocator_calls.append(float(x))
                    return lim(x)

                kw.update(
                    query_smi_telemetry_fn=_query,
                    read_cuda_mem_fn=_mem,
                    set_memory_fraction_fn=_set_frac,
                )
                return orig_loop(**kw)

            worker.execute_gpu_sentinel_loop = _inject
            try:
                res, meta = _make_anonymous_loop_harness(monitor_interval_s=0.01)
            finally:
                worker.execute_gpu_sentinel_loop = orig_loop
            return res, meta, allocator_calls, history

        res_22, meta_22, alloc_22, hist_22 = _run_dcap(22)
        self.assertEqual(res_22["model_load_calls"], 0)
        self.assertFalse(res_22["model_loaded"])
        self.assertEqual(res_22["cells_dispatched"], 0)
        self.assertEqual(alloc_22, [])
        self.assertNotIn("set_memory_fraction", meta_22["events"])
        self.assertNotIn("load_model", meta_22["events"])
        self.assertEqual(
            res_22["first_failure_reason"],
            "UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD",
        )
        self.assertEqual(res_22["sentinel_verdict"], "FAILED")
        self.assertEqual(res_22["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(
            res_22["safe_operating_envelope"]["not_run_cell_ids"],
            list(worker.SYNTHETIC_CELL_IDS),
        )
        self.assertEqual(res_22["admission"]["allocator_cap_calls"], 0)
        self.assertIsNone(res_22["admission"]["applied_memory_fraction"])
        self.assertFalse(res_22["admission"]["allocator_cap_set_after_initial_monitor"])
        img_22 = res_22["initial_monitor_gate"]
        self.assertEqual(img_22["initial_gpu_free_bytes"], 48 * G)
        self.assertEqual(img_22["initial_effective_headroom_bytes"], 38 * G)
        self.assertEqual(img_22["init_gpu_used_delta_bytes"], 22 * G)
        self.assertEqual(img_22["init_gpu_free_delta_bytes"], -22 * G)
        self.assertEqual(img_22["init_unattributed_delta_bytes"], 22 * G)
        self.assertFalse(img_22["whole_gpu_reconciled_ok"])
        self.assertFalse(img_22["gate_passed"])
        self.assertTrue(res_22["background_monitor"]["monitor_thread_exited_cleanly"])
        self.assertIsNotNone(res_22["post_cleanup_audit"])
        self.assertEqual(meta_22["events"][-1], "lock_release")
        self.assertEqual(min(hist_22), 48 * G)

        # (2) Permitted pre-load tightening: `read_cuda_mem_fn` reports tighter free memory (48 GiB)
        #     after initial monitor while `nvidia-smi` stays 70 GiB free / 10 GiB used (`init_gpu_used_delta == 0`,
        #     `init_unattributed_delta == 0`) -> `synchronized_effective_cap_bytes == 38 GiB` (< 58 GiB baseline!).
        def _run_cuda_tightening(
            *,
            peaks_gib: Tuple[int, ...],
            cuda_tight_free_gib: int = 48,
        ) -> Tuple[Dict[str, Any], Dict[str, Any], List[float]]:
            alloc_calls: List[float] = []
            read_counter = {"n": 0}

            def _inject(**kw: Any) -> Dict[str, Any]:
                orig_read = kw["read_cuda_mem_fn"]
                orig_lim = kw["set_memory_fraction_fn"]

                def _read_cuda() -> Dict[str, int]:
                    read_counter["n"] += 1
                    rec = dict(orig_read())
                    # Call #1 is pre_load_baseline (70 GiB -> baseline cap = 58 GiB).
                    # Call #2+ (post-initial-monitor pre-load CUDA query & cells) sees tighter
                    # CUDA free = 48 GiB - current reserved -> synchronized cap = 38 GiB!
                    if read_counter["n"] >= 2:
                        rec["free_bytes"] = min(
                            int(rec["free_bytes"]),
                            max(0, cuda_tight_free_gib * G - int(rec["reserved_bytes"])),
                        )
                    return rec

                def _lim(frac: float) -> None:
                    alloc_calls.append(float(frac))
                    return orig_lim(frac)

                kw.update(read_cuda_mem_fn=_read_cuda, set_memory_fraction_fn=_lim)
                return orig_loop(**kw)

            worker.execute_gpu_sentinel_loop = _inject
            try:
                res, meta = _make_anonymous_loop_harness(
                    monitor_interval_s=0.01,
                    clean_peaks_gib=peaks_gib,
                )
            finally:
                worker.execute_gpu_sentinel_loop = orig_loop
            return res, meta, alloc_calls

        # (2a) Under synchronized 38 GiB cap, a 42 GiB Cell 1 MUST stop immediately at Cell 1!
        res_t_fail, meta_t_fail, alloc_t_fail = _run_cuda_tightening(
            peaks_gib=(42, 34, 34, 34, 34)
        )
        self.assertEqual(len(alloc_t_fail), 1)
        self.assertAlmostEqual(alloc_t_fail[0], 38.0 / 80.0, places=12)
        self.assertEqual(res_t_fail["admission"]["baseline_effective_cap_bytes"], 58 * G)
        self.assertEqual(res_t_fail["admission"]["synchronized_effective_cap_bytes"], 38 * G)
        self.assertEqual(res_t_fail["admission"]["synchronized_hard_incremental_cap_bytes"], 40 * G)
        self.assertTrue(res_t_fail["admission"]["allocator_cap_set_after_initial_monitor"])
        self.assertEqual(res_t_fail["admission"]["allocator_cap_calls"], 1)
        self.assertEqual(res_t_fail["background_monitor"]["effective_cap_bytes"], 38 * G)
        self.assertEqual(res_t_fail["background_monitor"]["hard_incremental_cap_bytes"], 40 * G)
        self.assertGreaterEqual(res_t_fail["background_monitor"]["cap_tightened_count"], 1)
        self.assertEqual(res_t_fail["sentinel_verdict"], "FAILED")
        self.assertEqual(res_t_fail["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_t_fail["cells_dispatched"], 1)
        self.assertEqual(res_t_fail["first_failure_cell_id"], "SYN_512_STD")
        self.assertEqual(res_t_fail["first_failure_reason"], "PEAK_RESERVED_EXCEEDED_CAP_BYTES")
        self.assertEqual(
            res_t_fail["safe_operating_envelope"]["not_run_cell_ids"],
            ["SYN_700_LO", "SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
        )
        self.assertEqual(meta_t_fail["events"][-1], "lock_release")

        # (2b) Under synchronized 38 GiB cap, <= 36 GiB cells PASS AND parent deep verification
        #      accepts the 38 GiB synchronized report & rejects tampering back to 58 GiB!
        with _make_traversable_tmpdir("phase7_v5_dcap_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            res_t_ok, _meta_t_ok, alloc_t_ok = _run_cuda_tightening(
                peaks_gib=(22, 36, 34, 36, 35)
            )
            self.assertEqual(len(alloc_t_ok), 1)
            self.assertAlmostEqual(alloc_t_ok[0], 38.0 / 80.0, places=12)
            self.assertEqual(res_t_ok["sentinel_verdict"], "PASS")
            self.assertEqual(res_t_ok["exit_code"], worker.EXIT_OK)
            self.assertEqual(res_t_ok["model_load_calls"], 1)
            self.assertEqual(res_t_ok["cells_dispatched"], 5)
            self.assertEqual(res_t_ok["admission"]["baseline_effective_cap_bytes"], 58 * G)
            self.assertEqual(res_t_ok["admission"]["synchronized_effective_cap_bytes"], 38 * G)
            self.assertEqual(res_t_ok["background_monitor"]["effective_cap_bytes"], 38 * G)
            self.assertEqual(res_t_ok["post_load_checkpoint"]["effective_cap_bytes"], 38 * G)
            for cell_rt in res_t_ok["per_cell_runtime_metrics"]:
                for st_obj in cell_rt["stage_vram_checkpoints"].values():
                    self.assertEqual(st_obj["effective_cap_bytes"], 38 * G)

            rep_t_ok = _wrap_loop_result_as_gpu_report(
                res_t_ok,
                run_id="DCAP_TIGHT_38G",
                feature_shas=TEST_5CELL_SHAS,
                expected_opt=expected_opt,
            )
            p_t_ok = tmp_path / "tight_38g.json"
            p_t_ok.write_text(json.dumps(rep_t_ok, indent=2), encoding="utf-8")
            dv_t_ok = controller.verify_worker_report_deep(
                report_path=p_t_ok,
                expected_mode="gpu-live",
                expected_run_id="DCAP_TIGHT_38G",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_t_ok["verified"], msg=f"Tightened 38G report rejected: {dv_t_ok}")

            # Tamper applied_memory_fraction back to 58/80 -> MUST reject!
            rep_tamper_frac = copy.deepcopy(rep_t_ok)
            rep_tamper_frac["operational_metadata"]["admission"]["applied_memory_fraction"] = 58.0 / 80.0
            rep_tamper_frac["operational_metadata"]["initial_monitor_gate"]["applied_memory_fraction"] = 58.0 / 80.0
            p_tf = tmp_path / "tamper_frac_58.json"
            p_tf.write_text(json.dumps(rep_tamper_frac, indent=2), encoding="utf-8")
            dv_tf = controller.verify_worker_report_deep(
                report_path=p_tf,
                expected_mode="gpu-live",
                expected_run_id="DCAP_TIGHT_38G",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertFalse(dv_tf["verified"])
            self.assertTrue(
                any("APPLIED_MEMORY_FRACTION_MISMATCH" in e for e in dv_tf["errors"]),
                msg=f"Missing APPLIED_MEMORY_FRACTION_MISMATCH: {dv_tf['errors']}",
            )

            # Tamper monitor effective_cap_bytes back to 58 GiB -> MUST reject!
            rep_tamper_mon = copy.deepcopy(rep_t_ok)
            rep_tamper_mon["operational_metadata"]["background_monitor"]["effective_cap_bytes"] = 58 * G
            p_tm = tmp_path / "tamper_mon_58.json"
            p_tm.write_text(json.dumps(rep_tamper_mon, indent=2), encoding="utf-8")
            dv_tm = controller.verify_worker_report_deep(
                report_path=p_tm,
                expected_mode="gpu-live",
                expected_run_id="DCAP_TIGHT_38G",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertFalse(dv_tm["verified"])
            self.assertTrue(
                any("MONITOR_EFFECTIVE_CAP_MISMATCH" in e for e in dv_tm["errors"]),
                msg=f"Missing MONITOR_EFFECTIVE_CAP_MISMATCH: {dv_tm['errors']}",
            )

            # Tamper checkpoint effective_cap_bytes back to 58 GiB -> MUST reject!
            rep_tamper_ck = copy.deepcopy(rep_t_ok)
            rep_tamper_ck["operational_metadata"]["per_cell_runtime_metrics"][0][
                "stage_vram_checkpoints"
            ]["trunk_c10"]["effective_cap_bytes"] = 58 * G
            p_tc = tmp_path / "tamper_ckpt_58.json"
            p_tc.write_text(json.dumps(rep_tamper_ck, indent=2), encoding="utf-8")
            dv_tc = controller.verify_worker_report_deep(
                report_path=p_tc,
                expected_mode="gpu-live",
                expected_run_id="DCAP_TIGHT_38G",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertFalse(dv_tc["verified"])
            self.assertTrue(
                any("CHECKPOINT_EFFECTIVE_CAP_MISMATCH" in e for e in dv_tc["errors"]),
                msg=f"Missing CHECKPOINT_EFFECTIVE_CAP_MISMATCH: {dv_tc['errors']}",
            )

            # (2c) Strictly monotonic non-increasing monitor cap (NEVER raises above baseline!)
            mon_unit = worker.GpuTelemetryMonitor(
                telemetry_fn=lambda _u: {
                    "gpu_total_bytes": 80 * G,
                    "gpu_used_bytes": 10 * G,
                    "gpu_free_bytes": 70 * G,
                    "apps": [],
                },
                gpu_uuid=TEST_GPU_UUID,
                self_pid=999,
                initial_apps=[],
                baseline_used_bytes=10 * G,
                effective_cap_bytes=38 * G,
                hard_incremental_cap_bytes=40 * G,
                min_free_bytes=8 * G,
            )
            with self.assertRaises(ValueError) as ctx_raise_cap:
                mon_unit.tighten_effective_cap(58 * G)
            self.assertIn("ERR_MONITOR_CAP_CANNOT_BE_RAISED", str(ctx_raise_cap.exception))

            # Full-loop non-raising proof: baseline CUDA free is 48 GiB (baseline cap 38 GiB)
            # while nvidia-smi & post-monitor CUDA free report 70 GiB (58 GiB) -> cap MUST
            # remain strictly 38 GiB (NEVER raised to 58 GiB)!
            alloc_no_raise: List[float] = []
            read_nr = {"n": 0}

            def _inject_no_raise(**kw: Any) -> Dict[str, Any]:
                orig_read = kw["read_cuda_mem_fn"]
                orig_lim = kw["set_memory_fraction_fn"]

                def _read_nr() -> Dict[str, int]:
                    read_nr["n"] += 1
                    rec = dict(orig_read())
                    if read_nr["n"] == 1:
                        rec["free_bytes"] = 48 * G
                    return rec

                def _lim_nr(frac: float) -> None:
                    alloc_no_raise.append(float(frac))
                    return orig_lim(frac)

                kw.update(read_cuda_mem_fn=_read_nr, set_memory_fraction_fn=_lim_nr)
                return orig_loop(**kw)

            worker.execute_gpu_sentinel_loop = _inject_no_raise
            try:
                res_nr, _meta_nr = _make_anonymous_loop_harness(
                    monitor_interval_s=0.01,
                    clean_peaks_gib=(22, 36, 34, 36, 35),
                )
            finally:
                worker.execute_gpu_sentinel_loop = orig_loop
            self.assertEqual(res_nr["sentinel_verdict"], "PASS")
            self.assertEqual(res_nr["exit_code"], worker.EXIT_OK)
            self.assertEqual(len(alloc_no_raise), 1)
            self.assertAlmostEqual(alloc_no_raise[0], 38.0 / 80.0, places=12)
            self.assertEqual(res_nr["admission"]["baseline_effective_cap_bytes"], 38 * G)
            self.assertEqual(res_nr["admission"]["init_effective_cap_bytes"], 58 * G)
            self.assertEqual(res_nr["admission"]["cuda_pre_load_effective_cap_bytes"], 58 * G)
            self.assertEqual(res_nr["admission"]["synchronized_effective_cap_bytes"], 38 * G)
            self.assertEqual(res_nr["background_monitor"]["effective_cap_bytes"], 38 * G)
            rep_nr = _wrap_loop_result_as_gpu_report(
                res_nr,
                run_id="DCAP_NEVER_RAISE_38G",
                feature_shas=TEST_5CELL_SHAS,
                expected_opt=expected_opt,
            )
            p_nr = tmp_path / "never_raise_38g.json"
            p_nr.write_text(json.dumps(rep_nr, indent=2), encoding="utf-8")
            dv_nr = controller.verify_worker_report_deep(
                report_path=p_nr,
                expected_mode="gpu-live",
                expected_run_id="DCAP_NEVER_RAISE_38G",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_nr["verified"], msg=f"Never-raise 38G report rejected: {dv_nr}")

            # (3) Clean `delta = 0` control -> PASS, rc=0, 1 load, 5 cells, allocator=[58/80], verified=True!
            res_0, _meta_0, alloc_0, _hist_0 = _run_dcap(0)
            self.assertEqual(res_0["sentinel_verdict"], "PASS")
            self.assertEqual(res_0["exit_code"], worker.EXIT_OK)
            self.assertEqual(res_0["model_load_calls"], 1)
            self.assertEqual(res_0["cells_dispatched"], 5)
            self.assertEqual(len(alloc_0), 1)
            self.assertAlmostEqual(alloc_0[0], 58.0 / 80.0, places=12)
            self.assertEqual(res_0["initial_monitor_gate"]["init_gpu_used_delta_bytes"], 0)
            self.assertEqual(res_0["initial_monitor_gate"]["init_gpu_free_delta_bytes"], 0)
            self.assertEqual(res_0["initial_monitor_gate"]["init_unattributed_delta_bytes"], 0)
            self.assertEqual(res_0["admission"]["synchronized_effective_cap_bytes"], 58 * G)

            rep_0 = _wrap_loop_result_as_gpu_report(
                res_0,
                run_id="DCAP_CLEAN_0",
                feature_shas=TEST_5CELL_SHAS,
                expected_opt=expected_opt,
            )
            p_0 = tmp_path / "dcap_clean_0.json"
            p_0.write_text(json.dumps(rep_0, indent=2), encoding="utf-8")
            dv_0 = controller.verify_worker_report_deep(
                report_path=p_0,
                expected_mode="gpu-live",
                expected_run_id="DCAP_CLEAN_0",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_0["verified"], msg=f"Dcap delta=0 control rejected: {dv_0}")

            # (4) Live-H800 PyTorch lazy CUDA primary context init (+512 MiB owned by self_pid
            #     created on the first `read_cuda_mem_fn()` call!) -> because Step 3 invokes
            #     `read_cuda_mem_fn()` BEFORE `query_smi_telemetry_fn()`, `initial_smi` already
            #     captures self_pid's 512 MiB driver context, so pre-load reconciliation sees
            #     exact 0 B delta, full 5-cell run + post_cleanup_audit + deep verification +
            #     parent post-exit GPU audit ALL PASS!
            ctx_bytes = 512 * 1024 * 1024
            ctx_state = {"initialized": False}
            alloc_ctx: List[float] = []

            def _inject_lazy_ctx(**kw: Any) -> Dict[str, Any]:
                orig_read = kw["read_cuda_mem_fn"]
                orig_smi = kw["query_smi_telemetry_fn"]
                orig_lim = kw["set_memory_fraction_fn"]
                self_pid_val = int(kw["self_pid"])

                def _read_ctx() -> Dict[str, int]:
                    ctx_state["initialized"] = True
                    rec = dict(orig_read())
                    rec["free_bytes"] = max(0, int(rec["free_bytes"]) - ctx_bytes)
                    return rec

                def _smi_ctx(u: str) -> Dict[str, Any]:
                    rec = copy.deepcopy(orig_smi(u))
                    if ctx_state["initialized"]:
                        apps_list = list(rec["apps"])
                        found_self = False
                        for a in apps_list:
                            if int(a["pid"]) == self_pid_val:
                                a["used_bytes"] = int(a["used_bytes"]) + ctx_bytes
                                found_self = True
                                break
                        if not found_self:
                            apps_list.append(
                                {
                                    "pid": self_pid_val,
                                    "process_name": "python",
                                    "gpu_uuid": u,
                                    "used_bytes": ctx_bytes,
                                }
                            )
                        rec["apps"] = apps_list
                        rec["gpu_used_bytes"] = int(rec["gpu_used_bytes"]) + ctx_bytes
                        rec["gpu_free_bytes"] = max(0, int(rec["gpu_free_bytes"]) - ctx_bytes)
                    return rec

                def _lim_ctx(frac: float) -> None:
                    alloc_ctx.append(float(frac))
                    return orig_lim(frac)

                kw.update(
                    read_cuda_mem_fn=_read_ctx,
                    query_smi_telemetry_fn=_smi_ctx,
                    set_memory_fraction_fn=_lim_ctx,
                )
                return orig_loop(**kw)

            worker.execute_gpu_sentinel_loop = _inject_lazy_ctx
            try:
                res_ctx, _meta_ctx = _make_anonymous_loop_harness(
                    monitor_interval_s=0.01,
                    clean_peaks_gib=(22, 36, 34, 36, 35),
                )
            finally:
                worker.execute_gpu_sentinel_loop = orig_loop
            self.assertEqual(res_ctx["sentinel_verdict"], "PASS")
            self.assertEqual(res_ctx["exit_code"], worker.EXIT_OK)
            self.assertEqual(res_ctx["model_load_calls"], 1)
            self.assertEqual(res_ctx["cells_dispatched"], 5)
            self.assertEqual(len(alloc_ctx), 1)
            self.assertEqual(res_ctx["initial_monitor_gate"]["init_gpu_used_delta_bytes"], 0)
            self.assertEqual(res_ctx["initial_monitor_gate"]["init_gpu_free_delta_bytes"], 0)
            self.assertEqual(res_ctx["initial_monitor_gate"]["init_unattributed_delta_bytes"], 0)
            self.assertTrue(res_ctx["post_cleanup_audit"]["cleanup_verified_ok"])
            self.assertEqual(res_ctx["post_cleanup_audit"]["post_self_smi_bytes"], ctx_bytes)
            rep_ctx = _wrap_loop_result_as_gpu_report(
                res_ctx,
                run_id="DCAP_LAZY_CUDA_CTX",
                feature_shas=TEST_5CELL_SHAS,
                expected_opt=expected_opt,
            )
            p_ctx = tmp_path / "dcap_lazy_cuda_ctx.json"
            p_ctx.write_text(json.dumps(rep_ctx, indent=2), encoding="utf-8")
            dv_ctx = controller.verify_worker_report_deep(
                report_path=p_ctx,
                expected_mode="gpu-live",
                expected_run_id="DCAP_LAZY_CUDA_CTX",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_ctx["verified"], msg=f"Lazy CUDA ctx report rejected: {dv_ctx}")
            # Verify parent post-exit audit after worker exits (self_pid gone, external intact)
            child_pid_ctx = int(res_ctx["post_cleanup_audit"]["self_pid"])
            pre_spawn_apps = [
                dict(a)
                for a in res_ctx["external_coexistence_audit"]["initial_snapshot"]["apps"]
                if int(a["pid"]) != child_pid_ctx
            ]
            post_exit_ctx = controller.run_parent_post_exit_gpu_audit(
                expected_gpu_uuid=TEST_GPU_UUID,
                child_pid=child_pid_ctx,
                min_free_bytes=worker.MIN_FREE_BYTES,
                baseline_external_apps=pre_spawn_apps,
                report_initial_apps=res_ctx["external_coexistence_audit"]["initial_snapshot"]["apps"],
                telemetry_fn=lambda _u: {
                    "gpu_uuid": TEST_GPU_UUID,
                    "gpu_total_bytes": 80 * G,
                    "gpu_used_bytes": 10 * G,
                    "gpu_free_bytes": 70 * G,
                    "apps": list(pre_spawn_apps),
                },
                allow_driver_settle_retries=False,
            )
            self.assertTrue(post_exit_ctx["audit_ok"], msg=f"Lazy ctx post-exit rejected: {post_exit_ctx}")

    # ------------------------------------------------------------------
    # TEST 3: Exclusive GPU flock contention AND zero chown/chmod mutation
    # ------------------------------------------------------------------
    def test_03_exclusive_gpu_lock_busy_and_zero_metadata_mutation(self) -> None:
        with _make_traversable_tmpdir("phase7_v5_lock_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            lock_path = tmp_path / "existing_h800.lock"
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o640)
            os.close(fd)
            os.chmod(lock_path, 0o640)
            st_before = os.lstat(str(lock_path))

            probe_code = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(THIS_DIR)!r})\n"
                "import phase7_h800_synthetic_sentinel_worker_v5 as w\n"
                f"lk = w.ExclusiveGpuLock(Path({str(lock_path)!r}))\n"
                "try:\n"
                "    with lk:\n"
                "        print('LOCK_ACQUIRED')\n"
                "except w.GpuLockBusyError as exc:\n"
                "    print(f'REJECTED:{exc}')\n"
                "    raise SystemExit(42)\n"
            )

            with worker.ExclusiveGpuLock(lock_path) as holder:
                self.assertEqual(holder["pid"], os.getpid())
                self.assertFalse(holder["created_new"])
                proc_busy = subprocess.run(
                    [sys.executable, *_isolated_python_flags(), "-c", probe_code],
                    env=_cpu_env(),
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(proc_busy.returncode, 42, msg=proc_busy.stderr)
                self.assertIn("GPU_LOCK_BUSY", proc_busy.stdout)

            controller._verify_existing_lock_not_symlink(lock_path)
            st_after = os.lstat(str(lock_path))
            self.assertEqual(st_before.st_uid, st_after.st_uid)
            self.assertEqual(st_before.st_gid, st_after.st_gid)
            self.assertEqual(stat.S_IMODE(st_before.st_mode), stat.S_IMODE(st_after.st_mode))
            self.assertEqual(st_before.st_ino, st_after.st_ino)

            proc_free = subprocess.run(
                [sys.executable, *_isolated_python_flags(), "-c", probe_code],
                env=_cpu_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc_free.returncode, 0, msg=proc_free.stderr)
            self.assertIn("LOCK_ACQUIRED", proc_free.stdout)

            sym_lock = tmp_path / "symlink.lock"
            os.symlink(str(lock_path), str(sym_lock))
            with self.assertRaises(RuntimeError):
                worker.ExclusiveGpuLock(sym_lock).acquire()
            with self.assertRaises(RuntimeError):
                controller._verify_existing_lock_not_symlink(sym_lock)

    # ------------------------------------------------------------------
    # TEST 4: Atomic one-shot claim contention + Post-claim exception terminal guarantee
    # ------------------------------------------------------------------
    def test_04_controller_atomic_claim_and_post_claim_exception_terminal_guarantee(self) -> None:
        with _make_traversable_tmpdir("phase7_v5_claim_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            spawn_log = tmp_path / "spawn_events.log"
            spawn_log.write_text("", encoding="utf-8")
            os.chmod(spawn_log, 0o666)

            stub_worker = tmp_path / "stub_fast_worker.py"
            stub_worker.write_text(
                "import os\n"
                f"with open({str(spawn_log)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write(f'spawned:{os.getpid()}\\n')\n"
                "raise SystemExit(7)\n",
                encoding="utf-8",
            )
            os.chmod(stub_worker, 0o644)

            # 4a. Concurrent atomic claim race -> exactly 1 winner, 1 ERR_RUN_ID_ALREADY_CLAIMED, 1 spawn
            barrier = threading.Barrier(2)
            results: List[Tuple[str, Any]] = []
            res_lock = threading.Lock()

            def _worker_thread(idx: int) -> None:
                args = argparse.Namespace(
                    mode="cpu-dryrun",
                    ledger_dir=str(ledger_dir),
                    output_dir=str(tmp_path / f"out_{idx}"),
                    run_id="atomic_race_v5_001",
                    expected_worker_sha256=None,
                    authorization_receipt=None,
                    approval_manifest=None,
                    lock_file=str(tmp_path / "unused.lock"),
                    skip_ckpt_sha=True,
                    timeout_s=30,
                )
                barrier.wait()
                try:
                    ledger, rc = controller.run_controller_programmatic(
                        args, _test_worker_override=stub_worker
                    )
                    with res_lock:
                        results.append(("CLAIMED", (ledger["status"], rc)))
                except RuntimeError as exc:
                    with res_lock:
                        results.append(("REJECTED", str(exc)))

            t1 = threading.Thread(target=_worker_thread, args=(1,))
            t2 = threading.Thread(target=_worker_thread, args=(2,))
            t1.start()
            t2.start()
            t1.join(timeout=60)
            t2.join(timeout=60)

            claimed = [r for r in results if r[0] == "CLAIMED"]
            rejected = [r for r in results if r[0] == "REJECTED"]
            self.assertEqual(len(claimed), 1, msg=f"Expected 1 claim: {results}")
            self.assertEqual(len(rejected), 1, msg=f"Expected 1 reject: {results}")
            self.assertIn("ERR_RUN_ID_ALREADY_CLAIMED", rejected[0][1])
            spawn_lines = [ln for ln in spawn_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(spawn_lines), 1)

            # 4b. Post-claim exception guarantee (`Codex #1 §463.2 #4`):
            # Output dir appears AFTER claim -> os.mkdir fails -> MUST write terminal_<run_id>.json,
            # status == CONTROLLER_EXCEPTION_AFTER_CLAIM, non-zero rc == 5, retry_attempted == False!
            post_claim_out = tmp_path / "out_race_after_claim"

            def _create_out_after_claim(claim_p: Path, out_p: Path) -> None:
                if not claim_p.is_file():
                    raise RuntimeError("claim file missing in hook")
                os.mkdir(str(out_p), 0o755)

            pc_args = argparse.Namespace(
                mode="cpu-dryrun",
                ledger_dir=str(ledger_dir),
                output_dir=str(post_claim_out),
                run_id="post_claim_exc_001",
                expected_worker_sha256=None,
                authorization_receipt=None,
                approval_manifest=None,
                lock_file=str(tmp_path / "unused.lock"),
                skip_ckpt_sha=True,
                timeout_s=30,
            )
            term_pc, rc_pc = controller.run_controller_programmatic(
                pc_args,
                _test_worker_override=stub_worker,
                _test_after_claim_hook=_create_out_after_claim,
            )
            self.assertEqual(rc_pc, controller.EXIT_CONTROLLER_EXCEPTION_AFTER_CLAIM)
            self.assertEqual(term_pc["status"], "CONTROLLER_EXCEPTION_AFTER_CLAIM")
            self.assertFalse(term_pc["retry_attempted"])
            self.assertTrue(term_pc["auto_retry_forbidden"])
            self.assertIn("ERR_OUTPUT_DIR_ALREADY_EXISTS", str(term_pc["controller_exception"]))
            self.assertTrue((ledger_dir / "claim_post_claim_exc_001.json").is_file())
            self.assertTrue((ledger_dir / "terminal_post_claim_exc_001.json").is_file())

    # ------------------------------------------------------------------
    # TEST 5: Deep raw-value verification (ALL 6 Dfinal + V2 + V3 attacks + real loop
    #         integration) AND parent post-exit GPU re-check
    # ------------------------------------------------------------------
    def test_05_deep_verification_all_dfinal_attacks_real_loop_and_post_exit_recheck(self) -> None:
        G = worker.GIB_BYTES
        M = worker.MIB_BYTES
        expected_opt = 1 if not __debug__ else 0

        with _make_traversable_tmpdir("phase7_v5_deepver_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            lock_path = tmp_path / "test.lock"

            # 5a. REAL clean anonymous loop -> verify_worker_report_deep -> verified == True!
            clean_rep = _build_clean_synthetic_gpu_report(
                run_id="clean_real_loop",
                feature_shas=TEST_5CELL_SHAS,
                expected_opt=expected_opt,
            )
            clean_path = tmp_path / "clean_report.json"
            clean_path.write_text(json.dumps(clean_rep, indent=2), encoding="utf-8")
            dv_clean = controller.verify_worker_report_deep(
                report_path=clean_path,
                expected_mode="gpu-live",
                expected_run_id="clean_real_loop",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_clean["verified"], msg=f"Clean real loop report rejected: {dv_clean}")

            # 5b. REAL failing anonymous loop outputs -> verify_worker_report_deep -> ALL rejected!
            for fail_case, kw in (
                ("unload_exc", {"anomaly": "unload_exc"}),
                ("residual_5gib", {"anomaly": None, "post_cleanup_self_residual_bytes": 5 * G}),
                ("no_self", {"anomaly": "no_self", "anomaly_cell_idx": 0}),
                ("drift64", {"anomaly": "drift64", "anomaly_cell_idx": 0}),
                ("pre_cell_cleanup_exc", {"anomaly": "pre_cell_cleanup_exc"}),
            ):
                f_res, _ = _make_anonymous_loop_harness(**kw)
                f_rep = _wrap_loop_result_as_gpu_report(
                    f_res,
                    run_id=f"real_fail_{fail_case}",
                    feature_shas=TEST_5CELL_SHAS,
                    expected_opt=expected_opt,
                )
                fp = tmp_path / f"real_fail_{fail_case}.json"
                fp.write_text(json.dumps(f_rep, indent=2), encoding="utf-8")
                dv_f = controller.verify_worker_report_deep(
                    report_path=fp,
                    expected_mode="gpu-live",
                    expected_run_id=f"real_fail_{fail_case}",
                    require_nobody_and_eacces=True,
                    require_network_isolation=True,
                    expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                    expected_opt_flag=expected_opt,
                )
                self.assertFalse(dv_f["verified"], msg=f"Real failing loop {fail_case} passed!")

            # 5c. ALL 6 Dfinal.py tamper attacks + V2 + V3 tamper attacks -> ALL rejected!
            def _dfinal_no_monitor(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["background_monitor"] = {}

            def _dfinal_preload_floor(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["admission"]["baseline_free_bytes"] = 7 * G

            def _dfinal_cleanup_free(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["post_cleanup_audit"]["gpu_free_bytes"] = 7 * G

            def _dfinal_inconsistent_total(r: Dict[str, Any]) -> None:
                st = r["operational_metadata"]["per_cell_runtime_metrics"][0]["stage_vram_checkpoints"][
                    worker.REQUIRED_STAGE_CHECKPOINTS[0]
                ]
                st["self_smi_bytes"] = 61 * G

            def _dfinal_inconsistent_max(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["job_high_water_ledger"]["job_peak_reserved_bytes"] = 0

            def _dfinal_above_cap(r: Dict[str, Any]) -> None:
                st = r["operational_metadata"]["per_cell_runtime_metrics"][0]["stage_vram_checkpoints"][
                    worker.REQUIRED_STAGE_CHECKPOINTS[0]
                ]
                st["peak_reserved_bytes"] = 61 * G

            def _v3_residual_5gib(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["post_cleanup_audit"]["self_smi_bytes"] = 5 * G
                r["operational_metadata"]["post_cleanup_audit"]["post_self_smi_bytes"] = 5 * G

            def _v3_missing_post_load(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["post_load_checkpoint"] = None

            def _v3_missing_post_cell_cleanup(r: Dict[str, Any]) -> None:
                del r["operational_metadata"]["per_cell_runtime_metrics"][0]["stage_vram_checkpoints"][
                    "post_cell_cleanup"
                ]

            def _v3_monitor_not_exited(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["background_monitor"]["monitor_thread_exited_cleanly"] = False

            def _v3_monitor_lt2_samples(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["background_monitor"]["valid_sample_count"] = 1

            def _v3_tamper_feature_sha(r: Dict[str, Any]) -> None:
                r["deterministic_payload"]["featurized_cells"][0]["unified_feature_sha256"] = "f" * 64
                r["deterministic_payload_sha256"] = worker.canonical_json_sha256(r["deterministic_payload"])

            def _v3_tamper_det_sha(r: Dict[str, Any]) -> None:
                r["deterministic_payload_sha256"] = "0" * 64

            def _v4_zero_active_samples(r: Dict[str, Any]) -> None:
                m = r["operational_metadata"]["background_monitor"]
                m["active_phase_sample_count"] = 0
                m["valid_sample_count"] = m["pre_load_sample_count"] + m["post_cleanup_sample_count"]

            def _v4_nonzero_active_self_missing(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["background_monitor"]["active_self_missing_count"] = 1

            def _v4_inconsistent_sample_sum(r: Dict[str, Any]) -> None:
                m = r["operational_metadata"]["background_monitor"]
                m["valid_sample_count"] = (
                    m["pre_load_sample_count"]
                    + m["active_phase_sample_count"]
                    + m["post_cleanup_sample_count"]
                    - 1
                )

            def _v4_missing_discrete_disclaimer(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["background_monitor"][
                    "discrete_polling_samples_not_continuous_peak"
                ] = False

            def _v4_empty_initial_monitor_gate(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["initial_monitor_gate"] = {}

            def _v4_low_free_initial_monitor_gate(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["initial_monitor_gate"]["initial_gpu_free_bytes"] = 7 * G

            def _v4_low_headroom_initial_monitor_gate(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["initial_monitor_gate"]["initial_gpu_free_bytes"] = 15 * G

            def _v5_unattributed_used_jump_before_load(r: Dict[str, Any]) -> None:
                img = r["operational_metadata"]["initial_monitor_gate"]
                img["initial_gpu_used_bytes"] = int(img["initial_gpu_used_bytes"]) + 22 * G
                img["init_gpu_used_delta_bytes"] = 22 * G
                img["init_unattributed_used_bytes"] = 22 * G
                img["init_unattributed_delta_bytes"] = 22 * G

            def _v5_allocator_before_monitor(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["admission"]["allocator_cap_set_after_initial_monitor"] = False

            def _v5_allocator_calls_2(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["admission"]["allocator_cap_calls"] = 2

            def _v5_applied_fraction_tampered(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["admission"]["applied_memory_fraction"] = 0.75
                r["operational_metadata"]["initial_monitor_gate"]["applied_memory_fraction"] = 0.75

            def _v5_monitor_cap_stale(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["background_monitor"]["effective_cap_bytes"] = 60 * G

            def _v5_checkpoint_cap_stale(r: Dict[str, Any]) -> None:
                r["operational_metadata"]["per_cell_runtime_metrics"][0][
                    "stage_vram_checkpoints"
                ]["trunk_c10"]["effective_cap_bytes"] = 60 * G

            tamper_cases = [
                ("no_monitor", _dfinal_no_monitor, "BACKGROUND_MONITOR_MISSING_OR_EMPTY"),
                ("preload_floor", _dfinal_preload_floor, "ADMISSION_BASELINE_FREE_BELOW_FLOOR_PLUS_MARGIN"),
                ("cleanup_free", _dfinal_cleanup_free, "POST_CLEANUP_FREE_BELOW_MIN"),
                ("inconsistent_total", _dfinal_inconsistent_total, "STAGE_TOTAL_INCREMENTAL_MISMATCH"),
                ("inconsistent_max", _dfinal_inconsistent_max, "HIGH_WATER_PEAK_RESERVED_MISMATCH"),
                ("above_cap", _dfinal_above_cap, "STAGE_PEAK_EXCEEDS_EFF_CAP"),
                ("residual_5gib", _v3_residual_5gib, "POST_CLEANUP_SELF_RESIDUAL_EXCEEDS_FLOOR"),
                ("missing_post_load", _v3_missing_post_load, "CHECKPOINT_MISSING_OR_NOT_DICT:post_load"),
                ("missing_post_cell_cleanup", _v3_missing_post_cell_cleanup, "post_cell_cleanup"),
                ("monitor_not_exited", _v3_monitor_not_exited, "MONITOR_THREAD_NOT_EXITED_CLEANLY"),
                ("monitor_lt2_samples", _v3_monitor_lt2_samples, "MONITOR_VALID_SAMPLE_COUNT_LT_2"),
                ("tampered_feature_sha", _v3_tamper_feature_sha, "CELL_FEATURE_SHA_MISMATCH"),
                ("tampered_det_sha", _v3_tamper_det_sha, "DETERMINISTIC_PAYLOAD_SHA_MISMATCH"),
                ("v4_zero_active_samples", _v4_zero_active_samples, "MONITOR_ACTIVE_PHASE_SAMPLE_COUNT_LT_1"),
                ("v4_active_self_missing", _v4_nonzero_active_self_missing, "MONITOR_ACTIVE_SELF_MISSING_COUNT_NONZERO"),
                ("v4_sample_sum_inconsistent", _v4_inconsistent_sample_sum, "MONITOR_SAMPLE_ACCOUNTING_INCONSISTENT"),
                ("v4_discrete_disclaimer_false", _v4_missing_discrete_disclaimer, "MONITOR_DISCRETE_POLLING_DISCLAIMER_MISSING"),
                ("v4_empty_initial_gate", _v4_empty_initial_monitor_gate, "INITIAL_MONITOR_GATE_MISSING_OR_EMPTY"),
                ("v4_initial_gate_low_free", _v4_low_free_initial_monitor_gate, "INITIAL_MONITOR_GATE_FREE_BELOW_FLOOR_PLUS_MARGIN"),
                ("v4_initial_gate_low_headroom", _v4_low_headroom_initial_monitor_gate, "INITIAL_MONITOR_GATE_HEADROOM_BELOW_MIN"),
                ("v5_unattributed_used_jump", _v5_unattributed_used_jump_before_load, "INITIAL_MONITOR_GATE_USED_DELTA_NONZERO"),
                ("v5_allocator_before_monitor", _v5_allocator_before_monitor, "ALLOCATOR_CAP_NOT_SET_AFTER_INITIAL_MONITOR"),
                ("v5_allocator_calls_2", _v5_allocator_calls_2, "ALLOCATOR_CAP_CALLS_NOT_1"),
                ("v5_applied_fraction_tampered", _v5_applied_fraction_tampered, "APPLIED_MEMORY_FRACTION_MISMATCH"),
                ("v5_monitor_cap_stale", _v5_monitor_cap_stale, "MONITOR_EFFECTIVE_CAP_MISMATCH"),
                ("v5_checkpoint_cap_stale", _v5_checkpoint_cap_stale, "CHECKPOINT_EFFECTIVE_CAP_MISMATCH"),
            ]
            for name, mutator, expected_err in tamper_cases:
                bad_rep = copy.deepcopy(clean_rep)
                bad_rep["operational_metadata"]["run_id"] = f"tamper_{name}"
                mutator(bad_rep)
                bf = tmp_path / f"tamper_{name}.json"
                bf.write_text(json.dumps(bad_rep, indent=2), encoding="utf-8")
                dv = controller.verify_worker_report_deep(
                    report_path=bf,
                    expected_mode="gpu-live",
                    expected_run_id=f"tamper_{name}",
                    require_nobody_and_eacces=True,
                    require_network_isolation=True,
                    expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                    expected_opt_flag=expected_opt,
                )
                self.assertFalse(dv["verified"], msg=f"Attack {name} unexpectedly verified=True!")
                self.assertTrue(
                    any(expected_err in e for e in dv["errors"]),
                    msg=f"Attack {name}: expected {expected_err}, got {dv['errors']}",
                )

            # 5d. Parent Post-Exit GPU Re-Check unit & end-to-end tests (`Codex #1 §463.2 #1`)
            base_ext_apps = [
                {
                    "gpu_uuid": TEST_GPU_UUID,
                    "pid": 10101,
                    "process_name": "python /opt/gpu_occupier.py",
                    "used_bytes": 10 * G,
                    "cmdline": "python /opt/gpu_occupier.py",
                }
            ]

            def _make_smi(apps: List[Dict[str, Any]], free_b: int, used_b: int) -> Dict[str, Any]:
                return {
                    "queried_at_utc": "2027-01-01T00:00:00+00:00",
                    "gpu_uuid": TEST_GPU_UUID,
                    "gpu_name": "NVIDIA H800",
                    "gpu_total_bytes": 80 * G,
                    "gpu_used_bytes": used_b,
                    "gpu_free_bytes": free_b,
                    "apps": apps,
                }

            # Direct run_parent_post_exit_gpu_audit checks (run under ALL 3 modes including nobody!)
            pe_ok = controller.run_parent_post_exit_gpu_audit(
                expected_gpu_uuid=TEST_GPU_UUID,
                child_pid=77777,
                min_free_bytes=8 * G,
                baseline_external_apps=base_ext_apps,
                telemetry_fn=lambda _u: _make_smi(base_ext_apps, 70 * G, 10 * G),
            )
            self.assertTrue(pe_ok["audit_ok"])
            self.assertTrue(pe_ok["child_pid_absent_after_exit"])
            self.assertTrue(pe_ok["post_exit_free_ok"])
            self.assertTrue(pe_ok["post_exit_external_ok"])

            # Child PID still present on GPU -> FAIL
            pe_stuck_pid = controller.run_parent_post_exit_gpu_audit(
                expected_gpu_uuid=TEST_GPU_UUID,
                child_pid=77777,
                min_free_bytes=8 * G,
                baseline_external_apps=base_ext_apps,
                telemetry_fn=lambda _u: _make_smi(
                    base_ext_apps
                    + [{"gpu_uuid": TEST_GPU_UUID, "pid": 77777, "process_name": "worker", "used_bytes": 5 * G}],
                    65 * G,
                    15 * G,
                ),
            )
            self.assertFalse(pe_stuck_pid["audit_ok"])
            self.assertFalse(pe_stuck_pid["child_pid_absent_after_exit"])

            # Post-exit free < 8 GiB -> FAIL
            pe_low_free = controller.run_parent_post_exit_gpu_audit(
                expected_gpu_uuid=TEST_GPU_UUID,
                child_pid=77777,
                min_free_bytes=8 * G,
                baseline_external_apps=base_ext_apps,
                telemetry_fn=lambda _u: _make_smi(base_ext_apps, 7 * G, 73 * G),
            )
            self.assertFalse(pe_low_free["audit_ok"])
            self.assertFalse(pe_low_free["post_exit_free_ok"])

            # Post-exit external PID drifted +64 MiB -> FAIL
            pe_ext_drift = controller.run_parent_post_exit_gpu_audit(
                expected_gpu_uuid=TEST_GPU_UUID,
                child_pid=77777,
                min_free_bytes=8 * G,
                baseline_external_apps=base_ext_apps,
                telemetry_fn=lambda _u: _make_smi(
                    [
                        {
                            "gpu_uuid": TEST_GPU_UUID,
                            "pid": 10101,
                            "process_name": "python /opt/gpu_occupier.py",
                            "used_bytes": 10 * G + 64 * M,
                        }
                    ],
                    69 * G,
                    11 * G,
                ),
            )
            self.assertFalse(pe_ext_drift["audit_ok"])
            self.assertFalse(pe_ext_drift["post_exit_external_ok"])

            # Post-exit telemetry unavailable -> FAIL
            def _broken_telem(_u: str) -> Dict[str, Any]:
                raise worker.TelemetryUnavailableError("nvidia-smi crashed")

            pe_broken = controller.run_parent_post_exit_gpu_audit(
                expected_gpu_uuid=TEST_GPU_UUID,
                child_pid=77777,
                min_free_bytes=8 * G,
                baseline_external_apps=base_ext_apps,
                telemetry_fn=_broken_telem,
            )
            self.assertFalse(pe_broken["audit_ok"])
            self.assertFalse(pe_broken["telemetry_available"])

            # End-to-end controller --mode gpu-live with stub worker (when root; ZERO GPU touched!)
            if os.geteuid() == 0:
                for pe_case in ("clean_pass", "child_pid_still_present", "free_7gib", "broken_telemetry"):
                    rid = f"post_exit_e2e_{pe_case}"
                    payload_obj = copy.deepcopy(clean_rep)
                    payload_obj["operational_metadata"]["run_id"] = rid
                    payload_src = tmp_path / f"pe_payload_{pe_case}.json"
                    payload_src.write_text(json.dumps(payload_obj), encoding="utf-8")
                    os.chmod(payload_src, 0o644)

                    pid_file = tmp_path / f"pe_child_pid_{pe_case}.txt"
                    pid_file.write_text("", encoding="utf-8")
                    os.chmod(pid_file, 0o666)

                    stub_w = tmp_path / f"pe_stub_{pe_case}.py"
                    stub_w.write_text(
                        "import argparse, os, shutil\n"
                        "p = argparse.ArgumentParser()\n"
                        "p.add_argument('--mode'); p.add_argument('--output'); p.add_argument('--lock-file')\n"
                        "p.add_argument('--run-id'); p.add_argument('--authorization-receipt', default=None)\n"
                        "p.add_argument('--approval-manifest', default=None)\n"
                        "p.add_argument('--skip-ckpt-sha', action='store_true')\n"
                        "a = p.parse_args()\n"
                        f"with open({str(pid_file)!r}, 'w', encoding='utf-8') as f: f.write(str(os.getpid()))\n"
                        f"shutil.copyfile({str(payload_src)!r}, a.output)\n"
                        "raise SystemExit(0)\n",
                        encoding="utf-8",
                    )
                    os.chmod(stub_w, 0o644)

                    out_d = tmp_path / f"pe_out_{pe_case}"
                    mf_path = tmp_path / f"pe_manifest_{pe_case}.json"
                    rcpt_dict, _ = _build_valid_v5_receipt_and_manifest(
                        run_id=rid,
                        worker_path=stub_w,
                        output_dir=out_d,
                        ledger_dir=ledger_dir,
                        lock_path=lock_path,
                        manifest_file=mf_path,
                    )
                    rcpt_p = tmp_path / f"pe_rcpt_{pe_case}.json"
                    rcpt_p.write_text(json.dumps(rcpt_dict, indent=2), encoding="utf-8")
                    os.chmod(rcpt_p, 0o644)

                    def _make_post_fn(case_name: str, pf: Path) -> Any:
                        def _fn(_uuid: str) -> Dict[str, Any]:
                            if case_name == "broken_telemetry":
                                raise worker.TelemetryUnavailableError("simulated post-exit smi failure")
                            if case_name == "free_7gib":
                                return _make_smi(base_ext_apps, 7 * G, 73 * G)
                            if case_name == "child_pid_still_present":
                                cpid = int(pf.read_text(encoding="utf-8").strip())
                                return _make_smi(
                                    base_ext_apps
                                    + [{"gpu_uuid": TEST_GPU_UUID, "pid": cpid, "process_name": "stub", "used_bytes": 5 * G}],
                                    65 * G,
                                    15 * G,
                                )
                            return _make_smi(base_ext_apps, 70 * G, 10 * G)

                        return _fn

                    c_args = argparse.Namespace(
                        mode="gpu-live",
                        ledger_dir=str(ledger_dir),
                        output_dir=str(out_d),
                        run_id=rid,
                        expected_worker_sha256=None,
                        authorization_receipt=str(rcpt_p),
                        approval_manifest=str(mf_path),
                        lock_file=str(lock_path),
                        skip_ckpt_sha=False,
                        timeout_s=60,
                    )
                    term, rc = controller.run_controller_programmatic(
                        c_args,
                        _test_worker_override=stub_w,
                        _test_expected_feature_shas=TEST_5CELL_SHAS,
                        _test_pre_spawn_telemetry_fn=lambda _u: _make_smi(base_ext_apps, 70 * G, 10 * G),
                        _test_post_exit_telemetry_fn=_make_post_fn(pe_case, pid_file),
                    )
                    if pe_case == "clean_pass":
                        self.assertEqual(rc, controller.EXIT_OK, msg=f"clean_pass failed: {term}")
                        self.assertEqual(term["status"], "VERIFIED_PASS")
                        self.assertTrue(term["post_exit_gpu_audit"]["audit_ok"])
                    else:
                        self.assertEqual(rc, controller.EXIT_VERIFICATION_FAILED, msg=f"case={pe_case}")
                        self.assertEqual(
                            term["status"], "POST_EXIT_CLEANUP_VERIFICATION_FAILED", msg=f"case={pe_case}"
                        )
                        self.assertFalse(term["post_exit_gpu_audit"]["audit_ok"])

    # ------------------------------------------------------------------
    # TEST 6: Controller timeout -> pgid SIGKILL (incl. grandchild), terminal TIMEOUT_KILLED
    # ------------------------------------------------------------------
    def test_06_controller_timeout_pgid_kill_and_terminal_ledger(self) -> None:
        with _make_traversable_tmpdir("phase7_v5_timeout_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            grandchild_pid_file = tmp_path / "grandchild.pid"

            stub_sleeper = tmp_path / "stub_sleeper.py"
            stub_sleeper.write_text(
                "import subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(60)'])\n"
                f"with open({str(grandchild_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(gc.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            os.chmod(stub_sleeper, 0o644)
            os.chmod(tmp_path, 0o777)

            audit_called: List[int] = []

            def _mock_post_kill(pid: int) -> Dict[str, Any]:
                audit_called.append(pid)
                return {"mock_post_kill_audit_ok": True, "killed_pid": pid}

            c_args = argparse.Namespace(
                mode="cpu-dryrun",
                ledger_dir=str(ledger_dir),
                output_dir=str(tmp_path / "timeout_out"),
                run_id="timeout_pgid_v5_01",
                expected_worker_sha256=None,
                authorization_receipt=None,
                approval_manifest=None,
                lock_file=str(tmp_path / "unused.lock"),
                skip_ckpt_sha=True,
                timeout_s=1,
            )
            term_ledger, rc = controller.run_controller_programmatic(
                c_args,
                _test_worker_override=stub_sleeper,
                _test_post_kill_audit_fn=_mock_post_kill,
            )
            self.assertEqual(rc, controller.EXIT_TIMEOUT_KILLED)
            self.assertEqual(term_ledger["status"], "TIMEOUT_KILLED")
            self.assertTrue(term_ledger["timed_out"])
            self.assertTrue(term_ledger["child_dead_verified"])
            self.assertFalse(term_ledger["retry_attempted"])
            self.assertTrue(term_ledger["auto_retry_forbidden"])
            self.assertEqual(len(audit_called), 1)
            self.assertTrue((ledger_dir / "terminal_timeout_pgid_v5_01.json").is_file())
            self.assertTrue((ledger_dir / "claim_timeout_pgid_v5_01.json").is_file())

            if grandchild_pid_file.is_file():
                gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
                time.sleep(0.1)
                self.assertFalse(
                    controller._is_pid_alive(gc_pid),
                    msg=f"Grandchild PID {gc_pid} survived pgid SIGKILL!",
                )

    # ------------------------------------------------------------------
    # TEST 7: Fail-closed V5 MANDATORY independent 4-file approval manifest
    #         (BOTH controller & worker), mandatory GPU UUID, runtime versions,
    #         zero-drift limit, & strict root/nobody separation (`§465.2 #3`)
    # ------------------------------------------------------------------
    def test_07_fail_closed_v5_receipt_mandatory_4file_manifest_and_identity_separation(self) -> None:
        env = _cpu_env()

        # 7a. Worker --mode gpu-live WITHOUT receipt -> fail closed
        proc_no_rcpt = subprocess.run(
            [sys.executable, *_isolated_python_flags(), str(WORKER_PATH), "--mode", "gpu-live"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertNotEqual(proc_no_rcpt.returncode, 0)
        self.assertIn("ERR_GPU_LIVE_MISSING_AUTH_RECEIPT", proc_no_rcpt.stderr)

        with _make_traversable_tmpdir("phase7_v5_auth_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            out_dir = tmp_path / "out_gpu"
            lock_path = tmp_path / "gpu.lock"
            manifest_path = tmp_path / "approval_manifest_v5.json"

            base_rcpt, base_manifest = _build_valid_v5_receipt_and_manifest(
                run_id="neg_v5_01",
                worker_path=WORKER_PATH,
                output_dir=out_dir,
                ledger_dir=ledger_dir,
                lock_path=lock_path,
                manifest_file=manifest_path,
            )

            # Valid V5 receipt + distinct non-symlink frozen approval manifest passes BOTH worker & controller validators!
            p_valid = tmp_path / "r_valid.json"
            p_valid.write_text(json.dumps(base_rcpt, indent=2), encoding="utf-8")
            validated_w = worker.validate_gpu_authorization_receipt_v5(
                p_valid, approval_manifest_path=manifest_path
            )
            self.assertTrue(validated_w["approval_manifest_verification"]["independent_manifest_file_verified"])
            self.assertEqual(validated_w["expected_gpu_uuid"], TEST_GPU_UUID)
            self.assertEqual(len(validated_w["verified_hashes"]), 4)
            self.assertIn("gate0_test_sha256", validated_w["verified_hashes"])

            validated_c = controller.validate_gpu_live_authorization_v5(
                authorization_receipt=str(p_valid),
                approval_manifest=str(manifest_path),
                worker_path=WORKER_PATH,
                controller_path=CONTROLLER_PATH,
                spec_path=SPEC_PATH,
                gate0_test_path=TEST_PATH,
                expected_run_id="neg_v5_01",
                expected_output_dir=out_dir,
                expected_ledger_dir=ledger_dir,
                expected_lock_path=lock_path,
                timeout_s=120,
            )
            self.assertTrue(validated_c["approval_manifest_verification"]["independent_manifest_file_verified"])

            # 7b. Closure #3 Case 1: Missing --approval-manifest -> REJECTED in BOTH worker AND controller!
            with self.assertRaises(RuntimeError) as ctx_w_nomf:
                worker.validate_gpu_authorization_receipt_v5(p_valid, approval_manifest_path=None)
            self.assertIn("ERR_GPU_LIVE_MISSING_APPROVAL_MANIFEST", str(ctx_w_nomf.exception))

            with self.assertRaises(RuntimeError) as ctx_c_nomf:
                controller.validate_gpu_live_authorization_v5(
                    authorization_receipt=str(p_valid),
                    approval_manifest=None,
                    worker_path=WORKER_PATH,
                    controller_path=CONTROLLER_PATH,
                    spec_path=SPEC_PATH,
                    gate0_test_path=TEST_PATH,
                    expected_run_id="neg_v5_01",
                    expected_output_dir=out_dir,
                    expected_ledger_dir=ledger_dir,
                    expected_lock_path=lock_path,
                    timeout_s=120,
                )
            self.assertIn("ERR_GPU_LIVE_MISSING_APPROVAL_MANIFEST", str(ctx_c_nomf.exception))

            proc_w_nomf = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(WORKER_PATH),
                    "--mode",
                    "gpu-live",
                    "--authorization-receipt",
                    str(p_valid),
                    "--lock-file",
                    str(lock_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_w_nomf.returncode, 0)
            self.assertIn("ERR_GPU_LIVE_MISSING_APPROVAL_MANIFEST", proc_w_nomf.stderr)

            if os.geteuid() == 0:
                proc_c_nomf = subprocess.run(
                    [
                        sys.executable,
                        *_isolated_python_flags(),
                        str(CONTROLLER_PATH),
                        "--mode",
                        "gpu-live",
                        "--ledger-dir",
                        str(ledger_dir),
                        "--output-dir",
                        str(out_dir),
                        "--authorization-receipt",
                        str(p_valid),
                        "--lock-file",
                        str(lock_path),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_c_nomf.returncode, 0)
                self.assertIn("ERR_GPU_LIVE_MISSING_APPROVAL_MANIFEST", proc_c_nomf.stderr)

            # 7c. Closure #3 Case 2: Symlinked --approval-manifest -> REJECTED in BOTH worker AND controller!
            sym_manifest = tmp_path / "symlink_approval_manifest_v5.json"
            os.symlink(str(manifest_path), str(sym_manifest))
            with self.assertRaises(RuntimeError) as ctx_w_sym:
                worker.validate_gpu_authorization_receipt_v5(
                    p_valid, approval_manifest_path=sym_manifest
                )
            self.assertIn("ERR_APPROVAL_MANIFEST_NOT_REGULAR_FILE", str(ctx_w_sym.exception))

            with self.assertRaises(RuntimeError) as ctx_c_sym:
                controller.validate_gpu_live_authorization_v5(
                    authorization_receipt=str(p_valid),
                    approval_manifest=str(sym_manifest),
                    worker_path=WORKER_PATH,
                    controller_path=CONTROLLER_PATH,
                    spec_path=SPEC_PATH,
                    gate0_test_path=TEST_PATH,
                    expected_run_id="neg_v5_01",
                    expected_output_dir=out_dir,
                    expected_ledger_dir=ledger_dir,
                    expected_lock_path=lock_path,
                    timeout_s=120,
                )
            self.assertIn("APPROVAL_MANIFEST", str(ctx_c_sym.exception))

            proc_w_sym = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(WORKER_PATH),
                    "--mode",
                    "gpu-live",
                    "--authorization-receipt",
                    str(p_valid),
                    "--approval-manifest",
                    str(sym_manifest),
                    "--lock-file",
                    str(lock_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_w_sym.returncode, 0)
            self.assertIn("ERR_APPROVAL_MANIFEST_NOT_REGULAR_FILE", proc_w_sym.stderr)

            if os.geteuid() == 0:
                proc_c_sym = subprocess.run(
                    [
                        sys.executable,
                        *_isolated_python_flags(),
                        str(CONTROLLER_PATH),
                        "--mode",
                        "gpu-live",
                        "--ledger-dir",
                        str(ledger_dir),
                        "--output-dir",
                        str(out_dir),
                        "--authorization-receipt",
                        str(p_valid),
                        "--approval-manifest",
                        str(sym_manifest),
                        "--lock-file",
                        str(lock_path),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_c_sym.returncode, 0)
                self.assertIn("NOT_REGULAR_FILE_APPROVAL_MANIFEST", proc_c_sym.stderr)

            # 7d. Closure #3 Case 3: Mismatched approval_manifest_sha256 -> REJECTED in BOTH worker AND controller!
            bad_manifest_sha = tmp_path / "bad_manifest_sha.json"
            tampered_m = copy.deepcopy(base_manifest)
            tampered_m["approved_by"] = "TAMPERED_APPROVER"
            bad_manifest_sha.write_text(json.dumps(tampered_m, indent=2), encoding="utf-8")
            r_bad_mf = copy.deepcopy(base_rcpt)
            r_bad_mf["approval_manifest_path"] = str(bad_manifest_sha.resolve())
            p_bad_mf = tmp_path / "r_bad_mf.json"
            p_bad_mf.write_text(json.dumps(r_bad_mf), encoding="utf-8")

            with self.assertRaises(RuntimeError) as ctx_w_sha:
                worker.validate_gpu_authorization_receipt_v5(
                    p_bad_mf, approval_manifest_path=bad_manifest_sha
                )
            self.assertIn("ERR_APPROVAL_MANIFEST_SHA_MISMATCH", str(ctx_w_sha.exception))

            with self.assertRaises(RuntimeError) as ctx_c_sha:
                controller.validate_gpu_live_authorization_v5(
                    authorization_receipt=str(p_bad_mf),
                    approval_manifest=str(bad_manifest_sha),
                    worker_path=WORKER_PATH,
                    controller_path=CONTROLLER_PATH,
                    spec_path=SPEC_PATH,
                    gate0_test_path=TEST_PATH,
                    expected_run_id="neg_v5_01",
                    expected_output_dir=out_dir,
                    expected_ledger_dir=ledger_dir,
                    expected_lock_path=lock_path,
                    timeout_s=120,
                )
            self.assertIn("ERR_APPROVAL_MANIFEST_SHA_MISMATCH", str(ctx_c_sha.exception))

            proc_w_sha = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(WORKER_PATH),
                    "--mode",
                    "gpu-live",
                    "--authorization-receipt",
                    str(p_bad_mf),
                    "--approval-manifest",
                    str(bad_manifest_sha),
                    "--lock-file",
                    str(lock_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_w_sha.returncode, 0)
            self.assertIn("ERR_APPROVAL_MANIFEST_SHA_MISMATCH", proc_w_sha.stderr)

            if os.geteuid() == 0:
                proc_c_sha = subprocess.run(
                    [
                        sys.executable,
                        *_isolated_python_flags(),
                        str(CONTROLLER_PATH),
                        "--mode",
                        "gpu-live",
                        "--ledger-dir",
                        str(ledger_dir),
                        "--output-dir",
                        str(out_dir),
                        "--authorization-receipt",
                        str(p_bad_mf),
                        "--approval-manifest",
                        str(bad_manifest_sha),
                        "--lock-file",
                        str(lock_path),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_c_sha.returncode, 0)
                self.assertIn("ERR_APPROVAL_MANIFEST_SHA_MISMATCH", proc_c_sha.stderr)

            # 7e. Closure #3 Case 4: Mismatched bound field between receipt & manifest (even with matching SHA!)
            #     -> REJECTED in BOTH worker AND controller!
            for bad_field, bad_val in (
                ("run_id", "neg_v5_DIFFERENT"),
                ("timeout_s", 60),
                ("output_dir", str((tmp_path / "other_out_dir").resolve())),
                ("max_incremental_bytes", 32 * worker.GIB_BYTES),
            ):
                mf_mismatch = tmp_path / f"mf_mismatch_{bad_field}.json"
                mdoc_mm = copy.deepcopy(base_manifest)
                mdoc_mm[bad_field] = bad_val
                mf_mismatch.write_text(json.dumps(mdoc_mm, indent=2, sort_keys=True), encoding="utf-8")
                rcpt_mm = copy.deepcopy(base_rcpt)
                rcpt_mm["approval_manifest_path"] = str(mf_mismatch.resolve())
                rcpt_mm["approval_manifest_sha256"] = worker.sha256_file(mf_mismatch)
                p_mm = tmp_path / f"rcpt_mismatch_{bad_field}.json"
                p_mm.write_text(json.dumps(rcpt_mm, indent=2), encoding="utf-8")

                with self.assertRaises(RuntimeError) as ctx_w_mm:
                    worker.validate_gpu_authorization_receipt_v5(
                        p_mm, approval_manifest_path=mf_mismatch
                    )
                self.assertIn(
                    f"ERR_APPROVAL_MANIFEST_FIELD_MISMATCH:{bad_field}",
                    str(ctx_w_mm.exception),
                )

                with self.assertRaises(RuntimeError) as ctx_c_mm:
                    controller.validate_gpu_live_authorization_v5(
                        authorization_receipt=str(p_mm),
                        approval_manifest=str(mf_mismatch),
                        worker_path=WORKER_PATH,
                        controller_path=CONTROLLER_PATH,
                        spec_path=SPEC_PATH,
                        gate0_test_path=TEST_PATH,
                        expected_run_id="neg_v5_01",
                        expected_output_dir=out_dir,
                        expected_ledger_dir=ledger_dir,
                        expected_lock_path=lock_path,
                        timeout_s=120,
                    )
                self.assertIn(
                    f"ERR_APPROVAL_MANIFEST_FIELD_MISMATCH:{bad_field}",
                    str(ctx_c_mm.exception),
                )

            # Subprocess CLI verification of field mismatch in BOTH worker & controller
            mf_mm_cli = tmp_path / "mf_mismatch_timeout_s.json"
            p_mm_cli = tmp_path / "rcpt_mismatch_timeout_s.json"
            proc_w_mm = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(WORKER_PATH),
                    "--mode",
                    "gpu-live",
                    "--authorization-receipt",
                    str(p_mm_cli),
                    "--approval-manifest",
                    str(mf_mm_cli),
                    "--lock-file",
                    str(lock_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_w_mm.returncode, 0)
            self.assertIn("ERR_APPROVAL_MANIFEST_FIELD_MISMATCH:timeout_s", proc_w_mm.stderr)

            if os.geteuid() == 0:
                proc_c_mm = subprocess.run(
                    [
                        sys.executable,
                        *_isolated_python_flags(),
                        str(CONTROLLER_PATH),
                        "--mode",
                        "gpu-live",
                        "--ledger-dir",
                        str(ledger_dir),
                        "--output-dir",
                        str(out_dir),
                        "--authorization-receipt",
                        str(p_mm_cli),
                        "--approval-manifest",
                        str(mf_mm_cli),
                        "--lock-file",
                        str(lock_path),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_c_mm.returncode, 0)
                self.assertIn("ERR_APPROVAL_MANIFEST_FIELD_MISMATCH:timeout_s", proc_c_mm.stderr)

            # 7f. Mandatory non-null expected_gpu_uuid (None MUST fail closed!)
            r_null_uuid = copy.deepcopy(base_rcpt)
            r_null_uuid["expected_gpu_uuid"] = None
            p_null_uuid = tmp_path / "r_null_uuid.json"
            p_null_uuid.write_text(json.dumps(r_null_uuid), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_null:
                worker.validate_gpu_authorization_receipt_v5(
                    p_null_uuid, approval_manifest_path=manifest_path
                )
            self.assertIn("ERR_AUTH_RECEIPT_MISSING_EXPECTED_GPU_UUID", str(ctx_null.exception))

            # 7g. Tampered gate0_test_sha256 (4th file!) -> fail closed
            r_bad_g0 = copy.deepcopy(base_rcpt)
            r_bad_g0["gate0_test_sha256"] = "0" * 64
            p_bad_g0 = tmp_path / "r_bad_g0.json"
            p_bad_g0.write_text(json.dumps(r_bad_g0), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_g0:
                worker.validate_gpu_authorization_receipt_v5(
                    p_bad_g0, approval_manifest_path=manifest_path
                )
            self.assertIn("ERR_AUTH_RECEIPT_SHA_MISMATCH:gate0_test_sha256", str(ctx_g0.exception))

            # 7h. Wrong expected_torch_version -> fail closed (without importing torch!)
            r_bad_torch = copy.deepcopy(base_rcpt)
            r_bad_torch["expected_torch_version"] = "99.99.99+fake"
            p_bad_torch = tmp_path / "r_bad_torch.json"
            p_bad_torch.write_text(json.dumps(r_bad_torch), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_tv:
                worker.validate_gpu_authorization_receipt_v5(
                    p_bad_torch, approval_manifest_path=manifest_path
                )
            self.assertIn("ERR_AUTH_RECEIPT_TORCH_VERSION_MISMATCH", str(ctx_tv.exception))

            # 7i. Non-zero external_drift_tolerance_bytes -> fail closed
            r_bad_tol = copy.deepcopy(base_rcpt)
            r_bad_tol["external_drift_tolerance_bytes"] = 64 * worker.MIB_BYTES
            p_bad_tol = tmp_path / "r_bad_tol.json"
            p_bad_tol.write_text(json.dumps(r_bad_tol), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_tol:
                worker.validate_gpu_authorization_receipt_v5(
                    p_bad_tol, approval_manifest_path=manifest_path
                )
            self.assertIn("ERR_AUTH_RECEIPT_NONZERO_EXTERNAL_DRIFT_TOLERANCE", str(ctx_tol.exception))

            # 7j. Excess max_post_cleanup_context_bytes (> 1 GiB) -> fail closed
            r_bad_ctx = copy.deepcopy(base_rcpt)
            r_bad_ctx["max_post_cleanup_context_bytes"] = 2 * worker.GIB_BYTES
            p_bad_ctx = tmp_path / "r_bad_ctx.json"
            p_bad_ctx.write_text(json.dumps(r_bad_ctx), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_ctx:
                worker.validate_gpu_authorization_receipt_v5(
                    p_bad_ctx, approval_manifest_path=manifest_path
                )
            self.assertIn("ERR_AUTH_RECEIPT_INVALID_MAX_POST_CLEANUP_CONTEXT_BYTES", str(ctx_ctx.exception))

            # 7k. Strict Parent/Child Identity Separation in `gpu-live`:
            # Non-root / nobody calling controller `--mode gpu-live` MUST ALWAYS be rejected!
            nobody_ledger = tmp_path / "nobody_ledger_0700"
            if os.geteuid() == 0:
                os.mkdir(str(nobody_ledger), 0o700)
                os.chown(nobody_ledger, worker.NOBODY_UID, worker.NOBODY_GID)

                def _drop_nobody() -> None:
                    os.setgroups([])
                    os.setgid(worker.NOBODY_GID)
                    os.setuid(worker.NOBODY_UID)

                proc_nb_gpu = subprocess.run(
                    [
                        sys.executable,
                        *_isolated_python_flags(),
                        str(CONTROLLER_PATH),
                        "--mode",
                        "gpu-live",
                        "--ledger-dir",
                        str(nobody_ledger),
                        "--output-dir",
                        str(tmp_path / "out_nobody_gpu"),
                    ],
                    env=env,
                    preexec_fn=_drop_nobody,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_nb_gpu.returncode, 0)
                self.assertIn(
                    "ERR_GPU_LIVE_CONTROLLER_REQUIRES_ROOT_FOR_PARENT_CHILD_SEPARATION",
                    proc_nb_gpu.stderr,
                )
            else:
                proc_nb_gpu = subprocess.run(
                    [
                        sys.executable,
                        *_isolated_python_flags(),
                        str(CONTROLLER_PATH),
                        "--mode",
                        "gpu-live",
                        "--ledger-dir",
                        str(ledger_dir),
                        "--output-dir",
                        str(tmp_path / "out_nobody_gpu"),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertNotEqual(proc_nb_gpu.returncode, 0)
                self.assertIn(
                    "ERR_GPU_LIVE_CONTROLLER_REQUIRES_ROOT_FOR_PARENT_CHILD_SEPARATION",
                    proc_nb_gpu.stderr,
                )

    # ------------------------------------------------------------------
    # TEST 8: Real nobody kernel EACCES probe + kernel seccomp-bpf network isolation
    # ------------------------------------------------------------------
    def test_08_real_nobody_eacces_and_seccomp_network_isolation(self) -> None:
        caller_euid = os.geteuid()

        with _make_traversable_tmpdir("phase7_v5_iso_") as tmp_dir:
            probe_paths: List[str] = []
            if caller_euid == 0:
                temp_vault = Path(tmp_dir) / "syn_vault_0700"
                os.mkdir(str(temp_vault), 0o700)
                os.chown(temp_vault, 0, 0)
                os.chmod(temp_vault, 0o700)
                (temp_vault / "dummy.txt").write_text("SYN_ONLY\n", encoding="utf-8")
                probe_paths.append(str(temp_vault))

            if worker.VAULT_EACCES_PROBE_PATH.exists():
                probe_paths.append(str(worker.VAULT_EACCES_PROBE_PATH))

            def _preexec_nobody_and_seccomp() -> None:
                if caller_euid == 0:
                    os.setgroups([])
                    os.setgid(worker.NOBODY_GID)
                    os.setuid(worker.NOBODY_UID)
                controller.install_kernel_seccomp_network_isolation()

            probe_code = (
                "import json, sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(THIS_DIR)!r})\n"
                "import phase7_h800_synthetic_sentinel_worker_v5 as w\n"
                f"paths = {probe_paths!r}\n"
                "out = {\n"
                "    'eacces': [w.probe_vault_eacces(Path(p)) for p in paths],\n"
                "    'net': w.probe_network_isolation(),\n"
                "}\n"
                "print(json.dumps(out))\n"
            )
            proc = subprocess.run(
                [sys.executable, *_isolated_python_flags(), "-c", probe_code],
                env=_cpu_env(),
                preexec_fn=_preexec_nobody_and_seccomp,
                close_fds=True,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            res = json.loads(proc.stdout)

            net = res["net"]
            self.assertTrue(net["network_isolation_verified"], msg=f"Net iso failed: {net}")
            self.assertEqual(net["no_new_privs"], 1)
            self.assertEqual(net["seccomp_mode"], 2)
            self.assertGreaterEqual(net["seccomp_filters"], 1)
            self.assertTrue(net["af_inet_blocked"])
            self.assertEqual(net["af_inet_errno"], errno.EACCES)
            self.assertTrue(net["af_inet6_blocked"])
            self.assertTrue(net["af_packet_blocked"])
            self.assertTrue(net["af_vsock_blocked"])
            self.assertTrue(net["af_unix_allowed"])

            for er in res["eacces"]:
                self.assertEqual(er["uid"], worker.NOBODY_UID)
                self.assertEqual(er["gid"], worker.NOBODY_GID)
                self.assertEqual(er["groups"], [])
                self.assertTrue(er["eacces_confirmed"], msg=f"EACCES failed: {er}")
                self.assertEqual(er["errno"], errno.EACCES)

            if caller_euid == 0:
                root_probe = worker.probe_vault_eacces(worker.VAULT_EACCES_PROBE_PATH)
                self.assertEqual(root_probe["status"], "SKIPPED_ROOT_CALLER_NO_VAULT_READ")

            sys.stdout.write(
                "\nGATE0_V5_NETWORK_ISOLATION=" + json.dumps(net, sort_keys=True) + "\n"
            )

    # ------------------------------------------------------------------
    # TEST 9: Static AST hygiene (0 ast.Assert, 0 banned imports, 0 _v1/_v2/_v3/_v4 imports,
    #         0 independent_manifest_file_verified=False fallback) & Spec V5 Markdown tables
    # ------------------------------------------------------------------
    def test_09_static_ast_hygiene_and_spec_v5_markdown_tables(self) -> None:
        for py_path in ALL_V5_PY_FILES:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))

            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], msg=f"ast.Assert in {py_path.name}: {asserts}")

            found_net: List[str] = []
            found_ws: List[str] = []
            found_cross_ver: List[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in BANNED_NETWORK_IMPORTS:
                            found_net.append(f"{alias.name}@L{node.lineno}")
                        if root in FORBIDDEN_WORKSPACE_IMPORTS:
                            found_ws.append(f"{alias.name}@L{node.lineno}")
                        if any(tag in alias.name for tag in ("_v1", "_v2", "_v3", "_v4")):
                            found_cross_ver.append(f"{alias.name}@L{node.lineno}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    if root in BANNED_NETWORK_IMPORTS:
                        found_net.append(f"{node.module}@L{node.lineno}")
                    if root in FORBIDDEN_WORKSPACE_IMPORTS:
                        found_ws.append(f"{node.module}@L{node.lineno}")
                    if any(tag in node.module for tag in ("_v1", "_v2", "_v3", "_v4")):
                        found_cross_ver.append(f"{node.module}@L{node.lineno}")

            self.assertEqual(found_net, [], msg=f"Banned network imports in {py_path.name}: {found_net}")
            self.assertEqual(found_ws, [], msg=f"Forbidden workspace imports in {py_path.name}: {found_ws}")
            self.assertEqual(
                found_cross_ver,
                [],
                msg=f"Cross-version _v1/_v2/_v3/_v4 imports in {py_path.name}: {found_cross_ver}",
            )
            self.assertIn("THIS_DIR = Path(__file__).resolve().parent", src)
            self.assertIn("sys.path.insert(0, str(THIS_DIR))", src)

        w_src = WORKER_PATH.read_text(encoding="utf-8")
        for tok in WORKER_FORBIDDEN_TOKENS:
            self.assertNotIn(tok, w_src, msg=f"Forbidden token {tok!r} in worker V5")
        self.assertNotIn('"independent_manifest_file_verified": False', w_src)

        c_src = CONTROLLER_PATH.read_text(encoding="utf-8")
        for tok in CONTROLLER_FORBIDDEN_TOKENS:
            self.assertNotIn(tok, c_src, msg=f"Forbidden token {tok!r} in controller V5")
        self.assertNotIn('"independent_manifest_file_verified": False', c_src)

        # Pure-stdlib invariant: neither torch nor protenix imported during Gate 0 tests 01-09!
        for forbidden_mod in ("torch", "protenix"):
            self.assertFalse(
                any(k == forbidden_mod or k.startswith(forbidden_mod + ".") for k in sys.modules),
                msg=f"Unexpected import of {forbidden_mod} in parent test/controller process",
            )

        spec_lines = SPEC_PATH.read_text(encoding="utf-8").splitlines()
        active_cols: Optional[int] = None
        table_count = 0
        mismatches: List[str] = []
        escaped_pipes: List[int] = []
        optional_manifest_lines: List[int] = []
        for lineno, line in enumerate(spec_lines, start=1):
            stripped = line.strip()
            low = stripped.lower()
            if "optional" in low and ("approval-manifest" in low or "approval manifest" in low):
                # Allow only retrospective description of the V3 gap that was removed!
                if "v3" not in low:
                    optional_manifest_lines.append(lineno)
            if stripped.startswith("|") and stripped.endswith("|"):
                if r"\|" in stripped:
                    escaped_pipes.append(lineno)
                col_count = len([c.strip() for c in stripped[1:-1].split("|")])
                if active_cols is None:
                    active_cols = col_count
                    table_count += 1
                elif col_count != active_cols:
                    mismatches.append(f"L{lineno}: expected {active_cols}, got {col_count}")
            else:
                active_cols = None
        self.assertGreaterEqual(table_count, 5)
        self.assertEqual(mismatches, [], msg=f"Markdown table mismatches: {mismatches}")
        self.assertEqual(escaped_pipes, [], msg=f"Escaped pipes in Spec V5 tables: {escaped_pipes}")
        self.assertEqual(
            optional_manifest_lines,
            [],
            msg=f"Unexpected 'optional' approval-manifest wording in Spec V5: {optional_manifest_lines}",
        )

    # ------------------------------------------------------------------
    # TEST 10: Real 5-cell Protenix CPU featurization + 2x isolated cold-start dry-runs
    # ------------------------------------------------------------------
    def test_10_real_5cell_featurization_and_2x_isolated_coldstart_dryrun(self) -> None:
        iso_flags = _isolated_python_flags()
        expected_opt = 1 if not __debug__ else 0
        env = _cpu_env()
        worker_sha = worker.sha256_file(WORKER_PATH)

        with _make_traversable_tmpdir("phase7_v5_coldstart_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            out_dir_1 = tmp_path / "cold_run_1"
            out_dir_2 = tmp_path / "cold_run_2"

            cmd1 = [
                sys.executable,
                *iso_flags,
                str(CONTROLLER_PATH),
                "--mode",
                "cpu-dryrun",
                "--ledger-dir",
                str(ledger_dir),
                "--output-dir",
                str(out_dir_1),
                "--run-id",
                "cold_start_v5_1",
                "--expected-worker-sha256",
                worker_sha,
            ]
            cmd2 = [
                sys.executable,
                *iso_flags,
                str(CONTROLLER_PATH),
                "--mode",
                "cpu-dryrun",
                "--ledger-dir",
                str(ledger_dir),
                "--output-dir",
                str(out_dir_2),
                "--run-id",
                "cold_start_v5_2",
                "--expected-worker-sha256",
                worker_sha,
            ]

            p1 = subprocess.Popen(cmd1, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p2 = subprocess.Popen(cmd2, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            out1, err1 = p1.communicate(timeout=1800)
            out2, err2 = p2.communicate(timeout=1800)

            self.assertEqual(p1.returncode, 0, msg=f"Cold run 1 failed: {err1}")
            self.assertEqual(p2.returncode, 0, msg=f"Cold run 2 failed: {err2}")

            term1 = json.loads((ledger_dir / "terminal_cold_start_v5_1.json").read_text(encoding="utf-8"))
            term2 = json.loads((ledger_dir / "terminal_cold_start_v5_2.json").read_text(encoding="utf-8"))
            rep1 = json.loads((out_dir_1 / controller.WORKER_REPORT_FILENAME).read_text(encoding="utf-8"))
            rep2 = json.loads((out_dir_2 / controller.WORKER_REPORT_FILENAME).read_text(encoding="utf-8"))

            for term, rep, stdout_str in ((term1, rep1, out1), (term2, rep2, out2)):
                self.assertEqual(term["status"], "VERIFIED_PASS")
                self.assertEqual(term["final_exit_code"], 0)
                self.assertEqual(term["worker_returncode"], 0)
                self.assertTrue(term["deep_verification"]["verified"])
                self.assertEqual(stdout_str.strip(), rep["deterministic_payload_sha256"])
                self.assertEqual(term["deterministic_payload_sha256"], rep["deterministic_payload_sha256"])
                op = rep["operational_metadata"]
                self.assertEqual(op["sys_flags"]["isolated"], 1)
                self.assertEqual(op["sys_flags"]["dont_write_bytecode"], 1)
                self.assertEqual(op["sys_flags"]["ignore_environment"], 1)
                self.assertEqual(op["sys_flags"]["optimize"], expected_opt)
                self.assertEqual(op["cuda_visible_devices"], "")
                self.assertTrue(op["network_isolation"]["network_isolation_verified"])
                self.assertEqual(op["runtime_versions"], INSTALLED_VERSIONS)
                if os.geteuid() == 0 or os.getuid() == worker.NOBODY_UID:
                    self.assertEqual(op["uid"], worker.NOBODY_UID)
                    self.assertEqual(op["gid"], worker.NOBODY_GID)
                    self.assertEqual(op["groups"], [])
                    if worker.VAULT_EACCES_PROBE_PATH.exists():
                        self.assertTrue(op["eacces_probe"]["eacces_confirmed"])

                cells = {c["cell_id"]: c for c in rep["deterministic_payload"]["featurized_cells"]}
                self.assertEqual(list(cells.keys()), list(worker.SYNTHETIC_CELL_IDS))
                self.assertEqual(cells["SYN_512_STD"]["n_atoms"], 5931)
                self.assertEqual(cells["SYN_700_LO"]["n_atoms"], 8061)
                self.assertEqual(cells["SYN_701_HI"]["n_atoms"], 8167)
                self.assertEqual(cells["SYN_896_ATOMHEAVY"]["n_atoms"], 13222)
                self.assertEqual(cells["SYN_1024_DEEPMSA"]["n_atoms"], 11754)
                self.assertEqual(cells["SYN_1024_DEEPMSA"]["prot_unpaired_num_alignments"], 512)
                self.assertEqual(cells["SYN_1024_DEEPMSA"]["n_msa_rows"], 513)

            self.assertNotEqual(rep1["operational_metadata"]["pid"], rep2["operational_metadata"]["pid"])
            self.assertEqual(
                worker.canonical_json_bytes(rep1["deterministic_payload"]),
                worker.canonical_json_bytes(rep2["deterministic_payload"]),
            )
            self.assertEqual(
                rep1["deterministic_payload_sha256"],
                rep2["deterministic_payload_sha256"],
            )

            sys.stdout.write(
                "\nGATE0_V5_COLDSTART_2X_DETERMINISTIC_PAYLOAD_SHA256="
                + rep1["deterministic_payload_sha256"]
                + "\n"
            )
            sys.stdout.write(
                "GATE0_V5_5CELL_FEATURE_SHAS="
                + json.dumps(
                    {
                        c["cell_id"]: c["unified_feature_sha256"]
                        for c in rep1["deterministic_payload"]["featurized_cells"]
                    },
                    sort_keys=True,
                )
                + "\n"
            )


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestPhase7H800SentinelGate0V5)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
