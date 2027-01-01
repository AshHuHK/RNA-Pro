#!/usr/bin/env python3
"""
Gate 0 Pure-CPU Verification Suite for Phase 7 Stage-1A Synthetic 1x H800 Sentinel (V2).

Hard Guarantees:
- 100% pure-CPU (`CUDA_VISIBLE_DEVICES=""` strictly enforced at startup — ZERO GPU execution!).
- ZERO real PDB/mmCIF/metadata/sealed-vault reads (only synthetic `SYN_*` sequences and kernel
  `EACCES` permission probes as unprivileged `nobody`).
- ZERO `ast.Assert` statements (identical execution under `-I -B` and `-O -I -B`).
- ZERO banned network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`) and
  ZERO forbidden workspace imports (`ash_proj`, `phase3_rnp_wetlab`, `phase1b_ranking`).
- Passes 100% under:
    1. `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v2.py`
    2. `PROTENIX_PY -O -I -B test_phase7_h800_sentinel_gate0_v2.py`
    3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v2.py`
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

import phase7_h800_synthetic_sentinel_worker_v2 as worker  # noqa: E402
import run_phase7_h800_sentinel_controller_v2 as controller  # noqa: E402

WORKER_PATH = THIS_DIR / "phase7_h800_synthetic_sentinel_worker_v2.py"
CONTROLLER_PATH = THIS_DIR / "run_phase7_h800_sentinel_controller_v2.py"
TEST_PATH = THIS_DIR / "test_phase7_h800_sentinel_gate0_v2.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V2.md"

ALL_V2_PY_FILES = (WORKER_PATH, CONTROLLER_PATH, TEST_PATH)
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


def _build_valid_v2_receipt(
    *,
    run_id: str,
    worker_path: Path,
    output_dir: Path,
    ledger_dir: Path,
    lock_path: Path,
    expected_gpu_uuid: Optional[str] = TEST_GPU_UUID,
    feature_shas: Optional[Dict[str, str]] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    return {
        "schema": worker.AUTH_RECEIPT_SCHEMA,
        "run_id": run_id,
        "approved_git_commit": TEST_GIT_COMMIT,
        "authorized_by": "GATE0_V2_UNIT_TEST_ONLY",
        "authorization_status": worker.AUTH_STATUS_REQUIRED,
        "synthetic_only_confirmed": True,
        "zero_real_pdb_access_confirmed": True,
        "worker_sha256": worker.sha256_file(worker_path),
        "controller_sha256": worker.sha256_file(CONTROLLER_PATH),
        "spec_sha256": worker.sha256_file(SPEC_PATH),
        "protenix_v2_ckpt_sha256": worker.EXPECTED_PROTENIX_V2_SHA256,
        "components_cif_sha256": worker.EXPECTED_COMPONENTS_CIF_SHA256,
        "protenix_py_realpath": os.path.realpath(worker.PROTENIX_PY),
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
        "external_drift_tolerance_bytes": worker.DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
        "timeout_s": timeout_s,
    }


def _build_clean_synthetic_gpu_report(
    *,
    run_id: str,
    feature_shas: Dict[str, str],
    expected_opt: int,
    gpu_uuid: str = TEST_GPU_UUID,
) -> Dict[str, Any]:
    """Construct a fully compliant synthetic gpu-live worker report for controller verification tests."""
    G = worker.GIB_BYTES
    eff_cap = 58 * G
    hard_cap = 60 * G
    min_free = 8 * G
    tot_b = 80 * G
    base_used = 10 * G

    feat_cells: List[Dict[str, Any]] = []
    rt_cells: List[Dict[str, Any]] = []
    for cell in worker.SYNTHETIC_STRESS_MATRIX:
        feat_cells.append(
            {
                "cell_id": cell.cell_id,
                "n_tokens": cell.n_tokens,
                "n_protein_aa": cell.n_protein_aa,
                "n_rna_nt": cell.n_rna_nt,
                "n_atoms": cell.n_tokens * 12,
                "n_msa_rows": cell.msa_a3m_rows + 1,
                "chunk_size": cell.expected_chunk_size,
                "unified_feature_sha256": feature_shas[cell.cell_id],
                "all_features_finite": True,
            }
        )
        stages = {}
        for st_name in worker.REQUIRED_STAGE_CHECKPOINTS:
            stages[st_name] = worker.evaluate_vram_guard_bytes(
                allocated_bytes=20 * G,
                reserved_bytes=26 * G,
                peak_reserved_bytes=28 * G,
                free_bytes=42 * G,
                total_bytes=tot_b,
                gpu_used_bytes=38 * G,
                self_smi_bytes=28 * G,
                baseline_used_bytes=base_used,
                effective_cap_bytes=eff_cap,
                hard_incremental_cap_bytes=hard_cap,
                min_free_bytes=min_free,
            )
        rt_cells.append(
            {
                "cell_id": cell.cell_id,
                "status": worker.STATUS_PASS_WITHIN_CAP_BYTES,
                "n_tokens": cell.n_tokens,
                "n_atoms": cell.n_tokens * 12,
                "n_msa_rows": cell.msa_a3m_rows + 1,
                "chunk_size": cell.expected_chunk_size,
                "total_s": 100.0,
                "allocated_bytes": 20 * G,
                "reserved_bytes": 26 * G,
                "peak_reserved_bytes": 28 * G,
                "free_bytes": 42 * G,
                "total_bytes": tot_b,
                "gpu_used_bytes": 38 * G,
                "self_smi_bytes": 28 * G,
                "total_incremental_used_bytes": 28 * G,
                "stage_vram_checkpoints": stages,
                "all_outputs_finite": True,
                "n_decoys_scored": 10,
                "gpu_occupier_non_interference_ok": True,
            }
        )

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
        "sentinel_verdict": "PASS",
        "exit_code": 0,
        "uid": worker.NOBODY_UID,
        "euid": worker.NOBODY_UID,
        "gid": worker.NOBODY_GID,
        "egid": worker.NOBODY_GID,
        "groups": [],
        "sys_flags": {
            "isolated": 1,
            "dont_write_bytecode": 1,
            "ignore_environment": 1,
            "optimize": expected_opt,
        },
        "eacces_probe": {"eacces_confirmed": True, "errno": errno.EACCES, "status": "EACCES_CONFIRMED"},
        "network_isolation": {
            "network_isolation_mechanism": "prctl_no_new_privs_seccomp_bpf_block_af_inet_af_inet6_af_packet_af_vsock",
            "no_new_privs": 1,
            "seccomp_mode": 2,
            "seccomp_filters": 1,
            "af_inet_blocked": True,
            "af_inet6_blocked": True,
            "af_packet_blocked": True,
            "af_vsock_blocked": True,
            "network_isolation_verified": True,
        },
        "device_identity": {
            "device_count": 1,
            "gpu_uuid": gpu_uuid,
            "cuda_device_name": "NVIDIA H800 80GB HBM3",
            "smi_gpu_name": "NVIDIA H800",
        },
        "admission": {
            "admitted": True,
            "effective_total_incremental_cap_bytes": eff_cap,
            "hard_incremental_cap_bytes": hard_cap,
            "min_free_bytes": min_free,
        },
        "cells_dispatched": 5,
        "first_failure_reason": None,
        "per_cell_runtime_metrics": rt_cells,
        "job_high_water_ledger": {
            "job_peak_allocated_bytes": 20 * G,
            "job_peak_reserved_bytes": 28 * G,
            "job_peak_self_smi_bytes": 28 * G,
            "job_peak_gpu_used_bytes": 38 * G,
            "job_peak_total_incremental_bytes": 28 * G,
            "job_min_free_bytes": 42 * G,
            "records_count": 30,
        },
        "background_monitor": {
            "tick_count": 5,
            "error_count": 0,
            "monitor_min_free_bytes": 42 * G,
            "monitor_max_gpu_used_bytes": 38 * G,
            "monitor_max_self_smi_bytes": 28 * G,
            "monitor_max_total_incremental_bytes": 28 * G,
            "monitor_external_violation": None,
            "monitor_telemetry_error": None,
            "violation": None,
        },
        "external_coexistence_audit": {
            "all_checks_non_interference_ok": True,
            "checkpoint_audits": [],
        },
        "post_cleanup_audit": {
            "cleanup_verified_ok": True,
            "non_interference_ok": True,
        },
        "safe_operating_envelope": {
            "sentinel_verdict": "PASS",
            "all_5_cells_passed": True,
            "observed_completed_cells": list(worker.SYNTHETIC_CELL_IDS),
            "not_run_cell_ids": [],
            "failed_cell_ids": [],
            "continuous_upper_bound_claimed": False,
            "extrapolation_across_failure_forbidden": True,
        },
    }
    return {
        "deterministic_payload": det_payload,
        "deterministic_payload_sha256": det_sha,
        "operational_metadata": op_meta,
    }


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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Execute the REAL `worker.execute_gpu_sentinel_loop` on anonymous scalar/stub callbacks.
    Zero CUDA/GPU calls! Records exact lifecycle call order (`events`).
    """
    G = worker.GIB_BYTES
    self_pid = 424242
    occ_pid = 10101
    events: List[str] = []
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
        "monitor_spike_triggered": False,
    }
    state_lock = threading.Lock()

    @contextmanager
    def _acquire_lock() -> Iterator[Dict[str, Any]]:
        events.append("lock_acquire")
        state["lock_held"] = True
        try:
            yield {"lock_path": "/tmp/synthetic_test.lock", "pid": self_pid}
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
        with state_lock:
            if state["telemetry_broken"]:
                raise worker.TelemetryUnavailableError("TELEMETRY_UNAVAILABLE:simulated_smi_failure")
            apps = [dict(a) for a in state["ext_apps"]]
            if state["smi_self_bytes"] > 0:
                apps.append(
                    {
                        "gpu_uuid": gpu_uuid,
                        "pid": self_pid,
                        "process_name": "python worker_v2.py",
                        "used_bytes": state["smi_self_bytes"],
                        "cmdline": "python worker_v2.py",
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
        with state_lock:
            state["cuda_allocated"] = 0
            state["cuda_reserved"] = 0
            state["smi_self_bytes"] = 0
            state["smi_gpu_used"] = baseline_used_bytes
            state["smi_gpu_free"] = baseline_free_bytes
            state["cuda_free"] = baseline_free_bytes

    def _run_cell(
        cell: worker.SyntheticCellSpec,
        idx: int,
        _model: Any,
        checkpoint_fn: Any,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        events.append(f"dispatch_cell:{idx}:{cell.cell_id}")
        # Vary per-cell peak in clean control so Cell 2 peaks higher than Cell 5
        # (proves cumulative high-water ledger is NOT erased by per-cell reset_peak_mem!)
        clean_peaks_gib = (22, 42, 34, 38, 36)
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
                    elif anomaly == "oom":
                        pass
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
                    elif anomaly == "numeric_nan":
                        pass
                    elif anomaly == "monitor_transient_ext_jump":
                        state["ext_apps"] = [
                            {
                                "gpu_uuid": TEST_GPU_UUID,
                                "pid": occ_pid,
                                "process_name": "python /opt/gpu_occupier.py",
                                "used_bytes": baseline_used_bytes + 2 * G,
                                "cmdline": "python /opt/gpu_occupier.py",
                            }
                        ]

            if anomaly == "oom" and idx == anomaly_cell_idx and st_name == anomaly_stage:
                raise worker.SimulatedCudaOomError("CUDA out of memory (anonymous scalar replay)")
            if anomaly == "numeric_nan" and idx == anomaly_cell_idx and st_name == anomaly_stage:
                raise worker.NumericOrIntegrityError(f"ERR_NONFINITE_TRUNK_OUTPUT:{cell.cell_id}")
            if anomaly == "monitor_transient_ext_jump" and idx == anomaly_cell_idx and st_name == anomaly_stage:
                # Sleep briefly so background monitor catches the violation, then revert before checkpoint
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

    res = worker.execute_gpu_sentinel_loop(
        matrix=worker.SYNTHETIC_STRESS_MATRIX,
        self_pid=self_pid,
        expected_gpu_uuid=expected_gpu_uuid,
        max_incremental_bytes=worker.MAX_INCREMENTAL_BYTES,
        min_free_bytes=worker.MIN_FREE_BYTES,
        safety_margin_bytes=worker.DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES,
        min_required_model_headroom_bytes=worker.MIN_REQUIRED_MODEL_HEADROOM_BYTES,
        external_drift_tolerance_bytes=worker.DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
        monitor_interval_s=monitor_interval_s,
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
    return res, {"events": events, "state": state}


class TestPhase7H800SentinelGate0V2(unittest.TestCase):
    """Gate 0 pure-CPU verification of Phase 7 Stage-1A H800 Sentinel V2."""

    # ------------------------------------------------------------------
    # TEST 1: Exact 1-byte VRAM boundaries, admission, & single-H800 UUID check
    # ------------------------------------------------------------------
    def test_01_exact_1byte_vram_boundary_and_admission_matrix(self) -> None:
        G = worker.GIB_BYTES
        # Exact 60 GiB / 8 GiB -> PASS
        r_exact = worker.evaluate_vram_guard_bytes(
            allocated_bytes=52 * G,
            reserved_bytes=worker.MAX_INCREMENTAL_BYTES,
            peak_reserved_bytes=worker.MAX_INCREMENTAL_BYTES,
            free_bytes=worker.MIN_FREE_BYTES,
            total_bytes=80 * G,
            gpu_used_bytes=worker.MAX_INCREMENTAL_BYTES,
            baseline_used_bytes=0,
            effective_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            hard_incremental_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertTrue(r_exact["passed"])
        self.assertEqual(r_exact["status"], worker.STATUS_PASS_WITHIN_CAP_BYTES)
        self.assertEqual(r_exact["peak_reserved_bytes"], 64_424_509_440)
        self.assertEqual(r_exact["free_bytes"], 8_589_934_592)
        self.assertIs(type(r_exact["peak_reserved_bytes"]), int)
        self.assertIs(type(r_exact["free_bytes"]), int)

        # 60 GiB + 1 byte -> FAIL
        r_hi1 = worker.evaluate_vram_guard_bytes(
            allocated_bytes=52 * G,
            reserved_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
            peak_reserved_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
            free_bytes=12 * G,
            total_bytes=80 * G,
            gpu_used_bytes=worker.MAX_INCREMENTAL_BYTES + 1,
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
            baseline_used_bytes=0,
            effective_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            hard_incremental_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertFalse(r_lo1["passed"])
        self.assertIn("FREE_VRAM_BELOW_MIN_FREE_BYTES", r_lo1["breach_reasons"])

        # Non-PyTorch self_smi 60 GiB + 1 byte (even when peak_reserved = 58 GiB) -> FAIL
        r_smi = worker.evaluate_vram_guard_bytes(
            allocated_bytes=50 * G,
            reserved_bytes=58 * G,
            peak_reserved_bytes=58 * G,
            free_bytes=12 * G,
            total_bytes=80 * G,
            gpu_used_bytes=60 * G + 1,
            self_smi_bytes=60 * G + 1,
            baseline_used_bytes=0,
            effective_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            hard_incremental_cap_bytes=worker.MAX_INCREMENTAL_BYTES,
            min_free_bytes=worker.MIN_FREE_BYTES,
        )
        self.assertFalse(r_smi["passed"])
        self.assertIn("TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES", r_smi["breach_reasons"])

        # Float or bool must be rejected strictly
        with self.assertRaises(ValueError):
            worker.evaluate_vram_guard_bytes(
                allocated_bytes=10.5,  # type: ignore[arg-type]
                reserved_bytes=10,
                peak_reserved_bytes=10,
                free_bytes=10 * G,
                total_bytes=80 * G,
                gpu_used_bytes=10,
            )

        # Pre-load admission checks
        adm_zero = worker.compute_preload_admission(
            baseline_total_bytes=80 * G,
            baseline_used_bytes=70 * G,
            baseline_free_bytes=10 * G,
        )
        self.assertFalse(adm_zero["admitted"])
        self.assertEqual(adm_zero["failure_reason"], "ADMISSION_INSUFFICIENT_FREE_VRAM")
        self.assertEqual(adm_zero["effective_total_incremental_cap_bytes"], 0)

        adm_headroom = worker.compute_preload_admission(
            baseline_total_bytes=80 * G,
            baseline_used_bytes=62 * G,
            baseline_free_bytes=18 * G,
        )
        self.assertFalse(adm_headroom["admitted"])
        self.assertIn("EFFECTIVE_CAP_BELOW_MIN_REQUIRED_MODEL_HEADROOM", adm_headroom["rejection_reasons"])

        adm_ok = worker.compute_preload_admission(
            baseline_total_bytes=80 * G,
            baseline_used_bytes=10 * G,
            baseline_free_bytes=70 * G,
        )
        self.assertTrue(adm_ok["admitted"])
        self.assertEqual(adm_ok["hard_incremental_cap_bytes"], 60 * G)
        self.assertEqual(adm_ok["effective_total_incremental_cap_bytes"], 58 * G)
        self.assertAlmostEqual(adm_ok["per_process_memory_fraction"], 58.0 / 80.0, places=6)

        # Single-H800 & UUID correspondence
        smi_ok = worker.parse_nvidia_smi_gpu_query(
            f"{TEST_GPU_UUID}, NVIDIA H800, 81559, 10240, 71319\n"
        )
        ver_ok = worker.verify_single_h800_device_and_uuid(
            device_info={
                "device_count": 1,
                "device_name": "NVIDIA H800 80GB HBM3",
                "device_uuid": TEST_BARE_UUID,
            },
            smi_gpus=smi_ok,
            expected_gpu_uuid=TEST_GPU_UUID,
        )
        self.assertEqual(ver_ok["gpu_uuid"], TEST_GPU_UUID)

        # Reject multi-GPU, non-H800, and UUID mismatch
        with self.assertRaises(worker.SentinelStopError):
            worker.verify_single_h800_device_and_uuid(
                device_info={"device_count": 2, "device_name": "NVIDIA H800", "device_uuid": TEST_BARE_UUID},
                smi_gpus=smi_ok,
            )
        with self.assertRaises(worker.SentinelStopError):
            worker.verify_single_h800_device_and_uuid(
                device_info={"device_count": 1, "device_name": "NVIDIA A100", "device_uuid": TEST_BARE_UUID},
                smi_gpus=smi_ok,
            )
        with self.assertRaises(worker.SentinelStopError):
            worker.verify_single_h800_device_and_uuid(
                device_info={"device_count": 1, "device_name": "NVIDIA H800", "device_uuid": TEST_BARE_UUID},
                smi_gpus=smi_ok,
                expected_gpu_uuid="GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            )

    # ------------------------------------------------------------------
    # TEST 2: Anonymous execute_gpu_sentinel_loop stop-on-first-anomaly regressions
    # ------------------------------------------------------------------
    def test_02_anonymous_gpu_loop_stop_on_first_anomaly_regressions(self) -> None:
        G = worker.GIB_BYTES

        # (a)-(g): 7 Cell-1 anomalies MUST ALL stop at Cell 1, mark Cells 2-5 NOT_RUN,
        # observed_completed_cells == [], verdict == FAILED, exit_code == 2!
        cell1_cases = [
            ("peak_61gib", "PEAK_RESERVED_EXCEEDED_CAP_BYTES"),
            ("free_7gib", "FREE_VRAM_BELOW_MIN_FREE_BYTES"),
            ("oom", "CUDA_OOM"),
            ("ext_disappeared", "EXTERNAL_OCCUPIER_DISAPPEARED"),
            ("ext_jump_2gib", "EXTERNAL_GPU_MEMORY_CHANGED"),
            ("ext_new_pid", "NEW_EXTERNAL_GPU_PROCESS_DETECTED"),
            ("telemetry_missing", "TELEMETRY_UNAVAILABLE"),
        ]
        for anomaly_key, expected_reason in cell1_cases:
            res, meta = _make_anonymous_loop_harness(anomaly=anomaly_key, anomaly_cell_idx=0)
            env = res["safe_operating_envelope"]
            self.assertEqual(res["sentinel_verdict"], "FAILED", msg=f"case={anomaly_key}")
            self.assertEqual(res["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION, msg=f"case={anomaly_key}")
            self.assertEqual(res["cells_dispatched"], 1, msg=f"case={anomaly_key}")
            self.assertEqual(res["first_failure_cell_id"], "SYN_512_STD", msg=f"case={anomaly_key}")
            self.assertEqual(res["first_failure_reason"], expected_reason, msg=f"case={anomaly_key}")
            self.assertIsNone(res["last_completed_cell_id"], msg=f"case={anomaly_key}")
            self.assertEqual(env["observed_completed_cells"], [], msg=f"case={anomaly_key}")
            self.assertFalse(env["all_5_cells_passed"], msg=f"case={anomaly_key}")
            self.assertFalse(env["continuous_upper_bound_claimed"], msg=f"case={anomaly_key}")
            self.assertTrue(env["extrapolation_across_failure_forbidden"], msg=f"case={anomaly_key}")
            self.assertEqual(env["max_observed_completed_tokens"], 0, msg=f"case={anomaly_key}")
            self.assertEqual(
                env["not_run_cell_ids"],
                ["SYN_700_LO", "SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
                msg=f"case={anomaly_key}",
            )
            self.assertEqual(res["wallclock_projections"]["per_tier_projections"], [], msg=f"case={anomaly_key}")
            self.assertGreaterEqual(meta["state"]["cleanup_count"], 2, msg=f"case={anomaly_key}")
            self.assertFalse(meta["state"]["lock_held"], msg=f"case={anomaly_key}")
            # Verify cells 2-5 were explicitly NOT_RUN in per_cell_runtime_metrics
            statuses = [r["status"] for r in res["per_cell_runtime_metrics"]]
            self.assertEqual(
                statuses,
                [
                    worker.STATUS_FAILED_RESOURCE_OR_COEXISTENCE,
                    worker.STATUS_NOT_RUN,
                    worker.STATUS_NOT_RUN,
                    worker.STATUS_NOT_RUN,
                    worker.STATUS_NOT_RUN,
                ],
                msg=f"case={anomaly_key}",
            )

        # (h): Cell 3 (SYN_701_HI) breach -> 3 dispatched, 2 completed, Cells 4-5 NOT_RUN, zero extrapolation!
        res_c3, _ = _make_anonymous_loop_harness(anomaly="peak_61gib", anomaly_cell_idx=2)
        env_c3 = res_c3["safe_operating_envelope"]
        self.assertEqual(res_c3["sentinel_verdict"], "FAILED")
        self.assertEqual(res_c3["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_c3["cells_dispatched"], 3)
        self.assertEqual(res_c3["first_failure_cell_id"], "SYN_701_HI")
        self.assertEqual(res_c3["last_completed_cell_id"], "SYN_700_LO")
        self.assertEqual(env_c3["observed_completed_cells"], ["SYN_512_STD", "SYN_700_LO"])
        self.assertEqual(env_c3["not_run_cell_ids"], ["SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"])
        self.assertEqual(env_c3["max_observed_completed_tokens"], 700)
        self.assertFalse(env_c3["all_5_cells_passed"])
        self.assertFalse(env_c3["continuous_upper_bound_claimed"])
        self.assertEqual(len(res_c3["wallclock_projections"]["per_tier_projections"]), 2)

        # (i): Clean 5-cell control -> PASS, lock-before-CUDA, cap-before-load, cumulative high-water preserved!
        res_ok, meta_ok = _make_anonymous_loop_harness(anomaly=None)
        env_ok = res_ok["safe_operating_envelope"]
        self.assertEqual(res_ok["sentinel_verdict"], "PASS")
        self.assertEqual(res_ok["exit_code"], worker.EXIT_OK)
        self.assertEqual(res_ok["cells_dispatched"], 5)
        self.assertEqual(env_ok["observed_completed_cells"], list(worker.SYNTHETIC_CELL_IDS))
        self.assertEqual(env_ok["not_run_cell_ids"], [])
        self.assertTrue(env_ok["all_5_cells_passed"])
        self.assertFalse(env_ok["continuous_upper_bound_claimed"])
        self.assertTrue(env_ok["extrapolation_across_failure_forbidden"])
        self.assertEqual(len(res_ok["wallclock_projections"]["per_tier_projections"]), 5)
        # Lock acquired BEFORE cuda_device_info; set_memory_fraction called BEFORE load_model
        ev = meta_ok["events"]
        self.assertLess(ev.index("lock_acquire"), ev.index("cuda_device_info"))
        self.assertLess(ev.index("set_memory_fraction"), ev.index("load_model"))
        self.assertAlmostEqual(meta_ok["state"]["memory_fraction_set"], 58.0 / 80.0, places=6)
        # Cumulative high-water ledger retained Cell 2's 42 GiB peak even though Cell 5 peaked at 36 GiB!
        hw = res_ok["job_high_water_ledger"]
        self.assertEqual(hw["job_peak_reserved_bytes"], 42 * G)
        self.assertEqual(hw["job_min_free_bytes"], 80 * G - (10 * G + 42 * G))
        self.assertEqual(meta_ok["state"]["reset_peak_count"], 5)
        self.assertGreaterEqual(res_ok["background_monitor"]["tick_count"], 1)
        self.assertTrue(res_ok["post_cleanup_audit"]["cleanup_verified_ok"])

        # (j): Numeric/integrity error in Cell 2 -> exit_code == 3, Cells 3-5 NOT_RUN
        res_num, _ = _make_anonymous_loop_harness(anomaly="numeric_nan", anomaly_cell_idx=1)
        self.assertEqual(res_num["sentinel_verdict"], "FAILED")
        self.assertEqual(res_num["exit_code"], worker.EXIT_NUMERIC_OR_INTEGRITY)
        self.assertEqual(res_num["cells_dispatched"], 2)
        self.assertEqual(res_num["safe_operating_envelope"]["observed_completed_cells"], ["SYN_512_STD"])
        self.assertEqual(
            res_num["safe_operating_envelope"]["not_run_cell_ids"],
            ["SYN_701_HI", "SYN_896_ATOMHEAVY", "SYN_1024_DEEPMSA"],
        )

        # (k): Pre-load admission rejection -> 0 cells dispatched, model NEVER loaded, all 5 NOT_RUN
        res_adm, meta_adm = _make_anonymous_loop_harness(
            baseline_free_bytes=10 * G, baseline_used_bytes=70 * G
        )
        self.assertEqual(res_adm["sentinel_verdict"], "FAILED")
        self.assertEqual(res_adm["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_adm["cells_dispatched"], 0)
        self.assertFalse(res_adm["model_loaded"])
        self.assertNotIn("load_model", meta_adm["events"])
        self.assertEqual(res_adm["first_failure_reason"], "ADMISSION_INSUFFICIENT_FREE_VRAM")
        self.assertEqual(
            res_adm["safe_operating_envelope"]["not_run_cell_ids"],
            list(worker.SYNTHETIC_CELL_IDS),
        )

        # (l): Independent background monitor catches transient external drift between checkpoints
        res_mon, _ = _make_anonymous_loop_harness(
            anomaly="monitor_transient_ext_jump", anomaly_cell_idx=0, monitor_interval_s=0.005
        )
        self.assertEqual(res_mon["sentinel_verdict"], "FAILED")
        self.assertEqual(res_mon["exit_code"], worker.EXIT_RESOURCE_COEXISTENCE_ADMISSION)
        self.assertEqual(res_mon["cells_dispatched"], 1)
        self.assertEqual(res_mon["first_failure_reason"], "EXTERNAL_GPU_MEMORY_CHANGED")
        self.assertIsNotNone(res_mon["background_monitor"]["monitor_external_violation"])

    # ------------------------------------------------------------------
    # TEST 3: Exclusive GPU flock contention AND zero chown/chmod mutation
    # ------------------------------------------------------------------
    def test_03_exclusive_gpu_lock_busy_and_zero_metadata_mutation(self) -> None:
        with _make_traversable_tmpdir("phase7_v2_lock_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            lock_path = tmp_path / "existing_h800.lock"
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o640)
            os.close(fd)
            os.chmod(lock_path, 0o640)  # test setup only
            st_before = os.lstat(str(lock_path))

            probe_code = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(THIS_DIR)!r})\n"
                "import phase7_h800_synthetic_sentinel_worker_v2 as w\n"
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

            # Verify ZERO chown/chmod/inode mutation on pre-existing lockfile!
            controller._verify_existing_lock_not_symlink(lock_path)
            st_after = os.lstat(str(lock_path))
            self.assertEqual(st_before.st_uid, st_after.st_uid)
            self.assertEqual(st_before.st_gid, st_after.st_gid)
            self.assertEqual(stat.S_IMODE(st_before.st_mode), stat.S_IMODE(st_after.st_mode))
            self.assertEqual(st_before.st_ino, st_after.st_ino)

            # After release -> child acquires cleanly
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

            # Symlink lockfile rejected fail-closed
            sym_lock = tmp_path / "symlink.lock"
            os.symlink(str(lock_path), str(sym_lock))
            with self.assertRaises(RuntimeError):
                worker.ExclusiveGpuLock(sym_lock).acquire()
            with self.assertRaises(RuntimeError):
                controller._verify_existing_lock_not_symlink(sym_lock)

    # ------------------------------------------------------------------
    # TEST 4: Controller atomic one-shot run_id claim contention
    # ------------------------------------------------------------------
    def test_04_controller_atomic_oneshot_run_id_claim_contention(self) -> None:
        with _make_traversable_tmpdir("phase7_v2_claim_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            spawn_log = tmp_path / "spawn_events.log"
            spawn_log.write_text("", encoding="utf-8")
            os.chmod(spawn_log, 0o666)

            stub_worker = tmp_path / "stub_fast_worker.py"
            stub_worker.write_text(
                "import argparse, os, sys\n"
                "from pathlib import Path\n"
                f"with open({str(spawn_log)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write(f'spawned:{os.getpid()}\\n')\n"
                "raise SystemExit(7)\n",
                encoding="utf-8",
            )
            os.chmod(stub_worker, 0o644)

            barrier = threading.Barrier(2)
            results: List[Tuple[str, Any]] = []
            res_lock = threading.Lock()

            def _worker_thread(idx: int) -> None:
                args = argparse.Namespace(
                    mode="cpu-dryrun",
                    ledger_dir=str(ledger_dir),
                    output_dir=str(tmp_path / f"out_{idx}"),
                    run_id="atomic_race_run_001",
                    expected_worker_sha256=None,
                    authorization_receipt=None,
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
            self.assertEqual(len(claimed), 1, msg=f"Expected exactly 1 claim: {results}")
            self.assertEqual(len(rejected), 1, msg=f"Expected exactly 1 rejection: {results}")
            self.assertIn("ERR_RUN_ID_ALREADY_CLAIMED", rejected[0][1])

            # Exactly 1 child spawned (loser spawned 0 children!)
            spawn_lines = [ln for ln in spawn_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(spawn_lines), 1, msg=f"Expected 1 spawn, got {spawn_lines}")

    # ------------------------------------------------------------------
    # TEST 5: Deep parent verification rejects fake-success rc=0 stub children
    # ------------------------------------------------------------------
    def test_05_controller_deep_verification_rejects_fake_success_stubs(self) -> None:
        expected_opt = 1 if not __debug__ else 0
        with _make_traversable_tmpdir("phase7_v2_deepver_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            lock_path = tmp_path / "test.lock"

            clean_rep = _build_clean_synthetic_gpu_report(
                run_id="clean_ctrl",
                feature_shas=TEST_5CELL_SHAS,
                expected_opt=expected_opt,
            )
            clean_path = tmp_path / "clean_report.json"
            clean_path.write_text(json.dumps(clean_rep, indent=2), encoding="utf-8")
            dv_clean = controller.verify_worker_report_deep(
                report_path=clean_path,
                expected_mode="gpu-live",
                expected_run_id="clean_ctrl",
                require_nobody_and_eacces=True,
                require_network_isolation=True,
                expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                expected_opt_flag=expected_opt,
            )
            self.assertTrue(dv_clean["verified"], msg=f"Clean report rejected: {dv_clean}")

            # Build 5 tampered fake-success reports (worker exits rc=0!)
            def _tamper_missing_cell(rep: Dict[str, Any]) -> None:
                rep["deterministic_payload"]["featurized_cells"] = rep["deterministic_payload"]["featurized_cells"][:4]
                rep["deterministic_payload_sha256"] = worker.canonical_json_sha256(rep["deterministic_payload"])

            def _tamper_not_run_cell(rep: Dict[str, Any]) -> None:
                rep["operational_metadata"]["per_cell_runtime_metrics"][4]["status"] = worker.STATUS_NOT_RUN

            def _tamper_feature_sha(rep: Dict[str, Any]) -> None:
                rep["deterministic_payload"]["featurized_cells"][0]["unified_feature_sha256"] = "f" * 64
                rep["deterministic_payload_sha256"] = worker.canonical_json_sha256(rep["deterministic_payload"])

            def _tamper_det_sha(rep: Dict[str, Any]) -> None:
                rep["deterministic_payload_sha256"] = "0" * 64

            def _tamper_ext_drift(rep: Dict[str, Any]) -> None:
                rep["operational_metadata"]["external_coexistence_audit"]["all_checks_non_interference_ok"] = False

            tamper_cases = [
                ("missing_cell", _tamper_missing_cell, "FEATURIZED_CELLS_COUNT_INVALID"),
                ("not_run_cell", _tamper_not_run_cell, "CELL_STATUS_NOT_PASS"),
                ("tampered_feature_sha", _tamper_feature_sha, "CELL_FEATURE_SHA_MISMATCH"),
                ("tampered_det_sha", _tamper_det_sha, "DETERMINISTIC_PAYLOAD_SHA_MISMATCH"),
                ("external_drift", _tamper_ext_drift, "EXTERNAL_COEXISTENCE_FAILED"),
            ]

            for name, mutator, expected_err_tok in tamper_cases:
                bad_rep = copy.deepcopy(clean_rep)
                bad_rep["operational_metadata"]["run_id"] = f"fake_{name}"
                mutator(bad_rep)

                # Direct deep verifier check (runs in all 3 modes including nobody!)
                bad_file = tmp_path / f"direct_{name}.json"
                bad_file.write_text(json.dumps(bad_rep, indent=2), encoding="utf-8")
                dv = controller.verify_worker_report_deep(
                    report_path=bad_file,
                    expected_mode="gpu-live",
                    expected_run_id=f"fake_{name}",
                    require_nobody_and_eacces=True,
                    require_network_isolation=True,
                    expected_5cell_feature_sha256s=TEST_5CELL_SHAS,
                    expected_opt_flag=expected_opt,
                )
                self.assertFalse(dv["verified"], msg=f"Tampered case {name} unexpectedly passed!")
                self.assertTrue(
                    any(expected_err_tok in e for e in dv["errors"]),
                    msg=f"case={name}: expected {expected_err_tok}, got {dv['errors']}",
                )

                # End-to-end real subprocess controller check with fake-success stub child exiting rc=0!
                # When root: test full --mode gpu-live with valid V2 receipt (ZERO GPU touched!).
                # When nobody: test --mode cpu-dryrun with equivalent tampered cpu-dryrun stub report!
                stub_payload = copy.deepcopy(bad_rep)
                run_mode = "gpu-live" if os.geteuid() == 0 else "cpu-dryrun"
                if run_mode == "cpu-dryrun":
                    if name in ("not_run_cell", "external_drift"):
                        continue  # gpu-live-only fields already verified via direct verify_worker_report_deep
                    stub_payload["deterministic_payload"]["mode"] = "cpu-dryrun"
                    stub_payload["deterministic_payload"]["gpu_executed"] = False
                    if name != "tampered_det_sha":
                        stub_payload["deterministic_payload_sha256"] = worker.canonical_json_sha256(
                            stub_payload["deterministic_payload"]
                        )

                payload_src = tmp_path / f"payload_{name}.json"
                payload_src.write_text(json.dumps(stub_payload), encoding="utf-8")
                os.chmod(payload_src, 0o644)

                stub_script = tmp_path / f"stub_fake_ok_{name}.py"
                stub_script.write_text(
                    "import argparse, shutil\n"
                    "p = argparse.ArgumentParser()\n"
                    "p.add_argument('--mode'); p.add_argument('--output'); p.add_argument('--lock-file')\n"
                    "p.add_argument('--run-id'); p.add_argument('--authorization-receipt', default=None)\n"
                    "p.add_argument('--skip-ckpt-sha', action='store_true')\n"
                    "a = p.parse_args()\n"
                    f"shutil.copyfile({str(payload_src)!r}, a.output)\n"
                    "print('fake_ok_exit_0')\n"
                    "raise SystemExit(0)\n",
                    encoding="utf-8",
                )
                os.chmod(stub_script, 0o644)

                out_dir = tmp_path / f"sub_out_{name}"
                receipt_path: Optional[Path] = None
                if run_mode == "gpu-live":
                    receipt_path = tmp_path / f"receipt_{name}.json"
                    rcpt = _build_valid_v2_receipt(
                        run_id=f"fake_{name}",
                        worker_path=stub_script,
                        output_dir=out_dir,
                        ledger_dir=ledger_dir,
                        lock_path=lock_path,
                    )
                    receipt_path.write_text(json.dumps(rcpt, indent=2), encoding="utf-8")
                    os.chmod(receipt_path, 0o644)

                c_args = argparse.Namespace(
                    mode=run_mode,
                    ledger_dir=str(ledger_dir),
                    output_dir=str(out_dir),
                    run_id=f"fake_{name}",
                    expected_worker_sha256=None,
                    authorization_receipt=None if receipt_path is None else str(receipt_path),
                    lock_file=str(lock_path),
                    skip_ckpt_sha=False,
                    timeout_s=60,
                )
                term_ledger, rc = controller.run_controller_programmatic(
                    c_args,
                    _test_worker_override=stub_script,
                    _test_expected_feature_shas=TEST_5CELL_SHAS,
                )
                self.assertEqual(term_ledger["worker_returncode"], 0)
                self.assertEqual(term_ledger["status"], "VERIFICATION_FAILED", msg=f"case={name}")
                self.assertEqual(rc, controller.EXIT_VERIFICATION_FAILED, msg=f"case={name}")
                self.assertFalse(term_ledger["retry_attempted"])
                self.assertTrue(term_ledger["auto_retry_forbidden"])
                self.assertTrue(
                    any(expected_err_tok in e for e in term_ledger["deep_verification"]["errors"]),
                    msg=f"case={name}: {term_ledger['deep_verification']}",
                )

    # ------------------------------------------------------------------
    # TEST 6: Controller timeout -> pgid SIGKILL, death verified, terminal TIMEOUT_KILLED
    # ------------------------------------------------------------------
    def test_06_controller_timeout_pgid_kill_and_terminal_ledger(self) -> None:
        with _make_traversable_tmpdir("phase7_v2_timeout_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            grandchild_pid_file = tmp_path / "grandchild.pid"

            stub_sleeper = tmp_path / "stub_sleeper.py"
            stub_sleeper.write_text(
                "import os, subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-I', '-B', '-c', 'import time; time.sleep(60)'])\n"
                f"with open({str(grandchild_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write(str(gc.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            os.chmod(stub_sleeper, 0o644)
            os.chmod(tmp_path, 0o777)  # allow nobody sleeper to record grandchild PID in temp dir

            audit_called = []

            def _mock_post_kill(pid: int) -> Dict[str, Any]:
                audit_called.append(pid)
                return {"mock_post_kill_audit_ok": True, "killed_pid": pid}

            c_args = argparse.Namespace(
                mode="cpu-dryrun",
                ledger_dir=str(ledger_dir),
                output_dir=str(tmp_path / "timeout_out"),
                run_id="timeout_pgid_test_01",
                expected_worker_sha256=None,
                authorization_receipt=None,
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
            self.assertTrue((ledger_dir / "terminal_timeout_pgid_test_01.json").is_file())
            self.assertTrue((ledger_dir / "claim_timeout_pgid_test_01.json").is_file())

            # Verify grandchild in the same process group was ALSO killed!
            if grandchild_pid_file.is_file():
                gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
                time.sleep(0.1)
                self.assertFalse(
                    controller._is_pid_alive(gc_pid),
                    msg=f"Grandchild PID {gc_pid} survived pgid SIGKILL!",
                )

    # ------------------------------------------------------------------
    # TEST 7: Fail-closed --mode gpu-live receipt, UID, GPU UUID, & ledger guards
    # ------------------------------------------------------------------
    def test_07_fail_closed_gpu_live_receipt_uid_and_controller_guards(self) -> None:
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

        with _make_traversable_tmpdir("phase7_v2_auth_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ledger_dir = tmp_path / "ledger_0700"
            os.mkdir(str(ledger_dir), 0o700)
            out_dir = tmp_path / "out_gpu"
            lock_path = tmp_path / "gpu.lock"

            base_rcpt = _build_valid_v2_receipt(
                run_id="neg_test_01",
                worker_path=WORKER_PATH,
                output_dir=out_dir,
                ledger_dir=ledger_dir,
                lock_path=lock_path,
            )

            # 7b. Tampered worker_sha256 -> fail closed
            r_bad_sha = copy.deepcopy(base_rcpt)
            r_bad_sha["worker_sha256"] = "0" * 64
            p_bad_sha = tmp_path / "r_bad_sha.json"
            p_bad_sha.write_text(json.dumps(r_bad_sha), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_sha:
                worker.validate_gpu_authorization_receipt_v2(p_bad_sha)
            self.assertIn("ERR_AUTH_RECEIPT_SHA_MISMATCH", str(ctx_sha.exception))

            # 7c. Wrong worker_uid -> fail closed
            r_bad_uid = copy.deepcopy(base_rcpt)
            r_bad_uid["worker_uid"] = 0
            p_bad_uid = tmp_path / "r_bad_uid.json"
            p_bad_uid.write_text(json.dumps(r_bad_uid), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_uid:
                worker.validate_gpu_authorization_receipt_v2(p_bad_uid)
            self.assertIn("ERR_AUTH_RECEIPT_INVALID_WORKER_UID", str(ctx_uid.exception))

            # 7d. Bad expected_gpu_uuid -> fail closed
            r_bad_uuid = copy.deepcopy(base_rcpt)
            r_bad_uuid["expected_gpu_uuid"] = "NOT-A-UUID"
            p_bad_uuid = tmp_path / "r_bad_uuid.json"
            p_bad_uuid.write_text(json.dumps(r_bad_uuid), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_uuid:
                worker.validate_gpu_authorization_receipt_v2(p_bad_uuid)
            self.assertIn("ERR_AUTH_RECEIPT_BAD_GPU_UUID", str(ctx_uuid.exception))

            # 7e. Structurally valid V2 receipt on CPU -> fails closed on non-nobody UID (root)
            #     OR fails closed on missing seccomp / empty CUDA_VISIBLE_DEVICES (nobody)
            p_valid = tmp_path / "r_valid.json"
            p_valid.write_text(json.dumps(base_rcpt), encoding="utf-8")
            proc_valid = subprocess.run(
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
                    "--run-id",
                    "neg_test_01",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_valid.returncode, 0)
            if os.getuid() != worker.NOBODY_UID:
                self.assertIn("ERR_GPU_LIVE_REQUIRES_NOBODY_UID", proc_valid.stderr)
            else:
                self.assertIn("ERR_GPU_LIVE_NETWORK_ISOLATION_NOT_VERIFIED", proc_valid.stderr)

            # 7f. Controller refuses pre-existing output-dir (zero mutation!)
            pre_out = tmp_path / "preexisting_out"
            pre_out.mkdir()
            proc_pre = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(CONTROLLER_PATH),
                    "--mode",
                    "cpu-dryrun",
                    "--ledger-dir",
                    str(ledger_dir),
                    "--output-dir",
                    str(pre_out),
                    "--run-id",
                    "pre_out_test",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_pre.returncode, 0)
            self.assertIn("ERR_OUTPUT_DIR_ALREADY_EXISTS", proc_pre.stderr)

            # 7g. Controller refuses insecure existing ledger-dir (0755) WITHOUT mutating permissions!
            bad_ledger = tmp_path / "insecure_ledger_0755"
            os.mkdir(str(bad_ledger), 0o755)
            os.chmod(bad_ledger, 0o755)
            proc_bad_ld = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(CONTROLLER_PATH),
                    "--mode",
                    "cpu-dryrun",
                    "--ledger-dir",
                    str(bad_ledger),
                    "--output-dir",
                    str(tmp_path / "out_never_created"),
                    "--run-id",
                    "bad_ledger_test",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_bad_ld.returncode, 0)
            self.assertIn("ERR_LEDGER_DIR_INSECURE_PERMISSIONS", proc_bad_ld.stderr)
            self.assertEqual(stat.S_IMODE(os.lstat(str(bad_ledger)).st_mode), 0o755)

            # 7h. Controller refuses --mode gpu-live without receipt
            proc_ctrl_gpu = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(CONTROLLER_PATH),
                    "--mode",
                    "gpu-live",
                    "--ledger-dir",
                    str(ledger_dir),
                    "--output-dir",
                    str(tmp_path / "out_gpu_no_rcpt"),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(proc_ctrl_gpu.returncode, 0)
            if os.geteuid() == 0:
                self.assertIn("ERR_GPU_LIVE_MISSING_AUTH_RECEIPT", proc_ctrl_gpu.stderr)
            else:
                self.assertIn("ERR_GPU_LIVE_CONTROLLER_REQUIRES_ROOT", proc_ctrl_gpu.stderr)

    # ------------------------------------------------------------------
    # TEST 8: Real nobody kernel EACCES probe + kernel seccomp-bpf network isolation
    # ------------------------------------------------------------------
    def test_08_real_nobody_eacces_and_seccomp_network_isolation(self) -> None:
        caller_euid = os.geteuid()

        with _make_traversable_tmpdir("phase7_v2_iso_") as tmp_dir:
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
                "import phase7_h800_synthetic_sentinel_worker_v2 as w\n"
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

            # Verify kernel seccomp-bpf network isolation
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

            # Verify kernel EACCES on all vaults as nobody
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
                "\nGATE0_V2_NETWORK_ISOLATION=" + json.dumps(net, sort_keys=True) + "\n"
            )

    # ------------------------------------------------------------------
    # TEST 9: Static AST hygiene (0 ast.Assert, 0 banned imports) & Spec V2 Markdown tables
    # ------------------------------------------------------------------
    def test_09_static_ast_hygiene_and_spec_v2_markdown_tables(self) -> None:
        for py_path in ALL_V2_PY_FILES:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))

            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], msg=f"ast.Assert in {py_path.name}: {asserts}")

            found_net: List[str] = []
            found_ws: List[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in BANNED_NETWORK_IMPORTS:
                            found_net.append(f"{alias.name}@L{node.lineno}")
                        if root in FORBIDDEN_WORKSPACE_IMPORTS:
                            found_ws.append(f"{alias.name}@L{node.lineno}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    if root in BANNED_NETWORK_IMPORTS:
                        found_net.append(f"{node.module}@L{node.lineno}")
                    if root in FORBIDDEN_WORKSPACE_IMPORTS:
                        found_ws.append(f"{node.module}@L{node.lineno}")

            self.assertEqual(found_net, [], msg=f"Banned network imports in {py_path.name}: {found_net}")
            self.assertEqual(found_ws, [], msg=f"Forbidden workspace imports in {py_path.name}: {found_ws}")
            self.assertIn("THIS_DIR = Path(__file__).resolve().parent", src)
            self.assertIn("sys.path.insert(0, str(THIS_DIR))", src)

        # Worker strict read-only non-interference & zero chown/chmod static check
        w_src = WORKER_PATH.read_text(encoding="utf-8")
        for tok in WORKER_FORBIDDEN_TOKENS:
            self.assertNotIn(tok, w_src, msg=f"Forbidden token {tok!r} in worker V2")

        # Controller zero arbitrary os.kill / pkill / killall / chmod static check
        c_src = CONTROLLER_PATH.read_text(encoding="utf-8")
        for tok in CONTROLLER_FORBIDDEN_TOKENS:
            self.assertNotIn(tok, c_src, msg=f"Forbidden token {tok!r} in controller V2")

        # Spec V2 Markdown table consistency & zero escaped inner pipes
        spec_lines = SPEC_PATH.read_text(encoding="utf-8").splitlines()
        active_cols: Optional[int] = None
        table_count = 0
        mismatches: List[str] = []
        escaped_pipes: List[int] = []
        for lineno, line in enumerate(spec_lines, start=1):
            stripped = line.strip()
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
        self.assertEqual(escaped_pipes, [], msg=f"Escaped pipes in Spec V2 tables: {escaped_pipes}")

    # ------------------------------------------------------------------
    # TEST 10: Real 5-cell Protenix CPU featurization + 2x isolated cold-start dry-runs
    # ------------------------------------------------------------------
    def test_10_real_5cell_featurization_and_2x_isolated_coldstart_dryrun(self) -> None:
        iso_flags = _isolated_python_flags()
        expected_opt = 1 if not __debug__ else 0
        env = _cpu_env()
        worker_sha = worker.sha256_file(WORKER_PATH)

        with _make_traversable_tmpdir("phase7_v2_coldstart_") as tmp_dir:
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
                "cold_start_run_1",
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
                "cold_start_run_2",
                "--expected-worker-sha256",
                worker_sha,
            ]

            p1 = subprocess.Popen(cmd1, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p2 = subprocess.Popen(cmd2, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            out1, err1 = p1.communicate(timeout=1800)
            out2, err2 = p2.communicate(timeout=1800)

            self.assertEqual(p1.returncode, 0, msg=f"Cold run 1 failed: {err1}")
            self.assertEqual(p2.returncode, 0, msg=f"Cold run 2 failed: {err2}")

            term1 = json.loads((ledger_dir / "terminal_cold_start_run_1.json").read_text(encoding="utf-8"))
            term2 = json.loads((ledger_dir / "terminal_cold_start_run_2.json").read_text(encoding="utf-8"))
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
                if os.geteuid() == 0 or os.getuid() == worker.NOBODY_UID:
                    self.assertEqual(op["uid"], worker.NOBODY_UID)
                    self.assertEqual(op["gid"], worker.NOBODY_GID)
                    self.assertEqual(op["groups"], [])
                    if worker.VAULT_EACCES_PROBE_PATH.exists():
                        self.assertTrue(op["eacces_probe"]["eacces_confirmed"])

                # Verify real 5-cell Protenix featurization outputs
                cells = {c["cell_id"]: c for c in rep["deterministic_payload"]["featurized_cells"]}
                self.assertEqual(list(cells.keys()), list(worker.SYNTHETIC_CELL_IDS))
                self.assertEqual(cells["SYN_512_STD"]["n_atoms"], 5931)
                self.assertEqual(cells["SYN_700_LO"]["n_atoms"], 8061)
                self.assertEqual(cells["SYN_701_HI"]["n_atoms"], 8167)
                self.assertEqual(cells["SYN_896_ATOMHEAVY"]["n_atoms"], 13222)
                self.assertEqual(cells["SYN_1024_DEEPMSA"]["n_atoms"], 11754)
                self.assertEqual(cells["SYN_1024_DEEPMSA"]["prot_unpaired_num_alignments"], 512)
                self.assertEqual(cells["SYN_1024_DEEPMSA"]["n_msa_rows"], 513)

            # Distinct PIDs, bit-exact identical deterministic payload & SHA-256!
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
                "\nGATE0_V2_COLDSTART_2X_DETERMINISTIC_PAYLOAD_SHA256="
                + rep1["deterministic_payload_sha256"]
                + "\n"
            )
            sys.stdout.write(
                "GATE0_V2_5CELL_FEATURE_SHAS="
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
    suite = loader.loadTestsFromTestCase(TestPhase7H800SentinelGate0V2)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
