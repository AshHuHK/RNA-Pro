#!/usr/bin/env python3
"""
Gate 0 Pure-CPU Verification Suite for Phase 7 Stage-1A Synthetic 1x H800 Sentinel (V1).

Hard Guarantees:
- 100% pure-CPU (`CUDA_VISIBLE_DEVICES=""` strictly enforced at startup — ZERO GPU execution!).
- ZERO real PDB/mmCIF/metadata/sealed-vault reads (only synthetic `SYN_*` sequences and kernel
  `EACCES` permission probes as unprivileged `nobody`).
- ZERO `ast.Assert` statements (identical execution under `-I -B` and `-O -I -B`).
- ZERO banned network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`) and
  ZERO forbidden workspace imports (`ash_proj`, `phase3_rnp_wetlab`, `phase1b_ranking`).
- Passes 100% under:
    1. `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v1.py`
    2. `PROTENIX_PY -O -I -B test_phase7_h800_sentinel_gate0_v1.py`
    3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v1.py`
"""
from __future__ import annotations

import ast
import errno
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError(
        "ERR_GATE0_MUST_RUN_WITH_EMPTY_CUDA_VISIBLE_DEVICES:"
        f"actual={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
    )

import phase7_h800_synthetic_sentinel_worker_v1 as worker  # noqa: E402
import run_phase7_h800_sentinel_controller_v1 as controller  # noqa: E402

WORKER_PATH = THIS_DIR / "phase7_h800_synthetic_sentinel_worker_v1.py"
CONTROLLER_PATH = THIS_DIR / "run_phase7_h800_sentinel_controller_v1.py"
TEST_PATH = THIS_DIR / "test_phase7_h800_sentinel_gate0_v1.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V1.md"

ALL_PACKAGE_PY_FILES = (WORKER_PATH, CONTROLLER_PATH, TEST_PATH)
BANNED_NETWORK_IMPORTS = frozenset(
    {"socket", "urllib", "requests", "http", "httpx", "aiohttp"}
)
FORBIDDEN_WORKSPACE_IMPORTS = frozenset(
    {"ash_proj", "phase3_rnp_wetlab", "phase1b_ranking", "m0_rna_msa_eval", "em_density_ops"}
)
FORBIDDEN_SIGNAL_TOKENS = ("os.kill(", "SIGKILL", "SIGTERM", "pkill", "killall")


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


class TestPhase7H800SentinelGate0V1(unittest.TestCase):
    """Gate 0 pure-CPU verification of the Phase 7 Stage-1A synthetic H800 sentinel package."""

    # ------------------------------------------------------------------
    # TEST 1: Exact 5-cell synthetic matrix & real CPU Protenix featurization
    # ------------------------------------------------------------------
    def test_01_synthetic_5cell_matrix_and_real_cpu_featurization(self) -> None:
        worker.validate_synthetic_stress_matrix()
        matrix = worker.SYNTHETIC_STRESS_MATRIX
        self.assertEqual(len(matrix), 5)

        expected_specs = [
            ("SYN_512_STD", 512, 384, 128, 16, None),
            ("SYN_700_LO", 700, 520, 180, 16, None),
            ("SYN_701_HI", 701, 521, 180, 16, 128),
            ("SYN_896_ATOMHEAVY", 896, 448, 448, 16, 128),
            ("SYN_1024_DEEPMSA", 1024, 768, 256, 512, 128),
        ]
        for cell, exp in zip(matrix, expected_specs):
            cid, ntok, npaa, nrna, msa_rows, csize = exp
            self.assertEqual(cell.cell_id, cid)
            self.assertEqual(cell.n_tokens, ntok)
            self.assertEqual(cell.n_protein_aa, npaa)
            self.assertEqual(cell.n_rna_nt, nrna)
            self.assertEqual(cell.msa_a3m_rows, msa_rows)
            self.assertEqual(cell.expected_chunk_size, csize)
            self.assertEqual(worker.compute_chunk_size(ntok), csize)

        # Verify locked Protenix-v2 config builder (zero ash_proj dependency)
        _cfg, cfg_summary = worker.build_locked_protenix_v2_config()
        self.assertTrue(cfg_summary["all_config_checks_passed"])
        self.assertEqual(cfg_summary["model_name"], "protenix-v2")
        self.assertEqual(cfg_summary["dtype"], "fp32")
        self.assertFalse(cfg_summary["enable_tf32"])
        self.assertEqual(cfg_summary["N_cycle"], 10)
        self.assertEqual(cfg_summary["diffusion_batches"], 2)
        self.assertEqual(cfg_summary["N_sample_per_batch"], 5)
        self.assertEqual(cfg_summary["total_decoys"], 10)
        self.assertEqual(cfg_summary["N_step"], 200)
        self.assertFalse(cfg_summary["use_template"])
        self.assertFalse(cfg_summary["use_rna_msa"])
        self.assertTrue(cfg_summary["use_msa"])
        self.assertTrue(cfg_summary["msa_pair_as_unpair"])
        self.assertTrue(cfg_summary["need_atom_confidence"])
        self.assertEqual(cfg_summary["hpolish"], "OFF")

        # Real CPU Protenix featurization of ALL 5 synthetic cells
        ccd_load_s = worker.prewarm_ccd_cache()
        self.assertGreater(ccd_load_s, 0.0)

        summaries: Dict[str, Dict[str, Any]] = {}
        with _make_traversable_tmpdir("phase7_gate0_feat_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for cell in matrix:
                feat, summary = worker.featurize_synthetic_cell(
                    cell, tmp_path / cell.cell_id, feature_seed=worker.FEATURE_SEED
                )
                self.assertEqual(summary["n_tokens"], cell.n_tokens)
                self.assertEqual(summary["chunk_size"], cell.expected_chunk_size)
                self.assertEqual(summary["a3m_unique_rows"], cell.msa_a3m_rows)
                self.assertEqual(summary["prot_unpaired_num_alignments"], cell.msa_a3m_rows)
                self.assertEqual(summary["prot_paired_num_alignments"], 1)
                self.assertEqual(summary["rna_unpaired_num_alignments"], 1)
                self.assertEqual(summary["n_msa_rows"], cell.msa_a3m_rows + 1)
                self.assertGreaterEqual(summary["n_msa_rows"], cell.msa_a3m_rows)
                self.assertTrue(summary["all_features_finite"])
                self.assertEqual(len(summary["unified_feature_sha256"]), 64)
                self.assertEqual(int(feat["token_index"].shape[0]), cell.n_tokens)
                self.assertEqual(int(feat["atom_to_token_idx"].shape[0]), summary["n_atoms"])
                self.assertEqual(int(feat["msa"].shape[0]), summary["n_msa_rows"])
                summaries[cell.cell_id] = summary

        # Verify high heavy-atom density on RNA-rich SYN_896_ATOMHEAVY (>13k heavy atoms)
        s896 = summaries["SYN_896_ATOMHEAVY"]
        s701 = summaries["SYN_701_HI"]
        s1024 = summaries["SYN_1024_DEEPMSA"]
        self.assertGreaterEqual(s896["n_atoms"], 13000)
        self.assertGreater(s896["atoms_per_token"], s701["atoms_per_token"])
        self.assertGreater(s896["atoms_per_token"], s1024["atoms_per_token"])
        self.assertEqual(s1024["prot_unpaired_num_alignments"], 512)
        self.assertEqual(s1024["n_msa_rows"], 513)

        table_rows = [
            {
                "cell_id": cid,
                "n_tokens": summaries[cid]["n_tokens"],
                "n_atoms": summaries[cid]["n_atoms"],
                "atoms_per_token": summaries[cid]["atoms_per_token"],
                "a3m_unique_rows": summaries[cid]["a3m_unique_rows"],
                "n_msa_rows": summaries[cid]["n_msa_rows"],
                "chunk_size": summaries[cid]["chunk_size"],
                "unified_feature_sha256": summaries[cid]["unified_feature_sha256"],
            }
            for cid, *_ in expected_specs
        ]
        sys.stdout.write(
            "\nGATE0_CPU_FEATURIZED_5CELL_TABLE="
            + json.dumps(table_rows, sort_keys=True)
            + "\n"
        )

    # ------------------------------------------------------------------
    # TEST 2: Global exclusive GPU fcntl.flock & immediate GPU_LOCK_BUSY
    # ------------------------------------------------------------------
    def test_02_exclusive_gpu_lock_and_busy_rejection(self) -> None:
        with _make_traversable_tmpdir("phase7_gate0_lock_") as tmp_dir:
            lock_path = Path(tmp_dir) / "test_h800_exclusive.lock"
            probe_code = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(THIS_DIR)!r})\n"
                "import phase7_h800_synthetic_sentinel_worker_v1 as w\n"
                f"lk = w.ExclusiveGpuLock(Path({str(lock_path)!r}))\n"
                "try:\n"
                "    with lk:\n"
                "        print('LOCK_ACQUIRED')\n"
                "except w.GpuLockBusyError as exc:\n"
                "    print(f'REJECTED:{exc}')\n"
                "    raise SystemExit(42)\n"
            )

            # Hold exclusive lock in parent process -> child MUST fail immediately with GPU_LOCK_BUSY
            with worker.ExclusiveGpuLock(lock_path) as holder:
                self.assertEqual(holder["pid"], os.getpid())
                proc_busy = subprocess.run(
                    [sys.executable, *_isolated_python_flags(), "-c", probe_code],
                    env=_cpu_env(),
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(
                    proc_busy.returncode,
                    42,
                    msg=f"Expected rc=42 GPU_LOCK_BUSY, got {proc_busy.returncode}: {proc_busy.stdout} {proc_busy.stderr}",
                )
                self.assertIn("GPU_LOCK_BUSY", proc_busy.stdout)

            # After release -> child acquires cleanly
            proc_free = subprocess.run(
                [sys.executable, *_isolated_python_flags(), "-c", probe_code],
                env=_cpu_env(),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(proc_free.returncode, 0, msg=proc_free.stderr)
            self.assertIn("LOCK_ACQUIRED", proc_free.stdout)

    # ------------------------------------------------------------------
    # TEST 3: Hard 60 GiB VRAM guard boundaries & gpu_occupier parser
    # ------------------------------------------------------------------
    def test_03_vram_ceiling_guard_and_gpu_occupier_parser(self) -> None:
        # Case A: 59.9 GiB / 8.1 GiB free -> PASS
        res_pass = worker.evaluate_vram_guard(
            allocated_gib=54.0,
            reserved_gib=59.9,
            peak_reserved_gib=59.9,
            free_gib=8.1,
            total_gib=80.0,
        )
        self.assertTrue(res_pass["passed"])
        self.assertEqual(res_pass["status"], worker.STATUS_PASS_WITHIN_60GIB)
        self.assertEqual(res_pass["breach_reasons"], [])

        # Case B: 60.01 GiB -> CEILING_BREACHED
        res_hi = worker.evaluate_vram_guard(
            allocated_gib=58.0,
            reserved_gib=60.01,
            peak_reserved_gib=60.01,
            free_gib=12.0,
            total_gib=80.0,
        )
        self.assertFalse(res_hi["passed"])
        self.assertEqual(res_hi["status"], worker.STATUS_CEILING_BREACHED_OR_OOM)
        self.assertIn("PEAK_RESERVED_EXCEEDED_60GIB", res_hi["breach_reasons"])

        # Case C: 7.99 GiB free -> CEILING_BREACHED
        res_lowfree = worker.evaluate_vram_guard(
            allocated_gib=50.0,
            reserved_gib=55.0,
            peak_reserved_gib=55.0,
            free_gib=7.99,
            total_gib=80.0,
        )
        self.assertFalse(res_lowfree["passed"])
        self.assertEqual(res_lowfree["status"], worker.STATUS_CEILING_BREACHED_OR_OOM)
        self.assertIn("FREE_VRAM_BELOW_8GIB", res_lowfree["breach_reasons"])

        # Case D: OOM -> CEILING_BREACHED_OR_OOM
        res_oom = worker.evaluate_vram_guard(
            allocated_gib=58.5,
            reserved_gib=59.5,
            peak_reserved_gib=59.5,
            free_gib=9.5,
            total_gib=80.0,
            oom_triggered=True,
        )
        self.assertFalse(res_oom["passed"])
        self.assertEqual(res_oom["status"], worker.STATUS_CEILING_BREACHED_OR_OOM)
        self.assertIn("CUDA_OOM", res_oom["breach_reasons"])

        # gpu_occupier.py non-interference parser tests
        init_csv = "10101, python /srv/gpu_occupier.py, 11264\n"
        curr_ok_csv = (
            "10101, python /srv/gpu_occupier.py, 11264\n"
            "20202, python phase7_h800_synthetic_sentinel_worker_v1.py, 32768\n"
        )
        curr_gone_csv = (
            "20202, python phase7_h800_synthetic_sentinel_worker_v1.py, 32768\n"
        )
        init_apps = worker.parse_nvidia_smi_compute_apps(init_csv)
        curr_ok_apps = worker.parse_nvidia_smi_compute_apps(curr_ok_csv)
        curr_gone_apps = worker.parse_nvidia_smi_compute_apps(curr_gone_csv)

        audit_ok = worker.evaluate_gpu_occupier_non_interference(
            initial_apps=init_apps, current_apps=curr_ok_apps, self_pid=20202
        )
        self.assertTrue(audit_ok["non_interference_ok"])
        self.assertEqual(audit_ok["initial_occupier_pids"], [10101])
        self.assertEqual(audit_ok["missing_occupier_pids"], [])
        self.assertEqual(audit_ok["self_nvidia_smi_proc_mib"], 32768.0)

        audit_fail = worker.evaluate_gpu_occupier_non_interference(
            initial_apps=init_apps, current_apps=curr_gone_apps, self_pid=20202
        )
        self.assertFalse(audit_fail["non_interference_ok"])
        self.assertEqual(audit_fail["missing_occupier_pids"], [10101])

        # Safe operating envelope & projection helper check
        synth_records = [
            {
                "cell_id": "SYN_512_STD",
                "status": worker.STATUS_PASS_WITHIN_60GIB,
                "n_tokens": 512,
                "n_atoms": 5900,
                "n_msa_rows": 17,
                "chunk_size": None,
                "peak_reserved_gib": 21.5,
                "free_gib": 46.0,
                "total_s": 90.0,
            },
            {
                "cell_id": "SYN_700_LO",
                "status": worker.STATUS_PASS_WITHIN_60GIB,
                "n_tokens": 700,
                "n_atoms": 8100,
                "n_msa_rows": 17,
                "chunk_size": None,
                "peak_reserved_gib": 38.0,
                "free_gib": 29.5,
                "total_s": 140.0,
            },
            {
                "cell_id": "SYN_701_HI",
                "status": worker.STATUS_PASS_WITHIN_60GIB,
                "n_tokens": 701,
                "n_atoms": 8110,
                "n_msa_rows": 17,
                "chunk_size": 128,
                "peak_reserved_gib": 31.0,
                "free_gib": 36.5,
                "total_s": 150.0,
            },
            {
                "cell_id": "SYN_896_ATOMHEAVY",
                "status": worker.STATUS_PASS_WITHIN_60GIB,
                "n_tokens": 896,
                "n_atoms": 13300,
                "n_msa_rows": 17,
                "chunk_size": 128,
                "peak_reserved_gib": 46.0,
                "free_gib": 21.5,
                "total_s": 240.0,
            },
            {
                "cell_id": "SYN_1024_DEEPMSA",
                "status": worker.STATUS_CEILING_BREACHED_OR_OOM,
                "n_tokens": 1024,
                "n_atoms": 11800,
                "n_msa_rows": 513,
                "chunk_size": 128,
                "peak_reserved_gib": 61.2,
                "free_gib": 6.3,
                "total_s": 110.0,
            },
        ]
        env_out, proj_out = worker.compute_safe_envelope_and_projections(synth_records)
        self.assertEqual(env_out["max_passing_tokens"], 896)
        self.assertFalse(env_out["all_5_cells_passed"])
        self.assertTrue(env_out["boundary_700_unchunked_passed"])
        self.assertTrue(env_out["boundary_701_chunked_passed"])
        self.assertTrue(env_out["atomheavy_896_passed"])
        self.assertFalse(env_out["cap_1024_deepmsa_passed"])
        self.assertEqual(env_out["failed_cell_ids"], ["SYN_1024_DEEPMSA"])
        self.assertEqual(len(proj_out["per_tier_projections"]), 4)

    # ------------------------------------------------------------------
    # TEST 4: Fail-closed --mode gpu-live without valid receipt or nobody UID
    # ------------------------------------------------------------------
    def test_04_fail_closed_gpu_live_and_controller_guards(self) -> None:
        env = _cpu_env()

        # 4a. Worker --mode gpu-live WITHOUT receipt -> MUST fail closed
        proc_no_receipt = subprocess.run(
            [
                sys.executable,
                *_isolated_python_flags(),
                str(WORKER_PATH),
                "--mode",
                "gpu-live",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertNotEqual(proc_no_receipt.returncode, 0)
        self.assertIn("ERR_GPU_LIVE_MISSING_AUTH_RECEIPT", proc_no_receipt.stderr)

        with _make_traversable_tmpdir("phase7_gate0_auth_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            # 4b. Worker --mode gpu-live with forged SHA receipt -> MUST fail closed
            bad_receipt = tmp_path / "bad_receipt.json"
            bad_receipt.write_text(
                json.dumps(
                    {
                        "schema": worker.AUTH_RECEIPT_SCHEMA,
                        "authorized_by": "SYN_FORGED",
                        "authorization_status": worker.AUTH_STATUS_REQUIRED,
                        "synthetic_only_confirmed": True,
                        "zero_real_pdb_access_confirmed": True,
                        "max_peak_reserved_gib": 60.0,
                        "min_free_gib": 8.0,
                        "worker_sha256": "0" * 64,
                        "controller_sha256": worker.sha256_file(CONTROLLER_PATH),
                        "spec_sha256": worker.sha256_file(SPEC_PATH),
                    }
                ),
                encoding="utf-8",
            )
            proc_bad_sha = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(WORKER_PATH),
                    "--mode",
                    "gpu-live",
                    "--authorization-receipt",
                    str(bad_receipt),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertNotEqual(proc_bad_sha.returncode, 0)
            self.assertIn("ERR_AUTH_RECEIPT_SHA_MISMATCH", proc_bad_sha.stderr)

            # 4c. Structurally valid receipt -> fails closed on non-nobody UID (when root)
            #     OR fails closed on CUDA_VISIBLE_DEVICES="" (when already nobody)
            struct_receipt = tmp_path / "struct_receipt.json"
            struct_receipt.write_text(
                json.dumps(
                    {
                        "schema": worker.AUTH_RECEIPT_SCHEMA,
                        "authorized_by": "GATE0_NEGATIVE_TEST_ONLY",
                        "authorization_status": worker.AUTH_STATUS_REQUIRED,
                        "synthetic_only_confirmed": True,
                        "zero_real_pdb_access_confirmed": True,
                        "max_peak_reserved_gib": 60.0,
                        "min_free_gib": 8.0,
                        "worker_sha256": worker.sha256_file(WORKER_PATH),
                        "controller_sha256": worker.sha256_file(CONTROLLER_PATH),
                        "spec_sha256": worker.sha256_file(SPEC_PATH),
                    }
                ),
                encoding="utf-8",
            )
            proc_uid_or_cuda = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(WORKER_PATH),
                    "--mode",
                    "gpu-live",
                    "--authorization-receipt",
                    str(struct_receipt),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertNotEqual(proc_uid_or_cuda.returncode, 0)
            if os.getuid() != worker.NOBODY_UID:
                self.assertIn("ERR_GPU_LIVE_REQUIRES_NOBODY_UID", proc_uid_or_cuda.stderr)
            else:
                self.assertIn("ERR_GPU_LIVE_NO_CUDA_DEVICE", proc_uid_or_cuda.stderr)

            # 4d. Controller refuses --expected-worker-sha256 mismatch
            ctrl_bad_out = tmp_path / "ctrl_bad_sha"
            proc_ctrl_sha = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(CONTROLLER_PATH),
                    "--mode",
                    "cpu-dryrun",
                    "--output-dir",
                    str(ctrl_bad_out),
                    "--expected-worker-sha256",
                    "f" * 64,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertNotEqual(proc_ctrl_sha.returncode, 0)
            self.assertIn("ERR_WORKER_SHA_MISMATCH", proc_ctrl_sha.stderr)

            # 4e. Controller refuses overwrite on pre-existing controller_ledger.json
            ctrl_dup_out = tmp_path / "ctrl_dup"
            ctrl_dup_out.mkdir(parents=True, exist_ok=True)
            (ctrl_dup_out / controller.LEDGER_FILENAME).write_text("{}\n", encoding="utf-8")
            proc_ctrl_dup = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(CONTROLLER_PATH),
                    "--mode",
                    "cpu-dryrun",
                    "--output-dir",
                    str(ctrl_dup_out),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertNotEqual(proc_ctrl_dup.returncode, 0)
            self.assertIn("ERR_SINGLE_SHOT_OUTPUT_EXISTS", proc_ctrl_dup.stderr)

            # 4f. Controller refuses --mode gpu-live without receipt
            ctrl_gpu_no_auth = tmp_path / "ctrl_gpu_no_auth"
            proc_ctrl_gpu = subprocess.run(
                [
                    sys.executable,
                    *_isolated_python_flags(),
                    str(CONTROLLER_PATH),
                    "--mode",
                    "gpu-live",
                    "--output-dir",
                    str(ctrl_gpu_no_auth),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertNotEqual(proc_ctrl_gpu.returncode, 0)
            self.assertIn("ERR_GPU_LIVE_MISSING_AUTH_RECEIPT", proc_ctrl_gpu.stderr)

    # ------------------------------------------------------------------
    # TEST 5: Real nobody (65534:65534) kernel EACCES isolation test
    # ------------------------------------------------------------------
    def test_05_real_nobody_kernel_eacces_isolation(self) -> None:
        caller_euid = os.geteuid()

        if caller_euid == 0:
            # Root caller: prove nobody (65534:65534, groups=[]) hits kernel EACCES on
            # (a) a fresh 0700 0:0 synthetic temp vault AND (b) real gate0b_official_private_vault_v7
            def _drop_nobody() -> None:
                os.setgroups([])
                os.setgid(worker.NOBODY_GID)
                os.setuid(worker.NOBODY_UID)

            with _make_traversable_tmpdir("phase7_gate0_eacces_") as tmp_dir:
                temp_vault = Path(tmp_dir) / "syn_private_vault_0700"
                temp_vault.mkdir(mode=0o700)
                os.chown(temp_vault, 0, 0)
                os.chmod(temp_vault, 0o700)
                (temp_vault / "dummy_secret.txt").write_text("SYN_DUMMY\n", encoding="utf-8")

                probe_paths = [str(temp_vault)]
                if worker.VAULT_EACCES_PROBE_PATH.exists():
                    probe_paths.append(str(worker.VAULT_EACCES_PROBE_PATH))

                probe_script = (
                    "import json, sys\n"
                    "from pathlib import Path\n"
                    f"sys.path.insert(0, {str(THIS_DIR)!r})\n"
                    "import phase7_h800_synthetic_sentinel_worker_v1 as w\n"
                    f"paths = {probe_paths!r}\n"
                    "res = [w.probe_vault_eacces(Path(p)) for p in paths]\n"
                    "print(json.dumps(res))\n"
                )
                proc = subprocess.run(
                    [sys.executable, *_isolated_python_flags(), "-c", probe_script],
                    env=_cpu_env(),
                    preexec_fn=_drop_nobody,
                    close_fds=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                results = json.loads(proc.stdout)
                self.assertEqual(len(results), len(probe_paths))
                for r in results:
                    self.assertEqual(r["uid"], worker.NOBODY_UID)
                    self.assertEqual(r["gid"], worker.NOBODY_GID)
                    self.assertEqual(r["groups"], [])
                    self.assertTrue(r["eacces_confirmed"], msg=f"EACCES failed: {r}")
                    self.assertEqual(r["errno"], errno.EACCES)
                    self.assertEqual(r["status"], "EACCES_CONFIRMED")

            # Also verify root caller calling probe_vault_eacces skips vault read cleanly
            root_probe = worker.probe_vault_eacces(worker.VAULT_EACCES_PROBE_PATH)
            self.assertEqual(root_probe["status"], "SKIPPED_ROOT_CALLER_NO_VAULT_READ")
        elif os.getuid() == worker.NOBODY_UID and os.getgid() == worker.NOBODY_GID:
            # Already running as unprivileged nobody: directly verify real vault EACCES
            if worker.VAULT_EACCES_PROBE_PATH.exists():
                real_probe = worker.probe_vault_eacces(worker.VAULT_EACCES_PROBE_PATH)
                self.assertTrue(real_probe["eacces_confirmed"], msg=f"EACCES failed: {real_probe}")
                self.assertEqual(real_probe["errno"], errno.EACCES)
                self.assertEqual(real_probe["status"], "EACCES_CONFIRMED")
            sys.stdout.write("\nTEST5_TEMP_0700_VAULT_STATUS=SKIPPED_NON_ROOT_CALLER\n")
        else:
            sys.stdout.write("\nTEST5_EACCES_STATUS=SKIPPED_NON_ROOT_CALLER\n")

    # ------------------------------------------------------------------
    # TEST 6: Static AST hygiene (0 ast.Assert, 0 network/workspace imports) & Markdown tables
    # ------------------------------------------------------------------
    def test_06_static_ast_hygiene_and_markdown_tables(self) -> None:
        for py_path in ALL_PACKAGE_PY_FILES:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))

            # 0 ast.Assert statements
            asserts = [
                n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)
            ]
            self.assertEqual(asserts, [], msg=f"ast.Assert found in {py_path.name}: lines {asserts}")

            # 0 banned network imports & 0 forbidden workspace imports
            found_banned_net: List[str] = []
            found_forbidden_ws: List[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        if root_mod in BANNED_NETWORK_IMPORTS:
                            found_banned_net.append(f"{alias.name}@L{node.lineno}")
                        if root_mod in FORBIDDEN_WORKSPACE_IMPORTS:
                            found_forbidden_ws.append(f"{alias.name}@L{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        root_mod = node.module.split(".")[0]
                        if root_mod in BANNED_NETWORK_IMPORTS:
                            found_banned_net.append(f"{node.module}@L{node.lineno}")
                        if root_mod in FORBIDDEN_WORKSPACE_IMPORTS:
                            found_forbidden_ws.append(f"{node.module}@L{node.lineno}")

            self.assertEqual(
                found_banned_net,
                [],
                msg=f"Banned network imports in {py_path.name}: {found_banned_net}",
            )
            self.assertEqual(
                found_forbidden_ws,
                [],
                msg=f"Forbidden workspace imports in {py_path.name}: {found_forbidden_ws}",
            )

            # Verify THIS_DIR insertion into sys.path for -I -B compatibility
            self.assertIn("THIS_DIR = Path(__file__).resolve().parent", src)
            self.assertIn("sys.path.insert(0, str(THIS_DIR))", src)

            # Non-interference static check on worker & controller (no kill/signal calls)
            if py_path in (WORKER_PATH, CONTROLLER_PATH):
                for tok in FORBIDDEN_SIGNAL_TOKENS:
                    self.assertNotIn(
                        tok,
                        src,
                        msg=f"Forbidden process-signaling token {tok!r} in {py_path.name}",
                    )

        # Markdown table column consistency & zero unescaped inner pipes in SPEC
        spec_lines = SPEC_PATH.read_text(encoding="utf-8").splitlines()
        active_cols: int | None = None
        table_count = 0
        mismatches: List[str] = []
        escaped_pipe_lines: List[int] = []
        for lineno, line in enumerate(spec_lines, start=1):
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                if r"\|" in stripped:
                    escaped_pipe_lines.append(lineno)
                cells = [c.strip() for c in stripped[1:-1].split("|")]
                col_count = len(cells)
                if active_cols is None:
                    active_cols = col_count
                    table_count += 1
                elif col_count != active_cols:
                    mismatches.append(
                        f"Line {lineno}: expected {active_cols} columns, got {col_count}"
                    )
            else:
                active_cols = None
        self.assertGreaterEqual(table_count, 4)
        self.assertEqual(mismatches, [], msg=f"Markdown table column mismatches: {mismatches}")
        self.assertEqual(
            escaped_pipe_lines,
            [],
            msg=f"Inner escaped pipe lines in Markdown tables: {escaped_pipe_lines}",
        )

    # ------------------------------------------------------------------
    # TEST 7: 2x isolated cold-start CPU dry-run subprocesses -> bit-exact SHA-256
    # ------------------------------------------------------------------
    def test_07_cold_start_2x_isolated_cpu_dryrun_reproducibility(self) -> None:
        iso_flags = _isolated_python_flags()
        expected_opt = 1 if not __debug__ else 0
        env = _cpu_env()
        worker_sha = worker.sha256_file(WORKER_PATH)

        with _make_traversable_tmpdir("phase7_gate0_coldstart_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_dir_1 = tmp_path / "cold_run_1"
            out_dir_2 = tmp_path / "cold_run_2"

            cmd1 = [
                sys.executable,
                *iso_flags,
                str(CONTROLLER_PATH),
                "--mode",
                "cpu-dryrun",
                "--output-dir",
                str(out_dir_1),
                "--expected-worker-sha256",
                worker_sha,
            ]
            cmd2 = [
                sys.executable,
                *iso_flags,
                str(CONTROLLER_PATH),
                "--mode",
                "cpu-dryrun",
                "--output-dir",
                str(out_dir_2),
                "--expected-worker-sha256",
                worker_sha,
            ]

            # Launch both isolated cold-start runs concurrently (independent temp dirs)
            p1 = subprocess.Popen(
                cmd1, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            p2 = subprocess.Popen(
                cmd2, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            out1, err1 = p1.communicate(timeout=1200)
            out2, err2 = p2.communicate(timeout=1200)

            self.assertEqual(p1.returncode, 0, msg=f"Cold run 1 failed: {err1}")
            self.assertEqual(p2.returncode, 0, msg=f"Cold run 2 failed: {err2}")

            ledger1 = json.loads((out_dir_1 / controller.LEDGER_FILENAME).read_text(encoding="utf-8"))
            ledger2 = json.loads((out_dir_2 / controller.LEDGER_FILENAME).read_text(encoding="utf-8"))
            rep1 = json.loads((out_dir_1 / controller.WORKER_REPORT_FILENAME).read_text(encoding="utf-8"))
            rep2 = json.loads((out_dir_2 / controller.WORKER_REPORT_FILENAME).read_text(encoding="utf-8"))

            for ledger, rep, stdout_str in ((ledger1, rep1, out1), (ledger2, rep2, out2)):
                self.assertEqual(ledger["status"], "OK")
                self.assertEqual(ledger["worker_returncode"], 0)
                self.assertEqual(ledger["worker_sha256"], worker_sha)
                self.assertEqual(
                    set(rep.keys()),
                    {"deterministic_payload", "deterministic_payload_sha256", "operational_metadata"},
                )
                self.assertEqual(stdout_str.strip(), rep["deterministic_payload_sha256"])
                self.assertEqual(
                    ledger["deterministic_payload_sha256"],
                    rep["deterministic_payload_sha256"],
                )
                op = rep["operational_metadata"]
                sf = op["sys_flags"]
                self.assertEqual(sf["isolated"], 1)
                self.assertEqual(sf["dont_write_bytecode"], 1)
                self.assertEqual(sf["ignore_environment"], 1)
                self.assertEqual(sf["optimize"], expected_opt)
                self.assertEqual(op["cuda_visible_devices"], "")
                if os.geteuid() == 0 or os.getuid() == worker.NOBODY_UID:
                    self.assertEqual(op["uid"], worker.NOBODY_UID)
                    self.assertEqual(op["gid"], worker.NOBODY_GID)
                    self.assertEqual(op["groups"], [])
                    if worker.VAULT_EACCES_PROBE_PATH.exists():
                        self.assertTrue(op["eacces_probe"]["eacces_confirmed"])

                # Runtime-only fields must never leak into deterministic_payload
                for rt_key in (
                    "generated_at_utc",
                    "pid",
                    "uid",
                    "hostname",
                    "elapsed_ms",
                    "ccd_cold_load_s",
                    "sys_flags",
                ):
                    self.assertIn(rt_key, op)
                    self.assertNotIn(rt_key, rep["deterministic_payload"])

            # Distinct PIDs across cold starts, bit-exact identical deterministic payload & SHA-256
            self.assertNotEqual(
                rep1["operational_metadata"]["pid"],
                rep2["operational_metadata"]["pid"],
            )
            bytes1 = worker.canonical_json_bytes(rep1["deterministic_payload"])
            bytes2 = worker.canonical_json_bytes(rep2["deterministic_payload"])
            self.assertEqual(bytes1, bytes2)
            self.assertEqual(
                rep1["deterministic_payload_sha256"],
                rep2["deterministic_payload_sha256"],
            )
            self.assertEqual(
                rep1["deterministic_payload_sha256"],
                worker.canonical_json_sha256(rep1["deterministic_payload"]),
            )
            self.assertEqual(len(rep1["deterministic_payload_sha256"]), 64)

            sys.stdout.write(
                "\nGATE0_COLDSTART_2X_DETERMINISTIC_PAYLOAD_SHA256="
                + rep1["deterministic_payload_sha256"]
                + "\n"
            )


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestPhase7H800SentinelGate0V1)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
