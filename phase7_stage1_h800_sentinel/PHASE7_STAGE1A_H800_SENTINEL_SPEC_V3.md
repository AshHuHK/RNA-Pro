# Phase 7 Stage-1A Non-Test Synthetic `1× H800` `60 GiB` VRAM & Wall-Clock Sentinel Specification (V3)

- **Document ID**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V3`
- **Supersedes**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V2` (all 8 V1 & V2 files remain frozen at `0444 0:0` and completely untouched)
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_stage1_h800_sentinel/`
- **Purpose**: Measure the exact `1× H800` peak VRAM footprint (in exact integer bytes), verified discrete-cell operating envelope (with zero extrapolation across failures), and steady-state per-target wall-clock runtime of unmodified `Raw protenix-v2.pt` under the locked dual-track Phase 7 inference contract (`C10 + 2×S5/200 + ConfidenceHead`) strictly on 100% deterministic synthetic RNP sequences prior to authorizing any Stage-1B or Stage-2 GPU workload.
- **Stage-1A Hard Boundaries**:
  1. **Zero GPU Execution During Build & Gate 0**: All Gate 0 build and verification tests execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) plus anonymous scalar/stub replay of the unified GPU sentinel loop and parent verification pipeline. Live GPU execution (`--mode gpu-live`) remains strictly fail-closed until `Codex #1` reviews and signs off the frozen V3 package with a cryptographic V3 authorization receipt and approval manifest.
  2. **Zero Real Data, Zero Sealed Vaults, Zero Network**: Operates strictly on 5 deterministic synthetic RNP sequences (`SYN_*`). Never accesses `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`, `Dev30`, `H80`, `RNA3D_0513`, or any real PDB/mmCIF/metadata files. Contains zero banned network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`), zero cross-version `_v1`/`_v2` imports, and enforces kernel-level `PR_SET_NO_NEW_PRIVS` + `seccomp-bpf` network socket blocking inside every child worker.
  3. **Zero Upstream Modifications**: Strictly read-only on all 8 frozen V1 & V2 files, Stage-0 V1/V2/V3/Addendum files, `Protenix/`, `phase3_rnp_wetlab/`, and `github_sync_rna_pro/`.
  4. **Zero `ast.Assert`**: Every V3 `.py` file uses explicit `if ...: raise ...` so execution is 100% identical under `-I -B` and `-O -I -B`.

---

## 1. Summary of V3 Closures (`Codex #1 §463.2 #1–#4`)

| Audit Reference | V2 Gap Closed in V3 | Exact V3 Mechanism |
| :--- | :--- | :--- |
| `§463.2 #1` | Unload and final cleanup exceptions were silently swallowed; `pre_cell_cleanup` exceptions leaked uncaught; `post_cleanup_audit` ignored `5 GiB` self residual; no parent post-exit GPU re-check | Every lifecycle phase (`pre_load_baseline`, `model_load`, `post_load`, `pre_cell_cleanup`, `pre_cell_reset_peak`, `cell_execution`, `post_cell_cleanup`, `unload_model`, `final_cleanup`, `post_cleanup_audit`) is cleanly wrapped; separates primary `first_failure_reason` from `cleanup_failure_reasons` without overwriting primary cause; in-lock `post_cleanup_audit` verifies all 5 mandatory conditions (`unload_exception is None`, `final_cleanup_exception is None`, `post_allocated_bytes == 0`, `post_reserved_bytes == 0`, `post_self_smi_bytes <= 1 GiB` bounded CUDA driver context floor, `post_gpu_free_bytes >= 8 GiB`, `post_total_incremental_used_bytes <= 1 GiB`, external state unchanged); parent controller independently re-checks `expected_gpu_uuid` AFTER child exit confirming child PID absent, free >= `8 GiB`, and zero external change (`rc = 4` on any failure) |
| `§463.2 #2` | Missing `self_pid` in `nvidia-smi` was coerced to `0`; `+64 MiB` external change passed under 64 MiB tolerance; monitor `join()` did not verify thread exit or sample coverage | Whenever PyTorch `allocated_bytes > 0` or `reserved_bytes > 0`, `self_pid` MUST appear in `gpu_uuid` compute-apps with positive integer `self_smi_bytes > 0` (missing -> `self_smi_bytes = None`, `self_attribution_ok = False`, immediate stop `SELF_GPU_TELEMETRY_UNATTRIBUTED`, `rc = 2`); `DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES = 0` stops on ANY non-zero external change (`EXTERNAL_GPU_MEMORY_CHANGED`, `rc = 2`); `GpuTelemetryMonitor` verifies `not thread.is_alive()` (`monitor_thread_exited_cleanly`), records initial + final valid samples (`valid_sample_count >= 2`, `first_valid_sample_utc`, `last_valid_sample_utc`, `coverage_duration_s >= 0.0`, `telemetry_error_count == 0`), and explicitly sets `discrete_polling_samples_not_continuous_peak = True` |
| `§463.2 #3` | `verify_worker_report_deep` trusted worker summaries and accepted empty monitor, `7 GiB` admission/cleanup free, inconsistent stage `self_smi_bytes = 61 GiB`, and `job_peak_reserved_bytes = 0` | Full parent-side raw-value recomputation of admission bounds, `pre_load_baseline`, `post_load_checkpoint`, all 6 required checkpoints on all 5 cells (`trunk_c10`, `diffusion_cache`, `diff_batch1`, `diff_batch2`, `confidence_head`, `post_cell_cleanup`), exact equality of `gpu_delta_used_bytes` and `total_incremental_used_bytes`, complete `background_monitor` exit/coverage/bounds, complete 5-condition `post_cleanup_audit`, and exact equality against all 6 `job_high_water_ledger` aggregates |
| `§463.2 #4` | Receipt bound only 3 files, allowed `expected_gpu_uuid = None`, lacked runtime dependency versions and independent approval manifest binding, and post-claim exceptions could omit terminal ledger | V3 receipt (`phase7_stage1a_h800_sentinel_gpu_authorization_v3`) binds independent frozen approval manifest (`approval_manifest_sha256`), exact 40-hex `approved_git_commit`, ALL 4 V3 file SHA-256s (`worker`, `controller`, `spec`, `gate0_test`), runtime dependency bindings (`protenix_py_realpath`, `expected_torch_version`, `expected_numpy_version`, `protenix_v2_ckpt_sha256`, `components_cif_sha256`), all 5 feature SHA-256s, MANDATORY non-null `expected_gpu_uuid`, fixed lock/output/ledger paths, `external_drift_tolerance_bytes == 0`, and `max_post_cleanup_context_bytes <= 1 GiB`; `--mode gpu-live` strictly requires root parent (`euid == 0`) isolated from `nobody (65534:65534)` child; post-claim `try/except` guarantees `terminal_<run_id>.json` (`CONTROLLER_EXCEPTION_AFTER_CLAIM`, `rc = 5`, `retry_attempted = False`) on any error after atomic claim |

---

## 2. Five-Cell Synthetic Stress Matrix

All 5 synthetic RNP cells consist of one deterministic synthetic protein chain (`20` standard amino acids `ACDEFGHIKLMNPQRSTVWY`) and one deterministic synthetic RNA chain (`4` standard nucleotides `ACGU`) generated via SHA-256 counter-mode keyed exclusively by `(cell_id, chain_type, length)` with zero dependence on `PYTHONHASHSEED` or external data.

| Cell ID | Total Tokens | Protein (aa) | RNA (nt) | Verified Heavy Atoms | Synthetic A3M Rows | Featurized `n_msa_rows` | Locked `chunk_size` | Stress Objective |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `SYN_512_STD` | `512` | `384` | `128` | `5931` | `16` | `17` | `None` | Mid-size RNP baseline below 700-token chunking threshold |
| `SYN_700_LO` | `700` | `520` | `180` | `8061` | `16` | `17` | `None` | Lower side of 700/701 chunking boundary (max unchunked attention) |
| `SYN_701_HI` | `701` | `521` | `180` | `8167` | `16` | `17` | `128` | Upper side of 700/701 chunking boundary (`chunk_size=128` engages) |
| `SYN_896_ATOMHEAVY` | `896` | `448` | `448` | `13222` | `16` | `17` | `128` | High heavy-atom density RNA-rich RNP (`14.76` atoms/token, `> 13,000` heavy atoms) |
| `SYN_1024_DEEPMSA` | `1024` | `768` | `256` | `11754` | `512` | `513` | `128` | Cap-boundary token count combined with deep 512-row protein MSA |

---

## 3. Exact Integer-Byte Resource, Self-Attribution, Cleanup, & Coexistence Contract

| Constant / Guard | Exact Integer-Byte Value | Exact Enforcement Rule |
| :--- | ---: | :--- |
| `GIB_BYTES` | `1_073_741_824` (`1024**3`) | Canonical binary GiB unit; all comparisons strictly use Python `int` bytes |
| `MAX_INCREMENTAL_BYTES` | `64_424_509_440` (`60 GiB`) | Hard upper bound on incremental VRAM; `64_424_509_441` (`60 GiB + 1 B`) FAILS |
| `MIN_FREE_BYTES` | `8_589_934_592` (`8 GiB`) | Hard lower bound on live GPU free VRAM; `8_589_934_591` (`8 GiB - 1 B`) FAILS |
| `DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES` | `2_147_483_648` (`2 GiB`) | Reserved outside PyTorch caching allocator for CUDA context and cuBLAS workspace |
| `MIN_REQUIRED_MODEL_HEADROOM_BYTES` | `12_884_901_888` (`12 GiB`) | Minimum `effective_total_incremental_cap_bytes` required to admit `protenix-v2.pt` FP32 load |
| `DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES` | `1_073_741_824` (`1 GiB`) | Bounded in-process CUDA driver context floor after unload/cleanup (`post_allocated_bytes == 0`, `post_reserved_bytes == 0`); any residual `> 1 GiB` FAILS `cleanup_verified_ok = False` (`rc = 2`); full process-absent release is then verified post-exit by the parent controller |
| `DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES` | `0` (`0 B`) | Strict zero-change external coexistence: ANY non-zero change in any pre-existing external PID's `used_bytes`, any disappeared PID, or any new external PID immediately stops with `rc = 2` |
| `DEFAULT_MONITOR_INTERVAL_S` | `2.0` seconds | Independent background read-only `GpuTelemetryMonitor` polling cadence on `gpu_uuid`; explicitly labeled `discrete_polling_samples_not_continuous_peak = True` |

### Self-Process Attribution Rule & Explicit Zero-Allocation Exceptions
- **Active Allocation Rule (`allocated_bytes > 0` or `reserved_bytes > 0`, including `post_load` and all 6 checkpoints per cell)**: `self_pid` MUST appear in `nvidia-smi` compute-apps for `gpu_uuid` with `self_smi_bytes is not None and self_smi_bytes > 0`. Missing `self_pid` is NEVER coerced to `0`: it sets `self_smi_bytes = None`, `self_attribution_ok = False`, and immediately stops with `SELF_GPU_TELEMETRY_UNATTRIBUTED` (`rc = 2`).
- **Explicit Zero-Allocation Exceptions**: `self_pid` absence or `self_smi_bytes == 0` is explicitly permitted ONLY at:
  1. `pre_load_baseline` before CUDA model allocation when `allocated_bytes == 0` and `reserved_bytes == 0`;
  2. `post_cleanup_audit` after model unload and final CUDA cleanup when `post_allocated_bytes == 0` and `post_reserved_bytes == 0`.

### In-Lock Post-Cleanup Audit & Parent Post-Exit GPU Re-Check
1. Inside `ExclusiveGpuLock`, `post_cleanup_audit` requires ALL 5 conditions for `cleanup_verified_ok == True`:
   - `unload_exception is None` and `final_cleanup_exception is None`;
   - `post_allocated_bytes == 0` and `post_reserved_bytes == 0`;
   - `self_attribution_ok is True` and `post_self_smi_bytes <= max_post_cleanup_context_bytes` (`<= 1 GiB`);
   - `post_gpu_free_bytes >= min_free_bytes` (`>= 8 GiB`) and `post_total_incremental_used_bytes <= max_post_cleanup_context_bytes` (`<= 1 GiB`);
   - `external_non_interference_ok is True` (zero disappeared PIDs, zero new PIDs, zero byte change).
2. In `--mode gpu-live`, AFTER the child process exits, the root parent controller independently queries `expected_gpu_uuid` read-only via `nvidia-smi` to verify:
   - `child_pid_absent_after_exit == True`;
   - `post_exit_gpu_free_bytes >= min_free_bytes`;
   - `post_exit_external_ok == True` (all external co-resident PIDs alive and exact zero-byte change).
   Any missing telemetry or failed post-exit invariant sets `status = "POST_EXIT_CLEANUP_VERIFICATION_FAILED"` and `rc = 4`.

### Strict Stop-On-First-Anomaly & Controller Exit Codes

| Exit Code | Constant | Scope | Meaning |
| ---: | :--- | :--- | :--- |
| `0` | `EXIT_OK` | Worker & Controller | `PASS` / `VERIFIED_PASS`: all 5 discrete cells cleanly verified within byte caps, finite outputs, strict self-attribution, zero external change, clean monitor exit & coverage, 5-condition in-lock cleanup, parent post-exit GPU re-check, and full parent raw-value recomputation |
| `2` | `EXIT_RESOURCE_COEXISTENCE_ADMISSION` | Worker | Immediate stop on lock contention, device/UUID mismatch, admission rejection, VRAM cap breach, free-VRAM floor breach, CUDA OOM, unattributed self telemetry, any external PID change/drift, telemetry loss, monitor violation/exit failure, or any cleanup/unload/post-cleanup failure |
| `3` | `EXIT_NUMERIC_OR_INTEGRITY` | Worker | Immediate stop on non-finite tensor/score, feature SHA mismatch vs. receipt, config mismatch, decoy count mismatch, missing stage checkpoints, or preflight integrity error |
| `4` | `EXIT_VERIFICATION_FAILED` | Controller | Parent deep raw-value recomputation rejected `worker_report.json` (`VERIFICATION_FAILED`) OR parent post-exit GPU re-check failed (`POST_EXIT_CLEANUP_VERIFICATION_FAILED`) |
| `5` | `EXIT_CONTROLLER_EXCEPTION_AFTER_CLAIM` | Controller | Unexpected controller exception after atomic `claim_<run_id>.json` creation; `terminal_<run_id>.json` is guaranteed written with `retry_attempted = False` |
| `124` | `EXIT_TIMEOUT_KILLED` | Controller | Child exceeded `--timeout-s`; child process group killed via `os.killpg(proc.pid, signal.SIGKILL)`, death verified, post-kill/post-exit audit persisted, zero retry |

---

## 4. Locked Dual-Track Inference Configuration, 4-File Approval Manifest, & V3 Authorization Receipt

| Parameter | Locked Contract | Verification Mechanism |
| :--- | :--- | :--- |
| Base Checkpoint | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix/checkpoint/protenix-v2.pt` | Streaming SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599` |
| CCD Root (`PROTENIX_ROOT_DIR`) | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root` | `common/components.cif` SHA-256 `7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0` |
| Pinned Runtime Dependencies | `PROTENIX_PY` (`python` realpath), `expected_torch_version`, `expected_numpy_version` | Verified in receipt/manifest via stdlib `importlib.metadata` (controller) and runtime module `__version__` (worker `gpu-live`) |
| Precision & Kernels | Pure FP32 (`allow_tf32=False`, `float32_matmul_precision="highest"`, Math SDPA only, `LAYERNORM_TYPE="torch"`, `triangle_*="torch"`, `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `NVIDIA_TF32_OVERRIDE="0"`) | Verified before model load and before every cell |
| Shared Pool Contract | `N_cycle=10` trunk + `2×S5/200` diffusion (`S=10`) + `ConfidenceHead` (`need_atom_confidence=True`, `Hpolish=OFF`, `use_template=False`, `use_rna_msa=False`, `use_msa=True`) | Verified in worker config builder and parent deep verification |
| Kernel Network Isolation | `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER)` blocking `SYS_socket` for `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_VSOCK` and non-x86_64 compat arch (`EACCES`) | Installed in controller `preexec_fn` (zero `socket` import, zero proxy mutation); probed inside child via `ctypes` `libc.socket` and `/proc/self/status`; verified by parent controller |
| Parent/Child Identity Separation | `--mode gpu-live` strictly requires root controller (`euid == 0`) owning `0700 0:0` `--ledger-dir` isolated from `nobody (65534:65534, groups=[])` child | Zero same-UID `gpu-live` fallback; non-root caller allowed strictly in `--mode cpu-dryrun` / offline Gate 0 |
| Claim-to-Terminal Guarantee | Atomic `O_CREAT/O_EXCL` `claim_<run_id>.json` followed by `try/except` guaranteeing `terminal_<run_id>.json` (`0600`) | Every post-claim failure writes terminal ledger with `retry_attempted = False`; repeat `run_id` fails closed with `ERR_RUN_ID_ALREADY_CLAIMED` |
| V3 Receipt & 4-File Approval Manifest | Receipt `phase7_stage1a_h800_sentinel_gpu_authorization_v3` (`AUTHORIZED_GPU_LIVE_SENTINEL_V3_ONLY`) + optional frozen `phase7_stage1a_h800_sentinel_approval_manifest_v3` (`approval_manifest_sha256`) | Cryptographically binds `run_id`, 40-hex `approved_git_commit`, `authorized_by`, `approval_manifest_sha256`, ALL 4 live V3 file SHA-256s (`worker_sha256`, `controller_sha256`, `spec_sha256`, `gate0_test_sha256`), runtime versions, asset SHAs, all 5 feature SHAs, MANDATORY non-null `expected_gpu_uuid`, fixed lock/output/ledger paths, `worker_uid/gid == 65534`, exact byte caps (`max_post_cleanup_context_bytes <= 1 GiB`, `external_drift_tolerance_bytes == 0`), and `timeout_s` |

---

## 5. V3 Deliverables & Offline CPU Gate 0 Protocol

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V3.md` | Engineering specification for V3 (this document) |
| `phase7_h800_synthetic_sentinel_worker_v3.py` | Self-contained V3 sentinel worker (`--mode cpu-dryrun`, fail-closed `--mode gpu-live`, unified injectable `execute_gpu_sentinel_loop`) |
| `run_phase7_h800_sentinel_controller_v3.py` | Trusted outer controller (strict root/nobody `gpu-live` separation, parent-exclusive `0700` ledger, atomic claim with post-claim terminal guarantee, kernel `seccomp-bpf` network isolation, timeout pgid `SIGKILL`, parent post-exit GPU re-check, full raw-value deep verification) |
| `test_phase7_h800_sentinel_gate0_v3.py` | Pure-CPU Gate 0 V3 verification suite (`-I -B`, `-O -I -B`, and `nobody -I -B`) |

All Gate 0 V3 tests execute strictly with `CUDA_VISIBLE_DEVICES=""` across all 3 modes:
1. `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v3.py`
2. `PROTENIX_PY -O -I -B test_phase7_h800_sentinel_gate0_v3.py`
3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v3.py`
