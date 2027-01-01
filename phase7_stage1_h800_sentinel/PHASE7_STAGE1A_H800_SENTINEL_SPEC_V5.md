# Phase 7 Stage-1A Non-Test Synthetic `1× H800` `60 GiB` VRAM & Wall-Clock Sentinel Specification (V5)

- **Document ID**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V5`
- **Supersedes**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V4` (all 16 V1, V2, V3, & V4 files remain frozen at `0444 0:0` and completely untouched)
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_stage1_h800_sentinel/`
- **Purpose**: Measure the exact `1× H800` peak VRAM footprint (in exact integer bytes), verified discrete-cell operating envelope (with zero extrapolation across failures), and steady-state per-target wall-clock runtime of unmodified `Raw protenix-v2.pt` under the locked dual-track Phase 7 inference contract (`C10 + 2×S5/200 + ConfidenceHead`) strictly on 100% deterministic synthetic RNP sequences prior to authorizing any Stage-1B or Stage-2 GPU workload.
- **Stage-1A Hard Boundaries**:
  1. **Zero GPU Execution During Build & Gate 0**: All Gate 0 build and verification tests execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) plus anonymous scalar/stub replay of the unified GPU sentinel loop and parent verification pipeline. Live GPU execution (`--mode gpu-live`) remains strictly fail-closed until `Codex #1` reviews and signs off the frozen V5 package with both a cryptographic V5 authorization receipt and a mandatory independent frozen V5 4-file approval manifest.
  2. **Zero Real Data, Zero Sealed Vaults, Zero Network**: Operates strictly on 5 deterministic synthetic RNP sequences (`SYN_*`). Never accesses `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`, `Dev30`, `H80`, `RNA3D_0513`, or any real PDB/mmCIF/metadata files. Contains zero banned network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`), zero cross-version `_v1`/`_v2`/`_v3`/`_v4` imports, and enforces kernel-level `PR_SET_NO_NEW_PRIVS` + `seccomp-bpf` network socket blocking inside every child worker.
  3. **Zero Upstream Modifications**: Strictly read-only on all 16 frozen V1, V2, V3, & V4 files, Stage-0 V1/V2/V3/Addendum files, Stage-1B-1 files, `Protenix/`, `phase3_rnp_wetlab/`, and `github_sync_rna_pro/`.
  4. **Zero `ast.Assert`**: Every V5 `.py` file uses explicit `if ...: raise ...` so execution is 100% identical under `-I -B` and `-O -I -B`.

---

## 1. Summary of V5 Closures (`Codex #1 §467.2` & `Dcap.py`)

| Audit Reference | V4 Gap Closed in V5 | Exact V5 Mechanism |
| :--- | :--- | :--- |
| `§467.2` (`Dcap.py` #1) | Worker V4 called `set_memory_fraction_fn` from pre-monitor baseline (`58 GiB`) BEFORE waiting on the initial background monitor sample, and did not reconcile whole-GPU `memory.used`/`memory.free` against `compute-apps` before model load; an unattributed `+22 GiB` whole-GPU jump at initial monitor still proceeded to load the model (`1` load, `2` cells) under the stale `58 GiB` allocator cap | `execute_gpu_sentinel_loop(...)` defers `set_memory_fraction_fn` strictly AFTER `monitor.wait_for_initial_sample(...)`. Before calling `set_memory_fraction_fn` or `load_model_fn()`, it performs exact pre-load whole-GPU reconciliation comparing `init_sample` against `pre_load_baseline`: `init_gpu_used_delta_bytes`, `init_gpu_free_delta_bytes`, `init_sum_apps_used_bytes`, `init_unattributed_used_bytes`, and `init_unattributed_delta_bytes`. Because the worker has allocated `0` bytes in `PRE_LOAD` phase, ANY increase in whole-GPU used (`init_gpu_used_delta_bytes > 0`), drop in whole-GPU free (`init_gpu_free_delta_bytes < 0`), or unattributed whole-GPU delta (`init_unattributed_delta_bytes != 0`) while `compute-apps` is unchanged immediately halts BEFORE `set_memory_fraction_fn` and BEFORE `load_model_fn()` with `first_failure_reason = "UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD"`, `model_load_calls == 0`, `allocator_cap_calls == 0`, `applied_memory_fraction = None`, `cells_dispatched == 0`, all 5 cells `NOT_RUN`, clean monitor exit, `post_cleanup_audit`, `sentinel_verdict = "FAILED"`, and `exit_code = 2` |
| `§467.2` (`Dcap.py` #2) | When a permitted tighter pre-load reading produced a stricter cap than baseline, the tighter cap was only checked against `min_required_model_headroom_bytes` (`12 GiB`) and never propagated to `set_memory_fraction_fn`, the background monitor, stage checkpoints, or parent deep verification | After pre-load reconciliation passes, worker V5 also queries `read_cuda_mem_fn()` (`pre_load_cuda_free_bytes`) and computes strictly non-increasing synchronized caps: `effective_free_before_load_bytes = min(baseline_free_bytes, init_gpu_free_bytes, pre_load_cuda_free_bytes)`, `synchronized_hard_incremental_cap_bytes = min(baseline_hard_cap, init_hard_cap, cuda_pre_load_hard_cap)`, and `synchronized_effective_cap_bytes = min(baseline_eff_cap, init_eff_cap, cuda_pre_load_eff_cap)` (NEVER exceeding `max_incremental_bytes` or baseline!). If `synchronized_effective_cap_bytes < min_required_model_headroom_bytes`, aborts BEFORE `set_memory_fraction_fn` and `load_model_fn()` with `INITIAL_MONITOR_INSUFFICIENT_HEADROOM` (`rc = 2`). Otherwise, calls `set_memory_fraction_fn(synchronized_effective_cap_bytes / baseline_total_bytes)` ONCE, immediately invokes strictly monotonic non-increasing `monitor.tighten_effective_cap(synchronized_effective_cap_bytes, hard_incremental_cap_bytes=synchronized_hard_incremental_cap_bytes)`, and enforces `synchronized_effective_cap_bytes` across `post_load`, ALL 5 cells × 6 stage checkpoints, `job_high_water_ledger`, and `safe_operating_envelope` |
| `§467.2` (`Dcap.py` #3) | Controller `verify_worker_report_deep` only verified the baseline admission cap and initial monitor headroom threshold, without verifying pre-load whole-GPU reconciliation deltas or that allocator, monitor, and all checkpoints used the synchronized stricter cap | `controller_v5.verify_worker_report_deep(...)` independently verifies from raw integer bytes: (1) `init_gpu_used_delta_bytes == 0`, `init_unattributed_delta_bytes == 0`, `init_gpu_free_delta_bytes >= 0` (cross-checked against `external_coexistence_audit.initial_snapshot`), (2) exact recomputation of `baseline_effective_cap_bytes`, `init_effective_cap_bytes`, `cuda_pre_load_effective_cap_bytes`, and `synchronized_effective_cap_bytes == min(...) <= baseline_effective_cap_bytes`, (3) `allocator_cap_set_after_initial_monitor is True`, `allocator_cap_calls == 1`, and `abs(applied_memory_fraction - (synchronized_effective_cap_bytes / baseline_total_bytes)) <= 1e-12`, and (4) `background_monitor["effective_cap_bytes"] == synchronized_effective_cap_bytes` AND every `post_load` and 5×6 cell stage checkpoint enforces `synchronized_effective_cap_bytes` |

All prior V4 closures remain preserved intact: 40/40 stop-on-first-anomaly enforcement, pre-load initial monitor timeout/error/low-free gate (`§465.2 #1`), 3-phase lifecycle background monitor active self-attribution (`§465.2 #2`), mandatory independent frozen 4-file approval manifest (`§465.2 #3`), 5-condition in-lock cleanup + parent post-exit GPU re-check (`§463.2 #1`), strict zero-change external coexistence (`tolerance = 0 B`), root/nobody separation, atomic claim-to-terminal guarantee, and kernel `seccomp-bpf` network isolation.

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

## 3. Exact Integer-Byte Resource, Pre-Load Reconciliation & Synchronized Cap, Lifecycle Attribution, Cleanup, & Coexistence Contract

| Constant / Guard | Exact Value | Exact Enforcement Rule |
| :--- | ---: | :--- |
| `GIB_BYTES` | `1_073_741_824` (`1024**3`) | Canonical binary GiB unit; all memory comparisons strictly use Python `int` bytes |
| `MAX_INCREMENTAL_BYTES` | `64_424_509_440` (`60 GiB`) | Hard upper bound on incremental VRAM; `64_424_509_441` (`60 GiB + 1 B`) FAILS |
| `MIN_FREE_BYTES` | `8_589_934_592` (`8 GiB`) | Hard lower bound on live GPU free VRAM; `8_589_934_591` (`8 GiB - 1 B`) FAILS |
| `DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES` | `2_147_483_648` (`2 GiB`) | Reserved outside PyTorch caching allocator for CUDA context and cuBLAS workspace |
| `MIN_REQUIRED_MODEL_HEADROOM_BYTES` | `12_884_901_888` (`12 GiB`) | Minimum `synchronized_effective_cap_bytes` required at baseline admission AND after pre-load initial monitor/CUDA cap synchronization before `protenix-v2.pt` FP32 load |
| `DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES` | `1_073_741_824` (`1 GiB`) | Bounded in-process CUDA driver context floor after unload/cleanup (`post_allocated_bytes == 0`, `post_reserved_bytes == 0`); any residual `> 1 GiB` FAILS `cleanup_verified_ok = False` (`rc = 2`); full process-absent release is verified post-exit by the parent controller |
| `DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES` | `0` (`0 B`) | Strict zero-change external coexistence: ANY non-zero change in any pre-existing external PID's `used_bytes`, any disappeared PID, or any new external PID immediately stops with `rc = 2` |
| `DEFAULT_MONITOR_INTERVAL_S` | `2.0` seconds | Independent background read-only `GpuTelemetryMonitor` polling cadence on `gpu_uuid`; explicitly labeled `discrete_polling_samples_not_continuous_peak = True` |
| `DEFAULT_INITIAL_MONITOR_TIMEOUT_S` | `5.0` seconds | Maximum wait for initial background monitor sample verification, whole-GPU reconciliation, and synchronized cap gate strictly BEFORE `set_memory_fraction_fn` and `load_model_fn()` |

### Pre-Load Whole-GPU Reconciliation & Synchronized Cap Gate (Before Allocator Cap & Model Load)
At `pre_load_baseline`, `read_cuda_mem_fn()` executes strictly BEFORE `query_smi_telemetry_fn(verified_uuid)` (consistent with every subsequent checkpoint) so that on live H800 hardware PyTorch's lazy primary CUDA context is already materialized and attributed to `self_pid` in `initial_smi` before the background monitor starts (with `self_pid` still excluded from external-PID checks). Strictly after `pre_load_baseline` and `monitor.start()` — and strictly BEFORE `set_memory_fraction_fn(...)` or `load_model_fn()` — `execute_gpu_sentinel_loop(...)` waits on `monitor.wait_for_initial_sample(timeout_s=initial_monitor_timeout_s)` and enforces ALL 4 pre-load gates:
1. **Monitor Health Gate**: `initial_sample_received is True` (else `INITIAL_MONITOR_SAMPLE_TIMEOUT`), `telemetry_error_count == 0`, `valid_sample_count >= 1`, and `monitor.first_violation is None`.
2. **External Coexistence Gate**: `initial_external_non_interference_ok is True` (zero disappeared PIDs, zero new PIDs, zero external byte change).
3. **Exact Whole-GPU Reconciliation Gate (`Dcap.py` closure)**:
   - `baseline_sum_apps_used_bytes = sum(a["used_bytes"] for a in baseline_apps)`
   - `baseline_unattributed_used_bytes = baseline_used_bytes - baseline_sum_apps_used_bytes`
   - `init_gpu_used_delta_bytes = init_sample["gpu_used_bytes"] - baseline_used_bytes`
   - `init_gpu_free_delta_bytes = init_sample["gpu_free_bytes"] - baseline_smi_free_bytes`
   - `init_sum_apps_used_bytes = sum(a["used_bytes"] for a in init_sample["apps"])`
   - `init_unattributed_used_bytes = init_sample["gpu_used_bytes"] - init_sum_apps_used_bytes`
   - `init_unattributed_delta_bytes = init_unattributed_used_bytes - baseline_unattributed_used_bytes`
   - With `0` bytes allocated by our worker in `PRE_LOAD` phase, ANY `init_gpu_used_delta_bytes != 0` OR `init_gpu_free_delta_bytes < 0` OR `init_unattributed_delta_bytes != 0` immediately halts BEFORE `set_memory_fraction_fn` and BEFORE `load_model_fn()` with `first_failure_reason = "UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD"`, `model_load_calls == 0`, `allocator_cap_calls == 0`, `applied_memory_fraction = None`, `cells_dispatched == 0`, all 5 cells `NOT_RUN`, `sentinel_verdict = "FAILED"`, and `rc = 2`.
4. **Strictly Non-Increasing Synchronized Cap Across Allocator, Monitor, Checkpoints, & Parent Verification**:
   - Queries `read_cuda_mem_fn()` right after `wait_for_initial_sample()` (`pre_load_cuda_free_bytes`, verifying `allocated == 0 and reserved == 0`).
   - Computes:
     - `effective_free_before_load_bytes = min(baseline_free_bytes, init_gpu_free_bytes, pre_load_cuda_free_bytes)`
     - `synchronized_hard_incremental_cap_bytes = min(baseline_hard_incremental_cap_bytes, init_hard_incremental_cap_bytes, cuda_pre_load_hard_cap_bytes)`
     - `synchronized_effective_cap_bytes = min(baseline_effective_cap_bytes, init_effective_cap_bytes, cuda_pre_load_effective_cap_bytes)` (guaranteed `<= baseline_effective_cap_bytes` — NEVER raises the cap!).
   - Verifies `effective_free_before_load_bytes >= min_free_bytes + safety_margin_bytes` and `synchronized_effective_cap_bytes >= min_required_model_headroom_bytes` (else aborts BEFORE `set_memory_fraction_fn` and `load_model_fn()` with `INITIAL_MONITOR_INSUFFICIENT_HEADROOM`, `0` loads, `0` cells, `rc = 2`).
   - ONLY AFTER all 4 gates pass: calls `set_memory_fraction_fn(synchronized_effective_cap_bytes / float(baseline_total_bytes))` ONCE (`allocator_cap_set_after_initial_monitor = True`, `allocator_cap_calls = 1`), immediately calls strictly monotonic non-increasing `monitor.tighten_effective_cap(synchronized_effective_cap_bytes, hard_incremental_cap_bytes=synchronized_hard_incremental_cap_bytes)`, and uses `synchronized_effective_cap_bytes` as THE effective cap for `post_load`, ALL 5 cells × 6 stage checkpoints, `job_high_water_ledger`, and `safe_operating_envelope`.

### Lifecycle-Synchronized Self-Process Attribution (Foreground & Background Monitor)
- **Foreground Active Allocation Rule (`allocated_bytes > 0` or `reserved_bytes > 0`, including `post_load` and all 6 checkpoints per cell)**: `self_pid` MUST appear in `nvidia-smi` compute-apps for `gpu_uuid` with `self_smi_bytes is not None and self_smi_bytes > 0`. Missing `self_pid` is NEVER coerced to `0`: it sets `self_smi_bytes = None`, `self_attribution_ok = False`, and immediately stops with `SELF_GPU_TELEMETRY_UNATTRIBUTED` (`rc = 2`).
- **Background Monitor 3-Phase Lifecycle**:
  1. `PRE_LOAD` (`require_self_attribution = False`): active strictly before `load_model_fn()` (before CUDA model allocation).
  2. `ACTIVE_ALLOCATION` (`require_self_attribution = True`): activated immediately after `load_model_fn()` returns (before Cell 1) with an immediate background active-phase verification poll. EVERY background sample collected in `ACTIVE_ALLOCATION` requires `self_pid` present in `gpu_uuid` compute-apps with `self_smi_bytes > 0`; any absence or non-positive value increments `active_self_missing_count` and `telemetry_error_count`, records `vram_violation` (`MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED`), and immediately stops (`rc = 2`).
  3. `POST_CLEANUP` (`require_self_attribution = False`): activated ONLY after `unload_model_fn()` and `final_cleanup_fn()` succeed cleanly AND PyTorch `allocated_bytes == 0 and reserved_bytes == 0` is verified.
- **Explicit Zero-Allocation Exceptions**: `self_pid` absence or `self_smi_bytes == 0` is permitted ONLY at verified-zero `PRE_LOAD` baseline and verified-zero `POST_CLEANUP` boundaries.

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
| `0` | `EXIT_OK` | Worker & Controller | `PASS` / `VERIFIED_PASS`: all 5 discrete cells cleanly verified within synchronized byte caps, pre-load whole-GPU reconciliation & cap synchronization passed before allocator cap & model load, finite outputs, strict foreground + active-phase background self-attribution, zero external change, clean monitor exit & per-phase coverage, 5-condition in-lock cleanup, parent post-exit GPU re-check, and full parent raw-value recomputation |
| `2` | `EXIT_RESOURCE_COEXISTENCE_ADMISSION` | Worker | Immediate stop on lock contention, device/UUID mismatch, admission rejection, initial monitor gate failure/timeout, unattributed pre-load whole-GPU memory change, insufficient synchronized headroom, VRAM cap breach, free-VRAM floor breach, CUDA OOM, unattributed foreground or active-phase background self telemetry, any external PID change/drift, telemetry loss, monitor violation/exit failure, or any cleanup/unload/post-cleanup failure |
| `3` | `EXIT_NUMERIC_OR_INTEGRITY` | Worker | Immediate stop on non-finite tensor/score, feature SHA mismatch vs. receipt, config mismatch, decoy count mismatch, missing stage checkpoints, or preflight integrity error |
| `4` | `EXIT_VERIFICATION_FAILED` | Controller | Parent deep raw-value recomputation rejected `worker_report.json` (`VERIFICATION_FAILED`) OR parent post-exit GPU re-check failed (`POST_EXIT_CLEANUP_VERIFICATION_FAILED`) |
| `5` | `EXIT_CONTROLLER_EXCEPTION_AFTER_CLAIM` | Controller | Unexpected controller exception after atomic `claim_<run_id>.json` creation; `terminal_<run_id>.json` is guaranteed written with `retry_attempted = False` |
| `124` | `EXIT_TIMEOUT_KILLED` | Controller | Child exceeded `--timeout-s`; child process group killed via `os.killpg(proc.pid, signal.SIGKILL)`, death verified, post-kill/post-exit audit persisted, zero retry |

---

## 4. Locked Dual-Track Inference Configuration, Mandatory 4-File Approval Manifest, & V5 Authorization Receipt

| Parameter | Locked Contract | Verification Mechanism |
| :--- | :--- | :--- |
| Base Checkpoint | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix/checkpoint/protenix-v2.pt` | Streaming SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599` |
| CCD Root (`PROTENIX_ROOT_DIR`) | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root` | `common/components.cif` SHA-256 `7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0` |
| Pinned Runtime Dependencies | `PROTENIX_PY` (`python` realpath), `expected_torch_version`, `expected_numpy_version` | Verified in receipt and mandatory frozen approval manifest via stdlib `importlib.metadata` (controller) and runtime module `__version__` (worker `gpu-live`) |
| Precision & Kernels | Pure FP32 (`allow_tf32=False`, `float32_matmul_precision="highest"`, Math SDPA only, `LAYERNORM_TYPE="torch"`, `triangle_*="torch"`, `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `NVIDIA_TF32_OVERRIDE="0"`) | Verified before model load and before every cell |
| Shared Pool Contract | `N_cycle=10` trunk + `2×S5/200` diffusion (`S=10`) + `ConfidenceHead` (`need_atom_confidence=True`, `Hpolish=OFF`, `use_template=False`, `use_rna_msa=False`, `use_msa=True`) | Verified in worker config builder and parent deep verification |
| Kernel Network Isolation | `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER)` blocking `SYS_socket` for `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_VSOCK` and non-x86_64 compat arch (`EACCES`) | Installed in controller `preexec_fn` (zero `socket` import, zero proxy mutation); probed inside child via `ctypes` `libc.socket` and `/proc/self/status`; verified by parent controller |
| Parent/Child Identity Separation | `--mode gpu-live` strictly requires root controller (`euid == 0`) owning `0700 0:0` `--ledger-dir` isolated from `nobody (65534:65534, groups=[])` child | Zero same-UID `gpu-live` fallback; non-root caller allowed strictly in `--mode cpu-dryrun` / offline Gate 0 |
| Claim-to-Terminal Guarantee | Atomic `O_CREAT/O_EXCL` `claim_<run_id>.json` (`phase7_stage1a_h800_sentinel_claim_v5`) followed by `try/except` guaranteeing `terminal_<run_id>.json` (`phase7_stage1a_h800_sentinel_controller_ledger_v5`, `0600`) | Every post-claim failure writes terminal ledger with `retry_attempted = False`; repeat `run_id` fails closed with `ERR_RUN_ID_ALREADY_CLAIMED` |
| Mandatory V5 Receipt & Independent Frozen 4-File Approval Manifest | `--authorization-receipt` (`phase7_stage1a_h800_sentinel_gpu_authorization_v5`, `AUTHORIZED_GPU_LIVE_SENTINEL_V5_ONLY`) AND **MANDATORY** distinct regular non-symlink `--approval-manifest` (`phase7_stage1a_h800_sentinel_approval_manifest_v5`); zero fallback path (`independent_manifest_file_verified` is ALWAYS `True`) | Verified independently in BOTH controller V5 and worker V5: `os.lstat` symlink rejection before path resolution, streaming SHA-256 equality with `receipt["approval_manifest_sha256"]`, and exact cross-verification of `run_id`, 40-hex `approved_git_commit`, ALL 4 live V5 file SHA-256s (`worker_sha256`, `controller_sha256`, `spec_sha256`, `gate0_test_sha256`), runtime versions, asset SHAs, all 5 feature SHAs, MANDATORY non-null `expected_gpu_uuid`, `fixed_lock_path`, `output_dir`, `ledger_dir`, `worker_uid == 65534`, `worker_gid == 65534`, exact byte caps (`max_post_cleanup_context_bytes <= 1 GiB`, `external_drift_tolerance_bytes == 0`), and `timeout_s <= 7200` |

---

## 5. V5 Deliverables & Offline CPU Gate 0 Protocol

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V5.md` | Engineering specification for V5 (this document) |
| `phase7_h800_synthetic_sentinel_worker_v5.py` | Self-contained V5 sentinel worker (`--mode cpu-dryrun`, fail-closed `--mode gpu-live` with mandatory `--approval-manifest`, unified injectable `execute_gpu_sentinel_loop` with pre-load whole-GPU reconciliation, strictly non-increasing synchronized cap across allocator/monitor/checkpoints, and 3-phase lifecycle monitor) |
| `run_phase7_h800_sentinel_controller_v5.py` | Trusted outer controller (strict root/nobody `gpu-live` separation, mandatory independent frozen `--approval-manifest`, parent-exclusive `0700` ledger, atomic claim with post-claim terminal guarantee, kernel `seccomp-bpf` network isolation, timeout pgid `SIGKILL`, parent post-exit GPU re-check, full raw-value deep verification including pre-load whole-GPU reconciliation, synchronized cap & allocator fraction verification, and active-phase monitor coverage) |
| `test_phase7_h800_sentinel_gate0_v5.py` | Pure-CPU Gate 0 V5 verification suite (`-I -B`, `-O -I -B`, and `nobody -I -B`) |

All Gate 0 V5 tests execute strictly with `CUDA_VISIBLE_DEVICES=""` across all 3 modes:
1. `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v5.py`
2. `PROTENIX_PY -O -I -B test_phase7_h800_sentinel_gate0_v5.py`
3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v5.py`
