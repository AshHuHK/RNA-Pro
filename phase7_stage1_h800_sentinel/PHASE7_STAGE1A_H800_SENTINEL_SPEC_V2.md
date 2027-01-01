# Phase 7 Stage-1A Non-Test Synthetic `1× H800` `60 GiB` VRAM & Wall-Clock Sentinel Specification (V2)

- **Document ID**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V2`
- **Supersedes**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V1` (V1 files remain frozen at `0444 0:0` and untouched)
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_stage1_h800_sentinel/`
- **Purpose**: Measure the exact `1× H800` peak VRAM footprint (in exact integer bytes), verified discrete-cell operating envelope (with zero extrapolation across failures), and steady-state per-target wall-clock runtime of unmodified `Raw protenix-v2.pt` under the locked dual-track Phase 7 inference contract (`C10 + 2×S5/200 + ConfidenceHead`) strictly on 100% deterministic synthetic RNP sequences prior to authorizing any Stage-1B or Stage-2 GPU workload.
- **Stage-1A Hard Boundaries**:
  1. **Zero GPU Execution During Build & Gate 0**: All Gate 0 build and verification tests execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) plus anonymous scalar/stub replay of the unified GPU sentinel loop. Live GPU execution (`--mode gpu-live`) remains strictly fail-closed until `Codex #1` reviews and signs off the frozen V2 package with a cryptographic V2 authorization receipt.
  2. **Zero Real Data, Zero Sealed Vaults, Zero Network**: Operates strictly on 5 deterministic synthetic RNP sequences (`SYN_*`). Never accesses `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`, `Dev30`, `H80`, `RNA3D_0513`, or any real PDB/mmCIF/metadata files. Contains zero banned network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`) and enforces kernel-level `PR_SET_NO_NEW_PRIVS` + `seccomp-bpf` network socket blocking inside every child worker.
  3. **Zero Upstream Modifications**: Strictly read-only on all frozen V1 files, Stage-0 V1/V2/V3/Addendum files, `Protenix/`, `phase3_rnp_wetlab/`, and `github_sync_rna_pro/`.
  4. **Zero `ast.Assert`**: Every V2 `.py` file uses explicit `if ...: raise ...` so execution is 100% identical under `-I -B` and `-O -I -B`.

---

## 1. Summary of V2 Closures (`Codex #1 §461.2–§461.3`)

| Audit Reference | V1 Gap Closed in V2 | Exact V2 Mechanism |
| :--- | :--- | :--- |
| `§461.2 #1` | V1 continued to cell `i+1` after a breach and exited `0` | Unified `execute_gpu_sentinel_loop(...)` stops on the FIRST anomaly of any kind, cleans up GPU tensors, runs post-cleanup audit, marks ALL remaining cells `NOT_RUN`, writes terminal report, and exits non-zero (`rc = 2` resource/coexistence/admission, `rc = 3` numeric/integrity) |
| `§461.2 #2` | V1 could imply continuous token headroom across failures | Zero extrapolation: reports strictly `observed_completed_cells` completed before first failure (`[]` if Cell 1 fails), sets `continuous_upper_bound_claimed = False` and `extrapolation_across_failure_forbidden = True`, and emits discrete-cell wall-clock observations only |
| `§461.3 #1` | Float GiB rounding, lock-after-CUDA, no pre-load admission, no single-H800 UUID check | Exact Python `int` bytes everywhere (`60 GiB + 1 B` fails, `8 GiB - 1 B` fails); `ExclusiveGpuLock` acquired BEFORE any CUDA init without ever calling `chown`/`chmod` on existing lockfiles; PyTorch-to-`nvidia-smi` single-H800 UUID check; pre-load admission + `set_per_process_memory_fraction` BEFORE model load |
| `§461.3 #2` | Per-cell peak reset hid cumulative job peak; no continuous monitor; no external memory drift / new-PID detection | Thread-safe `JobHighWaterLedger` spans `pre_load` through `final_cleanup`; independent background read-only `GpuTelemetryMonitor` polls `nvidia-smi` on `gpu_uuid`; strict coexistence audit flags disappeared PIDs, new PIDs, memory drift above `64 MiB`, and missing telemetry |
| `§461.3 #3` | Shared writable output ledger, no atomic one-shot claim, shallow `rc == 0` check, no timeout pgid cleanup, no kernel network isolation | Parent-exclusive `--ledger-dir` (`0700 0:0` unreachable by `nobody`) + atomic `O_CREAT/O_EXCL` `claim_<run_id>.json` + fresh non-preexisting `--output-dir` + kernel `seccomp-bpf` network blocking + `start_new_session` timeout `SIGKILL` of child pgid + deep parent verification of `worker_report.json` + zero auto-retry |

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

## 3. Exact Integer-Byte Resource, Admission, & Coexistence Contract

| Constant / Guard | Exact Integer-Byte Value | Exact Enforcement Rule |
| :--- | ---: | :--- |
| `GIB_BYTES` | `1_073_741_824` (`1024**3`) | Canonical binary GiB unit; all comparisons strictly use Python `int` bytes |
| `MAX_INCREMENTAL_BYTES` | `64_424_509_440` (`60 GiB`) | Hard upper bound on incremental VRAM; `64_424_509_441` (`60 GiB + 1 B`) FAILS |
| `MIN_FREE_BYTES` | `8_589_934_592` (`8 GiB`) | Hard lower bound on live GPU free VRAM; `8_589_934_591` (`8 GiB - 1 B`) FAILS |
| `DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES` | `2_147_483_648` (`2 GiB`) | Reserved outside PyTorch caching allocator for CUDA context and cuBLAS workspace |
| `MIN_REQUIRED_MODEL_HEADROOM_BYTES` | `12_884_901_888` (`12 GiB`) | Minimum `effective_total_incremental_cap_bytes` required to admit `protenix-v2.pt` FP32 load |
| `DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES` | `67_108_864` (`64 MiB`) | Max allowed `abs(delta_bytes)` for any pre-existing external PID on `gpu_uuid` |
| `DEFAULT_MONITOR_INTERVAL_S` | `2.0` seconds | Background read-only `GpuTelemetryMonitor` polling cadence on `gpu_uuid` |

### Exact Pre-Load Admission & Lock-First Sequence
1. Acquire fixed non-blocking exclusive `fcntl.flock(LOCK_EX and LOCK_NB)` on `--lock-file` BEFORE any CUDA initialization, telemetry query, or model load. Reject symlinks (`O_NOFOLLOW`), verify regular file via `fstat`, create via `O_CREAT` + `O_EXCL` ONLY if non-existent, and NEVER invoke `chown` or `chmod` on any existing lockfile or directory.
2. Verify `torch.cuda.device_count() == 1`, `"H800"` in device name, exact PyTorch-CUDA to `nvidia-smi` `GPU-...` UUID correspondence, and optional `expected_gpu_uuid` binding.
3. Capture live baseline telemetry (`baseline_total_bytes`, `baseline_used_bytes`, `baseline_free_bytes`, `initial_external_apps`) strictly filtered to `gpu_uuid`.
4. Compute exact admission bounds:
   - `available_above_floor_bytes = baseline_free_bytes - min_free_bytes`
   - `hard_incremental_cap_bytes = min(max_incremental_bytes, available_above_floor_bytes)`
   - `effective_total_incremental_cap_bytes = hard_incremental_cap_bytes - safety_margin_bytes`
   - If `baseline_free_bytes < min_free_bytes + safety_margin_bytes`, `effective_total_incremental_cap_bytes <= 0`, or `effective_total_incremental_cap_bytes < min_required_model_headroom_bytes`: IMMEDIATELY STOP (`ADMISSION_INSUFFICIENT_FREE_VRAM`, `0` cells dispatched, all 5 cells `NOT_RUN`, `rc = 2`).
5. Enforce `torch.cuda.set_per_process_memory_fraction(effective_total_incremental_cap_bytes / baseline_total_bytes, 0)` BEFORE loading `protenix-v2.pt`.
6. Start `GpuTelemetryMonitor`, load model, run `post_load` checkpoint, and execute the 5 synthetic cells sequentially with stop-on-first-anomaly across `trunk_c10`, `diffusion_cache`, `diff_batch1`, `diff_batch2`, `confidence_head`, and `post_cell_cleanup`.

### Strict Stop-On-First-Anomaly Exit Codes
- `0` (`EXIT_OK`): `sentinel_verdict == "PASS"` — all 5 discrete cells cleanly verified within byte caps, finite outputs, zero coexistence drift, zero monitor alerts, clean post-cleanup audit.
- `2` (`EXIT_RESOURCE_COEXISTENCE_ADMISSION`): Immediate stop on GPU lock contention (`GPU_LOCK_BUSY`), device/UUID mismatch, admission rejection, VRAM cap breach, free-VRAM floor breach, CUDA OOM, disappeared external PID, new external PID, external memory drift `> tolerance`, telemetry loss, or background monitor violation.
- `3` (`EXIT_NUMERIC_OR_INTEGRITY`): Immediate stop on non-finite tensor/score, feature SHA mismatch vs. receipt, config mismatch, decoy count mismatch, or preflight receipt/integrity error.
- `4` (`EXIT_VERIFICATION_FAILED`, controller only): Parent deep verification rejected `worker_report.json` even if child exited `0`.
- `124` (`EXIT_TIMEOUT_KILLED`, controller only): Child exceeded `--timeout-s`, child process group killed via `os.killpg(proc.pid, signal.SIGKILL)`, death verified, post-kill audit persisted, zero retry.

---

## 4. Locked Dual-Track Inference Configuration & Cryptographic V2 Authorization Receipt

| Parameter | Locked Contract | Verification Mechanism |
| :--- | :--- | :--- |
| Base Checkpoint | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix/checkpoint/protenix-v2.pt` | Streaming SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599` |
| CCD Root (`PROTENIX_ROOT_DIR`) | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root` | `common/components.cif` SHA-256 `7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0` |
| Pinned Interpreter | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python` | Realpath equality check against `PROTENIX_PY` and receipt `protenix_py_realpath` |
| Precision & Kernels | Pure FP32 (`allow_tf32=False`, `float32_matmul_precision="highest"`, Math SDPA only, `LAYERNORM_TYPE="torch"`, `triangle_*="torch"`, `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `NVIDIA_TF32_OVERRIDE="0"`) | Verified before model load and before every cell |
| Shared Pool Contract | `N_cycle=10` trunk + `2×S5/200` diffusion (`S=10`) + `ConfidenceHead` (`need_atom_confidence=True`, `Hpolish=OFF`, `use_template=False`, `use_rna_msa=False`, `use_msa=True`) | Checked in worker config builder and parent deep verification |
| Kernel Network Isolation | `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER)` blocking `SYS_socket` for `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_VSOCK` and non-x86_64 compat arch (`EACCES`) | Installed in controller `preexec_fn` (zero `socket` import, zero proxy mutation); probed inside child via `ctypes` `libc.socket` and `/proc/self/status`; verified by parent controller |
| Parent Ledger & Claim | `--ledger-dir` (`0700 0:0` unreachable by `nobody`) holding atomic `O_CREAT/O_EXCL` `claim_<run_id>.json` and `terminal_<run_id>.json` | Repeat or concurrent `run_id` immediately fails closed with `ERR_RUN_ID_ALREADY_CLAIMED` before workspace creation or child spawn |
| V2 Authorization Receipt | Schema `phase7_stage1a_h800_sentinel_gpu_authorization_v2` with `authorization_status == "AUTHORIZED_GPU_LIVE_SENTINEL_V2_ONLY"` | Cryptographically binds `run_id`, 40-hex `approved_git_commit`, `authorized_by`, `synthetic_only_confirmed`, `zero_real_pdb_access_confirmed`, `worker_sha256`, `controller_sha256`, `spec_sha256`, `protenix_v2_ckpt_sha256`, `components_cif_sha256`, `protenix_py_realpath`, all 5 `expected_5cell_feature_sha256s`, `expected_gpu_uuid`, `fixed_lock_path`, `output_dir`, `ledger_dir`, `worker_uid == 65534`, `worker_gid == 65534`, byte limits, and `timeout_s` |

---

## 5. V2 Deliverables & Offline CPU Gate 0 Protocol

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V2.md` | Engineering specification for V2 (this document) |
| `phase7_h800_synthetic_sentinel_worker_v2.py` | Self-contained V2 sentinel worker (`--mode cpu-dryrun`, fail-closed `--mode gpu-live`, unified injectable `execute_gpu_sentinel_loop`) |
| `run_phase7_h800_sentinel_controller_v2.py` | Trusted outer controller (parent-exclusive `0700` ledger, atomic one-shot `run_id` claim, `nobody` drop, kernel `seccomp-bpf` network isolation, timeout pgid `SIGKILL`, deep report verification) |
| `test_phase7_h800_sentinel_gate0_v2.py` | Pure-CPU Gate 0 V2 verification suite (`-I -B`, `-O -I -B`, and `nobody -I -B`) |

All Gate 0 V2 tests execute strictly with `CUDA_VISIBLE_DEVICES=""` across all 3 modes:
1. `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v2.py`
2. `PROTENIX_PY -O -I -B test_phase7_h800_sentinel_gate0_v2.py`
3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_h800_sentinel_gate0_v2.py`
