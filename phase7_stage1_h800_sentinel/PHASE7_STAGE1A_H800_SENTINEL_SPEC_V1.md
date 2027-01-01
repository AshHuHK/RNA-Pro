# Phase 7 Stage-1A Non-Test Synthetic `1× H800` `60 GiB` VRAM & Wall-Clock Sentinel Specification (V1)

- **Document ID**: `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V1`
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_stage1_h800_sentinel/`
- **Purpose**: Measure the exact `1× H800` peak VRAM footprint, safe token/MSA operating envelope, and steady-state per-target wall-clock runtime of unmodified `Raw protenix-v2.pt` under the locked dual-track Phase 7 inference contract (`C10 + 2×S5/200 + ConfidenceHead`) strictly on 100% synthetic RNP sequences prior to authorizing any Stage-1B or Stage-2 GPU workload.
- **Stage-1A Hard Boundaries**:
  1. **Zero GPU Execution During Build & Gate 0**: All Gate 0 build and verification tests execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`). Live GPU execution (`--mode gpu-live`) is fail-closed and strictly unauthorized until `Codex #1` reviews and signs off the frozen package with a cryptographic authorization receipt.
  2. **Zero Real Data, Zero Sealed Vaults, Zero Network**: Operates strictly on 5 deterministic synthetic RNP sequences (`SYN_*`). Never accesses `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`, `Dev30`, `H80`, `RNA3D_0513`, or any real PDB/mmCIF/metadata files. Contains zero network imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`).
  3. **Zero Upstream Modifications**: Strictly read-only on all frozen Stage-0 V1/V2/V3 files, `Protenix/`, `phase3_rnp_wetlab/`, and `github_sync_rna_pro/`.
  4. **Zero `ast.Assert`**: Every `.py` file uses explicit `if ...: raise RuntimeError/ValueError` so behavior is 100% identical under `-O` and non-`-O`.

---

## 1. Five-Cell Synthetic Stress Matrix (`Codex #1 §451.4`)

All 5 synthetic RNP cells consist of one deterministic synthetic protein chain (`20` standard amino acids `ACDEFGHIKLMNPQRSTVWY`) and one deterministic synthetic RNA chain (`4` standard nucleotides `ACGU`) generated via SHA-256 counter-mode keyed exclusively by `(cell_id, chain_type, length)` with zero dependence on `PYTHONHASHSEED` or external data.

| Cell ID | Total Tokens | Protein (aa) | RNA (nt) | Verified Heavy Atoms | Synthetic A3M Rows | Featurized `n_msa_rows` | Locked `chunk_size` | Stress Objective |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `SYN_512_STD` | `512` | `384` | `128` | `5931` | `16` | `17` | `None` | Mid-size RNP baseline below 700-token chunking threshold |
| `SYN_700_LO` | `700` | `520` | `180` | `8061` | `16` | `17` | `None` | Lower side of 700/701 chunking boundary (max unchunked attention) |
| `SYN_701_HI` | `701` | `521` | `180` | `8167` | `16` | `17` | `128` | Upper side of 700/701 chunking boundary (`chunk_size=128` engages) |
| `SYN_896_ATOMHEAVY` | `896` | `448` | `448` | `13222` | `16` | `17` | `128` | High heavy-atom density RNA-rich RNP (`14.76` atoms/token, `> 13,000` heavy atoms) |
| `SYN_1024_DEEPMSA` | `1024` | `768` | `256` | `11754` | `512` | `513` | `128` | Cap-boundary token count combined with deep 512-row protein MSA |

### Synthetic A3M Uniqueness & Protenix MSA Assembly Invariant
- For each cell with configured `msa_a3m_rows` (`16` or `512`), row `0` is `>query_{cell_id}` matching the exact protein chain sequence, and rows `k = 1 .. msa_a3m_rows - 1` apply a bijective base-19 encoding of `k - 1` across positions `0, 1, 2` (`19^3 = 6,859 >= 512`) plus deterministic ~10% substitutions and ~3% single-site `-` gaps on positions `>= 10`.
- Every row is mathematically guaranteed unique, non-all-gap, and exact length `n_protein_aa`, surviving `RawMsa._deduplicate_sequences` with zero row loss (`prot_unpaired_num_alignments == msa_a3m_rows`).
- Unmodified Protenix `FeatureAssemblyLine.assemble` prepends `1` paired query row (`prot_paired_num_alignments == 1`) before the unpaired block, producing `feat["msa"].shape[0] == msa_a3m_rows + 1` (`17` for standard cells and `513` for `SYN_1024_DEEPMSA`), while `use_rna_msa = False` locks `rna_unpaired_num_alignments == 1`.

---

## 2. Locked Dual-Track Inference Configuration (Track A `Card #9` & Track B `B1` Parity)

| Parameter | Locked Value | Verification Mechanism |
| :--- | :--- | :--- |
| Base Checkpoint | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix/checkpoint/protenix-v2.pt` | Streaming SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599` |
| CCD Root (`PROTENIX_ROOT_DIR`) | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root` | `common/components.cif` SHA-256 `7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0` |
| Pinned Interpreter | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python` | Realpath equality check in controller under `-I -B` |
| Numerical Precision | Pure FP32 (`dtype = "fp32"`, `allow_tf32 = False`, `float32_matmul_precision = "highest"`) | Verified before model load and before every cell |
| Attention & LayerNorm Kernels | Math SDPA only (`flash=False, mem_efficient=False, cudnn=False, math=True`), `LAYERNORM_TYPE="torch"`, `triangle_* = "torch"` | Explicit runtime verification (`verify_fp32_deterministic_state`) |
| Determinism Environment | `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `NVIDIA_TF32_OVERRIDE="0"`, `torch.use_deterministic_algorithms(True)` | Verified fail-closed prior to GPU execution |
| Shared Trunk (`C10`) | `N_cycle = 10` executed ONCE per target; `chunk_size = 128 if n_tokens > 700 else None` | Explicit `get_pairformer_output` with `inplace_safe=False` |
| Diffusion Pool (`2×S5/200`) | `2` batches × `S = 5` samples × `N_step = 200` steps (`S = 10` total decoys) | `sample_diffusion` with shared `pair_z`, `p_lm`, `c_l` cache |
| Confidence Scoring | `ConfidenceHead` + `compute_full_data_and_summary(..., return_full_data=True)` across `2×S5` (`S=10`), `chunk_size = 128 if n_tokens > 700 else None` | Matches `need_atom_confidence = True` and `Hpolish = OFF` |
| Feature Toggles | `use_template = False`, `use_rna_msa = False`, `use_msa = True`, `msa_pair_as_unpair = True`, `guidance.enable = False` | Verified inside `build_locked_protenix_v2_config()` |

### Process Startup Separation
- Because unmodified Protenix parses the 408 MiB `components.cif` file once per Python process (`@functools.lru_cache` in `biotite_load_ccd_cif`), the worker explicitly pre-warms the CCD cache before Cell 1 and records `ccd_cold_load_s` (and `model_load_s` in `gpu-live`) separately in `operational_metadata`. Per-cell `featurize_s` and per-target wall-clock projections therefore reflect clean steady-state amortized runtime without Cell-1 startup distortion.

---

## 3. Resource, Coexistence, & Fail-Closed Security Guards

| Guard Component | Exact Contract | Failure / Breach Handling |
| :--- | :--- | :--- |
| Global Exclusive GPU Lock | `/tmp/phase7_dualtrack_h800_gpu_exclusive.lock` acquired via `fcntl.flock(LOCK_EX and LOCK_NB)` | Immediate fail-closed `GpuLockBusyError` (`GPU_LOCK_BUSY`) on contention; never unlinks active flock path |
| External `gpu_occupier.py` Coexistence | Records initial compute PIDs and GPU MiB via `nvidia-smi` before Cell 1 and re-audits after every cell (including after OOM/breach) | Strictly read-only observation (never sends any signal or kill); flags `non_interference_ok = False` if any initial `gpu_occupier` PID disappears |
| Hard Incremental VRAM Ceiling | `peak_reserved_gib <= 60.0` AND `free_gib >= 8.0` checked via `torch.cuda.memory_reserved()`, `max_memory_reserved()`, `mem_get_info()`, and `nvidia-smi` after trunk, cache, diff batches 1/2, and confidence | Marks exact cell `STATUS = CEILING_BREACHED_OR_OOM` with `breach_stage` and peak stats, frees GPU tensors (`gc.collect()` + `empty_cache()`), re-audits `gpu_occupier.py`, and records safe operating envelope without crashing |
| Privilege Separation | Controller drops from `root (0:0)` to unprivileged `nobody (65534:65534, extra_groups=[])` under `-I -B`, `close_fds=True`, `HF_HUB_OFFLINE=1` | `gpu-live` fails closed unless running strictly as `nobody (65534:65534, groups=[])`; proxy env vars remain untouched |
| Kernel `EACCES` Self-Probe | Probes `gate0b_official_private_vault_v7` as `nobody` via `os.listdir` expecting `PermissionError (errno.EACCES)` | `gpu-live` fails closed if `eacces_confirmed` is not `True`; root caller never lists the vault path |
| Authorization Receipt Gate | `--mode gpu-live` requires `--authorization-receipt <json>` with schema `phase7_stage1a_h800_sentinel_gpu_authorization_v1` | Fail-closed unless `authorization_status == "AUTHORIZED_GPU_LIVE_SENTINEL_ONLY"`, `synthetic_only_confirmed == True`, `zero_real_pdb_access_confirmed == True`, VRAM bounds are within `<= 60.0` / `>= 8.0`, and `worker_sha256`, `controller_sha256`, and `spec_sha256` all match live files |

---

## 4. Canonical Output Schema & Deliverables

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V1.md` | Engineering specification (this document) |
| `phase7_h800_synthetic_sentinel_worker_v1.py` | Self-contained synthetic sentinel worker (`--mode cpu-dryrun` and fail-closed `--mode gpu-live`) |
| `run_phase7_h800_sentinel_controller_v1.py` | Trusted outer controller (worker SHA pinning, `nobody` privilege drop, single-shot non-overwrite ledger) |
| `test_phase7_h800_sentinel_gate0_v1.py` | Pure-CPU Gate 0 verification suite (`-I -B`, `-O -I -B`, and `nobody -I -B`) |

### Deterministic vs. Operational Output Separation
- Every worker JSON report contains exactly three top-level keys:
  1. `deterministic_payload`: Mode, synthetic matrix specification, locked config snapshot, pinned asset contracts, guard self-checks, and per-cell deterministic featurization summaries (`n_tokens`, `n_atoms`, `a3m_unique_rows`, `prot_unpaired_num_alignments`, `n_msa_rows`, `chunk_size`, `unified_feature_sha256`, `all_features_finite`). Contains zero timestamps, PIDs, hostnames, temp paths, or timings.
  2. `deterministic_payload_sha256`: SHA-256 of compact canonical JSON bytes of `deterministic_payload` (bit-exact identical across isolated cold starts).
  3. `operational_metadata`: Runtime timestamps, UID/GID/groups, `sys_flags`, `eacces_probe`, `ccd_cold_load_s`, `model_load_s`, per-cell wall-clock & peak VRAM telemetry (`featurize_s`, `trunk_s`, `diff_batch1_s`, `diff_batch2_s`, `conf_s`, `total_s`, `allocated_gib`, `reserved_gib`, `peak_reserved_gib`, `free_gib`, `nvidia_smi_proc_mib`), `gpu_occupier_audit`, `safe_operating_envelope`, and Track A / Track B `wallclock_projections`.

---

## 5. Gate 0 Offline CPU Verification Protocol

All Gate 0 checks execute strictly with `CUDA_VISIBLE_DEVICES=""` across three modes:
1. `python -I -B test_phase7_h800_sentinel_gate0_v1.py`
2. `python -O -I -B test_phase7_h800_sentinel_gate0_v1.py`
3. `nobody (65534:65534, groups=[])` running `python -I -B test_phase7_h800_sentinel_gate0_v1.py`

Verification coverage includes real CPU Protenix featurization of all 5 synthetic cells, concurrent-process `GPU_LOCK_BUSY` flock rejection, 4-case VRAM ceiling guard & `gpu_occupier` non-interference parser tests, fail-closed `--mode gpu-live` rejection without valid receipt or `nobody` UID, real kernel `EACCES` isolation probes, static AST & Markdown table hygiene checks (`0 ast.Assert`, `0` banned network/workspace imports, `0` Markdown table column mismatches), and `2×` isolated cold-start CPU dry-runs proving bit-exact identical `deterministic_payload_sha256`.
