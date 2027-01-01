# Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Specification (V1)

- **Document ID**: `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V1`
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/stage1b_metadata_audit/`
- **Governing Directives**: `Codex #1 §461.3` (trusted controller single-shot claim ledger & deep verification) and `Codex #1 §461.4` (Stage-1B-1 offline pure-CPU metadata-only cross-track registry audit contract).
- **Upstream Dependency**: Frozen `dualtrack_registry_v3.py` (`/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/dualtrack_registry_v3.py`, SHA-256 `577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b`), imported and invoked directly after SHA-256 verification. V3 partitioning logic is NEVER duplicated or reimplemented.

---

## 1. Hard Execution & Anti-Leakage Boundaries

1. **Zero Real Data During Build & Gate 0**: Build and Gate 0 verification execute exclusively on 100% anonymous synthetic metadata fixtures (`SYN_*`). Zero real PDB/mmCIF files, zero real metadata JSONs (`card8_gate0a_v1_9_live_nobody.json`, `card8_gate0a_historical80_manifest_v1_0.json`, `Dev30`, `FIREWALL_V4_ULTRASTRICT_LE512`, `H80`, `RNA3D_0513`), and zero sealed benchmark assets are accessed.
2. **Zero Coordinates, Maps, or Labels**: Stage-1B-1 ingests strictly non-sealed sequence/date/token/provenance metadata tables. Atomic coordinates, cryo-EM maps/half-maps, and ground-truth or predicted accuracy labels are strictly forbidden at file-extension, path-segment, schema-field, and recursive-JSON levels.
3. **Zero Network & Zero GPU**: Mandatory `CUDA_VISIBLE_DEVICES=""` in both `--mode synthetic-gate0` and `--mode live-offline`. Zero banned imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`, `torch`, `protenix`, `phase1b_ranking`, `ash_proj`, `phase3_rnp_wetlab`). Proxy environment variables remain untouched.
4. **Zero `ast.Assert`**: Every `.py` file uses explicit `if ...: raise RuntimeError/ValueError(...)` so behavior under `-I -B` and `-O -I -B` is 100% identical.
5. **Zero Upstream Mutations**: Strictly read-only on frozen Stage-0 V1/V2/V3/Addendum files (`0444 0:0`), `phase7_stage1_h800_sentinel/`, and `github_sync_rna_pro/`.

---

## 2. Frozen Non-Sealed Metadata Whitelist & Anti-Leakage Firewall

All metadata inputs must be enumerated in a single frozen JSON whitelist manifest (`schema = "phase7_stage1b1_input_whitelist_manifest_v1"`).

### 2.1 Required Whitelist Entry Schema

| Field | Type | Validation Contract |
| :--- | :--- | :--- |
| `source_id` | `str` | Non-empty clean identifier, globally unique across the manifest |
| `path` | `str` | Absolute regular non-symlink path; must match exact on-disk file and contain zero forbidden segments or extensions |
| `source_date_iso` | `str` | Strict ISO-8601 `YYYY-MM-DD` provenance date validated via calendar round-trip |
| `sha256` | `str` | 64-character lowercase hex SHA-256 matching streaming digest of the file |
| `bytes` | `int` | Exact positive byte count matching `os.lstat(path).st_size` |
| `role` | `str` | One of `H80_PANEL_MANIFEST`, `CANDIDATE_METADATA_TABLE`, `PREEXISTING_RFAM_TABLE`, `PREEXISTING_PROTEIN_CLUSTER_TABLE`, `CARD5_CARD6_AUDIT_TABLE`, `PROTECTED_DEDUP_MANIFEST`, `EXPLICIT_CONFLICT_EDGES_TABLE`, `SEQUENCE_METADATA_JSON` |
| `allowed_fields` | `list[str]` | Non-empty explicit allowlist of top-level record keys permitted in this file; must contain zero forbidden keys |

### 2.2 Explicit Anti-Leakage Prohibitions

| Firewall Layer | Explicitly Forbidden Items | Enforcement Action |
| :--- | :--- | :--- |
| File Type / Symlink | Missing files, directories, FIFOs, sockets, device nodes, and any symlink (`S_ISLNK` or symlink path escape) | Immediate fail-closed `ValueError` / `RuntimeError` |
| Forbidden Extensions | `.cif`, `.mmcif`, `.pdb`, `.bcif`, `.mrc`, `.map`, `.pt`, `.pth`, `.ckpt`, `.h5`, `.npz` (case-insensitive, including compressed `.gz`, `.bz2`, `.xz`, `.zst` variants) | Immediate fail-closed rejection prior to opening file |
| Forbidden Path Segments | `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1` (including `Rfam_15.1`, `Rfam15.1`, `Rfam_15_1`), `stage1a_cache` (including `stage1a_cache/bundles`) | Checked case-insensitively on both raw path and `realpath` |
| Forbidden JSON Keys | `coords`, `atom_coords`, `gt_coords`, `pred_coords`, `coordinates`, `xyz`, `pr_dockq`, `dockq`, `ground_truth`, `gt_structure`, `density_map`, `halfmap`, `half_map`, `em_map`, `label_dict`, `labels`, `rmsd`, `lddt`, `tm_score`, `interface_rmsd` | Checked recursively across all nested mappings and lists in every loaded JSON file, plus strict `allowed_fields` enforcement |

---

## 3. Pinned Local Tools, Databases, Indexes, & Resource Limits

All local binaries, reference databases, pressed Infernal indexes, and the frozen V3 registry are verified on disk (regular non-symlink status, exact byte size, and exact SHA-256) prior to execution in `--mode live-offline`. Synthetic tool stubs are permitted strictly in `--mode synthetic-gate0` and unconditionally forbidden in `--mode live-offline`.

### 3.1 Pinned Asset Digest Table

| Asset Key | Pinned Path | Exact Bytes | Exact SHA-256 |
| :--- | :--- | ---: | :--- |
| `cmscan_bin` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/builds/infernal-1.1.3-native/bin/cmscan` | `2557008` | `e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23` |
| `rfam_cm_14_9` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm` | `322801240` | `d924c56a9a1e60c02cd7146eb4bf47f43a7c72e93d6f4023347176a71cc2a4b2` |
| `Rfam.cm.i1f` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1f` | `39487695` | `7687aebd91a76e4dde848015fa2c06e5f67b43a91de29d71382b2a289ead5eb4` |
| `Rfam.cm.i1i` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1i` | `386374` | `1b3eafbc5ff03b7f13d4d2bcaf39dcbfda9db033b07cff29be08837857e9d72f` |
| `Rfam.cm.i1m` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1m` | `227184664` | `6d063bae394c460f162d43601a4cceae6e7487da1e38f6b4d0cdf0cf48c4a917` |
| `Rfam.cm.i1p` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1p` | `79567234` | `fa4e16b767e532066306b0f7889e602fe57d5555923e149802dbbb784e48213a` |
| `mmseqs_bin` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/openfold3/bin/mmseqs` | `206201408` | `d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773` |
| `nodes_dmp` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate1_ncbi_taxonomy_ref/nodes.dmp` | `268716389` | `8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96` |
| `dualtrack_registry_v3` | `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/dualtrack_registry_v3.py` | `145543` | `577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b` |

### 3.2 Resource Limits & Tool Failure Receipts

| Parameter | Default Locked Value | Operational Contract |
| :--- | ---: | :--- |
| `max_cmscan_wall_s` | `1800` | Hard subprocess timeout for `cmscan --tblout` (`E <= 1e-5`); breach kills process group (`SIGKILL`) and emits explicit `TIMEOUT` failure receipt |
| `max_mmseqs_wall_s` | `900` | Hard subprocess timeout for `mmseqs easy-cluster`; breach kills process group (`SIGKILL`) and emits explicit `TIMEOUT` failure receipt |
| `max_total_wall_s` | `3600` | End-to-end budget bound to receipt `max_wall_s` |
| `threads` | `4` | Bounded CPU thread count (`1 <= threads <= 32`) passed to `--cpu` / `--threads` |
| `max_mem_mib` | `16384` | Recorded memory ceiling budget (`>= 256 MiB`) with explicit OOM/signal failure receipt tracking |
| `cmscan_evalue_threshold` | `1e-5` | Locked `Rfam 14.9` screening E-value cutoff (`E <= 1e-5`) |
| `min_screenable_rna_nt` | `15` | RNA chains shorter than `15 nt` are explicitly classified as `UNSCREENED_SHORT_RNA` (never `SCREENED_NO_HIT`) |

Every tool invocation writes an explicit operational receipt (`tool`, `status`, `completed`, `returncode`, `timed_out`, `wall_s`, `error_code`, `query_count`, `parsed_hit_rows`, `stderr_tail`). A timeout, non-zero exit code, missing output file, or parse contradiction NEVER falls back to `SCREENED_NO_HIT`; every affected chain is assigned `TOOL_EXECUTION_FAILED` or `CONTRADICTION`.

---

## 4. Fixed `H80` Item-by-Item Identity Reconciliation Contract

`H80` reconciliation operates over the fixed 80-item canonical `H80` panel (`require_exact_80 = True` in production) and reports two strictly separated denominators:

1. **`H80` Protein (`X_prot / 80`)**: An `H80` entry counts toward `X_prot` if and only if it has zero duplicate/collision issues, has at least one required protein chain mapped to a unique canonical ID, and every required protein chain has completed `mmseqs2` / verified protein screening (`SCREENED_CLUSTERED`) with zero contradictions or failures.
2. **`H80` RNA-Rfam (`X_rna / 80`)**: An `H80` entry counts toward `X_rna` if and only if:
   - it has zero duplicate/collision issues,
   - ALL required RNA chains (`>= 1`) map to unique canonical identities, AND
   - EVERY required RNA chain has a complete, auditable screening record: either `SCREENED_HIT` (non-empty verified `Rfam 14.9` families with `cmscan_completed = True`) OR `SCREENED_NO_HIT` (empty family set strictly from a completed `cmscan` `rc = 0` execution with zero parse contradictions).
3. **Zero Cross-Modality Substitution**: `H80` Protein `80/80 COMPLETE` NEVER substitutes for or upgrades `H80` RNA-Rfam coverage (e.g., `18/80 PARTIAL`).

### 4.1 Disjoint RNA Chain Screening Status Taxonomy

| Status | Meaning | Counts Toward `X_rna / 80`? | Can Prove `COMPLETE`? |
| :--- | :--- | :---: | :---: |
| `SCREENED_HIT` | Unique canonical RNA chain (`len >= 15 nt`), completed `cmscan` (`rc = 0`, `0` parse contradictions), non-empty verified Rfam families (`E <= 1e-5`) | Yes (if all chains in item are `SCREENED_HIT` or `SCREENED_NO_HIT`) | Yes |
| `SCREENED_NO_HIT` | Unique canonical RNA chain (`len >= 15 nt`), completed `cmscan` (`rc = 0`, `0` parse contradictions), empty Rfam family set | Yes (ONLY with `cmscan_completed = True`) | Yes (NEVER from bare unverified no-hit) |
| `UNSCREENED_SHORT_RNA` | RNA chain length `< 15 nt` or explicitly unscreenable short oligo | No | No |
| `UNASSIGNABLE` | Canonical RNA identity missing, ambiguous, or lacks auditable screening provenance | No | No |
| `MISSING_SEQUENCE` | Required RNA chain has missing, null, or empty sequence | No | No |
| `DUPLICATE_OR_COLLISION` | Duplicate canonical entry/chain ID or conflicting sequence payload | No | No |
| `TOOL_EXECUTION_FAILED` | `cmscan` timed out, exited non-zero, or failed to emit valid `--tblout` | No | No |
| `CONTRADICTION` | Logical or parse contradiction (e.g., `SCREENED_HIT` with empty families, `SCREENED_NO_HIT` with non-empty families, bare no-hit with `cmscan_completed = False`, or malformed `--tblout`) | No | No (forces `AUDIT_FAIL_CONTRADICTION`) |

---

## 5. Global V3 Five-Channel Conflict Graph & Conservation Accounting

1. **Graph First, Windows & Cap Second**: Stage-1B-1 builds all five undirected conflict channels across ALL candidate entries simultaneously BEFORE date windowing or token-cap enrollment:
   - `PROTEIN_HOMOLOGY` (from local `mmseqs2` clustering + explicit edges)
   - `RNA_HOMOLOGY` (from local `cmscan` against `Rfam 14.9` `E <= 1e-5` + explicit edges)
   - `COMPLEX_BRIDGE` (shared complex/assembly group IDs + explicit edges)
   - `SOURCE_BRIDGE` (shared source/deposition provenance group IDs + explicit edges)
   - `PROTECTED_BRIDGE` (protected/sealed linkage bridges + explicit edges)
2. **Direct Frozen V3 Invocation**: Audited `RegistryRecord` objects, `ConflictEdge` objects, and `RegistryConfig` (embedding reconciled `H80` RNA-Rfam `X_rna / N_h80` and `H80` Protein `X_prot / N_h80`) are passed directly into frozen `dualtrack_registry_v3.build_dualtrack_registry(...)`.
3. **Exact 5-Partition Conservation Accounting**: Every audit report emits conservation tables across all five mutually exclusive partitions (`A_DEV`, `B_DEV`, `B_TEST`, `A_TEST`, `QUARANTINED`) at three distinct granularities:
   - **Entry Level**: `sum(partition_entries) == N_entries`
   - **Component Level**: `sum(partition_components) == N_components`
   - **Enrolled Representative Level (`token_cap = 1024`)**: `enrolled_components + over_cap_components + quarantined_components == N_components`
4. **Quarantine & Coverage Transition Accounting**: Emits V3 `quarantine_reason_breakdown` and explicit `before_local_cmscan` vs. `after_local_cmscan` coverage transitions for both `H80` and candidates.
5. **Track B `STOP_AT_ADAPTER` & Track A Disclosure**:
   - Whenever `H80` RNA-Rfam coverage is `< 80/80` (or `G_dev_enrolled == 0` or `G_test_enrolled == 0`), V3 enforces `B_DEV = 0`, `B_TEST = 0`, and `pretest_adapter_status = "STOP_AT_ADAPTER"`, with `track_a_borrowing_permitted = False`, `matrix_relaxation_permitted = False`, and zero component transfer to Track A.
   - Whenever `H80` RNA-Rfam or candidate coverage remains unresolved, Track A `A_TEST` disclosure strictly enforces `confirmatory_rna_independence_claim_permitted = False`.
6. **Machine-Readable `stage1b2_gap_manifest`**: Emits factual unresolved ID lists only (`missing_h80_rna_ids`, `unscreened_short_h80_rna_ids`, `unassignable_h80_rna_ids`, `duplicate_or_collision_h80_rna_ids`, `failed_h80_rna_ids`, `contradiction_h80_rna_ids`, `all_unresolved_h80_rna_ids`, plus `h80_protein_gaps` and per-window candidate gaps) with `selection_policy = "FACTUAL_MISSINGNESS_ONLY_ZERO_OUTCOME_BACKSELECTION"` and zero outcome or score fields.

---

## 6. Trusted Controller, Privilege Separation, & Deep Verification (`Codex #1 §461.3`)

| Control Mechanism | Normative Contract |
| :--- | :--- |
| Parent-Owned Claim Ledger | `--ledger-dir` owned strictly by parent (`0700 0:0` when root). Controller creates `claim_<run_id>.json` via atomic `O_CREAT` + `O_EXCL` (`0600`) BEFORE creating `--output-dir` or spawning any child. Repeat or concurrent identical `run_id` fails immediately with `ERR_RUN_ID_ALREADY_CLAIMED` and zero child spawn |
| Fresh Output Directory | `--output-dir` MUST NOT pre-exist (`os.mkdir` without `exist_ok`). Controller creates it freshly and assigns `nobody:nobody (65534:65534)` ownership when root; existing directories are never mutated |
| Unprivileged Child Isolation | Child runs as `nobody (65534:65534, groups=[])` under pinned `protenix` Python `-I -B` (plus `-O` when optimized), `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `close_fds=True`, `start_new_session=True` |
| Kernel `EACCES` Probe | Worker probes `gate0b_official_private_vault_v7` via `os.listdir` as `nobody` and confirms genuine `PermissionError (errno.EACCES)` (`eacces_confirmed == True`) |
| Live-Offline Authorization Gate | `--mode live-offline` is strictly fail-closed without a valid `--authorization-receipt` (`schema = "phase7_stage1b1_metadata_audit_authorization_v1"`, `authorization_status = "AUTHORIZED_STAGE1B1_OFFLINE_METADATA_ONLY"`, `zero_coordinates_confirmed = True`, `zero_network_confirmed = True`, `zero_gpu_confirmed = True`, binding `run_id`, `worker_sha256`, `controller_sha256`, `spec_sha256`, `registry_v3_sha256`, `whitelist_manifest_sha256`, `tools_manifest_sha256`, `output_dir`, `ledger_dir`, `max_wall_s`) |
| Deep Parent Verification | Parent NEVER trusts `rc = 0` alone. Independently parses `worker_report.json`, recomputes `deterministic_payload_sha256`, checks all 5-partition entry/component/enrolled conservation sums, checks `H80` protein & RNA-Rfam denominator sums, verifies V3 SHA-256 binding, checks `STOP_AT_ADAPTER` consistency under incomplete `H80` coverage, checks `eacces_confirmed == True`, and rejects any contradiction or tool failure |
| Timeout & Non-Retry | Hard timeout kills entire child process group (`SIGKILL`), records terminal `TIMEOUT_KILLED` ledger (`zero_auto_retry = True`), and exits non-zero (`124`) |

---

## 7. Deliverables & Gate 0 Offline Verification Matrix

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V1.md` | Engineering specification (this document) |
| `phase7_stage1b1_metadata_audit_worker_v1.py` | Offline pure-CPU metadata audit worker importing frozen `dualtrack_registry_v3.py` |
| `run_phase7_stage1b1_metadata_audit_controller_v1.py` | Pure-stdlib trusted controller with atomic claim ledger, `nobody` drop, timeout kill, and deep verification |
| `test_phase7_stage1b1_metadata_audit_gate0_v1.py` | Pure-CPU anonymous Gate 0 test suite (`SYN_*` fixtures only) |

All Gate 0 checks run strictly under `CUDA_VISIBLE_DEVICES=""` across three execution modes:
1. `PROTENIX_PY -I -B test_phase7_stage1b1_metadata_audit_gate0_v1.py`
2. `PROTENIX_PY -O -I -B test_phase7_stage1b1_metadata_audit_gate0_v1.py`
3. `nobody (65534:65534, groups=[])` executing `PROTENIX_PY -I -B test_phase7_stage1b1_metadata_audit_gate0_v1.py`

Bit-exact `deterministic_payload_sha256` invariance is verified across isolated cold starts and across all three modes.
