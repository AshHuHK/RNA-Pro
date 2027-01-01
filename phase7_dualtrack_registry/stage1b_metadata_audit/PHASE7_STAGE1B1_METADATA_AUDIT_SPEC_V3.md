# Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Specification (V3)

- **Document ID**: `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V3`
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/stage1b_metadata_audit/`
- **Governing Directives**: `Codex #1 §461.3` (trusted controller single-shot claim ledger & deep verification), `Codex #1 §461.4` (Stage-1B-1 offline pure-CPU metadata-only cross-track registry audit contract), `Codex #1 §463.3 #1–#3` (V2 fail-closed closures against `Amore.py` bypass vectors, authorize-before-touch ordering, descendant process-tree termination, unified resource accounting, and kernel `seccomp-bpf` network isolation), and `Codex #1 §465.3 #1–#2` (V3 global identity & `query_key` uniqueness across H80 + candidates + cross-domain + cross-modality + alias consistency distinguishing identical content vs identical identity, zero-TOCTOU pre-member-access 3-manifest raw-byte verification parsed strictly from verified bytes with mandatory external frozen `--approval-manifest`, and exact per-scenario quarantined component counts).
- **Upstream Dependency**: Frozen `dualtrack_registry_v3.py` (`/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/dualtrack_registry_v3.py`, `145543` bytes, SHA-256 `577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b`), verified by SHA-256 prior to direct import and invocation. Frozen Stage-0 V3 logic is NEVER modified, duplicated, or bypassed.

---

## 1. Hard Execution, Anti-Leakage, & Immutability Boundaries

1. **Zero Real Data During Build & Gate 0**: Build and Gate 0 verification execute exclusively on 100% anonymous synthetic metadata fixtures (`SYN_*`). Zero real PDB/mmCIF files, zero real metadata JSONs, and zero sealed benchmark vaults are accessed.
2. **Zero Coordinates, Maps, or Labels**: Stage-1B-1 ingests strictly non-sealed sequence, date, token, provenance, and tool-receipt metadata tables. Atomic coordinates, cryo-EM maps/half-maps, and ground-truth or predicted accuracy labels are forbidden across file-type, extension, path-segment, schema-field, and recursive-JSON firewall layers.
3. **Zero Network & Zero GPU**: Mandatory `CUDA_VISIBLE_DEVICES=""` in both `--mode synthetic-gate0` and `--mode live-offline`. Zero banned imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`, `torch`, `protenix`, `phase1b_ranking`, `ash_proj`, `phase3_rnp_wetlab`) and zero cross-version `_v1`/`_v2` imports. Kernel-enforced Linux x86_64 `PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` blocks `AF_INET`, `AF_INET6`, `AF_PACKET`, and `AF_VSOCK` with `EACCES (13)` while preserving `AF_UNIX` and leaving proxy environment variables untouched.
4. **Zero `ast.Assert`**: Every V3 `.py` file enforces invariants via explicit `if ...: raise RuntimeError/ValueError(...)`, guaranteeing bit-exact identical behavior under `-I -B`, `-O -I -B`, and `nobody -I -B`.
5. **Zero Upstream or V1/V2 Mutations**: Strictly read-only on all 8 frozen V1/V2 files (`0444 0:0`), all frozen Stage-0 V1/V2/V3/Addendum files (`dualtrack_registry_v3.py`), `phase7_stage1_h800_sentinel/`, and `github_sync_rna_pro/`.

---

## 2. V3 Closure #1: Global Identity & Query-Key Uniqueness Audit (`Codex #1 §465.3 #1`)

To close the `Akeys.py` duplicate-`query_key` bypass (where two distinct candidate chains with identical `seq_sha256` shared the same `query_key`, collapsing 28 candidate chains to 27 unique RNA `query_key`s while silently passing), Stage-1B-1 V3 executes **`audit_global_identity_and_query_key_uniqueness(...)`** across ALL `H80` entries AND ALL candidate entries (covering BOTH protein chains AND RNA chains) **BEFORE entering ANY screening tool (`cmscan`/`mmseqs`) and BEFORE constructing the conflict graph or invoking frozen `dualtrack_registry_v3.py`**.

### 2.1 Identical Content vs. Identical Identity Distinction

- **100% LEGAL — Identical Sequence Content with Distinct Identities & Distinct Unique `query_key`s**: Two distinct entries carrying identical normalized sequence content (`seq_sha256` identical) on distinct canonical chains (`canonical_chain_id_A != canonical_chain_id_B`) with distinct unique query keys (`query_key_A != query_key_B`) are completely legal and explicitly audited under `same_content_distinct_identity_group_count` and `same_content_distinct_identity_chain_count`.
- **STRICT VIOLATION — Duplicate Identity, Duplicate `query_key`, Cross-Domain Collision, Cross-Modality Collision, or Contradictory Alias**: Reusing ANY `canonical_chain_id`, `query_key`, `entry_id`, or `h80_id` — EVEN WHEN `seq_sha256` is identical — or declaring contradictory `chain_key != query_key` fails closed BEFORE screening tools execute.

### 2.2 Six Mandatory Global Uniqueness Invariants

| Invariant ID | Global Scope | Normative Rule | Collision Kind(s) Emitted on Violation |
| :---: | :--- | :--- | :--- |
| `U1` | All `H80` + Candidate protein & RNA chains | Every normalized `canonical_chain_id` (`.strip()`) is globally unique across intra-entry, intra-domain, cross-domain (`H80`-vs-`candidate`), and cross-modality (`protein`-vs-`rna`) | `INTRA_ENTRY_CANONICAL_CHAIN_ID_COLLISION`, `INTRA_DOMAIN_CANONICAL_CHAIN_ID_COLLISION`, `CROSS_DOMAIN_H80_VS_CANDIDATE_CANONICAL_CHAIN_ID_COLLISION`, `CROSS_MODALITY_PROTEIN_VS_RNA_CANONICAL_CHAIN_ID_COLLISION` |
| `U2` | All `H80` + Candidate protein & RNA chains | Every normalized `query_key` (`.strip()`) is globally unique across ALL `H80` and candidate entries EVEN WHEN `seq_sha256` is identical (closes `Akeys.py`) | `INTRA_ENTRY_QUERY_KEY_COLLISION`, `INTRA_DOMAIN_QUERY_KEY_COLLISION_SAME_CONTENT`, `INTRA_DOMAIN_QUERY_KEY_COLLISION_DIFF_CONTENT`, `CROSS_DOMAIN_H80_VS_CANDIDATE_QUERY_KEY_COLLISION`, `CROSS_MODALITY_PROTEIN_VS_RNA_QUERY_KEY_COLLISION` |
| `U3` | All `H80` items & Candidate entries | Every `h80_id` is unique within `H80`, every `entry_id` is unique within candidates, and zero `h80_id == entry_id` collision occurs across domains | `DUPLICATE_H80_ID`, `DUPLICATE_CANDIDATE_ENTRY_ID`, `CROSS_DOMAIN_ENTRY_ID_VS_H80_ID_COLLISION` |
| `U4` | Every chain record (H80 & Candidate) | Whenever optional alias `chain_key` is present alongside `query_key`, `chain_key.strip()` MUST equal `query_key.strip()` (rejects contradictory or blank alias mismatch) | `ALIAS_MISMATCH_CHAIN_KEY_NE_QUERY_KEY` |
| `U5` | Protein vs. RNA namespaces globally | Zero overlap between protein `query_key`s and RNA `query_key`s, and zero overlap between protein `canonical_chain_id`s and RNA `canonical_chain_id`s | `CROSS_MODALITY_PROTEIN_VS_RNA_QUERY_KEY_COLLISION`, `CROSS_MODALITY_PROTEIN_VS_RNA_CANONICAL_CHAIN_ID_COLLISION` |
| `U6` | Screening query table construction (`mmseqs` / `cmscan`) | Screening table builder NEVER silently merges or overwrites duplicate `query_key`s even when sequence content matches; pre-tool violations halt screening subprocesses (`executed_subprocess = False`) | `ERR_IDENTITY_OR_QUERY_KEY_COLLISION` (pre-tool halt) |

### 2.3 Fail-Closed Propagation on Any Violation of `U1`–`U6`

On ANY violation of invariants `U1`–`U6`:
1. Screening subprocesses (`mmseqs`, `cmscan`) are halted BEFORE execution (`executed_subprocess = False`, `status = "SKIPPED_PRE_TOOL_IDENTITY_COLLISION"`).
2. Exact offending `h80_ids`, `entry_ids`, `canonical_chain_ids`, `query_keys`, `alias_mismatches`, and `collision_kinds` are recorded in `global_identity_uniqueness_audit`, `candidate_graph_completeness_audit` (`graph_complete = False`), and `stage1b2_gap_manifest`.
3. Stage-1B-1 propagates `conflict_graph_edge_audit = UNAUDITED` (or `MISSING_EDGE` if required chains or bridge edges are also missing) into frozen `dualtrack_registry_v3.py`, atomically quarantining ALL components (`A_DEV = 0`, `B_DEV = 0`, `B_TEST = 0`, `A_TEST = 0`, `QUARANTINED = total_components`, `b_dev_enrolled_components_count = 0`, `b_test_enrolled_components_count = 0`, `pretest_adapter_status = "STOP_AT_ADAPTER"`).
4. Top-level verdict is set to `audit_verdict = "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION"` (NEVER `AUDIT_PASS_CLEAN` and NEVER `READY_FOR_TRACK_B_ADAPTER_HANDOFF`).

---

## 3. Candidate Required-Chain, Full-Graph Completeness Gate, & Exact Per-Scenario Component Counts (`§463.3 #1` + V3 Closure #3)

Before invoking frozen `dualtrack_registry_v3.build_dualtrack_registry(...)`, Stage-1B-1 V3 enforces:
1. Every candidate entry MUST declare and audit `>= 1` required protein chain AND `>= 1` required RNA chain with globally unique `canonical_chain_id` and `query_key`, valid canonical sequences with matching `seq_sha256`, and completed verifiable receipts.
2. Every candidate entry MUST explicitly audit all 5 conflict-bridge channels (`PROTEIN_HOMOLOGY`, `RNA_HOMOLOGY`, `COMPLEX_BRIDGE`, `SOURCE_BRIDGE`, `PROTECTED_BRIDGE`) with explicit group ID lists (`complex_group_ids`, `source_group_ids`, `protected_bridge_ids`).
3. Any missing/unaudited chain or bridge channel propagates `MISSING_EDGE` or `UNAUDITED` into frozen `dualtrack_registry_v3.py` so ALL components are atomically quarantined (`STOP_AT_ADAPTER`, zero enrollment).

### 3.1 Exact Per-Scenario Component Counts (Gate 0 V3 Normative Baselines)

Removing homology edges (such as clearing candidate `protein_chains=[]` in `T3a` or halting screening tools pre-tool on identity collision in `T4a`) splits previously merged homology components and deterministically changes total component count while still quarantining 100% of components:

| Scenario | Candidate Entries | Total Components | Partition Breakdown (`A_DEV / B_DEV / B_TEST / A_TEST / QUARANTINED`) | Enrolled Track B (`B_DEV / B_TEST`) | Propagated V3 `conflict_graph_edge_audit` | Stage-1B-1 V3 Verdict |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| `partial_18_of_80` (H80 RNA 18/80 PARTIAL, Protein 80/80 COMPLETE) | `19` | `19` | `4 / 0 / 0 / 4 / 11` | `0 / 0` (`STOP_AT_ADAPTER`) | `AUDITED_COMPLETE` | `AUDIT_PASS_CLEAN` |
| `complete_80_of_80_5channels` baseline (all 5 bridge channels) | `28` | `24` | `4 / 4 / 7 / 4 / 5` | `4 / 6` (`READY_FOR_TRACK_B_ADAPTER_HANDOFF`) | `AUDITED_COMPLETE` | `AUDIT_PASS_CLEAN` |
| `T3a` (`Amore.py` candidate `protein_chains=[]` removes `PROTEIN_HOMOLOGY` merge) | `28` | `25` | `0 / 0 / 0 / 0 / 25` | `0 / 0` (`STOP_AT_ADAPTER`) | `MISSING_EDGE` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` |
| `T3b` (missing candidate `rna_chains=[]` on 1 entry) | `28` | `24` | `0 / 0 / 0 / 0 / 24` | `0 / 0` (`STOP_AT_ADAPTER`) | `MISSING_EDGE` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` |
| `T3c` (unaudited bridge channel `COMPLEX_BRIDGE=UNAUDITED`) | `28` | `24` | `0 / 0 / 0 / 0 / 24` | `0 / 0` (`STOP_AT_ADAPTER`) | `UNAUDITED` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` |
| `T4a` (`Akeys.py` duplicate RNA `query_key`, 27 unique keys across 28 candidates; screening halted pre-tool) | `28` | `26` | `0 / 0 / 0 / 0 / 26` | `0 / 0` (`STOP_AT_ADAPTER`) | `UNAUDITED` | `AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION` |
| `T4e` (positive same-content control: identical `seq_sha256` with distinct unique `canonical_chain_id` & `query_key`) | `28` | `24` | `4 / 4 / 7 / 4 / 5` | `4 / 6` (`READY_FOR_TRACK_B_ADAPTER_HANDOFF`) | `AUDITED_COMPLETE` | `AUDIT_PASS_CLEAN` |

---

## 4. Fixed-H80 Reconciliation, External Roster Equality, Verifiable Provenance, & Strict Parsing (`§463.3 #2`)

1. **External Fixed `expected_h80_roster`**: Requires `schema = "phase7_stage1b1_expected_h80_roster_v3"` mapping every canonical `h80_id` to required protein & RNA chain IDs (`len == 80` when `require_exact_80 = True`). Missing or unexpected IDs fail closed (`MISSING_REQUIRED_CHAIN` / `UNEXPECTED_ROSTER_MISMATCH`).
2. **Global Chain-ID & Query-Key Uniqueness + Alias Consistency**: Every `canonical_chain_id` and `query_key` must be globally unique across H80 AND candidates; any reuse or alias mismatch marks colliding entries `DUPLICATE_OR_COLLISION` or `CONTRADICTION` and increments `contradiction_count`.
3. **Zero Bare-Flag Acceptance**: Bare inline flags (`preexisting_cmscan_completed = True`, `preexisting_mmseqs_completed = True`) NEVER qualify without valid sequence + matching `seq_sha256`, clean `query_key`, provenance (`source_id`, `tool_version`, `db_version`), and an independent completed receipt with `output_eof_verified == True` and valid 64-hex `output_sha256`.
4. **Strict Rfam/Cluster Tokens & Tool Output Verification**: Rfam accessions normalize strictly to `^RF\d{5}$` (`^(?:RF\d{5}|SYN_RF\d{5})$` in synthetic mode); protein clusters to `^[A-Za-z0-9._:-]+$`. `parse_cmscan_tblout` rejects empty output, missing `#target name` header, missing `# [ok]` EOF trailer, and missing stdout `Query:` / `[ok]` accounting. `run_local_mmseqs_protein_clustering` requires non-empty output and 100% query coverage (`TOOL_OUTPUT_INCOMPLETE` on any missing query).

### 4.1 Disjoint `H80` Entry & Chain Status Taxonomy

| Status | Scope | Counts Toward `X / 80`? | Can Prove `COMPLETE`? |
| :--- | :--- | :---: | :---: |
| `COMPLETE_SCREENED_HIT` / `SCREENED_HIT` | Unique chain(s), valid sequence + `seq_sha256`, unique `query_key`, provenance, independent completed receipt, non-empty legal Rfam families (`E <= 1e-5`) | Yes | Yes |
| `COMPLETE_SCREENED_NO_HIT` / `SCREENED_NO_HIT` | Unique chain(s), valid sequence + `seq_sha256`, unique `query_key`, provenance, independent completed receipt with `output_eof_verified=True` & `query_accounted=True`, empty families | Yes | Yes |
| `COMPLETE_PROTEIN_CLUSTERED` / `SCREENED_CLUSTERED` | Unique protein chain(s), valid sequence + `seq_sha256`, unique `query_key`, provenance, independent completed `mmseqs` receipt, valid cluster ID | Yes (Protein only; NEVER upgrades RNA) | Yes (Protein only) |
| `MISSING_REQUIRED_CHAIN` | Required chain(s) declared in `expected_h80_roster` omitted or empty | No | No |
| `UNEXPECTED_ROSTER_MISMATCH` | Missing expected `h80_id`, unexpected extra `h80_id`, or unexpected chain ID outside `expected_h80_roster` | No | No (increments `contradiction_count`) |
| `UNSCREENED_SHORT_RNA` | RNA chain `< 15 nt` | No | No |
| `UNASSIGNABLE` | Unassignable canonical identity or bare flags lacking verified sequence, `seq_sha256`, `query_key`, provenance, or independent receipt | No | No |
| `MISSING_SEQUENCE` | Required chain has `None`/empty sequence without bare-flag claim | No | No |
| `DUPLICATE_OR_COLLISION` | Duplicate `h80_id`, reused `canonical_chain_id`, or reused `query_key` (intra-domain, cross-domain, or cross-modality) | No | No (increments `contradiction_count`) |
| `TOOL_EXECUTION_FAILED` | Subprocess timeout, non-zero rc, wall-clock exhaustion, or `TOOL_OUTPUT_INCOMPLETE` | No | No |
| `CONTRADICTION` | Logical, format, hash, alias-mismatch, or parse contradiction (blank Rfam ID, bad `seq_sha256`, `chain_key != query_key`, malformed `--tblout`, preexisting vs. local mismatch) | No | No (forces failure verdict) |

---

## 5. V3 Closure #2: Mandatory Independent Approval Manifest & Zero-TOCTOU Pre-Member-Access 3-Manifest Verification (`Codex #1 §465.3 #2`)

### 5.1 Exact Zero-TOCTOU Live-Offline Execution Sequence (Both Controller V3 & Worker V3)

| Order | Mandatory Gate | Read/Touch Scope | Failure Behavior |
| :---: | :--- | :--- | :--- |
| `1` | Validate `--authorization-receipt` (`schema = "phase7_stage1b1_metadata_audit_authorization_v3"`, `authorization_status = "AUTHORIZED_STAGE1B1_OFFLINE_METADATA_V3_ONLY"`, `run_id`, 40-hex `approved_git_commit`, ALL 4 V3 file SHA-256s `worker`/`controller`/`spec`/`gate0_test` + `dualtrack_registry_v3_sha256`, 64-hex `whitelist_manifest_sha256` / `tools_manifest_sha256` / `expected_h80_roster_sha256`, `output_dir`, `ledger_dir`, all 5 resource limits) AND mandatory independent frozen `--approval-manifest` (`schema = "phase7_stage1b1_metadata_audit_approval_manifest_v3"`, distinct file, `lstat` + `O_NOFOLLOW`, SHA-256 matching receipt, exact core equality; zero optional fallback) | ONLY receipt, external frozen approval manifest, and the 5 pinned code files | Immediate fail-closed BEFORE touching any of the 3 run manifests, any tool asset, or any payload member |
| `2` | Controller enforces `os.geteuid() == 0` (`0700 0:0` ledger dir separated from `nobody` child); Worker enforces `nobody (65534:65534, groups=[])`, `CUDA_VISIBLE_DEVICES=""`, kernel `seccomp-bpf` (`NoNewPrivs=1`, `Seccomp=2`, `AF_INET`/`AF_INET6`/`AF_PACKET`/`AF_VSOCK` -> `EACCES 13`), and kernel `EACCES` on `gate0b_official_private_vault_v7` | Process identity & kernel isolation probes ONLY | Immediate fail-closed BEFORE touching any of the 3 run manifests, any tool asset, or any payload member |
| `3` | Read **ONLY the 3 manifest files' raw bytes** (`whitelist_manifest_path`, `tools_manifest_path`, `expected_h80_roster_path`) via `lstat` + `O_NOFOLLOW` + `fstat` `(st_dev, st_ino)` match; compute `sha256(raw_bytes)` for ALL THREE and verify ALL THREE match the receipt's expected digests BEFORE stating or opening ANY tool binary/DB/index or ANY whitelist payload file | ONLY the 3 manifest files (`manifest_raw_reads == 3`, `tool_asset_reads == 0`, `payload_member_reads == 0`) | Any mismatch raises `ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS` immediately with **`tool_asset_reads == 0` AND `payload_member_reads == 0`** |
| `4` | Parse JSON **strictly from those exact already-verified in-memory `raw_bytes`** (ZERO re-opening of the 3 manifest paths from disk!) | In-memory verified bytes ONLY (`manifest_raw_reads` stays `3`) | Immediate fail-closed on malformed JSON, duplicate keys, or non-finite constants |
| `5` | ONLY AFTER Step 3 & Step 4 succeed: verify the 9 pinned tool/DB/index/V3 assets and load whitelist payload members (each read once via `O_NOFOLLOW` and parsed from verified bytes) through the anti-leakage firewall | Pinned tool assets & whitelisted non-sealed metadata JSONs ONLY | Immediate fail-closed on any digest, byte-size, schema, or anti-leakage firewall violation |

### 5.2 Whitelist Manifest Roles (`schema = "phase7_stage1b1_input_whitelist_manifest_v3"`) & Pinned Local Assets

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

Allowed whitelist roles remain strictly: `H80_PANEL_MANIFEST`, `CANDIDATE_METADATA_TABLE`, `PREEXISTING_TOOL_RECEIPTS_MANIFEST`, `EXPLICIT_CONFLICT_EDGES_TABLE`, `PREEXISTING_RFAM_TABLE`, `PREEXISTING_PROTEIN_CLUSTER_TABLE`, `CARD5_CARD6_AUDIT_TABLE`, `PROTECTED_DEDUP_MANIFEST`, and `SEQUENCE_METADATA_JSON`.

---

## 6. Unified Process-Tree Cleanup, Resource Accounting, Kernel Isolation, & Claim-to-Terminal Ledger

| Control Mechanism | V3 Normative Contract |
| :--- | :--- |
| Worker Child Process Group Retention | Worker invokes `mmseqs` and `cmscan` WITHOUT `start_new_session=True`, keeping all tool children and grandchildren inside the worker's own `pgid` |
| Worker Internal Tool Timeout Cleanup | On tool timeout, worker walks `/proc` to collect and `SIGKILL` the tool PID and all descendant PIDs, verifying zero surviving non-zombie descendants (`descendants_reaped_verified == True`) |
| Controller Timeout Process-Group Kill | Controller invokes worker with `start_new_session=True` (`worker_pgid = proc.pid`). On timeout, controller executes `os.killpg(worker_pgid, signal.SIGKILL)`, reaps worker, scans `/proc/[0-9]*/stat` confirming zero live non-zombie processes remain in `worker_pgid` (`descendants_reaped_verified == True`), writes `terminal_<run_id>.json` (`TIMEOUT_KILLED`, `retry_attempted = False`), and exits `124` |
| Unified Wall-Clock Deadline | Worker tracks `wall_clock_deadline = t_start + limits.max_total_wall_s`, passes `min(tool_limit_s, remaining_s)` to each tool, and fails immediately with `TOTAL_WALL_CLOCK_EXCEEDED` if `remaining_s <= 0` |
| Exact Integer RSS Memory Accounting | Worker measures `resource.getrusage(RUSAGE_SELF).ru_maxrss` + `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` in exact integer KiB and bytes (`* 1024`) against `limits.max_mem_mib * 1024 * 1024`; breach emits `MEMORY_CEILING_EXCEEDED` (`AUDIT_FAIL_RESOURCE_LIMIT`) |
| Kernel `seccomp-bpf` Network Filter | Controller installs Linux x86_64 `ctypes` `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `SECCOMP_MODE_FILTER` in child pre-exec blocking `SYS_socket(41)` for `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_VSOCK` & non-x86_64 compat arch with `EACCES (13)` while allowing `AF_UNIX` (zero Python `socket` import). Worker probes via `/proc/self/status` + `ctypes` `libc.socket`; parent deep verification enforces `network_isolation_verified == True` |
| Strict Post-Claim `try...except` Terminal Guarantee | Everything after atomic `O_CREAT` + `O_EXCL` `claim_<run_id>.json` is wrapped in `try ... except`, guaranteeing `terminal_<run_id>.json` is written on ANY post-claim error with `retry_attempted = False`, `auto_retry_forbidden = True`, and non-zero exit |
| Strict Parent/Child Identity Separation in `live-offline` | Controller requires `os.geteuid() == 0` in `--mode live-offline` (`0700 0:0` ledger dir unreachable by `nobody` child); non-root fallback is strictly restricted to `--mode synthetic-gate0` |

---

## 7. V3 Deliverables & 3-Mode Gate 0 Verification Matrix

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V3.md` | Engineering specification (this document) |
| `phase7_stage1b1_metadata_audit_worker_v3.py` | Offline pure-CPU metadata audit worker importing frozen `dualtrack_registry_v3.py`, enforcing global identity/query-key uniqueness pre-tool and zero-TOCTOU pre-member-access 3-manifest verification |
| `run_phase7_stage1b1_metadata_audit_controller_v3.py` | Trusted pure-stdlib controller with mandatory `--approval-manifest`, pre-member-access manifest digest verification, `seccomp-bpf`, `/proc` PGID reap, post-claim terminal guarantee, and deep V3 verification |
| `test_phase7_stage1b1_metadata_audit_gate0_v3.py` | Pure-CPU anonymous Gate 0 V3 test suite (`SYN_*` fixtures only) covering all V1/V2 invariants plus all `Akeys.py` and `Codex #1 §465.3 #1–#2` closures and exact per-scenario component counts |

All Gate 0 V3 tests execute under `CUDA_VISIBLE_DEVICES=""` across all three required modes with bit-exact identical `deterministic_payload_sha256` across isolated cold starts:
1. `PROTENIX_PY -I -B test_phase7_stage1b1_metadata_audit_gate0_v3.py`
2. `PROTENIX_PY -O -I -B test_phase7_stage1b1_metadata_audit_gate0_v3.py`
3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_stage1b1_metadata_audit_gate0_v3.py`
