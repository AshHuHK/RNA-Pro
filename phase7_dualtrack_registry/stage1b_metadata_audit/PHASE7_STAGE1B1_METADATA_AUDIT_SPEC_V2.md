# Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Specification (V2)

- **Document ID**: `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V2`
- **Package Directory**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/stage1b_metadata_audit/`
- **Governing Directives**: `Codex #1 §461.3` (trusted controller single-shot claim ledger & deep verification), `Codex #1 §461.4` (Stage-1B-1 offline pure-CPU metadata-only cross-track registry audit contract), and `Codex #1 §463.3 #1–#3` (V2 fail-closed closures against `Amore.py` bypass vectors, authorize-before-touch ordering, descendant process-tree termination, unified resource accounting, and kernel `seccomp-bpf` network isolation).
- **Upstream Dependency**: Frozen `dualtrack_registry_v3.py` (`/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_dualtrack_registry/dualtrack_registry_v3.py`, `145543` bytes, SHA-256 `577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b`), verified by SHA-256 prior to direct import and invocation. Frozen Stage-0 V3 logic is NEVER modified, duplicated, or bypassed.

---

## 1. Hard Execution, Anti-Leakage, & Immutability Boundaries

1. **Zero Real Data During Build & Gate 0**: Build and Gate 0 verification execute exclusively on 100% anonymous synthetic metadata fixtures (`SYN_*`). Zero real PDB/mmCIF files, zero real metadata JSONs, and zero sealed benchmark vaults are accessed.
2. **Zero Coordinates, Maps, or Labels**: Stage-1B-1 ingests strictly non-sealed sequence, date, token, provenance, and tool-receipt metadata tables. Atomic coordinates, cryo-EM maps/half-maps, and ground-truth or predicted accuracy labels are forbidden across file-type, extension, path-segment, schema-field, and recursive-JSON firewall layers.
3. **Zero Network & Zero GPU**: Mandatory `CUDA_VISIBLE_DEVICES=""` in both `--mode synthetic-gate0` and `--mode live-offline`. Zero banned imports (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`, `torch`, `protenix`, `phase1b_ranking`, `ash_proj`, `phase3_rnp_wetlab`) and zero cross-version `_v1` imports. Kernel-enforced Linux x86_64 `PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` blocks `AF_INET`, `AF_INET6`, `AF_PACKET`, and `AF_VSOCK` with `EACCES (13)` while preserving `AF_UNIX` and leaving proxy environment variables untouched.
4. **Zero `ast.Assert`**: Every V2 `.py` file enforces invariants via explicit `if ...: raise RuntimeError/ValueError(...)`, guaranteeing bit-exact identical behavior under `-I -B`, `-O -I -B`, and `nobody -I -B`.
5. **Zero Upstream or V1 Mutations**: Strictly read-only on all 4 frozen V1 files (`0444 0:0`), all frozen Stage-0 V1/V2/V3/Addendum files (`dualtrack_registry_v3.py`), `phase7_stage1_h800_sentinel/`, and `github_sync_rna_pro/`.

---

## 2. V2 Closure #1: Candidate Required-Chain & Full-Graph Completeness Gate (`§463.3 #1`)

To prevent silent edge-dropping attacks (such as clearing candidate `protein_chains=[]` to erase cross-window `PROTEIN_HOMOLOGY` bridges and artificially inflate enrollment), Stage-1B-1 V2 enforces a mandatory pre-V3 candidate completeness gate BEFORE constructing `RegistryConfig` and calling `dualtrack_registry_v3.build_dualtrack_registry(...)`:

1. **Required RNP Chains per Candidate**: Every candidate entry MUST declare and audit `>= 1` required protein chain AND `>= 1` required RNA chain.
2. **Per-Chain Identity, Sequence Integrity, & Screening Receipt**:
   - Every candidate chain MUST have a globally unique non-empty `canonical_chain_id`, unique `query_key`, valid non-empty canonical sequence (AA for protein, RNA for RNA) with matching `seq_sha256` (`sha256(normalized_seq)`), and a completed verifiable screening receipt (`mmseqs2` for protein; `cmscan` for RNA unless `< min_screenable_rna_nt` explicitly flagged `UNSCREENED_SHORT_RNA`).
3. **All Five Conflict-Bridge Channels Audited per Candidate**: Every candidate entry MUST explicitly audit all 5 required conflict-bridge provenance channels (`PROTEIN_HOMOLOGY`, `RNA_HOMOLOGY`, `COMPLEX_BRIDGE`, `SOURCE_BRIDGE`, `PROTECTED_BRIDGE`) via `bridge_channel_audit` and explicit group ID lists (`complex_group_ids`, `source_group_ids`, `protected_bridge_ids`). Omitted or `UNAUDITED` / `MISSING_EDGE` channel audits fail closed.
4. **Fail-Closed Propagation to Frozen `dualtrack_registry_v3.py`**:
   - If ANY candidate entry lacks required protein/RNA chains, lacks verified sequences (`MISSING_SEQUENCE`), has unverified/failed/colliding/contradictory clustering or screening, OR has any missing/unaudited bridge channel:
     1. Stage-1B-1 records exact per-entry gap lists in `candidate_graph_completeness_audit` and `stage1b2_gap_manifest` (`missing_candidate_protein_entries`, `unaudited_protein_entries`, `missing_candidate_rna_entries`, `unaudited_rna_entries`, `missing_bridge_audit_entries`, `global_candidate_chain_collisions`).
     2. Stage-1B-1 propagates `conflict_graph_edge_audit = "MISSING_EDGE"` (when required chains, sequences, or bridge edges are absent) or `"UNAUDITED"` (when required screening/audit did not complete) into frozen `dualtrack_registry_v3.RegistryConfig(...)`.
     3. Frozen V3's Stage-1 universal hard boundary atomically quarantines ALL components (`A_DEV = 0`, `B_DEV = 0`, `B_TEST = 0`, `A_TEST = 0`, `QUARANTINED = N_components`, `G_dev_enrolled = 0`, `G_test_enrolled = 0`, `pretest_adapter_status = "STOP_AT_ADAPTER"`, zero enrollment increase).
     4. Stage-1B-1 sets `audit_verdict = "AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH"` (never `AUDIT_PASS_CLEAN` and never `READY_FOR_TRACK_B_ADAPTER_HANDOFF`).

### 2.1 Candidate Graph Completeness Propagation Matrix

| Detected Candidate Graph Gap | Gap Manifest Buckets Populated | Propagated V3 `conflict_graph_edge_audit` | Frozen V3 Outcome | Stage-1B-1 Verdict |
| :--- | :--- | :--- | :--- | :--- |
| Empty `protein_chains=[]` or `MISSING_SEQUENCE` protein chain | `missing_candidate_protein_entries` | `MISSING_EDGE` | All components `QUARANTINED`; `B_DEV=0`, `B_TEST=0`, `STOP_AT_ADAPTER` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` |
| Unverified, colliding, or unassignable candidate protein chain | `unaudited_protein_entries`, `global_candidate_chain_collisions` | `UNAUDITED` | All components `QUARANTINED`; `B_DEV=0`, `B_TEST=0`, `STOP_AT_ADAPTER` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` (or `AUDIT_FAIL_CONTRADICTION` / `AUDIT_FAIL_TOOL_EXECUTION`) |
| Empty `rna_chains=[]` or `MISSING_SEQUENCE` RNA chain | `missing_candidate_rna_entries` | `MISSING_EDGE` | All components `QUARANTINED`; `B_DEV=0`, `B_TEST=0`, `STOP_AT_ADAPTER` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` |
| Missing or unaudited `COMPLEX_BRIDGE` / `SOURCE_BRIDGE` / `PROTECTED_BRIDGE` audit | `missing_bridge_audit_entries` | `MISSING_EDGE` or `UNAUDITED` | All components `QUARANTINED`; `B_DEV=0`, `B_TEST=0`, `STOP_AT_ADAPTER` | `AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH` |
| All chains & all 5 bridge channels verified complete | None (all gap lists empty) | `AUDITED_COMPLETE` | Standard Stage-1/2/3 dual-track partitioning | `AUDIT_PASS_CLEAN` (if zero contradictions, tool failures, or resource breaches) |

---

## 3. V2 Closure #2: External `H80` Roster Equality, Global Chain Uniqueness, Verifiable Provenance, & Strict `cmscan`/`mmseqs` Parsing (`§463.3 #2`)

1. **External Fixed `expected_h80_roster` Contract**:
   - `reconcile_h80_panel(...)` requires an explicit external `expected_h80_roster` (`schema = "phase7_stage1b1_expected_h80_roster_v2"`) mapping every canonical `h80_id` to `{"required_protein_chain_ids": [...], "required_rna_chain_ids": [...]}` (`len == 80` when `require_exact_80 = True`).
   - Any missing expected `h80_id`, unexpected extra `h80_id`, missing required chain (`rna_chains=[]` or absent required chain ID), or unexpected extra chain ID immediately marks the entry non-complete (`MISSING_REQUIRED_CHAIN` or `UNEXPECTED_ROSTER_MISMATCH`) and keeps the fixed roster denominator intact.
2. **Global Chain-ID Uniqueness (Zero Cross-Entry Reuse)**:
   - Every `canonical_chain_id` across all `H80` protein chains and RNA chains MUST be globally unique within and across entries. Any reuse (e.g., reusing `P0`/`R0` on another `H80` item) marks ALL colliding entries `DUPLICATE_OR_COLLISION` and increments `contradiction_count`.
3. **Zero Bare-Flag Acceptance & Mandatory Per-Chain Provenance**:
   - Bare inline boolean flags (`preexisting_cmscan_completed = True` or `preexisting_mmseqs_completed = True`) NEVER qualify as screened coverage.
   - To achieve `SCREENED_CLUSTERED` (protein) or `SCREENED_HIT` / `SCREENED_NO_HIT` (RNA), EVERY chain MUST satisfy ALL four proof elements:
     1. Valid non-empty canonical sequence (protein `>= 1` AA matching `^[ACDEFGHIKLMNPQRSTVWYXBZUO]+$`; RNA `>= min_screenable_rna_nt` matching `^[ACGUNRYSWKMBDHV]+$`) plus exact matching `seq_sha256`.
     2. Non-empty clean `query_key` matching the query submitted to the screening tool.
     3. Explicit provenance metadata (`source_id`, `tool_version`, `db_version`).
     4. An independent completed screening receipt (`local_mmseqs_receipt`, `local_cmscan_receipt`, or verified `preexisting_tool_receipts[receipt_id]`) with `completed == True`, `returncode == 0`, `output_eof_verified == True`, valid 64-hex `output_sha256`, matching `tool_version`/`db_version`, and `query_key in receipt["screened_query_keys"]`.
   - Bare flags lacking these proofs are classified `UNASSIGNABLE` (yielding `0/80` `UNKNOWN`).
4. **Normalized Non-Empty Legal Family & Cluster Tokens**:
   - Every Rfam accession is normalized via `.strip().upper()` and validated against `^RF\d{5}$` (or `^(?:RF\d{5}|SYN_RF\d{5})$` strictly in synthetic mode). Any blank/whitespace entry (`"  "`), invalid token, or empty family set on `SCREENED_HIT` triggers `CONTRADICTION` (`contradiction_count += 1`).
   - Every protein cluster ID must normalize cleanly to `^[A-Za-z0-9._:-]+$`; blank/whitespace or malformed tokens trigger `CONTRADICTION`.
5. **Strict `cmscan` `--tblout` EOF/Header/Stdout Query-Accounting & `mmseqs` Coverage Verification**:
   - `parse_cmscan_tblout(tblout_text, expected_query_keys, *, max_evalue=1e-5, stdout_text=None)` fails closed (`parse_ok = False`, `eof_ok = False`, `parse_errors = ["EMPTY_OR_TRUNCATED_TBLOUT_MISSING_HEADER_OR_OK_TRAILER"]`) whenever `expected_query_keys` is non-empty and `tblout_text` is empty, lacks the Infernal `#target name` header, or lacks the `# [ok]` EOF trailer.
   - `run_local_cmscan_rfam` additionally verifies non-empty output bytes, `# [ok]` EOF trailer, and stdout `Query: <query_key> [L=<len>]` + `[ok]` accounting for EVERY submitted `query_key` before certifying `SCREENED_NO_HIT` (`output_eof_verified = True`, `query_accounted = True`).
   - `run_local_mmseqs_protein_clustering` verifies non-empty cluster TSV bytes AND 100% coverage of EVERY submitted `query_key`; any missing query fails closed with `TOOL_OUTPUT_INCOMPLETE`.

### 3.1 Disjoint `H80` Entry & Chain Status Taxonomy

| Status | Scope | Counts Toward `X / 80`? | Can Prove `COMPLETE`? |
| :--- | :--- | :---: | :---: |
| `COMPLETE_SCREENED_HIT` / `SCREENED_HIT` | Unique chain(s), valid sequence + `seq_sha256`, `query_key`, provenance, independent completed receipt, non-empty legal Rfam families (`E <= 1e-5`) | Yes | Yes |
| `COMPLETE_SCREENED_NO_HIT` / `SCREENED_NO_HIT` | Unique chain(s), valid sequence + `seq_sha256`, `query_key`, provenance, independent completed receipt with `output_eof_verified=True` & `query_accounted=True`, empty families | Yes | Yes |
| `COMPLETE_PROTEIN_CLUSTERED` / `SCREENED_CLUSTERED` | Unique protein chain(s), valid sequence + `seq_sha256`, `query_key`, provenance, independent completed `mmseqs` receipt, valid cluster ID | Yes (Protein only; NEVER upgrades RNA) | Yes (Protein only) |
| `MISSING_REQUIRED_CHAIN` | Required chain(s) declared in `expected_h80_roster` omitted or empty | No | No |
| `UNEXPECTED_ROSTER_MISMATCH` | Missing expected `h80_id`, unexpected extra `h80_id`, or unexpected chain ID outside `expected_h80_roster` | No | No (increments `contradiction_count`) |
| `UNSCREENED_SHORT_RNA` | RNA chain `< 15 nt` | No | No |
| `UNASSIGNABLE` | Unassignable canonical identity or bare flags lacking verified sequence, `seq_sha256`, `query_key`, provenance, or independent receipt | No | No |
| `MISSING_SEQUENCE` | Required chain has `None`/empty sequence without bare-flag claim | No | No |
| `DUPLICATE_OR_COLLISION` | Duplicate `h80_id` or reused `canonical_chain_id` within or across entries | No | No (cross-entry reuse increments `contradiction_count`) |
| `TOOL_EXECUTION_FAILED` | Subprocess timeout, non-zero rc, wall-clock exhaustion, or `TOOL_OUTPUT_INCOMPLETE` | No | No |
| `CONTRADICTION` | Logical, format, hash, or parse contradiction (blank Rfam ID, bad `seq_sha256`, malformed `--tblout`, preexisting vs. local mismatch) | No | No (forces `AUDIT_FAIL_CONTRADICTION`) |

---

## 4. Whitelist Firewall & Pinned Local Assets

### 4.1 Whitelist Manifest Roles (`schema = "phase7_stage1b1_input_whitelist_manifest_v2"`)

| Role | Purpose |
| :--- | :--- |
| `H80_PANEL_MANIFEST` | Fixed `H80` item metadata records (`h80_id`, `protein_chains`, `rna_chains`) |
| `CANDIDATE_METADATA_TABLE` | Candidate RNP records with chains, dates, tokens, audit provenance, and 5-channel bridge audits |
| `PREEXISTING_TOOL_RECEIPTS_MANIFEST` | Independent completed tool run receipts (`receipt_id`, `tool`, `tool_version`, `db_version`, `completed`, `returncode`, `output_eof_verified`, `output_sha256`, `screened_query_keys`) |
| `EXPLICIT_CONFLICT_EDGES_TABLE` | Explicit typed undirected conflict edges (`PROTEIN_HOMOLOGY`, `RNA_HOMOLOGY`, `COMPLEX_BRIDGE`, `SOURCE_BRIDGE`, `PROTECTED_BRIDGE`) |
| `PREEXISTING_RFAM_TABLE` | Optional auxiliary validated Rfam metadata table |
| `PREEXISTING_PROTEIN_CLUSTER_TABLE` | Optional auxiliary validated protein cluster table |
| `CARD5_CARD6_AUDIT_TABLE` | Optional auxiliary validated Card #5 / Card #6 provenance table |
| `PROTECTED_DEDUP_MANIFEST` | Optional auxiliary validated protected dedup provenance manifest |
| `SEQUENCE_METADATA_JSON` | Optional auxiliary validated sequence metadata JSON |

Anti-leakage firewall rules remain strictly fail-closed: zero symlinks, zero forbidden extensions (`.cif`, `.mmcif`, `.pdb`, `.bcif`, `.mrc`, `.map`, `.pt`, `.pth`, `.ckpt`, `.h5`, `.npz` plus `.gz`/`.bz2`/`.xz`/`.zst` wrappers), zero sealed path tokens (`gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `stage1a_cache`), zero forbidden coordinate/map/label keys recursively, strict `allowed_fields`, and exact byte + SHA-256 verification.

### 4.2 Pinned Real Local Assets (`dualtrack_registry_v3` + 8 Local Tool/DB/Index Assets)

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

---

## 5. V2 Closure #3: Authorize-Before-Touch, Process-Tree Cleanup, Resource Accounting, & Kernel `seccomp-bpf` Isolation (`§463.3 #3`)

### 5.1 Strict Live-Offline Execution Sequence (Authorize-Before-Touch)

| Order | Mandatory Gate | Failure Behavior |
| :---: | :--- | :--- |
| `1` | Validate `--authorization-receipt` (`schema = "phase7_stage1b1_metadata_audit_authorization_v2"`, `authorization_status = "AUTHORIZED_STAGE1B1_OFFLINE_METADATA_V2_ONLY"`, `run_id`, 40-hex `approved_git_commit`, all 4 V2 file SHA-256s `worker`/`controller`/`spec`/`gate0_test` + `dualtrack_registry_v3_sha256`, valid 64-hex syntax for `whitelist_manifest_sha256` / `tools_manifest_sha256` / `expected_h80_roster_sha256`, exact `output_dir`, `ledger_dir`, `max_total_wall_s`, `max_cmscan_wall_s`, `max_mmseqs_wall_s`, `max_mem_mib`, `threads`) | Immediate fail-closed BEFORE touching any tool binary, whitelist file, or `H80` roster |
| `2` | Enforce `os.geteuid() == 0` in controller (`0700 0:0` ledger dir separated from `nobody` child); enforce `nobody (65534:65534, groups=[])`, `CUDA_VISIBLE_DEVICES=""`, kernel `seccomp-bpf` (`NoNewPrivs=1`, `Seccomp=2`, `AF_INET`/`AF_INET6`/`AF_PACKET`/`AF_VSOCK` -> `EACCES 13`), and kernel `EACCES` on `gate0b_official_private_vault_v7` inside child | Immediate fail-closed BEFORE touching any tool binary, whitelist file, or `H80` roster |
| `3` | Verify pinned local tools manifest SHA-256 & on-disk digests -> verify external `expected_h80_roster` SHA-256 & schema -> verify whitelist manifest SHA-256 & load metadata payloads through anti-leakage firewall | Immediate fail-closed on any digest, schema, or firewall violation |

### 5.2 Unified Process-Tree Cleanup, Resource Accounting, & Claim-to-Terminal Ledger

| Control Mechanism | V2 Normative Contract |
| :--- | :--- |
| Worker Child Process Group Retention | Worker invokes `mmseqs` and `cmscan` WITHOUT `start_new_session=True`, keeping all tool children and grandchildren inside the worker's own `pgid` |
| Worker Internal Tool Timeout Cleanup | On tool timeout, worker walks `/proc` to collect and `SIGKILL` the tool PID and all descendant PIDs, verifying zero surviving non-zombie descendants (`descendants_reaped_verified == True`) |
| Controller Timeout Process-Group Kill | Controller invokes worker with `start_new_session=True` (`worker_pgid = proc.pid`). On timeout, controller executes `os.killpg(worker_pgid, signal.SIGKILL)`, reaps worker, and scans `/proc/[0-9]*/stat` confirming zero non-zombie processes remain in `worker_pgid` (`descendants_reaped_verified == True`), writes `terminal_<run_id>.json` (`TIMEOUT_KILLED`, `retry_attempted = False`), and exits `124` |
| Unified Wall-Clock Deadline | Worker tracks `wall_clock_deadline = t_start + limits.max_total_wall_s`, passes `min(tool_limit_s, remaining_s)` to each tool, and fails immediately with `TOTAL_WALL_CLOCK_EXCEEDED` if `remaining_s <= 0` |
| Exact Integer RSS Memory Accounting | Worker measures `resource.getrusage(RUSAGE_SELF).ru_maxrss` + `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` in exact integer KiB and bytes (`* 1024`) against `limits.max_mem_mib * 1024 * 1024`; breach emits `MEMORY_CEILING_EXCEEDED` (`AUDIT_FAIL_RESOURCE_LIMIT`) |
| Kernel `seccomp-bpf` Network Filter | Controller installs Linux x86_64 `ctypes` `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `SECCOMP_MODE_FILTER` in child pre-exec blocking `SYS_socket(41)` for `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_VSOCK` & non-x86_64 arch with `EACCES (13)` while allowing `AF_UNIX` (zero Python `socket` import). Worker probes via `/proc/self/status` + `ctypes` `libc.socket`; parent deep verification enforces `network_isolation_verified == True` |
| Strict Post-Claim `try...except` Terminal Guarantee | Everything after atomic `O_CREAT` + `O_EXCL` `claim_<run_id>.json` is wrapped in `try ... except`, guaranteeing `terminal_<run_id>.json` is written on ANY post-claim error with `retry_attempted = False`, `auto_retry_forbidden = True`, and non-zero exit |
| Strict Parent/Child Identity Separation in `live-offline` | Controller requires `os.geteuid() == 0` in `--mode live-offline` (`0700 0:0` ledger dir unreachable by `nobody` child); non-root fallback is strictly restricted to `--mode synthetic-gate0` |

---

## 6. V2 Deliverables & 3-Mode Gate 0 Verification Matrix

| File | Role |
| :--- | :--- |
| `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V2.md` | Engineering specification (this document) |
| `phase7_stage1b1_metadata_audit_worker_v2.py` | Offline pure-CPU metadata audit worker importing frozen `dualtrack_registry_v3.py` |
| `run_phase7_stage1b1_metadata_audit_controller_v2.py` | Trusted pure-stdlib controller with authorize-before-touch, `seccomp-bpf`, `/proc` PGID reap, post-claim terminal guarantee, and deep V2 verification |
| `test_phase7_stage1b1_metadata_audit_gate0_v2.py` | Pure-CPU anonymous Gate 0 V2 test suite (`SYN_*` fixtures only) covering all V1 invariants plus every `Amore.py` and `Codex #1 §463.3 #1–#3` regression |

All Gate 0 V2 tests execute under `CUDA_VISIBLE_DEVICES=""` across all three required modes with bit-exact identical `deterministic_payload_sha256` across isolated cold starts:
1. `PROTENIX_PY -I -B test_phase7_stage1b1_metadata_audit_gate0_v2.py`
2. `PROTENIX_PY -O -I -B test_phase7_stage1b1_metadata_audit_gate0_v2.py`
3. `nobody (65534:65534, groups=[])` running `PROTENIX_PY -I -B test_phase7_stage1b1_metadata_audit_gate0_v2.py`
