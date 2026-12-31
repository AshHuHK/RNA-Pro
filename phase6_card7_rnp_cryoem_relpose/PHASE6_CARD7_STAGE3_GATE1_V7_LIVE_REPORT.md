# Phase 6 Card #7 — Stage III Gate 1 `v7` Live Metadata-Only Screening Report (`Pre-Lock v1.3` Official Outcome: `G = 0, EMPTY_ESTIMAND`)

> **Strict Pre-Lock Adherence Notice (`PHASE6_CARD7_PRELOCK_V1_3.md` `67a7abb9...` & Codex #1 `§329.1`)**:
> - Executed ONCE strictly metadata-only as `nobody (65534:65534)` with `os.setgroups([])`, `-I -B`, single-threaded, `CUDA_VISIBLE_DEVICES=""`, via Clash HTTP(S) proxy `127.0.0.1:7890` (`NO_PROXY=localhost,127.0.0.1,::1`). **ZERO coordinates, ZERO primary maps, ZERO half-maps downloaded or touched; ZERO GPU inference; Gate 2 / Gate 3 / Gate 3C remain 100% SUSPENDED.**
> - Under locked Pre-Lock `v1.3` rules, Gate 1 `v7` completed cleanly (`rc = 0`, `3,649.404s`) and yielded **`G = 0, N = 0, confirmatory_status = EMPTY_ESTIMAND, confirmatory_allowed = false, zero_backfill_enforced = true`**.
> - **Two major empirical coverage/graph findings are explicitly disclosed below without relaxing Pre-Lock `v1.3`**: (1) `1/1 (100%)` entry reaching EMDB QC (`9U47 / EMD-63833`) failed `EMDB_QC_SPACING_X_MISSING_UNIT_OBJ` (online EMDB REST API v2 schema incompatibility -> coverage anomaly per `§329.1`); and (2) whole-PDB multi-protein homology graph percolation collapsed **`3,340 / 3,893 (85.8%)`** of all Cryo-EM RNP structures and **`46`** diverse historical exposed PDBs into one giant super-component **`UFAM_0001`**.

## 1. Frozen Execution Artifacts & Provenance

| Artifact | Bytes | Mode / Owner | SHA-256 |
|---|---:|---|---|
| `gate1_card7_cohort_screen_v7.py` | 115492 | `0o444` `0:0` | `19f418790362736c5bead42b93bbe095f5c29d4a06706f56158f653147af89f9` |
| `live_gate1_v7_out/card7_stage3_gate1_cohort_screen_v7_nobody.json` | 10853158 | `0o444` `65534:65534` | `3c7b43df514e4174179dbed8fdcd82f4dca2d96460d75766c580cd55fdbf6d55` |
| `live_gate1_v7_external_ledger.json` | 90027 | `0o444` `0:0` | `5e53983008ad91b129dcdbcbcf26ed8b0404225197c8cd8b2833689e59418c95` |
| `live_gate1_v7_run.log` | 391 | `0o444` `0:0` | `f0238dfcccfc0794b10439c9df4d96d37ee9fa8e4add6beb99d78268afd0d373` |
| `PHASE6_CARD7_PRELOCK_V1_3.md` | 20885 | `0o444` `0:0` | `67a7abb98f9e5e4384f6f1b248afdbf8a0de2688ee3a202281994590d259b101` |

- Output directory `live_gate1_v7_out/`: mode `0o555`, owner `65534:65534`.
- Execution window: `2026-12-31T09:03:25Z` -> `2026-12-31T10:04:15Z` (`external_wall_s = 3649.404465s`, internal `wall_s = 3635.946s`, `returncode = 0`, `status = COMPLETED_ONCE_FROZEN`).
- Snapshot date (UTC): `2026-12-31`; RCSB Search pagination: `8` pages × `500` rows = **`3842`** reconciled full-window Cryo-EM RNP entries (`2021-10-01` to `2026-12-31T23:59:59Z`).

## 2. Full-Frame Accounting: Historical 80, Background `polypeptide(D)` (13), and `MMseqs2` Audit

- **Historical 80 Ledger**: `80/80` resolved with `all_resolved_with_complete_per_entity_prot_graph_evidence = True`, `0` `polypeptide(D)` entities across all 80, `26` bidirectional `obs_spr` / frozen alias closure edges (`80` transitive exposed IDs in graph).
- **All `13` Background `polypeptide(D)` Entries (`declared == n_L + n_D` verified, ZERO Track-1/Hist-80 inclusion, ONLY `polypeptide(L)` enters MMseqs2)** (resolving the 3 entries truncated by `v5` halt log: `8YDH`, `8YDI`, `8YDJ`):

| PDB ID | Release Date | `n_L` | `n_D` | Declared `ei_p` | D Entity IDs | Graph Disposition |
|---|---|---:|---:|---:|---|---|
| `8B7Y` | `2023-01-25` | 46 | 1 | 47 | `['52']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8Y5K` | `2025-08-13` | 57 | 1 | 58 | `['66']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8Y5L` | `2025-08-13` | 56 | 1 | 57 | `['65']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8Y5M` | `2025-08-13` | 58 | 1 | 59 | `['67']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8Y5N` | `2025-08-13` | 57 | 1 | 58 | `['66']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8Y5O` | `2025-08-13` | 58 | 1 | 59 | `['67']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8Y5P` | `2025-08-13` | 58 | 1 | 59 | `['66']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8YDE` | `2025-08-27` | 56 | 1 | 57 | `['65']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8YDF` | `2025-08-27` | 56 | 1 | 57 | `['65']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8YDG` | `2025-08-27` | 58 | 1 | 59 | `['67']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8YDH` | `2025-08-27` | 56 | 1 | 57 | `['65']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8YDI` | `2025-08-27` | 56 | 1 | 57 | `['65']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |
| `8YDJ` | `2025-08-27` | 58 | 1 | 59 | `['67']` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` |

- **CPU `MMseqs2` Full-Frame Audit**: `10216` unique alignable `polypeptide(L)` sequences (`query_fa_sha256 = 5513e29c2653c93e09254524dd7389b1907faaf6c8ec00c0365565154fb3dd46`), `104362384` raw TSV rows (`tsv_sha256 = 344cafe114af928304f02798ca4895b038cdbb457c64446a371d00025fb29477`), `max_hits_per_query = 10216 < max_seqs_cap = 10316` (zero truncation); **`221`** background all-`X/U/O` (`poly-UNK`) entities audited & excluded from MMseqs2; **`87`** background partial-`X/U/O` unique sequences passed exact diagonal local self-hit audit (full per-entity details retained in JSON; `0` historical-80 or alias owners used any local or all-`X/U/O` exception).
- **Unified Protein Homology Graph**: `3893` total nodes (`3,842` window ∪ `80` historical), `1404737` inter-PDB edges, `133` connected components, `22` exposed80 components.
- **Mega-Component Percolation Observation (`UFAM_0001`)**: Component `UFAM_0001` alone contains **`3,340 / 3,893` (`85.8%`)** of all nodes and **`46`** distinct historical exposed PDBs (`1B7F`, `1SDS`, `1UN6`, `21CB`, `2ATW`, `2ERR`, ...), absorbing `3,378` total window entries across all 22 exposed80 components (including `7` of the `11` Gate 0A post-2025 `1P+1R` `<=1024` candidate families: RNase P, NSUN2-tRNA, RIG-I, CdiA-CT:EF-Tu, UPF1, TnpB-omegaRNA, and AGO2 RISC).

## 3. Complete Screening Funnel (`3,842 -> G = 0, EMPTY_ESTIMAND`)

| Funnel Stage / Disposition | Count |
|---|---:|
| `drop_post2025_ELIGIBILITY_UNKNOWN_BA1_INSTANCE_MISMATCH` | 2 |
| `drop_post2025_EXCLUDED_DNA_OR_FORBIDDEN_POLYMER` | 59 |
| `drop_post2025_EXCLUDED_EXACT_TOKENS_GT_1024` | 3 |
| `drop_post2025_EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_12P_2R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_13P_1R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_16P_1R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_1P_2R` | 14 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_20P_1R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_2P_1R` | 2 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_2P_2R` | 6 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_3P_1R` | 2 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_4P_1R` | 4 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_4P_2R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_4P_4R` | 3 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_6P_1R` | 7 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_6P_2R` | 3 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_6P_3R` | 2 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_6P_4R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_6P_6R` | 2 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_8P_4R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_8P_6R` | 1 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_9P_1R` | 2 |
| `drop_post2025_EXCLUDED_NON_1P1R_STOICH_9P_2R` | 3 |
| `drop_post2025_EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` | 6 |
| `drop_post2025_EXCLUDED_VIRAL` | 70 |
| `drop_post2025_failed_all_linked_emdb_qc` | 1 |
| `drop_pre_2025_07_01_window_bridge_only` | 260 |
| `drop_quarantined_unannotated_protein` | 4 |
| `drop_unified_graph_exposed80_component` | 3378 |
| `full_window_rcsb_cryoem_rnp_entries` | 3842 |
| `post_2025_07_01_pass_protenix_tok_and_localrel_v3` | 1 |
| `post_2025_07_01_unexposed_annotated_entries` | 200 |
| `unified_graph_exposed80_components` | 22 |
| `unified_graph_total_components` | 133 |
| `unified_graph_total_nodes_with_hist80` | 3893 |

### 3.1 Quarantine, Non-Polymer, Over-Cap, Modified, and Descriptive Non-Track-1 Strata (Never Pooled)

- Window `QUARANTINED_UNANNOTATED_PROTEIN` (`4` entries): `['23WQ', '8I3Q', '8WRV', '9K31']` (plus historical-80 `8VZ6`, `9V7X` = `6` total in graph).
- Post-2025-07-01 unexposed `1P+1R` excluded solely for unsupported BA1 non-polymer in `LocalRel v3` (`6` entries across `3` components, never dropped): `45PZ (UFAM_0002)`, `9EBU/9LZT/9M30/9M31 (UFAM_0008, EsCas13d)`, `9U48 (UFAM_0087, spMETTL16+U6+SAM)`.
- Post-2025-07-01 unexposed `1P+1R` excluded for exact tokens `> 1024` (`3`): `9KO9 (UFAM_0018)`, `9KWC (UFAM_0002)`, `9MKT (UFAM_0002)`; for modified/non-canonical residue (`1`): `9J5O (UFAM_0119, TrhO+tRNA)`; for `BA1_INSTANCE_MISMATCH` (`2`): `9L8M`, `9L8O` (`UFAM_0049`).
- Post-2025-07-01 unexposed **multi-chain stoichiometries** (`58` entries across `21` distinct unexposed components): led by `1P+2R (14)`, `6P+1R (7)`, `2P+2R (6)`, `4P+1R (4)`, `4P+4R (3)`, `6P+2R (3)`, `9P+2R (3)`, `2P+1R (2)`, `3P+1R (2)`, `6P+3R (2)`, `6P+6R (2)`, `9P+1R (2)`, and `8` others.
- Descriptive non-Track-1 strata (NEVER pooled): `{'post_2025_07_01_unexposed_1p1r_excluded_for_ba1_nonpoly_NEVER_DROPPED': 6, 'pre_2025_07_01_unexposed_1p1r_le1024_canonical_NEVER_POOLED': 2}` (pre-2025-07-01 unexposed `1P+1R <= 1024` canonical entries: `8FTI [UFAM_0068]`, `8WRT [UFAM_0011]`).

## 4. Per-Entry EMDB Audit & Online Schema Coverage Anomaly Disclosure (`§329.1`)

Only **`1`** entry (`9U47`, `UFAM_0087`, `spMETTL16 + U6 snRNA`) passed post-2025-07-01 unexposed `1P+1R` exact Protenix tokenization (`<= 1024`) and `LocalRel v3` topology checks and entered EMDB QC (only entries entering EMDB QC had all linked EMDB IDs audited):
- **`9U47`** -> linked EMDB: `['EMD-63833']` -> **FAILED**: `reason = "EMDB_QC_SPACING_X_MISSING_UNIT_OBJ"`.
- **Coverage Anomaly Disclosure (`§329.1`)**: `gate1_card7_cohort_screen_v7.py` L2097–2102 requires `map.spacing.{x,y,z}` to be a JSON dict containing an explicit unit field (`{"valueOf_": ..., "units": "Å"}`). Failing with `EMDB_QC_SPACING_X_MISSING_UNIT_OBJ` on `1/1 (100%)` of live entries reaching EMDB QC indicates a live EMDB REST API v2 schema mismatch (where `spacing` fields are likely returned in a different JSON representation than the mocked unit dict), rather than a biological or map-resolution defect. This is disclosed as a **live online schema coverage anomaly**, NOT silently patched or retried under Pre-Lock `v1.3`.

## 5. Official Pre-Lock `v1.3` Disposition & Four-Part Provenance Disclosure

- **Track-1 Summary**: `N_entries_enrolled = 0`, `G_families_enrolled = 0`, `confirmatory_status = EMPTY_ESTIMAND`, `confirmatory_allowed = false`, `one_vote_per_family = true`, `zero_backfill_enforced = true`.
- **Gate 2 / Gate 3 / Gate 3C Status**: Permanently **SUSPENDED / NOT EXECUTED** under Pre-Lock `v1.3`. Any future redesign (`Card #7B` / `Pre-Lock v2.0`) addressing (i) live EMDB API v2 `spacing` schema compatibility, (ii) mathematically principled protein-entity-level homology exclusion/clustering (eliminating `UFAM_0001` whole-PDB multi-protein hub percolation), and/or (iii) scope expansion (`<= 1024`-token multi-chain `kP+mR` RNPs or explicit BA1 non-polymer handling) must be drafted and pre-locked as a separate protocol with explicit disclosure that `Pre-Lock v1.3` closed as `G = 0 (EMPTY_ESTIMAND)`.
