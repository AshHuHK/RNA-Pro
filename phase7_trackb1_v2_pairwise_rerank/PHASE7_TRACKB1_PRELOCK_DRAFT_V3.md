# Phase 7 Track B1 Pre-Lock Draft V3
## Same-Base Protenix-v2 RNP Pairwise Reranker (Hardened Offline Stage-0 Specification)

- **Document ID**: `PHASE7_TRACKB1_PRELOCK_DRAFT_V3`
- **Schema Version**: `phase7_trackb1_v3`
- **Registry Contract**: `dualtrack_registry_v3`
- **Status**: Pre-Lock Draft V3 (Offline Stage-0; pure-CPU contract, feature, model, and evaluator verification; zero real PDB/mmCIF access; zero sealed benchmark access; zero GPU or network operations)
- **Governing Directives**: `Codex #1 §451.5 / §453.4 / §455.1 / §455.3 / §455.4 / §455.5 / §457.1 / §457.3 #2 / §457.4`, `Codex #2 §279 / §281 / §283 / §285 (#2 & #4) / §287 (#1, #2 & #4)`
- **Supersedes**: `PHASE7_TRACKB1_PRELOCK_DRAFT_V2` (all V1 and V2 files remain frozen `0444 0:0` and 100% untouched)

---

## 1. B3 Resource & Scope Disclosure (Zero Extrapolation Boundary)

Track B1 enforces an explicit, non-negotiable separation of compute scope, model weights, and scientific claims:

| Track / Effort | Compute Environment | Base Weights | Weight Modification | Scope of Claims |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 7 Track B1 (this spec)** | Local `1× H800` (runtime inference; Stage-0 strictly pure-CPU) | Unmodified **`Raw protenix-v2.pt`** (training cutoff `2021-09-30`, SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`) | **ZERO weight changes** (frozen base checkpoint; inference-time pairwise linear reranker only) | Inference-time candidate selection gain over native `ConfidenceHead` on the exact same `Raw protenix-v2.pt` `S=10` pool |
| **Official `RNA-Pro V3` fine-tuning** | Remote unmounted `sais-bio` `2× H800` | Fine-tuned 3,500-step `RNA-Pro V3` | Full/adapter base-model weight updates on remote cluster | Separate remote track; not locally mounted and not executed here |

**Zero-Extrapolation Rule**:
1. No Track B1 result on unmodified `Raw protenix-v2.pt` may be extrapolated to claim performance of the remote `sais-bio` `2× H800` 3,500-step `RNA-Pro V3` fine-tuning run, nor may remote fine-tuning results be imported into Track B1.
2. Every blind candidate pool, `AttestedFailureRecord`, feature table, and enrolled roster ingested by Track B1 V3 MUST carry and cryptographically verify `base_checkpoint_sha256 == "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"`.

---

## 2. Complete Track A / Track B Firewall, Synchronized `dualtrack_registry_v3` Hard-Exclusion Matrix, & Conditional `H80` RNA-Rfam Consequence

Track B1 V3 is physically, logically, and cryptographically isolated from Track A (`Card #9`), from `H80` / `Card #5` / `Card #6`, and from every sealed benchmark:

1. **Physical & Logical Isolation**:
   - Dedicated workspace directory: `RFM_rnp_exec/phase7_trackb1_v2_pairwise_rerank/`.
   - Standalone fail-closed V3 implementation (`trackb1_contract_v3.py`, `trackb1_adapter_v3.py`, `trackb1_features_v3.py`, `trackb1_reranker_v3.py`, `trackb1_eval_v3.py`) with **zero imports** from legacy `contracts.py`, `io_adapters.py`, `cli.py`, `models.py`, `rfm_v3_provider.py`, `phase1b_ranking`, `protenix`, `torch`, or networking libraries.
   - Separate manifests, caches, random seeds, feature tables, fitted models, rosters, receipts, exposure ledger, and evaluation reports.
2. **Synchronized Hard-Exclusion Boundaries for BOTH `B_DEV` AND `B_TEST` (`dualtrack_registry_v3`)**:
   - Partitioning is governed exclusively by `dualtrack_registry_v3`, which builds the global conflict graph across ALL entries BEFORE date windowing or token-cap projection and assigns connected components atomically (never split).
   - **`H80`**, **`Card #5`**, and **`Card #6`** are synchronized as hard exclusion boundaries for **BOTH `B_DEV` AND `B_TEST`** (neither `B_DEV` nor `B_TEST` may contain or share a connected component with `H80`, `Card #5`, or `Card #6`).

| Partition / Panel | Temporal Window (ISO `YYYY-MM-DD`) | Track B1 Role | Hard-Exclusion & Disjointness Rule (`dualtrack_registry_v3`) |
| :--- | :--- | :--- | :--- |
| **`B_DEV` (`DEV`)** | `<= 2021-09-30` (on or before base cutoff) | Track B1 training & outer nested CV (`DEV_DEVELOPMENT_REPORT`) | Whole-component disjoint from `B_TEST`, **`H80`**, **`Card #5`**, **`Card #6`**, `A_DEV`, `A_TEST`, `QUARANTINED`, and ALL sealed benchmarks; dates `>= 2021-10-01` rejected fail-closed |
| **`B_TEST` (`TEST`)** | `[2021-10-01, 2025-06-30]` | Track B1 single-shot locked evaluation (`TEST_SINGLE_SHOT_LOCKED_EVAL`) | Whole-component disjoint from `B_DEV`, **`H80`**, **`Card #5`**, **`Card #6`**, `A_DEV`, `A_TEST`, `QUARANTINED`, and ALL sealed benchmarks; dates `< 2021-10-01` or `> 2025-06-30` rejected fail-closed |
| **`H80` / `Card #5` / `Card #6`** | Historical diagnostic / development panels | **HARD-EXCLUDED from BOTH `B_DEV` AND `B_TEST`** | Any entry or connected component overlapping `H80`, `Card #5`, or `Card #6` is hard-excluded from **BOTH** `B_DEV` and `B_TEST` and rejected fail-closed by marker & registry audit |
| **`A_DEV` & `A_TEST` (Track A / `Card #9`)** | `A_DEV <= 2021-09-30`; `A_TEST [2025-07-01, 2027-01-01]` | **HARD-EXCLUDED from Track B1** | Whole-component disjoint from `B_DEV` and `B_TEST`; zero data borrowing and zero cross-track feedback |
| **`QUARANTINED`** | Cross-window bridges, `> 2027-01-01`, invalid dates, or `UNKNOWN_UNPROVEN` / `CONFLICT` protection | **HARD-EXCLUDED from all clean splits** | Never enters `B_DEV` or `B_TEST` under any circumstance |
| **Sealed Benchmarks** (`Sealed71`, `f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `gate0b_official_private_vault_v7`) | Sealed / protected | **HARD-EXCLUDED from Track B1** | Zero access; any manifest, roster, pool, attested failure, or supervision referencing forbidden tags fails closed with `TrackB1LeakageError` |

3. **Explicit Conditional Consequence of Partial `H80` RNA-Rfam Provenance**:
   - **Explicit Protein vs. RNA-Rfam Separation**: In Card #8 `V1.9`, `H80` protein reference coverage is `80/80 COMPLETE`, whereas `H80` RNA-Rfam reference coverage is **`18/80 PARTIAL` (`62/80` missing)**. `H80` protein `80/80` coverage NEVER substitutes for or upgrades `H80` RNA-Rfam coverage.
   - **Conditional Pre-Lock Statement (Zero Claim That Real Registry Has Run)**: Stage-0 has NOT executed the real registry and makes NO empirical claim that the real cohort is empty. However, as an explicit logical consequence of the fail-closed quarantine rule, **if** the locked `H80` RNA-Rfam provenance remains `18/80` partial **and** `H80` RNA-Rfam is enforced as a hard RNA connected-component exclusion boundary for both `B_DEV` and `B_TEST` (so entries lacking proven non-overlap fail closed to `UNKNOWN_UNPROVEN` / `QUARANTINED`), **then** both Track B partitions (`B_DEV` and `B_TEST`) will have `0` admissible components and Track B1 MUST halt cleanly with **`STOP_AT_ADAPTER`** rather than relaxing disjointness or borrowing Track A / sealed data.
4. **Zero Cross-Track Feedback**:
   - No hyperparameters, feature normalizations, inclusion rules, error analyses, or model decisions may be transferred from Track A (`Card #9`) to Track B1 or from Track B1 to Track A.
5. **Exposure Ledger & Strict Single Unblinding (`TEST_SINGLE_SHOT_LOCKED_EVAL`)**:
   - Before any TEST supervision table is touched, Track B1 MUST freeze and SHA-256-lock: (a) the `EnrolledRoster` (`eval_mode = "TEST_SINGLE_SHOT_LOCKED_EVAL"`, embedding locked protocol fields `alpha`, `min_m`, `exact_max_m = 36`, `low_power_review_max_G = 9`), (b) the `AdapterPrecheckReceipt` (`precheck_status == "PASS"`), (c) the `LowPowerReviewReceipt` if `6 <= G_test <= 9`, (d) the fitted `B1_45` model artifact (`model_sha256`) with its `DevRefitReceipt`, and (e) the blind arm prediction bundles (`predictions_sha256`) and signed `ArmProvenanceReceipt`s computed in an unprivileged isolated child process (`nobody`, `65534:65534`) with OS kernel `EACCES` isolation from the supervision vault.
   - Unblinding `B_TEST` executes **strictly once** (`exposure_count == 1`), verified via an explicit `ExposureReceipt` (NEVER defaulted to `1`, idempotent on offline replay of the identical signed receipt). Any `TEST_SINGLE_SHOT_LOCKED_EVAL` invocation with `exposure_count != 1` fails closed (`TrackB1LeakageError`).

---

## 3. Strict Separation of Pre-Test `STOP_AT_ADAPTER`, `DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS`, & Post-Unblind Resolution

Track B1 V3 strictly separates **pre-test observable stopping**, **unmet confirmatory preconditions**, **mutually empty estimand**, and **post-unblinding statistical resolution**:

| Outcome Enum | Observation Stage | Exact Trigger Conditions | Allowed Actions / Prohibitions |
| :--- | :--- | :--- | :--- |
| **`STOP_AT_ADAPTER`** | **Strictly PRE-TEST observable** (before touching any TEST supervision) | (1) `G_test_planned == 0`; OR (2) `G_test_planned < max(6, min_m)` at locked confirmatory two-sided `alpha = 0.05` (`p_min >= 0.0625 > 0.05`); OR (3) non-locked confirmatory `alpha != 1/20`; OR (4) nested-CV every-fit infeasibility (`INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES`: ANY actual outer training fit, inner training fit, or full-DEV final-refit inner training fit has `G_fit_active < 2` active training families) | Halt cleanly BEFORE unblinding `B_TEST`; NEVER borrow Track A data, sealed benchmarks, or relax connected-component disjointness |
| **`READY_FOR_LOCKED_EVAL`** (`precheck_status = "PASS"`) | **Strictly PRE-TEST observable** | `G_test_planned >= 6`, `alpha == 1/20`, AND every actual outer/inner/final-refit fit has `G_fit_active >= 2`. Records `LOW_POWER_DOWNGRADE_REVIEW_REQUIRED` prospectively whenever `6 <= G_test_planned <= 9` | Proceed to SHA-256 freeze, pre-unblinding low-power review receipt (if `6 <= G_test_planned <= 9`), and single-shot unblinding |
| **`NO_ESTIMAND`** | Mutually empty planned split (`G == 0`) | Planned roster, pools, attested failures, predictions, and supervision are ALL mutually empty (`G == 0`) | Emit `status = "NO_ESTIMAND"` with no division or p-value inference; NEVER emit `NO_ESTIMAND` on empty/non-empty mismatch |
| **`DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS`** | Post-freeze evaluation on `TEST_SINGLE_SHOT_LOCKED_EVAL` | ANY of the 6 confirmatory preconditions fails or is omitted (missing or non-`PASS` `AdapterPrecheckReceipt`, missing `ExposureReceipt`, missing or `valid=False` `ExchangeabilityAttestation`, missing or `DOWNGRADE_DESCRIPTIVE` `LowPowerReviewReceipt` when `6 <= G_test <= 9`, missing or unlinked `ArmProvenanceReceipt` / `DevRefitReceipt`, or non-locked confirmatory protocol `alpha != 0.05` / `G < 6`) | Emit exact diagnostic bounds & envelope while forcing **`sole_primary_pass = False`** and `confirmatory_test_claim_allowed = False`; **NEVER defaults `exposure_count=1` or `exchangeability_valid=True`** |
| **`INSUFFICIENT_RESOLUTION_POST_UNBLIND`** | **Strictly POST-UNBLINDING** (all confirmatory preconditions met on `TEST`, or on `DEV`) | Post-unblinding exact worst-case non-zero independent family block count satisfies `m_wc < min_m` (`6` at `alpha = 0.05`) | Report exact `[L, H]` bounds, exact `m_wc`, `m_endpoint_actual`, and exact `p_wc`; **NEVER mislabel as `STOP_AT_ADAPTER`**; fails primary pass gate |
| **`RESOLVED`** | **Strictly POST-UNBLINDING** (all confirmatory preconditions met on `TEST`, or on `DEV`) | Post-unblinding `m_wc >= min_m` (`6` at `alpha = 0.05`) and `m_endpoint_actual <= exact_max_m (36)` | Evaluate sole primary statistical pass (`L > 0`, `m_wc >= 6`, `m_endpoint_actual <= 36`, `p_wc <= 0.05`) |

---

## 4. `AttestedFailureRecord` Disposition Table & Denominator `G` Preservation (`B77-82` / `B204-205`)

Track B1 V3 connects `B77-82` and `B204-205` via a dedicated, cryptographically verified **`AttestedFailureRecord`** (`target_id`, `family_id`, `partition`, `release_date`, `registry_id`, `base_checkpoint_sha256`, `failure_class`, `utility_disposition`, `provenance_sha256`, `record_sha256`) enrolled directly in `EnrolledRoster.attested_failures` and `SupervisionTable.attested_failures`. Targets with a proven failure preserve planned denominator `G` **WITHOUT being forced to fabricate a fake 10-slot pool or fake ranking**, while unattested missing pools, malformed short pools, and integrity corruption STILL fail closed with an immediate whole-run invalid halt.

| Anomaly / Failure Class | Representation | Exact Utility Disposition (`U_cand`, `U_base`) | Exact Pairwise Diff `delta` (`cand - base`) | Denominator `G` & Fabrication Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`ATTESTED_POOL_GEN_FAILURE`** | `AttestedFailureRecord` (signed `provenance_sha256`, bound in roster & supervision) | Exact **`0.0`** (`UNDELIVERED_PHYSICAL_FAILURE`) on both arms | Exact **`[0/1, 0/1]`** (`0.0`) | **PRESERVE `G`** — NO fake 10-slot pool and NO fake ranking required (supplying a pool or prediction for an attested-failure target raises `TrackB1IntegrityError`) |
| **`ATTESTED_UNDELIVERED_FAILURE`** | `AttestedFailureRecord` (signed `provenance_sha256`, bound in roster & supervision) | Exact **`0.0`** (`UNDELIVERED_PHYSICAL_FAILURE`) on both arms | Exact **`[0/1, 0/1]`** (`0.0`) | **PRESERVE `G`** — NO fake 10-slot pool and NO fake ranking required |
| **`ATTESTED_INFRA_UNKNOWN`** | `AttestedFailureRecord` (signed `provenance_sha256`, bound in roster & supervision) | Exact **`?`** (`UNKNOWN_UNMEASURED`, `[0/1, 1/1]`) on both arms | Exact **`[-1/1, +1/1]`** (**NEVER cancels** — unknown whether arms would select the same slot!) | **PRESERVE `G`** — NO fake 10-slot pool; contributes `0` to `m_wc` and widens `[L, H]` & `p_wc` conservatively |
| **Unattested `missing pool`** | Enrolled target absent from both `pools` and `attested_failures` | **Immediate whole-run invalid halt** (`TrackB1IntegrityError`) | None (run invalidated) | **PRESERVE `G`** — NEVER silently drop enrolled target |
| **Malformed `< 10 slots` / `> 10 slots` / duplicate slot** | Short or corrupted candidate pool (`S != 10`) | **Immediate whole-run invalid halt** (`TrackB1ContractError`) | None (run invalidated) | **PRESERVE `G`** — NEVER run formal `S=10` scoring on `S != 10` |
| **Slot-level `missing label`** | `UNKNOWN_UNMEASURED` slot inside valid `S=10` supervision | Exact **`?`** (`[0/1, 1/1]`, **ZERO fallback averaging**) | `[0/1, 0/1]` ONLY on identical `(target_id, slot_id, timepoint, delivery_event_id)` with zero arm override; else `[c_lo - b_hi, c_hi - b_lo]` | **PRESERVE `G`** — target & family remain in full planned denominator `G` |
| **Slot-level single-arm failure (`0.0` vs `?`)** | `arm_slot_status_overrides` / distinct `delivery_event_id` | Affected arm `0.0`, unaffected arm `u` or `?` | **`[-1/1, 0/1]`** or **`[0/1, +1/1]`** (NEVER cancels) | **PRESERVE `G`** |
| **`integrity corruption`** | Any SHA-256 mismatch, NaN/Inf, wrong checkpoint, illegal slot (`-1`, `>= 10`, duplicate), stale ordering, conflicting protocol override, or leakage key | **Immediate whole-run invalid halt** (`TrackB1IntegrityError` / `TrackB1LeakageError` / `TrackB1ContractError`) | None (run invalidated) | Whole run invalidated; zero results emitted |

---

## 5. Strict `S=10` Pool Specification, Sole Primary Scoring Timepoint, & Shared-`?` Cancellation Provenance

1. **Frozen Candidate Sampling Specification**: `sampling_spec == "C10_2xS5_200"` with strict cardinality `S = 10` contiguous slots `0..9`, identical `target_id` and `topology_sha256` across all 10 slots, verified per-slot `coords_sha256`, and verified `pool_manifest_sha256`.
2. **`S1` Diagnostic View Separation**: Single-slot inspection uses `extract_s1_diagnostic_view(...)` returning `S1DiagnosticView` tagged `eligible_for_formal_scoring = False`; formal extractors and scorers reject it fail-closed.
3. **SOLE Primary Scoring Timepoint**: **RAW shared-pool Top-1 delivery-inclusive `PR-DockQ` utility difference** `Delta_U_primary = U_RAW(B1_45) - U_RAW(B0_native)` with equal weight per planned family (`1/G`) and equal weight per planned target within each family (`1/n_f`).
4. **No Double-Counting (Algebraic Equivalence with Regret Reduction)**: On a fixed shared `S=10` pool with fixed oracle utility `U_max` and scale `[0, 1]`, regret reduction `R(B0_native) - R(B1_45)` is algebraically identical to `U(B1_45) - U(B0_native)` and counted **ONCE**.
5. **Secondary Decomposition**: Post-`LocalRel v3` (`scoring_timepoint = "LOCALREL_V3"`) requires explicit `LOCALREL_V3` predictions and arm provenance and is strictly secondary (`is_primary_timepoint = False`, `is_primary_comparison = False`).
6. **Strict Shared-`?` Cancellation Rule**: Comparing arm `B` vs. arm `A` on an `S=10` target `t`, shared `?` cancellation to exact `[0/1, 0/1]` is permitted **IF AND ONLY IF** both arms select the exact same `(target_id, slot_id, scoring_timepoint, delivery_event_id)` matching the bound supervision delivery event AND neither arm carries a single-side arm-status override. Independent post-processing runs (`LOCALREL_V3` arm-scoped delivery IDs), single-side arm failures (`0.0` vs `?`), and pool-level `ATTESTED_INFRA_UNKNOWN` **NEVER cancel**.

---

## 6. Sole Pre-Locked Primary Model, Nested-CV Every-Fit Feasibility (`G_fit_active` vs `G_dev_enrolled`), & Deterministic Refit

### 6.1 Model Roster (Same RAW `S=10` Shared Pool)

| Model ID | Role | Feature Set | Parameters | Provenance Requirement for Confirmatory `TEST` |
| :--- | :--- | :--- | :--- | :--- |
| **`B1_45`** | **SOLE Pre-Locked Primary** | 45 features (`19 native + 14 geometry + 12 consensus`; `10 RFM2D` OFF) | Linear Bradley-Terry `w in R^45` | Frozen `FittedLinearBTModel.model_sha256` + `DevRefitReceipt` + signed `ArmProvenanceReceipt` (`FROZEN_LEARNED_MODEL`) |
| `B0_native` | Primary Comparator | Native `ranking_score` | 0 learned | Signed `ArmProvenanceReceipt` (`SIGNED_DETERMINISTIC_BASELINE`) + exact `scores == native_ranking_scores` binding |
| `B0_phys` | Fixed Physical Comparator | Native `ranking_score` + fixed clash (`<= 0.005`) & O3'-P (`<= 0.05` when present) gate | 0 learned | Signed `ArmProvenanceReceipt` (`SIGNED_DETERMINISTIC_BASELINE`) recomputed from blind pool native/geom scores |
| `B1_19` | Secondary Ablation | 19 `native` features | Linear Bradley-Terry `w in R^19` | Diagnostic ablation only; ineligible for primary promotion |
| `B1_33` | Secondary Ablation | 33 `native + geometry` features | Linear Bradley-Terry `w in R^33` | Diagnostic ablation only; ineligible for primary promotion |

### 6.2 Distinct Family-Count Subscripts & Closing the `3 -> 2 -> 1` Nested-CV Trap (`B1.V3-2`)

Track B1 V3 uses strictly distinct subscripts so enrolled totals are NEVER conflated with per-fit active counts:
- **`G_dev_enrolled`**: total planned families in the `B_DEV` `EnrolledRoster` (including zero-valid-pair and attested-failure families).
- **`G_dev_active`**: subset of `B_DEV` families with `>= 1` strict ordered valid comparison pair (`u_i - u_j > 1e-12`).
- **`G_fit_active`**: active training families available to an **actual** model fit — specifically `G_outer_train_active(k)` for outer training fold `k`, `G_inner_train_active(k, j)` for inner training fold `(k, j)`, and `G_refit_inner_active(r)` for full-DEV final-refit inner fold `r`.
- **`G_test_planned`**: total planned families in the `B_TEST` `EnrolledRoster` (including `AttestedFailureRecord` families).

**Pre-Fit Nested-CV Every-Fit Feasibility Rule**:
1. **Why `G_dev_active >= 2` is NOT sufficient (`3 -> 2 -> 1` trap)**: With `K_outer = 3` and `K_inner = 2`, if `G_dev_active = 3`, each outer training set has `2` active families, which inner 2-fold CV splits into `[1, 1]`, leaving only **`G_fit_active = 1 < 2`** active family in every actual inner training fit! Similarly `G_dev_active = 4` yields outer train `[2, 3, 3]` -> inner fit `1`, and `G_dev_active = 5` yields outer train `[3, 3, 4]` -> inner split `[2, 1]` -> inner fit `1`! Only **`G_dev_active >= 6`** guarantees `G_fit_active >= 2` across EVERY actual outer and inner fit under `(K_outer = 3, K_inner = 2)`!
2. **Enforced Before Any Fitting**: Both `run_adapter_precheck` (`trackb1_adapter_v3.py`) and `run_outer_nested_cv` (`trackb1_reranker_v3.py`) invoke `simulate_nested_cv_feasibility(...)` BEFORE fitting ANY model, verifying that:
   - `min_k G_outer_train_active(k) >= 2`,
   - `min_{k,j} G_inner_train_active(k, j) >= 2`, AND
   - `min_r G_refit_inner_active(r) >= 2`.
   If ANY actual fit has `G_fit_active < 2`, execution halts cleanly with **`STOP_AT_ADAPTER (INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES)`** (`TrackB1InfeasibleTrainingError`). Likewise `fit_linear_bt_with_inner_cv` enforces `G_fit_active >= 2` in every inner training fold.
3. **Label-Blind Outer-Fold Freezing & Single Full-DEV Final Refit**:
   - Outer-fold assignments (`freeze_outer_fold_assignment`) are frozen **ONCE** from blind `enrolled_roster` family target counts and pre-locked `outer_seed = 700` (with **ZERO** dependence on held-out supervision labels) BEFORE any out-of-fold mutation invariance checks.
   - Inner-fold assignments inside each outer training fold use training-fold-internal active families ONLY (`inner_seed = 701 + 17 * fold_id`).
   - Full-DEV final `B1_45` refit (`fit_final_locked_b1_45`) executes a **single deterministic refit** via deterministic inner family-grouped CV with pre-locked seed (`inner_seed = 701`) and locked grid `Lambda = {0.01, 0.1, 1.0, 10.0}`, emitting a cryptographically signed **`DevRefitReceipt`** recording `dev_roster_sha256`, `dev_supervision_table_sha256`, `model_sha256`, `selected_l2`, `G_dev_enrolled`, `G_dev_active`, `min_inner_train_fit_active_families >= 2`, and `single_refit_verified = True`.
   - Zero multi-spec OOF winner selection (`multi_spec_oof_winner_selection_enabled = False`); deterministic candidate tie-break key `(-score, -nat_ranking_score, +slot_id)`.

---

## 7. Frozen 45-Feature Specification & Real Kernel `EACCES` Blind Isolation (`B1.V3-4`)

External `RFM2D` features (`10` features in legacy Phase 1b) are **strictly excluded**.

| Group | Count | Exact Column Order | Units & Missingness Handling |
| :--- | :---: | :--- | :--- |
| **Native (`nat_`)** | 19 | `nat_ranking_score`, `nat_ranking_rel_mean`, `nat_ranking_rel_max`, `nat_ranking_z`, `nat_ptm`, `nat_ptm_rel_mean`, `nat_iptm`, `nat_iptm_present`, `nat_iptm_rel_mean`, `nat_gpde`, `nat_gpde_rel_mean`, `nat_plddt`, `nat_plddt_rel_mean`, `nat_rna_plddt`, `nat_rna_plddt_present`, `nat_mean_pae`, `nat_mean_pae_present`, `nat_iface_pae`, `nat_iface_pae_present` | Mandatory finite `nat_ranking_score`; optional native heads carry explicit `*_present` indicators (`0` or `1`) and boolean `X_present` / `X_imputed_mask` matrices; absent values imputed to `0.0` (never NaN/Inf) |
| **Geometry (`geom_`)** | 14 | `geom_clash_lt2_per_atom`, `geom_clash_rel_mean`, `geom_clash_gt_0005`, `geom_clash_excess_0005`, `geom_clash_rna_lt2_per_atom`, `geom_o3p_bad_frac`, `geom_o3p_present`, `geom_o3p_mean_abs_dev`, `geom_o3p_rel_mean`, `geom_rna_rg`, `geom_rna_rg_abs_rel_dev`, `geom_rna_rg_signed_rel_dev`, `geom_log1p_n_rna_tokens`, `geom_is_rnp_or_mixed` | Reference-free heavy-atom steric clashes (`< 2.0 A`, non-neighbor), covalent `O3'-P` bond bounds `[1.45, 1.78] A` (ideal `1.607 A`, `geom_o3p_present=0` if absent), RNA `Rg` (`A`) and median-relative deviation |
| **Consensus (`cons_`)** | 12 | `cons_c1_lddt_mean`, `cons_c1_lddt_median`, `cons_c1_lddt_max`, `cons_c1_lddt_min`, `cons_c1_lddt_rel_mean`, `cons_rna_atom_lddt_mean`, `cons_rna_atom_lddt_median`, `cons_rna_atom_lddt_rel_mean`, `cons_iface_lddt_mean`, `cons_iface_present`, `cons_c1_rmsd_median`, `cons_c1_rmsd_rel_mean` | Computed strictly across all `S=10` slots (`9` peers per slot): symmetric C1' lDDT (`15 A`), RNA all-atom lDDT (`15 A`), RNA-protein interface lDDT (`15 A`), Kabsch C1' RMSD (`A`) |

**OS-Enforced Blind Isolation Proof (`B1.V3-4`)**:
1. **Fail-Closed Key Firewall & Equivalent-Copy Invariance**: `load_blind_target_pool_strict` recursively rejects any supervision, reference, label, delivery, oracle, or `rfm2d_` key; deterministic copy canonicalization ensures bit-exact permutation invariance.
2. **Real Unprivileged `nobody (65534:65534)` Kernel `EACCES` Isolation**: The anonymous supervision vault is created with `0700 0:0` (`supervision.json` `0400 0:0`) and the blind input directory with `0755 0:0` (`blind_pools.json` and `frozen_model.json` `0444 0:0`). When running as `root` (`os.geteuid() == 0`), the blind-scoring child subprocess runs as unprivileged `uid=65534, gid=65534` (`nobody`, `extra_groups=[]`) under strict `["-I", "-B"]` (`+ ["-O"]` if `not __debug__`) and `close_fds=True`, proving REAL OS kernel `PermissionError (errno.EACCES)` on attempting to list/read the supervision vault AND on attempting to mutate `0444` blind inputs, while producing bit-exact invariant outputs across supervision mutations. When invoked as a non-root caller, `os_uid_switch_status = "SKIPPED_NON_ROOT_CALLER"` is recorded cleanly while still verifying `0444` write-rejection (`errno.EACCES`) and separate-process label-mutation invariance.

---

## 8. Exact Hierarchical Pairwise Weighting (`Codex #1 §453.4` & `B163`)

Within every training fold, let `G_fit_active` be the count of active training families in that fit and `n_t(f)` the active targets in active family `f`:
1. **Valid Ordered Pairs**: Pair `(i, j)` (`i != j`) is valid iff both slots have observed finite RAW utilities (`DELIVERED` or `UNDELIVERED_PHYSICAL_FAILURE = 0.0`; `UNKNOWN_UNMEASURED` excluded) and `u_i - u_j > 1e-12`.
2. **Exact Hierarchical Weights**: `W_fam(f) = 1 / G_fit_active`, `W_tgt(t) = 1 / (G_fit_active * n_t(f))`, and antisymmetric positive (`y=1`, `z_i - z_j`) / negative (`y=0`, `z_j - z_i`) half-pair weights `w+ = w- = W_tgt(t) / (2 * n_vp(t))`.
3. **Explicit `B163` 2-Family Example**: Family 1 (2 active targets with `1` and `3` pairs) gets family weight `0.5` and target weights **`0.25, 0.25`**; Family 2 (sole active target with `45` pairs) gets family weight `0.5` and target weight **`0.5`**. Global mass invariants: `sum(W_fam) = 1.0`, `sum(w+) = 0.5`, `sum(w-) = 0.5` to within `1e-15`.
4. **Split-Scoped Zero-Valid-Pair & Attested-Failure Preservation**: Zero-valid-pair and attested-failure targets/families are explicitly audited in `PairwiseWeightAudit` and preserved strictly within their own split's planned denominator (`G_dev_enrolled` in `DEV`, `G_test_planned` in `TEST`).

---

## 9. Exact Fixed-Point Sign-Flip Envelope, Statistical Model Premise, & 6-Precondition Confirmatory Gate (`B1.V3-1` & `B1.V3-5`)

1. **Exact `FIXED_POINT_SCALE = 10**12` Quantization Rule (Distinguished from Exact Decimal Rationals)**:
   - Locked `float64` inputs `x` are mapped via exact round-half-to-even quantization **`round(Fraction(x) * 10**12) / 10**12`** onto the `10**-12` fixed-point rational lattice (`FIXED_POINT_SCALE = 10**12`), whereas pre-constructed `fractions.Fraction` inputs are preserved losslessly without re-quantization.
   - This fixed-point rational mapping is **distinct from arbitrary-denominator decimal rationals** (`Decimal` / `Fraction(str(x))`): it eliminates IEEE-754 binary-float drift at `1e-12` resolution, guarantees exact coordinatewise monotonicity on locked float inputs, and operates with exact **`tau_0 = 0`** and **`tau_tie = 0`** identically across the observed statistic, non-zero block count `m`, and all `2^m` sign-flip sums (ZERO adaptive tolerance).
2. **Exact Endpoint-Actual `m` Cap (`MAX_EXACT_SIGNFLIP_M = 36`)**:
   - Exact integer meet-in-the-middle evaluates all `2^m` configurations (`int64` when `sum(|q_f|) < 2^61`, else arbitrary-precision Python `int`).
   - Because `m_wc = count(d_f^L > 0 or d_f^H < 0)` can be strictly smaller than the number of non-zero blocks at the box corners when some families straddle zero, the exact cap `exact_max_m <= MAX_EXACT_SIGNFLIP_M = 36` is enforced on **`m_endpoint_actual = max(m_lower_endpoint, m_upper_endpoint)`** fail-closed (NEVER silently drops families).
3. **Monotonicity, Non-Strict `p_best <= p_wc`, `CONSERVATIVE_OUTER_BOUND`, & Continuous `[0, 1]` vs. Discrete Grid Caveat**:
   - For exact rational `d`, `sum_f sigma_f d_f >= sum_f d_f` iff `sum_{f: sigma_f = -1} d_f <= 0`, which is monotone non-increasing in every coordinate `d_f`.
   - Over the product box `B = prod_f [d_f^L, d_f^H]`, exact upper-tail p-value is maximized at `d^L` and minimized at `d^H`. On an all-positive box (`sum d^L > 0`), `p_two(d) = 2 * p_upper(d)` identically, guaranteeing **non-strict `p_best <= p_wc`** (equality holds whenever both corners achieve the same tail count — e.g., 6 equal positive vectors `(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)` vs `(0.5, 0.5, 0.5, 0.5, 0.5, 0.7)` or `Bvec.py` `(1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.2)` vs `0.7`, where BOTH `p_best` and `p_wc` equal exact `1/32`!). On a zero-crossing box (`sum d^L <= 0 <= sum d^H`), exact `p_wc = 1/1`.
   - **`CONSERVATIVE_OUTER_BOUND` Semantics & Non-Sufficiency of Distinct Event IDs**: Carrying distinct `delivery_event_id`s is necessary for non-cancellation, **NOT** by itself sufficient to prove that missing values can vary freely/independently across the Cartesian product box `B`. Whenever cross-family structural, deterministic, or experimental constraints restrict the true joint compatible set `S` to a non-product subset `S subseteq B` (or free Cartesian variation is not independently proven), the product-box envelope `[p_best(B), p_wc(B)]` is strictly a mathematically valid **`CONSERVATIVE_OUTER_BOUND`** enclosing `[p_best(S), p_wc(S)]` (not claimed tight).
   - **Continuous `[0, 1]` Completion vs. Discrete Grid Zero-Sum Caveat**: When `?` unknowns are completed over the **continuous interval `[0, 1]`**, the `10**-12` fixed-point quantization applies **ONLY to locked observed `float64` values**, and continuous convexity of `B` guarantees exact zero-sum attainability (`sum d* = 0`, `p_wc = 1/1`) whenever `sum d^L <= 0 <= sum d^H`. Conversely, if `?` unknowns are ALSO restricted to a **finite discrete grid** (whether the `10**-12` lattice or finite discrete `PR-DockQ` scores), a zero-crossing box does NOT automatically guarantee that an exact discrete joint zero sum is attainable; absent a separate proof of discrete joint zero-sum reachability, `p_wc(B)` serves strictly as a **conservative upper bound** (`CONSERVATIVE_OUTER_BOUND`).
4. **Independent Exchangeability / Symmetry Model Premise, Correlated-Block Locking, & Composite Non-Positive Null Justification**:
   - **Independent Model Premise (NOT Guaranteed by Shared Pool or Fixed Weights)**: Evaluating paired arms on the **same candidate pool with fixed weights and independent seeds does NOT by itself establish joint sign-flip symmetry** (e.g., an asymmetric zero-mean difference taking `+0.1` with probability `0.9` and `-0.9` with probability `0.1` yields all-positive `p = 1/32` with probability `0.9^6 = 0.531441`). Joint sign-flip symmetry of the `G` independent family differences `d_1, ..., d_G` about `0` under the sharp null MUST be established as an **independent model premise**; absent verified independent grounds, confirmatory inference is blocked and results remain strictly descriptive.
   - **Pre-Locked Correlated-Block Merging**: Any correlated targets/cliques MUST have their atomic merge unit and original family weights explicitly locked **BEFORE** unblinding; if whole-block merging into independent units cannot be guaranteed, downgrade directly to descriptive.
   - **Composite Non-Positive Null Justification**: Suppose the **composite non-positive null** holds: `d_f = mu_f + eps_f` with independent symmetric `eps_f` and common/componentwise non-positive shift `mu_f <= 0` for all `f` (reranker no better than baseline). By exact coordinatewise monotonicity of the upper-tail sign-flip p-value (`p_upper(d)` is non-increasing in every `d_f`), shifting any family downward (`mu_f <= 0`) stochastically increases `p_upper(d) >= p_upper(eps)`, so the rejection probability under `mu_f <= 0` is upper-bounded by the sharp zero-point null (`<= 0.025` directional positive at two-sided `alpha = 0.05`). Absent this location-shift symmetry premise, any positive result is strictly a conditional test against the sharp zero-point symmetry null only (or descriptive).
5. **Locked Protocol Binding in `EnrolledRoster` & Complete 6-Precondition Confirmatory Pass Gate (`B1.V3-1`)**:
   - Locked protocol parameters **`alpha` (`0.05`, exact `"1/20"`), `min_m` (`6`), `exact_max_m` (`36`), and `low_power_review_max_G` (`9`)** are cryptographically bound INSIDE `EnrolledRoster` (`enrolled_roster_sha256`) AND embedded in `PairwiseComparisonReport.deterministic_payload` (`report_sha256`). Changing `alpha` (`0.05` vs `0.10`) ALWAYS changes both `enrolled_roster_sha256` and `report_sha256`, and conflicting caller overrides raise `ValueError` (`TrackB1ContractError`).
   - On `TEST_SINGLE_SHOT_LOCKED_EVAL`, `evaluate_model_comparison` **NEVER defaults `exposure_count=1` or `exchangeability_valid=True`**. Confirmatory **`sole_primary_pass = True`** on `B1_45` vs. `B0_native` at `RAW` requires **ALL 6** verified receipts/conditions simultaneously (if ANY of 1-5 or locked protocol is missing, invalid, or False -> `sole_primary_pass = False` and `status = DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS`):
     1. **Verified `AdapterPrecheckReceipt`**: bound to `enrolled_roster_sha256`, `precheck_status == "PASS"`, `G_test_planned == G >= 6`, and nested-CV every-fit feasibility `>= 2` active training families (`min_outer >= 2`, `min_inner >= 2`, `min_refit >= 2`);
     2. **Verified `ExposureReceipt`**: explicit `exposure_count == 1` bound to `enrolled_roster_sha256`, `supervision_table_sha256`, and frozen arm `predictions_sha256` (idempotent on offline replay; `exposure_count != 1` on `TEST` raises `TrackB1LeakageError`);
     3. **Verified `ExchangeabilityAttestation`**: explicit `valid == True`, `registry_disjointness_verified == True`, `composite_nonpositive_null_justified == True`, documented `model_premise`, bound to `enrolled_roster_sha256`;
     4. **Verified `LowPowerReviewReceipt` (mandatory whenever `6 <= G_test <= 9`)**: pre-unblinding decision **`PROCEED_CONFIRMATORY`** vs **`DOWNGRADE_DESCRIPTIVE`** bound to `enrolled_roster_sha256`; if `6 <= G_test <= 9` and receipt is missing OR `DOWNGRADE_DESCRIPTIVE` OR `recorded_pre_unblinding == False` -> `sole_primary_pass = False`;
     5. **Frozen Model / Signed Whole-Arm Provenance Binding**: every learned arm (`B1_*`) bound via `ArmProvenanceReceipt` (`FROZEN_LEARNED_MODEL`) + `DevRefitReceipt` (`single_refit_verified == True`, `min_inner_train_fit_active_families >= 2`) + per-target `source_model_sha256 == model_sha256`; every baseline arm (`B0_native` / `B0_phys`) bound via `ArmProvenanceReceipt` (`SIGNED_DETERMINISTIC_BASELINE`) + `blind_pools_digest_sha256` + exact `scores == native_ranking_scores` on `B0_native` (blocking unlinked arbitrary score injections!);
     6. **Exact Statistical Pass**: `L > 0`, `m_wc >= min_m (6)`, `m_endpoint_actual <= exact_max_m (36)`, and exact rational `p_wc <= alpha (1/20 = 0.05)`.

---

## 10. Offline Stage-0 Gate 0 V3 Verification Checklist

`test_trackb1_stage0_gate0_v3.py` MUST achieve 100% PASS under BOTH `python -I -B` AND `python -O -I -B`:
1. Exact `§453.4` / `B163` hierarchical weighting + uncomputable inner-val fold logging + `B1.V3-2` `3 -> 2 -> 1` nested-CV every-fit feasibility stops (`G_dev_active = 0, 1, 2, 3, 4, 5` fail closed under `K_outer=3, K_inner=2`; `G_dev_active = 6` passes).
2. Blind label-swap invariance, 13 firewall probes, AND `B1.V3-4` real unprivileged `nobody (65534:65534)` kernel `EACCES` proof on `0700 0:0` supervision vault (`0400 0:0` file) and `0444 0:0` blind inputs (graceful `SKIPPED_NON_ROOT_CALLER` when invoked non-root).
3. Label-blind frozen outer-fold assignment (`freeze_outer_fold_assignment`) and out-of-fold mutation invariance (even collapsing held-out fold-0 to all-tied zero-valid-pair labels).
4. Same-`S=10` prefix recompute, 10-slot consensus dependence, `S1` separation, `run_adapter_precheck` receipts, AND `B1.V3-3` `AttestedFailureRecord` (`ATTESTED_POOL_GEN_FAILURE` -> `0.0`, `ATTESTED_UNDELIVERED_FAILURE` -> `0.0`, `ATTESTED_INFRA_UNKNOWN` -> `?` with `[-1, +1]`, unattested missing pool -> whole-run halt).
5. Contract violations + B1.1 hardened training-entrypoint negative regressions.
6. Equivalent-copy permutation invariance + deterministic tie-break key.
7. B1.3 exact zero-tolerance fixed-point `Bvec.py` envelope (`p_best <= p_wc`, `m_endpoint_actual` cap `<= 36`, `CONSERVATIVE_OUTER_BOUND`), B1.2 all 8 `Baudit.py` bypass regressions, AND `B1.V3-1` complete `Bcheck.py` 6-precondition regressions (`G=5` + `alpha=0.10`, `G=6` missing/`DOWNGRADE_DESCRIPTIVE` low-power receipt, missing exposure/exchangeability/precheck receipts, unlinked arbitrary scores, `0.05` vs `0.10` report SHA divergence, idempotent offline replay, shared-`?` provenance).
8. Static AST audit (`0 ast.Assert`, `0` banned imports, `THIS_DIR` in ALL 6 V3 `.py` files) + Markdown table audit (`0` column mismatches, `0` unescaped pipes in cells).
9. Cold-start bit-exact verification strictly under `2x` `-I -B` (`+ -O` when optimized) logging exact `sys.flags`, with any non-`-I` `PYTHONHASHSEED` pair gated cleanly behind explicit `--include-non-isolated-hashseed`.
