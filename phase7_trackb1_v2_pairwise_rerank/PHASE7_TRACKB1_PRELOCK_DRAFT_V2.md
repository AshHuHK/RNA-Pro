# Phase 7 Track B1 Pre-Lock Draft V2
## Same-Base Protenix-v2 RNP Pairwise Reranker (Hardened Offline Stage-0 Specification)

- **Document ID**: `PHASE7_TRACKB1_PRELOCK_DRAFT_V2`
- **Schema Version**: `phase7_trackb1_v2`
- **Registry Contract**: `dualtrack_registry_v2`
- **Status**: Pre-Lock Draft V2 (Offline Stage-0; pure-CPU contract, feature, model, and evaluator verification; zero real PDB/mmCIF access; zero sealed benchmark access; zero GPU or network operations)
- **Governing Directives**: `Codex #1 §451.5 / §453.4 / §455.1 / §455.3 / §455.4 / §455.5`, `Codex #2 §279 / §281 / §283 / §285 (#2 & #4)`
- **Supersedes**: `PHASE7_TRACKB1_PRELOCK_DRAFT_V1` (V1 files remain frozen and untouched)

---

## 1. B3 Resource & Scope Disclosure (Zero Extrapolation Boundary)

Track B1 enforces an explicit, non-negotiable separation of compute scope, model weights, and scientific claims:

| Track / Effort | Compute Environment | Base Weights | Weight Modification | Scope of Claims |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 7 Track B1 (this spec)** | Local `1× H800` (runtime inference; Stage-0 strictly pure-CPU) | Unmodified **`Raw protenix-v2.pt`** (training cutoff `2021-09-30`, SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`) | **ZERO weight changes** (frozen base checkpoint; inference-time pairwise linear reranker only) | Inference-time candidate selection gain over native `ConfidenceHead` on the exact same `Raw protenix-v2.pt` `S=10` pool |
| **Official `RNA-Pro V3` fine-tuning** | Remote unmounted `sais-bio` `2× H800` | Fine-tuned 3,500-step `RNA-Pro V3` | Full/adapter base-model weight updates on remote cluster | Separate remote track; not locally mounted and not executed here |

**Zero-Extrapolation Rule**:
1. No Track B1 result on unmodified `Raw protenix-v2.pt` may be extrapolated to claim performance of the remote `sais-bio` `2× H800` 3,500-step `RNA-Pro V3` fine-tuning run, nor may remote fine-tuning results be imported into Track B1.
2. Every blind candidate pool, feature table, and enrolled roster ingested by Track B1 V2 MUST carry and cryptographically verify `base_checkpoint_sha256 == "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"`.

---

## 2. Complete Track A / Track B Firewall, `dualtrack_registry_v2` Hard-Exclusion Matrix, Exposure Ledger, & Single Unblinding

Track B1 V2 is physically, logically, and cryptographically isolated from Track A (`Card #9`), from `H80` / Card #5 / Card #6, and from every sealed benchmark:

1. **Physical & Logical Isolation**:
   - Dedicated workspace directory: `RFM_rnp_exec/phase7_trackb1_v2_pairwise_rerank/`.
   - Standalone fail-closed V2 implementation (`trackb1_contract_v2.py`, `trackb1_adapter_v2.py`, `trackb1_features_v2.py`, `trackb1_reranker_v2.py`, `trackb1_eval_v2.py`) with **zero imports** from legacy `contracts.py`, `io_adapters.py`, `cli.py`, `models.py`, `rfm_v3_provider.py`, `phase1b_ranking`, `protenix`, `torch`, or networking libraries.
   - Separate manifests, caches, random seeds, feature tables, fitted models, rosters, exposure ledger, and evaluation reports.
2. **Whole-Connected-Component Binding to `dualtrack_registry_v2` & Partition Hard-Exclusion Matrix**:
   - Partitioning is governed exclusively by `dualtrack_registry_v2`, which builds the global conflict graph across ALL entries BEFORE date windowing or token-cap projection and assigns connected components atomically (never split).

| Partition / Panel | Temporal Window (ISO `YYYY-MM-DD`) | Track B1 Role | Hard-Exclusion & Disjointness Rule (`dualtrack_registry_v2`) |
| :--- | :--- | :--- | :--- |
| **`B_DEV` (`DEV`)** | `<= 2021-09-30` (on or before base cutoff) | Track B1 training & outer nested CV (`DEV_DEVELOPMENT_REPORT`) | Whole-component disjoint from `B_TEST`, `A_DEV`, `A_TEST`, `QUARANTINED`, and all sealed benchmarks; dates `>= 2021-10-01` rejected fail-closed |
| **`B_TEST` (`TEST`)** | `[2021-10-01, 2025-06-30]` | Track B1 single-shot locked evaluation (`TEST_SINGLE_SHOT_LOCKED_EVAL`) | Whole-component disjoint from `B_DEV`, `A_DEV`, `A_TEST`, `QUARANTINED`, **`H80`**, **Card #5**, **Card #6**, and ALL sealed benchmarks; dates `< 2021-10-01` or `> 2025-06-30` rejected fail-closed |
| **`H80` / Card #5 / Card #6** | Historical diagnostic / development panels | **HARD-EXCLUDED from `B_TEST`** | Any entry or connected component overlapping `H80`, Card #5, or Card #6 is hard-excluded from `B_TEST` and rejected fail-closed by marker & registry audit |
| **`A_DEV` & `A_TEST` (Track A / `Card #9`)** | `A_DEV <= 2021-09-30`; `A_TEST [2025-07-01, 2027-01-01]` | **HARD-EXCLUDED from Track B1** | Whole-component disjoint from `B_DEV` and `B_TEST`; zero data borrowing and zero cross-track feedback |
| **`QUARANTINED`** | Cross-window bridges, `> 2027-01-01`, invalid dates, or `UNKNOWN_UNPROVEN` / `CONFLICT` protection | **HARD-EXCLUDED from all clean splits** | Never enters `B_DEV` or `B_TEST` under any circumstance |
| **Sealed Benchmarks** (`Sealed71`, `f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `gate0b_official_private_vault_v7`) | Sealed / protected | **HARD-EXCLUDED from Track B1** | Zero access; any manifest, roster, pool, or supervision referencing forbidden tags fails closed with `TrackB1LeakageError` |

3. **Zero Cross-Track Feedback**:
   - No hyperparameters, feature normalizations, inclusion rules, error analyses, or model decisions may be transferred from Track A (`Card #9`) to Track B1 or from Track B1 to Track A.
4. **Exposure Ledger & Strict Single Unblinding (`TEST_SINGLE_SHOT_LOCKED_EVAL`)**:
   - Before any TEST supervision table is touched, Track B1 MUST freeze and SHA-256-lock: (a) the `EnrolledRoster` (`eval_mode = "TEST_SINGLE_SHOT_LOCKED_EVAL"`), (b) the fitted `B1_45` model artifact (`model_sha256`), and (c) the blind arm prediction bundles (`predictions_sha256`) computed in an isolated process with zero access to supervision files.
   - Unblinding `B_TEST` executes **strictly once** (`exposure_count == 1`), logged to an append-only exposure ledger recording `roster_sha256`, `model_sha256`, `predictions_sha256`, `supervision_table_sha256`, and `report_sha256`.
   - Any invocation of `TEST_SINGLE_SHOT_LOCKED_EVAL` with `exposure_count != 1` fails closed (`TrackB1LeakageError`); any subsequent re-evaluation voids confirmatory test status permanently.

---

## 3. Strict Separation of Pre-Test `STOP_AT_ADAPTER` vs. Post-Unblind `INSUFFICIENT_RESOLUTION_POST_UNBLIND`

Track B1 V2 strictly separates **pre-test observable stopping conditions** from **post-unblinding statistical resolution outcomes**:

| Outcome Enum | Observation Stage | Exact Trigger Conditions | Allowed Actions / Prohibitions |
| :--- | :--- | :--- | :--- |
| **`STOP_AT_ADAPTER`** | **Strictly PRE-TEST observable** (before touching any TEST supervision!) | (1) `G_test == 0` planned TEST families; OR (2) known maximum possible independent TEST family blocks `G_test < 6` at two-sided `alpha = 0.05` (since `m_wc <= G_test < 6` guarantees `p_min >= 0.0625 > 0.05`); OR (3) Dev CV infeasible (`G_dev_active < 2` active DEV training families, or any outer/inner training fold with `0` active training families) | Halt cleanly BEFORE unblinding `B_TEST`; NEVER borrow Track A data, sealed benchmarks, or relax connected-component disjointness |
| **`READY_FOR_LOCKED_EVAL`** | **Strictly PRE-TEST observable** | `G_test >= 6` AND Dev CV feasible (`G_dev_active >= 2`). Additionally records `power_review_flag = "LOW_POWER_DOWNGRADE_REVIEW_REQUIRED"` prospectively whenever `6 <= G_test <= 9` (minimal resolution regime) | Proceed to SHA-256 freeze and single-shot unblinding; honor pre-test low-power downgrade review prospectively |
| **`NO_ESTIMAND`** | Mutually empty planned split (`G == 0`) | Planned roster, pools, predictions, and supervision are ALL mutually empty (`G == 0`) | Emit `status = "NO_ESTIMAND"` with no division or p-value inference; NEVER emit `NO_ESTIMAND` when predictions are non-empty and supervision is empty (or vice versa) |
| **`INSUFFICIENT_RESOLUTION_POST_UNBLIND`** | **Strictly POST-UNBLINDING** (`G_test >= 6` pre-test, evaluated after unblinding) | Post-unblinding exact worst-case non-zero independent family block count satisfies `m_wc < 6` at two-sided `alpha = 0.05` (e.g., due to shared Top-1 ties or `?` intervals straddling zero) | Report exact `[L, H]` bounds, exact `m_wc`, and exact `p_wc`; **NEVER mislabel as `STOP_AT_ADAPTER`**; fails primary pass gate |
| **`RESOLVED`** | **Strictly POST-UNBLINDING** | Post-unblinding `m_wc >= 6` (exact resolution floor met across ALL compatible completions) | Evaluate sole primary pass gate (`L > 0`, `m_wc >= 6`, `p_wc <= 0.05`, exchangeability/applicability gate) |

---

## 4. Strict Separation of Malformed-Pool Rejection vs. Statistical Denominator `G` Preservation

Track B1 V2 strictly separates **rejecting malformed/corrupted artifacts** from **preserving the full pre-locked statistical denominator `G`**. Enrolled targets and families are **NEVER silently deleted to fabricate a clean sample**.

| Anomaly Class | Stage / Cause | Exact Disposition (`0`, `?`, or Whole-Run Invalid Halt) | Denominator `G` Rule |
| :--- | :--- | :--- | :--- |
| **`missing pool`** | Enrolled target lacks a delivered `S=10` candidate pool | If caused by incomplete ingestion / artifact loss pre-unblinding: **whole-run invalid halt** (re-ingest before unblinding). If verified provable solver physical failure under locked run producing zero valid structures: exact **`0.0`** (`UNDELIVERED_PHYSICAL_FAILURE`) on the affected target | **PRESERVE `G`** — NEVER drop enrolled target from planned denominator |
| **`< 10 slots`** | Malformed/short candidate pool (`S != 10`), missing slot, or duplicate slot index | **Reject malformed pool -> whole-run invalid halt** (`TrackB1ContractError`) before unblinding; NEVER run formal `S=10` consensus or scoring on `S < 10` | **PRESERVE `G`** — NEVER drop the malformed target to shrink `G` |
| **`missing label`** | Unmeasured / unscored dedicated RNP `PR-DockQ` on a candidate slot | Exact **`?` (`UNKNOWN_UNMEASURED`)** with exact joint compatible interval `[0, 1]` (**ZERO fallback averaging** with RNA-only or alternative metrics) | **PRESERVE `G`** — target & family remain in full planned denominator `G` |
| **`solver no-slot`** | Solver/arm produces no physically valid deliverable candidate (provable physical failure) | Exact **`0.0`** (`UNDELIVERED_PHYSICAL_FAILURE`); distinct arm-level failure NEVER cancels against the other arm's `?` | **PRESERVE `G`** — scored as exact `0.0` in full planned denominator `G` |
| **`infra fault`** | Transient compute / I/O / OOM / timeout crash during inference or post-processing | Pre-unblinding: **whole-run invalid halt** (fix and re-run deterministically prior to unblinding). Post-unblinding unrecoverable single-side/measurement fault: **`?` (`UNKNOWN_UNMEASURED`)** with distinct arm `delivery_event_id` (NEVER silently mapped to `0.0`, NEVER canceled against the other arm) | **PRESERVE `G`** — target & family remain in full planned denominator `G` |
| **`integrity corruption`** | SHA-256 mismatch (`coords`, `topology`, `pool_manifest`, `feature_table`, `prediction`, `predictions`, `supervision`, `table`, `roster`), NaN/Inf, wrong checkpoint, negative/invalid slot (`-1`, out-of-range, duplicate), stale ordering, wrong partition, or leakage key | **Immediate whole-run invalid halt** (`TrackB1IntegrityError` / `TrackB1LeakageError`); zero partial reporting permitted | Whole run invalidated; zero results emitted |

---

## 5. Strict `S=10` Pool Specification, Sole Primary Scoring Timepoint, & Shared-`?` Cancellation Provenance

1. **Frozen Candidate Sampling Specification**:
   - `sampling_spec == "C10_2xS5_200"` with strict cardinality `S = 10` contiguous slots `0..9`, zero missing slots, zero duplicate slots, identical `target_id` and `topology_sha256` across all 10 slots, verified per-slot `coords_sha256`, and verified `pool_manifest_sha256`.
2. **`S1` Diagnostic View Separation**:
   - Single-slot (`S=1`, default `slot_id=0`) inspection uses `extract_s1_diagnostic_view(...)` returning `S1DiagnosticView` tagged `eligible_for_formal_scoring = False`. Passing `S1DiagnosticView` into formal feature extraction or scoring raises `TrackB1ContractError`.
3. **SOLE Primary Scoring Timepoint**:
   - **RAW shared-pool Top-1 delivery-inclusive `PR-DockQ` utility difference**:
     $$\Delta U_{\text{primary}} = U_{\text{RAW}}(\mathrm{B1\_45}) - U_{\text{RAW}}(\mathrm{B0\_native})$$
     evaluated on the exact same `S=10` RAW candidate pool with equal weight per planned family (`1/G`) and equal weight per planned target within each family (`1/n_f`).
4. **No Double-Counting (Algebraic Equivalence with Regret Reduction)**:
   - On a fixed shared `S=10` pool with fixed oracle utility $U_{\max}$ and scale $[0, 1]$, policy regret is $R(\pi) = U_{\max} - U(\pi)$, so $R(\mathrm{B0\_native}) - R(\mathrm{B1\_45}) \equiv U(\mathrm{B1\_45}) - U(\mathrm{B0\_native}) = \Delta U_{\text{primary}}$ is algebraically identical and counted **ONCE**.
5. **Secondary Decomposition**:
   - Post-`LocalRel v3` (`scoring_timepoint = "LOCALREL_V3"`) requires explicit `LOCALREL_V3` predictions (never silently reusing `RAW` predictions) and is strictly secondary (`is_primary_timepoint = False`, `is_primary_comparison = False`).
6. **Strict Shared-`?` Cancellation Rule**:
   - Comparing arm $B$ vs. arm $A$ on target $t$, shared `?` cancellation to exact $[0, 0]$ is permitted **IF AND ONLY IF** both arms select the exact same `(target_id, slot_id, scoring_timepoint, delivery_event_id)` AND neither arm carries a single-side arm-status override (`arm_slot_status_overrides`).
   - Independent post-processing runs (e.g., per-arm `LocalRel v3` with distinct `delivery_event_id`s) or single-side arm failures (`0.0` vs. `?`) **NEVER cancel**, yielding exact conservative bounds `[-1, +1]`, `[-1, 0]`, or `[0, +1]` respectively.

---

## 6. Sole Pre-Locked Primary Model, Hardened Training Protocol, & CV Rules

### 6.1 Model Roster (Same RAW `S=10` Shared Pool)

| Model ID | Role | Feature Set | Parameters | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`B1_45`** | **SOLE Pre-Locked Primary** | 45 features (`19 native + 14 geometry + 12 consensus`; `10 RFM2D` OFF) | Linear Bradley-Terry `w in R^45` | Antisymmetric L2-regularized pairwise logistic model |
| `B0_native` | Primary Comparator | Native `ranking_score` | 0 learned | Native `Raw protenix-v2.pt` `ConfidenceHead` Top-1 with deterministic tie-break |
| `B0_phys` | Fixed Physical Comparator | Native `ranking_score` + fixed clash (`<= 0.005`) & O3'-P (`<= 0.05` when present) gate | 0 learned | Fixed physical filter + native score + deterministic tie-break |
| `B1_19` | Secondary Ablation | 19 `native` features | Linear Bradley-Terry `w in R^19` | Diagnostic ablation only; ineligible for primary promotion |
| `B1_33` | Secondary Ablation | 33 `native + geometry` features | Linear Bradley-Terry `w in R^33` | Diagnostic ablation only; ineligible for primary promotion |

### 6.2 Hardened Training Entrypoints & Cryptographic Roster Binding

**EVERY reachable training, standardizer, pairwise-dataset, inner-CV, outer-CV, and final-fitting entrypoint** (`fit_fold_standardizer`, `build_hierarchical_pairwise_dataset`, `fit_linear_bt_with_inner_cv`, `run_outer_nested_cv`, `fit_final_locked_b1_45`) MUST fail closed unless ALL of the following pass:
1. `partition == "DEV"`, `enrolled_roster.eval_mode == "DEV_DEVELOPMENT_REPORT"`, and EVERY target's verified ISO release date satisfies `<= 2021-09-30` (rejects ALL `TEST` inputs even on direct inner-fit calls).
2. Strictly unique `target_id`s across all inputs (rejects duplicate targets).
3. Whole-family fold integrity against `enrolled_roster` (zero family split across train/val folds; every family present in a training fold MUST include ALL enrolled targets of that family).
4. Mandatory same-roster cryptographic binding across blind pools, feature tables, and supervision records: every target's `pool_manifest_sha256`, per-slot `coords_sha256` (`0..9`), recomputed `feature_table_sha256`, recomputed `supervision_sha256`, and `supervision_table.table_sha256 == enrolled_roster.expected_supervision_table_sha256` MUST match identically (rejects same-ID mismatched-pool DEV labels and stale digests).

### 6.3 Training Feasibility, Fold Assignment, Cross-Fold Aggregation, & Stop / Tie Rules

1. **Zero Multi-Spec OOF Winner Selection**: `B1_45` is locked a priori as sole primary (`multi_spec_oof_winner_selection_enabled = False`).
2. **Minimum Active Training Families & Zero-Active Stop Rule**:
   - Let $G_{\text{active}}$ be the number of training families with at least 1 strict ordered valid comparison pair (`u_i - u_j > 1e-12`).
   - Pre-locked minimum active training families: `MIN_ACTIVE_TRAIN_FAMILIES = 2`.
   - If `G_active == 0` in ANY fitting call or ANY training fold: **STOP fail-closed** (`TrackB1InfeasibleTrainingError`, `STOP_AT_ADAPTER`) — NEVER emit a silent zero-weight model!
   - If `G_active < 2` for nested CV / inner CV: **STOP fail-closed** (`TrackB1InfeasibleTrainingError`, `STOP_AT_ADAPTER`, Dev CV infeasible).
3. **Outer & Inner Family-Grouped Fold Counts & Deterministic Assignment**:
   - Outer CV (DEV estimate only): $K_{\text{out}} = \min(5, G_{\text{dev,total}})$ (`n_outer_folds = 5` default, `outer_seed = 700`).
   - Inner CV (hyperparameter selection inside each outer training fold): $K_{\text{in}} = \min(5, G_{\text{tr,total}})$ (`inner_n_folds = 5` default, `inner_seed = 701 + 17 * fold_id`).
   - Deterministic balanced greedy assignment (`make_family_grouped_folds`): orders **active families first** (by descending target count, tie-breaking by `SHA-256(f"{seed}|{family_id}")`), assigning each to the fold with fewest active families (then fewest targets, fewest total families, smallest fold index), then assigns zero-valid-pair families by fewest targets/families/fold index. Guarantees zero family splits and maximizes active training families in every fold; if any inner training fold still has `0` active training families, fail closed (`STOP_AT_ADAPTER`).
4. **Fold-Internal Preprocessing**: `FoldStandardizer` (`robust_median_iqr` default; binary indicator columns fixed at `loc=0, scale=1`) is fit strictly inside each training fold on verified DEV tables only.
5. **Inner-CV Grid, Aggregation, & Uncomputable Validation Loss Tie Rules**:
   - Pre-locked grid: $\Lambda_{\text{locked}} = \{0.01,\ 0.1,\ 1.0,\ 10.0\}$.
   - Criterion 1 (primary): **family-equal pooled OOF conservative Top-1 RAW utility** across ALL $G_{\text{tr,total}}$ training families (each family weighted identically by $1 / G_{\text{tr,total}}$, treating `?` conservatively as `0.0` inside inner validation — NOT unweighted average of unequal fold averages).
   - Criterion 2 (tie-breaker): mean inner-validation hierarchical pairwise logistic loss averaged **strictly over inner validation folds with at least 1 valid ordered pair** (`D_va.shape[0] > 0`). Folds with `0` valid pairs are logged in `n_uncomputable_val_loss_folds` and NEVER imputed as `0.0`. If ALL inner validation folds are uncomputable (`0` computable folds), `mean_computable_inner_pairwise_logloss = None` and selection skips cleanly to Criterion 3.
   - Criterion 3 (final deterministic tie-breaker): **largest $\lambda \in \Lambda_{\text{locked}}$** (strongest conservative L2 shrinkage on exact ties).
6. **Outer Cross-Fold Aggregation**:
   - Outer CV aggregates by assembling the unique held-out outer-fold prediction for every DEV target into a complete `ModelPredictionBundle` and evaluating it once on the full DEV planned denominator $G_{\text{dev}}$ via `evaluate_model_comparison(..., enrolled_roster=dev_roster)` (exact $1 / G_{\text{dev}}$ family weight — NOT unweighted mean of fold means).
7. **Deterministic Candidate Tie-Break Key**:
   - Across all models: `(-score, -nat_ranking_score, +slot_id)`, i.e. `(score_desc, native_score_desc, slot_id_asc)`.

---

## 7. Frozen 45-Feature Specification & Separate-Process Blind Isolation

External `RFM2D` features (`10` features in legacy Phase 1b) are **strictly excluded**.

| Group | Count | Exact Column Order | Units & Missingness Handling |
| :--- | :---: | :--- | :--- |
| **Native (`nat_`)** | 19 | `nat_ranking_score`, `nat_ranking_rel_mean`, `nat_ranking_rel_max`, `nat_ranking_z`, `nat_ptm`, `nat_ptm_rel_mean`, `nat_iptm`, `nat_iptm_present`, `nat_iptm_rel_mean`, `nat_gpde`, `nat_gpde_rel_mean`, `nat_plddt`, `nat_plddt_rel_mean`, `nat_rna_plddt`, `nat_rna_plddt_present`, `nat_mean_pae`, `nat_mean_pae_present`, `nat_iface_pae`, `nat_iface_pae_present` | Mandatory finite `nat_ranking_score`; optional native heads carry explicit `*_present` indicators (`0` or `1`) and boolean `X_present` / `X_imputed_mask` matrices; absent values imputed to `0.0` (never NaN/Inf) |
| **Geometry (`geom_`)** | 14 | `geom_clash_lt2_per_atom`, `geom_clash_rel_mean`, `geom_clash_gt_0005`, `geom_clash_excess_0005`, `geom_clash_rna_lt2_per_atom`, `geom_o3p_bad_frac`, `geom_o3p_present`, `geom_o3p_mean_abs_dev`, `geom_o3p_rel_mean`, `geom_rna_rg`, `geom_rna_rg_abs_rel_dev`, `geom_rna_rg_signed_rel_dev`, `geom_log1p_n_rna_tokens`, `geom_is_rnp_or_mixed` | Reference-free heavy-atom steric clashes (`< 2.0 A`, non-neighbor), covalent `O3'-P` bond bounds `[1.45, 1.78] A` (ideal `1.607 A`, `geom_o3p_present=0` if absent), RNA `Rg` (`A`) and median-relative deviation |
| **Consensus (`cons_`)** | 12 | `cons_c1_lddt_mean`, `cons_c1_lddt_median`, `cons_c1_lddt_max`, `cons_c1_lddt_min`, `cons_c1_lddt_rel_mean`, `cons_rna_atom_lddt_mean`, `cons_rna_atom_lddt_median`, `cons_rna_atom_lddt_rel_mean`, `cons_iface_lddt_mean`, `cons_iface_present`, `cons_c1_rmsd_median`, `cons_c1_rmsd_rel_mean` | Computed strictly across all `S=10` slots (`9` peers per slot): symmetric C1' lDDT (`15 A`), RNA all-atom lDDT (`15 A`), RNA-protein interface lDDT (`15 A`), Kabsch C1' RMSD (`A`) |

**Blind Isolation Guarantees**:
1. **Fail-Closed Key Firewall**: `load_blind_target_pool_strict` recursively rejects any supervision, reference, label, delivery, oracle, or `rfm2d_` key (`TrackB1LeakageError`).
2. **Equivalent-Copy Permutation Invariance**: Deterministic chain canonicalization (`token_entity_id`) + symmetry-aware multi-copy matching guarantees bit-exact identical features and rankings under copy permutation.
3. **Separate-Process Blind Scoring Isolation**: Formal blind feature extraction + scoring runs inside an isolated child subprocess (`python -I -B`, `close_fds=True`) whose workspace contains ONLY read-only blind pools and frozen model JSON (ZERO supervision files present); mutating the external supervision vault leaves blind outputs bit-exact identical.

---

## 8. Exact Hierarchical Pairwise Weighting (`Codex #1 §453.4` & `B163` Clarification)

Within every training fold:
1. **Valid Ordered Pairs**: For target $t$, pair $(i, j)$ ($i \ne j$) is valid iff both slots $i$ and $j$ have observed finite RAW utilities (`DELIVERED` or `UNDELIVERED_PHYSICAL_FAILURE = 0.0`; `UNKNOWN_UNMEASURED` excluded from training pairs) and $u_i - u_j > 10^{-12}$.
2. **Exact Hierarchical Weights**: With $G_{\text{active}}$ active families and $n_t(f)$ active targets in active family $f$:
   - Active family weight: $W_{\text{fam}}(f) = \frac{1}{G_{\text{active}}}$.
   - Active target weight: $W_{\text{tgt}}(t) = \frac{1}{G_{\text{active}} \cdot n_t(f)}$.
   - Antisymmetric positive ($y=1$, $d^+ = z_i - z_j$) and negative ($y=0$, $d^- = z_j - z_i$) row weights: $w^+_{ij} = w^-_{ij} = \frac{W_{\text{tgt}}(t)}{2 \cdot n_{\text{vp}}(t)}$.
3. **Explicit `B163` 2-Family Weighting Example**:
   - **Family 1** (2 active targets: Target 1A with `1` valid ordered pair, Target 1B with `3` valid ordered pairs): family weight = **`0.5`**, target weights = **`0.25, 0.25`** (positive/negative half-mass `0.125 / 0.125` per target).
   - **Family 2** (sole active target: Target 2A with `45` valid ordered pairs): family weight = **`0.5`**, target weight = **`0.5`** for the sole target in Family 2 (positive/negative half-mass `0.25 / 0.25`).
   - Global mass invariants: $\sum W_{\text{fam}} = 1.0$, $\sum w^+ = 0.5$, $\sum w^- = 0.5$ to within `1e-15`.
4. **Split-Scoped Zero-Valid-Pair Denominator Preservation**:
   - Zero-valid-pair targets and families are explicitly counted in `PairwiseWeightAudit` during training and **preserved strictly within their own split's planned denominator** (`G_dev` in `DEV_DEVELOPMENT_REPORT`; `G_test` in `TEST_SINGLE_SHOT_LOCKED_EVAL`) — NEVER counting DEV families inside TEST or vice versa.

---

## 9. Exact Zero-Tolerance Fixed-Point Sign-Flip Envelope & Sole Primary Pass Gate (`Codex #1 §455.5` & `Codex #2 §285 #2`)

1. **Exact Fixed-Point Representation (`tau_0 = 0`, `tau_tie = 0`)**:
   - All locked utility values and family differences are represented in exact integer / `fractions.Fraction` fixed-point arithmetic at `FIXED_POINT_SCALE = 10**12` (exact round-half-to-even quantization for locked float inputs; lossless `Fraction` arithmetic for family averages and common-denominator integer clearing).
   - **ZERO completion-dependent adaptive tolerance**: `tau_0 = 0` and `tau_tie = 0` identically across the observed sum $T_{\text{obs}}$, non-zero block count $m = \text{count}(d_f \ne 0)$, and all $2^m$ sign-flip sums.
2. **Exact Enumeration Cap (`MAX_EXACT_SIGNFLIP_M = 36`)**:
   - Exact $2^m$ evaluation uses exact integer meet-in-the-middle (`2^{m//2}` + `2^{m - m//2}` signed sums; overflow-guarded exact `int64` when $\sum |q_f| < 2^{61}$, else exact arbitrary-precision Python `int`).
   - Above `m_max = 36`, evaluation fails closed with `TrackB1ContractError` (NEVER silently drops families or substitutes unrequested Monte Carlo approximations).
3. **Exact Monotonicity Theorem (Monotone Non-Increasing, Zero Tolerance)**:
   - For exact integer/rational $d = (d_1, \dots, d_G)$ and any sign vector $\sigma \in \{-1, +1\}^G$:
     $$\sum_{f=1}^G \sigma_f d_f \ge \sum_{f=1}^G d_f \iff \sum_{f:\ \sigma_f = -1} d_f \le 0,$$
     whose indicator is **monotone non-increasing** in every coordinate $d_f$.
   - Consequently, over the compatible product box $\mathcal{B} = \prod_{f=1}^G [d_f^L, d_f^H]$:
     - Exact upper-tail p-value is maximized at $d^L$ and minimized at $d^H$.
     - On a positive product box ($\sum_f d_f^L > 0$), $p_{\text{two}}(d) \equiv 2 \cdot p_{\text{upper}}(d)$ identically for every $d \in \mathcal{B}$, so exact worst-case two-sided p-value is provably achieved at $d^L$ and exact best-case at $d^H$, guaranteeing $p_{\text{best}} \le p_{\text{worst}}$ ALWAYS.
     - On a negative product box ($\sum_f d_f^H < 0$), exact worst-case is at $d^H$ and exact best-case at $d^L$.
     - On a zero-crossing box ($\sum_f d_f^L \le 0 \le \sum_f d_f^H$), zero sum is compatible so exact $p_{\text{wc}} = 1.0$ and exact $p_{\text{best}} = \min(p_{\text{two}}(d^L), p_{\text{two}}(d^H))$.
   - Exact worst-case non-zero block count is $m_{\text{wc}} = \text{count}(d_f^L > 0 \text{ or } d_f^H < 0)$.
4. **Hardened Evaluation Binding (`trackb1_eval_v2.py`)**:
   - Requires a verified pre-locked `EnrolledRoster` (`eval_mode`, partition window, `expected_supervision_table_sha256`, per-target `pool_manifest_sha256`, per-slot `coords_sha256` 0..9).
   - Recomputes exact score ordering, validates every target's `ranked_slot_ids` is an exact permutation of `[0,1,2,3,4,5,6,7,8,9]` (rejecting `-1`, duplicates, out-of-range, missing slots), verifies `top1_slot_id == ranked_slot_ids[0]`, verifies per-target `prediction_sha256` and arm-level `predictions_sha256`, and cross-binds BOTH arms to `SupervisionTable` AND `EnrolledRoster`.
5. **Explicit Inference-Validity Gate & SOLE Primary Pass Condition**:
   - Track B1 achieves a primary confirmatory pass on `B_TEST` **IF AND ONLY IF ALL** of the following hold simultaneously on `B1_45` vs. `B0_native` at `RAW`:
     1. `eval_mode == "TEST_SINGLE_SHOT_LOCKED_EVAL"` with `exposure_count == 1` (single unblinding logged in exposure ledger);
     2. **Exchangeability & Applicability Gate**: whole-connected-component disjointness verified under `dualtrack_registry_v2` (zero `H80`/Card #5/Card #6/Track A/sealed overlap), zero integrity or leakage faults, and symmetric sign-flip exchangeability across independent family blocks under the null;
     3. **Pre-Test Power / Downgrade Review**: `G_test >= 6` verified pre-test (else halted via `STOP_AT_ADAPTER`), with explicit prospective low-power downgrade review recorded if `6 <= G_test <= 9`;
     4. Exact lower bound **`L > 0`** (`delta_utility_L_exact > 0`);
     5. Exact worst-case non-zero block count **`m_wc >= 6`** (`status == "RESOLVED"`, NOT `INSUFFICIENT_RESOLUTION_POST_UNBLIND`);
     6. Exact worst-case compatible two-sided p-value **`p_wc <= 0.05`** (exact rational comparison `<= 1/20`).

---

## 10. Offline Stage-0 Gate 0 V2 Verification Checklist

Before any Stage-1 real data touch or SHA-256 pre-lock freeze, `test_trackb1_stage0_gate0_v2.py` MUST achieve 100% PASS under BOTH `python -I -B` AND `python -O -I -B` across all verification gates:
1. Exact `§453.4` / `B163` 2-family hierarchical weighting proof (`(1, 3)` vs `(45)` pairs; `0.5 / 0.5` family mass; `0.25, 0.25` in Family 1 and `0.5` in Family 2; `< 1e-15` pos/neg half-mass balance) plus zero-valid-pair logging.
2. Blind inference label-swap invariance, fail-closed supervision/reference key rejection, AND **real separate-process isolation proof** (`python -I -B`, `close_fds=True`, isolated read-only workspace containing ONLY blind pools & frozen `B1_45` JSON, ZERO supervision files present, bit-exact invariant to external supervision vault mutation).
3. Out-of-fold mutation invariance (legitimately recomputed held-out pool/features/supervision/roster; fold-0 standardizer, selected `lambda`, weights, and `model_sha256` bit-exact identical).
4. Same-`S=10` prefix recompute invariance, full 10-slot consensus dependence, `S1` diagnostic separation, and pre-test `STOP_AT_ADAPTER` vs. `READY_FOR_LOCKED_EVAL` / low-power review separation.
5. Fail-closed contract violations (`S=9`, `S=11`, duplicate slot, bad SHAs, out-of-window dates, NaN/Inf, sealed/`H80`/Card #5/#6/Track A tags) AND **B1.1 hardened training-entrypoint negative regressions** (direct `fit_linear_bt_with_inner_cv` calls with all-`TEST` inputs, mismatched-pool DEV labels with identical `target_id`, duplicate targets, split families, stale feature digest, and `0`/`1` active training families).
6. Equivalent-copy permutation invariance (bit-exact across pool-wide and single-slot copy swaps) and deterministic tie-breaking `(score_desc, native_score_desc, slot_id_asc)`.
7. **B1.2 hardened evaluator bypass regressions (all 7 `Baudit.py` attacks)** + **B1.3 exact zero-tolerance fixed-point `Bvec.py` sign-flip envelope regressions** (`H=(1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.7)` vs `L` last element `0.2` -> `p_best <= p_worst` strictly; random interior-point checks; zero-crossing `p_wc = 1.0`; endpoints; near-ties; `m=5/6/7`; `G=0 -> NO_ESTIMAND`; `INSUFFICIENT_RESOLUTION_POST_UNBLIND` separation; shared-`?` cancellation strictly requiring identical `(target_id, slot_id, scoring_timepoint, delivery_event_id)` and NEVER canceling across independent post-processing or single-side failure; `exposure_count > 1` rejection).
8. AST audit confirming `0 ast.Assert` nodes across ALL Track B1 V2 `.py` files, zero banned imports (`urllib`, `requests`, `http`, `socket`, `torch`, `protenix`, `phase1b_ranking`, legacy modules), `THIS_DIR` insertion, and `0` Markdown table column mismatches (zero unescaped pipe characters inside table cells) in `PHASE7_TRACKB1_PRELOCK_DRAFT_V2.md`.
9. Cold-start bit-exact verification: `2x` isolated `-I -B` (plus `-O` when `not __debug__`) subprocesses logging exact `sys.flags` AND a separate non-`-I` `PYTHONHASHSEED` invariance pair (`11` vs `73`), confirming 5-way bit-exact identical `deterministic_payload_sha256`.
