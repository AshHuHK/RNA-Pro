# Phase 5 Card #6 Pre-Lock Errata `v1.1` (Closing Codex #2 §146)

- **Parent Pre-Lock (Frozen Untouched)**: `PHASE5_CARD6_PRELOCK_v1.0.md` (`19942 B`, `0444`, SHA `4872913b51c5aac85761c587643a7fc5b5aba18508f0c021446964efb6f09973`).
- **Evaluation State**: `NOT_YET_EXECUTED` (zero Card #6 real queries, sequences, MSAs, GPU runs, or reference accesses).
- **Precedence**: Where this Errata `v1.1` refines or overrides `v1.0` lines `L16–25`, `L48`, `L56`, and `L97–118`, this Errata `v1.1` governs.

---

## E1. Calendar Window & Prior-Contact Stratification (`v1.0` L16–25)
1. **Retrospective Release Window Naming**: `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)` is designated as a **retrospective release calendar window** (never termed "post-cutoff" without independent verified model training-cutoff proof).
2. **Removal of Unproven "Zero Sequences Accessed" Claim**: Because Card #5 Gate 1 (`b6ff1061`, per `bbea38ba` L121) retrieved and machine-processed public canonical sequences in memory to compute composition digests, metadata-only receipts do **NOT** imply zero sequence contact. Every candidate entry carries a full boolean contact bitmask PLUS a single mutually exclusive highest-contact primary tier (ordered highest to lowest):
   - `T5_USED_FOR_LOCALREL_DEV` (recorded ONLY for entries actually used in `LocalRel v3` development — never automatically assigned to all 12 Card #5 evaluated entries);
   - `T4_SCORE_OR_REF_VISIBLE` (Card #5's 12 evaluated targets — hard-excluded from Card #6 enrollment);
   - `T3_USED_FOR_PREDICTION_OR_INPUT_FETCHED` (entries whose sequences/MSAs were fetched for modeling);
   - `T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1` (entries machine-processed during Card #5 Gate 1 digest/eligibility screening);
   - `T1_METADATA_ONLY_VISIBLE`;
   - `T0_PRIOR_CONTACT_NOT_ESTABLISHED` (distinct from proven zero contact).
   - **Out-of-Scope Historical Unknown Flag (`OUT_OF_SCOPE_HISTORICAL_UNKNOWN`)**: Preserved independently alongside the contact tier and NEVER masked or overwritten by later `T1/T2` window tags.
3. **Disjunctive (`OR`) Exposure Match Rule (`v1.0` L20)**: An entry is classified as exposed to the audited `56 ∪ 12 = 68` ledger if **ANY ONE** (`OR`, not `AND`) of (a) direct PDB ID match, (b) alias/superseding component match, or (c) exact copy-aware BA1 canonical composition signature match holds.

---

## E2. Standalone Cluster Graph Definition & Permanent Finite-Cohort Descriptive Scope (`v1.0` L48, L56)
1. **Card #6 Standalone Cluster Graph Definition**: Card #6's homology/family union graph thresholds (protein `MMseqs2` `>= 30%` seq-id & `>= 50%` bidirectional coverage, OR global RNA Needleman-Wunsch `>= 70%` seq-id & `>= 70%` length ratio, OR shared `Rfam 14.9` `cmscan` hit `E <= 1e-5` on any BA1 RNA entity) are locked **standalone for Card #6** (matching Card #5 Gate 2 `deecbab8` / `eb4ef444` engineering implementation, NOT claiming identity with `06b6712a` L58–59). Cross-card differences in $G$ are NEVER attributed to the quota rule alone.
2. **Permanent Finite-Cohort Descriptive Scope**: Card #6 remains a **finite-cohort descriptive evaluation regardless of whether `G_active >= 4` or `G_active < 4`** (achieving `G_active >= 4` does NOT upgrade Card #6 to a confirmatory hypothesis test). Every enrolled target and cluster strictly separates `PROVEN_ACTIVE` (verified effective `M1` RNA MSA perturbation on a `>= 25 nt` RNA entity), `PROVEN_INACTIVE` (`RAW_ZERO_HITS`), and `INPUT_UNKNOWN` (`SEARCH_FAILED` or unverified).

---

## E3. Strict Separation of Delivery Indicator `J` vs Binary Pass `Y_prim`, 6-State Per-Set Dispositions & Kleene-3 Conjunction (`v1.0` L97–111)
1. **Two Distinct Binary Indicators (NEVER Conflated)**:
   - **Delivery Indicator `J`** (`1` = geometry-feasible Top-1 selected under pre-locked rule; `0` = complete 5-slot `NO_SOLUTION_ALL_5_INFEASIBLE`; `UNKNOWN` = execution failure or feasible candidate with non-finite ranking score).
   - **Delivery-Inclusive Pass Indicator `Y_prim`** (`1` iff `J == 1` AND complete native PR interface `PR-DockQ >= 0.23`; `0` iff `J == 0` OR (`J == 1` AND complete native PR interface `PR-DockQ < 0.23`); `UNKNOWN` otherwise).
   - *Key Distinction*: If both `RAW` and `LREL` deliver a feasible structure (`J: 1 -> 1`) yet score drops across `0.23` (`Y_prim: 1 -> 0`), this is **`PRIMARY_PASS_LOSS`**, NOT `lost_deliverable`.
2. **Complete 5-State Delivery Transition Accounting for `J`** (reported separately at BOTH per-set denominator `2N` AND dual-set conjunction denominator `N`):
   - `00` (`both_undelivered`), `01` (`newly_delivered`), `10` (`lost_delivery`), `11` (`both_delivered`), and `at_least_one_unknown` (`0?, 1?, ?0, ?1, ??`).
3. **Explicit 6-State Per-Set Disposition & Kleene-3 Conjunction** (mutually exclusive primary cause counted once per set, adopting Card #5's exact locked hierarchy):
   1. `UNEXECUTED_OR_EVAL_FAILED` (`J = UNKNOWN`, `Y_set = UNKNOWN`)
   2. `FEASIBLE_NO_FINITE_RANK_SCORE` (`J = UNKNOWN`, `Y_set = UNKNOWN`)
   3. `NO_SOLUTION_ALL_5_INFEASIBLE` (`J = 0`, `Y_set = 0`)
   4. `PARTIAL_OR_INCOMPLETE_INTERFACE_EVAL` (`J = 1`, `Y_set = UNKNOWN`)
   5. `DELIVERED_FAIL` (`J = 1`, `Y_set = 0`)
   6. `DELIVERED_PASS` (`J = 1`, `Y_set = 1`)
   - Dual-set target conjunction (`u` AND `v`) follows exact **Kleene-3 logic** (`1 & 1 = 1`, `0 & anything = 0`, `1 & UNKNOWN = UNKNOWN`, `UNKNOWN & UNKNOWN = UNKNOWN`) independently for `J_target` and `Y_prim`.
4. **Explicit Candidate Sets, Denominators & Empty-Set Statuses**:
   - `Y_raw`: all 5 raw slots ranked by frozen `RAW` confidence (ignoring geometry gate); `UNKNOWN` if any raw ranking score is non-finite or selected slot lacks complete native PR evaluation.
   - `same_raw_top1_before_after`: fixed to the `RAW` unconstrained Top-1 slot index `s*` evaluated under both `RAW` and `LREL` (denominator `2N` sets; `UNDEFINED_EMPTY_COMMON_SET` if 0 valid pairs).
   - `sample_switching_matrix`: cross-tabulates `(RAW selected slot in {0..4, NONE, UNKNOWN}) × (LREL selected slot in {0..4, NONE, UNKNOWN})` across all `2N` sets (explicitly separating repair-on-same-slot from sample-switching!).

---

## E4. Missing-Data Formulas & 3-State Regression Monitoring Alarms (`v1.0` L98, L103, L114–118)
1. **Binary Missing-Data & Interaction Rules**:
   - Whenever observable weight `D < 1`: report complete-pair original-weight contribution `A`, conditional mean `A / D` (explicitly `UNDEFINED_ZERO_DENOMINATOR` if `D == 0`, zero division prohibited), and exact full-cohort missing-data admissible range `[A - (1 - D), A + (1 - D)]` (labeled *not a confidence interval*).
   - For the standalone `2 × 2` interaction `(M1_LREL - M1_RAW) - (M0_LREL - M0_RAW)`: report `D_all4` (original weight of targets complete across all 4 arms), `n_complete_4arm`, `I_hat`, and admissible range; if `D_all4 == 0`, report `UNDEFINED_EMPTY_COMMON_4ARM_SET`.
2. **Strict 3-State Verdict for All Regression Monitoring Alarms (R1–R4)**:
   - Every alarm outputs exactly ONE of: **`TRIGGERED`**, **`DETERMINABLY_NOT_TRIGGERED`**, or **`INDETERMINATE_DUE_TO_MISSINGNESS`**.
   - **Invariant**: An already-observed violation ALWAYS yields `TRIGGERED` (never masked by missing data elsewhere); conversely, missing observations that could push an aggregate across the alarm threshold under physical `PR-DockQ ∈ [0, 1]` (`ΔPR-DockQ ∈ [-1, +1]`) MUST yield `INDETERMINATE_DUE_TO_MISSINGNESS` (NEVER falsely reported as "no alarm"). Observed worst-case drop is explicitly distinguished from the missing-data worst-case bound.
   - **Exact Definitions**:
     - **R1 (`Y_raw` pass loss, unit = target)**: `TRIGGERED` if any target has `Y_raw(RAW)=1, Y_raw(LREL)=0`; else `INDETERMINATE_DUE_TO_MISSINGNESS` if any target has `(1, UNKNOWN)`, `(UNKNOWN, 0)`, or `(UNKNOWN, UNKNOWN)`; else `DETERMINABLY_NOT_TRIGGERED`.
     - **R2 (`Y_prim` primary pass loss, unit = target — renamed from `lost_deliverable`)**: `TRIGGERED` if any target has `Y_prim(RAW)=1, Y_prim(LREL)=0`; else `INDETERMINATE_DUE_TO_MISSINGNESS` if any target has `(1, UNKNOWN)`, `(UNKNOWN, 0)`, or `(UNKNOWN, UNKNOWN)`; else `DETERMINABLY_NOT_TRIGGERED`.
     - **R3 (Per-target 10-slot mean `ΔPR-DockQ = LREL - RAW < -0.020`, unit = target, denominator = all 10 planned slots per target)**: For each target `i`, let `k_i <= 10` be valid paired slots with sum `S_i`. Admissible 10-slot mean interval is `[(S_i - (10 - k_i))/10, (S_i + (10 - k_i))/10]`. `TRIGGERED` if for ANY target `max_admissible < -0.020` (or complete `k_i == 10` mean `< -0.020`); else `INDETERMINATE_DUE_TO_MISSINGNESS` if for ANY target `min_admissible < -0.020 <= max_admissible`; else `DETERMINABLY_NOT_TRIGGERED`. (Common-valid-slot mean `S_i / k_i` is co-reported separately!)
     - **R4 (Cohort mean `ΔPR-DockQ = LREL - RAW < -0.010`, evaluated SEPARATELY under two-stage target-mean-then-cluster-equal `CE`, two-stage target-mean-then-target-equal `TE`, AND pooled 10N-slot mean)**: For each weighting scheme, compute exact admissible interval `[min_coh, max_coh]` from per-target `[min_i, max_i]` using the exact weights `w_i`. `TRIGGERED` if `max_coh < -0.010` (or complete-data mean `< -0.010`); else `INDETERMINATE_DUE_TO_MISSINGNESS` if `min_coh < -0.010 <= max_coh`; else `DETERMINABLY_NOT_TRIGGERED`. Evaluated independently for `M0_LREL vs M0_RAW` and `M1_LREL vs M1_RAW`.
