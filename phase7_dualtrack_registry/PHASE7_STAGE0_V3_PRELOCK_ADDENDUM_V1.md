# Phase 7 Stage-0 V3 Binding Pre-Lock Addendum (V1)

- **Document ID**: `PHASE7_STAGE0_V3_PRELOCK_ADDENDUM_V1`
- **Role**: Binding written erratum and completion clauses attached jointly to the three frozen Stage-0 V3 specifications (`R`, `A`, `B`) below without altering a single byte of the 48 frozen V1/V2/V3 files (`0444 0:0`).
- **Normative Trigger**: `Codex #2 §289` (items 1–5); engineering baseline already `CONVERGED` under `Codex #1 §459` (commit `05b4fc644d754bfcd442caedec102991b93c179c`).
- **Stage-0 Boundary**: Strictly written statistical methodology, pre-lock estimands, missingness bounds, gatekeeping, cross-validation selection rules, and disclosure clarifications. Zero real data accessed, zero code modified, zero network/GPU/execution requests.

## Bound Frozen Stage-0 V3 Specifications (100% Untouched `0444 0:0`)

| Code | Frozen Specification Path (relative to `RFM_rnp_exec/`) | Mode / Owner | Bytes | SHA-256 (Commit `05b4fc644d754bfcd442caedec102991b93c179c`) |
| :---: | :--- | :---: | ---: | :--- |
| `R` | `phase7_dualtrack_registry/PHASE7_DUALTRACK_REGISTRY_SPEC_V3.md` | `0444 0:0` | `40532` | `bb4e002bece22c2af37c9a96bef158d94eec0cf91a5606aba31620c931816c1d` |
| `A` | `phase7_card9_semisynth_rnp_guidance/PHASE7_CARD9_PRELOCK_DRAFT_V3.md` | `0444 0:0` | `43021` | `896767ce880c0b62c5fceec76564eea27a37998148789998b0e753e15269d91d` |
| `B` | `phase7_trackb1_v2_pairwise_rerank/PHASE7_TRACKB1_PRELOCK_DRAFT_V3.md` | `0444 0:0` | `37338` | `b904eeb805172f1686bcc44418a1bf1097d59817e58b628da09561c10d7b3802` |

---

## Clause 1 — Narrowing Track B1 Six-Active-Family Sufficiency (`B124`, `B131`, `B196`)

1. **Retraction of Universal Sufficiency**: The statement in `B124` (*"Only `G_dev_active >= 6` guarantees `G_fit_active >= 2` across EVERY actual outer and inner fit under `(K_outer = 3, K_inner = 2)`"*) and parallel shorthand references in `B131` / `B196` are **NOT universally true** once outer folds are frozen label-blind prior to observing active-family indicators. That `G_dev_active = 6` pass holds **strictly** for balanced fixtures in which active families happen to be evenly distributed across outer folds.
2. **Exact Combinatorial Counterexample (Combinatorial Count Only — NOT an Empirical Failure Rate)**:
   - Consider `9` equal-sized families assigned label-blind into `K_outer = 3` fixed outer folds of `3` families each, with `G_dev_active = 6` active families.
   - If the held-out active-family counts across the 3 outer folds are `(3, 2, 1)`, the corresponding outer training sets contain `(3, 4, 5)` active families. Splitting the outer training set with `3` active families into `K_inner = 2` inner folds leaves at most `1 < 2` active training family in one inner fit, failing `G_fit_active >= 2`.
   - Enumerating all $\binom{9}{6} = 84$ placements of `6` active flags across those `9` families yields **`57 / 84`** assignments that fail even under maximally balanced inner splitting and **`27 / 84`** assignments that pass. This `57/84` vs `27/84` split is purely a finite combinatorial count, not a claim of real-world failure frequency.
3. **Exact Condition & Mandatory Operational Criterion**:
   - In the `(K_outer = 3, K_inner = 2)` setting with maximally balanced inner active splitting, feasibility requires **at least `4` active training families in EVERY outer training fold** (generally, every outer training fold must induce `>= 2` active training families in EVERY actual inner training fold under the locked `K_in`).
   - **Sole Binding Feasibility Rule**: Never rely on a global scalar threshold on `G_dev_active`. Always execute the exact per-fit pre-check (`B125–129`, `simulate_nested_cv_feasibility`) across every actual outer training fit, every inner training fit, and every full-DEV final-refit inner fit AFTER label-blind outer-fold freezing. If ANY actual fit has `G_fit_active < 2`, halt immediately with **`STOP_AT_ADAPTER (INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES)`**.
   - **Zero Label-Driven Outer-Fold Rebalancing**: Re-assigning or re-balancing outer folds using supervision labels or active-family indicators to rescue feasibility is **strictly prohibited**.

---

## Clause 2 — Standalone Complete Track B1 Fold Counts, Inner-CV `λ` Selection, & Aggregation Rules (`B9`, `B130–134`, Restoring `V2 B138–145`)

Because `B9` designates V3 as superseding V2, the complete hyperparameter selection and aggregation contract implemented in frozen `trackb1_reranker_v3.py` is hereby bound directly into the standalone V3 specification (locking `Lambda` and seeds alone does NOT uniquely determine `λ` without these rules):

1. **Locked Fold Counts, Seeds, & Regularization Grid**:
   - **Outer Family-Grouped CV (DEV diagnostic estimate ONLY)**: `n_outer_folds = 5` default (`K_out = min(5, G_dev_enrolled)`), `outer_seed = 700`, assigned ONCE label-blind via `freeze_outer_fold_assignment` (balancing family target counts and deterministic `SHA-256(f"{outer_seed}|{family_id}")` tie-breaks with zero supervision input).
   - **Inner Family-Grouped CV inside Outer Fold `k`**: `inner_n_folds = 5` default (`K_in = min(5, n_outer_train_pool_families)`), `inner_seed = 701 + 17 * k`.
   - **Final Full-DEV Single Refit (`fit_final_locked_b1_45`)**: `inner_n_folds = 5` default (`K_refit = min(5, n_dev_pool_families)`), `inner_seed = 701`, executed once on the complete verified DEV pool set and recorded in `DevRefitReceipt`.
   - **Locked L2 Grid & Sole Primary Model**: $\Lambda_{\text{locked}} = \{0.01,\ 0.1,\ 1.0,\ 10.0\}$; `B1_45` is locked a priori (`multi_spec_oof_winner_selection_enabled = False`).
2. **Fold-Internal Standardization**:
   - `FoldStandardizer` (`robust_median_iqr` default; binary `*_present` and indicator columns fixed at `loc = 0.0, scale = 1.0`) is fit strictly inside each training fold on verified DEV feature tables only — never on validation folds, never on pooled DEV+TEST, and never on `TEST`.
3. **Inner-CV Validation Scope & Explicit Denominator Accounting**:
   - Within each training fold (outer training fold `k` or full DEV in final refit), inner folds partition all pool-bearing training families (`unique_fams`, count `n_train_families_total`), greedily balancing training-fold-internal active families first strictly within that training fold (zero visibility into held-out outer folds).
   - **Explicit Selection-Denominator Disclosure**: Inner-CV selection averages equally across `unique_fams` (`1 / n_train_families_total` per family in that training fold; if any future inner-selection variant restricts to active families only, its denominator MUST be explicitly labeled `G_inner_active` and NEVER presented as full `G_dev_enrolled`). Note that `n_train_families_total` excludes any outer-held-out families and any pool-less `AttestedFailureRecord` families, so it is always reported separately from `G_dev_enrolled`.
4. **Exact Three-Tier Deterministic `λ` Selection Rule** (evaluated across all $\lambda \in \Lambda_{\text{locked}}$ on the identical inner folds):
   - **Criterion 1 (Primary)**: maximize family-equal pooled inner-OOF conservative Top-1 RAW utility `mean_u = (1 / n_train_families_total) * sum_{f in unique_fams} u_inner_oof(f)` (NOT unweighted average of unequal fold averages), where `?` (`UNKNOWN_UNMEASURED`) is conservatively scored as `0.0` **strictly as a DEV-only inner-selection lower bound** (NEVER inside formal outer-DEV or `TEST` evaluation). Tied comparisons use `round(mean_u, 12)`.
   - **Criterion 2 (Tie-Breaker)**: among tied $\lambda$, minimize mean inner-validation hierarchical pairwise logistic loss averaged **strictly over computable inner validation folds** (`D_va.shape[0] > 0`, compared via `-round(mean_loss, 12)`). Inner validation folds with `0` valid ordered pairs are logged in `n_uncomputable_val_loss_folds` and NEVER imputed as `0.0`. If ALL inner validation folds are uncomputable (`0` computable folds, `mean_loss is None`), selection skips Criterion 2 cleanly and falls through deterministically to Criterion 3.
   - **Criterion 3 (Final Deterministic Tie-Breaker)**: select the **largest $\lambda \in \Lambda_{\text{locked}}$** (strongest conservative L2 shrinkage).
5. **Full-Denominator Aggregation in Outer CV and Locked `TEST`**:
   - **Outer CV (`DEV_DEVELOPMENT_REPORT`)**: assembles the unique held-out outer-fold prediction for every DEV pool target (together with all DEV `AttestedFailureRecord`s) into one unified `ModelPredictionBundle` and evaluates it once with exact equal weight `1 / G_dev_enrolled` over the FULL planned `B_DEV` denominator `G_dev_enrolled` (NOT an unweighted average of per-fold averages).
   - **Locked Evaluation (`TEST_SINGLE_SHOT_LOCKED_EVAL`)**: evaluates once with exact equal weight `1 / G_test_planned` over the FULL planned `B_TEST` denominator `G_test_planned`.

---

## Clause 3 — Track B1 Single-Arm Failure Bounds (`B87`), Common-Event Scope (`B81–83`), Exact Rational Quantization (`B167`), & Composite Null Scope (`B180`)

1. **Exact `B87` Single-Arm Failure Bounds (NEVER Widening a Known Opposite-Side `u` into `?`)**:
   - The `B87` row of `PHASE7_TRACKB1_PRELOCK_DRAFT_V3.md` is hereby refined into the exact 4-case table below:

| Single-Arm Slot Failure Case | Candidate Utility (`U_cand`) | Baseline Utility (`U_base`) | Exact Pairwise Difference Interval `delta = U_cand - U_base` |
| :--- | :--- | :--- | :--- |
| Candidate fails (`0.0`), Baseline **known** `u in [0, 1]` | `0/1` | `u` (exact locked rational) | **`[-u, -u]`** (exact point — NEVER widened to `[-1, 0]`!) |
| Baseline fails (`0.0`), Candidate **known** `u in [0, 1]` | `u` (exact locked rational) | `0/1` | **`[+u, +u]`** (exact point — NEVER widened to `[0, +1]`!) |
| Candidate fails (`0.0`), Baseline **unknown** `?` (`[0, 1]`) | `0/1` | `[0/1, 1/1]` | **`[-1/1, 0/1]`** (NEVER cancels) |
| Baseline fails (`0.0`), Candidate **unknown** `?` (`[0, 1]`) | `[0/1, 1/1]` | `0/1` | **`[0/1, +1/1]`** (NEVER cancels) |

2. **`B81–83` Bilateral Failure Scope**: Bilateral `0.0` vs `0.0` cancellation to exact `[0/1, 0/1]` under `ATTESTED_POOL_GEN_FAILURE` or `ATTESTED_UNDELIVERED_FAILURE` applies **exclusively** when both arms are affected by the **same attested target-level common failure event** (e.g., failure to generate the shared `S=10` pool or target-level physical undeliverability). Independent single-arm runtime failures are governed by the 4-case single-arm table above and NEVER cancel when the opposite side is `?`.
3. **Exact `B167` Rational Quantization Expression (Zero Python Float Division)**:
   - The inline formula in `B167` (`round(Fraction(x) * 10**12) / 10**12`, which would return a Python `float` if executed literally as `int / int`) is hereby replaced by the exact rational construction implemented in `trackb1_contract_v3.py`:
     $$\text{quantize\_fixed\_point\_rational}(x) = \texttt{Fraction(round(Fraction(x) * 10**12), 10**12)}$$
     mapping locked observed `float64` values via round-half-to-even directly onto exact `fractions.Fraction` values with denominator $10^{12}$, while preserving all family weights, target weights, and intermediate family sums strictly in exact `Fraction` / arbitrary-precision integer arithmetic.
4. **Exact Scope of `B180` Composite Non-Positive Null**:
   - The coordinatewise monotonicity proof in `B180` controls Type-I error strictly under the **componentwise non-positive shift null** (`d_f = mu_f + eps_f` with independent symmetric `eps_f` and **`mu_f <= 0` for EVERY family `f = 1, ..., G`**).
   - A **heterogeneous overall-mean-non-positive null** (`(1/G) * sum_f mu_f <= 0` in which some families have `mu_f > 0` and others have `mu_f < 0` canceling on average) is **NOT automatically controlled** by coordinatewise monotonicity. Absent verified grounds for the componentwise non-positive symmetry premise, positive directional findings are strictly conditional on the sharp zero-point symmetry null only (or reported descriptively).

---

## Clause 4 — Card #9 Gate 4a vs. Gate 4b Budget Scope (`A82`) & Strict Integrity-Halt Boundary (`A84`)

1. **`A82` Budget Distinction (Gate 4a vs. Gate 4b)**:
   - **Gate 4a (`Arm 4 (K=1) > Arm 3`)** compares a **`K = 1` query strategy** against its **`K = 0` non-query parent arm**. Gate 4a is therefore **NOT** a matched-budget comparison: it evaluates and reports ONLY the **additional-reading package gain** together with its incremental nominal (`K=1` vs `K=0`) and actual (`queries_used` vs `0`) query cost, and NEVER attributes active selection.
   - **Gate 4b (`Arm 4 (K=1)` vs. `Arm 4_fixed (K=1)` AND `Arm 4_rand (K=1)`)** is the **matched nominal `K = 1` budget** comparison among the three query strategies (while also reporting actual `queries_used` for each arm across the full enrolled denominator `G`).
2. **`A84` Strict Separation of Pre-Authorized Missingness Fault Receipts vs. Integrity Corruption (Reconciling `A84` with `A98–104` and `A268`)**:
   - The permissive phrasing in `A84` (*"missing, empty, corrupted, or fails `blind_pool_sha256` verification"*) is hereby narrowed to eliminate any conflict with `A98–104` and `A268`:
     - **Eligible for `runtime_fault_records` (`fault_receipt_sha256`) ONLY**: **pre-authorized, source-intact, independently verifiable** non-generation, physical undeliverability (`PROVABLY_UNDELIVERED` -> `[0, 0]`), or verifiable infrastructure execution unavailability (`UNKNOWN_UNMEASURED` -> `[0, 1]`), preserving planned denominator `G` without fabricating decoy slots.
     - **Mandatory Immediate Whole-Run Invalid Halt (NEVER Routed to Fault Receipts)**: **data corruption, SHA-256 / `blind_pool_sha256` / receipt digest mismatch, tampered artifacts, or unattested missing inputs** MUST immediately halt the entire evaluation fail-closed while preserving the planned exposure ledger and denominator audit.

---

## Clause 5 — Restoring Complete Standalone Card #9 `A145–154` Unified Pass Criteria, Primary `G = 0 -> NO_ESTIMAND`, & `A240` Trigger Caveat

1. **Primary Planned Denominator `G = 0 -> NO_ESTIMAND`**:
   - If the enrolled primary non-null family denominator satisfies `G == 0`, the evaluator MUST emit **`NO_ESTIMAND`** with zero division and zero hypothesis testing (consistent with `G_null == 0` in Section 7.1).
2. **Complete Simultaneous Elementary Pass Criteria for Every Confirmatory Step (`A145–154`, Restoring `V2 A129–136`)**:
   - Every elementary comparison in Steps 1–6 passes confirmatorily **IF AND ONLY IF ALL 8 conditions hold simultaneously**:
     1. **All preceding steps** in the ordered 6-step single chain have PASSED;
     2. **Confirmatory mode & inference-validity + power attestation**: `evaluation_mode == "CONFIRMATORY"`, `inference_validity_attestation` is explicitly supplied and verified (`True`), including `pretest_power_review_passed == True`, family independence, and verified symmetry + composite-null premise;
     3. **Complete artifact & cryptographic receipt validity**: `enrolled_roster_sha256`, `evaluator_lock_sha256`, `expected_solver_decisions_sha256`, `expected_utility_table_sha256`, and `expected_fault_receipt_sha256` all verify cleanly (plus **`proxy_audit_cross_verified == True`** for Steps 5 and 6);
     4. **Control identifiability**: zero enrolled families emit `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on either compared arm (any such family on `Arm 2` at Step 2 or `Arm 1c` at Step 4 records `CONTROL_UNIDENTIFIABLE` over full `G` and **HALTS** immediately);
     5. **Exact enumeration cap satisfied**: actual evaluated endpoint non-zero count satisfies **`m_endpoint_actual <= exact_max_m (22)`** (exceeding emits `EXACT_ENUM_CAP_EXCEEDED` and **HALTS** immediately);
     6. **Minimum resolution gate**: guaranteed worst-case non-zero family count satisfies **`m_wc >= min_m (6)`**;
     7. **Worst-case positive direction**: overall family-weighted lower bound satisfies **`mean_L > 0`** (`direction_pass == True`);
     8. **Exact rational significance**: exact two-sided worst-case p-value satisfies **`p_wc <= alpha = 1/20 (0.05)`**.
3. **Strict First-Failure Stopping Rule & Step 6 Single IUT Claim**:
   - At the **FIRST** step that fails or is undecidable under Conditions 1–8, confirmatory gatekeeping **HALTS IMMEDIATELY**; all subsequent steps are computed and reported strictly as **descriptive diagnostics** with zero confirmatory claim propagation.
   - **Step 6 (`Gate 4b`)** is evaluated as **ONE single Intersection-Union Test (IUT) claim** (`Active-Selection Attribution at K=1`): BOTH elementary legs (`Arm 4 (K=1) > Arm 4_fixed (K=1)` AND `Arm 4 (K=1) > Arm 4_rand (K=1)`) MUST individually satisfy all 8 criteria above (reporting `m_wc_fixed`, `m_wc_rand`, `m_endpoint_actual_fixed`, `m_endpoint_actual_rand`, `mean_L`, and `p_wc` separately for each leg), with combined `p_IUT = max(p_wc_fixed, p_wc_rand) <= 1/20`. Passing only one leg fails Step 6.
4. **`A240` Binomial Trigger Illustration Scope**:
   - The `Binomial(G, p_trig)` calculation in `A240` (`G = 12, p_trig = 0.5 -> E[triggered] = 6.0`, `P(m >= 6) = 2510/4096 = 0.612793`) is strictly an **independent homogeneous-probability trigger illustration** assuming zero post-trigger ties. Real Dev planning power MUST evaluate heterogeneous and potentially correlated family-level trigger probabilities (together with post-trigger ties, missingness, and cross-arm correlation) under the actual empirical/Monte-Carlo joint planning distribution specified in `A245–252`.
