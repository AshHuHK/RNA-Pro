# Phase 7 Card #9 (Stage A1) — Formal Pre-Lock Draft V3

- **Document ID**: `PHASE7_CARD9_PRELOCK_DRAFT_V3`
- **Stage**: Stage 0 Offline Gate-0 Verification & Pre-Lock Specification (Stage A1: Fixed-Pool Reranking)
- **Epistemic Classification**: **Real-Geometry Reference-Derived Semi-Synthetic Forward-Model Stress Benchmark**
- **Cross-Card Governance**:
  - This benchmark is **NEVER** wet-lab experimental validation.
  - This benchmark is **NEVER** a theoretical upper bound on real-world experimental performance.
  - Results from Card #9 are **NEVER** pooled, combined, or meta-analyzed with Card #8 real wet-lab records.
  - **Card #8 Stage III remains permanently `STOP`.**
- **Offline Stage-0 Clean-Room Compliance**:
  - Pure-CPU, zero network, zero GPU.
  - Zero access to real PDB/mmCIF coordinates or any sealed benchmark datasets (`Sealed71`, `f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `gate0b_official_private_vault_v7`, `stage1a_cache/bundles/`).
  - Stage 0 Gate-0 verification operates exclusively on anonymous synthetic geometries, proves real kernel `EACCES` isolation under unprivileged `nobody (65534:65534)` when executed by root, and verifies bit-exact 2x cold-start reproducibility with explicit logging of child subprocess flags (`-I -B` and `-O`).

---

## 1. Locked Scope, Modality, and Staging Boundaries

1. **Stage A1 Scope (This Pre-Lock)**:
   - **Fixed-Pool Reranking ONLY** over the shared pre-generated `C10 + 2×S5/200` RAW candidate pool.
   - All strategies receive the exact same canonical lossless IEEE-754 float64 candidate pool per target/scenario/replicate; no coordinate modification, docking refinement, or generative sampling occurs inside Stage A1 blind solving.
2. **Stage A2 Deferral**:
   - Terminal `SE(3)` pose search / local coordinate refinement (**Stage A2**) is **explicitly deferred** to a separate, later pre-lock protocol.
   - Entry to Stage A2 is strictly contingent on Dev Stage A1 results passing pre-specified alias/miss diagnostic gates and never inherits confirmatory error budget from Stage A1.
3. **Single Locked Scattering Modality**:
   - **X-ray SAXS ONLY** (small-angle X-ray scattering in solution).
   - **SANS (small-angle neutron scattering / H-D contrast variation) is explicitly EXCLUDED.** Zero dual-modality claims, contrasts, or extrapolations are permitted.

---

## 2. Exact Strategy Matrix: 9 Strategies / 12 Budget Results, Unified Physical Gate & Edge Cases

Every enrolled target–scenario–replicate cell is evaluated across **9 named strategies** yielding **12 distinct budget results**.

### 2.1 Unified Physical Validity Gate Contract

- **Native `Arm 0` ONLY** is evaluated on the unfiltered RAW candidate pool (strictly lossless IEEE-754 native confidence score + deterministic canonical `candidate_id` tie-break).
- **ALL comparable guided and control arms** (`Arm 0p`, `Arm 1`, `Arm 1c`, `Arm 2`, `Arm 3`, `Arm 4 (K=1/2)`, `Arm 4_fixed (K=1/2)`, `Arm 4_rand (K=1/2)`) share the **EXACT SAME**:
  1. Pre-locked physical-validity mask (`physical_pass`),
  2. Empty-set fallback rule (if zero candidates pass `physical_pass`, fall back identically to the full RAW pool with status `FILTER_EMPTY_FALLBACK_FULL_POOL`),
  3. Native score normalization over the gated candidate subset,
  4. Unified total-score combination, softmax posterior, and canonical tie-break.

### 2.2 Six Non-Query Strategies (`K = 0`)

| # | Budget Key | Role in Confirmatory Chain | Specification |
|---|---|---|---|
| 1 | `Arm 0` | Confirmatory baseline (Gate 3a) | **Native Top-1 (Unfiltered)**: Ranks the full RAW pool strictly by native model confidence score with deterministic canonical `candidate_id` tie-break. |
| 2 | `Arm 0p` | **Strictly Descriptive-Only** | Unified physical-validity gate + native score normalization + deterministic tie-break. Permanently excluded from confirmatory gatekeeping to prevent baseline shopping. |
| 3 | `Arm 1` | Confirmatory (Gates 1, 3a, 3b) | **Unified Physical Gate + Outlier-Robust Sparse Interface Localization ONLY** (no SAXS): separates observation opportunity vs. dropout (**dropout is NEVER negative evidence**), applies contaminated-mixture outlier robustness against false positives, deduplicates duplicate sources (**zero double voting**), quarantines mutually exclusive conflicts, and enforces **equivalent-copy permutation invariance**. |
| 4 | `Arm 1c` | Confirmatory specificity control (Gate 3b) | **Unified Physical Gate + Orbit-Aware Working-Side Legal Scrambled Localization Control**: matches exact active/empty/unavailable count, missingness pattern, residue-group cardinalities, and copy-equivalence ambiguity class structure of `Arm 1` via a working-side derangement strictly outside every candidate's equivalent-copy orbit that genuinely changes the equivalent-copy-canonicalized distance multiset across gated candidates. Emits `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` (`selected_candidate_id = None`) if no orbit-changing legal scramble exists; never silently reuses `Arm 1` or `Arm 0`. |
| 5 | `Arm 2` | Confirmatory specificity control (Gate 2) | **Unified Physical Gate + Localization + Working-Model-Preserving Legal Scrambled SAXS Control**: retains `Arm 1` localization and replaces `I_work` by first whitening working-block residuals using exact lower Cholesky of the **working-side estimated covariance model** (`cov_work_optional` or `diag(sigma_work^2)` estimated strictly from finalized delivered `I_work`), applying a deterministic orthogonal signed permutation to mid/high-`q` whitened residuals while leaving low-`q` Guinier points untouched, and un-whitening so the **working-side estimated covariance model** (NEVER claiming preservation of unknown true noise covariance) and working-block `Rg` compatibility are preserved. Emits `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` (`selected_candidate_id = None`) if impossible. |
| 6 | `Arm 3` | Confirmatory (Gates 1, 2, 4a) | **Unified Physical Gate + Joint Localization + Conditional X-ray SAXS on `q_work` ONLY**: combines `Arm 1` localization with inference-side coarse Debye SAXS scoring strictly on `q_work`, gated by working-block identifiability/alias/numeric checks (abstains to `Arm 1` when SAXS is `AMBIGUOUS_ALIAS`, `UNIDENTIFIABLE_NULL`, or `INVALID_NUMERIC`). |

### 2.3 Three Query Strategies (`K = 1` Primary, `K = 2` Secondary Descriptive -> 6 Budget Results)

All three query strategies share:
- **Fixed Parent & Unified Physical Gate**: `Arm 3` (identical gated candidate subset, prior scores, and posterior before querying),
- **Unified Decoder**: delivered `OK` query responses enter the exact same outlier-robust localization likelihood fused with `Arm 3` conditional SAXS + native tie-break (`EMPTY`/`UNAVAILABLE` contribute `0.0`),
- **Pre-Locked Ambiguity Trigger**: queries are triggered solely when `len(query_menu_blind_keys) > 0`, `n_scored_candidates >= 2`, and `Arm 3` exhibits Top-1 posterior probability below `trigger_prob_threshold`, top-2 score margin below `trigger_margin_threshold`, or `saxs_status == "AMBIGUOUS_ALIAS"`.
- **Independent Bounded Trusted-Proxy Sessions**: each `(target, strategy)` receives an isolated session hosted by the separate-process trusted query proxy holding the sealed `potential_response_table` and authoritative strategy quota table (`K` is NEVER caller-controlled); query answers are **NEVER** shared across arms or budgets,
- **Budget Hierarchy**: **`K = 1` is the SOLE primary Gate 4 confirmatory budget**; **`K = 2` is strictly secondary descriptive**.

| # | Budget Keys | Selection Policy |
|---|---|---|
| 7–8 | `Arm 4 (K=1)` **[PRIMARY]**, `Arm 4 (K=2)` **[SECONDARY]** | **Active Expected-Disambiguation Selector**: selects the unqueried menu key maximizing **deterministic numerical quadrature mutual information** $I(C; Y_{\text{qkey}})$ under the current candidate posterior. Constructs each candidate's full equivalent-copy Gaussian mixture density $p(y \text{ given } C = c)$ and computes its true conditional mixture entropy $H(Y \text{ given } C = c)$ on the SAME mode-clustered quadrature grid (`step <= 0.1 * sigma`, `+/- 7 * sigma` tails, numerical accuracy `< 1e-11`, guaranteeing $0 \le I(C; Y) \le H(C)$ and exact `0.0` on identical mixtures; explicitly termed numerical quadrature, NOT closed-form analytic MI). At `K = 2`, step 2 may adaptively depend on delivered response #1. |
| 9–10 | `Arm 4_fixed (K=1)` **[PRIMARY]**, `Arm 4_fixed (K=2)` **[SECONDARY]** | **Non-Adaptive Fixed-Protocol Baseline**: deterministically pre-commits its ordered query key(s) upfront from the public blind menu **BEFORE** the trusted proxy opens the session. The trusted proxy enforces strict step-by-step pre-commitment compliance and rejects any deviation. |
| 11–12 | `Arm 4_rand (K=1)` **[PRIMARY]**, `Arm 4_rand (K=2)` **[SECONDARY]** | **Deterministic Seeded-Random Baseline**: selects `k_eff = min(K, len(menu))` distinct keys uniformly without replacement via a deterministic PCG64 RNG seeded strictly from public `(anon_target_id, scenario_spec_id, "Arm 4_rand", "K=<K>")`. |

### 2.4 Operational Edge-Case Rules (Explicitly Pre-Locked)

1. **Empty Query Menu (`len(query_menu_blind_keys) == 0`)**:
   - `ambiguity_triggered` evaluates deterministically to `False`; all 6 query budgets issue `0` queries, inherit the exact `Arm 3` Top-1 candidate (`status = "NOT_TRIGGERED_PARENT_ARM3"`), and remain in the full enrolled denominator $G$.
2. **Fewer Than `K` Available Menu Keys (`0 < len(menu) < K`)**:
   - Effective query count is `k_eff = min(K, len(menu))`. Each query strategy queries at most `k_eff` distinct keys (`queries_used = k_eff < K`); `Arm 4_fixed` pre-commits `k_eff` keys before session open; unused quota is never recycled, duplicated, or filled with synthetic keys.
3. **Non-Triggered Parent Fallback**:
   - When `Arm 3` does not trigger ambiguity, all query arms consume `0` queries, inherit the exact `Arm 3` Top-1 candidate and 6-part scoring event key (`+w - w = 0` exact cancellation in `Arm 4 (K=1) - Arm 3`), and remain in the **full enrolled denominator $G$** (intent-to-treat).
4. **Unavailable or Empty Query Responses (`status in {"EMPTY", "UNAVAILABLE"}`)**:
   - Still consume **1 full unit** of the authoritative proxy quota $K$ (no refund, no re-query of the same key), are logged in `proxy_audit_log.json` as `QUERY_DELIVERED_EMPTY` or `QUERY_DELIVERED_UNAVAILABLE` inside exact fixed 128-byte frames, contribute **`0.0`** log-likelihood (**NEVER negative evidence**), and remove that key from the remaining menu for `K = 2`.
5. **Actual Cost vs. Matched Cost Accounting**:
   - Reports record BOTH **actual query cost consumed** per target/arm (`queries_used`, reflecting `0`-query non-triggered targets and `< K` menus) AND **matched nominal budget tier** (`K = 1` primary, `K = 2` secondary). All confirmatory Gate 4a / 4b comparisons compare arms at the exact matched nominal tier (`K = 1`) over the identical full enrolled denominator $G$ (never conditioning confirmatory inference on triggered-only subsets).
6. **Missing-Pool Policy (Whole-Run Halt or Attested Fault Record — NEVER Fabricating Slots)**:
   - If any enrolled target's blind candidate pool is missing, empty, corrupted, or fails `blind_pool_sha256` verification, execution MUST either **halt the entire run fail-closed** OR (exclusively under pre-authorized fault accounting) record an explicit **attested runtime fault record** bound into `fault_receipt_sha256` preserving the full denominator $G$ with `UNKNOWN_UNMEASURED` (`[0, 1]`) or `PROVABLY_UNDELIVERED` (`[0, 0]`). Fabricating decoy slots, substituting another pool, or shrinking $G$ is strictly forbidden.

---

## 3. External Pre-Locked Roster, `protocol_lock`, Mandatory Receipts & Shared-Event Completion

1. **`protocol_lock` & `inference_validity_attestation` Bound Inside `enrolled_roster`**:
   - Post-freeze evaluation requires an external pre-locked `enrolled_roster` (`schema_version = "card9_enrolled_roster_v3"`) containing:
     - `protocol_lock`: `{alpha, min_m, exact_max_m = 22, quantization_mode = "FIXED_POINT_1E12_ROUND_HALF_EVEN", evaluation_mode in {"CONFIRMATORY", "DESCRIPTIVE_SENSITIVITY"}}`,
     - optional pre-locked `inference_validity_attestation` (`None` by default -> blocked!),
     - all enrolled non-null families, cells `(anon_target_id, scenario_id, rep_id)`, exact rational non-negative weights summing to exact `1` per family, all null-regime targets with verified regime classification, and all 12 required budget keys.
   - The full `protocol_lock` and `inference_validity_attestation` are hashed inside **`enrolled_roster_sha256`** and **`evaluator_lock_sha256`**, and emitted verbatim inside the evaluator report's **`deterministic_payload`**.
   - **Fail-Closed on Caller Override**: Inside `evaluate_card9_locked`, if ANY caller-passed parameter (`alpha`, `min_m`, `exact_max_m`, `quantization_mode`, `evaluation_mode`, or `inference_validity_attestation`) conflicts with `enrolled_roster`, the evaluator **IMMEDIATELY raises `ValueError`**.
   - **`CONFIRMATORY` vs. `DESCRIPTIVE_SENSITIVITY`**: `CONFIRMATORY` mode requires primary locked parameters (`alpha = 0.05`, `min_m = 6`, `exact_max_m = 22`, `quantization_mode = "FIXED_POINT_1E12_ROUND_HALF_EVEN"`). Non-primary sensitivity parameters are permitted ONLY in a dedicated `evaluation_mode = "DESCRIPTIVE_SENSITIVITY"` run, which unconditionally sets `confirmatory_allowed = False` and **NEVER emits confirmatory `PASS`**.
2. **Mandatory Confirmatory Receipts (NEVER Optional in `CONFIRMATORY` Mode)**:
   - When `evaluation_mode == "CONFIRMATORY"`, ALL of the following receipts MUST be supplied and cryptographically verified from canonical JSON (NEVER trusting claimed digests):
     1. `enrolled_roster_sha256` & `evaluator_lock_sha256` (binding `protocol_lock`, attestation, per-target `blind_pool_sha256`, `working_obs_sha256`, and `potential_response_table_sha256`),
     2. `expected_solver_decisions_sha256` (matching recomputed `solver_decisions["deterministic_payload"]` SHA-256),
     3. Trusted `proxy_audit_log` achieving **`proxy_audit_cross_verified == True`** (verifying every target's strategy names, authoritative `K`, trigger flags, non-triggered parent fallback, `queries_used`, transcripts vs. sealed tables, `Arm 4_fixed` upfront pre-commitment compliance, `Arm 1c`/`Arm 2` control statuses, zero unexpected proxy sessions, and zero policy violations; **Gate 4a and Gate 4b CANNOT pass unless `proxy_audit_cross_verified` is `True`**),
     4. `expected_utility_table_sha256` (binding the canonical `ground_truth_eval` utility tables across all enrolled targets),
     5. `expected_fault_receipt_sha256` (binding exact pre-authorized `runtime_fault_records`, including the empty `{}` fault receipt when zero faults occurred).
3. **Single Canonical Lossless Precision for Blind Pool Hashing & Solving**:
   - `canonicalize_blind_pool` canonicalizes ALL blind pool numeric fields (`native_score`, atom coordinates, optional `physical_metrics`) **ONCE** as exact lossless IEEE-754 float64 values with verified JSON round-trip (ZERO truncation to 10 or 6 decimals), and BOTH `blind_pool_sha256` and `blind_solver` operate strictly on that exact canonical pool. Any `3e-11` perturbation to `native_score` (or `3e-7` to a coordinate) changes BOTH `blind_pool_sha256` and solver input identically.
4. **Single Pre-Locked Primary Scoring Timepoint & Re-Selection Honesty**:
   - **PRIMARY**: Fixed-slot `LocalRel v3` delivery-inclusive `PR-DockQ` utility $U \in [0, 1]$ evaluated on the **Top-1 candidate slot selected on the shared `C10 + 2×S5/200` RAW pool**.
   - **SECONDARY (Strictly Descriptive)**: `raw_before_localrel` and `post_localrel_reselect` (**NEVER** copies fixed-slot results: emits `status = "NOT_COMPUTED"` when post-`LocalRel` re-selection was not provided, and fails closed if only partially provided).
   - **Zero `Hpolish`**: `Hpolish` is completely prohibited across all primary and secondary evaluations.
5. **Single Unambiguous Fixed-Point Utility Quantization Rule & Shared-Event Joint Completion**:
   - **Locked Single Quantization Rule (`FIXED_POINT_1E12_ROUND_HALF_EVEN`)**: Every `MEASURED` locked utility $U \in [0, 1]$ is quantized **ONCE** to an exact integer multiple of $10^{-12}$ using exact round-half-to-even (`Fraction(u_int, 10**12)`, $0 \le u_{\text{int}} \le 10^{12}$) BEFORE ALL family sums, interval bounds, and exact sign-flip tests. Pre-locked cell weights are exact rational `Fraction` values summing to exact `1` per family (never re-normalized on missingness). There is **ZERO** dual-path arithmetic ambiguity.
   - **Delivery-Inclusive Utility Intervals**: `MEASURED` -> $[u_q, u_q]$; `PROVABLY_UNDELIVERED` -> $[0, 0]$; `UNKNOWN_UNMEASURED` (`?`) -> $[0, 1]$; `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` -> `CONTROL_UNIDENTIFIABLE` (NEVER scored as `0.0`!). Missing utility dictionary keys raise `ValueError` (never silently `0.0`).
   - **Shared-Scoring-Event Joint Completion & `CONSERVATIVE_OUTER_BOUND` Semantics**: Signed weights ($+w$, $-w$) are aggregated FIRST by canonical 6-part scoring event key `(target_id, scenario_id, replicate_id, candidate_id, scoring_timepoint, delivery_event_id)` so identical delivered objects cancel cleanly (`+w - w = 0 -> [0, 0]`). Distinct 6-part event IDs are necessary for non-cancellation, **NOT** by themselves sufficient to prove that missing values can vary freely across the Cartesian product box. Bounds are labeled `EXACT_POINT` (zero unknowns) or `EXACT_JOINT_PRODUCT_BOX` (ONLY when full event provenance, zero cross-family shared unknown events, AND proven free continuous `[0, 1]` product variation hold); otherwise they are explicitly labeled **`CONSERVATIVE_OUTER_BOUND`**. In particular, `10^-12` fixed-point quantization applies strictly to **locked observed `MEASURED` floats**: under continuous `[0, 1]` completion of `?` unknowns, convexity attains exact zero-sum (`p_wc = 1/1`) on zero-crossing boxes, whereas if `?` unknowns are also restricted to a finite discrete grid, discrete zero-sum attainability requires a separate proof and absent such proof `p_wc(B)` serves strictly as a **conservative upper bound** (`CONSERVATIVE_OUTER_BOUND`).

---

## 4. Inference-Validity Gate, Exact 3-Regime Box Sign-Flip Test & 6-Step Gatekeeping

### 4.1 Default-False Inference-Validity & Applicability Gate

Confirmatory unlock **defaults strictly to `False`** (NEVER `True`!). Confirmatory gates are unlocked ONLY when `enrolled_roster["inference_validity_attestation"]` is explicitly provided, cryptographically verified via `attestation_sha256`, and attests `True` for all prerequisites:
1. **Explicit Symmetry & Composite Non-Positive Null Premise**:
   - **CRITICAL**: Evaluating paired arms on the **same candidate pool with fixed cell weights and independent noise seeds does NOT by itself imply sign-flip symmetry under $H_0$**!
   - Confirmatory p-values require an explicit, independent model premise justifying BOTH (a) exact conditional sign-flip symmetry $P(D_g \text{ given } |D_g|) = P(-D_g \text{ given } |D_g|)$ under the sharp null, AND (b) valid Type-I error control over the **composite non-positive null** ($H_0: \theta \le 0$, e.g., independent symmetric block error distributions with a common non-positive location shift $\theta \le 0$, where stochastic dominance ensures $P_\theta(\text{reject}) \le P_0(\text{reject}) \le \alpha$ for the directional positive rejection rule).
2. **Independent Family Blocks, Pre-Locked Merge Units & `H80` Disclosure**: Homologous/template/clique-related targets are collapsed into independent family blocks $g \in \{1, \dots, G\}$ prior to locking `enrolled_roster`, with zero cross-family shared unknown scoring events and explicit `H80` partial-coverage disclosure. Any correlated blocks MUST have their atomic merge unit and original family weights explicitly locked **BEFORE** unblinding; if whole-block handling cannot be guaranteed, downgrade directly to descriptive.
3. **Pre-Test Dev Power Review (`pretest_power_review_passed: True`)**: Pre-test Dev power/MDE checklist (Section 7.4) passed prior to unblinding.
4. **Mandatory Fail-Closed Fallback**: Whenever `inference_validity_attestation` is omitted, `False`, or has `pretest_power_review_passed = False` / unverified independence, confirmatory gates are blocked with status **`DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION`**, `confirmatory_allowed = False`, and all confirmatory claims remain `False` (descriptive finite-panel reporting only).

### 4.2 Exact Zero-Tolerance Integer Sign-Flip Test (`tau0 = 0`, `tau_tie = 0`, 3 Box Regimes, `m_max = 22`)

- **Exact LCM Integer Arithmetic**: After ONCE-quantized fixed-point utility conversion ($10^{12}$) and exact rational weighting, family sums $D_g$ are cleared by exact LCM denominator into arbitrary-precision integers. All sign-flip sums $\sum s_g D_g$, observed statistic $T_{\text{obs}} = \text{abs}(\sum D_g)$, and inclusive tie counts $\text{abs}(\sum s_g D_g) \ge T_{\text{obs}}$ execute with **exact integer arithmetic (`tau0 = 0`, `tau_tie = 0`)**.
- **Exact Minimum Achievable p-Value**:
  $$p_{\min}(0) = \frac{1}{1}, \qquad p_{\min}(m) = \min\!\left(\frac{1}{1},\, \frac{1}{2^{m-1}}\right) \quad (m \ge 1).$$
- **Exact 3-Regime Product-Box Extrema Theorem (Zero Heuristic Search)**:
  On any product box $B = \prod_{g=1}^G [L_g, H_g]$ with $S_L = \sum_{g=1}^G L_g \le S_H = \sum_{g=1}^G H_g$:
  1. **Positive Box ($S_L > 0$)**: $p(d)$ is coordinatewise monotone non-increasing on $B$, so $p_{\text{wc}} = p(d^L)$, $p_{\text{best}} = p(d^H)$ ($p_{\text{best}} \le p_{\text{wc}}$), and **`direction_pass = True`**.
  2. **Negative Box ($S_H < 0$)**: By exact sign-flip symmetry $p(d) = p(-d)$, $-B = \prod [-H_g, -L_g]$ is a positive box, so $p(d)$ is coordinatewise monotone non-decreasing on $B$: **$p_{\text{wc}} = p(d^H)$**, **$p_{\text{best}} = p(d^L)$** ($p_{\text{best}} \le p_{\text{wc}}$), and **`direction_pass = False`** (e.g., six `-1`s yield exact $p_{\text{wc}} = 1/32$ AND `direction_pass = False` -> `FAIL_DIRECTION`; **NEVER** misreporting sentinel `1.0` as exact $p$!).
  3. **Zero-Crossing Box ($S_L \le 0 \le S_H$)**: Convexity of $B$ guarantees a feasible completion $d^* \in B$ with $\sum d^*_g = 0$, attaining exact **$p_{\text{wc}} = 1/1$**, $p_{\text{best}} = \min(\{p(d^H) \text{ if } S_H > 0\} \cup \{p(d^L) \text{ if } S_L < 0\} \cup \{1/1\})$, and **`direction_pass = False`**.
- **Guaranteed Non-Zero Count (`m_wc`) vs. Evaluated Endpoint Count (`m_endpoint_actual`) & `m_max = 22` Cap**:
  - `m_wc = count(L_g > 0 or H_g < 0)` counts blocks guaranteed non-zero across the entire box (used for the minimum resolution gate `m_wc >= 6`).
  - `m_endpoint_actual = max(count(L_g != 0), count(H_g != 0))` counts actual non-zero blocks at the evaluated box endpoints `d^L`, `d^H`.
  - The hard exact enumeration cap **`exact_max_m = 22`** ($2^{21} = 2{,}097{,}152$ half-space vectors) is enforced strictly against **`m_endpoint_actual`** (NOT just smaller `m_wc`!). Whenever `m_endpoint_actual > 22`, the evaluator emits **`EXACT_ENUM_CAP_EXCEEDED`** and fails closed — never dropping families or substituting unverified approximations.

### 4.3 Ordered 6-Step Single Chain (Exact `§282` Gate IDs & Precise Attribution Scope)

| Chain Step | Gate ID | Elementary Comparison(s) | Confirmatory Attribution Unlocked Upon PASS |
|---|---|---|---|
| **Step 1** | `Gate 1` | `Arm 3 > Arm 1` | SAXS incremental utility over localization alone (both arms share the unified physical gate). |
| **Step 2** | `Gate 2` | `Arm 3 > Arm 2` | **Joint SAXS Specificity** (requires **Gate 1 AND Gate 2**). If ANY enrolled family has `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on `Arm 2`, records `CONTROL_UNIDENTIFIABLE` (full $G$, never `0.0`) and **HALTS** propagation. |
| **Step 3** | `Gate 3a` | `Arm 1 > Arm 0` | **Combined physical-gate + localization gain over unfiltered native** (NOT localization alone; `Arm 0p` remains strictly descriptive-only). |
| **Step 4** | `Gate 3b` | `Arm 1 > Arm 1c` | **Localization Specificity (isolating localization under shared physical gate) & Entry to Gate 4** (requires **Gates 1, 2, 3a, 3b**). If ANY enrolled family has `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on `Arm 1c`, records `CONTROL_UNIDENTIFIABLE` (full $G$, never `0.0`) and **HALTS** propagation. |
| **Step 5** | `Gate 4a` | `Arm 4 (K=1) > Arm 3` | **Additional-Reading Package Gain ONLY** at `K=1` on the full enrolled denominator including non-triggered targets (requires `proxy_audit_cross_verified == True`; does NOT attribute active selection). |
| **Step 6** | `Gate 4b` (**Single IUT**) | `Arm 4 (K=1) > Arm 4_fixed (K=1)` **AND** `Arm 4 (K=1) > Arm 4_rand (K=1)` | **Active-Selection Attribution at `K=1`**: single Intersection-Union Test requiring `proxy_audit_cross_verified == True`, BOTH positive directions (`direction_pass` on fixed AND rand), BOTH resolution gates reported separately (`m_fixed >= 6` AND `m_rand >= 6`), AND `p_IUT = max(p_fixed, p_rand) <= 0.05`. Passing only one baseline FAILS Step 6. |

---

## 5. Four-Role Multi-Process Isolation, Real Unprivileged `nobody (65534:65534)` Kernel `EACCES` Proof & Trusted Proxy

| Role | Process & Privilege Level | Permitted Inputs | Forbidden Inputs | Primary Outputs |
|---|---|---|---|---|
| `oracle_gen` | Trusted Process, Pre-Freeze (`0:0`) | True reference geometries, scenario seeds, query specs | Solver decisions | `sealed_oracle_bundle.json` + `potential_response_tables.json` (`0700`/`0400 0:0`), whitelisted `working_obs.json` (`0444 0:0`), pre-locked `enrolled_roster.json` (`0444 0:0`) |
| `pool_gen` | Unprivileged Process, Pre-Freeze | Sequence / public modeling inputs | True coordinates, sealed vault, `q_hold` | Shared `C10 + 2×S5/200` RAW decoy pool (`0444 0:0`) |
| `proxy_server` | Trusted Separate Process, Solve Phase (`0:0`) | Sealed `potential_response_tables.json` (`0400 0:0`) ONLY | Modifying solver outputs | Fixed-length 128-byte IPC responses over stdio pipes (`close_fds=True`), trusted `proxy_audit_log.json` |
| `blind_solver` | Unprivileged Separate Process (`nobody 65534:65534`, `extra_groups=[]`), Zero-Network | Read-only (`0444 0:0`) `working_obs.json` + RAW decoy pool + stdio pipe to `proxy_server` | Sealed vault (`0700`/`0400 0:0`), `q_hold`, peer/eval outputs (`0755`/`0644 0:0`), unqueried potential table entries, truth labels | Frozen `solver_decisions.json` inside `65534:65534`-owned solver workspace |
| `locked_eval` | Trusted Separate Process, Post-Freeze | Pre-locked `enrolled_roster.json`, frozen `solver_decisions.json`, sealed bundles, public inputs, `proxy_audit_log.json`, mandatory receipts | Modifying solver outputs or re-selecting on `q_hold` | Locked evaluation report with `deterministic_payload`, verified receipts, exact bounds, LOFO, null interval, `q_hold` diagnostic |

### Kernel `EACCES` Isolation Verification & Privilege Honesty
- When Gate 0 executes as `root (0:0)` on Linux, Test 08 spawns `blind_solver` and an explicit unprivileged kernel-isolation probe as real **`uid=65534, gid=65534` (`nobody`) with cleared supplementary groups (`extra_groups=[]`)**, proving real OS **`PermissionError (errno.EACCES)`** on:
  1. Opening `sealed_oracle_bundle.json` (`0400 0:0` inside `0700 0:0` sealed vault) or listing the sealed vault directory,
  2. Modifying `0444 0:0` read-only public inputs (`working_obs_list.json`),
  3. Modifying `0644 0:0` peer outputs or writing into `0755 0:0` peer/evaluator directories.
- When Gate 0 executes under a non-root caller (e.g., UID `65534`), Test 08 gracefully records `os_uid_switch_status = "SKIPPED_NON_ROOT_CALLER"`, verifies real `PermissionError (errno.EACCES)` on `0444` read-only public inputs and independent process isolation, and NEVER claims 4-way kernel UID isolation beyond what was verified.

---

## 6. Anti-Inverse-Crime Simulator, Post-Delivery Wire-Finalized Public Noise & Inference Scorer Contract

| Dimension | Truth Forward Simulator (`oracle_gen`) | Blind Inference Scorer (`blind_solver`) |
|---|---|---|
| **Structural Representation** | Full all-atom coordinates (element-resolved H, C, N, O, P, S) | Coarse-grained reduced model: **1-bead/protein residue (`CA`) + 3-bead/RNA nucleotide (`P`, `C4'`, base centroid)** |
| **Atomic Form Factors** | Exact Cromer–Mann 4-Gaussian + $c$ vacuum X-ray form factors (ITC Vol. C) | Reduced coarse effective Gaussian bead weights (zero Cromer–Mann table) |
| **Displaced Solvent & Hydration** | Explicit per-atom excluded-volume Gaussian term + SE(3)-equivariant, permutation-invariant surface hydration dummy water shell | Coarse empirical bead contrast only (**ZERO explicit hydration shell**) |
| **Debye Accumulator** | Chunked/blocked exact pairwise Debye accumulator ($O(\text{block}^2)$ memory) | Coarse bead chunked Debye on reduced coordinates |
| **Momentum-Transfer Partition** | Continuous disjoint (`q_work`, `gap`, `q_hold`) grid (default `q_work` in `[0.015, 0.22]`, `gap` in `(0.22, 0.26)`, `q_hold` in `[0.26, 0.45]` $\text{Å}^{-1}$) | **Strictly `q_work` ONLY** (`q_hold` never visible or passed) |
| **Post-Delivery `I_work` Precision & Public `sigma_work` / `cov_work` (A1.4 + A1.V3-2)** | Private true noise parameters (`scale_true`, `bg_true`, `sigma_true_work`, `cov_true_work`) stay strictly inside `sealed_oracle_bundle` | Delivered `(q_work, I_work)` are finalized to exact public wire precision (`8` decimals) **FIRST**; `sigma_work` and `cov_work_optional` are computed deterministically ONLY from those finalized public arrays + pre-locked target-independent calibration floor (**0/all-cell bit-exact invariance across runs with identical delivered `I_work`**, ZERO truth or sub-wire leakage) |
| **Identifiability & Fail-Closed Gating** | Generates separated proven-uninformative null regimes AND hard-alias stress scenarios | Strictly `q_work`-only Guinier `Rg`, whitening, nuisance projection with physical scale guard, projected SV check in localization-weak subspace + proper-SE(3) Kabsch RMSD alias guard; emits `SCORED`, `AMBIGUOUS_ALIAS`, `UNIDENTIFIABLE_NULL`, or `INVALID_NUMERIC` |

---

## 7. Proven-Uninformative Null FP Definition, Partial Coverage, VRAM Ceiling & Verified Dev MDE Plan

### 7.1 Objective Null-Regime FP Event Definition, Family Aggregation & Interval Reporting

1. **Strict Proven-Uninformative Null Eligibility (NEVER Equating "Scrambled" by Name)**:
   - Only mathematically **proven-uninformative** null regimes are admitted to the `G_null` denominator:
     - `ENANTIOMORPH`: exact mirror-image candidate pair with mathematically identical pairwise distance spectrum at all $q$; objective target-level FP event = `1` iff `Arm 3` fails to abstain (`saxs_applied == True`, `saxs_status == "SCORED"`), `0` iff `Arm 3` abstains (`saxs_applied == False`), `?` if target output is missing/faulted (`UNKNOWN_UNMEASURED`).
     - `PURE_BG`: pure flat background with zero macromolecular scattering signal; objective target-level FP event = `1` iff `Arm 3` fails to abstain (`saxs_applied == True`), `0` iff `Arm 3` abstains, `?` if faulted.
     - `PROVEN_EXACT_UNINFORMATIVE_NULL`: any additional regime accompanied by an explicit mathematical proof of zero scattering information between candidate poses; **NEVER** admitting an unproven `"scrambled"` label by name alone!
   - **Hard-Alias Stress Scenarios Strictly Separate (`equal-Rg` is NOT Uninformative!)**: Equal-`Rg` distant aliases (`EQUAL_RG_ALIAS`, classification `HARD_ALIAS_STRESS`) can still differ genuinely at mid/high-$q$ and are reported separately under `hard_alias_stress_abstention`, never pooled into `G_null`.
2. **Exact Family-Level Tri-State (`0` / `1` / `?`) Aggregation**:
   - Within each proven-uninformative null family $g \in \{1, \dots, G_{\text{null}}\}$:
     - If **ANY** cell in family $g$ has known FP (`1`) -> family $g$ state = **`1`**,
     - Else if **ALL** cells in family $g$ are decidable and have `0` -> family $g$ state = **`0`**,
     - Else (zero known `1`s and at least one `?`) -> family $g$ state = **`?`**.
3. **Exact Interval & Finite-Sample Clopper–Pearson Honesty**:
   - If $G_{\text{null}} = 0$, emit **`NO_ESTIMAND`**.
   - For $G_{\text{null}} \ge 1$, report exact compatible FPR point-estimate interval:
     $$\left[\frac{\text{known\_fp}}{G_{\text{null}}},\; \frac{\text{known\_fp} + \text{unknown\_fp}}{G_{\text{null}}}\right]$$
     together with exact two-sided Clopper–Pearson 95% binomial bounds (lower bound at `known_fp`, upper bound at `known_fp + unknown_fp`, explicitly assuming i.i.d. Bernoulli family indicators):
     - `0 / 11` (zero unknowns) -> exact 95% Clopper–Pearson CI = **`[0.00%, 28.49%]`** (upper bound **`28.49%`**).
     - `0 / 22` (zero unknowns) -> exact 95% Clopper–Pearson CI = **`[0.00%, 15.44%]`** (upper bound **`15.44%`**).
     - Small finite null panels serve as bounded empirical sanity checks and **NEVER** claim tight FPR control (e.g., $\le 5\%$).

### 7.2 `H80` Partial-Coverage Disclosure

- Reference-side Rfam coverage on `H80` in Card #8 `V1.9` is explicitly disclosed as **`PARTIAL (18/80 assessed, 62/80 missing)`**.
- For the `(known_h80_shared=False, candidate_short_rna=False)` cell, reports MUST distinguish **entry-level `19` entries** vs. **component-OR `11` cliques** (where neither H80-assessed sharing nor candidate `<10 nt` short-RNA flag was observed; these two summary counts do NOT prove that all 19 entries lie inside those 11 cliques because mixed cliques may contain unmarked entries, and NEITHER count proves adequate coverage or RNA independence). Any strict RNA-unseen subset requires BOTH candidate-side and reference-side adequate coverage plus independent deduplication and may be empty or `UNDECIDABLE` without claiming absence.

### 7.3 Compute & VRAM Ceiling Sentinel Plan

- Stage 0 Gate-0 verification runs strictly on CPU with bounded RAM ($O(\text{block\_size}^2)$ Debye accumulator).
- Downstream GPU pool-generation / `LocalRel v3` stages enforce a hard **`60 GiB` H800 incremental VRAM ceiling** guarded by a pre-flight & runtime VRAM sentinel that logs peak allocation and aborts/backs off chunk sizes before crossing the ceiling.

### 7.4 Verified Normal MDE80 Planning Sensitivity Reference & Pre-Test Dev Power Checklist

**Planning Sensitivity Scope ONLY**: The Normal model $D_g \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\delta \sigma_D, \sigma_D^2)$ below is a **planning sensitivity reference ONLY** (NOT a distributional assumption of the confirmatory exact sign-flip test and NOT sufficient by itself to pass Dev power review). All unverified approximate rows are explicitly excluded; every numerical MDE80 entry below is verified to 5 decimal places by exact analytic formula or exact 1D numerical quadrature (`scipy.integrate.quad`, `epsabs = epsrel = 1e-13`, `scipy.optimize.brentq`, `xtol = rtol = 1e-13`):

| Effective Non-Zero Families ($m$) | Two-Sided $\alpha$ | Exact $p_{\min}(m)$ | Testable? | Verified 80% Power $\text{MDE}_{80} / \sigma_D$ (Normal Planning Sensitivity ONLY) | Exact Mathematical / Quadrature Recipe |
|---|---|---|---|---|---|
| $m = 0$ | $0.05$ | $1/1 = 1.000000$ | **NO** | $\infty$ (untestable) | Exact $p_{\min}(0) = 1/1 > \alpha$. |
| $1 \le m \le 5$ | $0.05$ | $\ge 1/16 = 0.062500$ | **NO** | $\infty$ (untestable) | Exact $p_{\min}(m) = 2^{-(m-1)} > 0.05$ (`UNTESTABLE_INSUFFICIENT_M`). |
| $m = 6$ | $0.05$ | $1/32 = 0.031250$ | Yes | **`1.79274`** | Exact closed form: positive direction + $p \le 0.05$ requires unanimous 6/6 positive, so $\Phi(\delta)^6 = 0.80 \implies \delta = \Phi^{-1}(0.80^{1/6}) = 1.79273672\dots$ |
| $m = 7$ | $0.05$ | $1/64 = 0.015625$ | Yes | **`1.33182`** | Exact 1D quadrature: allows $\le 3/64 = 0.046875 \le 0.05$ (either 7/7 positive, or exactly 1 negative $D_{\text{neg}} = -Y < 0$ smaller than the 2nd-smallest positive $X_{(2)}$). Root of $\Phi(\delta)^7 + 7 \int_0^\infty \phi(y+\delta)[\Phi(\delta-y)^6 + 6(\Phi(y-\delta)-\Phi(-\delta))\Phi(\delta-y)^5]\,dy = 0.80$, giving $\delta = 1.33182307\dots$ |
| $m = 7$ | $0.025$ | $1/64 = 0.015625$ | Yes | **`1.86096`** | Exact closed form: positive direction + $p \le 0.025$ requires unanimous 7/7 positive ($\le 1/64$), so $\Phi(\delta)^7 = 0.80 \implies \delta = \Phi^{-1}(0.80^{1/7}) = 1.86095998\dots$ |
| $8 \le m \le 22$ | $0.05$ | $2^{-(m-1)}$ down to $2^{-21}$ | Yes | Calibrated via Dev joint simulation | Exact $2^{m-1}$ sign-flip enumeration up to `exact_max_m = 22` ($2{,}097{,}152$ half-space vectors); larger-$m$ planning power is evaluated on Dev via full joint empirical/Monte-Carlo simulation rather than unverified marginal Normal approximations. |
| $m_{\text{endpoint\_actual}} > 22$ | $0.05$ | N/A | **CAP EXCEEDED** | N/A (`EXACT_ENUM_CAP_EXCEEDED`) | Fails closed against `m_endpoint_actual` without dropping families; requires a separate pre-locked protocol revision. |

**Random Trigger-Count Warning (`E[triggered] >= 6` Does NOT Guarantee `m >= 6`!)**:
- For Gate 4a / 4b, the number of triggered families $N_{\text{trig}} \sim \text{Binomial}(G, \pi_{\text{trig}})$ is random, and post-trigger zero differences further reduce $m \le N_{\text{trig}}$.
- Even assuming zero post-trigger ties, **`G = 12` enrolled families with trigger probability `p_trig = 0.5` has `E[triggered] = 6.0`, yet `P(m >= 6) = 2510 / 4096 = 0.612793`** (a 38.72% risk of failing the $m \ge 6$ resolution gate before testing begins!). Therefore planning MUST evaluate the full probability distribution of $(N_{\text{trig}}, m_{\text{wc}})$, NEVER relying on $E[\text{triggered}] \ge 6$.

**Complete Pre-Test Dev MDE Dependency Checklist (All 8 Items Required Prior to Setting `pretest_power_review_passed = True`)**:
1. **Pre-Specified Meaningful Effect ($\Delta_{\text{meaningful}}$)**: Lock the minimum scientifically meaningful gain on fixed-slot `LocalRel v3` delivery-inclusive `PR-DockQ` before evaluating Dev power.
2. **Joint Distribution Across Shared Arms & Both Step 6 IUT Legs**: Model cross-arm correlation across all shared arms (`Arm 0, 1, 1c, 2, 3, 4 (K=1), 4_fixed (K=1), 4_rand (K=1)`) and specifically the joint distribution of BOTH Step 6 IUT legs (`Arm 4 (K=1) - Arm 4_fixed (K=1)` AND `Arm 4 (K=1) - Arm 4_rand (K=1)`).
3. **Post-Trigger Ties**: Account explicitly for triggered families where paired differences equal `0`, reducing $m_{\text{wc}}$ strictly below $N_{\text{trig}}$.
4. **Missingness & Deliverability**: Incorporate empirical Dev `UNKNOWN_UNMEASURED` and `PROVABLY_UNDELIVERED` rates and their impact on box width $[L_g, H_g]$, $m_{\text{wc}}$, and worst-case $p_{\text{wc}}$.
5. **Dev Estimation Uncertainty**: Propagate finite-Dev uncertainty in estimated dispersion $\hat{\sigma}_D$, trigger rate $\hat{\pi}_{\text{trig}}$, tie rate, and cross-arm correlations (reporting lower-confidence power, not only plug-in point power).
6. **Joint 6-Step Gatekeeping Power**: Evaluate joint sequential power to reach each target claim through all preceding gates (Gates 1 through 6), not marginal single-gate power in isolation.
7. **Automatic Pre-Test Downgrade Rule**: If pre-test Dev power for the target confirmatory claim falls below the pre-locked target, record `pretest_power_review_passed = False` inside `enrolled_roster["inference_validity_attestation"]`, automatically locking the Confirm evaluation into `DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION`.
8. **Zero Post-Hoc Sample Expansion**: Adding families, altering trigger thresholds, relaxing `alpha`/`min_m`, or re-running Confirm after unblinding is strictly prohibited.

---

## 8. Final Pre-Test Lock Table (Required Before Confirm Unblinding)

Every item below MUST be frozen in versioned canonical JSON and hashed into the append-only exposure ledger BEFORE any single unblinding of Confirm:

| Lock Domain | Locked Artifact / Field | Binding Mechanism & Governance Rule |
|---|---|---|
| **Protocol Parameters** | `enrolled_roster["protocol_lock"]` (`alpha=0.05`, `min_m=6`, `exact_max_m=22`, `quantization_mode="FIXED_POINT_1E12_ROUND_HALF_EVEN"`, `evaluation_mode="CONFIRMATORY"`) | Hashed into `enrolled_roster_sha256`, `evaluator_lock_sha256`, and report `deterministic_payload`; fail-closed `ValueError` on any caller parameter conflict. |
| **Trigger Thresholds** | `trigger_prob_threshold = 0.85`, `trigger_margin_threshold = 1.5`, `saxs_status == "AMBIGUOUS_ALIAS"`, `posterior_beta = 1.0`, `DEFAULT_SOLVER_CONFIG` | Frozen prior to blind solving; any threshold exploration occurs strictly on Dev and never after unblinding. |
| **Paired Perturbation & Simulator Seeds** | `master_seed`, deterministic PCG64 derivation tuples `(master_seed, family_id, scenario_id, rep_id)`, per-family independent noise seeds, `Arm 4_rand` public seed `(anon_target_id, scenario_spec_id, "Arm 4_rand", "K=<K>")`, `Arm 1c` / `Arm 2` deterministic scramble seeds | Frozen before `oracle_gen`; independent noise seeds across enrolled families; 2x cold-start bit-exact SHA-256 verified. |
| **`PR-DockQ` Mapping Version & `LocalRel v3` Contract** | Exact `PR-DockQ` scorer version ID, `LocalRel v3` executable/config digest, `primary_timepoint = "fixed_slot_localrel"`, `hpolish_used = False`, `UTILITY_FIXED_POINT_SCALE = 10^12` (`ROUND_HALF_EVEN`), 6-part scoring event keys | Bound into `expected_utility_table_sha256` and per-bundle `ground_truth_eval_sha256`; missing utility keys raise `ValueError`. |
| **`dualtrack_registry_v3` Partition Binding** | Frozen `dualtrack_registry_v3` Dev vs. Confirm partition manifest SHA-256, zero target/clique overlap, explicit `H80` partial-coverage disclosure (`18/80 assessed, 62/80 missing`) | Bound into `enrolled_roster_sha256` and verified in `inference_validity_attestation` (`family_independence_verified`, `h80_partial_coverage_disclosed`). |
| **Inference-Validity & Power Attestation** | `enrolled_roster["inference_validity_attestation"]` (`null_hypothesis`, `exchangeability_symmetry_basis`, `composite_nonpositive_null_condition`, `pretest_power_review_passed`, `attestation_sha256`) | Defaults strictly to `False`; omission or `False` blocks all confirmatory gates (`DESCRIPTIVE_ONLY_NO_VALIDITY_ATTESTATION`). |
| **Single Unblinding Policy** | Exactly one confirmatory run of `evaluate_card9_locked` per locked `enrolled_roster_sha256` | Zero post-unblinding parameter changes, zero post-hoc sample expansion; any exploratory sensitivity analysis requires a separate `DESCRIPTIVE_SENSITIVITY` run (`confirmatory_allowed = False`). |
| **Cryptographic Exposure Ledger** | Append-only ledger recording every Dev/Confirm access + all mandatory SHA-256 receipts (`enrolled_roster_sha256`, `evaluator_lock_sha256`, `expected_solver_decisions_sha256`, `proxy_audit_deterministic_sha256`, `utility_table_sha256`, `fault_receipt_sha256`, `attestation_sha256`, `eval_report.deterministic_payload_sha256`) | All receipts mandatory in `CONFIRMATORY` mode; any missing or mismatched receipt fails closed with `ValueError`. |
