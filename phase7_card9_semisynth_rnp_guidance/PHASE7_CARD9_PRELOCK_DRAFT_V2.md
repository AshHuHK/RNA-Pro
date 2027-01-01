# Phase 7 Card #9 (Stage A1) — Formal Pre-Lock Draft V2

- **Document ID**: `PHASE7_CARD9_PRELOCK_DRAFT_V2`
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
  - Stage 0 Gate-0 verification operates exclusively on anonymous synthetic geometries and verifies bit-exact 2x cold-start reproducibility with explicit logging of child subprocess flags (`-I -B` and `-O`).

---

## 1. Locked Scope, Modality, and Staging Boundaries

1. **Stage A1 Scope (This Pre-Lock)**:
   - **Fixed-Pool Reranking ONLY** over the shared pre-generated `C10 + 2×S5/200` RAW candidate pool.
   - All strategies receive the exact same candidate pool per target/scenario/replicate; no coordinate modification, docking refinement, or generative sampling occurs inside Stage A1 blind solving.
2. **Stage A2 Deferral**:
   - Terminal `SE(3)` pose search / local coordinate refinement (**Stage A2**) is **explicitly deferred** to a separate, later pre-lock protocol.
   - Entry to Stage A2 is strictly contingent on Dev Stage A1 results passing pre-specified alias/miss diagnostic gates and never inherits confirmatory error budget from Stage A1.
3. **Single Locked Scattering Modality**:
   - **X-ray SAXS ONLY** (small-angle X-ray scattering in solution).
   - **SANS (small-angle neutron scattering / H-D contrast variation) is explicitly EXCLUDED.** Zero dual-modality claims, contrasts, or extrapolations are permitted.

---

## 2. Exact Strategy Matrix: 9 Strategies / 12 Budget Results & Unified Physical Gate

Every enrolled target–scenario–replicate cell is evaluated across **9 named strategies** yielding **12 distinct budget results**.

### 2.1 Unified Physical Validity Gate Contract

- **Native `Arm 0` ONLY** is evaluated on the unfiltered RAW candidate pool (strictly native confidence score + deterministic canonical `candidate_id` tie-break).
- **ALL comparable guided and control arms** (`Arm 0p`, `Arm 1`, `Arm 1c`, `Arm 2`, `Arm 3`, `Arm 4 (K=1/2)`, `Arm 4_fixed (K=1/2)`, `Arm 4_rand (K=1/2)`) share the **EXACT SAME**:
  1. Pre-locked physical-validity mask (`physical_pass`),
  2. Empty-set fallback rule (if zero candidates pass `physical_pass`, fall back identically to the full RAW pool with status `FILTER_EMPTY_FALLBACK_FULL_POOL`),
  3. Native score normalization over the gated candidate subset,
  4. Unified total-score combination, softmax posterior, and canonical tie-break.

### 2.2 Six Non-Query Strategies (`K = 0`)

| # | Budget Key | Role in Confirmatory Chain | Specification |
|---|---|---|---|
| 1 | `Arm 0` | Confirmatory baseline (Gate 3a) | **Native Top-1 (Unfiltered)**: Ranks the full RAW pool strictly by native model confidence score with deterministic canonical `candidate_id` tie-break. |
| 2 | `Arm 0p` | **Strictly Descriptive-Only** | Unified physical-validity gate + native score normalization + deterministic tie-break. Excluded from confirmatory gatekeeping to prevent baseline shopping. |
| 3 | `Arm 1` | Confirmatory (Gates 1, 3a, 3b) | **Unified Physical Gate + Outlier-Robust Sparse Interface Localization ONLY** (no SAXS): explicitly separates observation opportunity vs. dropout (**dropout is NEVER negative evidence**), applies contaminated-mixture outlier robustness against false positives, deduplicates duplicate sources (**zero double voting**), quarantines mutually exclusive conflicts, and enforces **equivalent-copy permutation invariance**. |
| 4 | `Arm 1c` | Confirmatory specificity control (Gate 3b) | **Unified Physical Gate + Orbit-Aware Working-Side Legal Scrambled Localization Control**: matches exact active/empty/unavailable count, missingness pattern, residue-group cardinalities, and copy-equivalence ambiguity class structure of `Arm 1` via a working-side derangement strictly outside every candidate's equivalent-copy orbit that genuinely changes the equivalent-copy-canonicalized distance multiset across gated candidates. Emits `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` (with `selected_candidate_id = None`) if no orbit-changing legal scramble exists; never silently reuses `Arm 1` or `Arm 0`. |
| 5 | `Arm 2` | Confirmatory specificity control (Gate 2) | **Unified Physical Gate + Localization + Noise-Preserving Legal Scrambled SAXS Control**: retains `Arm 1` localization and replaces `I_work` by first whitening working-block residuals using exact working-block noise variance/Cholesky, applying a deterministic orthogonal signed permutation to mid/high-`q` whitened residuals while leaving low-`q` Guinier points untouched, and un-whitening so the exact heteroscedastic noise variance/covariance structure and working-block `Rg` compatibility are demonstrably preserved. Emits `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` (with `selected_candidate_id = None`) if impossible. |
| 6 | `Arm 3` | Confirmatory (Gates 1, 2, 4a) | **Unified Physical Gate + Joint Localization + Conditional X-ray SAXS on `q_work` ONLY**: combines `Arm 1` localization with inference-side coarse Debye SAXS scoring strictly on `q_work`, gated by working-block identifiability/alias/numeric checks (abstains to `Arm 1` when SAXS is `AMBIGUOUS_ALIAS`, `UNIDENTIFIABLE_NULL`, or `INVALID_NUMERIC`). |

### 2.3 Three Query Strategies (`K = 1` Primary, `K = 2` Secondary Descriptive -> 6 Budget Results)

All three query strategies share:
- **Fixed Parent & Unified Physical Gate**: `Arm 3` (identical gated candidate subset, prior scores, and posterior before querying),
- **Unified Decoder**: delivered `OK` query responses enter the exact same outlier-robust localization likelihood fused with `Arm 3` conditional SAXS + native tie-break (`EMPTY`/`UNAVAILABLE` contribute `0.0`),
- **Pre-Locked Ambiguity Trigger**: queries are triggered solely when `Arm 3` exhibits **Top-1 posterior probability below threshold** (`p_top1 < trigger_prob_threshold`), top-2 score margin below `trigger_margin_threshold`, or `saxs_status == "AMBIGUOUS_ALIAS"`. Non-triggered targets consume `0` queries and **remain in the full enrolled denominator** (intent-to-treat),
- **Independent Bounded Trusted-Proxy Sessions**: each `(target, strategy)` receives an isolated session hosted by the separate-process trusted query proxy holding the sealed `potential_response_table` and authoritative strategy quota table (`K` is NEVER caller-controlled); query answers are **NEVER** shared across arms or budgets,
- **Budget Hierarchy**: **`K = 1` is the SOLE primary Gate 4 confirmatory budget**; **`K = 2` is strictly secondary descriptive**.

| # | Budget Keys | Selection Policy |
|---|---|---|
| 7–8 | `Arm 4 (K=1)` **[PRIMARY]**, `Arm 4 (K=2)` **[SECONDARY]** | **Active Expected-Disambiguation Selector**: selects the unqueried menu key maximizing **deterministic numerical quadrature mutual information** $I(C; Y_{\text{qkey}})$ under the current candidate posterior. Constructs each candidate's full equivalent-copy Gaussian mixture density $p(y \mid C = c)$ and computes its true conditional mixture entropy $H(Y \mid C = c)$ on the SAME mode-clustered quadrature grid (`step <= 0.1 * sigma`, `+/- 7 * sigma` tails, numerical accuracy `< 1e-11`, guaranteeing $0 \le I(C; Y) \le H(C)$ and exact `0.0` on identical mixtures; explicitly termed numerical quadrature, NOT exact analytic MI). At `K = 2`, step 2 may adaptively depend on delivered response #1. |
| 9–10 | `Arm 4_fixed (K=1)` **[PRIMARY]**, `Arm 4_fixed (K=2)` **[SECONDARY]** | **Non-Adaptive Fixed-Protocol Baseline**: deterministically pre-commits its ordered query key(s) upfront from the public blind menu **BEFORE** the trusted proxy opens the session. The trusted proxy enforces strict step-by-step pre-commitment compliance and rejects any deviation. |
| 11–12 | `Arm 4_rand (K=1)` **[PRIMARY]**, `Arm 4_rand (K=2)` **[SECONDARY]** | **Deterministic Seeded-Random Baseline**: selects $K$ distinct keys uniformly without replacement via a deterministic RNG seeded strictly from public `(anon_target_id, scenario_spec_id, "Arm 4_rand", "K=<K>")`. |

---

## 3. External Pre-Locked Roster, Scoring Timepoints, Missingness & Shared-Event Joint Completion

1. **External Pre-Locked `enrolled_roster` & Full Cryptographic Binding**:
   - Post-freeze evaluation requires an explicit external `enrolled_roster` locked prior to unblinding that specifies all enrolled non-null families, cells `(anon_target_id, scenario_id, rep_id)`, fixed non-negative cell weights summing to `1` per family, all null-regime targets (with explicit regime classification), and all 12 required budget keys.
   - The evaluator **recomputes from canonical JSON** (NEVER trusting or echoing claimed digest fields) and cross-verifies all five cryptographic bindings:
     1. `blind_pool_sha256`,
     2. `working_obs_sha256` (after strict nested-whitelist validation),
     3. sealed `potential_response_table_sha256`,
     4. `solver_decisions_deterministic_payload_sha256`,
     5. `evaluator_lock_sha256`.
   - Duplicate target/cell IDs, extra unexpected targets, missing sealed bundles, missing solver decisions without a pre-locked runtime fault record, missing budget keys, transcript mismatches, or any hash mismatch **fail closed (`ValueError`)**. Only explicit pre-locked runtime fault records permit missing solver outputs, preserving the **FULL planned denominator $G$** with explicit `UNKNOWN_UNMEASURED` (`? -> [0, 1]`) or `PROVABLY_UNDELIVERED` (`0.0`) intervals — **never** silently dropping a missing family (e.g., never shrinking $G=7 \to G=6$).
2. **Single Pre-Locked Primary Scoring Timepoint & Re-Selection Honesty**:
   - **PRIMARY**: Fixed-slot `LocalRel v3` delivery-inclusive `PR-DockQ` utility $U \in [0, 1]$ evaluated on the **Top-1 candidate slot selected on the shared `C10 + 2×S5/200` RAW pool**.
   - **SECONDARY (Strictly Descriptive)**:
     - `raw_before_localrel`: `PR-DockQ` of the RAW-selected Top-1 slot before `LocalRel v3`.
     - `post_localrel_reselect`: re-ranking after `LocalRel v3` relaxation. **NEVER copies fixed-slot results**: if post-`LocalRel` re-selected decisions were not provided, the evaluator explicitly reports `status = "NOT_COMPUTED"` (and fails closed if only partially provided).
   - **Zero `Hpolish`**: `Hpolish` is completely prohibited across all primary and secondary evaluations.
3. **Missing Slot Keys, Delivery-Inclusive Utility & Exact Shared-Scoring-Event Joint Completion**:
   - **Measured delivered candidate**: $U = \text{PR-DockQ} \in [0, 1]$, exact interval $[U, U]$.
   - **Provably undelivered**: ONLY candidates with explicit documented delivery/relaxation failure (`status = "PROVABLY_UNDELIVERED"`) receive exact $U = 0.0$ ($[0, 0]$).
   - **Missing utility dictionary key**: **NEVER** silently treated as `0.0`; raises a contract error (`ValueError`) unless explicitly recorded as `UNKNOWN_UNMEASURED` (`? -> [0, 1]`).
   - **Unidentifiable scrambled control (`UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE`)**: recorded as `CONTROL_UNIDENTIFIABLE` (NEVER scored as `0.0` delivery failure!).
   - **Exact Shared-Scoring-Event Joint Completion**:
     - Every scored utility entry carries the 6-part scoring event key `(target_id, scenario_id, replicate_id, candidate_id, scoring_timepoint, delivery_event_id)`.
     - Within each family $g$, paired differences $D_g(a, b) = \sum_{(s,r)} w_{s,r}(U^{(a)}_{g,s,r} - U^{(b)}_{g,s,r})$ aggregate signed weights ($+w$ and $-w$) by scoring event key **FIRST** before applying interval bounds. When two arms select the **exact same delivered final object and scoring event** (e.g., non-triggered `Arm 4 == Arm 3`, or both arms selecting the same unknown `?` slot), $+w - w = 0$ cancels cleanly to exact $[0, 0]$.
     - Fixed pre-locked weights $\sum_{(s,r)} w_{s,r} = 1$ are **NEVER** re-normalized on missingness; $G = 0$ emits `NO_ESTIMAND`.
     - **Conservative Outer Bound Labeling**: Cross-family bounds are labeled `EXACT_JOINT_PRODUCT_BOX` **ONLY** when full event-key provenance is present and zero unknown `?` events are shared across distinct families (or `EXACT_POINT` when zero unknowns exist). Whenever cross-family joint attainability is not proven, bounds are explicitly labeled **`CONSERVATIVE_OUTER_BOUND`** (never falsely called "exact").

---

## 4. Inference-Validity Gate, Exact Zero-Tolerance Sign-Flip Test & 6-Step Gatekeeping

### 4.1 Explicit Pre-Confirmatory Inference-Validity Gate

Confirmatory p-values are valid **ONLY** if all three inferential prerequisites hold prior to unblinding:
1. **Null Hypothesis ($H_0$)**: Within each independent enrolled family block $g \in \{1, \dots, G\}$, the paired utility difference $D_g(a, b)$ is symmetrically distributed around $0$ under $H_0$: $P(D_g \mid |D_g|) = P(-D_g \mid |D_g|)$.
2. **Independent Sign-Flip Blocks**: All homologous/template/clique-related targets are collapsed into a single family block $g$ before locking `enrolled_roster`, with zero cross-family shared structural leakage or shared unknown scoring events.
3. **Exchangeability / Symmetry Basis**: Paired strategies are evaluated deterministically on identical candidate pools per target cell with independent per-family semi-synthetic noise seeds and fixed pre-locked cell weights.
4. **Mandatory Fallback Rule**: If family independence, cross-family deduplication (including unresolved `H80` missing reference coverage), or sign-symmetry assumptions cannot be verified, the entire confirmatory chain automatically downgrades to **`DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY`** (all confirmatory claims remain `False`; only descriptive summaries are reported).

### 4.2 Exact Zero-Tolerance Fixed-Point Sign-Flip Test (`tau0 = 0`, `tau_tie = 0`, `m_max = 22`)

- **Exact Fixed-Point / Rational Integer Arithmetic**:
  - Locked utilities and weights are converted to exact `fractions.Fraction` (fixed-point scale $10^{12}$ or exact decimal rational) and cleared by exact LCM common denominator into arbitrary-precision integers.
  - All sign-flip sums $\sum_{g=1}^G s_g D_g$, observed statistic $T_{\text{obs}} = \left|\sum_{g=1}^G D_g\right|$, non-zero block count $m = \#\{g : D_g \ne 0\}$, and inclusive tie comparisons $\left|\sum s_g D_g\right| \ge T_{\text{obs}}$ execute with **exact integer arithmetic (`tau0 = 0`, `tau_tie = 0`)** — **ZERO** dropping of near-zero terms that disagree with $T_{\text{obs}}$ and **ZERO** completion-dependent adaptive tolerances.
- **Exact Product-Box Extrema Theorem (Zero Heuristic Search)**:
  - On any positive product box $B = \prod_{g=1}^G [L_g, H_g]$ with $\sum_{g=1}^G L_g > 0$, for every $d \in B$ and sign vector $s \in \{-1, +1\}^G$:
    $$\left|\sum_g s_g d_g\right| \ge \sum_g d_g \iff \left(\sum_{g : s_g = -1} d_g \le 0\right) \text{ or } \left(\sum_{g : s_g = +1} d_g \le 0\right).$$
  - Therefore $p(d)$ is **provably coordinatewise monotone non-increasing** on $B$: for every $d \in B$, $p(d^H) \le p(d) \le p(d^L)$. The exact worst-case p-value is $p_{\text{wc}} = p(d^L)$, the exact best-case p-value is $p_{\text{best}} = p(d^H)$, and $p_{\text{best}} \le p_{\text{wc}}$ holds universally.
  - When $\sum_{g=1}^G L_g \le 0$, direction fails under worst-case completion (`FAIL_DIRECTION`, $p_{\text{wc}} = 1.0$; if $\sum H_g > 0$, the box crosses $\sum d_g = 0$ where exact $p = 1.0$).
- **Resolution Gate & `m_max = 22` Enumeration Cap**:
  - Minimum achievable two-sided exact sign-flip p-value is $p_{\min}(m) = 2^{-(m-1)}$:
    - $m \le 5$: $p_{\min}(5) = 0.0625 > 0.05$ (**untestable at $\alpha = 0.05$**),
    - $m = 6$: $p_{\min}(6) = 0.03125 \le 0.05$ (**minimum required resolution gate: $m_{\text{wc}} \ge 6$**),
    - $m = 7$: $p_{\min}(7) = 0.015625 \le 0.025$ (documented threshold for $\alpha = 0.025$).
  - **Hard Exact Enumeration Cap (`m_max = 22`)**: Exact $2^{m-1}$ enumeration is capped at $m_{\max} = 22$ ($2^{21} = 2{,}097{,}152$ half-space sign vectors). If $m > 22$, the evaluator emits **`EXACT_ENUM_CAP_EXCEEDED`** and fails closed — **NEVER** silently dropping families or silently substituting an unverified approximation.
- **Elementary Pass Criteria (ALL required simultaneously)**:
  1. Inference-validity gate passed,
  2. No enrolled family has `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on either compared arm,
  3. Enumeration within cap ($m \le 22$),
  4. Resolution gate: $m_{\text{wc}} \ge 6$,
  5. Positive overall minimum mean under worst-case completion: $\bar{L} > 0$,
  6. Exact rational worst-case p-value: $p_{\text{wc}} \le \alpha = 0.05$,
  7. All preceding steps in the single chain have PASSED.

### 4.3 Ordered 6-Step Single Chain (Exact `§282` Gate IDs)

| Chain Step | Gate ID | Elementary Comparison(s) | Confirmatory Attribution Unlocked Upon PASS |
|---|---|---|---|
| **Step 1** | `Gate 1` | `Arm 3 > Arm 1` | SAXS incremental utility over localization alone. |
| **Step 2** | `Gate 2` | `Arm 3 > Arm 2` | **Joint SAXS Specificity** (requires **Gate 1 AND Gate 2**). If ANY enrolled family has `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on `Arm 2`, records `CONTROL_UNIDENTIFIABLE` (full $G$, never `0.0`) and **HALTS** propagation. |
| **Step 3** | `Gate 3a` | `Arm 1 > Arm 0` | Localization incremental utility over unfiltered Native Top-1. |
| **Step 4** | `Gate 3b` | `Arm 1 > Arm 1c` | **Localization Specificity & Entry to Gate 4** (requires **Gates 1, 2, 3a, 3b**). If ANY enrolled family has `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on `Arm 1c`, records `CONTROL_UNIDENTIFIABLE` (full $G$, never `0.0`) and **HALTS** propagation. |
| **Step 5** | `Gate 4a` | `Arm 4 (K=1) > Arm 3` | **Additional-Reading Package Gain ONLY** at `K=1` on the full enrolled denominator including non-triggered targets (does NOT attribute active selection). |
| **Step 6** | `Gate 4b` (**Single IUT**) | `Arm 4 (K=1) > Arm 4_fixed (K=1)` **AND** `Arm 4 (K=1) > Arm 4_rand (K=1)` | **Active-Selection Attribution at `K=1`**: single Intersection-Union Test requiring BOTH positive directions ($\bar{L}_{\text{fixed}} > 0$ and $\bar{L}_{\text{rand}} > 0$), BOTH resolution gates reported separately ($m_{\text{fixed}} \ge 6$ AND $m_{\text{rand}} \ge 6$), AND $p_{\text{IUT}} = \max(p_{\text{fixed}}, p_{\text{rand}}) \le 0.05$. Passing only one baseline FAILS Step 6. |

---

## 5. Four-Role Multi-Process Isolation & Trusted Proxy Architecture

| Role | Process & Trust Level | Permitted Inputs | Forbidden Inputs | Primary Outputs |
|---|---|---|---|---|
| `oracle_gen` | Trusted Process, Pre-Freeze | True reference geometries, scenario seeds, query specs | Solver decisions | `sealed_oracle_bundle.json` + `potential_response_tables.json` (`0700`/`0400`), whitelisted `working_obs.json` (`0444`), pre-locked `enrolled_roster.json` (`0444`) |
| `pool_gen` | Unprivileged Process, Pre-Freeze | Sequence / public modeling inputs | True coordinates, sealed vault, `q_hold` | Shared `C10 + 2×S5/200` RAW decoy pool (`0444`) |
| `proxy_server` | Trusted Separate Process, Solve Phase | Sealed `potential_response_tables.json` ONLY | Modifying solver outputs | Fixed-length 128-byte IPC responses over stdio pipes (`close_fds=True`), trusted `proxy_audit_log.json` |
| `blind_solver` | Unprivileged Separate Process, Zero-Network | Read-only (`0444`) `working_obs.json` + RAW decoy pool + stdio pipe to `proxy_server` | Sealed vault, `q_hold`, unqueried potential table entries, truth labels/PR-DockQ | Frozen `solver_decisions.json` (with recomputable `deterministic_payload_sha256`) |
| `locked_eval` | Trusted Separate Process, Post-Freeze | Pre-locked `enrolled_roster.json`, frozen `solver_decisions.json`, sealed bundles, public inputs, `proxy_audit_log.json` | Modifying solver outputs or re-selecting on `q_hold` | Confirmatory 6-step gate report, verified 5-hash bindings, exact bounds, LOFO, null diagnostic, `q_hold` diagnostic |

### Explicit Privilege Honesty & Verification Controls
- On hosts with fewer than 4 distinct OS UIDs or containers running as UID 0 (where POSIX DAC permission bits are bypassed by `root`), this protocol **explicitly discloses** `running_as_uid0_dac_bypass_disclosed = True` and **NEVER claims 4-way kernel UID isolation**.
- Boundary integrity is enforced and programmatically verified via six controls:
  1. **Real separate OS subprocesses** (`close_fds=True`, verified distinct PIDs and disjoint working directories),
  2. **Filesystem permission modes & pre/post SHA-256 immutability verification** (`0700`/`0400` sealed vault, `0444` read-only public inputs and frozen outputs; explicit `EACCES` check when running non-root, pre/post immutability audit always),
  3. **Trusted-side authoritative query proxy process**: owns the sealed potential response table and authoritative strategy quota table (ignoring/logging any caller quota override), enforces upfront key pre-commitment for `Arm 4_fixed` BEFORE session open, emits fixed 128-byte frames, and logs ALL `OK`, `EMPTY`, `UNAVAILABLE`, and rejected calls in `proxy_audit_log.json`,
  4. **Strict nested-whitelist schema validation** (`validate_working_obs_strict`),
  5. **Five-hash post-freeze canonical-JSON recomputation** inside `locked_eval`,
  6. **Gate 0 cryptographic prefix-conditioned transcript invariance test** across all 12 budget results.

---

## 6. Anti-Inverse-Crime Simulator, Zero-Leakage Public Noise & Inference Scorer Contract

| Dimension | Truth Forward Simulator (`oracle_gen`) | Blind Inference Scorer (`blind_solver`) |
|---|---|---|
| **Structural Representation** | Full all-atom coordinates (element-resolved H, C, N, O, P, S) | Coarse-grained reduced model: **1-bead/protein residue (`CA`) + 3-bead/RNA nucleotide (`P`, `C4'`, base centroid)** |
| **Atomic Form Factors** | Exact Cromer–Mann 4-Gaussian + $c$ vacuum X-ray form factors (ITC Vol. C) | Reduced coarse effective Gaussian bead weights (zero Cromer–Mann table) |
| **Displaced Solvent & Hydration** | Explicit per-atom excluded-volume Gaussian term + SE(3)-equivariant, permutation-invariant surface hydration dummy water shell | Coarse empirical bead contrast only (**ZERO explicit hydration shell**) |
| **Debye Accumulator** | Chunked/blocked exact pairwise Debye accumulator ($O(\text{block}^2)$ memory) | Coarse bead chunked Debye on reduced coordinates |
| **Momentum-Transfer Partition** | Continuous disjoint (`q_work`, `gap`, `q_hold`) grid (default `q_work` in `[0.015, 0.22]`, `gap` in `(0.22, 0.26)`, `q_hold` in `[0.26, 0.45]` $\text{Å}^{-1}$) | **Strictly `q_work` ONLY** (`q_hold` never visible or passed) |
| **Noise Generation vs. Public `sigma_work` / `cov_work` (A1.4)** | Private true noise parameters (`scale_true`, `bg_true`, `sigma_true_work`, `cov_true_work`) stay strictly inside `sealed_oracle_bundle` | Public `sigma_work` and `cov_work_optional` are computed deterministically ONLY from delivered noisy `I_work(q)` + pre-locked target-independent calibration floor (`estimate_public_sigma_and_cov_from_delivered_work`), with **ZERO reference to noiseless `I_true(q)`** |
| **Identifiability & Fail-Closed Gating** | Generates separated proven-uninformative null regimes AND hard-alias stress scenarios | Strictly `q_work`-only Guinier `Rg`, whitening, nuisance projection with physical scale guard, projected SV check in localization-weak subspace + proper-SE(3) Kabsch RMSD alias guard; emits `SCORED`, `AMBIGUOUS_ALIAS`, `UNIDENTIFIABLE_NULL`, or `INVALID_NUMERIC` |

---

## 7. Proven-Uninformative Nulls vs. Hard-Alias Stress, Partial Coverage, VRAM Ceiling & Dev MDE Plan

### 7.1 Proven-Uninformative Null Regimes vs. Hard-Alias Stress Scenarios (Never Conflated)

1. **Proven-Uninformative Null Regimes** (zero physical SAXS information distinguishing poses):
   - Exact **enantiomorph mirror pairs** (mathematically identical pairwise distance spectrum at all $q$),
   - **Pure flat background** (zero macromolecular signal),
   - **Exact uninformative / scrambled null**.
   - Evaluated at the independent family level using exact two-sided Clopper–Pearson 95% binomial CIs (`scipy.stats.beta.ppf`), which explicitly assume **i.i.d. Bernoulli** family-level false-positive indicators.
   - **Finite-Sample Honesty (NEVER claim FPR is "controlled" at small $n$!)**:
     - `0 / 11` false-positive families -> exact two-sided 95% Clopper–Pearson CI = **`[0.00%, 28.49%]`** (upper bound **`28.49%`**).
     - `0 / 22` false-positive families -> exact two-sided 95% Clopper–Pearson CI = **`[0.00%, 15.44%]`** (upper bound **`15.44%`**).
     - Small finite null panels serve as bounded empirical sanity checks and do NOT prove tight FPR control (e.g., $\le 5\%$).
2. **Hard-Alias Stress Scenarios (Strictly Separate — `equal-Rg` $\ne$ Uninformative!)**:
   - **Equal-`Rg` distant aliases** are **NOT** proven-uninformative nulls: two distinct conformations with matched $R_g$ can still differ genuinely in mid/high-$q$ scattering shape $P(q)$.
   - They are reported separately under `hard_alias_stress_abstention` to verify appropriate abstention when mid/high-$q$ differences are buried below working-block noise, never pooled into the proven-uninformative null FPR denominator.

### 7.2 `H80` Partial-Coverage Disclosure

- Reference-side Rfam coverage on `H80` in Card #8 `V1.9` is explicitly disclosed as **`PARTIAL (18/80 assessed, 62/80 missing)`**.
- For the `(known_h80_shared=False, candidate_short_rna=False)` cell, reports MUST distinguish **entry-level `19` entries** vs. **component-OR `11` cliques** (where neither H80-assessed sharing nor candidate `<10 nt` short-RNA flag was observed; these two summary counts do NOT prove that all 19 entries lie inside those 11 cliques because mixed cliques may contain unmarked entries, and NEITHER count proves adequate coverage or RNA independence). Any strict RNA-unseen subset requires BOTH candidate-side and reference-side adequate coverage plus independent deduplication and may be empty or `UNDECIDABLE` without claiming absence.

### 7.3 Compute & VRAM Ceiling Sentinel Plan

- Stage 0 Gate-0 verification runs strictly on CPU with bounded RAM ($O(\text{block\_size}^2)$ Debye accumulator).
- Downstream GPU pool-generation / `LocalRel v3` stages enforce a hard **`60 GiB` H800 incremental VRAM ceiling** guarded by a pre-flight & runtime VRAM sentinel that logs peak allocation and aborts/backs off chunk sizes before crossing the ceiling.

### 7.4 Pre-Test Dev-Calibrated MDE Dependency Table & Automatic Downgrade Rules

Prior to unblinding confirmation, the minimum detectable effect (MDE) at **80% power** ($\alpha = 0.05$, exact two-sided sign-flip test under normal family-block differences $D_g \sim \mathcal{N}(\mu, \sigma_D^2)$) is calibrated strictly on Dev from observed cross-family dispersion $\sigma_D$, effective non-zero independent family count $m$, and (for Gate 4a / 4b intent-to-treat) ambiguity trigger rate $\pi_{\text{trig}}$ (where expected non-zero blocks $m_{\text{eff}} \approx \pi_{\text{trig}} G$ must still satisfy $m_{\text{eff}} \ge 6$):

| Effective Non-Zero Families ($m$) | Exact $p_{\min}(m) = 2^{-(m-1)}$ | Testable at $\alpha = 0.05$? | 80% Power $\text{MDE} / \sigma_D$ (All Non-Zero) | Gate 4a/4b Trigger-Rate Note ($\pi_{\text{trig}} \in (0, 1]$) |
|---|---|---|---|---|
| $m \le 5$ | $\ge 0.062500$ | **NO (UNTESTABLE)** | $\infty$ (untestable) | Always fails resolution (`UNTESTABLE_INSUFFICIENT_M`). |
| $m = 6$ | $0.031250$ | Yes (unanimous 6/6 required) | $\approx 1.79$ | Requires $G \ge 6 / \pi_{\text{trig}}$; grand-mean ITT MDE scales by $\pi_{\text{trig}}$, while required triggered-family gain stays $\approx 1.79\,\sigma_{D,\text{trig}}$. |
| $m = 7$ | $0.015625$ | Yes (also resolves $\alpha = 0.025$) | $\approx 1.31$ | At $\alpha = 0.025$ requires 7/7 unanimous ($\text{MDE}/\sigma_D \approx 1.86$). |
| $m = 8$ | $0.007812$ | Yes | $\approx 1.18$ | Requires $G \ge 8 / \pi_{\text{trig}}$ enrolled families. |
| $m = 10$ | $0.001953$ | Yes | $\approx 0.99$ | Requires $G \ge 10 / \pi_{\text{trig}}$ enrolled families. |
| $m = 12$ | $0.000488$ | Yes | $\approx 0.89$ | Requires $G \ge 12 / \pi_{\text{trig}}$ enrolled families. |
| $m = 16$ | $0.000031$ | Yes | $\approx 0.74$ | Requires $G \ge 16 / \pi_{\text{trig}}$ enrolled families. |
| $m = 20$ | $0.000002$ | Yes | $\approx 0.66$ | Requires $G \ge 20 / \pi_{\text{trig}}$ enrolled families. |
| $m = 22$ (`m_max`) | $4.77 \times 10^{-7}$ | Yes (exact cap boundary) | $\approx 0.62$ | Maximum exact $2^{m-1}$ enumeration ($2{,}097{,}152$ sign vectors). |
| $m > 22$ | N/A | **CAP EXCEEDED (FAIL CLOSED)** | N/A (`EXACT_ENUM_CAP_EXCEEDED`) | Evaluator halts fail-closed without dropping families; requires a separate pre-locked protocol revision if $m > 22$. |

**Automatic Pre-Locked Downgrades & Hard Blocks**:
1. Failure of the Inference-Validity Gate automatically downgrades the entire chain to `DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY`.
2. Any gate with $G = 0$, $m_{\text{wc}} < 6$, $m > 22$, or `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` on a specificity control (`Arm 2` in Gate 2 or `Arm 1c` in Gate 3b) fails closed (`NO_ESTIMAND` / `UNTESTABLE_INSUFFICIENT_M` / `EXACT_ENUM_CAP_EXCEEDED` / `CONTROL_UNIDENTIFIABLE`) and halts confirmatory propagation.
3. Any missingness configuration whose **overall minimum mean $\bar{L} \le 0$ or worst-case compatible p-value $p_{\text{wc}} > \alpha$** fails closed (never imputed optimistically).
4. Any Gate 0 failure (physics tolerance, inverse-crime zero residual, public `sigma_work` truth leakage, alias non-abstention, MI mixture-entropy violation, unified physical gate divergence, orbit-blind scramble, non-whitened SAXS scramble, schema leakage, proxy policy breach, missing-slot silent `0.0`, `post_localrel_reselect` fabrication, sign-flip tolerance drift, `ast.Assert > 0`, banned imports, Markdown table mismatch, or 2x cold-start SHA-256 drift) hard-blocks progression to Dev/Confirm.
