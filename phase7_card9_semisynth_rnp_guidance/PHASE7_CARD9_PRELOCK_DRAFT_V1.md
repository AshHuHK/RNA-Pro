# Phase 7 Card #9 (Stage A1) — Formal Pre-Lock Draft V1

- **Document ID**: `PHASE7_CARD9_PRELOCK_DRAFT_V1`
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
  - Stage 0 Gate-0 verification operates exclusively on anonymous synthetic geometries.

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

## 2. Exact Strategy Matrix: 9 Strategies / 12 Budget Results

Every enrolled target–scenario–replicate cell is evaluated across **9 named strategies** yielding **12 distinct budget results**:

### 2.1 Six Non-Query Strategies (`K = 0`)

| # | Budget Key | Role in Confirmatory Chain | Specification |
|---|---|---|---|
| 1 | `Arm 0` | Confirmatory baseline (Step 3) | **Native Top-1**: Ranks RAW pool strictly by native model confidence score with deterministic canonical `candidate_id` tie-break. |
| 2 | `Arm 0p` | **Strictly Descriptive-Only** | Fixed physical-sanity filter (clash/geometry validity mask, fallback to full pool if empty) + native score + deterministic tie-break. Excluded from confirmatory gatekeeping to prevent baseline shopping. |
| 3 | `Arm 1` | Confirmatory (Steps 1, 3, 4) | **Outlier-Robust Sparse Interface Localization ONLY** (no SAXS): explicitly separates observation opportunity vs. dropout (**dropout is NEVER negative evidence**), applies contaminated-mixture outlier robustness against false positives, deduplicates duplicate sources (**zero double voting**), quarantines mutually exclusive conflicts, and enforces **equivalent-copy permutation invariance**. |
| 4 | `Arm 1c` | Confirmatory specificity control (Step 4) | **Working-Side Legal Scrambled Localization Control**: matches exact active/empty/unavailable count, missingness pattern, and copy-equivalence ambiguity structure of `Arm 1` via a fixed-point-free working-side derangement. Explicitly checks scramble legality; fails closed as `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` when no legal scramble exists (never silently reuses unscrambled evidence). |
| 5 | `Arm 2` | Confirmatory specificity control (Step 2) | **Localization + Working-Side Legal Scrambled SAXS Control**: retains `Arm 1` localization and replaces `I_work` with a working-side legal scrambled SAXS curve preserving `q_work` grid, missingness, intensity scale, noise variance, and working-block `Rg` compatibility while breaking mid/high-`q` pose shape information. Explicitly checks scramble legality (`UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` if impossible). |
| 6 | `Arm 3` | Confirmatory (Steps 1, 2, 5) | **Joint Localization + Conditional X-ray SAXS on `q_work` ONLY**: combines `Arm 1` localization with inference-side coarse Debye SAXS scoring strictly on `q_work`, gated by working-block identifiability/alias/numeric checks (abstains to `Arm 1` when SAXS is `AMBIGUOUS_ALIAS`, `UNIDENTIFIABLE_NULL`, or `INVALID_NUMERIC`). |

### 2.2 Three Query Strategies (`K = 1` Primary, `K = 2` Secondary Descriptive -> 6 Budget Results)

All three query strategies share:
- **Fixed Parent**: `Arm 3` (identical prior posterior/scores before querying),
- **Unified Decoder**: delivered `OK` query responses enter the exact same outlier-robust localization likelihood fused with `Arm 3` conditional SAXS + native tie-break,
- **Pre-Locked Ambiguity Trigger**: queries are triggered solely when `Arm 3` exhibits top-1 posterior uncertainty below the pre-locked threshold (`p_top1 < trigger_prob_threshold`), top-2 score margin below `trigger_margin_threshold`, or `saxs_status == "AMBIGUOUS_ALIAS"`. Non-triggered targets consume `0` queries and **remain in the full enrolled denominator** (intent-to-treat),
- **Independent Bounded Query Proxy Sessions**: each `(target, strategy, K)` receives an isolated `SealedQueryProxy` session; query answers are **NEVER** shared across arms or budgets,
- **Budget Hierarchy**: **`K = 1` is the SOLE primary Gate 4 confirmatory budget**; **`K = 2` is strictly secondary descriptive**.

| # | Budget Keys | Selection Policy |
|---|---|---|
| 7–8 | `Arm 4 (K=1)` **[PRIMARY]**, `Arm 4 (K=2)` **[SECONDARY]** | **Active Expected-Disambiguation Selector**: selects the unqueried menu key maximizing exact deterministic expected mutual information $I(C; Y_{\text{qkey}} \mid \mathcal{D}_{t-1})$ under the current candidate posterior. At `K = 2`, step 2 may adaptively depend on delivered response #1 (prefix-conditioned causal transcript). |
| 9–10 | `Arm 4_fixed (K=1)` **[PRIMARY]**, `Arm 4_fixed (K=2)` **[SECONDARY]** | **Non-Adaptive Fixed-Protocol Baseline**: deterministically commits its ordered query key(s) upfront from the public blind menu BEFORE receiving any query response. Step 2 cannot depend on response #1. |
| 11–12 | `Arm 4_rand (K=1)` **[PRIMARY]**, `Arm 4_rand (K=2)` **[SECONDARY]** | **Deterministic Seeded-Random Baseline**: selects $K$ distinct keys uniformly without replacement via a deterministic RNG seeded strictly from public `(anon_target_id, scenario_spec_id, "Arm 4_rand", K)`. |

---

## 3. Primary Scoring Timepoint, Delivery-Inclusive Estimand & Missingness Rules

1. **Single Pre-Locked Primary Scoring Timepoint**:
   - **Fixed-slot `LocalRel v3` delivery-inclusive `PR-DockQ` utility $U \in [0, 1]$** evaluated on the **Top-1 candidate slot selected on the shared `C10 + 2×S5/200` RAW pool**.
2. **Strictly Secondary Decompositions**:
   - `RAW` (before `LocalRel v3`) `PR-DockQ` of the RAW-selected Top-1 slot.
   - `Post-LocalRel re-selection` (re-ranking after `LocalRel v3` relaxation).
3. **Zero `Hpolish`**:
   - `Hpolish` is completely prohibited across all primary and secondary evaluations.
4. **Delivery-Inclusive Utility & Exact `[L, H]` Missingness Bounds**:
   - **Measured delivered candidate**: $U = \text{PR-DockQ} \in [0, 1]$, exact interval $[U, U]$.
   - **Provably undelivered** (solver failure, invalid candidate selection, timeout, or mandatory relaxation delivery failure): deterministically $U = 0.0$, exact interval $[0.0, 0.0]$.
   - **Unmeasured / Unknown (`?`)** (e.g., evaluator infrastructure fault or missing oracle evaluation): represented explicitly as `?` with exact compatible interval $U \in [0.0, 1.0]$.
   - **Full Enrolled Denominator ($G$) — No Weight Re-Normalization**:
     - For each independent family block $g \in \{1, \dots, G\}$, paired utility difference across fixed pre-locked non-negative scenario/replicate weights $w_{s,r} \ge 0$ ($\sum_{(s,r)} w_{s,r} = 1$, **NEVER re-normalized on missingness**):
       $$D_g(a, b) = \sum_{(s,r) \in \mathcal{C}_g} w_{s,r} \left(U_{g,s,r}^{(a)} - U_{g,s,r}^{(b)}\right) \in [L_g, H_g].$$
     - Grand mean compatible bounds over the full enrolled denominator $G$:
       $$\bar{D}(a, b) \in [\bar{L}, \bar{H}] = \left[\frac{1}{G}\sum_{g=1}^G L_g,\; \frac{1}{G}\sum_{g=1}^G H_g\right].$$
     - If $G = 0$, the evaluator MUST emit `NO_ESTIMAND` (never fabricating `0.0` or `NaN` p-values).

---

## 4. Exact Single-Chain 6-Step Sequential Gatekeeping (7 Elementary Comparisons)

### 4.1 Elementary Hypothesis Test Contract

Every elementary comparison $a > b$ uses:
- **Exact $2^G$ two-sided paired sign-flip permutation test** on $T(s) = \left|\frac{1}{G}\sum_{g=1}^G s_g D_g\right|$, $s_g \in \{-1, +1\}$, including exact ties ($T(s) \ge T_{\text{obs}} - \tau_{\text{tie}}$).
- **Resolution Requirement**: Let $m$ be the count of independent family blocks with strictly non-zero $D_g$ ($|D_g| > \tau_0$; under missingness, worst-case $m_{\text{wc}} = |\{g : 0 \notin [L_g, H_g]\}|$).
  - Minimum achievable two-sided exact sign-flip p-value is $p_{\min}(m) = 2^{-(m-1)}$.
  - At $m = 5$: $p_{\min}(5) = 0.0625 > 0.05$ (**untestable at $\alpha = 0.05$**).
  - At $m = 6$: $p_{\min}(6) = 0.03125 \le 0.05$ (**minimum required resolution gate: $m \ge 6$**).
  - At $m = 7$: $p_{\min}(7) = 0.015625 \le 0.025$ (documented threshold for $\alpha = 0.025$).
- **Pass Criteria (ALL required simultaneously)**:
  1. Positive direction under worst-case compatible completion: $\bar{L} > 0$.
  2. Resolution gate: $m_{\text{wc}} \ge 6$.
  3. Two-sided significance under worst-case compatible completion: $p_{\text{wc}} \le \alpha = 0.05$.
  4. All preceding steps in the single chain have PASSED.
- **Strict Stopping Rule**: The first failure, untestable resolution (`m_wc < 6`), or pre-test downgrade immediately halts confirmatory propagation; all subsequent steps are marked `HALTED_BY_PRIOR_GATE` (descriptive-only).

### 4.2 Ordered 6-Step Single Chain

| Chain Step | Gate ID | Elementary Comparison(s) | Confirmatory Attribution Unlocked Upon PASS |
|---|---|---|---|
| **Step 1** | Gate 1a | `Arm 3 > Arm 1` | SAXS incremental utility over localization alone. |
| **Step 2** | Gate 1b | `Arm 3 > Arm 2` | **Joint SAXS Specificity** (requires **Step 1 AND Step 2**). |
| **Step 3** | Gate 2a | `Arm 1 > Arm 0` | Localization incremental utility over Native Top-1. |
| **Step 4** | Gate 2b | `Arm 1 > Arm 1c` | **Localization Specificity & Entry to Gate 4** (requires **Steps 1–4**). |
| **Step 5** | Gate 4a | `Arm 4 (K=1) > Arm 3` | **Additional-Reading Package Gain ONLY** (at `K=1`, full enrolled denominator including non-triggered targets; does NOT attribute active selection). |
| **Step 6** | Gate 4b (**Single IUT**) | `Arm 4 (K=1) > Arm 4_fixed (K=1)` **AND** `Arm 4 (K=1) > Arm 4_rand (K=1)` | **Active-Selection Attribution at `K=1`**: single Intersection-Union Test requiring BOTH positive directions ($\bar{L}_{\text{fixed}} > 0, \bar{L}_{\text{rand}} > 0$), BOTH resolution gates reported separately ($m_{\text{fixed}} \ge 6$ AND $m_{\text{rand}} \ge 6$), AND $p_{\text{IUT}} = \max(p_{\text{fixed}}, p_{\text{rand}}) \le 0.05$. Passing only one arm FAILS Step 6. |

---

## 5. Four-Role Trust & Workspace Boundary Specification

| Role | Trust Level & Phase | Permitted Inputs | Forbidden Inputs | Primary Outputs |
|---|---|---|---|---|
| `oracle_gen` | Trusted, Pre-Freeze | True reference geometries, scenario seeds, query specs | Solver decisions | `sealed_oracle_bundle.json` (vault), strictly whitelisted `working_obs.json` (public) |
| `pool_gen` | Unprivileged, Pre-Freeze | Sequence / public modeling inputs | True coordinates, `sealed_oracle_bundle.json`, `q_hold` | Shared `C10 + 2×S5/200` RAW decoy pool |
| `blind_solver` | Unprivileged, Zero-Network, Read-Only Inputs | `working_obs.json`, RAW decoy pool, bounded `SealedQueryProxy` IPC | `sealed_oracle_bundle.json`, `q_hold`, unqueried potential table entries, truth labels/PR-DockQ | Frozen `solver_decisions.json` (with `deterministic_payload_sha256`) |
| `locked_eval` | Trusted, Post-Freeze | Frozen `solver_decisions.json`, `sealed_oracle_bundle.json`, post-freeze `LocalRel v3` / `RAW` `PR-DockQ` | Modifying solver outputs or re-selecting on `q_hold` | Confirmatory 6-step gate report, `[L, H]` bounds, null FPR CI, LOFO, `q_hold` diagnostic |

### Explicit Privilege Honesty & Verification Contract
- On hosts with fewer than 4 OS UIDs (e.g., 2 UIDs or single-UID offline containers), this protocol **explicitly does NOT claim 4-way kernel UID isolation**.
- Instead, boundary integrity is enforced and audited through five verifiable controls:
  1. **Disjoint visible directory/file manifests** verified programmatically per role,
  2. **Read-only input manifests + SHA-256 content hashes** recorded prior to solving and re-verified at post-freeze evaluation,
  3. **Filesystem isolation / sealed permissions (`EACCES`)** where OS privileges permit (never claimed when unavailable),
  4. **Strict nested-whitelist schema validation** (`validate_working_obs_strict`) rejecting any unwhitelisted key, NaN/Inf, invalid noise variance, duplicate key, or hidden-class tag,
  5. **Bounded fixed-length query proxy (`SealedQueryProxy`) + Gate 0 cryptographic prefix-conditioned transcript invariance test** proving bit-exact invariance of all 12 budget outputs under arbitrary mutation of `q_hold`, hidden truth, and all unqueried potential responses.

---

## 6. Anti-Inverse-Crime Forward Simulator vs. Inference Scorer Contract

To prevent inverse crime, the truth X-ray SAXS simulator and the blind inference scorer are structurally mismatched across representation, form factors, solvent/hydration physics, and momentum-transfer partitioning:

| Dimension | Truth Forward Simulator (`oracle_gen`) | Blind Inference Scorer (`blind_solver`) |
|---|---|---|
| **Structural Representation** | Full all-atom coordinates (element-resolved C, N, O, P, S, H) | Coarse-grained reduced model: **1-bead/protein residue (`CA`) + 3-bead/RNA nucleotide (`P`, `C4'`, nucleobase centroid)** with intentionally distinct effective weights |
| **Atomic Form Factors** | Exact Cromer–Mann 4-Gaussian + $c$ vacuum X-ray form factors $f_{\text{vac}}(q)$ (ITC Vol. C) | Reduced coarse effective Gaussian bead weights (zero Cromer–Mann table) |
| **Displaced Solvent** | Explicit per-atom excluded-volume Gaussian term: $f_{\text{eff},i}(q) = f_{\text{vac},i}(q) - \rho_{\text{solv}} v_i \exp(-q^2 r_i^2 / 4)$ | Coarse empirical effective bead contrast only |
| **Hydration Shell** | Explicit SE(3)-equivariant, permutation-invariant surface dummy water scatterers around solvent-exposed atoms ($\delta\rho_{\text{hyd}} > 0$) | **NONE** (no explicit hydration shell modeled) |
| **Debye Accumulator** | Exact chunked/blocked pairwise Debye accumulator (`block_size`, $O(\text{block}^2)$ memory; never dense $n_q \times N^2$) | Coarse bead pairwise Debye on reduced coordinates |
| **Momentum-Transfer Partition** | Full continuous disjoint grid `(q_work, gap, q_hold)` (default `q_work ∈ [0.015, 0.22]`, gap `(0.22, 0.26)`, `q_hold ∈ [0.26, 0.45] Å⁻¹`) | **Strictly `q_work` ONLY** (`q_hold` never visible or passed) |
| **Noise & Nuisance Handling** | Unknown true multiplicative scale $c_{\text{true}}$, unknown additive background $b_{\text{true}}$, heteroscedastic shot noise + correlated red Gaussian-kernel instrument noise (correlation length $< \text{gap width}$) | Strictly **`q_work`-only** Guinier `Rg` estimation, `q_work`-only whitening, `q_work`-only linear projection orthogonal to `[scale, background]` with physical scale-boundary guard |
| **Identifiability & Fail-Closed Gating** | Generates dedicated null/alias regimes (enantiomorph mirrors, equal-`Rg` distant aliases, pure background, boundary scales, singular covariance) | Projected singular-value identifiability check in localization-weak subspace + proper-SE(3) Kabsch RMSD distant-alias guard; emits `SCORED`, `AMBIGUOUS_ALIAS`, `UNIDENTIFIABLE_NULL`, or `INVALID_NUMERIC` (never forcing a winner on unidentifiable inputs) |

---

## 7. Null-Regime FPR, Partial-Coverage Disclosure, Resource Ceiling & Downgrade Rules

1. **Dedicated Null-Regime Family-Level FPR Control**:
   - Null scenarios (enantiomorph mirror pairs, equal-`Rg` distant aliases, pure background, scrambled/uninformative signal) are evaluated at the **independent family level** with exact two-sided Clopper-Pearson 95% confidence intervals (`scipy.stats.beta.ppf`). Any spurious SAXS-applied selection on a null target counts as a false positive.
2. **`H80` Partial-Coverage Disclosure**:
   - Reference-side Rfam coverage on `H80` in Card #8 `V1.9` is explicitly disclosed as **`PARTIAL (18/80 assessed, 62/80 missing)`**. For the `(known_h80_shared=False, candidate_short_rna=False)` cell, reports MUST distinguish **entry-level `19` entries** vs. **component-OR `11` cliques** (where neither H80-assessed sharing nor candidate `<10 nt` short-RNA flag was observed; these two summary counts do NOT prove that all 19 entries lie inside those 11 cliques because mixed cliques may contain unmarked entries, and NEITHER count proves adequate coverage or RNA independence). Any strict RNA-unseen subset requires BOTH candidate-side and reference-side adequate coverage plus independent deduplication and may be empty or `UNDECIDABLE` without claiming absence.
3. **Compute & VRAM Ceiling Sentinel Plan**:
   - Stage 0 Gate-0 verification runs strictly on CPU with bounded RAM (`O(block_size^2)` Debye accumulator).
   - Downstream GPU pool-generation / `LocalRel v3` stages enforce a hard **`60 GiB` H800 incremental VRAM ceiling** guarded by a pre-flight & runtime VRAM sentinel that logs peak allocation and aborts/backs off chunk sizes before crossing the ceiling.
4. **Pre-Test Dev-Calibrated MDE & Automatic Downgrade Rules**:
   - Prior to unblinding the confirmation split, the minimum detectable effect (MDE) at 80% power ($\alpha = 0.05$, exact sign-flip test) is calibrated strictly on Dev using observed cross-family dispersion and enrolled independent family count $G$.
   - **Automatic Pre-Locked Downgrades**:
     - Any gate with $m_{\text{wc}} < 6$ (or $G = 0$) automatically fails resolution (`UNTESTABLE_INSUFFICIENT_M` / `NO_ESTIMAND`) and halts confirmatory propagation.
     - Any missingness interval $[L, H]$ whose worst-case completion crosses `0` or raises $p_{\text{wc}} > 0.05$ fails closed (never imputed optimistically).
     - Any Gate 0 failure (physics tolerance, inverse-crime zero residual, alias non-abstention, schema leakage, transcript non-invariance, `ast.Assert > 0`, or cold-start SHA-256 drift) hard-blocks progression to Dev/Confirm.
