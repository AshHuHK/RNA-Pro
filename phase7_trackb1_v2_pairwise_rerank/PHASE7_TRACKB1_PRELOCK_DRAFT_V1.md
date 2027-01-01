# Phase 7 Track B1 Pre-Lock Draft V1
## Same-Base Protenix-v2 RNP Pairwise Reranker (Offline Stage-0 Specification)

- **Document ID**: `PHASE7_TRACKB1_PRELOCK_DRAFT_V1`
- **Schema Version**: `phase7_trackb1_v1`
- **Status**: Pre-Lock Draft V1 (Offline Stage-0; pure-CPU contract, feature, model, and evaluator verification; zero real PDB/mmCIF access; zero sealed benchmark access; zero GPU or network operations)
- **Governing Directives**: `Codex #1 §451.5`, `Codex #1 §453.4`, `Codex #2 §279`, `Codex #2 §281`, `Codex #2 §283`

---

## 1. B3 Resource & Scope Disclosure (Zero Extrapolation Boundary)

Track B1 enforces an explicit, non-negotiable separation of compute scope, model weights, and scientific claims:

| Track / Effort | Compute Environment | Base Weights | Weight Modification | Scope of Claims |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 7 Track B1 (this spec)** | Local `1× H800` (runtime inference; Stage-0 strictly pure-CPU) | Unmodified **`Raw protenix-v2.pt`** (training cutoff `2021-09-30`, SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`) | **ZERO weight changes** (frozen base checkpoint; inference-time pairwise linear reranker only) | Inference-time candidate selection gain over native `ConfidenceHead` on the same `Raw protenix-v2.pt` `S=10` pool |
| **Official `RNA-Pro V3` fine-tuning** | Remote unmounted `sais-bio` `2× H800` | Fine-tuned 3,500-step `RNA-Pro V3` | Full/adapter base-model weight updates on remote cluster | Separate remote track; not locally mounted and not executed here |

**Zero-Extrapolation Rule**:
1. No Track B1 result on unmodified `Raw protenix-v2.pt` may be extrapolated to claim performance of the remote `sais-bio` `2× H800` 3,500-step `RNA-Pro V3` fine-tuning run, nor may remote fine-tuning results be imported into Track B1.
2. Every blind candidate pool ingested by Track B1 MUST carry and verify `base_checkpoint_sha256 == "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"`.

---

## 2. Complete Track A / Track B Firewall & Independent Stop-at-Adapter Rule

Track B1 is completely isolated from Track A and from every sealed benchmark:

1. **Physical & Logical Isolation**:
   - Dedicated workspace directory: `RFM_rnp_exec/phase7_trackb1_v2_pairwise_rerank/`.
   - Brand-new fail-closed code (`trackb1_contract_v1.py`, `trackb1_adapter_v1.py`, `trackb1_features_v1.py`, `trackb1_reranker_v1.py`, `trackb1_eval_v1.py`) with **zero imports** from legacy `contracts.py`, `io_adapters.py`, `cli.py`, `models.py`, or `rfm_v3_provider.py`.
   - Separate manifests, caches, random seeds, feature tables, fitted models, and evaluation reports.
2. **Temporal Partition Windows (Strict ISO `YYYY-MM-DD`)**:
   - **Track B1 Dev (`DEV`)**: release date strictly `<= 2021-09-30` (on or before `Raw protenix-v2.pt` training cutoff). Any date `>= 2021-10-01` is rejected fail-closed.
   - **Track B1 Test (`TEST`)**: release date strictly within early post-cutoff window `[2021-10-01, 2025-06-30]`. Any date `< 2021-10-01` or `> 2025-06-30` is rejected fail-closed.
3. **Whole-Connected-Component Disjointness (`dualtrack_registry_v1`)**:
   - Track B1 Dev and Track B1 Test occupy disjoint whole connected components (`family_id`) under `dualtrack_registry_v1`.
   - Both Track B1 Dev and Track B1 Test are whole-connected-component disjoint from Track A Dev/Test, `H80`, Card #5, Card #6, and all sealed benchmarks (`Sealed71`, `f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `gate0b_official_private_vault_v7`).
   - Any manifest referencing forbidden sealed benchmark tags or Track A identifiers fails closed immediately.
4. **Zero Cross-Track Feedback**:
   - No hyperparameters, feature normalizations, inclusion rules, or model decisions may be transferred from Track A to Track B1 or vice versa.
5. **Independent Stop-at-Adapter Rule**:
   - If the clean supervised RNP family audit yields insufficient independent families for development or fails the permutation resolution gate (`m < 6` valid non-zero independent family blocks at two-sided `alpha = 0.05`, or `G = 0`), Track B1 terminates cleanly at the adapter/audit boundary (`STOP_AT_ADAPTER` / `NO_ESTIMAND` / `INSUFFICIENT_RESOLUTION`).
   - Track B1 MUST NEVER borrow Track A data, sealed benchmarks, or relax whole-connected-component disjointness to salvage sample size.

---

## 3. Strict `S=10` Pool Specification & Sole Primary Scoring Timepoint

1. **Frozen Candidate Sampling Specification**:
   - `sampling_spec == "C10_2xS5_200"` (fixed `C10 + 2×S5/200` protocol).
   - **Strict Pool Cardinality**: `S = 10` contiguous slots `0, 1, 2, 3, 4, 5, 6, 7, 8, 9` with zero missing slots and zero duplicate slots.
   - All 10 candidates in a target pool MUST share identical `target_id` and identical `topology_sha256`, with verified per-slot `coords_sha256` and verified `pool_manifest_sha256`.
2. **`S1` Diagnostic View Separation**:
   - Single-slot (`S=1`, default `slot_id=0`) inspection is implemented strictly via `extract_s1_diagnostic_view(...)` returning an `S1DiagnosticView` tagged `eligible_for_formal_scoring = False`.
   - `S1` is strictly an integrity/tie diagnostic view and is never conflated with formal `S=10` scoring or consensus features. Passing an `S1DiagnosticView` into the formal feature extractor or reranker raises a fail-closed error.
3. **SOLE Primary Scoring Timepoint**:
   - **RAW shared-pool Top-1 delivery-inclusive `PR-DockQ` utility difference**:
     $$\Delta U_{\text{primary}} = U_{\text{RAW}}(\mathrm{B1\_45}) - U_{\text{RAW}}(\mathrm{B0\_native})$$
     evaluated on the exact same `S=10` RAW candidate pool with equal weight per planned family (`1/G`) and equal weight per planned target within each family (`1/n_f`).
4. **No Double-Counting (Algebraic Equivalence with Regret Reduction)**:
   - On a fixed shared `S=10` pool with fixed oracle utility $U_{\max}$ and fixed scale $[0, 1]$, policy regret is $R(\pi) = U_{\max} - U(\pi)$.
   - Therefore, regret reduction $R(\mathrm{B0\_native}) - R(\mathrm{B1\_45}) \equiv U(\mathrm{B1\_45}) - U(\mathrm{B0\_native}) = \Delta U_{\text{primary}}$ is **algebraically identical**.
   - Utility difference and regret reduction are counted **ONCE** (never reported or tested as two independent primary endpoints).
5. **Secondary Decomposition**:
   - Post-`LocalRel v3` delivery-inclusive `PR-DockQ` utility difference (`timepoint = "LOCALREL_V3"`) is reported strictly as a secondary decomposition (`is_primary_timepoint = False`) and can never supersede or substitute for the primary RAW endpoint.

---

## 4. Sole Pre-Locked Primary Model, Baselines, and Ablations

### 4.1 Model Roster (Same RAW `S=10` Shared Pool)

| Model ID | Role | Feature Set | Parameters | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`B1_45`** | **SOLE Pre-Locked Primary** | 45 features (`19 native + 14 geometry + 12 consensus`; `10 RFM2D` OFF) | Linear Bradley-Terry `w ∈ R^45` | Antisymmetric L2-regularized pairwise logistic model |
| `B0_native` | Primary Comparator | Native `ranking_score` | 0 learned | Native `Raw protenix-v2.pt` `ConfidenceHead` Top-1 with deterministic tie-break |
| `B0_phys` | Fixed Physical Comparator | Native `ranking_score` + fixed clash (`<= 0.005`) & O3'-P (`<= 0.05` when present) integrity gate | 0 learned | Fixed physical filter + native score + deterministic tie-break (fallback to minimum physical violation if all 10 fail) |
| `B1_19` | Secondary Ablation | 19 `native` features | Linear Bradley-Terry `w ∈ R^19` | Diagnostic ablation only; ineligible for primary promotion |
| `B1_33` | Secondary Ablation | 33 `native + geometry` features | Linear Bradley-Terry `w ∈ R^33` | Diagnostic ablation only; ineligible for primary promotion |

### 4.2 Strict Nested CV & Anti-Selection-Bias Rules

1. **Zero Multi-Spec OOF Winner Selection**: `B1_45` is locked a priori as the sole primary model. `B1_19` and `B1_33` are computed strictly for secondary ablation diagnostics and CANNOT be promoted to primary based on OOF performance.
2. **Fold-Internal Preprocessing**: Robust median/IQR standardization (`loc`, `scale` computed exclusively on present entries of the training fold; missing entries mapped to `0.0` alongside explicit `*_present` indicators; binary indicator features left unscaled at `loc=0, scale=1`) is fit **strictly inside each training fold** and never touches held-out validation data.
3. **Inner Family-Grouped Regularization Selection**: L2 regularization strength $\lambda$ is selected strictly inside each outer training fold via inner family-grouped CV over the pre-locked grid:
   $$\Lambda_{\text{locked}} = \{0.01,\ 0.1,\ 1.0,\ 10.0\}.$$
   Inner-fold selection ranks $\lambda$ by (1) highest conservative family-equal Top-1 RAW utility (treating `?` as `0.0` conservatively inside inner validation), (2) lowest inner-validation hierarchical pairwise logistic loss as tie-breaker, and (3) earliest grid index as final deterministic tie-breaker.
4. **Outer Family-Grouped CV**: Outer family-grouped CV on `DEV` produces the development estimate only. The final locked `B1_45` artifact evaluated once on `TEST` is refit on the full `DEV` partition using inner family-grouped CV over $\Lambda_{\text{locked}}$.
5. **Deterministic Tie-Break Key**: Across all models (`B0_native`, `B0_phys`, `B1_19`, `B1_33`, `B1_45`), candidate ordering uses the exact deterministic tuple:
   $$\text{sort key}(s) = (-\text{score}_s,\ -\text{nat\_ranking\_score}_s,\ +\text{slot\_id}_s)$$
   i.e. `(score_desc, native_score_desc, slot_id_asc)`.

---

## 5. Frozen 45-Feature Specification & Invariance Contracts

External `RFM2D` features (`10` features in legacy Phase 1b) are **strictly excluded** from Track B1.

### 5.1 Frozen Feature Table (`FEATURE_NAMES_45`)

| Group | Count | Exact Column Order | Units & Missingness Handling |
| :--- | :---: | :--- | :--- |
| **Native (`nat_`)** | 19 | `nat_ranking_score`, `nat_ranking_rel_mean`, `nat_ranking_rel_max`, `nat_ranking_z`, `nat_ptm`, `nat_ptm_rel_mean`, `nat_iptm`, `nat_iptm_present`, `nat_iptm_rel_mean`, `nat_gpde`, `nat_gpde_rel_mean`, `nat_plddt`, `nat_plddt_rel_mean`, `nat_rna_plddt`, `nat_rna_plddt_present`, `nat_mean_pae`, `nat_mean_pae_present`, `nat_iface_pae`, `nat_iface_pae_present` | Mandatory finite `nat_ranking_score`; optional native heads carry explicit `*_present ∈ {0,1}` indicators and boolean `X_present` / `X_imputed_mask` matrices; absent values imputed to `0.0` (never `NaN`/`Inf`) |
| **Geometry (`geom_`)** | 14 | `geom_clash_lt2_per_atom`, `geom_clash_rel_mean`, `geom_clash_gt_0005`, `geom_clash_excess_0005`, `geom_clash_rna_lt2_per_atom`, `geom_o3p_bad_frac`, `geom_o3p_present`, `geom_o3p_mean_abs_dev`, `geom_o3p_rel_mean`, `geom_rna_rg`, `geom_rna_rg_abs_rel_dev`, `geom_rna_rg_signed_rel_dev`, `geom_log1p_n_rna_tokens`, `geom_is_rnp_or_mixed` | Reference-free heavy-atom steric clashes (`< 2.0 Å`, non-neighbor), covalent `O3'-P` bond bounds `[1.45, 1.78] Å` (ideal `1.607 Å`, `geom_o3p_present=0` if no covalent bonds), RNA `Rg` (`Å`) and median-relative deviation |
| **Consensus (`cons_`)** | 12 | `cons_c1_lddt_mean`, `cons_c1_lddt_median`, `cons_c1_lddt_max`, `cons_c1_lddt_min`, `cons_c1_lddt_rel_mean`, `cons_rna_atom_lddt_mean`, `cons_rna_atom_lddt_median`, `cons_rna_atom_lddt_rel_mean`, `cons_iface_lddt_mean`, `cons_iface_present`, `cons_c1_rmsd_median`, `cons_c1_rmsd_rel_mean` | Strictly computed across all `S=10` slots (`9` peers per slot): symmetric C1' lDDT (`15 Å`), RNA all-atom lDDT (`15 Å`), RNA-protein interface lDDT (`15 Å`, `cons_iface_present=0` if absent), Kabsch C1' RMSD (`Å`) |

### 5.2 Blind Inference Firewall & Equivalent-Copy Permutation Invariance

1. **Fail-Closed Supervision Firewall**: Blind inputs (`BlindTargetPool`) are recursively scanned for any forbidden supervision, reference, delivery, or label keys (`gt_coords`, `gt_atom_mask`, `reference_mmcif`, `pr_dockq`, `y_label`, `delivery_status`, `is_delivered`, `oracle_score`, etc.). Any hit raises `TrackB1LeakageError`.
2. **Equivalent-Copy Permutation Invariance**: Before geometry and 10-slot consensus computation, identical chemical entity chain copies (`token_entity_id`) are deterministically canonicalized by rigid-invariant geometric signatures and canonical coordinate tie-breaks, with sorted scalar reductions and symmetry-aware copy matching on small multi-copy groups. Permuting identical entity copies yields **bit-exact identical** features and rankings.

---

## 6. Exact Hierarchical Pairwise Weighting (`Codex #1 §453.4`)

Within every training fold, let $T_{\text{train}}$ be the training targets partitioned by `family_id`.

1. **Valid Ordered Pairs**: For target $t$, a pair $(i, j)$ ($i \ne j$) is a valid strict comparison iff both slots $i$ and $j$ have observed finite utilities (either `DELIVERED` or `UNDELIVERED_PHYSICAL_FAILURE = 0.0`; `UNKNOWN_UNMEASURED` slots are excluded from training pairs) and $u_i - u_j > \epsilon_{\text{tie}}$ ($\epsilon_{\text{tie}} = 10^{-12}$). Denote this set $P_t$.
2. **Active vs. Zero-Valid-Pair Accounting**:
   - Targets with $|P_t| = 0$ and families with no active targets are explicitly counted, classified by reason (`all_unknown`, `fewer_than_two_observed`, `all_observed_tied`), and logged in `PairwiseWeightAudit`.
   - Zero-valid-pair targets and families are **NEVER dropped from the final evaluation denominator $G$**.
3. **Exact Hierarchical Weights**: Let $G_{\text{active}}$ be the number of active families in the training fold and $n_t(f)$ be the number of active targets in active family $f$:
   - Family weight: $W_{\text{fam}}(f) = \frac{1}{G_{\text{active}}}$.
   - Target weight: $W_{\text{tgt}}(t) = \frac{1}{G_{\text{active}} \cdot n_t(f)}$.
   - Antisymmetric positive & negative pair rows for each $(i, j) \in P_t$:
     - Positive example: $d^+_{ij} = z_i - z_j$, $y = 1$, weight $w^+_{ij} = \frac{W_{\text{tgt}}(t)}{2 \cdot |P_t|}$.
     - Negative example: $d^-_{ij} = z_j - z_i$, $y = 0$, weight $w^-_{ij} = \frac{W_{\text{tgt}}(t)}{2 \cdot |P_t|}$.
   - Invariants:
     $$\sum_{f \in \mathcal{F}_{\text{act}}} W_{\text{fam}}(f) = 1, \quad \sum_{(i,j)\in P_t} w^+_{ij} = \sum_{(i,j)\in P_t} w^-_{ij} = \frac{1}{2} W_{\text{tgt}}(t), \quad \sum_{\text{all }+} w^+ = \sum_{\text{all }-} w^- = \frac{1}{2}.$$
4. **Deterministic Optimization**: Strictly convex FP64 weighted logistic loss with L2 penalty $\frac{\lambda}{2} \|w\|_2^2$, minimized from $w_0 = 0$ via exact-gradient `scipy.optimize.minimize(..., method="L-BFGS-B")`.

---

## 7. Utility, Missingness Bounds, & Exact Permutation Gate (`Codex #2 §283`)

1. **Dedicated RNP `PR-DockQ` Delivery-Inclusive Utility ($U \in [0, 1]$)**:
   - `DELIVERED`: observed RNP `PR-DockQ` $\in [0, 1]$.
   - `UNDELIVERED_PHYSICAL_FAILURE`: provably undelivered physical failure $\implies$ exact known utility `0.0`.
   - `UNKNOWN_UNMEASURED`: unmeasured/unknown $\implies$ `?` (`None`), strictly separated from `0.0`.
   - **Zero Fallback Averaging**: RNA-only or alternative interface metrics are NEVER substituted for missing RNP `PR-DockQ`.
2. **Full Planned Denominator `G` & `G = 0 -> NO_ESTIMAND`**:
   - Evaluation operates on the full planned denominator $G$ of all planned families (equal family weight $1/G$, equal planned target weight $1/n_f$ inside family $f$).
   - If $G = 0$, the evaluator emits `status = "NO_ESTIMAND"` and performs no division or p-value inference.
3. **Exact Joint Compatible `[L, H]` Bounds**:
   - Comparing method $B$ (slot $s_B$) vs. method $A$ (slot $s_A$) on target $t$:
     - If $s_B = s_A$: even when that shared slot is `?`, every valid completion assigns the same value $u(s_B) = u(s_A) \in [0, 1]$, so the exact joint compatible target difference is $[0, 0]$.
     - If $s_B \ne s_A$: with $[l_B, h_B] = [u_B, u_B]$ (if known) or $[0, 1]$ (if `?`) and similarly $[l_A, h_A]$, the exact target difference interval is $[l_B - h_A,\ h_B - l_A]$.
   - Family bounds $[\Delta_f^L, \Delta_f^H]$ average target bounds within family $f$; overall bounds $[L, H]$ average family bounds across all $G$ planned families.
4. **Exact $2^G$ Family Sign-Flip Test & Worst-Case Compatible P-Value Envelope**:
   - Let $m = |\{f \in \{1,\dots,G\} : |\Delta_f| > 10^{-12}\}|$ be the count of non-zero independent family blocks.
   - Minimum achievable two-sided exact sign-flip p-value is $p_{\min}(m) = 2 / 2^m = 2^{1-m}$ ($1.0$ for $m=0$):
     - At $\alpha = 0.05$: requires **$m \ge 6$** ($p_{\min}(5) = 0.0625 > 0.05$ fails resolution; $p_{\min}(6) = 0.03125 \le 0.05$ resolves).
     - If ever split to $\alpha = 0.025$: requires **$m \ge 7$** ($p_{\min}(7) = 0.015625 \le 0.025$ resolves).
   - **Exact Monotonicity Theorem for Compatible Completions**: Because $\sum_f \sigma_f d_f \ge \sum_f d_f \iff \sum_{f:\sigma_f=-1} d_f \le 0$ is strictly monotone non-increasing in every coordinate $d_f$, the exact upper-tail sign-flip p-value over the entire compatible box $\prod_f [\Delta_f^L, \Delta_f^H]$ is maximized at $d^L = (\Delta_1^L, \dots, \Delta_G^L)$ and minimized at $d^H = (\Delta_1^H, \dots, \Delta_G^H)$. When $L > 0$, the exact two-sided worst-case compatible p-value is achieved at $d^L$; when $H < 0$, at $d^H$; when $L \le 0 \le H$, zero is compatible and the worst-case two-sided p-value is `1.0`.

---

## 8. Offline Stage-0 Gate 0 Verification Checklist

Before any Stage-1 real data touch or SHA-256 pre-lock freeze (`chmod 0444`), `test_trackb1_stage0_gate0_v1.py` MUST achieve 100% PASS on anonymous synthetic data across all 9 mandatory verification gates:
1. Exact `§453.4` 2-family hierarchical weighting proof (`(1, 3)` vs `(45)` valid pairs; exact `0.5 / 0.5` family mass, `0.25 / 0.25` target mass, `< 1e-15` pos/neg half-mass balance).
2. Blind inference label-swap invariance & fail-closed supervision/reference key rejection.
3. Out-of-fold mutation invariance (fold-internal standardization + inner CV + Linear-BT weights bit-exact identical).
4. Same-`S=10` prefix recompute invariance, full 10-slot consensus dependence, and `S1` diagnostic view separation.
5. Fail-closed contract violation rejections (`S=9`, duplicate slot, bad SHA-256, target mismatch, out-of-window release dates, NaN/Inf, sealed benchmark tags).
6. Equivalent-copy permutation invariance (bit-exact across pool-wide and single-slot copy swaps) and deterministic tie-breaking `(score_desc, native_score_desc, slot_id_asc)`.
7. Evaluator exact joint `[L, H]` missingness bounds, exact `m=5` vs `m=6` vs `m=7` resolution gate, worst-case compatible p-value envelope, `G=0 -> NO_ESTIMAND`, and zero-valid-pair denominator preservation.
8. AST audit confirming `0 ast.Assert` nodes across all Track B1 `.py` files and zero legacy/network/GPU imports.
9. `2×` cold-start bit-exact verification across fresh subprocesses confirming identical `deterministic_payload` SHA-256 with `operational_metadata` separated.
