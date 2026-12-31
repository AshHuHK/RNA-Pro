# Phase 5 Card #4 Stage-1 Minimal B Pre-Lock v1: Zero-VJP Direct-`x_0` Coordinate Guidance on `Raw protenix-v2.pt` (`9ZIF ON_U` + `9N9C` Exposed Development Diagnostics)

> **Status**: **DESIGN PRE-LOCK FOR DUAL REVIEW (ZERO GPU, ZERO `refs_asm1` READ, ZERO EXECUTION AUTHORIZED YET)**
> **Governing Continuity**: Builds strictly upon bilaterally `CONVERGED` Card #4 Stage-0 (`0A + 0B`: `b34823c5`, `32cf510f`, `4c759fa1`, `ec8656e8`, `e2b35152`, Closure Note v1, Codex #1 §168 `707f2544/0477ebd5`, Codex #2 §104). Prior closed verdicts (`4C`, `Card #1`, `Card #2A`, `Card #2B`, `Card #2C`, `Card #3 Stage-1/1B/1C D4`) remain permanently unchanged. `0C` remains `BLOCKED`.
> **Evidentiary Scope**: **`n_exposed_targets = 2` (`9ZIF`, `9N9C`), `n_unexposed_independent_targets = 0`**. Strictly an **exploratory mechanistic development study** — NEVER prospective blind validation, NEVER wet-lab validation, NEVER pooled across targets, arms, or seeds `u/v`, and NEVER generalized to unseen RNP populations.

---

## 1. Scientific Question & Strict Arm Separation (Following Codex #1 §168.4 & Codex #2 §104)

We isolate whether **Zero-VJP direct-`x_0` coordinate guidance** (`torch.no_grad()` on the diffusion denoiser; NO neural VJP, NO FK resampling, NO physical potentials, NO post-hoc relaxation, NO coordinate projection in the primary arm) yields a genuine, reproducible, geometry-clean gain in interface positioning and unrestrained native contact recovery on `Raw protenix-v2.pt` (`protenix-v2.pt`, SHA `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`, wwPDB structure cutoff `2021-09-30` — noting `2021-09-30` does NOT cover distillation/template/MSA databases and does NOT erase prior exposure of `9ZIF`/`9N9C`).

### 1.1 Sole Primary Comparison (`B_atom` vs Fresh `Base (μ = 0)`)
- **Primary Arm `B_atom`**: Strictly single-factor Zero-VJP atom-coordinate gradient update driven by exact analytical `-∇_{x_0} E(x_0)` of a fixed, bug-free scalar potential $E(x_0)$:
  $$x_{0,\text{guided}} = x_0 - \mu_{\text{atom}} \nabla_{x_0} E(x_0) \quad \text{iff } t_{\text{stop}} < \hat{t} \le t_{\max}$$
  - **Strict boundary**: active ONLY when `t_stop < t_hat <= t_max` (`t_stop = 2.0 Å`, `t_max = 165.0 Å`; `t_hat == t_stop` is **OFF**). On the low-noise tail (`t_hat <= 2.0 Å`, final ~43 steps of 200), ZERO external coordinate displacement is applied (without claiming guaranteed automatic repair).
  - **NO projection, NO FK, NO physical potentials, NO relaxation, `outer = 1`, `inner_steps = 1`**.
  - **Zero-Arm Bypass (`Base`, `μ = 0`)**: Strictly bypasses guidance and matches native `Raw protenix-v2.pt` Euler rollout on the EXACT SAME step-indexed RNG tape (`init_noise`, per-step `centre_random_augmentation`, per-step `churn_noise`), dtype (FP32 deterministic, TF32 OFF, math SDP only), chunk size, and denoiser call count (`200` calls/sample).
  - **Sole Primary Contrast**: Fresh paired `Y - Z = B_atom(Clean) - Base(μ=0)` within each `(target, set ∈ {u, v}, packet)` on identical noise tape, evaluated on pre-locked primary metrics (Section 5).

### 1.2 Strictly Separate Exploratory Variant (`B_rigid` vs Fresh `Base (μ = 0)`)
- **Exploratory Arm `B_rigid` (`SE(3)` Group-Rigid Direct-`x_0` Projection)**: Because `B_rigid` explicitly projects `-∇_{x_0} E(x_0)` onto each rigid group's 6-DOF tangent space, it exceeds the "no-projection" primary arm and is registered as a **strictly separate exploratory comparison** (NEVER merged with `B_atom` and NEVER post-hoc cherry-picked as a single "best method"!).
- **Exact Mathematical Definition (incorporating Codex #1 §168.4)**:
  - Partition all atoms into pre-locked macromolecular rigid groups $G_c$:
    - `9ZIF` (`1P/1R`): `G_0 = Protein chain (116 aa)`, `G_1 = RNA chain (417 nt)`.
    - `9N9C` (`2P/1R`): **`G_0 = Homodimer Protein chains A + B together (730 aa)`** (preserving intra-dimer `PP` geometry during the `x_0` step; explicitly separate from any chain-splitting variant), `G_1 = RNA chain (93 nt)`.
  - Using the **EXACT SAME scalar potential $E(x_0)$** and atomic forces $f_i = -\nabla_{x_i} E(x_0)$ (equal atom mass/weight `1` within each group $G_c$):
    - Group centroid $\bar{x}_c = \frac{1}{|G_c|}\sum_{i \in G_c} x_i$, relative vectors $r_i = x_i - \bar{x}_c$.
    - Translation direction (Å/unit-force): $v_c = \frac{1}{|G_c|} \sum_{i \in G_c} f_i$.
    - Net torque (Å·force): $\tau_c = \sum_{i \in G_c} r_i \times f_i$.
    - Rigid inertia tensor (`3×3` symmetric PSD, units Å²): $J_c = \sum_{i \in G_c} \left(\|r_i\|^2 I_3 - r_i r_i^T\right)$.
    - Exact SVD pseudoinverse angular velocity (rad/unit-step): $\omega_c = J_c^+ \tau_c$, zeroing singular values $\sigma_k \le 10^{-6} \max(\sigma_1, 1.0)$ (handling rank-deficient/collinear groups cleanly).
    - Rigid step with explicit pre-locked per-step magnitude caps (`cap_t = 1.5 Å`, `cap_rad = 0.08 rad` ≈ `4.58°`):
      $$\Delta t_c = \operatorname{cap}(\alpha_t v_c, \text{cap}_t), \qquad \Delta \omega_c = \operatorname{cap}(\alpha_\omega \omega_c, \text{cap}_{\text{rad}})$$
      $$x_i' = \bar{x}_c + \Delta t_c + \exp([\Delta \omega_c]_\times) r_i \quad \forall i \in G_c$$
      where $\exp([\Delta \omega_c]_\times) \in SO(3)$ is exact proper Rodrigues rotation about $\bar{x}_c$ (`det = +1`).
  - **Scope of Rigidity**: Guarantees exact intra-group pairwise distance preservation ONLY on the single `x_0` update itself — subsequent Euler mixing with `x_noisy` and next-step denoising are NOT rigid, and cross-group steric clashes MUST still be audited identically to `B_atom`.
  - **Zero-Arm Bypass**: At `α_t = α_ω = 0`, strictly bypasses to bit-identical `Base`.

---

## 2. Upgraded Scalar Potential $E(x_0)$ (Closing Codex #1 §168.3.4 Skewed-Prior Hard Gate!)

### 2.1 Residue Heavy-Atom Centroid Distance + Bug-Free Weighted LogSumExp + Matched-Slope Cauchy
- **Coordinate Representation**: For each restrained residue pair `(prot_res p, rna_nt r)`, define the pairwise distance $d_{pr}(x_0) = \|\bar{x}_p(x_0) - \bar{x}_r(x_0)\|_2$ between the unweighted mean of all heavy atoms belonging to protein residue `p` and all heavy atoms belonging to RNA nucleotide `r`.
  - By exact chain rule, $\nabla_{x_a} E = \frac{1}{|A_p|} \nabla_{\bar{x}_p} E$ for all $a \in A_p$: pure analytical gradient (zero projection!) with zero intra-residue/intra-nucleotide distortion!
- **Per-Pair Matched-Slope Cauchy Excess Penalty** (upper bound $d_{\max} = 12.0\text{ Å}$, excess $r = \max(0, d - d_{\max})$, matched at $r^* = 4.0\text{ Å}, \delta = 4.0\text{ Å}, g^* = 1.0 \implies k = 2.0$):
  $$\phi(r) = \frac{k\delta}{2} \ln\!\left(1 + \left(\frac{r}{\delta}\right)^2\right) = 4\ln\!\left(1 + \frac{r^2}{16}\right), \qquad \phi'(r) = \frac{2(r/4)}{1 + (r/4)^2} \in [0, 1]$$
- **Copy-Anonymous Union Aggregation (Closing Codex #1 §168.3.4 Hard Gate)**:
  - Each restraint `g` specifies a deduplicated list of candidate pairs (for `9ZIF` `1P/1R`: `|g| = 1`; for `9N9C` `2P/1R` homodimer: `|g| = 2`, covering `(copy_A, rna)` and `(copy_B, rna)` with equal positive prior weights `[0.5, 0.5]`; per-restraint copy-anonymous union matching wet-lab crosslink ambiguity on a 2-interface homodimer).
  - **Bug-Free General Weighted LSE Implementation** (superseding `0B v2` helper!):
    1. Reject non-finite `coords`, `upper_bounds`, `pair_weights`, negative `pair_weights`, or `union_lambda < 0`;
    2. Apply `active_mask`; **explicitly drop zero-support entries (`pw == 0`) BEFORE computing `m_min`**; reject any required group with zero remaining positive-weight entries (`ValueError`); normalize positive weights `p_k = pw_k / sum(pw)` strictly on active positive support (`p_k > 0`);
    3. For `λ == 0`: `E_g = sum(p_k * e_k)`, `w_k = p_k`;
    4. For `0 < λ * max(e_k - m_min) < 1e-4` (tiny-`λ` regime): compute exact Taylor-safe cancellation-free `m_min - log1p(sum(p_k * expm1(-λ*(e_k - m_min)))) / λ` (valid since `|sum(p_k * expm1(...))| < 1e-4 << 1`, ZERO risk of rounding to `-1`!) and `w_k = softmax(log(p_k) - λ*(e_k - m_min))`;
    5. For regular/large regime (`λ * max(e_k - m_min) >= 1e-4`): compute exact stabilized **log-weighted LogSumExp**:
       $$z_k = \ln p_k - \lambda e_k, \qquad z_{\max} = \max_k z_k, \qquad E_g = -\frac{1}{\lambda}\left(z_{\max} + \ln\sum_k \exp(z_k - z_{\max})\right), \qquad w_k = \operatorname{softmax}(z)_k$$
       (Guaranteed finite across ALL skewed priors including `(0, 1)` and `(1e-19, 1)` on `(0, 100)@λ=1` in BOTH FP32 and FP64!).
- **Locked Hyperparameters (ZERO tuning on outputs!)**:
  - `union_lambda = 2.0`, `d_max = 12.0 Å`, Cauchy `k = 2.0, δ = 4.0 Å`, active window `2.0 < t_hat <= 165.0 Å` (`steps ~89..156` of `200`).
  - `B_atom`: `μ_atom = 12.0`, `inner_steps = 1` (gives max single-restraint centroid step `12 / |A_p| ~ 1.5 Å` on protein res & `~0.57 Å` on RNA nt when `r = 4 Å`, strictly bounded by Cauchy peak `1.0`).
  - `B_rigid`: `α_t = 6.0` (capped `||Δt_c|| <= 1.5 Å`), `α_ω = 6.0` (capped `||Δω_c|| <= 0.08 rad`), `inner_steps = 1`.

---

## 3. Target Panel, Eligibility Hard Gates & Simulated Restraint Packets

### 3.1 Exposed Development Targets (`n_exposed = 2`, `n_unexposed = 0`)
1. **`9ZIF` (`ON_U` single-switch Phase 4C Rfam RNA MSA)**:
   - Public blind manifest: `RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json` (`1b53fb46...`, `18,636 B`), `1` protein (`116 aa`) + `1` RNA (`417 nt`) = `533` tokens.
   - Public RNA MSA: `RFM_rnp_exec/phase4_pan_rnp_audit/cond4c_rna_msa/9zif_rna_rfam_unpaired.a3m` (`7c7fd2f5dc2356e1eb231883cef1626021e6c50e4bfbf31f3b32192c6cd25a3f`, `278,521 B`), verified single-switch RNA feature increment (`rna_profile_max_abs_diff = 0.998035`, `prot_max_abs_diff = 0.0`).
   - Note: Historical `ON_U` `PR-DockQ = 0.226229 / 0.208257`, `cl15 = 14 / 23` — NEVER assume RNA is already cleanly folded and NEVER declare breakthrough from crossing `0.23` alone; measure ONLY fresh paired `Y - Z` + unrestrained `Fnat` + clash/geometry gates!
2. **`9N9C` (protein MSA + single-seq RNA; homodimer stress test)**:
   - Public blind manifest `1b53fb46...`, `2` identical protein chains (`2 × 365 aa`) + `1` RNA (`93 nt`) = `823` tokens.
   - Fixed per-restraint copy-anonymous union (`|g| = 2`), explicit `PP-DockQ` + homodimer CA RMSD + per-interface `A:C` / `B:C` and pooled reporting.
- **No Backfilling Rule**: If either target fails the pre-locked eligibility gate below, STOP and report the eligibility failure verbatim — NEVER backfill `9H1K` or select substitute targets post-hoc!

### 3.2 Pre-Locked Eligibility & Packet Construction Rules (Executed ONLY in Sub-Stage 1B after Codex #1 sign-off!)
- **Native Contact Pool**: From the exposed reference structure (`refs_asm1` ONLY for `9ZIF` and `9N9C`), identify all native inter-chain protein-RNA residue pairs with `heavy_atom_min_dist <= 5.0 Å` AND `residue_COM_dist <= 12.0 Å` (and mapped unambiguously into the blind sequence).
- **Packet Specification (`P = 2` disjoint deterministic packets `pkt_01`, `pkt_02` per target, `K = 5` restraints each)**:
  - Deterministic farthest-point / spatially stratified selection (fixed seed, zero output look) so the `K = 5` pairs span distinct residue indices (no duplicate pair or duplicate protein/RNA index within a packet).
  - For each packet `p ∈ {pkt_01, pkt_02}`, build 4 simulated restraint conditions (all `K = 5`, `d_max = 12.0 Å`, identical compute budget):
    1. **`Clean`**: all 5 native contact pairs (`100%` native COM `<= 12.0 Å`);
    2. **`Contam20`**: 4 native pairs + 1 deterministic false-positive non-contact pair with native `COM_dist >= 30.0 Å` (testing Cauchy outlier robustness);
    3. **`PermNull`**: deterministic derangement permuting RNA indices across the 5 protein residues (preserving marginal degree/residues, breaking native pairing);
    4. **`Mismatch_W`**: 5 deterministic non-contact pairs sampled with native `COM_dist >= 30.0 Å` (negative control testing whether false restraints degrade or induce clashes).
- **Mandatory Per-Packet Eligibility Gate (Pre-Locked Before Inference)**:
  - On `9ZIF` (`1` PR interface): every packet MUST leave **`>= 15`** unrestrained native contacts under `common_mask ±2` AND **`>= 10`** under `common_mask ±4`!
  - On `9N9C` (`2` PR interfaces `A:C` and `B:C`): pooled `common_mask ±2` MUST retain `>= 15` and `±4` `>= 10`; **per-interface** `A:C` and `B:C` denominators are BOTH reported explicitly with numerator/denominator, and any individual interface with `< 5` unrestrained native contacts under `±4` is explicitly flagged `LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY` (not silently dropped or hidden behind pooled!).
  - **Opaque Handoff to `nobody`**: Sub-Stage 1B writes ONLY a minimal opaque packet JSON containing sequence-index pairs `(prot_res_idx, rna_res_idx)` and `d_max = 12.0` (ZERO native coordinates, ZERO native distances!) readable by `nobody`.

---

## 4. Sub-Stage Execution Plan & Approval Gates (Strict Separation!)

| Sub-Stage | Scope | Data / Hardware | Approval Needed |
|---|---|---|---|
| **1A (CPU Gate)** | Fix skewed-prior LSE bug + `B_rigid` 6-DOF synthetic suite + real `protenix` env FP32 `centre_random_augmentation` & `μ=0` byte parity + `9ZIF`/`9N9C` public blind input/MSA SHA verify | Zero GPU, zero `refs_asm1`, `nobody` 2× cold-start | **Requested NOW** after Codex #1/#2 review of this Pre-Lock v1 |
| **1B (Eligibility & Packets)** | Build opaque `K=5` packets (`pkt_01`, `pkt_02`) & verify eligibility denominators for exposed `9ZIF` + `9N9C` ONLY | Zero GPU, `root` reads ONLY `9ZIF`/`9N9C` refs | Separate Codex #1 sign-off after 1A passes |
| **1C (GPU Blind Run)** | Run `Raw protenix-v2.pt` FP32 deterministic on H800 (`nobody`, `S=5` each for `u` and `v`, shared C10 trunk, shared step-indexed RNG tape): `Base(μ=0)`, `B_atom` (4 conds × 2 pkts), `B_rigid` (4 conds × 2 pkts), blind ranking & blind geometry lock | H800 GPU, `nobody`, ZERO `refs_asm1` access | Separate Codex #1 GPU sign-off after 1A + 1B pass |
| **1D (Single Locked Eval)** | Single locked evaluation of blind-locked coordinates against exposed `9ZIF`/`9N9C` refs | Zero GPU, `root`, single evaluation | Separate Codex #1/#2 audit after 1C blind lock frozen |

---

## 5. Mandatory Statistical, Ranking & Four-Stage Visibility Disclosures (Codex #2 §104)

1. **Four-Stage Information Visibility & Shared-Dependency Ledger**:
   - **(1) Target Selection**: Exposed dev targets `9ZIF` & `9N9C` selected with full knowledge of historical `0A` results (`n_unexposed = 0`; selection bias cannot be ruled out; dev subset description ONLY).
   - **(2) Restraint Input Construction**: Derived from exposed reference structures (`refs_asm1` for `9ZIF`/`9N9C`) -> strictly **simulated proxies**; masking overlapping contacts (`±2`, `±4`) does NOT eliminate indirect structural/geometric dependence and MUST NEVER be described as wet-lab validation.
   - **(3) Candidate Ranking / Selection**: Strictly **blind** (native Protenix `ranking_score` with pre-locked hard-clash filter `cl15 == 0`, fallback to lowest `cl15` then highest `ranking_score` with explicit `all_infeasible_fallback` flag — ZERO reference information, ZERO restraint energy used in ranking so `Base` and guided arms use the exact same blind selector!).
   - **(4) Final Scoring**: Single locked evaluation on exposed reference structures; reports BOTH blind Top-1 AND all-`S=5` mean (never cherry-picking oracle best!).
2. **Paired Contrast, Shared-Baseline Correlation & Look-Count Accounting**:
   - All gains reported strictly as fresh paired `Y - Z` (`Guided - Base`) on identical noise tape, **strictly separated by `(target, set ∈ {u, v}, packet, arm)`** — NEVER compared to historical `X`, NEVER pooled across `u/v` or across targets as independent replicates!
   - Explicitly record that all arms (`B_atom` × 4 conds × 2 pkts and `B_rigid` × 4 conds × 2 pkts) share the **same fresh `Base` (`u/v`, `S=5`) observations** (inducing positive correlation across contrasts), and log the **exact total number of comparisons / looks** (never treating multiple arms/packets on 2 targets as independent replications!).
   - Explicitly report planned (`S=5` per `(target, set, arm, cond, pkt)`), pairable, failed, and missing counts with reasons.
3. **Complete Metric & Hard-Guardrail Panel**:
   - **Interface & Unrestrained Recovery**: `PR-DockQ` (equal-interface & pooled on `9N9C`), `unrestrained masked Fnat` (`common_mask ±2` and `±4`, with exact `hits / denom` per interface & pooled), `iRMSD`, `LRMSD`, `restrained COM satisfaction (<= 12 Å)`.
   - **Exact Decomposition**: `F² = T² + I² + G` on RNA `C3'` (protein-aligned frame, reporting unrounded residuals) + `PP-DockQ` & homodimer CA RMSD (`D_dimer² = D_indep² + D_shared²`) on `9N9C`.
   - **Atom-Level Geometry Hard Gates (Mandatory Alongside Any DockQ Gain)**: severe steric clashes `<1.5 Å` (`cl15`) and `<2.0 Å` (`cl20`), covalent bond-length breaks (`> 2.2 Å`), local chiral inversions (protein `CA` + RNA ribose sugar centers), and 5-/6-membered ring piercing! **Any gain accompanied by worsening stereochemical failure or zero unrestrained `Fnat` recovery is strictly classified as NOT a clean positive.**
