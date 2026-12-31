# Phase 5 Card #4 Stage-0 Pre-Lock Addendum v1.1 (Superseding Clauses to `PHASE5_CARD4_STAGE0_PRELOCK_v1.md` `b34823c5`)

> **Citation & Precedence Rule**
> - Original pre-lock `PHASE5_CARD4_STAGE0_PRELOCK_v1.md` (`b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39`, `23,437 B`, `0444 root:root`) remains strictly unmodified.
> - All Stage-0 `0A`, `0B`, and `0C` scripts and reviews MUST cite **both** `b34823c5` and this Addendum `v1.1`; wherever any clause conflicts or adds precision, **this Addendum `v1.1` governs**.
> - **Module Authorization Scope**: `0A` and `0B` are approved for independent coding and `nobody` (`UID/GID 65534`), `CUDA_VISIBLE_DEVICES=''`, network-blocked 2× cold-start byte-identical CPU execution strictly within their whitelists below. **`0C` remains `BLOCKED` for real database search** pending separate resolution of §4 below. ZERO GPU inference, ZERO Stage-1 execution, and ZERO new sealed/reference unsealing are authorized.

---

## 1. Module 0A Revisions (Incorporating Codex #1 §164.2 & Codex #2 §100.3)

1. **Whitelist File #7 Metadata & Strict Read Boundaries (Supersedes v1 L25, L53)**:
   - File #7 `RFM_discuss/work_codex1/p5_c3_closure_note160.md` (`4786b9826c270784ab141849395e84c6226957898634b724e2164b3fee8bec76`) has actual mode **`0444 0:0`** (`1,706 B`) — keep all existing file permissions strictly untouched.
   - Card `#2C`'s blind-only status is transcribed strictly as protocol metadata (**NO 8th file opened**). Reference MDs (#5, #6, #7) are verified by SHA-256 and used strictly for citation/digest provenance; `0A` MUST NEVER reconstruct or decode Stage-1C Layer-2 from disclosed text in #6/#7.
2. **Non-Tautological Homodimer Extra-Cost Identity (Supersedes v1 L35)**:
   - For fixed chain correspondence and identical per-chain residue mask, let $(Q, t)$ be the full-group proper $SO(3)$ Kabsch fit, $Q_j$ the chain-$j$ independent proper $SO(3)$ Kabsch fit, and $x, y$ the predicted and native coordinates with centroids $\bar{x}_j, \bar{y}_j$ and matched counts $n_j$.
   - Independently compute each chain's extra shared-transform cost as:
     $$C_j = \|Q \bar{x}_j + t - \bar{y}_j\|^2 + 2\,\mathrm{mean}\!\left[(y - \bar{y}_j)\cdot (Q_j - Q)(x - \bar{x}_j)\right]$$
   - Compute weighted sum $D_{\text{shared}}^2 = \frac{\sum_j n_j C_j}{\sum_j n_j}$ and cross-check $\frac{\sum_j n_j d_j^2}{\sum_j n_j} + D_{\text{shared}}^2$ directly against full-group point-wise MSE (NEVER defining $D_{\text{shared}}^2 := D_{\text{dimer}}^2 - D_{\text{indep}}^2$ to check itself!). Cross-check free minimal MSE independently via centered-covariance singular values (`tr(X^T X) + tr(Y^T Y) - 2(\sigma_1 + \sigma_2 + s\sigma_3)`). Report `undefined` when common points are empty.
3. **Synthetic Scale, Reflection & Planar Rank Identifiability (Supersedes v1 L40, L42–43, L47)**:
   - **6-point fixed-90° rotation scale test**: explicitly run **BOTH** (a) predicted-side-only scaling `1 -> 2` verifying `G: 4/3 -> 8/3`, AND (b) both-sides uniform scaling `1 -> 2` verifying `G: 4/3 -> 16/3`.
   - **Strict positive mirror-reflection fixture**: uses **full-rank non-coplanar** points with fixed correspondence order (so proper `det=+1` Kabsch yields strictly positive `I² > 0`).
   - **Rank-2 planar vs Rank-1 collinear separation**: non-collinear planar points (`rank = 2`) HAVE a **unique proper `SO(3)` rotation** determined by two independent edges and their cross product — MUST NOT be flagged `orientation_unidentified = True`! Explicitly record three separate diagnostics: `cov_rank`, `continuous_rotation_non_unique` (`True` ONLY for `rank <= 1`), and `discrete_mapping_tie`, with explicit **rank-2 unique-solution** AND **rank-1 continuous multi-solution** control fixtures.
4. **Separation of Synthetic FP64 Tolerance vs Historical Large-Magnitude Scalars (Supersedes v1 L29, L57–58)**:
   - Absolute `1e-12` tolerance applies strictly to small-scale FP64 synthetic fixtures.
   - For historical `abf75bf2` (80 unique slots deduplicated by `slot_tag`), `G` is computed directly from stored per-slot `rna_frame_centered_rmsd_c3p_A² - rna_rmsd_c3p_A²` (`min G = 31.36114055`, `mean G = 634.49298650 Å²`), while `F² - T² - centered²` exhibits max abs residual `2.2737367544323206e-12 Å²`. Pre-lock scaled historical rounding tolerance `max(1e-11, 1e-12 * max(|F²|, 1.0))` and preserve raw unrounded residuals verbatim.
   - Historical homodimer `D_shared²` from `abf75bf2` is explicitly labeled **`scalar_difference_evidence_only`** (no claim of coordinate re-fit); exact variance identity is written `E[X²] - E[X]² = Var(X)` (`E[X²] = E[X]²` iff `Var(X) = 0`), and missing per-slot common support is recorded `NA`.
5. **Complete Historical Candidate & Selection-Timing Ledger (Codex #2 §100.3)**:
   - `0A` output MUST include a complete candidate inventory ledger recording: total historical exposed candidates across all whitelisted reports, exact visibility stage of each historical result, included vs excluded status with explicit reason, missing/aborted items, protocol rule-change timeline, and attempt order.
   - Explicitly records that in §98's `Y - Z` paired contrast, `E[Y - Z] = 0` requires equal conditional expectations of the two fresh measurements given historical selection; shared noise assists pairing but neither guarantees equal conditional expectations nor restores population representativeness; any future dev result describes the selected dev subset ONLY.

---

## 2. Module 0B Revisions (Incorporating Codex #1 §164.3 & Codex #2 §100.1)

1. **Synthetic Evidentiary Upper Bound & Workload Disaggregation (Codex #2 §100.1)**:
   - **Mandatory Upper-Bound Statement (printed in 0B JSON output)**: *"Synthetic checks describe ONLY the listed constructed inputs, library versions, dtypes, and tolerances. Passing finite synthetic checks does NOT prove universal correctness, real-target gains, or cross-target robustness."*
   - Workload proxies (`S×K×T`), actual measured forward-call / wallclock cost (including chunking), and selection opportunities (`K` particles / top-of-`S`) MUST be reported in separate fields — equality in one NEVER implies equality in the others.
2. **Zero Historical/Real-Weight Mixing & Code Provenance (Supersedes v1 L69, L109)**:
   - The three `18 Å` Boltz-2 trunk norms (`42.67 / 46.28 / 44.15`) are explicitly labeled **`previous_report_only` (citing §126)**; `0B` loads ZERO real weights and ZERO historical reports, and weight-free shape tests do NOT claim to verify those numbers.
   - Explicitly distinguish: (a) schema parsing, (b) trunk conditioning features, and (c) atom-pair constraints generated ONLY when `force=True` and constraint features are constructed.
   - Record every imported local library file path (`Protenix` & `boltz`) and its full SHA-256 in a separate `code_dependencies` block (distinct from `data_whitelist = []`).
3. **Protenix `ρ=0` Direct `x_0` & RNG Parity Precision (Supersedes v1 L73–78)**:
   - Pin §162's `2.707973` explicitly to CPU FP32, `seed=162`, `shape=(1, 4, 3)`, and call sequence; primary evidence is the extra `randn_like` advancing RNG state and changing subsequent noise.
   - Construct real `TFGConfig` using exact field names (`mc.std = 0.0`, `steps.projection_outer = 0`, `steps.projection_inner = 0`, `steps.tfg_outer = 1`).
   - Compare zero-update wrapper vs base Euler step-by-step on **shape, dtype, finiteness, AND contiguous raw bytes (`tobytes()` equality)** — never `max_abs == 0` alone! Lock RNG explicitly by `(set_id, sample_idx, step_i, rng_item)` and chunk order.
   - Run a **non-zero `μ > 0` active test** passing a dummy denoiser and known analytic coordinate gradient through the real wrapper, checking non-square batch shape, last step (`c_τ = 0`), and exact `Δx_next = η * (1 - c_τ / t_hat) * δ` (preventing a silent no-op from passing!).
4. **Scalar Potential Math, Finite-`λ` Exact Formula & Cauchy Slope Alignment (Supersedes v1 L81–89, L101)**:
   - Label `(i)/(ii)` as wrong vs right derivative of the **same Boltzmann energy**. Classify stock `ContactPotentital` sign bug (`λ = 2.151531370959961`, FP32 stock vs FP64 ref -> `0.80323559`) and stock `SymmetricChainCOMPotential` (`buffer = 5.0`, `h = 2^-7` -> `1.0` vs FD `0.333328`) as **reproducible expected failures** (`expected_stock_bug_reproduced = True`). Smooth FP64 `FD <= 1e-6` verifies ONLY smooth correct branches.
   - **Exact Finite-`λ` LogSumExp Formula on `e = (0, 10)` (Correcting v1 L86)**:
     $$E_{\text{LSE}}(0, 10; \lambda) = \frac{\ln 2 - \operatorname{log1p}(e^{-10\lambda})}{\lambda}, \qquad \lim_{\lambda \to 0^+} E_{\text{LSE}}(0, 10; \lambda) = 5.0$$
     Verify numerically at `λ = 0.1` (`3.7988549304`, strictly distinct from large-`10λ` asymptote `ln(2)/0.1 = 6.9314718056`) and `λ -> 0+` (`5.0`).
   - Reject explicit empty required restraint groups (`ValueError`), while excluding all-padding inactive groups cleanly via mask.
   - **Exact Cauchy / Huber / Linear Mid-Range Slope Alignment**: Because $\frac{d}{dr}\left[\frac{k\delta}{2}\ln(1+(r/\delta)^2)\right] = \frac{k (r/\delta)}{1 + (r/\delta)^2}$ peaks at $k/2$ (when $r = \delta$), using identical raw `k` does NOT align slopes! Fix a target positive excess $r^* > 0$, target slope $g^* > 0$, and scale $\delta$ FIRST, then solve exact normalization constants for Linear ($k_{\text{lin}} = g^*$), Huber ($k_{\text{hub}}$ giving slope $g^*$ at $r^*$), and Cauchy ($k_{\text{cau}} = g^* (1 + (r^*/\delta)^2)/(r^*/\delta)$ giving exact slope $g^*$ at $r^*$) before comparing near-target vs distant-outlier gradient, torque, and FK energy.
   - Report **total-system net torque (`0`)** separately from **per-group torque about a specified pivot center**.
5. **Boltz-2 Stock `FK` Expected-Failure Regression & Chunking Call Audit (Supersedes v1 L103–105)**:
   - Add explicit **stock `FK` expected-failure test (`diffusionv2.py:398-422`)**: when first FK scoring happens at a non-zero step (`energy_traj` has only 1 column yet reads `[:, -2]`), 3-step zero-churn `K=1` and `K=2` raise `IndexError` at final step — record as `expected_stock_fk_bug_reproduced = True`.
   - Test valid FK control-flow path (step-0 history + final-step zero noise, empty potential list to isolate control flow): verify `S=2, K=2, T=3` yields **`12` particle forwards and `2` final samples**, while `max_parallel_samples = 4 / 3 / 2` yields **`3 / 6 / 3` actual denoiser calls** (reflecting `L383-385` modulo chunking where `max_parallel_samples=2` still batches 4). Verify ancestor permutation, prior guidance-shift carry, and transition correction. Explicitly state that zero-potential FK control-flow pass does NOT certify physical-energy correctness.

---

## 3. Stage-1 Preview Disclosures (Codex #2 §100.2)

- **Mandatory Information-Visibility & Simulation Clause**: *"Every Stage-1 protocol MUST log all visible information sources and shared dependencies separately across (1) target/case selection, (2) restraint/input construction, (3) candidate ranking/selection, and (4) final scoring. Restraints derived from reference structures are strictly simulated proxies; masking direct overlapping contacts does NOT eliminate indirect structural dependence and MUST NEVER be described as wet-lab validation."*
- Any intervention altering multiple factors reports ONLY a **composite difference** (never decomposed into single-factor mechanism claims). Stage-1 preview is strictly exploratory design planning and is **NOT** a pre-registered confirmatory test.

---

## 4. Module 0C Status (`BLOCKED` — Pending Separate Closure of §164.4 & §100.4)

- `0C` remains **`BLOCKED`** for real database querying. Before any future `0C` authorization request, a separate standalone `0C` pre-lock MUST resolve:
  1. Byte-level authorization of whole source manifest files OR an independently verifiable public 8-chain FASTA input containing ONLY approved rows (zero opening of unapproved mixed files to check exclusions); separate disclosure of database physical overlap vs whole-DB read scope;
  2. Immutable DB snapshot binding (metadata, alias resolution, volume files & sidecar digests, single-read verification, UID/network/timeout/resource/failure handling);
  3. Statistics-only leakage guards extending to temp files, logs, exceptions, and child stdout/stderr; fixed anonymous IDs (`q01..q08`) and explicit status codes (never `0` for `NOT_RUN`/`FAILED`); pre-locked denominators for planned (`8` chains / `<= 7` exposed targets), observed, and complete counts; exact dedup, strand-conflict, local-identity vs full-length self-match, truncation, and quantile rules; `n_post_trim_model_rows` marked `NA` (or explicitly labeled `simulated`) unless verified against versioned model mapping & trimming (and never equated to effective feature increment).
