# Phase 5 Card #4 Stage-0 Pre-Lock Errata v1.2 (Superseding Clauses to `v1` `b34823c5` & `Addendum v1.1` `32cf510f`)

> **Citation & Precedence Rule**
> - Original pre-lock `PHASE5_CARD4_STAGE0_PRELOCK_v1.md` (`b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39`, `23,437 B`, `0444 root:root`) and `PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md` (`32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0`, `12,841 B`, `0444 root:root`) remain strictly unmodified.
> - Original `0A` (`260fcc44 -> 3a159cf8`) and `0B` (`37030fa8 -> 7a3a56c9`) remain strictly unmodified as v1 historical records of the v1 covered cases.
> - All Stage-0 `0A v2` and `0B v2` scripts and reviews cite **all three** governing documents (`b34823c5`, `32cf510f`, and this Errata `v1.2`); wherever any clause conflicts or adds precision, **this Errata `v1.2` governs**.
> - **Authorization Scope**: Limited strictly to `0A v2` and `0B v2` offline `nobody` (`65534:65534`), `CUDA_VISIBLE_DEVICES=''`, network-blocked 2× cold-start execution within the existing 7-file `0A` whitelist and zero-data `0B` boundary. **`0C` remains `BLOCKED`**, ZERO GPU inference, ZERO new real targets/weights/references opened, and ZERO Stage-1 execution authorized.

---

## 1. Statistical & Disclosure Errata (Closing Codex #2 §102)

1. **Scope of the 16 vs 46 Exposed Target IDs and Non-Complete Retrospective Ledger (Supersedes Addendum v1.1 §1.5)**:
   - The **16** exposed targets across historical Panels A–E are **strictly the union of target IDs appearing in those 5 selected tables** (`7ZLQ, 8CBO, 8UAU, 8VUO, 8VZ6, 8Y9L, 8Z1F, 8ZQ9, 8ZQB, 9C3I, 9CY7, 9GBZ, 9H1K, 9J8P, 9N9C, 9ZIF`).
   - Within the same whitelisted `bf115666` (`phase4b_pan_rnp_report_v1.1.json`), **Panel 2** (`panel2_dev30_calibration_raw_vs_v22`) contains **30 separate positive-calibration targets** (`1B7F..6YYM`, `0` overlap with the 16), yielding **46** unique target IDs across the whitelisted reports. These 30 positive-calibration targets are strictly **never pooled** with failure/development panels, and neither 16 nor 46 may ever be counted as independent validation replicates (**`n_unexposed_independent_targets = 0`**).
   - The stage-level ledger is a **stage-level retrospective summary ONLY**: unrecorded candidates, exact decision-time visibility prior to each choice, individual exclusion reasons, missing/aborted details, and exact rule-change chronology are marked **`UNKNOWN (not_recorded_in_whitelisted_files)`** wherever not directly recoverable from the 7 whitelisted files. Non-appearance in a table does **NOT** imply active exclusion; unrecorded events are **NOT** assumed zero; and **selection bias cannot be ruled out**. No unauthorized historical file is opened to backfill unrecorded history.
2. **Exact Regression-to-the-Mean & Conditional Paired-Difference Identity (Supersedes Addendum v1.1 §1.5)**:
   - Conditioning target inclusion on a low historical score $X$ **may induce** regression to the mean if $X$ is reused as baseline (counterexample: if low $X$ reflects purely stable target-level difficulty such that $E[Y \mid S] = X$, expected rebound is zero).
   - Let $S$ denote the historical selection event with $P(S) > 0$ and integrable fresh measurements $Y, Z$. Then the exact equivalence is:
     $$E[Y - Z \mid S] = 0 \iff E[Y \mid S] = E[Z \mid S].$$
     An unconditional overall zero mean $E[Y - Z] = 0$ does **NOT** imply stratum-level equality (counterexample: two equal-weight strata with $+0.1$ and $-0.1$). Shared noise aids pairing, but neither guarantees $E[Y \mid S] = E[Z \mid S]$ nor restores population representativeness.
   - Any future development disclosure describes **ONLY** the selected development subset, separately listing planned, pairable, and missing counts with reasons; repeated draws do **NOT** increase independent target counts; historical screening, repeated looks, and protocol changes remain permanently disclosed; exploratory dev findings are never termed independent validation.
3. **External Wallclock Timing vs Workload Proxy (Closing Codex #2 §102 & Codex #1 §166.3.4)**:
   - To preserve exact byte-level determinism of the main `0A v2` and `0B v2` JSON reports across independent cold starts, external wallclock measurements are recorded in separate external timing ledgers (`stage0a_v2_external_timing.json`, `stage0b_v2_external_timing.json`) written by the `nobody` runner wrapper outside the deterministic report JSONs. Absent direct wallclock measurement of a specific chunking arm, equal runtime or equal compute cost is reported as `UNKNOWN`.

---

## 2. Module 0A v2 Technical Revisions (Closing Codex #1 §166.2)

1. **Historical Target & Panel Corrections**:
   - **Card `#2B` transcription correction**: Card `#2B` execution targets are **`9N9C, 8ZQ9, 8CBO`** (transcribed from channel logs §62–64: `9H1K` was excluded at geometry/mask eligibility precheck because ±2 mask retained only 4/5 and ±4 was empty, replaced by `8CBO`; the later 2-target tail-window subset is recorded separately). Both `#2A` and `#2B` are explicitly tagged `transcribed_from_channel_logs_no_extra_file_opened`.
   - **Panel 2 (30 positive-calibration targets)**: Parsed directly from already-whitelisted `bf115666` into a strictly unmerged table (`panel_f_p4b_panel2_pos_calib_30`) with explicit exclusion reason (`positive_calibration_stratum_min_top1_0p428_not_pooled_with_failure_panels`).
   - **Panel A (`abf75bf2`) full per-slot residuals & denominator separation**: Store ALL 80 per-slot unrounded signed residuals `F² - T² - centered²` (plus exact sign counts `46 pos / 4 zero / 30 neg` and `[min, max]` range `[-2.0463630789890885e-12, +2.2737367544323206e-12]`). Explicitly separate the 80 deduplicated `slot_tag` decomposition denominator from the `opaque_4packet_summaries` `4 packets × 5 seeds` (`20` cells per role `C`/`W`, vs `5` shared seeds replicated across `4` packets for `U`/`B`) arm-mean denominator.
   - **Panels B, C, D, E explicit `NA` & missingness accounting**:
     - Panels B, C, E explicitly include `n_pr_ifaces`, `chain_mapping`, and `per_chain_coverage` fields populated from source where present and explicitly `"NA (not_recorded_in_source_report)"` where absent;
     - Panel D (`Card #1`, 72 rows) explicitly records `q_upper_strict_missing_count = 36` and per-row `q_upper_strict_status = "NA (not_computed_for_rel_variant_in_source_e4fcc96c)"` on all 36 `rel` rows (present on all 36 `raw` rows);
     - Panel C (`9ZIF`) removes mechanical arm-name tagging: `ON_Rsplit_hard` (`RNA lDDT = 0.7303 / 0.7353`, `RNA RMSD = 12.06 / 11.885 Å`, matching `ON_U`'s `0.7125 / 0.7235`, `12.36 / 11.894 Å`) is tagged **`MIXED_OR_INSUFFICIENT_EVIDENCE`** (NOT `DUAL_LOW_OBS`).
2. **Strict `1e-12` Synthetic Gate & Full-Rank Reflection Degeneracy**:
   - Restore strict `1e-12` assertion tolerance on ALL synthetic FP64 identity, SVD cross-check, SE(3) invariance, uniform scaling, and discrete-tie checks, ensuring every reported synthetic check enters the pass assertion gate directly.
   - Scope the Kabsch `rank <= 1` uniqueness note explicitly: continuous proper `SO(3)` rotation non-uniqueness holds not only for `cov_rank <= 1` (collinear/single-point), **but also** for full-rank reflected configurations with `det(H) < 0` and degenerate smallest singular values `σ_2 = σ_3` (e.g., 6 axis points `±e_1, ±e_2, ±e_3` under global mirror reflection). Add **Fixture 12** explicitly demonstrating this full-rank reflected continuous degeneracy alongside rank-2 unique planar and rank-1 collinear fixtures.

---

## 3. Module 0B v2 Technical Revisions (Closing Codex #1 §166.3)

1. **0B-1 Genuine Independent Reference Euler Comparison WITH `centre_random_augmentation` + Non-Zero Continuous Multi-Step Trajectory + Both RNG Drift Sequences**:
   - Implement an independent reference `base_euler_rollout` matching `Protenix/protenix/model/generator.py:195-265` **including per-step `centre_random_augmentation`** (centering, exact `SO(3)` rotation, translation) consuming an explicit shared step-indexed RNG tape `(init_noise, step_i: (aug_rot, aug_trans, churn_noise))`.
   - Compare `StepIndexedDirectX0Sampler(mu=0)` against this independent `base_euler_rollout` (across chunk sizes `3 vs 2`) step-by-step on **shape, dtype, finiteness, and contiguous raw `tobytes()` equality** for: `init_coords`, post-augmentation coords, `x_noisy`, `t_hat`, denoiser output `x0`, next `x_l`, AND exact denoiser call count.
   - Test **BOTH** single-step propagation identity AND a **continuous 4-step non-zero `μ > 0` trajectory** through `centre_random_augmentation` + `churn` + `no_grad()` dummy denoiser + real guidance hook.
   - For upstream `TFGEngine.step` RNG drift at `seed=162, shape=(1,4,3), FP32`, record **both** call sequences (`fixed_input -> 2.707973` AND `randn_input -> 4.428126`) and assert that `TFGEngine.step` consumes **exact 1 extra `randn_like((1,4,3))` draw** (matching a 1-extra-draw baseline to `0.0`!).
2. **0B-1/2 Explicit Sign Convention `∇ log p = -∇ E` Wired End-to-End Through Real Potential & Real Wrapper**:
   - Standardize the sampler hook explicitly to accept a scalar potential returning `(E, +∇_{x0} E)` and step in the **descent direction `δ = -μ ∇_{x0} E = +μ ∇_{x0} log p`** (batched `[batch, sample, atom, 3]`, independent per-group masks, zero-arm `μ=0` exact byte parity, finiteness).
   - Verify end-to-end on real `LogSumExpContactPotential` + Cauchy wired into real `StepIndexedDirectX0Sampler`: (a) positive descent case reproduces Codex #1's exact 2-point single-step descent (`2.7725887222 -> 2.5726752430`) and multi-batch `[2, 3, 6, 3]` descent, AND (b) negative wrong-sign counterexample (`+∇E`) reproduces exact ascent (`2.7725887222 -> 2.9725084515`).
3. **0B-2 Copy/Duplicate Prior, Non-Collinear Lever-Arm Torques, Dual Chirality + 5-Ring, FP32 Extremes**:
   - Expand copy/duplicate tests with explicit assertions for full-group replication invariance, partial single-candidate duplication shift, explicit deduplication/reweighting invariance restoration, and whole-copy mask zeroing both energy and gradient on masked copy B.
   - Upgrade matched-slope 5-restraint outlier matrix to **non-collinear lever arms across all 5 slots** so every slot exhibits non-zero local torque about the pivot, reporting per-slot gradient norms & torques across all 5 rotated FP positions.
   - Add a **second distinct local chiral center** (sugar-like `C1'`/`C4'`) and a **5-membered pentagon ring piercing fixture**; explicitly assert pre-clash count `> 0`, post-clash count `== 0`, finiteness, and bounded max displacement (explicitly labeled as a synthetic detector & bounded-step check, not a learned relaxer).
   - Add **non-finite threshold rejection** (`NaN`/`Inf` upper bound -> `ValueError`) and explicit **FP32 vs FP64 extreme-value boundary audit** (`e=(60,61)@λ=8`, `e=(100,101)@λ=2`, `e=(1e4,1e4+1)@λ=1`), explicitly reporting FP32 weight underflow behavior without ever claiming universal underflow-freedom across all dtypes/`λ`.
4. **0B-3 Live Non-Zero FK Guidance & Resampling Execution + Complete `sys.modules` Dependency Audit**:
   - Retain empty-potential `3/6/3` chunking audit and stock nonzero-first-step `IndexError` (`K=1, 2`).
   - Add a **live non-zero FK guidance + resampling test inside real `AtomDiffusion.sample`** (`fk_steering=True, contact_guidance_update=True, S=2, K=3, T=3`) with a custom synthetic distance potential producing distinct particle energies, non-zero `guidance_update`, and non-zero `scaled_guidance_update`: trace and assert live execution of (a) `energy_traj` history across steps, (b) `scaled_guidance_update` rotation by `random_R` (`diffusionv2.py:368-370`), (c) non-zero `ll_difference` transition correction (`L429-431`), (d) non-trivial per-system `resample_indices` gathering `atom_coords`, `energy_traj`, and `scaled_guidance_update` (`L496-508`), and (e) final top-1 selection per system (`2` returned samples matching selected ancestors).
   - Record **ALL** imported local `Protenix` and `boltz` modules from `sys.modules` (complete paths, byte sizes, SHA-256) separately from any static-read-only files (`protenix/model/generator.py`).
5. **0B-3 Boltz-2 MSA Audit Precision (`featurizerv2.py:433`)**:
   - Correct line reference to **`featurizerv2.py:433`** overwrite (`L434` loop; applies to both protein and RNA chains; scope strictly limited to deletion features).
   - Separate `non_row0_rows`, `distinct_from_query_rows`, and `non_row0_paired_sum`; add synthetic **truncation (`max_seqs`)** and **subsampling (`msa_sampling=True`)** controls; label the exact execution depth of each `schema` / `trunk` / `force=True` check truthfully (never claiming unexecuted end-to-end runtime coverage).

---

## 4. Module `0C` Status & Stage-1 Minimal B Boundary
- **`0C` remains `BLOCKED`** for real database search.
- Stage-1 Minimal B (`9ZIF ON_U` + `9N9C`, `Raw protenix-v2.pt`, `ρ=0` direct `x_0` single-switch `μ=0` vs `μ>0`, NO FK/projection/physical-potentials/relaxation) is strictly design-drafting only until independently pre-locked and dual-signed; ZERO GPU execution authorized here.
