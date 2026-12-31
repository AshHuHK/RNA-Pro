# Phase 5 Card #4 Stage-1 Minimal B Pre-Lock Addendum v1.1 (Superseding Clauses to `a7c9d5c0` + Erratum to Stage-0 Closure Note `56ff0c31`)

> **Citation & Precedence Rule**
> - Original `PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md` (`a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2`, `17,248 B`, `0444 0:0`) and `PHASE5_CARD4_STAGE0_CLOSURE_NOTE_v1.md` (`56ff0c313b822e662af2ad151307ab3ebb36fb44db9445abe208c9c1222d3ed9`, `6,997 B`, `0444 0:0`) remain strictly unmodified.
> - Wherever any clause conflicts or adds precision, **this Addendum `v1.1` governs**.
> - **Current Authorization Scope**: Coding of isolated zero-data CPU synthetic gate **`Sub-Stage 1A-Synth`** (`audit_phase5_card4_stage1a_synth.py`); 2× offline `nobody` cold-start execution of `1A-Synth` waits until Codex #2 also signs off this Addendum `v1.1`. **`Sub-Stage 1A-Inputs`**, **`1B`**, **`1C` (GPU)**, **`1D`**, and **`0C`** remain **UNAUTHORIZED / BLOCKED** pending separate sign-off.

---

## 1. Forward Erratum to Stage-0 Closure Note `56ff0c31` (Closing Codex #1 §170.1)

1. **Full 64-char SHAs for Codex #1 §168 Artifacts**:
   - `RFM_discuss/work_codex1/p5_c4_wrap168.py`: `79603e8eb99482262756211959de8f9fad1b1e770737d76c7c5093e907922089`
   - `RFM_discuss/work_codex1/p5_c4_extra168.py`: `707f25444d61c2647e0a720eebf67458f161bbcaa5ddc9508ba6ea192c78578d`
   - `RFM_discuss/work_codex1/p5_c4_extra168.{a,b}.txt`: `0477ebd5740296572444f8e4c7581938608e1666206627785a375157606b3073`
2. **Scale-Invariant Kabsch Reflection Criterion (Supersedes `56ff0c31` L38)**:
   - Removing the absolute `max(σ_1, 1)` floor: when `σ_1 == 0`, classify zero-spectrum separately; when `σ_1 > 0`, compute relative rank from `σ_k / σ_1 > tol`, and for full-rank negative orientation (`det(V U^T) < 0`), detect continuous proper `SO(3)` degeneracy strictly via the scale-invariant relative tie `(σ_2 - σ_3) / σ_1 <= tol`.
3. **Stock FK & Deletion Scope Precision (Clarifies `56ff0c31` L39)**:
   - Stock `boltz 2.2.1` `diffusionv2.py:422` `IndexError` triggers specifically when the first FK energy scoring occurs at `step_idx > 0` while `energy_traj` has only 1 column (not every nonzero first step).
   - The `featurizerv2.py:433` deletion-clobber finding is scoped strictly to tested cases where seq 0 has empty deletion slice `[0:0]` (or narrower slice truncating subsequent cumulative offsets). None of these errata reopen already verified Stage-0 fixed cases.

---

## 2. Statistical & Disclosure Refinements (Closing Codex #2 §106 & Codex #1 §170.5)

1. **Shared Baseline Dependence — No Positive-Correlation Claim (Supersedes `a7c9d5c0` L114)**:
   - All arms on a given `(target, set)` share the exact same fresh `Base` (`μ = 0`) observations `Z`, so contrasts `Y_a - Z` and `Y_b - Z` are **NOT statistically independent**, and **neither the sign nor the magnitude of correlation is guaranteed** (counterexamples: `Z ∈ {0.4, 0.6}`, independent `W ∈ {±0.1}`, `Y_1 = Z + W`, `Y_2 = Z - W` gives `Cov(Y_1 - Z, Y_2 - Z) = -0.01`; or `Y_1 = 2Z, Y_2 = 0` gives exact opposite-sign differences). Every reused baseline is linked by exact sample IDs and coordinate SHA-256s.
2. **Stratified Cell Counts vs Result-View / Look Counts + Unique Primary Summary (Supersedes `a7c9d5c0` L19, L100, L113–115)**:
   - **Planned Dimension Accounting (Zero Failures)**: `4 (target × set)` units × `(1 Base + 2 arms × 4 conds × 2 packets) × 5 samples = 340` generated samples total. Against `Base`, there are **`64` stratified contrast cells** (`key = (target, set, arm, cond, packet)` = `2 × 2 × 2 × 4 × 2`) per scalar summary, of which the **sole primary comparison `B_atom(Clean) - Base`** spans **`8` cells** (`2 targets × 2 sets × 2 packets`). Reporting both `S=5` sample-paired and `Top-1` rank-selected yields `128` summary cells × metrics. **None of these represent independent experiments or independent statistical looks.**
   - **Separate Chronological Result-View / Look Ledger**: Every reference-visible access records timestamp, exact visible scope, re-looks, and any post-hoc changes; historical pre-Stage-1 look count is explicitly recorded as **`UNKNOWN`**.
   - **Unique Primary Summary**: Within each of the `8` primary `(target, set, B_atom, Clean, packet)` cells, the **unique primary summary** is the **same-sample-index paired mean difference `mean_{s ∈ I_Y ∩ I_Z}(Y_s - Z_s)` on `PR-DockQ`** (reporting exact `n_valid_Y`, `n_valid_Z`, `n_common = |I_Y ∩ I_Z|`), evaluated jointly with (a) `S=5` same-index paired difference on unrestrained `common_mask ±4` pooled `Fnat` (with per-interface hits/denom reported alongside), AND (b) non-worsening atom-level geometry hard gates (`cl15`, covalent bond breaks, chiral inversions, 5-/6-ring piercing). **Rank-selected `Top-1` contrast (`Y_{top1(Y)} - Z_{top1(Z)}`) is strictly a separate secondary summary** and MUST NEVER be labeled same-slot paired (because independent ranking on `Y` and `Z` can pick different noise-slot indices `s_Y != s_Z`); no single secondary or alternative metric may be cherry-picked to declare primary success.
3. **Bounded Scope of Selection-Time Non-Access ("Blind") & Complete Tie/Missing/Fallback Rules (Supersedes `a7c9d5c0` L110–115)**:
   - Ranking is strictly described as **not directly reading native reference coordinates or restraint energy at selection time**; because exposed targets and simulated packets depend on exposed references, Stage-1 MUST NEVER be described as end-to-end blind or statistically independent of the reference.
   - **Deterministic Ranking & Failure Rules**: Any sample with non-finite `ranking_score` or non-finite coordinates/`cl15` is disqualified and counted in `n_failed_nonfinite`; exact ties are broken by smallest `sample_idx` with `n_ties` recorded; partial missingness reports `n_valid_Y`, `n_valid_Z`, `n_common` (NEVER calling `< 5` valid samples a complete 5-sample mean; overall mean difference equals mean of paired differences ONLY when both arms share the identical valid sample set and weights); **when all `S=5` samples fail `cl15 == 0` (`all_infeasible_fallback = True`), the fallback pick is strictly descriptive and FAILS the geometry hard gate (NEVER counted as passing!).**
4. **Denominator Separation & Zero-Recovery Taxonomy (Supersedes `a7c9d5c0` L89, L117, L119)**:
   - Report separately: (a) **equal-interface macro average**, (b) **pooled count ratio (`Σ hits / Σ denom`)**, and (c) **separately computed complex-level score** (recognizing they can have opposite signs simultaneously, e.g. fixed denominators `5, 20` with `+1, -2` hits give equal-weight `+0.05` and pooled `-0.04`).
   - Every ratio/difference records `same_support_both_arms` (`True/False`), `denom == 0 -> UNDEFINED` (never silently dropped or set to `0`), and `LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY` (`< 5` unrestrained native contacts).
   - Explicitly distinguish **`zero_hits (Fnat == 0)`**, **`no_positive_gain (ΔFnat <= 0)`**, and **`UNASSESSABLE (denom == 0 or missing)`**; an increase on any summary NEVER cancels worsening or missingness on any other metric or geometry gate.

---

## 3. Energy, `B_rigid`, and Schedule Engineering Hard Gates for `Sub-Stage 1A-Synth` (Closing Codex #1 §170.3–§170.4)

1. **Exact Potential Total, Chain Rule & Residue Centroid Definition (Supersedes `a7c9d5c0` L14–15, L45–62)**:
   - **Per-sample total energy** is the exact sum across active restraints $E(x_0) = \sum_{g=1}^{K} E_g(x_0)$ (NEVER averaged across `g`, NEVER averaged across `batch` or `sample` dims!). Within each group `g`, positive prior weights normalize to sum to `1`.
   - **Penalty-first, aggregate-second**: $e_k = \phi(\max(d_k - 12.0, 0.0))$ with matched-slope Cauchy $k = 2.0, \delta = 4.0\text{ Å}$ ($d_k \le 12.0$ or $d_k == 0.0$ gives exact `0.0` gradient with zero `0/0` division).
   - **Residue heavy-atom centroid**: unweighted arithmetic mean of fixed non-H heavy-atom indices for each residue (explicitly distinguished from mass-weighted COM); duplicate residue/atom endpoints accumulate cleanly via `index_add_`; uniform intra-residue shift preserves ONLY intra-residue geometry on that single `x_0` step (NOT inter-residue peptide/phosphodiester bonds!).
2. **Exact Equal-Energy & Skewed-Prior Weighted LSE Algorithm (Closing Codex #1 §170.3.2–3)**:
   - Reject non-finite `coords`, `upper_bounds`, `pair_weights`, `union_lambda`, negative `pair_weights`, or `union_lambda < 0`.
   - Filter to `active_mask & (pair_weights > 0)` **BEFORE** computing `m = min e`; reject empty positive support on required groups (`ValueError`).
   - Perform internal group weight normalization & LSE reduction strictly in **FP64** (high-precision log-normalization `log_p = log(pw_f64) - logsumexp(log(pw_f64))`, `p = exp(log_p)`, preventing raw sum overflow!) before casting outputs back to caller dtype (disclosing both internal FP64 reduction and output dtype).
   - **Explicit Branch Dispatch**:
     - `λ == 0.0`: `E_g = sum(p_k * e_k)`, `w_k = p_k`;
     - `λ > 0.0` AND `max(e_k) - min(e_k) == 0.0` (exact equal energy, covering `|g|=1` on `9ZIF`, single surviving weight, and all-satisfied `e=0`): `E_g = e_common`, **`w_k = p_k`** (gradient distributed strictly by `p_k`, NEVER solely onto item 0!);
     - `λ > 0.0` AND `Δ = max(e_k) - min(e_k) > 0.0`:
       - Tiny-`λ` regime (`0 < λ * Δ < 1e-4`): `E_g = m - log1p(sum(p_k * expm1(-λ*(e_k - m)))) / λ`, `w_k = softmax(log_p - λ*(e_k - m))`;
       - Regular/large regime (`λ * Δ >= 1e-4`): `z_k = log_p_k - λ*(e_k - m)`, `E_g = m - logsumexp(z) / λ`, `w_k = softmax(z)`.
   - Remove all "guaranteed finite for all priors / bug-free" overclaims! Lock exact numeric truth checks in `1A-Synth`:
     - `(0, 100)@λ=1`: `prior (0, 1) -> 100.0` (exact, zero-support weight & grad = `0.0`), `prior (1e-19, 1) -> 43.74911676688687` (`abs_err <= 1e-12` FP64, `<= 1e-5` FP32);
     - `(1, 2)@λ=0.000101` equal prior: exact FP64 truth `1.4999873750...` (`abs_err <= 1e-12` FP64, `<= 1e-6` FP32 thanks to internal FP64 reduction — contrasting naive FP32 `1.50014865`!);
     - Explicit checks at `λ ∈ {0, 1e-8, 0.99e-4, 1e-4, 1.01e-4, 2.0}`, equal-energy distinct-gradient, all-masked, full-group replication, partial split-weight, multi-group/multi-candidate, per-sample distinct masks, shared-endpoint accumulation, homomer copy swap, non-finite inputs, and separate FP64 (`FD <= 1e-6`, analytic `<= 1e-12`) vs FP32 (`FD <= 1e-3`) gates!
3. **`B_rigid` 6-DOF Units, Truncation, Proportional Capping & Synthetic Gate (Closing Codex #1 §170.3.4)**:
   - Units: `f_i = -∇_{x_i} E` (energy/Å), `v_c = mean(f)` (energy/Å), `τ_c = Σ (r_i × f_i)` (energy), `J_c = Σ (||r_i||² I - r_i r_i^T)` (Å²), `ω_c = J_c^+ τ_c` (energy/Å²); `α_t` (Å²/energy) yields `Δt_c` (Å), `α_ω` (rad·Å²/energy) yields `Δω_c` (rad).
   - Zero-spectrum `σ_1 == 0` -> `ω_c = 0` handled explicitly; non-zero `σ_1 > 0` uses relative SVD cutoff `σ_k > 1e-6 * σ_1`, solving strictly inside the retained singular subspace.
   - Proportional vector norm cap `cap(u, c) = u * min(1, c / ||u||)` with safe `||u|| == 0 -> 0` bypass. Because of SVD truncation, capping, and finite Rodrigues rotation, **do NOT describe the full update as an exact linear orthogonal projection**.
   - `1A-Synth` tests: pure translation, pure torque, zero-force/zero-torque, single-point/collinear/near-degenerate `J_c`, 6-axis directional derivatives (analytic `<= 1e-12` vs FD `<= 1e-6` separated), `det(R) = +1`, intra-group pairwise distance invariance (`<= 1e-12`), `SE(3)` equivariance (`<= 1e-12`), cap below/above boundaries, small-step energy descent, homodimer single-group PP preservation, AND strict zero-coefficient (`μ_atom = 0` and `α_t = α_ω = 0`) bypass!
4. **Exact Default Schedule Window & Native `sample_diffusion` Comparison (Closing Codex #1 §170.4)**:
   - Correct `a7c9d5c0` L16/L60: under `Protenix/protenix/model/generator.py` (`822be0a1`) default `InferenceNoiseScheduler` (`s_max=160, s_min=4e-4, rho=7, sigma_data=16, N_step=200, gamma0=0.8, gamma_min=1.0, noise_scale=1.003, eta=1.5`), `t_hat(89) ≈ 172.5863`, `t_hat(90) ≈ 164.6207`, `t_hat(159) ≈ 2.00224`, `t_hat(160) ≈ 1.01703`. Thus `2.0 < t_hat <= 165.0` activates on **0-indexed steps `90..159` (`70` active steps)** and leaves **tail steps `160..199` (`40` unguided zero-churn steps)**; runtime decision uses the locked FP32 `201`-element schedule. Explicitly test boundary thresholds `t_hat = 2.0` (OFF), `nextafter(2.0, +inf)` (ON), `165.0` (ON), and `nextafter(165.0, +inf)` (OFF).
   - Compare our zero-arm sampler directly against **real unmodified `protenix.model.generator.sample_diffusion(..., guidance_configs={"enable": False})`** in the `protenix` conda env (`CPU FP32`, dummy denoiser, exact outer-chunk / inner-step order, matching `utils.py` `81784461` unmasked centering, SciPy `Rotation.random().as_matrix().float()`, `rot_vec_mul` FP32 multiply-add, torch translation, AND churn draw even when `gamma == 0`), asserting same-device same-chunk raw byte equality across `init`, `x_aug`, `x_noisy`, `t_hat`, `x0`, `x_next`, `final`, exact RNG draw consumption order, zero extra draws, and batch call count `T * ceil(N_sample / chunk)` (`200` full-batch for `N_sample=5, T=200`). Real weights and H800 GPU byte parity remain explicitly unverified until `1C`.

---

## 4. Sub-Stage `1A-Inputs` Explicit Complete Public Metadata Whitelist (Metadata Only — Pending Separate Codex #1 Sign-Off per §170.5)

No file below is opened by `1A-Synth`. Before any future `1A-Inputs` execution, Codex #1 reviews this complete closed whitelist (ZERO arbitrary manifest dereferencing; stop immediately on any unlisted path; file-byte digest check strictly separated from offline feature-rebuild check; Phase 4C's `0.998035 / 0` retained strictly as historical anchor, never substituting for fresh verification):

| # | Role | Exact Path (under `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/`) | Mode / Owner | Size (B) | SHA-256 | Read Layer |
|---|---|---|---|---|---|---|
| 1 | Blind sequence manifest (only `9ZIF` & `9N9C` entries read) | `RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json` | `0644 0:0` | `18,636` | `1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac` | Byte verify + `9ZIF`/`9N9C` metadata only |
| 2 | `9N9C` protein unpaired A3M | `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9n9c_6fdc57ce/non_pairing.a3m` | `0644 0:0` | `528,450` | `fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5` | Byte verify + offline featurize |
| 3 | `9N9C` protein paired A3M | `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9n9c_6fdc57ce/pairing.a3m` | `0644 0:0` | `373` | `9ae5c5ce41d37c7465d4ee1cd2d0dcf70166b8cd160f7696ab975ef170da23c7` | Byte verify + offline featurize |
| 4 | `9ZIF` protein unpaired A3M | `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9zif_26cfeb4e/non_pairing.a3m` | `0644 0:0` | `1,519,208` | `a2241a607f6d57921fdb36a46ebcc44f4591182cf50377bd74af3382d10a454d` | Byte verify + offline featurize |
| 5 | `9ZIF` protein paired A3M | `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9zif_26cfeb4e/pairing.a3m` | `0644 0:0` | `124` | `dae3bd9ea0465b0598d49bdb0c8ad1b4e3f347f846c8bff170ff36e6c499da23` | Byte verify + offline featurize |
| 6 | `9ZIF ON_U` Rfam RNA unpaired A3M | `RFM_rnp_exec/phase4_pan_rnp_audit/cond4c_rna_msa/9zif_rna_rfam_unpaired.a3m` | `0644 0:0` | `278,521` | `7c7fd2f5dc2356e1eb231883cef1626021e6c50e4bfbf31f3b32192c6cd25a3f` | Byte verify + offline featurize |
| 7 | Offline CCD dictionary CIF (via symlink in `protenix_ccd_root`) | `3078-linziqian/datas/af3-dev/release_data/components.v20240608.cif` | `0644 0:0` | `427,767,290` | `7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0` | Offline featurize dependency |
| 8 | Offline CCD RDKit pickle (via symlink in `protenix_ccd_root`) | `3078-linziqian/datas/af3-dev/release_data/components.v20240608.cif.rdkit_mol.pkl` | `0644 0:0` | `125,903,802` | `2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd` | Offline featurize dependency |
| 9 | Protenix base config | `Protenix/configs/configs_base.py` | `0644 0:0` | `15,851` | `36c298136de4c72229aa00a13bd31552dd6995ba4a69d8e11c5372410101e566` | Config provenance |
| 10 | Protenix data config | `Protenix/configs/configs_data.py` | `0644 0:0` | `11,514` | `6726361b80bcf74286a9c3b7937b2d889ded241d4a2f39ff893fb6abe9889806` | Config provenance |
| 11 | Protenix inference config | `Protenix/configs/configs_inference.py` | `0644 0:0` | `1,420` | `0a1b8f79f6b770af74d3e27f3b60b21f05848aa3477bc33ca9b16abcd7755bab` | Config provenance |
| 12 | Protenix model-type config | `Protenix/configs/configs_model_type.py` | `0644 0:0` | `10,572` | `b3d3c3ca64e8030e6469143831dd246d26a73c687a998ec3beb5faf98f1fe377` | Config provenance |

---

## 5. Stage-1B / 1D Mask, Disjointness & Mapping Clarifications (Closing Codex #1 §170.5)

- **Common Mask Scope**: For each `(target, packet)`, the unrestrained evaluation mask (`±2` or `±4`) excludes every native protein-RNA contact whose protein residue index lies within `±m` of ANY restrained protein residue index in that packet (applied across ALL identical protein copies on `9N9C`) **OR** whose RNA nucleotide index lies within `±m` of ANY restrained RNA nucleotide index in that packet. The exact same packet-level mask is applied identically to `Base`, `B_atom`, and `B_rigid`.
- **Packet Disjointness & Scoring Pool Distinction**: Packet construction pool (`native heavy_atom_min_dist <= 5.0 Å AND residue_centroid_dist <= 12.0 Å`) is explicitly distinguished from the DockQ scoring contact denominator (`native heavy_atom_min_dist <= 5.0 Å`). Disjointness between `pkt_01` and `pkt_02` is enforced at the exact `(prot_res_idx, rna_res_idx)` pair level (and per-residue endpoint overlap across packets is logged verbatim). Any accidental native contact produced by a `PermNull` derangement is explicitly counted and logged (`n_permnull_accidental_native`).
- **Chain Mapping**: Fixed deterministic DockQ 2.1.3 chain-mapping assignment per `(target, sample)` with tie handling logged (`9ZIF` unique `1P/1R`; `9N9C` optimal homodimer `A/B` bijection from DockQ with exact mapped interface labels `A:C`, `B:C` preserved).
- **`0C` Status**: Strictly **`BLOCKED`**.
