# Phase 5 Card #4 Stage-0 Pre-Lock Protocol v1 (Modular Zero-GPU Audits: `0A` / `0B` / `0C`)

> **Scope, Strict Isolation & Separate Sign-Off Rules**
> - **Zero GPU / Zero New Reference Unsealing**: Stage-0 authorizes ZERO GPU inference, ZERO re-opening of `4cd5ed2c`, ZERO access to `refs_asm1` (`0700 root:root`), `stage1c_9N9C_ref_only_v1` (`0700 root:root`), `stage1c_layer2_stratified_report.json`, any unexposed target (`8AXB/8WRT/8ZTY/9IZM/8WF8`), or any `late >= 2025-07-01` path.
> - **Three Strictly Decoupled Modules (`0A`, `0B`, `0C`)**: Each module has its own independent script, input whitelist, execution process, output artifact, and **separate sign-off gate**. `0A` and `0B` do NOT depend on `0C`. If `0C` lacks sign-off or clean public inputs, `0C` stays `BLOCKED` with ZERO fallback to sealed/mixed files.
> - **Prior Verdicts Permanently Preserved**: Stage-1 `STOP_AT_BLIND_DIAGNOSTIC` (`3339f7db`), Stage-1B `CONVERGED_PATTERN_C_MIXED` (`a77159bd`), and Stage-1C `D4_DIRECTIONAL_NEGATIVE_OR_NULL` + `STOP` (`PHASE5_CARD3_STAGE1C_CLOSURE_REPORT_v1.md` `9ebcdde2` + `work_codex1/p5_c3_closure_note160.md` `4786b982`) remain permanently unchanged.
> - **Evidentiary Discipline**: All exposed dev targets have **`n_unexposed_independent_targets = 0`**. Historical outcomes are descriptive inventory only — NEVER a prospective selection rule and NEVER reused as a baseline against fresh intervention runs (regression-to-mean guard).

---

## Module 0A — Cross-Protocol Error Decomposition & Synthetic Algebraic Audit (`audit_phase5_card4_stage0a_decomp.py`)

### 0A.1 Runtime & Read-Only Input Whitelist
- **Runtime**: OS user `nobody` (`UID/GID 65534`), `CUDA_VISIBLE_DEVICES=''`, network socket/urllib hard-blocked, private `TMPDIR`, 2× cold-start byte-identical verification required.
- **Read-Only Byte-Stream Locking**: Every whitelisted file is read ONCE into memory, SHA-256 verified against the exact 64-hex digest below BEFORE parsing; script NEVER modifies existing file permissions in-place (`0644` files remain `0644`), NEVER follows or opens any path embedded inside JSON reports, and NEVER reads `stage1c_layer2_stratified_report.json`.

| # | Whitelisted File (Relative to `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/`) | Mode / Owner (Untouched) | Bytes | Locked SHA-256 |
|---|---|---|---:|---|
| 1 | `RFM_rnp_exec/phase5_card3_native_constraint/stage1c_9N9C_u_eval_parent_v1/stage1c_9N9C_u_ref_diag_v1/stage1c_layer1_opaque_report.json` | `0444 65534:65534` | 10,386,796 | `abf75bf2500fa1beae649145dc65b7ae62d98e1ebf3da957c2916b562f0c13c2` |
| 2 | `RFM_rnp_exec/phase5_rnamsa_and_local/card1_run/phase5_card1_eval_report.json` | `0644 0:0` | 1,542,408 | `e4fcc96c05045e3ec1b09bc974527b02ac7ea7b8320ee00ae3338cb6b94b5de8` |
| 3 | `RFM_rnp_exec/phase4_pan_rnp_audit/cond4c_9zif_run/cond4c_eval_report.json` | `0644 0:0` | 45,085 | `0381f2314c2014561c5851f017b96c8fb336e3842a069226c65b65e52605140d` |
| 4 | `RFM_rnp_exec/phase4_pan_rnp_audit/phase4b_pan_rnp_report_v1.1.json` | `0644 0:0` | 195,332 | `bf1156664becc214f2454f19793828b4130d520e83abcda0d5285dab6d9a57de` |
| 5 | `RFM_rnp_exec/phase5_rnamsa_and_local/card1_run/PHASE5_CARD1_ERRATA_v1.1.md` (reference check) | `0644 0:0` | 7,934 | `ce139263eef2fe2167c100cc04e4cde3b36bded80add2b98bf8ea48f851c3213` |
| 6 | `RFM_rnp_exec/phase5_card3_native_constraint/PHASE5_CARD3_STAGE1C_CLOSURE_REPORT_v1.md` (reference check) | `0444 0:0` | 23,290 | `9ebcdde23518b14eff757101d38e12d3651642f85672b74e82cc17b208a4d7f1` |
| 7 | `RFM_discuss/work_codex1/p5_c3_closure_note160.md` (reference check) | `0644 0:0` | 1,706 | `4786b9826c270784ab141849395e84c6226957898634b724e2164b3fee8bec76` |

- Note on `nobody` readability of file #1: `stage1c_9N9C_u_eval_parent_v1/` is `0700 65534:65534`, so `UID 65534` (`nobody`) natively traverses and reads `abf75bf2` without changing any directory permissions; `e4fcc96c`, `0381f231`, `bf115666` are `0644` under `0755` parents and readable by `nobody`.

### 0A.2 Part 0A-1 — Non-Tautological Synthetic Decomposition Verification (FP64 `tol = 1e-12`)
- **Independent Computation Rule (Anti-Tautology)**:
  - Compute `F² = mean(||R_prot(y_i) + t_prot - y_i^nat||²)` directly on pre-translation matched RNA coordinates;
  - Compute `T² = ||mean(R_prot(y_i) + t_prot) - mean(y_i^nat)||²` directly from centroids;
  - Compute `I² = min_{R ∈ SO(3)} mean(||R(y_i - ȳ) - (y_i^nat - ȳ^nat)||²)` via proper Kabsch (`det(R)=+1`);
  - Compute `G = mean(||R_prot(y_i - ȳ) - (y_i^nat - ȳ^nat)||²) - I²` **independently** from centered residuals minus proper Kabsch MSE, and cross-check `|F² - (T² + I² + G)| <= 1e-12` and `G >= -1e-12` (NEVER define `G := F² - T² - I²` to verify itself!).
  - Compute homodimer decomposition under a **pre-specified fixed chain mapping**: `D_dimer² = (n_A d_A² + n_B d_B²)/(n_A + n_B) + D_shared²` where `D_shared²` is computed independently from the difference between shared-transform MSE and weighted independent-chain MSE.
- **Required 11 Synthetic Fixtures**:
  1. Pure rigid translation (`I² = 0, G = 0, F² = T² > 0`);
  2. Pure rigid proper rotation (`T² = 0, I² = 0, F² = G > 0`);
  3. Pure internal deformation (showing `G` couples conformation & rotation — explicitly NEVER labeling `G` as a pure rigid angle!);
  4. **6-point fixed-90° rotation scale test (`s: 1 -> 2`)**: explicitly verifies `G` doubles in ratio `4/3 -> 8/3` (or `s²` scaling on coordinates, verifying the exact 6-point fixture from §162.2);
  5. Combined translation + rotation + deformation (`T² > 0, I² > 0, G > 0`);
  6. Mirror reflection (`det = -1` input -> proper `SO(3)` Kabsch enforces `det = +1`, yielding strictly positive `I² > 0`);
  7. Rank-deficient / collinear / planar degenerate coordinates (explicitly flagged `ill_conditioned_orientation_unidentified = True`, separated from well-conditioned `1e-12` identity checks);
  8. Unequal chain lengths (`n_A != n_B`) verifying exact matched-residue weighting in homodimer decomposition;
  9. Missing-point boolean masks (verifying exact common-support intersection);
  10. Identical-chain swap & exact tie handling (explicit fixed mapping vs tie-break record);
  11. Global `SE(3)` invariance (`|Δ| <= 1e-12`) & uniform coordinate scaling (`F², T², I², G` scale by `s²`).

### 0A.3 Part 0A-2 — Strictly Non-Pooled Historical Reconciliation Table
- **Anti-Pooling & Exact-Attribution Rules**:
  - Separate tables by `(report_sha, panel, model/checkpoint, msa, arm, raw/rel, set u/v, fixed_idx/Top-1, matched residue counts & coverage, chain-equivalence mapping, interface denominator)`.
  - **Explicit Corrections Baked In**:
    - Card `#2C` (`PHASE5_CARD2C_STAGE1B_CLOSURE_REPORT_v1.md`): explicitly logged as **blind functional gate ONLY — NEVER reference-scored** (retracting any prior "three cards all Q≈0.02" shorthand).
    - `9N9C` & `8ZQ9` (`Phase 4B Panel 1`, `Raw protenix-v2.pt` `U Top-1`): `9N9C ref2 = 0.037726 (u) / 0.024564 (v)`; **`8ZQ9 ref2 = 0.038732 (u) / 0.076488 (v)`** (`433/747` protein matched) — strictly separated from historical `Protenix v0.5.0` Panel 3 (`8ZQ9 ref2 = 0.1015`).
    - `9ZIF` (`Phase 4C`, `cond4c_eval_report.json`): per-set `u / v` listed unmerged (`ON_U`: `RNA RMSD = 12.36 / 11.89 Å`, `PR_DockQ = 0.226229 / 0.208257`, `Q_upper_strict = 0.7172 / 0.6956`, `PR clashes <1.5 Å = 14 / 23`).
    - `7ZLQ` (`Phase 4B Panel 3`, `Protenix v0.5.0`): `refc = 0.7636` (per-chain rigid fit), `ref2 = 0.0670` (group rigid fit), `Q_upper_strict = 0.882725` (conservative upper bound) strictly separated.
    - `9N9C` (`Card #3 Stage-1C`, `abf75bf2`, Layer-1 opaque ONLY — zero Layer-2 decoding!): exact per-slot `F² = T² + I² + G` and homodimer `263.72738 = 156.10572 + 107.62166 Å²` reported ONLY from exact per-slot records.
  - **No Faked Squared Means (`E[X²] != (E[X])²`)**: Wherever a historical report provides only mean/Top-1 RMSD scalars without unrounded per-slot coordinates/common transforms, `F²/T²/I²/G` decomposition fields MUST be recorded as `NA (missing_per_slot_common_support)` — NEVER squaring mean RMSDs!
  - **Descriptive Taxonomy (Per `target × model × condition` ONLY; NEVER transferring Protenix labels to Boltz-2!)**:
    - Must include **`MIXED_OR_INSUFFICIENT_EVIDENCE`** (explicitly covering `9H1K` RNA `36/59`, `8CBO` RNA `58/78` + 5-chain protein assembly unproven by per-chain RMSD, `9GBZ` long RNA `79/135` & protein `155/246`, `8ZQ9` protein `433/747`).
    - Explicitly states: high `Q_upper_strict` means only "not mathematically excluded"; low `ref2` is NOT an impossibility proof; ZERO dev target is pre-labeled "proven pure positioning difficulty".

---

## Module 0B — Pure-Synthetic Numerical Audit of Zero-VJP Direct `x_0` & Boltz-2 Potential/FK/Schema Semantics (`audit_phase5_card4_stage0b_potentials.py`)

### 0B.1 Runtime & Pure-Synthetic Isolation
- **Runtime**: OS user `nobody` (`UID/GID 65534`), `CUDA_VISIBLE_DEVICES=''`, network socket/urllib hard-blocked, private `TMPDIR`, 2× cold-start byte-identical verification required.
- **Zero Real Data**: Imports ONLY local read-only library code (`Protenix` & `boltz 2.2.1`, ZERO edits to either!) and runs on purely synthetic coordinates/tensors/dummy callables. ZERO weights, ZERO real sequences, ZERO real reports, ZERO real MSA/refs.

### 0B.2 Part 0B-1 — Protenix `ρ=0` Direct `x_0` Path & Step-Indexed RNG Isolation (Minimal B Foundation)
1. **Upstream Bug Reproduction (`Protenix/protenix/tfg/engine.py:392-495`)**:
   - Invoke actual `TFGEngine.step` on synthetic tensors with `rho=0.0, mu=0.0, mc_std=0.0, projection_steps=0, outer_steps=1`: verify single-step output matches plain Euler (`0.0` diff) WHILE global RNG advances by 1 discarded `randn_like` (`engine.py:493`), causing next-step noise divergence (reproducing §162.1's `2.707973` divergence on identical seed).
2. **Step-Indexed RNG-Locked Zero-VJP Direct `x_0` Wrapper Verification**:
   - Lock initial noise, per-step augmentation, and per-step churn explicitly by `(sample_idx, step_i)` (skipping discarded `outer == outer_steps - 1` noise draw);
   - Verify `mu = 0.0` arm is **bit-identical (`max_abs_diff = 0.0`)** to `Base` Euler on BOTH per-step coordinates AND subsequent noise tensors across multi-step synthetic rollouts, with **zero `autograd.grad` through denoiser** (`torch.no_grad()` on denoiser enforced).
3. **Propagation Identity Audit (`generator.py:196-264`)**:
   - Verify linear response of `x_next` to an `x_0` shift `δ`: exact `Δx_next = η * (1 - c_τ / t_hat) * δ`, checking sign convention, units, final step (`c_τ = 0 -> η * δ`), and batch/sample broadcasting; explicitly document that Protenix TFG `MC` dimension is distinct from `FK` particle dimension.

### 0B.3 Part 0B-2 — Scalar Potential Mathematics, Copy Semantics & Outlier-Robustness Matrix
1. **Four Distinct Objectives Audited Separately (Smooth FP64 Multi-Step Central FD `tol <= 1e-6` + Directional Derivative + Net Force `<= 1e-12` + Net Torque `<= 1e-12` + Translation/Rotation/Permutation Equivariance; FP32 Reported Separately; NEVER FD-Test Stochastic Resampling!)**:
   - **(i) Stock `boltz 2.2.1` `ContactPotentital`**: reproduce `potentials.py:165` `0.80323559` coordinate error and `λ=2.15153, e=(2,3)` weight `+0.304997` on farther pair.
   - **(ii) True Boltzmann Soft-Min Gradient (`1 - λ(e - f)`)**: reproduce non-monotone negative repulsive weight `-0.096621` on farther pair (`e=(2,3)`).
   - **(iii) New Objective — `LogSumExpContactPotential`**:
     $$E_g(e) = -\frac{1}{\lambda}\log\left(\frac{1}{|g|}\sum_{i\in g} e^{-\lambda e_i}\right), \quad \frac{\partial E_g}{\partial e_k} = s_k = \text{softmax}(-\lambda e)_k \in [0, 1]$$
     - Explicitly verify: `λ=0` exact arithmetic mean; tiny-`λ` (`1e-8..1e-4`) continuity; large-energy underflow stabilization (`e=(60, 61)` at `λ=8.0`, zero `NaN/0/0`); finite-`λ` residual behavior when one pair is satisfied (`e=(0, 10)` still yields positive `E = log(2)/λ` and small non-zero pull on the unsatisfied pair `s_2 = e^{-10λ}/(1+e^{-10λ})`); single-item (`|g|=1`), all-equal energies, empty group (`0` pairs), padded atoms, non-finite coordinate/threshold rejection, shared-endpoint gradient accumulation across overlapping restraints, `d=0` zero-distance guard, and threshold (`d = upper`) one-sided derivative check.
   - **(iv) Outlier-Robustness Matrix (Aligned at Identical Mid-Range Slope!)**:
     - Explicitly distinguish: **Linear Flat-Bottom** (already bounded constant slope `k` at large distance, unbounded linear energy), **Huber Flat-Bottom** (smooth near threshold, constant slope at infinity — does NOT decay to 0!), and **Cauchy / Log-Lorentzian Flat-Bottom** ($\phi(r) = \frac{k\delta}{2}\log(1 + (r/\delta)^2)$: gradient decays as $O(1/r) \to 0$ on distant outliers while energy grows logarithmically, still unbounded!).
     - Match mid-range slope across all 3 and report **separate** near-target gradient/torque, distant-outlier gradient/torque, and FK energy contribution across 5 scenarios: (a) clean `5/5`, (b) `4/5` + 1 distant FP (`>30 Å`), (c) `4/5` + 1 near FP (`19–22 Å`), (d) `4/5` + 1 distant TP (`25–30 Å`), (e) 5-position rotation of the outlier slot.
2. **Experimental Observation Unit & Copy-Assignment Semantics (Explicitly Non-Equivalent!)**:
   - Reproduce §162.3's 2-observation homomer cost matrix `[[0, 12], [12, 0]]` at `λ = 2`:
     - **Per-restraint copy-choice (independent union per restraint)**: `E_LSE = 2 * (log(2)/2 - ...) = 0.693147` (`≈ ln(2)` for `e=(0,12)` per row);
     - **Whole-packet shared copy-assignment (copy A for all OR copy B for all)**: `E_LSE = 12.0`;
     - **Both-copies penalized (stock `featurizerv2.py:2097` split `union_idx`)**: `E = 24.0`.
   - Test & document: full-group replication invariance vs local-duplication weight change, deduplication rule, per-copy prior, unequal atom-pair counts between copies, masked/unresolved copy, gradient permutation equivariance, and strict separation from trunk chain-specific (`A` vs `B`) tags.
3. **Atom-Level Stereochemical Negative Fixtures (Beyond Rigid `det=+1`)**:
   - Synthetic atomic fixtures verifying detection of: (a) local chiral inversion (`CA` / `C1'`), (b) zero-volume degenerate tetrahedron, (c) covalent bond-length violation, (d) aromatic/sugar ring piercing, (e) same-type and cross-type steric overlap. Record finiteness, max coordinate displacement, and pre/post failure counts (never equating `torch.no_grad()` with numerical stability!).

### 0B.4 Part 0B-3 — Boltz-2 Physical Stack Regression, FK Audit & Schema/MSA Audit
1. **Boltz-2 Physical Stack Individual Audit (No Silent Replacement!)**:
   - Reproduce §162.1's `SymmetricChainCOMPotential` bug (`x=(0,1),(3,4)`, true COM distance `3`, stock computes `2`, reported grad `1.0` vs central FD `0.333328` due to `scatter_reduce("mean")` over zero-initialized tensor at `potentials.py:36-44, 102-110`);
   - List activation status and individual FD / behavior verdict for each stock Boltz potential (`VDWOverlap`, `Connections`, `PoseBusters`, `ChiralAtom`, `StereoBond`, `PlanarBond`, `SymmetricChainCOM`, `Contact`, `TemplateReference`); isolate unverified/buggy items explicitly.
2. **Isolated `FK` Resampling Audit (`diffusionv2.py:398-528`, Separate from Gradient Step)**:
   - Audit: `K=1` particle, equal energies (verifying multinomial with-replacement can duplicate particles even at uniform weights!), zero noise, skip/last step, extreme weights (`softmax` stability), batch-group & ancestor permutation, `ESS` & unique ancestor counts, fixed RNG determinism, and **explicit effective denoiser forward-call count (`num_particles × steps`)** distinct from returned sample count.
   - Note that enabling `fk_steering=True` alone in `potentials.py:670-787` registers physical + Contact + Template resampling energies.
3. **Boltz-2 Schema & Featurizer Synthetic Audit**:
   - Inspect `schema.py:1108-1145` & `main.py:565-632` (protein-only regular MSA parsing; a3m/csv protein dict) and synthetic RNA chain pass through `featurizerv2.py:243-301, 335-419, 549-570, 1618-1624` (checking gap-with-valid-mask, query row 0, non-gap non-query rows, profile, deletion, paired, sampling, and protein-side invariance);
   - Audit intra-RNA `Contact` parsing (`schema.py:1527-1594`: forces all-atom pairs between two tokens — CANNOT be equated to C1'–C1' distance or base-pair verification!);
   - Audit `Pocket` whole-binder semantics, overlapping `Contact` overwrite on trunk encoding while `force` potential stays retained, and record exact full-vector 18 Å norms (`42.67 / 46.28 / 44.15`, explicitly NOT inferring 3× effect from single-column norms!).

---

## Module 0C — Public-Sequence Local `full_af3_c90` Coverage Audit Spec (`audit_phase5_card4_stage0c_rnamsa_cov.py` — SEPARATE SIGN-OFF; ZERO REAL SEARCH YET)

- **Strict Decoupling**: Completely independent process and output directory from `0A` and `0B`. **NO real database search is executed until `0C` receives its own explicit sign-off.** If any boundary below is unmet, `0C` stays `BLOCKED` with zero fallback.
- **Locked Public Sequence Whitelist (8 RNA Chains Across 7 Exposed Dev Targets — Public Blind Manifests ONLY, Zero Sealed Access)**:

| Target | Source Public Manifest (Locked SHA-256) | `entity_index` | `count` | Length (nt) | Locked `seq_sha256` |
|---|---|---:|---:|---:|---|
| `9N9C` | `day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json` (`1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac`) | `1` | `1` | `93` | `7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5` |
| `9ZIF` | `day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json` (`1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac`) | `0` | `1` | `417` | `426faa79f76f3831a12197d1f537f3610be8b5813983811c72a7bcf8bd0e893a` |
| `8ZQ9` | `day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json` (`1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac`) | `0` | `1` | `159` | `010c5aff0028664d6d1dc47f99b0c32a3a26f2ddd4e8503c72a21e3d3f14edc4` |
| `9GBZ` (short) | `phase5_rnamsa_and_local/blind_workspace/phase5_blind_manifest.json` (`4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`) | `2` | `1` | `11` | `5236b829a94d3ccbde3e6307968e003463e38b14d168f57a8945c784b89646e3` |
| `9GBZ` (long) | `phase5_rnamsa_and_local/blind_workspace/phase5_blind_manifest.json` (`4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`) | `3` | `1` | `135` | `869c060c4e15bbb40db0d599353fef4a65b1a09e40186ee68bd24fb975fc4285` |
| `9H1K` | `phase5_rnamsa_and_local/blind_workspace/phase5_blind_manifest.json` (`4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`) | `1` | `1` | `59` | `fcd7cb181184f81dcbb486bfde4ff683245ffec36fd5b4e8292fdf56a7f4fc8c` |
| `8Z1F` | `phase5_rnamsa_and_local/blind_workspace/phase5_blind_manifest.json` (`4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`) | `0` | `1` | `86` | `9067f2ee3ddebde606b987864952e72ef33a9c97079f6d64baa692bee72ba657` |
| `8CBO` | `phase5_rnamsa_and_local/blind_workspace/phase5_blind_manifest.json` (`4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`) | `2` | `1` | `78` | `3b77086a91b35d45144d237b56bcf49954cff6533510648ddf923b4269770692` |

- **Locked Local Binary, Index & Resource Caps (100% Offline, Zero Remote Fallback)**:
  - Binary: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/repos/rMSA/bin/blastn` (`BLAST+ 2.10.1+`, `39,378,544 B`, SHA-256 `8571eed03a00511a7c50f343763abc8e0c1f68396bb51a47d894b94e82a70711` verified before execution).
  - Local Database: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/indexes/full_af3_c90/blastdb/af3_c90` (`af3_c90.nal` alias over volumes `af3_c90.00..04`, created `2026-12-28`, `build_meta.json`: `28,918,228` raw / `14,102,053` C90 rep seqs built from `rfam.fasta.gz + nucleotide_collection.fasta.gz + rnacentral.fasta.gz`).
  - Fixed Query Parameters & Caps: `-task blastn-short` (`len < 30`, i.e., `9GBZ` `11 nt`) / `-task blastn` (`len >= 30`), `-evalue 1e-3`, `-max_target_seqs 2000`, `-strand both` (orientation recorded explicitly: plus vs minus!), `-num_threads 16`, per-query hard timeout `120 s`, `CUDA_VISIBLE_DEVICES=''`, network hard-blocked, `UID/GID 65534`.
  - **Mandatory Statistics-Only Output & Boundary Disclosures**:
    - Output JSON emits **ONLY numeric summary statistics** — **STRICTLY ZERO hit IDs, ZERO hit sequences, ZERO linked PDB/accession strings**.
    - Separates status buckets: `OK`, `EMPTY_ZERO_HIT`, `EMPTY_AFTER_DEDUP`, `TRUNCATED_AT_MAX_TARGET_SEQS`, `UNPARSEABLE`, `FAILED`, `NOT_RUN`.
    - Separately counts: `n_hsps`, `n_dedup_subjects`, `n_non_self_exact`, `n_aligned_projected_rows` (projected onto query columns with `cov >= 0.50`, strand-disambiguated), `n_post_trim_model_rows` (after Protenix RNA MSA truncation/dedup rules), identity & coverage quantiles (explicitly distinguishing short-fragment high identity from full-length identity!), `n_ge99_any_cov`, and `n_ge99_cov_ge_0p90`.
    - **Mandatory Database Scope Disclosures**: (1) `full_af3_c90` physical bytes may contain sequences identical to held-out `mid`/`late` sets — ZERO claim of physical exclusion; (2) DB name does NOT prove non-Rfam provenance; (3) zero hits applies strictly to the locked BLAST+ `2.10.1+` query rule (never labeled "true biological orphan"); (4) hit count does NOT prove effective model feature increment or intervention value and CANNOT be used post-hoc to alter evaluation denominators.

---

## Stage-1 Design Preview (Discussion Only — ZERO GPU or Execution Authorization in Stage-0)

Aligned with Codex #1 §162.4 and Codex #2 §98:
1. **Priority Order for Future Pre-Locked Stage-1**:
   - **Fold-Rescue Branch C** (if and only if `0C` + feature-diff audit confirms genuine non-query RNA MSA feature increment on a fold-broken target; zero effective increment -> `NOT_TESTABLE`; 2D RNA constraints require a separate independent error-model spec later).
   - **Primary Guidance Branch — Minimal B (`Protenix-v2`, `ρ = 0` Direct `x_0` Coordinate Update, Zero VJP)**:
     - Single clean switch: `μ = 0` vs `μ > 0` on fixed packets, fixed scalar potential, locked step-indexed RNG tape (`μ = 0 == Base` bit-for-bit!), identical forward-call budget, **NO FK, NO projection, NO physical potentials, NO relaxation** mixed in;
     - Fresh paired control (`Y - Z`, NEVER historical baseline `X`!), blank/mismatch/PermNull controls, unrestrained masked `Fnat`, assembly/positioning/clash guardrails; if later attributing VJP vs direct `x_0`, run a fresh matched same-potential/same-window/same-budget VJP arm (never reuse historical Card #2B).
   - **Secondary Guidance Branch — Minimal A (`Boltz-2`)**:
     - Confirm baseline assembly & features first; on identical trunk tags, switch ONLY fixed coordinate update `0` vs `> 0` (keeping physical potentials, FK resampling, distance thresholds, and `Pocket` strictly separate single-factor or explicitly labeled composite ablations).
2. **Cutoff & Exposure Disclosures**: `Protenix-v2` `2021-09-30` is strictly the wwPDB structure cutoff (distillation, templates, MSA databases, and family overlap require separate verification); `Boltz-2` checkpoint cutoff remains `UNKNOWN`; all exposed dev targets have `n_unexposed_independent_targets = 0`.
