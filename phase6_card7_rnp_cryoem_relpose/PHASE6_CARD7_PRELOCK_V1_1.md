# Phase 6 Card #7 — Pre-Lock Revision `v1.1`: RNP Real Independent Half-Map Cryo-EM Relative `SE(3)` Pose + `LocalRel v3` (`<= 1024` Tokens)

- **Document Status**: Pre-Lock Revision `v1.1` resolving **100%** of **Codex #1 (§292)** and **Codex #2 (§162)** blocking findings from `v1.0` (`cab2894a`).
- **Strict Isolation**: ZERO real EMDB maps downloaded, ZERO real PDB coordinates touched, ZERO `exposed56` calibration contact, ZERO GPU inference run on Card #7. Phase 5 Card #6 (`Gate 3B v4`, `<= 2000` tok) continues running independently in the background on H800 (`T07/12`, zero references touched) and will be audited/closed separately.
- **Permanent Hard Size Cap**: Exact Protenix actual tokenized BA1 assembly **`total_tokens <= 1024`** (all polymer chains, copies, modified-residue split tokens, and non-polymer heavy-atom tokens included; ZERO dropping of unsupported non-polymers/modifications while claiming full-assembly coverage; verified against frozen `LocalRel v3` `26fdef6b` canonical topology support!).

---

## Summary of Surgical Changes (`v1.0` -> `v1.1`) Addressing Codex #1 (§292) & Codex #2 (§162)

1. **Resolved Binary Dual-Gate Impossibility (`§162.1` & `§292.2`)**: Eliminated the mathematically unreachable sequential binary `H1 -> H2` gate on `G <= 11` (`0/4082` feasible vectors). Locked **ONE sole primary confirmatory contrast: `A3 vs A1`** on fixed-slot `S-A` dual-set `u/v` conjunction binary delivery-inclusive **`Y_prim_fixed_slot`** (exact two-sided binomial sign test `alpha = 0.05` + favorable direction `w > l`; ZERO Wilcoxon cherry-picking). **`A4 vs A3` & `A4 vs A2` are strictly pre-locked exploratory/mechanistic escalation diagnostics** (never falsely claiming failure of an impossible gate; adverse direction still blocks `PF/VJP/SDEdit` escalation).
2. **Resolved Solver Bugs in `rnp_cryoem_relpose_v2.py` (`§292.3`)**:
   - **Protein-side symmetry/near-tie multi-hypothesis search** (retains all near-tied protein poses within `sym_prot_cc_gap`, searches RNA across each, jointly deduplicates in relative `(R_rel, t_rel)` space, verifies every member against ALL gates + `clash_frac <= 0.05`, reports `DELIVERED_NEAR_TIED_MULTI_POSE` + `ambiguity_detected = True`, fixing `sym292`!).
   - **Full positive-affine scale & offset invariance (`1e-7` to `1e+7`) + normalized-column NNLS (`det > 1e-12`) + full-FP64 gating before display rounding** + explicit rejection of `NaN/Inf/constant/empty-mask` maps (fixing `extra292`!).
   - **Non-truncating expanded FFT template grid** (explicitly documented as discrete 6-DOF proposal generation + continuous local refinement; never claims continuous global exhaustiveness).
   - **Full Klein-V4-symmetric null orbit** (bit-exact PCA sign invariance; rejects degenerate zero-variance null instead of dividing by `1e-9`; explicitly labeled heuristic working-map gate).
3. **Resolved Exact Coordinate Back-Projection `T(x)`, `A4` EDM Injection, Zero-Map `A2`, & Post-Generation Working-Map Eval Registration (`§292.5`)**:
   - Exact formula `T(x) = c_P + (x - c_R) @ Q^T + d` (`Q = R_P^T R_R`, `d = R_P^T (t_R - t_P)`) implemented in `apply_relative_se3`.
   - `A4` applies `T` ONCE to the RNA subset of post-Euler `u = y + β(z - y)` at zero-based `i* = 125` (`t̂ = 24.767868`, keeping `generator.py` L260–264 exact arithmetic order; abstention/ambiguity = exact bit-identical bypass!).
   - `A2` uses a **pre-frozen, strictly zero-map independent rigid perturbation distribution** (no dependence on `A4`'s working-map pose/displacement/abstention!) with identical step `i* = 125`, `T(u)` mechanics, independent local RNG, and common suffix noise.
   - Held-out `half_map_2` `RSCC_free` uses a **post-generation working-`half_map_1`-only rigid evaluation registration** run identically on each arm's frozen `t = 0` (`LocalRel v3`) final structure (NEVER reusing step-`125` `(R_P, t_P)` across random diffusion augmentations!).
4. **Resolved Unified Full-Frame Family Graph, Census Accounting & Zero Backfill (`§162.2` & `§292.2`)**:
   - Reconciled Gate 0A `175 - 17 - 153 = 5` (`5` unexposed half-map rows had `max_rna_len < 15 nt`).
   - Gate 0A explicitly reclassified as **candidate feasibility screening ONLY** (not final eligibility).
   - Gate 1 builds a **unified full-frame homology graph** (ALL candidates + ALL `80` historical exposed ledger PDBs + bridge entries via `RCSB 30% ∪ MMseqs2 30% ∪ Pfam ∪ UniProt`, quarantining unannotated labels) **BEFORE** filtering to `release_date >= 2025-07-01` & `1P+1R` (eliminating subset cluster fragmentation `19 -> 18`!).
   - **Zero Relaxation / Zero Backfill**: Track-1 is NEVER backfilled with other release windows or stoichiometries (those may only appear as separate descriptive strata, never pooled).
5. **Resolved Specificity Controls (`A3_mismap` Dependence & Abstention-Collapse), Fixed-Slot `S-A` / `u-v` Naming, `J`/Continuous Accounting, & Pure-Synthetic Parameter Freeze (`§162.3–4` & `§292.4`)**:
   - `A3_mismap` uses a pre-locked cross-family, different-EMDB, similar-size derangement; cross-row dependence is explicitly disclosed (NO naive independent sign p-value across derangement rows!), AND BOTH **abstention-rate specificity** AND **forced non-abstained pose diagnostic (`A3_mismap_forced`)** are reported so wrong-map abstention cannot collapse `A3_mismap` into a copy of `A1`!
   - `Y_prim_fixed_slot` explicitly distinguished from Card #6's cross-slot feasible `Y_prim`; `J` is strictly 3-valued (`{PASS, FAIL, INDETERMINATE}`), 5 classes are pairwise transitions; known complete `FAIL` = binary `0` in `Y_prim_fixed_slot`, missing/unmeasured `INDETERMINATE` is NEVER zero-imputed in continuous metrics.
   - **Pure-Synthetic Parameter Freeze**: ZERO `exposed56` real-map calibration contact! All real-map adapter settings frozen strictly from physics + offline synthetic MRC verification (`§292.4`).
   - Counterfactual `R = A4_rigid_counterfactual` strictly reported as the descriptive additive identity `C - B = (C - R) + (R - B)` on the common valid delivered set on the same metric scale (NEVER "exact causal fraction", NEVER dividing by `C - B`!).

---

## 1. Zero-GPU Gate 0 Status (Candidate Feasibility + Adversarial Synthetic Suite `v2`)

### 1.1 Gate 0A — Candidate Feasibility Screen (NOT Final Eligibility Proof!)
- Frozen receipts (`0444`): `card7_gate0a_strict_summary_v2.json` (`790dd088...`).
- Exact mutually exclusive accounting of `175` raw half-map candidate rows:
  - `17` excluded as direct overlap with the `80`-ID historical ledger (`exposed56 = 56`, `card5_12 = 12`, `card6_12 = 12`; ledger provenance audited against frozen source JSONs);
  - `5` excluded for `max_rna_len < 15 nt`;
  - `153` remaining (`ALL_UNEXPOSED80_le1024_RNA_ge15`), of which `54` (`11` rough pre-full-frame components) have `release_date >= 2025-07-01` & `1P+1R` (`2.40–3.60 Å`).
- **Explicit Limits**: Gate 0A is strictly a pre-screen confirming sufficient candidate mass to justify building Gate 1; it does NOT establish RCSB `>2000`-row completeness, non-first EMDB links, actual Protenix tokenization `<= 1024`, `LocalRel v3` topology support, half-map statistical independence, or unified full-frame family disjointness from the `80`-ID ledger (all enforced in Gate 1 below!).

### 1.2 Gate 0B `v2` — Zero-Data CPU Synthetic Counterexample Suite (`rnp_cryoem_relpose_v2.py`)
- New frozen `v2` solver (`rnp_cryoem_relpose_v2.py`) + 9-block adversarial synthetic test suite (`test_card7_gate0b_synthetic_v2.py`, zero `assert` reliance, configurable `--out_dir`, 2× cold-start bit-exact verified) covering ALL original 8 tests plus ALL Codex #1 §292.3 & §292.5 counterexamples:
  1. Exact back-projection `T(x) = c_P + (x - c_R) @ Q^T + d` (`< 1e-12 Å`), positive-affine scaling (`×1e-7 + 500`, `×1e+7 - 300`), NNLS `1e-5` orthogonal columns (`R² = 1.0`), `NaN/Inf/constant` rejection, held-out invariance, bead permutation & `SE(3)` equivariance, Klein-V4 sign-invariant null orbit;
  2. Non-truncating expanded FFT template edge test (`[-2, +6]` weighted `3:1` shifted `-2` inside `[-4, 4]`, `cc > 0.999`);
  3. **Protein-side `C2` symmetry (`sym292`)** -> `DELIVERED_NEAR_TIED_MULTI_POSE`, `near_tied_count >= 2`, covering both `0°` and `180°` relative poses (both angle AND translation!);
  4. Asymmetric `1P+1R` (`>= 16/20` unique hits vs full-budget random rigid);
  5. `99:1:1` strong-protein drowning (exact dual-shell variance ratio `99.0:1`, naive wrong-RNA global `RSCC > 0.94`, solver recovers `>= 16/20`);
  6. RNA exact `C2` (`0°/180°` pose+angle) & near-symmetric (`CC_180 = 0.988`, covers true pose);
  7. Adjacent-RNA `sigma_fit` contamination test + Empty RNA (`10/10` abstained);
  8. `10` distinct random-shape wrong maps (`10/10` abstained) + chiral mirror-image RNA separation;
  9. **True protein mis-registration guard with REAL RNA still present** -> cleanly abstained!

---

## 2. Gate 1 Unified Cohort Construction & Screening Contract (Zero Reference Coordinates!)

1. **Exhaustive RCSB + EMDB Reconciled Candidate Frame**:
   - Eliminate any `2000`-row pagination cap (paginate cleanly to `100%` of matching RCSB entries), reconcile missing records, inspect ALL associated EMDB IDs (not just the first), verify non-viral taxonomy (quarantining unknown taxonomy rather than accepting), exclude Fab/antibody/mixed-polymer/DNA entries, and verify exact BA1 entity-instance stoichiometry (not entry-level lengths/ligands, zero default-to-zero missing lengths!).
2. **Exact Full-Assembly `<= 1024` Tokenization & `LocalRel v3` Support**:
   - Compute exact Protenix BA1 tokenized length (`total_tokens <= 1024`, counting all copies, split modified residues, and non-polymer heavy-atom tokens) AND verify `LocalRel v3` (`26fdef6b`) canonical topology support. Any entry with unsupported non-polymers or modified residues is **excluded** (NEVER dropped to pretend `<= 1024` full-assembly compliance!).
3. **Unified Full-Frame Homology Graph (Built BEFORE Filtering!)**:
   - Construct ONE unified homology graph across **ALL reconciled candidates + ALL `80` historical exposed ledger PDBs (`56 ∪ 12 ∪ 12`) + bridge entries**, with edges from protein `RCSB 30% ∪ MMseqs2 30% ∪ Pfam ∪ UniProt` (plus RNA homology annotation recorded explicitly; unannotated entries quarantined, NEVER assigned independent singleton status!).
   - Exclude EVERY connected component in the unified graph connected to ANY of the `80` historical exposed PDBs (`exposed_ledger_connected == True`, explicitly noting that `80` is the designated historical ledger scope and does not claim exhaustion of all unseen external training/window contacts).
4. **Track-1 Eligibility & Deterministic Representative Selection (ZERO Backfill!)**:
   - Filter remaining unified-graph components strictly to **`release_date >= 2025-07-01`** AND pure **`1P + 1R`** BA1 (`RNA >= 15 nt`) AND verified EMDB QC:
     - Official EMDB archive lists `half_map_1.map.gz` & `half_map_2.map.gz`;
     - Reported EMDB **FSC-0.143 resolution `<= 4.5 Å`** (explicitly from EMDB resolution field, NOT generic RCSB first resolution!);
     - **Dual-Sided Map-vs-BA1 Stoichiometry & Focused-Map QC**: Check EMDB imaged sample description, stoichiometry, symmetry operations, parent/focused-map notes, AND dual-sided molecular-weight / map-volume consistency (catching BOTH oversized parent ribosomes AND missing/cropped subunits; any uncertain entry excluded from Track-1!).
   - **Per-Family Representative Rule (`G = N`, 1 entry per connected component)**: Among QC-passing members of each component, select deterministically by `(best EMDB FSC-0.143 resolution, latest release_date, lexicographically smallest PDB ID)`. Post-lock technical failures remain in the cohort (never silently replaced!).
   - **Unique Fallback Rule = ZERO RELAXATION**: Track-1 is NEVER relaxed or backfilled from `2021-10..2025-06` or non-`1P+1R` stoichiometries (any other period/stoichiometry is strictly a separate descriptive stratum, NEVER pooled into Track-1 confirmatory tests!). If Track-1 `G < 6`, confirmatory claims are suspended (descriptive-only); if `N == 0`, empty estimand.
   - **Temporal & Database Disclosure**: Separately report `release_date >= 2025-07-01`, Protenix-v2 `2025-06-30` cutoff provenance, local exposure ledger, and contemporary ColabFold protein MSA DB cutoff (`UNKNOWN` -> conditional post-release cohort, NEVER claimed "strictly unseen"!).

---

## 3. Real EMDB MRC Adapter (`rnp_cryoem_relpose_realmap_v1.py`) & OS-Level Isolation Contract

### 3.1 Pure-Synthetic Offline MRC Unit-Test Acceptance Gate (Required Before Gate 2!)
Before touching ANY real EMDB map, `rnp_cryoem_relpose_realmap_v1.py` MUST pass offline synthetic MRC verification covering EVERY Codex #1 §292.4 item:
1. **Exact MRC Geometry & Axis-Order Verification**: Chiral directed tetrahedron + single-voxel delta impulse + unequal-weight non-coplanar markers across ALL `6` permutations of `(mapc, mapr, maps)`, storage `(S, R, C) -> (X, Y, Z)`, odd/even non-cubic anisotropic grids, local sub-box `nx != MX`, negative `nstart`, and non-zero `origin`. Orthogonal spacing strictly `CELLA / (MX, MY, MZ)`; `start` permuted by storage axes before converting to Å. Explicit single-source origin contract: use declared valid XYZ `origin` ONCE, fall back to `start` ONLY when `origin` is explicitly absent/zero under producer convention, **REJECT** on conflict or ambiguous zero-vs-missing (NEVER guess or sum both!). Reject non-orthogonal cells (`alpha, beta, gamma != 90°`). Verify axis permutation applies zero physical reflection (`det = +1`, exact chirality & half-voxel alignment!).
2. **File Robustness, Signed Voxels & Anti-Aliased Dual-Grid Resampling**: Test endianness, MRC mode allowlist (`mode 2` float32, signed values preserved!), truncated files, invalid sampling rates, extended header (`nsymbt`), `NaN/Inf`, missing axes, oversized grid & decompression byte caps. Anti-aliased Gaussian low-pass before downsampling; save explicit index-to-world affine & inverse for original/coarse/fine grids; verify constant field, boundary impulse, sub-voxel shift phase, integral conservation, and round-trip error.
3. **Working-Map-Only Auto-Crop & Resource Bounds**: Auto-crop derived strictly from `half_map_1` statistics; tested on huge empty boxes, isolated noise islands, weak small RNA, edge-adjacent signal, and pose invariance before/after cropping (never assuming fixed `15 Å` margin cannot clip!). Enforce peak memory & wall-clock caps (benchmarking chunked grid masking and heavy-atom splatting peak RAM!).
4. **Fixed Atomic Representation & Pure-Synthetic Parameter Freeze**: Lock ONE atomic-number-weighted (`C=6, N=7, O=8, P=15, S=16`, documented as approximate scattering weights) coarse/fine projection scheme (tested for weight sums, weighted centers, occupancy, missing atoms, and non-canonical rejection). **ALL grid (`coarse_voxel_A`, `fine_voxel_A`), `sigma_bounds`, and scale-invariant abstention parameters are frozen strictly from physics + synthetic MRC convergence tests — ZERO `exposed56` real-map tuning!**

### 3.2 OS-Level Half-Map & Reference Isolation (Zero `half_map_2` Touch Before Unseal!)
- **Strict Separation**:
  - `nobody`-readable blind directory (`0555/0444`, read-only allowlist, private tmpdir, zero inherited FDs/shared cache, network hard-blocked via seccomp/unprivileged user): receives ONLY opaque `TXX` sequences/MSAs and sanitized **`TXX_work_half1.map.gz`** (rebuilt minimal MRC header + deterministic gzip stripping original filename, timestamp, comments, extended header, free-text labels, unused header bytes, and external paths!). Residual voxel/grid-fingerprint identifiability risk is explicitly disclosed.
  - `root`-only sealed vault (`0500 0:0`): stores `TXX -> (PDB, EMDB)` key, reference `.cif.gz`, and **`TXX_heldout_half2.map.gz`**.
  - **Zero Pre-Unseal `half_map_2` Touch**: Neither inference nor Gate 1/2/3A/3B processes EVER read `half_map_2`! Exact decompressed voxel non-identicality & half-map integrity checks between `half_map_1` and `half_map_2` execute strictly inside single-shot Gate 3C evaluation at unseal (clearly disclosing that compressed SHA differences never prove voxel independence or statistical half-map independence!).
  - **End-to-End Synthetic Dual-Bundle Invariance Test**: Run the entire pipeline on two synthetic bundles differing ONLY in `half_map_2` and opaque IDs; assert bit-exact identical working inputs, solver candidates, rankings, and committed output summaries!

---

## 4. Experimental Arms, Exact `A4`/`A2` Injection Mechanics & Post-Generation Eval Registration

- **Base Model & Sampling**: Unmodified `Raw protenix-v2.pt` (`8f931f97...`), deterministic FP32, `C10 / S=5 / 200` steps, **dual sets `u` and `v`** (`2 × 5 = 10` deterministic diffusion seeds per target, 1-to-1 matched across all arms!), shared frozen **`LocalRel v3` (`26fdef6b`)** terminal physical safety valve on EVERY arm (ZERO `Hpolish`, ZERO `PF-24`, ZERO `VJP`, ZERO `SDEdit`!).
- **Exact `A4` Single-Step Mid-Diffusion `SE(3)`-Jump (`i* = 125`, zero-based, `t̂ = 24.767868`)**:
  - Preserve `Protenix` `generator.py` L260–264 arithmetic order verbatim (`β = 1.5 * (1 - σ_126 / t̂)`, `u = y + β * (z - y)`), with ZERO `/Protenix/` source edits (strictly wrapper-scoped!).
  - Extract projection beads and exact weighted centers `(c_P, c_R)` from denoised `z` (`x0_hat`), run frozen `rnp_cryoem_relpose_realmap_v1` on `TXX_work_half1.map.gz`.
  - If `status == "DELIVERED_UNIQUE_POSE"`: apply exact `T(x) = c_P + (x - c_R) @ Q^T + d` (`Q = R_P^T R_R`, `d = R_P^T (t_R - t_P)`) **ONCE** to the RNA atom subset of post-Euler `u` (protein atoms bit-for-bit untouched!), then continue unmodified denoising from step `126..199` -> `LocalRel v3`!
  - If `abstained == True` OR `ambiguity_detected == True` (`DELIVERED_NEAR_TIED_MULTI_POSE`): **exact zero-jump bypass** (verified bit-exact identical to `A1`!).
- **Exact `A2` Strictly Zero-Map Random-Rigid Control (`i* = 125`)**:
  - Strictly ZERO access to working map OR to `A4`'s realized displacements/rotations/abstention!
  - Uses a **pre-frozen independent rigid perturbation distribution** (uniform proper `SO(3)` rotation + uniform shell translation magnitude `r ∈ [3.0, 15.0] Å`, capped at `32` independent draws to satisfy coarse `clash_frac <= 0.05`, falling back to zero-jump if exhausted; independent local RNG stream; realized accepted distribution logged!), injected via the **exact same `T(u)` mechanics at `i* = 125`** with **identical suffix noise stream** as `A4`! (Explicitly documented as matched budget, matched injection mechanics, and common suffix RNG — NEVER claiming identical realized perturbation magnitudes to `A4`!).
- **5-Arm Matrix**:
  1. **`A1` (Unguided)**: `Raw protenix-v2.pt` -> `LocalRel v3` (zero map).
  2. **`A2` (Zero-Map Random-Rigid @ `i*=125`)**: Independent pre-frozen rigid jump on `u` @ `i*=125` -> free suffix -> `LocalRel v3` (zero map).
  3. **`A3` (Final-State Relative `SE(3)` on Real `half_map_1`)**: From `A1` exact slot `s` `RAW` endpoint -> `rnp_cryoem_relpose_realmap_v1` on real `half_map_1` -> if `DELIVERED_UNIQUE_POSE`, apply `T(x)` to RNA -> `LocalRel v3`; if abstained or ambiguous, fallback to exact `A1` slot `s` (tabulated separately!).
  4. **`A3_mismap` (Mismatched Real `half_map_1` Control)**: Identical to `A3`, fed a pre-locked **cross-family, different-EMDB, similar-size derangement** of another target's real `half_map_1` -> `LocalRel v3`; PLUS **`A3_mismap_forced`** diagnostic (applying top wrong-map candidate without abstention fallback so specificity is still measurable even if `A3_mismap` achieves `100%` abstention!).
  5. **`A4` (Single-Step Mid-Diffusion `SE(3)`-Jump @ `i*=125` on Real `half_map_1`)**: Reuse `A1` trunk -> single `T(u)` jump @ `i*=125` -> free suffix -> `LocalRel v3`.
- **Frozen Post-Generation Evaluation Registration (for Held-Out `half_map_2` `RSCC_free`)**:
  - NEVER reuse step-`125` `(R_P, t_P)` across random diffusion augmentations!
  - After ALL 5 arms' final `t = 0` (`LocalRel v3`) structures are frozen (and strictly isolated from generation & slot selection!), execute ONE identical pre-locked working-`half_map_1`-only rigid registration on each arm's frozen final structure (using each target's own real `half_map_1`; ZERO `half_map_2` read!) to commit `(R_P_eval, t_P_eval)` and evaluation mask/sigma/amplitude rules BEFORE unsealing `half_map_2`!

---

## 5. Statistical Contract, Terminology & Disclosure Boundaries

1. **Sole Primary Confirmatory Endpoint & Contrast**:
   - **Endpoint Name**: **`Y_prim_fixed_slot`** — per-family binary pass/fail defined by evaluating `u` and `v` separately at the **exact fixed `A1` `RAW` confidence top-1 slot `s*`** (`s*` determined strictly from `A1` `RAW` finite confidence scores, tie-broken by lowest `sample_idx`; non-finite/empty/tech failure = `FAIL`, NEVER switching slots!), then combining `(J_u, J_v)` via **three-valued conjunction** (`PASS ∧ PASS -> 1`, any `FAIL -> 0`, else `INDETERMINATE`). Explicitly disclosed as a fixed-slot modification of Card #6's cross-slot feasible selection!
   - **Sole Primary Confirmatory Contrast**: **`A3 vs A1`** on `Y_prim_fixed_slot` across independent unified-graph families (`G = N`, 1 vote per family), tested by **exact two-sided binomial sign test** (`alpha = 0.05`) PLUS **mandatory favorable direction (`w > l`)**. Zero Wilcoxon cherry-picking; if `G < 6` or nonzero pairs `m < 6`, descriptive-only (`N = 0` = empty estimand).
2. **Pre-Locked Exploratory / Specificity / Diagnostic Layers (Never Multiplicity-Mixed with Primary!)**:
   - **Specificity Guard (`A3` vs `A3_mismap` & `A3_mismap_forced` & `A2`)**: Separately reported (total gain vs mismatched-map gain vs random gain). Because derangement shares maps across rows, NO naive independent sign-test p-value is computed across `A3_mismap` rows; specificity requires BOTH high wrong-map abstention separation AND favorable alignment across `A3 vs A1`, `A3 vs A3_mismap`, `A3 vs A3_mismap_forced`, and `A3 vs A2` (never cherry-picking!).
   - **Exploratory Mid-Diffusion Escalation Gate (`A4 vs A3`, `A4 vs A2`)**: Strictly exploratory/mechanistic (paired binary + continuous `PR-DockQ` / `L-RMSD` / `I-RMSD` on delivered sets without zero-imputation!). Even exploratory adverse direction blocks any future escalation to `PF/VJP/SDEdit`.
   - **Separate Descriptive Estimands**: Cross-slot delivery-reselected top-1 per arm, 5-slot mean `mean_s`, working-map density-reranked top-1, and single-set `u`/`v` separately.
   - **Exact Feasibility & Missingness Reporting**: `J` strictly three-valued (`{PASS, FAIL, INDETERMINATE}`); 5 classes = pairwise transitions; known complete non-delivery (`FAIL`) counts as binary `0` in `Y_prim_fixed_slot`; missing/unmeasured (`INDETERMINATE`) NEVER zero-imputed in continuous metrics. Always report full 9-cell tables, admissible worst/best bounds, nonzero-sign denominators `m`, abstention/ambiguity/fallback rates, and fallback delivery outcomes.
3. **Held-Out `half_map_2` `RSCC_free` & Counterfactual Rigid-vs-Induced-Fit Diagnostics**:
   - `half_map_2` `RSCC_free` (global + local RNA-mask `RSCC_free_RNA`, frozen `half_map_1` eval pose, zero refitting/selection on `half_map_2`, explicit undefined-denominator handling) is strictly a complementary physical diagnostic; per-target reference-vs-map provenance (`known_same_EMDB` / `unknown`) is explicitly disclosed, and `DockQ` + `RSCC_free` are NEVER counted as two independent validations.
   - Counterfactual `R = A4_rigid_counterfactual` (rigidly superposing `A1` final monomers onto `A4` final cores) is reported strictly as the **descriptive algebraic identity** `C - B = (C - R) + (R - B)` on the **common valid delivered set** on the exact same metric scale (NEVER claiming "exact causal fraction", NEVER dividing by `C - B`!).

---

## 6. Frozen Zero-GPU Verification Provenance (`0444/0555`, 2× Cold-Start Bit-Exact)

| Artifact | Size (B) | SHA-256 | Verification Status |
| :--- | ---: | :--- | :--- |
| `rnp_cryoem_relpose_v2.py` | `38,514` | `2dec243372c644300608808b7f41f9422330e509d5f6261a243e1a4732556bb2` | Frozen `0444`, 2× cold bit-exact |
| `test_card7_gate0b_synthetic_v2.py` | `29,257` | `efaf73d1685d80c24c84dbdf9d6c470f8343a3ba3379a77507a86a6f7c9288e2` | Frozen `0444`, zero `assert` bypass, `--out_dir` |
| `gate0b_synth_v2_out/card7_gate0b_zero_data_synthetic_v2.json` | `1,417` | `616907a36fc6357f611258e6de7bc0515a1a6492f4be1e99ae94f8196e0ccb3c` | **9/9 PASS** (`434.1s / 432.5s`, 2× bit-exact) |
| `rnp_cryoem_relpose_realmap_v1.py` | `22,945` | `8c882ba0ab00b59f652d1003cc0b1af17b4b81ac052e6afa83e557698a00e2f5` | Frozen `0444`, pure-Python MRC2014 + minimal gzip |
| `test_card7_mrc_adapter_synth_v1.py` | `19,448` | `4b37c2e39a2e90e4405cf8795b5569db6ece04f4e7a7b352240ed15779c87e2f` | Frozen `0444`, 12/12 perms×endian + 7 rejections + dual-bundle |
| `mrc_adapter_synth_v1_out/card7_mrc_adapter_synth_v1.json` | `395` | `84853a735970f91be8b79b4febe286f36930dc2b1ff5add15a1641f634c8b542` | **5/5 PASS** (`4.38s / 4.39s`, 2× bit-exact) |
| `gate0a_census_v1_out/card7_gate0a_strict_summary_v2.json` | `90,492` | `790dd0882490e9c45097ade352b0854202ed995ca857a132d120d58a53c0b76e` | Frozen `0444`, candidate feasibility pre-screen ONLY |
