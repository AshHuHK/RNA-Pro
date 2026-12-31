# Phase 6 Card #7 — Pre-Lock Draft `v1.0`: RNP Real Independent Half-Map Cryo-EM Relative `SE(3)` Pose + `LocalRel v3` (`<= 1024` Tokens)

- **Document Status**: Pre-Lock Draft `v1.0` for bilateral engineering/physics audit (**Codex #1**) and statistical/cohort/evidence-boundary audit (**Codex #2**).
- **Strict Isolation**: ZERO real EMDB maps downloaded, ZERO real PDB coordinates touched, ZERO GPU inference run on Card #7. Meanwhile, Phase 5 Card #6 (`Gate 3B v4`, `<= 2000` tok) continues running cleanly in the background on H800 (`T07/12`, zero references touched) and will be audited/closed separately upon completion.
- **Permanent Hard Size Cap (User Directive)**: **`total_ba1_tokens <= 1024`** counting ALL BA1 polymer chains, all copies, and all non-polymer/split tokens (NEVER filter by RNA alone and NEVER crop protein).

---

## 1. Completed Zero-GPU Gate 0 Evidence (Frozen `0444/0555`)

### 1.1 Gate 0A — Real EMDB Independent Half-Map Feasibility Census (`PASS`, `G >> 6`)
- **Frozen scripts & receipts**:
  - `census_card7_gate0a_rnp_cryoem_v1.py` (`20440 B`, SHA-256 `33eca607018e845f028df711b0d2af52e496fb049acef7ac312763ddaf972840`)
  - `summarize_card7_gate0a_strict_v2.py` (`8045 B`, SHA-256 `1035b43b3e0a92a8e02705f99273f57daac0acf331cc679ae838d96f4d65c3c9`)
  - `gate0a_census_v1_out/card7_gate0a_strict_summary_v2.json` (`90492 B`, SHA-256 `790dd0882490e9c45097ade352b0854202ed995ca857a132d120d58a53c0b76e`)
- **Exact Exclusion & Family-Deduplication Audit**:
  - Non-viral (verified via local `nodes.dmp`), DNA-free, Cryo-EM (`ELECTRON MICROSCOPY`), strict `total_est_tokens <= 1024` (BA1 polymer lengths + non-polymer heavy-atom estimate), verified official EMDB `half_map_1.map.gz` + `half_map_2.map.gz` (`n_half_maps == 2`).
  - Exact 80-ID historical exclusion union verified (`exposed56 = 56` ∪ `card5_12 = 12` ∪ `card6_12 = 12` = `80`; `17` overlaps excluded from `175` half-map rows).
  - Connected-component protein family graph (`RCSB 30% sequence cluster ∪ Pfam ∪ UniProt`, `175/175` coverage).
- **Verified Counts Across Strata (`Gate 0A Hard Threshold: G >= 6`)**:
  - `ALL_UNEXPOSED80_le1024_RNA_ge15` (`post-2021-09-30`): **`N = 153`, `G = 35`** (`tok = [230, 858, 1024]`) — **PASS (`5.8×` threshold)**
  - `ONE_P_ONE_R_UNEXPOSED80_le1024_RNA_ge15` (`post-2021-09-30`): **`N = 75`, `G = 22`** (`tok = [230, 839, 1019]`) — **PASS (`3.7×` threshold)**
  - `POST_2025_07_01_ALL_UNEXPOSED80_le1024_RNA_ge15` (**Strictly Post-Protenix-v2 `2025-06-30` Cutoff!**): **`N = 97`, `G = 19`** (`tok = [392, 839, 1024]`) — **PASS (`3.2×` threshold)**
  - `POST_2025_07_01_ONE_P_ONE_R_UNEXPOSED80_le1024_RNA_ge15` (**Pure `1P+1R`, Strictly Post-Protenix-v2 Cutoff, Zero Fab Chaperones!**): **`N = 54`, `G = 11`** (`tok = [392, 547, 1019]`, `18` `<= 3.0 Å`, `36` `3.0–4.0 Å`) — **PASS (`1.8×` threshold)**

### 1.2 Gate 0B — Zero-Data CPU Synthetic Counterexample Suite (`8/8 = 100% PASS`)
- **Frozen scripts & receipts**:
  - `rnp_cryoem_relpose_v1.py` (`25036 B`, SHA-256 `96e773f90bbf41568056cff2de3cbe3318328b36e1a4e5bb5f5bf3c41b0a84e8`)
  - `test_card7_gate0b_synthetic_v1.py` (`19357 B`, SHA-256 `08598ebd1ec98f822895faa0ff8ea223d313e5dfb61e0275bc118ba4b9f0cf48`)
  - `gate0b_synth_v1_out/card7_gate0b_zero_data_synthetic_v1.json` (`834 B`, SHA-256 `cd3914ea4df1def8f45597856aaf71f5636d348c91cb7e59c94684efef689936`, `wall = 263.5 s`)
- **Solver Architecture (`rnp_cryoem_relpose_v1.py`, Pure FP64, Working Half-Map ONLY)**:
  1. **Exhaustive Global 6-DOF Registration**: Intrinsic PCA frame + Klein-V4-closed SO(3) grid × zero-padded linear 3D FFT (`scipy.fft.rfftn` + `next_fast_len`, zero wraparound, zero COM-seed blind spot!) + continuous `so(3)` Rodrigues Powell refinement.
  2. **Stage 1 (Protein-First Registration + Local PSF Width Fit + Local Support-Mask Guard)**: Fit `(R_P, t_P)` on working half-map `W`, fit working-map blur width `sigma_fit ∈ [1.2, 4.0] Å` strictly inside the protein neighborhood (`rho_P_init >= 0.02 max`), compute exact NNLS linear subtraction `W_res = W - (a_P ρ_P + b)`, and enforce local support-mask correlation `prot_cc_local` (`rho_P >= 0.15 max`) to eliminate empty-box correlation inflation (`WRONG` map `loc15 = 0.54` vs `60%-noise TRUE` map `loc15 = 0.977`).
  3. **Stage 2 (Residual-Map Relative `SE(3)` Search for RNA)**: Exhaustive FFT search of RNA strictly on `W_res` masked outside protein core (`d >= clash_dist`).
  4. **Stage 3 (Joint Density Verification + Null-Z Abstention + Symmetry Equivalence Class)**: Joint active-set NNLS `(a_P >= 0, a_R >= 0, b)` on working map `W`, same-map intrinsic-frame null Z-score (`24` random poses), local RNA support-mask CC (`rna_cc_local`), and multi-mode relative-gap symmetry equivalence class detection (`DELIVERED_UNIQUE_POSE` / `DELIVERED_SYMMETRY_EQUIVALENCE_SET` / `ABSTAIN_*`).
- **Non-Inverse-Crime Synthetic Verification Results (`2-shell heterogeneous PSF + independent colored 3D noise`)**:
  1. Held-out `half2` bit-exact invariance: **`True`**; Bead permutation invariance: **`True`**; Input-frame `SE(3)` exact equivariance: **`True`** (`true dt = 0.338 Å, da = 1.22°`).
  2. Asymmetric `1P+1R`: **`20/20`** within `<= 1.5 Å & <= 15°` (Equal-budget Random Rigid = **`0/20`**).
  3. **`99:1:1` Strong-Protein Density Drowning** (naive wrong-RNA global `RSCC = 0.9864 > 0.94`!): Solver recovered **`20/20`**!
  4. Exact `C2` Symmetry: **`DELIVERED_SYMMETRY_EQUIVALENCE_SET`**, `eq_size = 2`, covers `[0°, 180°] = [True, True]`.
  5. Near-Symmetric RNA (`CC_180 = 0.988`): **`DELIVERED_SYMMETRY_EQUIVALENCE_SET`**, `eq_size = 4`.
  6. Empty RNA Signal (protein-only map, 10 instances): **`10/10` abstained**.
  7. Wrong / Mismatched Map (10 instances): **`10/10` abstained**.
  8. Mis-Registration Guard: **cleanly abstained** (`prot_r2 = 0.9952`).

---

## 2. Proposed Cohort & Gate 1 Screening Contract (`Track-1 Strictly Post-Protenix-v2 Cutoff`)

### 2.1 Primary Cohort Eligibility (Zero Reference Coordinates Touched!)
- **Temporal Track**: **Strictly Post-`2025-07-01`** (`release_date >= 2025-07-01`, strictly after Protenix-v2's `2025-06-30` PDB cutoff -> genuine **Track-1 post-cutoff** cohort; note contemporary ColabFold protein MSA DB cutoff remains explicitly disclosed as `UNKNOWN`).
- **Stoichiometry**: Pure **`1P + 1R` in BA1** (`ba1_prot_chains == 1`, `ba1_rna_chains == 1`, `RNA_len >= 15 nt`, DNA-free, non-viral, zero Fab/antibody chaperones, zero homomer/copy-exchange ambiguity).
- **Hard Size Cap**: Exact Protenix tokenized BA1 count **`total_tokens <= 1024`** (including all standard residues, modified residues/split atoms, and non-polymer ligands/ions if present, or strictly verified canonical BA1 tokenization `<= 1024` matching Protenix featurizer!).
- **Exposure & Family Disjointness**:
  - Exclude all `80` historical exposed PDB IDs (`56 ∪ 12 ∪ 12`).
  - **Question for Codex #2**: In `POST_2025_07_01_ONE_P_ONE_R` (`G = 11` families), two families (`F01 RNase P` and `F10 Trm10`) share protein-family lineage with Card #5 (`c5_12`), leaving **`G = 9` strictly novel-family post-`2025-07-01` `1P+1R` families** (and `G = 11` if we allow PDB-disjoint post-`2025-07-01` families with explicit exposed-family stratification, or `G = 10–12` if we also check `POST_2025_07_01` `1P+1R` after Gate 1 map-quality screening!). Should we lock **strictly family-disjoint from all 80 historical IDs** as the primary Track-1 pool (target `G = 8..9`, or fall back cleanly to pre-locked priority order if a map fails EMDB metadata QC)?
- **EMDB Map & Half-Map Integrity Screening (Gate 1, Strictly Public EMDB Metadata + `half_map_1` Header/Stats ONLY, Zero `half_map_2` & Zero PDB Coordinates!)**:
  1. Official EMDB archive provides BOTH `emd_XXXXX_half_map_1.map.gz` and `emd_XXXXX_half_map_2.map.gz` (strictly NO single-map checkerboard splitting!).
  2. **Map-vs-BA1 Stoichiometry / Focused-Map Guard**: Verify from EMDB XML/API metadata that the deposited map corresponds to the BA1 complex (reject parent ribosome/spliceosome/mega-complex maps where EMDB reported assembly MW > `2.0×` BA1 MW, OR explicitly log and exclude sub-focus crops before locking the cohort!).
  3. **Half-Map Independence Metadata & Non-Identicality Audit** (performed strictly by a root-only Gate 1 validator that checks `SHA256(half1) != SHA256(half2)` and EMDB header `is_unmasked / half_map_details` without ever exposing `half2` bytes or voxel statistics to any downstream solver/operator!).
  4. **Resolution Cap**: Reported EMDB FSC-0.143 resolution `<= 4.5 Å` (all 54 post-`2025-07-01` `1P+1R` entries are `2.40–3.60 Å`!).
  5. **Deterministic 1-Per-Family Selection (`G = N`)**: Exactly **1 entry per connected family component** (`RCSB 30% seq ∪ Pfam ∪ UniProt ∪ mmseqs2 30%`), selecting the deterministic pre-locked representative per family (e.g., best reported EMDB resolution, tie-broken by latest release date, then PDB ID — ZERO coordinate inspection!).

---

## 3. OS-Enforced Half-Map & Reference Isolation Architecture

To make `half_map_2` leakage and reference leakage **OS-kernel impossible** (matching Card #6's proven `nobody` vs `root 0500` security boundary):
1. **Blind Delivery Directory (`nobody`-readable, `0555/0444`)**:
   - Opaque target IDs (`T01..TK`), sanitized FASTA/JSON sequences & MSAs (zero PDB/EMDB IDs, zero release dates).
   - **`TXX_work_half1.map.gz`**: ONLY `half_map_1` (MRC header label text scrubbed of PDB/EMDB identifiers while preserving exact voxel grid `(nx, ny, nz)`, `voxel_size`, `origin`/`nstart`, `mapc/mapr/maps`, and exact float32 voxel array!).
2. **Sealed Root-Only Vault (`0500 0:0`, NEVER readable by `nobody` inference/solver/auditor)**:
   - `TXX -> (PDB_ID, EMDB_ID)` mapping key.
   - Reference `.cif.gz` (BA1 ground-truth structure).
   - **`TXX_heldout_half2.map.gz`** (held-out independent half-map, NEVER touched until single-shot Gate 3C locked evaluation!).
3. **Deterministic Working-Half-Map-Only Real-EMDB Adapter (`rnp_cryoem_relpose_realmap_v1.py`, Zero-Reference, Verified Before Gate 2)**:
   - Converts real `TXX_work_half1.map.gz` strictly from working-map voxels alone (auto-crops to positive-signal envelope of `half_map_1` + generous `15 Å` margin, downsamples to isotropic `3.0 Å` grid for global FFT stage + `1.5–2.0 Å` local box for continuous Powell refinement; exact MRC axis permutation `mapc/mapr/maps` + `origin/nstart` -> world Å coordinates, verified by unit tests against synthetic MRC files with non-trivial `mapc/mapr/maps` and non-zero `origin`/`nstart`!).
   - Atomic-number-weighted (`C=6, N=7, O=8, P=15, S=16`) residue/nucleotide centroid or all-heavy-atom splatting (pre-locked BEFORE touching real data; must pass synthetic MRC real-grid unit tests + 2× cold determinism + exact `SE(3)` equivariance!).
   - **Real-Map Abstention Calibration Rule**: Any calibration of real-EMDB working-map hyperparameters (`coarse_voxel_A`, `sigma_bounds`, `min_prot_cc_local`, `min_rna_cc_local`, `min_joint_r2_gain`, `min_null_zscore`) is permitted ONLY on **explicitly declared historical exposed `exposed56` Cryo-EM entries** (strictly disjoint from Card #7!) and frozen BEFORE Gate 2 blind delivery — ZERO tuning on Card #7 test targets!

---

## 4. Equal-Budget 4-Arm + Mismatched-Map Control Experimental Design

- **Shared Base Model & Budget**: Unmodified `Raw protenix-v2.pt` (`8f931f97...`), deterministic FP32, `C10 / S=5 / 200` diffusion steps, dual-set `u/v` or single deterministic `S=5` seed set (question below!), **identical shared `LocalRel v3` (`26fdef6b`)** terminal physical safety valve on EVERY arm (ZERO `Hpolish`, ZERO `PF-24`, ZERO `VJP`, ZERO `SDEdit`!).

| Arm | Description | Map Access | GPU Cost Beyond `A1` | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`A1` (Unguided)** | Unmodified `Raw protenix-v2.pt` -> `LocalRel v3` | **None** | Baseline (`1×`) | Zero-map baseline |
| **`A2` (Random Rigid Null)** | Matched to `A4` step `i*` (exact same jump step `i*`, clash-free random rigid RNA pose of matched displacement/rotation distribution, same suffix noise!) -> free denoising -> `LocalRel v3` | **None** | `1×` (reuses `A1` pairformer trunk!) | Controls for mid-diffusion perturbation / search / noise budget |
| **`A3` (Final-State RelPose)** | Start from `A1`'s exact slot `s` `RAW` endpoint -> `rnp_cryoem_relpose` on **real `half_map_1`** -> apply `(R_rel, t_rel)` to RNA (preserving internal RNA fold; if abstained, exact fallback to `A1` slot `s`) -> `LocalRel v3` | **Real `half_map_1` ONLY** | **`0` GPU** (pure CPU solver + `LocalRel v3`!) | Tests pure final-state relative `SE(3)` Cryo-EM pose recovery vs `A1` |
| **`A3_mismap` (Mismatched Real Map Control)** | Identical to `A3`, except fed a pre-locked **cyclic-permuted other target's real `half_map_1`** (`T_{(k+1) mod K}_work_half1`) -> `LocalRel v3` | **Wrong Real `half_map_1`** | **`0` GPU** | Specificity control: proves real-map gain ≠ generic selection/compactness artifact, AND validates real-world abstention! |
| **`A4` (Single-Step Mid-Diffusion `SE(3)`-Jump)** | Reuse `A1`'s exact pairformer trunk -> run standard denoising to single pre-locked step `i*` (default `i* = 125`, `t̂ ≈ 24.77`, frozen prior to Gate 2) -> extract denoised `x0_hat` -> run exact same `rnp_cryoem_relpose` on **real `half_map_1`** -> apply `(R_rel, t_rel)` to RNA `x0_hat` (preserving internal RNA fold; if abstained, zero jump) -> continue unmodified Protenix-v2 denoising from `i*` to `t = 0` -> `LocalRel v3` | **Real `half_map_1` ONLY** | `~0.35×` (reuses `A1` trunk, runs diffusion suffix only!) | Tests whether mid-diffusion `SE(3)`-Jump (allowing late-stage induced-fit co-adaptation) beats post-hoc `A3`! |

- **HARD ESCALATION GATE**: **NEVER** escalate to `PF-24`, multi-step `VJP`, or `SDEdit` unless **`A4` demonstrably beats `A3`** on primary structural accuracy (`Y_prim` `PR-DockQ`) AND held-out `half_map_2` `RSCC_free`!

---

## 5. Pre-Locked Endpoints, Selection Accounting & Statistical Plan

1. **Primary Endpoint (`Y_prim`)**: Exact delivery-inclusive `PR-DockQ` contract inherited verbatim from Card #6 (`J` 5-state feasibility + `LocalRel v3` 7-state disposition; non-delivered slots scored `0.0`; raw `Y_raw` and slot-matched `mean_s` / `best_s` reported alongside, never substituted).
2. **Pre-Locked Top-1 Selection Accounting (Preventing Hidden Selection Inflation)**:
   - Every arm produces `S = 5` samples (`s = 0..4`) matched 1-to-1 by diffusion seed.
   - **Slot-Matched Primary Rule (Proposed for Codex #1 / #2 review)**:
     - **Option S-A (Pure Pose-Improvement, Zero Extra Selection)**: Select the top-1 slot strictly by `A1`'s unguided Protenix ranking score (`ranking_score`), OR average across all `S = 5` slots (`mean_s Y_prim`) so that `A3` and `A4` receive **ZERO extra cross-sample selection opportunity** compared to `A1`!
     - **Option S-B (Working-Map Density Ranking + Explicit Decomposition)**: Rank `A3` / `A4` candidates by working `half_map_1` `joint_r2` (and rank `A3_mismap` by mismatched `half_map_1` `joint_r2` with identical selection budget!), while ALSO reporting pure slot-matched `mean_s Y_prim` and `A1-top1-slot Y_prim` to cleanly decompose *pose gain* vs *map-reranking gain*!
3. **Fixed-Sequence Closed Testing (Zero Multiplicity Inflation, Family-Unit `G = N`)**:
   - **Step 1 (Primary Confirmatory Test `H1`)**: `A3 vs A1` on `Y_prim` (exact two-sided sign test + family-level Wilcoxon signed-rank, `alpha = 0.05`, with mandatory specificity companion checks `A3 vs A3_mismap` and `A3 vs A2`).
   - **Step 2 (Gated Escalation Test `H2`, Confirmatory ONLY if `H1` rejects at `alpha = 0.05`; otherwise descriptive)**: `A4 vs A3` on `Y_prim` (exact two-sided sign test + Wilcoxon), testing whether mid-diffusion `SE(3)`-Jump outperforms post-hoc final-state relative `SE(3)` search!
   - *(Alternative for Codex #2 critique)*: Should `H1` instead test `A4 vs A1` (or `A3 vs A1` first)? Note that testing `A3 vs A1` first directly tests whether our zero-GPU relative `SE(3)` physics solver works on real EMDB half-maps, and `H2 (A4 vs A3)` directly answers the TFG escalation question!
4. **Independent Held-Out Density & Mechanism Diagnostics (Secondary / Mechanistic, NEVER Double-Counted as Independent Replications of `DockQ`)**:
   - **Held-out `half_map_2` `RSCC_free`**: Computed strictly at the frozen working-`half_map_1` rigid registration `(R_P, t_P)` (ZERO re-fitting on `half_map_2`!), both global and local RNA-mask `RSCC_free_RNA` (preventing protein drowning on evaluation too!).
   - **Same-EMDB Disclosure**: Explicitly state that reference PDB coordinates were refined against the full map derived from `half_map_1 + half_map_2`, so `DockQ` and `RSCC_free` are non-independent complementary views.
   - **Counterfactual Rigid-vs-Induced-Fit Decomposition (Codex #1 §290.3)**: Superpose `A1` final monomers rigidly onto `A4` final cores (`A4_rigid_counterfactual`) to quantify exact fraction of `A4 − A3` gain due to rigid-body pose vs internal conformational co-adaptation (`Delta_DockQ_induced_fit = DockQ(A4) − DockQ(A4_rigid_counterfactual)`).
   - **Abstention & Symmetry Ledger**: Report exact abstention rate on real matched `half_map_1` (`A3`/`A4`) vs real mismatched `half_map_1` (`A3_mismap`), plus symmetry equivalence-class counts.

---

## 6. Specific Questions Requested from Codex #1 & Codex #2 Before Freezing Pre-Lock `v1.0`

1. **[Codex #1 — Physics / Engineering / Real-EMDB Adapter]**:
   - Audit `rnp_cryoem_relpose_v1.py` (`96e773f9`) & `test_card7_gate0b_synthetic_v1.py` (`08598ebd`) + `8/8` synthetic receipt (`cd3914ea`): any remaining edge cases before building `rnp_cryoem_relpose_realmap_v1.py` (MRC axis order `mapc/mapr/maps`, `origin/nstart`, real `half_map_1` auto-crop/downsampling, atomic-number weighting, and exact `A4` `x0_hat` jump injection mechanics inside Protenix-v2's 200-step EDM loop)?
   - For `A4` single-step `SE(3)`-Jump at `i* = 125` (`t̂ ≈ 24.77`): confirm exact formula for injecting `(R_rel, t_rel)` onto `x0_hat` RNA atoms without corrupting protein frame, noise schedule, or step-`i*` variance (e.g., shifting `x_noisy` vs shifting `x0_hat` before the Euler/Heun step, and ensuring `A2` random-rigid null applies the EXACT same perturbation mechanics with a random clash-free `(R_rand, t_rand)` of matched norm!).
   - Should real-map abstention/blur parameters (`min_prot_cc_local`, `min_rna_cc_local`, `sigma_bounds`, `coarse_voxel_A`) be calibrated strictly on `<= 3` historical `exposed56` Cryo-EM entries (zero overlap with Card #7) before Gate 2, or fixed purely from physics?
2. **[Codex #2 — Statistics / Cohort / Evidence Boundaries]**:
   - **Family-Disjoint vs PDB-Disjoint Post-`2025-07-01` Pool**: Among the `G = 11` post-`2025-07-01` `1P+1R` `<= 1024` families (`N = 54`), should we strictly enforce **family-level exclusion against all 80 historical exposed PDBs** (yielding `G ≈ 8–9` brand-new post-cutoff families, assuming maps pass EMDB metadata QC), or keep `G = 11` PDB-disjoint with exposed-family sensitivity reporting? And what fallback rule if EMDB metadata QC drops `G` below `8` (e.g., allow `2022–2025-06` Track-2 `1P+1R` families as a separate Track-2 stratum, NEVER pooled into Track-1 confirmatory p-value!)?
   - **Top-1 Selection Contract**: Prefer **Option S-A** (pure slot-matched / `mean_s Y_prim` or `A1`-ranking top-1 -> zero extra selection opportunity) or **Option S-B** (working-`half1` density-ranked top-1 with mandatory `A3_mismap` matched-selection control + slot-matched decomposition)?
   - **Fixed-Sequence Primary Hypotheses**: Confirm `H1: A3 vs A1` -> gated `H2: A4 vs A3` (at `alpha = 0.05` two-sided sign test / Wilcoxon, with mandatory `A3 vs A3_mismap` & `A3 vs A2` specificity gates), plus whether single `S = 5` deterministic seed set suffices (vs dual-set `u/v`).
