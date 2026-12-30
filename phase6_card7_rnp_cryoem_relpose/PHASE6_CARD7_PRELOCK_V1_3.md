# Phase 6 Card #7 — Pre-Lock Revision `v1.3`: RNP Real Independent Half-Map Cryo-EM Relative `SE(3)` Pose + `LocalRel v3` (`<= 1024` Tokens)

- **Document Status**: Pre-Lock Revision `v1.3` — surgical final errata over `v1.2` (`4c82d2e7`, already **Codex #2 §166 `CONVERGED`**) closing 100% of **Codex #1 (§296)** remaining items (while keeping `rnp_cryoem_relpose_v3.py` `7baa105c` unchanged and upgrading the offline synthetic MRC adapter to `rnp_cryoem_relpose_realmap_v3.py`).
- **Three-Stage Sign-Off Separation**:
  1. **Stage I — Protocol Pre-Lock Freeze (`v1.3`)**: Statistical estimands, cohort/graph rules, fixed-slot `J/Y` operational contract, missingness/completion adjudication, specificity boundaries, and arm mechanics.
  2. **Stage II — Offline Zero-Data Synthetic Implementation Acceptance**: Frozen `rnp_cryoem_relpose_v3.py` (`7baa105c`, already accepted by Codex #1 §296.2!), frozen `rnp_cryoem_relpose_realmap_v3.py`, and future offline synthetic full-chain `A1..A4` runner + OS-isolation synthetic dual-bundle tests (NO real data touched!).
  3. **Stage III — Separate Future Live Execution Authorization**: Live Gate 1 metadata/tokenization query, Gate 2 blind delivery, Gate 3A/3B GPU inference, and single-shot Gate 3C unseal each require separate explicit sign-off after Stage I & Stage II pass!
- **Strict Isolation**: ZERO real EMDB maps downloaded, ZERO real PDB coordinates touched, ZERO `exposed56` calibration contact (eliminating ONLY that newly proposed development contact; does NOT claim exhaustion of all prior historical or kinship contacts!), ZERO GPU inference run on Card #7. Phase 5 Card #6 (`Gate 3B v4`, `<= 2000` tok) continues running independently in the background on H800 (`T07/12`, zero references touched).
- **Permanent Hard Size Cap**: Exact Protenix actual tokenized BA1 assembly **`total_tokens <= 1024`** (all polymer chains, copies, split modified residues, and non-polymer heavy-atom tokens included; ZERO dropping of unsupported non-polymers/modifications; verified against frozen `LocalRel v3` `26fdef6b` canonical topology support!).

---

## Summary of Surgical Errata (`v1.2 4c82d2e7` -> `v1.3`) Closing Codex #1 (§296)

1. **Unified `J_set` / `Y_set` Operational Definition & Fallback Bounds (`§296.1.1–2`)**:
   - Explicitly defines fixed-slot `J_set ∈ {PASS, FAIL, INDETERMINATE}` using frozen **`LocalRel v3` (`26fdef6b`)** geometry feasibility criteria: `PASS` iff fixed slot `s*` executed completely AND passed all frozen geometry feasibility checks; `FAIL` iff executed completely AND proven geometrically infeasible; `INDETERMINATE` iff `s*` is undefined, technical failure occurred, or geometry checks are incomplete.
   - Aligns Section 4 verbatim with Section 0/1: `Y_set = 1` iff `J_set == PASS` AND complete unrounded `PR-DockQ >= 0.23`; `Y_set = 0` iff `J_set == FAIL` OR (`J_set == PASS` AND complete unrounded `PR-DockQ < 0.23`); `Y_set = ?` iff `J_set == INDETERMINATE` OR (`J_set == PASS` with missing/unmeasured `PR-DockQ`). **Explicitly forbids assigning any primary score (`0` or `1`) when `J_set == INDETERMINATE`** (even if a diagnostic `DockQ` exists!).
   - **`A3` Abstention / Near-Tied Multi-Pose Fallback**: Inherits `A1` exact slot `s*`'s actual `(J_set, Y_set)` (NEVER decides `J` from solver status and NEVER re-selects another slot!).
   - **Conservative Missingness Bounds**: Primary table evaluates every unknown (`?`) side **independently** over `{0, 1}` when enumerating compatible completions; linked completion for proven byte-identical fallback pairs is strictly a pre-specified sensitivity analysis!
2. **`A4` Exploratory Escalation Condition (`§296.1.3`)**: Clarifies that positive exploratory `A4 vs A3` (on delivered `PR-DockQ` and held-out `half_map_2` `RSCC_free`, zero adverse `Y_prim_fixed_slot` regression, ties/`?` not counted positive) is a **necessary** condition ONLY (never automatically authorizes escalation!), and separately tabulates `A4 vs A2` with valid paired denominators.
3. **Exact `relpose_v3` Precision Wording (`§296.2`, code `7baa105c` UNCHANGED)**:
   - Exact division-free heuristic null margin `max(0.004, null_mean + 4*null_std, 2*null_max)`: reduces to `0.004` when all null gains are `0`, and to `max(0.004, 2*null_mean)` for constant nonzero zero-variance null (non-finite null aborts).
   - Chunked exclusion mask is strictly **chunk-bounded** (`16384 × 32 × 3` FP64 diff block = `12 MiB` per array; `~17.3 MiB` observed Python peak on `27^3`); Powell calls validate finiteness strictly (never claiming universal optimizer convergence); random baseline distinguishes tested denominator (`20`) vs hit count (`0/20`, `160`-draw discrete uniform baseline, not FFT-compute-matched).
4. **Upgraded `rnp_cryoem_relpose_realmap_v3.py` (`§296.3`)**:
   - Explicitly documents single default dual-grid path as **coarse `3.0 Å` independent diagnostic + fine `2.0 Å` independent final verification** (no candidate handoff).
   - Implements true **conservative border-touch full-volume retention** (`touches_border == True -> bypass crop & return full volume`, verified on §296.3.3 border-touching strong block `[0:16,17:33,17:33]` + distant `4%` weak block `[78:88,20:30,20:30]` retaining exact sum `4136.0`!).
   - Verifies sub-voxel phase sweeps on **BOTH** `3.0 Å` coarse AND `2.0 Å` fine grids (`sigma = 2.0 Å` Gaussian, integral ratio within `[0.90, 1.10]` & COM err `<= 0.15 Å` on BOTH grids) AND tests a genuine box-shrinking asymmetric padded box (`59×56×57 -> shrunk`) verifying cropped vs uncropped pose agreement!

---

## 1. Zero-GPU Gate 0 Status (Candidate Feasibility + Offline Synthetic Verification)

### 1.1 Gate 0A — Candidate Feasibility Pre-Screen ONLY (`790dd088`)
- Exact mutually exclusive disposition of `175` raw half-map candidate rows:
  - `17` direct historical-80 ledger overlaps (`exposed56 = 56`, `card5_12 = 12`, `card6_12 = 12`);
  - `1` over-cap token estimate (`22HM`, `total_est_tokens = 1025 > 1024`);
  - `4` short RNA (`9K6P:10`, `9LOU:12`, `9Q60:13`, `9Y4J:13` `< 15 nt`);
  - `153` remaining (`ALL_UNEXPOSED80_le1024_RNA_ge15`), of which `54` (`11` rough pre-full-frame components) have `release_date >= 2025-07-01` & `1P+1R` (`2.40–3.60 Å`).
- **Scope Limit**: Strictly a feasibility pre-screen; does NOT establish RCSB `>2000` completeness, non-first EMDB links, actual Protenix tokenization `<= 1024`, `LocalRel v3` topology support, half-map statistical independence (deferred to Gate 1 metadata & Gate 3C unseal per Sections 2–3), or unified full-frame family disjointness.

### 1.2 Gate 0B `v3` (`relpose_v3`, Unchanged) & MRC Adapter `v3` (`realmap_v3`)
- `rnp_cryoem_relpose_v3.py` (`7baa105c`, accepted by Codex #1 §296.2) + `test_card7_gate0b_synthetic_v3.py`: 9 adversarial zero-data blocks verified 2× cold-start deterministic-field bit-exact (unified single-baseline identity `5.6e-17`, exact `T(x) = 6.2e-15 Å`, `1e-7 / 1e+7` affine invariance, NNLS `1e-5` `R²=1.0`, `n=3,4` & `257^3` rejection, `NaN/Const` rejection, non-truncating FFT edge `cc=1.0`, protein-side `C2` `sym292` covering `0°/180°`, `20/20` asymmetric vs `0/20` full-denominator `20`-case `160`-draw discrete uniform random rigid baseline [not FFT-compute-matched], `20/20` `99:1:1` drowning, RNA `C2` & near-symmetry, genuine `3.13 Å` adjacent-RNA with ZERO silent fallback [`0.084 Å / 2.16°`], `10/10` empty RNA abstention, `10/10` diverse wrong-map abstention, chiral mirror `det=+1` separation, and true protein mis-registration with real RNA present!).
- `rnp_cryoem_relpose_realmap_v3.py` + `test_card7_mrc_adapter_synth_v3.py`: 5 pure-synthetic MRC2014 tests verified 2× cold-start deterministic-field bit-exact (all 12/12 `mapc/r/s × LE/BE` chiral tetrahedron + strict ambiguous-origin rejection + explicit `start_only`, 9 strict rejection guards including `MAP ` magic, sub-voxel phase sweeps on BOTH `3.0 Å` & `2.0 Å` grids for `sigma = 2.0 Å` Gaussians, border-touching strong block + distant `4%` weak block conservative full-volume retention `sum = 4136.0`, interior `4%` weak block retention, float `group_ids` rejection, sanitized minimal MRC + deterministic gzip stripping metadata, genuine asymmetric box-shrinking `59×56×57 -> shrunk` on SINGLE frozen default `3.0 Å` diagnostic + `2.0 Å` final verification path, and adapter-level dual-bundle `half2`-change bit-exact invariance; full-chain `A1..A4` runner & OS-isolation synthetic dual-bundle testing remain separate Stage II gates before any live execution!).

---

## 2. Gate 1 Unified Cohort Construction & Screening Contract (Metadata Only; Zero Coordinates)

1. **Exhaustive RCSB + EMDB Reconciled Frame**: Paginate to `100%` of matching RCSB RNP Cryo-EM entries (`2021-10-01` to snapshot date), reconcile missing records, inspect ALL linked EMDB IDs (not only first), exclude viral/unknown-taxonomy/DNA/Fab/antibody/mixed-polymer entries, verify exact BA1 entity-instance stoichiometry (no default-to-zero missing lengths).
2. **Exact Full-Assembly `<= 1024` Tokenization & `LocalRel v3` Topology Check**: Compute exact Protenix BA1 tokenized count (`total_tokens <= 1024`, counting all copies, split modified residues, and non-polymer heavy-atom tokens) AND verify `LocalRel v3` (`26fdef6b`) canonical topology support. Unsupported non-polymers or modified residues -> **exclude** (never silently dropped!).
3. **Unified Full-Frame Homology Graph (Built BEFORE Filtering)**:
   - **Nodes**: ALL reconciled RCSB RNP Cryo-EM entries (`2021-10-01` to snapshot date, serving as bridge set) ∪ ALL `80` historical exposed ledger PDBs (`56 ∪ 12 ∪ 12`).
   - **Edges**: Protein homology `RCSB 30% ∪ MMseqs2 30% (cov >= 0.50) ∪ Pfam ∪ UniProt` (unannotated entries quarantined, never assigned independent singleton status; RNA Rfam/sequence homology recorded explicitly as a separate annotation/sensitivity column, NOT conflated with protein edges!).
   - **Exclusion**: Exclude EVERY connected component linked to ANY of the `80` historical exposed ledger PDBs (explicitly noting `80` is the designated historical ledger scope and does not claim exhaustion of all prior unseen contacts).
4. **Track-1 Eligibility, Representative Selection & Zero-Backfill Rule**:
   - Filter remaining unified-graph components strictly to `release_date >= 2025-07-01`, pure `1P + 1R` BA1 (`RNA >= 15 nt`), and EMDB metadata QC: official `half_map_1/2.map.gz` listed, verified EMDB **FSC-0.143 resolution `<= 4.5 Å`**, and dual-sided EMDB imaged-sample/stoichiometry/symmetry/focused-map/MW-volume consistency (uncertain entries excluded).
   - **Unique Per-Family Representative (`G = N`, 1 vote/family)**: Deterministically select by `(best verified EMDB FSC-0.143 resolution, latest release_date, lexicographically smallest PDB ID, numerically smallest verified EMDB ID)`. Post-lock technical failures remain in the cohort.
   - **Unique Fallback = ZERO RELAXATION / ZERO BACKFILL**: Never pool other release windows (`2021-10..2025-06`) or non-`1P+1R` stoichiometries into Track-1 confirmatory inference (other strata strictly descriptive-only!). If `G < 6`, confirmatory claims are suspended (`N = 0` = empty estimand).
   - **4-Part Provenance Disclosure**: Separately report `release_date >= 2025-07-01`, Protenix-v2 `2025-06-30` cutoff provenance, local 80-ID exposure ledger, and contemporary ColabFold protein MSA DB cutoff (`UNKNOWN` -> conditional post-release cohort!).

---

## 3. OS-Level Isolation, 5-Arm Mechanics & Post-Generation Working-Map Eval Registration

1. **OS-Level Isolation (`nobody` vs `root 0500`)**:
   - `nobody`-readable blind directory (`0555/0444`, read-only allowlist, private tmpdir, zero inherited FDs/shared cache, network hard-blocked): ONLY opaque `TXX` sequences/MSAs and sanitized **`TXX_work_half1.map.gz`** (rebuilt minimal canonical header + deterministic gzip stripping filename/timestamp/comments/extended header/labels; residual grid/voxel fingerprint risk disclosed!).
   - `root`-only sealed vault (`0500 0:0`): `TXX -> (PDB, EMDB)` key, reference `.cif.gz`, and **`TXX_heldout_half2.map.gz`**.
   - **Zero Pre-Unseal `half_map_2` Read**: No process reads `half_map_2` before single-shot Gate 3C unseal! Decompressed voxel non-identicality & integrity verification execute strictly inside Gate 3C (explicitly noting voxel difference never proves statistical half-map independence; any unseal integrity/independence failure retains the target in the locked cohort with explicit disclosure and zero independent-density claim!).
   - **Pure-Synthetic Parameter Freeze**: ZERO `exposed56` real-map calibration; all real-map adapter settings frozen strictly from physics + offline synthetic MRC verification (`rnp_cryoem_relpose_realmap_v3.py`).
2. **Base Model & 5-Arm Matrix (`Raw protenix-v2.pt` `8f931f97`, FP32 deterministic `C10/S5/200`, dual sets `u/v`, shared `LocalRel v3` `26fdef6b`, ZERO `Hpolish`/`PF`/`VJP`/`SDEdit`)**:
   - **`A1` (Unguided)**: `Raw protenix-v2.pt` -> `LocalRel v3` (zero map).
   - **`A2` (Zero-Map Random-Rigid @ `i*=125`)**: Independent pre-frozen perturbation (`R ~ Haar(SO(3))`, RNA centroid displacement `r ~ Uniform([3.0, 15.0] Å)` along `u ~ Uniform(S^2)`, up to `32` draws for coarse `clash_frac <= 0.05`, else zero-jump; independent local RNG, zero map access, zero dependence on `A4`!) applied via `T(u)` @ `i*=125` with common suffix RNG -> `LocalRel v3`.
   - **`A3` (Final-State Relative `SE(3)` on Real `half_map_1`)**: From `A1` exact slot `s` `RAW` endpoint -> `rnp_cryoem_relpose_realmap_v3` (coarse `3.0 Å` diagnostic + fine `2.0 Å` final verification) on `TXX_work_half1.map.gz` -> if `DELIVERED_UNIQUE_POSE`, apply `T(x) = c_P + (x - c_R) @ Q^T + d` to RNA -> `LocalRel v3`; if abstained or `ambiguity_detected`, fallback to exact `A1` slot `s` (inheriting `A1` slot `s`'s actual `(J_set, Y_set)`, tabulated separately!).
   - **`A3_mismap` (Mismatched Real `half_map_1` Control)**: Identical to `A3`, fed pre-locked cross-family, different-EMDB derangement minimizing `sum |log(tok_i / tok_j)|` (lexicographic tie-break; `UNIDENTIFIED_NO_DERANGEMENT` if infeasible). PLUS isolated read-only diagnostic **`A3_mismap_forced`** (recording `FORCED_NO_PROTEIN_CANDIDATE` when Stage 1 fails; never coerced to `A1`!).
   - **`A4` (Single-Step Mid-Diffusion `SE(3)`-Jump @ `i*=125`, `t̂=24.767868`)**: Reuse `A1` trunk -> preserve `generator.py` L260–264 arithmetic order verbatim (`β = 1.5*(1 - σ_126 / t̂)`, `u = y + β*(z - y)`) -> run `rnp_cryoem_relpose_realmap_v3` on denoised `z` beads -> if `DELIVERED_UNIQUE_POSE`, apply `T(u)` ONCE to RNA atoms of post-Euler `u` (protein bit-for-bit untouched!), else exact bit-identical zero-jump bypass -> continue unmodified steps `126..199` -> `LocalRel v3`.
3. **Frozen Post-Generation Working-Map Evaluation Registration**: After ALL arms freeze final `t = 0` (`LocalRel v3`) structures (isolated from generation & selection), run ONE identical pre-locked working-`half_map_1`-only rigid registration per arm's final frozen structure (using each target's own `half_map_1`, ZERO `half_map_2` read!) to commit `(R_P_eval, t_P_eval)` and evaluation mask/sigma/amplitude rules BEFORE unsealing `half_map_2`.

---

## 4. Statistical Contract & Evidence Disclosure

1. **Sole Primary Confirmatory Endpoint & Contrast**:
   - **Fixed-Slot `J_set` & `Y_set` (Unified Operational Rule)**: Per set (`u` and `v`, each `S = 5`), fixed slot `s*` is defined ONLY when ALL `5` `A1 RAW` ranking scores are finite (`argmax`, tie-broken by lowest `sample_idx`; else `s*` undefined -> `J_set = INDETERMINATE`, `Y_set = ?`). For defined `s*`, `J_set` is determined strictly by the frozen `LocalRel v3` (`26fdef6b`) geometry feasibility contract (`PASS` = complete execution + all geometry checks pass; `FAIL` = complete execution + proven geometrically infeasible; `INDETERMINATE` = technical failure or incomplete geometry checks). `Y_set` follows the exact three-valued rule: `1` iff `J_set == PASS` AND complete unrounded `PR-DockQ >= 0.23`; `0` iff `J_set == FAIL` OR (`J_set == PASS` AND complete unrounded `PR-DockQ < 0.23`); `?` iff `J_set == INDETERMINATE` OR (`J_set == PASS` with missing/unmeasured `PR-DockQ`). Primary scoring (`0` or `1`) is strictly forbidden when `J_set == INDETERMINATE`!
   - **Target-Level Conjunction**: Separately conjoin `J_target = J_u ∧_3 J_v` and sole primary confirmatory endpoint **`Y_prim_fixed_slot = Y_u ∧_3 Y_v`** (`1 ∧ 1 -> 1`, any `0` -> `0`, else `?`). Explicitly distinguished from Card #6's cross-slot feasible `Y_prim`.
   - **Sole Primary Confirmatory Contrast**: **`A3 vs A1`** on `Y_prim_fixed_slot` (`G = N` families, 1 vote/family) via **exact two-sided binomial sign test (`alpha = 0.05`) + mandatory favorable direction (`w > l`)** (ZERO Wilcoxon!). Complete-pair p-value is strictly conditional; full-enrolled robust confirmation requires **ALL completions compatible with observed sides (evaluating each unknown `?` side independently in `{0, 1}`!)** to simultaneously satisfy `m >= 6`, `w > l`, AND `p <= 0.05` (otherwise downgrade to descriptive; `?` never treated as tie! Linked completion for proven byte-identical fallback pairs is strictly a separate pre-specified sensitivity analysis).
2. **Pre-Locked Exploratory, Specificity & Descriptive Layers**:
   - **Specificity Guard**: Separately tabulate `A3 vs A1`, `A3 vs A3_mismap`, isolated `A3_mismap_forced` (with exact forceable denominator), and `A3 vs A2` (NO naive independent sign p-value across derangement rows!). Explicitly disclose rule-change mixing in `A3_mismap_forced` and label specificity **unidentified** whenever standard `A3_mismap` collapses to `A1` via full abstention.
   - **Exploratory Escalation Necessary Condition (`A4 vs A3`, `A4 vs A2`)**: Strictly exploratory/mechanistic; ties and `?` do not count as positive; positive `A4 vs A3` (on BOTH delivered `PR-DockQ` and held-out `half_map_2` `RSCC_free`, zero adverse sign regression on `Y_prim_fixed_slot`) is a **necessary** (NOT automatically authorizing!) condition for any future `PF/VJP/SDEdit` proposal, with `A4 vs A2` and valid paired denominators reported alongside.
   - **Distinct Descriptive Estimands**: Cross-slot delivery-reselected top-1, `Y_prim_service_failure`, 5-slot mean `mean_s`, working-map density-reranked top-1, single-set `u`/`v`, full 9-cell tables, conservative independent admissible bounds, linked-fallback sensitivity bounds, abstention/ambiguity/fallback rates & fallback delivery outcomes, and continuous delivered-only metrics (NEVER imputing `?` as `0.0`!).
   - **Held-Out `half_map_2` `RSCC_free` & Counterfactual Identity**: `RSCC_free` (global + local RNA-mask `RSCC_free_RNA`, frozen eval pose, explicit undefined-denominator handling) is strictly complementary (per-target reference-vs-map provenance disclosed as known/unknown; NEVER double-counted with `DockQ`). Counterfactual `R = A4_rigid_counterfactual` strictly reported as the descriptive algebraic identity `C - B = (C - R) + (R - B)` on the common valid delivered set on the same metric scale (NEVER claiming exact causal fraction; NEVER dividing by `C - B`!).

---

## 5. Frozen Stage II Zero-Data Verification Provenance (`0444/0555`, 2× Cold-Start Deterministic-Field Bit-Exact)

| Artifact | Size (B) | SHA-256 | Verification Status |
| :--- | ---: | :--- | :--- |
| `rnp_cryoem_relpose_v3.py` | `38,541` | `7baa105c02f60121770fe4cb46e910933c76d13038da78a86c79257bc39bc13b` | Frozen `0444` (UNCHANGED, accepted Codex #1 §296.2), unified post-refinement baseline, chunk-bounded mask |
| `test_card7_gate0b_synthetic_v3.py` | `28,445` | `723095458d360cbf616d771195ab39cbba3aa6cf1d082a82007fd02326ab2226` | Frozen `0444` (UNCHANGED), 9 adversarial zero-data blocks, zero `assert` bypass |
| `gate0b_synth_v3_out/card7_gate0b_zero_data_synthetic_v3.json` | `1,607` | `8ba79f263e80953f09fd16e1c068cbbc53759d3a4edf3ed360f59783a5110f2d` | **9/9 PASS** (UNCHANGED), 2× cold deterministic-field bit-exact |
| `rnp_cryoem_relpose_realmap_v3.py` | `25,005` | `5c7274d184abedd29e0510bf47970585662e664022934d25694051c407179224` | Frozen `0444`, border-touch full-volume retain + `3.0Å` diag + `2.0Å` final dual-grid |
| `test_card7_mrc_adapter_synth_v3.py` | `19,977` | `3b29b917000b0a4bfa4580d705eee3801a0b65a5163b66f7d283fa90f8bad53a` | Frozen `0444`, dual-grid phase sweep + border-touch `4136.0` + genuine box shrink `[59,56,57]->[53,45,46]` |
| `mrc_adapter_synth_v3_out/card7_mrc_adapter_synth_v3.json` | `1,089` | `e32693f3fed87ff955ac2d82bfb8388073c73b0116d6923d1998e47e2d6af6dc` | **5/5 PASS**, 2× cold deterministic-field bit-exact (`31.1s / 31.6s`) |
| `gate0a_census_v1_out/card7_gate0a_strict_summary_v2.json` | `90,492` | `790dd0882490e9c45097ade352b0854202ed995ca857a132d120d58a53c0b76e` | Frozen `0444`, candidate feasibility pre-screen ONLY (`175=17+1+4+153`) |
