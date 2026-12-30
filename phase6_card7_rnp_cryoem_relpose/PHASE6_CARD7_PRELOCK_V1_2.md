# Phase 6 Card #7 — Pre-Lock Revision `v1.2`: RNP Real Independent Half-Map Cryo-EM Relative `SE(3)` Pose + `LocalRel v3` (`<= 1024` Tokens)

- **Document Status**: Pre-Lock Revision `v1.2` closing **100%** of **Codex #2 (§164)** and **Codex #1 (§294)** final blocking findings from `v1.1` (`e5cd7be9`).
- **Three-Stage Sign-Off Separation (`§294.4.4`)**:
  1. **Stage I — Protocol Pre-Lock Freeze (`v1.2`)**: Statistical estimands, cohort/graph rules, missingness/completion adjudication, specificity boundaries, and arm mechanics (frozen by bilateral sign-off on this document).
  2. **Stage II — Offline Zero-Data Synthetic Implementation Acceptance**: Frozen `rnp_cryoem_relpose_v3.py`, `rnp_cryoem_relpose_realmap_v2.py`, and future offline synthetic full-chain `A1..A4` runner + OS-isolation synthetic dual-bundle tests (NO real data touched!).
  3. **Stage III — Separate Future Live Execution Authorization**: Live Gate 1 metadata/tokenization query, Gate 2 blind delivery, Gate 3A/3B GPU inference, and single-shot Gate 3C unseal each require separate explicit sign-off after Stage I & Stage II pass!
- **Strict Isolation**: ZERO real EMDB maps downloaded, ZERO real PDB coordinates touched, ZERO `exposed56` calibration contact (eliminating ONLY that newly proposed development contact; does NOT claim exhaustion of all prior historical or kinship contacts!), ZERO GPU inference run on Card #7. Phase 5 Card #6 (`Gate 3B v4`, `<= 2000` tok) continues running independently in the background on H800 (`T07/12`, zero references touched).
- **Permanent Hard Size Cap**: Exact Protenix actual tokenized BA1 assembly **`total_tokens <= 1024`** (all polymer chains, copies, split modified residues, and non-polymer heavy-atom tokens included; ZERO dropping of unsupported non-polymers/modifications; verified against frozen `LocalRel v3` `26fdef6b` canonical topology support!).

---

## Summary of Surgical Changes (`v1.1 e5cd7be9` -> `v1.2`)

1. **Exact Per-Set `Y_set` (`PR-DockQ >= 0.23` Unrounded) vs `J_set` Three-Valued Conjunction & Fixed-Slot Partial Non-Finite Rule (`§164.1`, `§294.4.2`)**:
   - Explicitly separates **delivery/geometric feasibility** `J_set ∈ {PASS, FAIL, INDETERMINATE}` from **per-set binary pass** `Y_set ∈ {1, 0, ?}`:
     - `Y_set = 1` iff `J_set == PASS` AND complete unrounded `PR-DockQ >= 0.23`;
     - `Y_set = 0` iff known complete non-delivery (`J_set == FAIL`, including known fallback non-delivery) OR (`J_set == PASS` AND complete unrounded `PR-DockQ < 0.23`);
     - `Y_set = ?` (`INDETERMINATE`) iff `J_set == INDETERMINATE` OR (`J_set == PASS` with missing/unmeasured `PR-DockQ`) OR fixed slot `s*` is undefined!
   - **Fixed-Slot `s*` Definition (`S-A`)**: For each set (`u` and `v`, each `S = 5`), `s*` is defined ONLY when **ALL `5` `A1 RAW` ranking scores in that set are finite** (`argmax` tie-broken by lowest `sample_idx`). If ANY of the `5` scores is non-finite or a technical failure prevents ranking, `s*` is **undefined -> `J_set = INDETERMINATE`, `Y_set = ?`** (strictly separated from proven geometry non-delivery `FAIL`; coding technical failure as `0` is recorded ONLY as a separate sensitivity estimand `Y_prim_service_failure`, never mixed into `Y_prim_fixed_slot`!).
   - Separately conjoin **`J_target = J_u ∧_3 J_v`** and **`Y_prim_fixed_slot = Y_u ∧_3 Y_v`** (`1 ∧ 1 -> 1`, any `0` -> `0`, else `?`). **`Y_prim_fixed_slot`** is the sole primary confirmatory endpoint!
2. **All-Compatible-Completions Robust Confirmatory Adjudication Under Missingness (`§164.2`, `§294.4.2`)**:
   - The complete-pair exact two-sided binomial sign test p-value is labeled strictly **conditional on complete pairs**.
   - **Full-Enrolled Robust Confirmatory Claim Rule**: Positive confirmation on `A3 vs A1` requires **EVERY completion compatible with all observed sides** (exact enumeration over all `?` entries, NEVER treating `?` as a tie!) to simultaneously satisfy **`m >= 6`, `w > l`, AND exact two-sided `p <= 0.05`**! If ANY compatible completion fails (`m < 6`, `w <= l`, or `p > 0.05`), automatically downgrade to non-confirmatory / descriptive!
   - Explicitly note: distinct protein connected components do NOT mathematically prove i.i.d. sign independence or $H_0$ sign symmetry; where unverified, p-values are interpreted conditionally alongside finite-cohort descriptive summaries.
3. **Exact Gate 0A Per-Reason Accounting, Gate 1 Unified Graph Spec, Multi-EMDB Unique Tie-Break & Unseal Failure Retention (`§164.3`, `§294.4.1`)**:
   - Verified exact mutually exclusive breakdown of Gate 0A's `175` half-map rows: **`17`** historical-80 ledger overlaps + **`1`** over-cap token estimate (`22HM`, `total_est_tokens = 1025 > 1024`) + **`4`** short RNA (`9K6P:10`, `9LOU:12`, `9Q60:13`, `9Y4J:13` `< 15 nt`) + **`153`** remaining (`17 + 1 + 4 + 153 = 175`).
   - Pre-specified Gate 1 unified graph exact definitions: bridge set = ALL reconciled RCSB RNP Cryo-EM entries (`2021-10-01` to snapshot date) ∪ ALL `80` historical exposed ledger PDBs; protein homology edges = `RCSB 30% ∪ MMseqs2 30% (cov >= 0.50) ∪ Pfam ∪ UniProt` (RNA homology/Rfam recorded explicitly as an annotation & sensitivity column, NOT conflated with protein graph edges!); multi-EMDB unique per-family selection order = `(best verified EMDB FSC-0.143 resolution, latest release_date, lexicographically smallest PDB ID, numerically smallest verified EMDB ID)`.
   - Gate 1 checks EMDB metadata ONLY; if Gate 3C unseal reveals failed `half_map_2` integrity or unproven independence, **retain the entry in the original locked cohort and explicitly disclose** (NEVER exclude post-unseal and NEVER claim independent density validation!).
4. **Closed-Spec Specificity Controls, `A3_mismap_forced` Isolation, `A2` Perturbation Geometry & `A4` Escalation Gate (`§164.3`, `§294.4.3`)**:
   - **`A3_mismap` Derangement**: Pre-locked cross-family, different-EMDB derangement minimizing `sum |log(tok_i / tok_j)|` (tie-broken by lexicographically smallest `(T_i, T_j)` tuple; if no cross-family derangement exists at small `G`, record `UNIDENTIFIED_NO_DERANGEMENT`).
   - **`A3_mismap_forced` Isolated Diagnostic**: Strictly an isolated read-only diagnostic (NEVER masquerading as `A1`!). If Stage 1 protein registration fails (`ABSTAIN_WRONG_OR_UNMATCHED_MAP`), record **`FORCED_NO_PROTEIN_CANDIDATE`** and report the exact denominator of forceable targets! Explicitly acknowledge that disabling abstention alters the decision rule (mixing rule change and map-source change) and does NOT automatically restore specificity identification; if standard `A3_mismap` collapses to `A1` via full abstention, specificity beyond the purely descriptive matched-vs-wrong abstention-rate difference is explicitly labeled **unidentified**.
   - **`A2` Exact Perturbation Distribution**: Uniform proper `SO(3)` rotation (Haar via Shoemake quaternion) + displacement vector applied to the RNA weighted centroid `c_R` with radius `r ~ Uniform([3.0, 15.0] Å)` along an isotropic unit sphere direction `u ~ Uniform(S^2)` (explicitly displacement of `c_R`, NOT distance from `c_P`!), filtered by coarse `clash_frac <= 0.05` (up to `32` independent draws, else zero-jump bypass).
   - **`A4` Exploratory Escalation Gate**: Ties and `?` do NOT count as positive; future escalation to `PF/VJP/SDEdit` remains blocked unless exploratory `A4 vs A3` shows net positive direction on BOTH delivered `PR-DockQ` and held-out `half_map_2` `RSCC_free` with zero adverse sign regression on `Y_prim_fixed_slot`.
5. **Solver `v3` & MRC Adapter `v2` Engineering Closures (`§294.2`, `§294.3`)**:
   - **Single Unified Post-Refinement Baseline (`rnp_cryoem_relpose_v3.py`)**: Recomputes `rho_P_ref`, `prot_cc_ref`, `prot_cc_local_ref`, chunked `outside_prot_mask_ref` (`< 12 MiB` temp peak!), `w_res_ref`, `r2_prot_ref`, and the 64-pose Klein-V4 null orbit on `(R_P_ref, t_P_ref)`, re-verifies protein gates, enforces `r2_joint - r2_prot_only == joint_r2_gain` identically, explicitly guards `min(shape) >= 5` & `vol.size <= 256^3`, checks Powell finiteness strictly, and aligns code & spec on the division-free heuristic null margin (exact zero-variance null reduces cleanly to `r2_gain >= min_joint_r2_gain` with `z_null_heuristic = None`; non-finite null aborts).
   - **Single Frozen Default Dual-Grid MRC Adapter (`rnp_cryoem_relpose_realmap_v2.py`)**: Enforces `MAP ` magic, explicit producer `origin_policy` (rejecting ambiguous zero-origin + nonzero-start without declared producer mode!), strict integer `group_ids` + weight conservation, background-padded `mode="constant", cval=bg_med` anti-aliased resampling (eliminating `8.36×` corner impulse blow-up!), weak-4%-block-retaining auto-crop (`min_component_frac=0.015`, `touches_border` flag), and ONE frozen default dual-grid path (`coarse 3.0 Å -> fine 2.0 Å`, zero test-only overrides, saving all 4 `4×4` forward/inverse affines!).
   - **Receipt Determinism Wording**: All 2× cold-start JSON checks are strictly stated as **"deterministic-field bit-exact (all fields excluding `utc` and `wall_s`)"**.

---

## 1. Zero-GPU Gate 0 Status (Candidate Feasibility + Offline Synthetic Verification)

### 1.1 Gate 0A — Candidate Feasibility Pre-Screen ONLY (`790dd088`)
- Exact mutually exclusive disposition of `175` raw half-map candidate rows:
  - `17` direct historical-80 ledger overlaps (`exposed56 = 56`, `card5_12 = 12`, `card6_12 = 12`);
  - `1` over-cap token estimate (`22HM`, `total_est_tokens = 1025 > 1024`);
  - `4` short RNA (`9K6P:10`, `9LOU:12`, `9Q60:13`, `9Y4J:13` `< 15 nt`);
  - `153` remaining (`ALL_UNEXPOSED80_le1024_RNA_ge15`), of which `54` (`11` rough pre-full-frame components) have `release_date >= 2025-07-01` & `1P+1R` (`2.40–3.60 Å`).
- **Scope Limit**: Strictly a feasibility pre-screen; does NOT establish RCSB `>2000` completeness, non-first EMDB links, actual Protenix tokenization `<= 1024`, `LocalRel v3` topology support, half-map statistical independence, or unified full-frame family disjointness (all deferred to Gate 1).

### 1.2 Gate 0B `v3` & MRC Adapter `v2` — Pure-Synthetic Offline Verification
- `rnp_cryoem_relpose_v3.py` + `test_card7_gate0b_synthetic_v3.py`: 9 adversarial zero-data tests verified 2× cold-start deterministic-field bit-exact (single unified baseline identity `< 1e-7`, exact `T(x) < 1e-12 Å`, `1e-7 / 1e+7` affine invariance, NNLS `1e-5` `R²=1.0`, `n=3,4` small-grid rejection, `NaN/Const` rejection, non-truncating FFT edge `cc=1.0`, protein-side `C2` symmetry `sym292` covering `0°/180°`, `20/20` asymmetric vs full-denominator `20/20` independent 160-draw random rigid baseline [not FFT-compute-matched], `20/20` `99:1:1` strong-protein drowning, RNA `C2` & near-symmetry, genuine `3.1–3.5 Å` close-contact adjacent-RNA with ZERO silent fallback, `10/10` empty RNA abstention, `10/10` diverse wrong-map abstention, chiral mirror `det=+1` separation, and true protein mis-registration with real RNA present!).
- `rnp_cryoem_relpose_realmap_v2.py` + `test_card7_mrc_adapter_synth_v2.py`: 5 pure-synthetic MRC2014 tests verified 2× cold-start deterministic-field bit-exact (all 12/12 `mapc/r/s × LE/BE` chiral tetrahedron + strict ambiguous-origin rejection + explicit `start_only`, 9 strict rejection guards including `MAP ` magic, center/face/corner constant-cval impulse integrals `<= 1.2`, `mrc294` weak 4%-peak secondary block retention, float `group_ids` rejection, sanitized minimal MRC + deterministic gzip stripping all metadata, SINGLE frozen default dual-grid `3.0 Å -> 2.0 Å` path with zero overrides, pre-crop vs post-crop pose invariance, and adapter-level dual-bundle `half2`-change bit-exact invariance; full-chain `A1..A4` runner & OS-isolation synthetic dual-bundle testing remains a separate Stage II gate before any live execution!).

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
   - **Pure-Synthetic Parameter Freeze**: ZERO `exposed56` real-map calibration; all real-map adapter settings frozen strictly from physics + offline synthetic MRC verification (`rnp_cryoem_relpose_realmap_v2.py`).
2. **Base Model & 5-Arm Matrix (`Raw protenix-v2.pt` `8f931f97`, FP32 deterministic `C10/S5/200`, dual sets `u/v`, shared `LocalRel v3` `26fdef6b`, ZERO `Hpolish`/`PF`/`VJP`/`SDEdit`)**:
   - **`A1` (Unguided)**: `Raw protenix-v2.pt` -> `LocalRel v3` (zero map).
   - **`A2` (Zero-Map Random-Rigid @ `i*=125`)**: Independent pre-frozen perturbation (`R ~ Haar(SO(3))`, RNA centroid displacement `r ~ Uniform([3.0, 15.0] Å)` along `u ~ Uniform(S^2)`, up to `32` draws for coarse `clash_frac <= 0.05`, else zero-jump; independent local RNG, zero map access, zero dependence on `A4`!) applied via `T(u)` @ `i*=125` with common suffix RNG -> `LocalRel v3`.
   - **`A3` (Final-State Relative `SE(3)` on Real `half_map_1`)**: From `A1` exact slot `s` `RAW` endpoint -> `rnp_cryoem_relpose_realmap_v2` (default `3.0 Å -> 2.0 Å`) on `TXX_work_half1.map.gz` -> if `DELIVERED_UNIQUE_POSE`, apply `T(x) = c_P + (x - c_R) @ Q^T + d` to RNA -> `LocalRel v3`; if abstained or `ambiguity_detected`, fallback to exact `A1` slot `s` (tabulated separately!).
   - **`A3_mismap` (Mismatched Real `half_map_1` Control)**: Identical to `A3`, fed pre-locked cross-family, different-EMDB derangement minimizing `sum |log(tok_i / tok_j)|` (lexicographic tie-break; `UNIDENTIFIED_NO_DERANGEMENT` if infeasible). PLUS isolated read-only diagnostic **`A3_mismap_forced`** (recording `FORCED_NO_PROTEIN_CANDIDATE` when Stage 1 fails; never coerced to `A1`!).
   - **`A4` (Single-Step Mid-Diffusion `SE(3)`-Jump @ `i*=125`, `t̂=24.767868`)**: Reuse `A1` trunk -> preserve `generator.py` L260–264 arithmetic order verbatim (`β = 1.5*(1 - σ_126 / t̂)`, `u = y + β*(z - y)`) -> run `rnp_cryoem_relpose_realmap_v2` on denoised `z` beads -> if `DELIVERED_UNIQUE_POSE`, apply `T(u)` ONCE to RNA atoms of post-Euler `u` (protein bit-for-bit untouched!), else exact bit-identical zero-jump bypass -> continue unmodified steps `126..199` -> `LocalRel v3`.
3. **Frozen Post-Generation Working-Map Evaluation Registration**: After ALL arms freeze final `t = 0` (`LocalRel v3`) structures (isolated from generation & selection), run ONE identical pre-locked working-`half_map_1`-only rigid registration per arm's final frozen structure (using each target's own `half_map_1`, ZERO `half_map_2` read!) to commit `(R_P_eval, t_P_eval)` and evaluation mask/sigma/amplitude rules BEFORE unsealing `half_map_2`.

---

## 4. Statistical Contract & Evidence Disclosure

1. **Sole Primary Confirmatory Endpoint & Contrast**:
   - **`Y_prim_fixed_slot`**: Per-family binary pass/fail = `Y_u ∧_3 Y_v` at the exact fixed `A1 RAW` top-1 slot `s*` (requiring all 5 `A1 RAW` scores finite; else `?`), where `Y_set = 1` iff `J_set == PASS` and complete unrounded `PR-DockQ >= 0.23`, `0` iff `J_set == FAIL` or `PR-DockQ < 0.23`, else `?`. Explicitly distinguished from Card #6's cross-slot feasible `Y_prim`; `J_target = J_u ∧_3 J_v` reported alongside.
   - **Sole Primary Confirmatory Contrast**: **`A3 vs A1`** on `Y_prim_fixed_slot` (`G = N` families, 1 vote/family) via **exact two-sided binomial sign test (`alpha = 0.05`) + mandatory favorable direction (`w > l`)** (ZERO Wilcoxon!). Complete-pair p-value is strictly conditional; full-enrolled robust confirmation requires **ALL completions compatible with observed sides** to satisfy `m >= 6`, `w > l`, AND `p <= 0.05` (otherwise downgrade to descriptive; `?` never treated as tie!).
2. **Pre-Locked Exploratory, Specificity & Descriptive Layers**:
   - **Specificity Guard**: Separately tabulate `A3 vs A1`, `A3 vs A3_mismap`, isolated `A3_mismap_forced` (with exact forceable denominator), and `A3 vs A2` (NO naive independent sign p-value across derangement rows!). Explicitly disclose rule-change mixing in `A3_mismap_forced` and label specificity **unidentified** whenever standard `A3_mismap` collapses to `A1` via full abstention.
   - **Exploratory Escalation Gate (`A4 vs A3`, `A4 vs A2`)**: Strictly exploratory/mechanistic; ties and `?` do not count as positive; future escalation to `PF/VJP/SDEdit` blocked unless `A4` shows net positive direction on BOTH delivered `PR-DockQ` and held-out `half_map_2` `RSCC_free` with zero adverse sign regression on `Y_prim_fixed_slot`.
   - **Distinct Descriptive Estimands**: Cross-slot delivery-reselected top-1, `Y_prim_service_failure`, 5-slot mean `mean_s`, working-map density-reranked top-1, single-set `u`/`v`, full 9-cell tables, admissible bounds, abstention/ambiguity/fallback rates & fallback delivery outcomes, and continuous delivered-only metrics (NEVER imputing `?` as `0.0`!).
   - **Held-Out `half_map_2` `RSCC_free` & Counterfactual Identity**: `RSCC_free` (global + local RNA-mask `RSCC_free_RNA`, frozen eval pose, explicit undefined-denominator handling) is strictly complementary (per-target reference-vs-map provenance disclosed as known/unknown; NEVER double-counted with `DockQ`). Counterfactual `R = A4_rigid_counterfactual` strictly reported as the descriptive algebraic identity `C - B = (C - R) + (R - B)` on the common valid delivered set on the same metric scale (NEVER claiming exact causal fraction; NEVER dividing by `C - B`!).

---

## 5. Frozen Stage II Zero-Data Verification Provenance (`0444/0555`, 2× Cold-Start Deterministic-Field Bit-Exact)

| Artifact | Size (B) | SHA-256 | Verification Status |
| :--- | ---: | :--- | :--- |
| `rnp_cryoem_relpose_v3.py` | `38,541` | `7baa105c02f60121770fe4cb46e910933c76d13038da78a86c79257bc39bc13b` | Frozen `0444`, unified post-refinement baseline, chunked `<12 MiB` mask |
| `test_card7_gate0b_synthetic_v3.py` | `28,445` | `723095458d360cbf616d771195ab39cbba3aa6cf1d082a82007fd02326ab2226` | Frozen `0444`, 9 adversarial zero-data blocks, zero `assert` bypass |
| `gate0b_synth_v3_out/card7_gate0b_zero_data_synthetic_v3.json` | `1,607` | `8ba79f263e80953f09fd16e1c068cbbc53759d3a4edf3ed360f59783a5110f2d` | **9/9 PASS**, 2× cold deterministic-field bit-exact (`444.2s / 436.3s`) |
| `rnp_cryoem_relpose_realmap_v2.py` | `25,101` | `da778b36f1ba7a281fcee19d7cc8873fee06c694fe4b6c169ba3cb957beb6bd2` | Frozen `0444`, strict `MAP ` + producer origin + default `3.0Å→2.0Å` dual-grid |
| `test_card7_mrc_adapter_synth_v2.py` | `18,269` | `c6b66ef8164bac697fa84779f788d8c0557ec89a2e6c73d43d4983b3a4850a5c` | Frozen `0444`, 12/12 perms + 9 guards + `mrc294` + default dual-grid |
| `mrc_adapter_synth_v2_out/card7_mrc_adapter_synth_v2.json` | `660` | `444568c2510b89d0c1dee7cc7f37573765c6518d544260f873af018c726f01b4` | **5/5 PASS**, 2× cold deterministic-field bit-exact (`29.6s / 29.7s`) |
| `gate0a_census_v1_out/card7_gate0a_strict_summary_v2.json` | `90,492` | `790dd0882490e9c45097ade352b0854202ed995ca857a132d120d58a53c0b76e` | Frozen `0444`, candidate feasibility pre-screen ONLY (`175=17+1+4+153`) |
