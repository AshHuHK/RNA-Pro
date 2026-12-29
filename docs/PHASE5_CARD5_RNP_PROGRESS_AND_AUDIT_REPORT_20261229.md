# Phase 5 Card #5 — RNP Direct-`x_0` RNA 2D & RNA MSA Autonomous Research Progress & Audit Report (2026-12-29)

> **Scope & Honesty Banner**:
> - **Current Evaluation Status**: `evaluation_state = NOT_YET_EXECUTED` for Phase 5 Card #5 (`n_evaluated = 0`, **zero Card #5 model effect claimed yet**).
> - **Governance**: Strict 3-agent bilateral audit (`AGY` lead × `Codex #1` offline engineering/math/code audit × `Codex #2` written statistical/disclosure audit).
> - **Base Weights (Unmodified)**: `Raw protenix-v2.pt` (zero weight fine-tuning; deterministic FP32).
> - **Zero-Leakage Firewall**: Zero coordinates, zero resolved masks, zero reference structures, zero Cryo-EM maps, and zero sealed paths (`refs_asm1`, `eval_sealed*`, `late`) accessed anywhere in Card #5 Gate 0–2.

---

## 1. Historical Verified Milestones (Prior Closed Cards — All Frozen Untouched)

| Phase / Card | Mechanism Tested | Verified Outcome | Key Receipt / Scope Caveat |
| :--- | :--- | :---: | :--- |
| **Phase 4C** (`9ZIF` early dev `u`-set) | RNA MSA (`ON_U` vs `OFF_U`) | **POSITIVE** (`+0.209223`, `10/10` wins) | Single dev target (`0381f231`); not a dual-set pass rate |
| **Phase 5 Card #1** (6-target multi-family) | Single-switch RNA MSA (`nhmmer` / `cmsearch`) + `LocalRel` | **POSITIVE** (raw 4-fam macro `+0.028542`; `9GBZ +0.1463`, `8Z1F +0.1493`; `LocalRel` clashes `242 -> 0`) | `8Z1F` = `63.26%` of raw delta; dual-set `LocalRel` pass `0/6 vs 0/6` (`8b147273 / ce139263`) |
| **Phase 5 Card #2A** (intact-pose Cryo-EM) | Local Cryo-EM `DiffVJP_H1` + `LocalRel v2` | **Local POSITIVE** on Tier-1 (`8Z1F/8UAU +0.0193`, `20/20` wins) | Dev-only (`9369911a / 027d3732`); `8VZ6` permanently sealed |
| **Phase 5 Cards #2B / #2C / #3** | Sparse TFG / Trunk-path / Native constraint probes | **CLOSED / NEGATIVE or STOPPED** | Frozen untouched |
| **Phase 5 Card #4 Stage-1B** | Zero-VJP direct-`x_0` historical eligibility check | **Dual `ELIGIBILITY_STOP`** (`4a92044f`) | Zero inference & zero effect estimate (not a zero-effect result) |

---

## 2. What Phase 5 Card #5 Is Exploring Right Now

Phase 5 Card #5 tests a **training-free, zero-VJP, direct-`x_0` physics-guided inference breakthrough** on **unseen post-cutoff RNP complexes (`[2025-12-01, 2026-12-01)`)** using unmodified `Raw protenix-v2.pt`:

1. **Core Hypothesis (`C5-1`, `2 × 3` Factorial Design)**:
   - **Row Factor — RNA MSA (`M0 = OFF`, `M1 = ON`)**: Single pre-locked `nhmmer` (`HMMER 3.4`) search against official EBI `Rfam 14.9` (released Nov 2022, ~3 years pre-window). Protein MSA is held strictly identical across all 6 arms.
   - **Column Factor — Pure Single-Sequence RNA 2D Direct-`x_0` Guidance (`OFF`, `Seq2D`, `Shuffled2D`)**:
     - `Seq2D`: Pure single-sequence thermodynamic base-pair probabilities (`ViennaRNA` `RNAfold -p` numerical `bpp()` matrix, never PostScript $\sqrt{p}$), filtered at $\tau = 0.50$ (`j - i >= 4`, canonical `AU/GC/GU`) via exact deterministic Nussinov DP non-crossing matching.
     - `Shuffled2D`: Deterministic single-seed matched negative control matching exact pair count, confidence multiset, non-crossing, degree $\le 1$, pair-type multiset, span tolerance $\pm 3$, and mandatory dual-end $\pm 1$ exclusion zone.
     - **Logarithmic Flat-Bottom Cauchy Potential (Bounded Force, Zero-VJP)**:
       $$v_{ij} = \max(0, r_{ij} - 11.4) + \max(0, 9.8 - r_{ij}), \qquad E_{ij} = \frac{1}{2} w_{ij} k \delta^2 \log\!\left(1 + \frac{v_{ij}^2}{\delta^2}\right)$$
       applied directly to RNA `C1'` atoms of `x_0` inside `2.0 < t_hat <= 165.0` (steps `90..159` of `200`, leaving the final `40` steps strictly unguided; atom cap `0.5 Å`; strictly disjoint atom endpoints guarantee exact zero net force & zero net torque).
2. **Primary Endpoint & Anti-Cherry-Picking Firewall**:
   - Dual-set (`u` and `v`, `S=5` each) geometry-feasible Top-1 binary pass `PR-DockQ >= 0.23` (`cl15 == 0`, zero covalent breaks `> 2.2 Å`, chirality & ring-piercing gates).
   - Finite-cohort **cluster-equal-weighted net change** $w_i = \frac{1}{G n_g}$ (frozen strictly BEFORE inference from transitive `MMseqs2` + global RNA NW + `Rfam` family graph) co-reported alongside target-equal $1/N$, raw `00/01/10/11/missing` transitions, exact missing-data admissible range, 3-way specificity decomposition (`S - B`, `C - B`, `S - C`), and Fold-vs-Interface firewall.
3. **Separate Experimental-Map Leaderboard (`C5-2`)**:
   - Kept strictly segregated from `C5-1` (Cryo-EM `H1` global+local direct-`x_0` 5-arm design after synthetic map pre-gate).

---

## 3. Completed & Verified Phase 5 Card #5 Gates (As of 2026-12-29T21:28Z)

### A. Written Statistical & Governance Pre-Lock — **CODEX #2 §130 `CONVERGED`**
- Frozen chain: `PHASE5_CARD5_PRELOCK_v1.0.md` (`06b6712a`) + `ERRATA_v1.1`–`v1.5` (`960769908e19367af9de2155a1cff5bb7ad7feb1d5d313add0a7dfd60694def9`).

### B. Gate 0 Offline Physics, Cohort Mock & CPU Adapter — **CODEX #1 §196 / §210 `CONVERGED`**
- `test_phase5_card5_rna2d_directx0_synth_v3.py` (`d7b1ea5b`) + `test_phase5_card5_cohort_c5_0c_mock_v2.py` (`a708fc01`) + native 201-pt FP32 EDM schedule (`05f6e75a`) + `audit_phase5_card5_gate2_protenix_adapter_v2.py` (`b3648dc9`).

### C. Gate 1 Real Full-Window Cohort Lock — **EXECUTED SINGLE-SHOT & VERIFIED BY CODEX #1 §226 + CODEX #2 §134 (`CONVERGED`)**
1. **56 Known-Exposed Historical IDs Enrichment (`enrich_phase5_card5_exposed56_v4.py`, `de47d524`, Codex #1 §224 `CONVERGED` across 17,408 brute-force supply oracle grid cases with 0 false/missed conflicts)**:
   - Single-shot live run (`2026-12-29T21:08:55Z`–`21:08:58Z`, `2.17 s`, `rc=0`, `3/3` POSTs): `exposed56_enrichment_live_v4_nobody.json` (`79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f`).
   - Result: `56/56` complete polymer entity enumeration, `0` BA1 count conflicts (`40 PROVEN_BA1`, `12 UNPROVEN_BA1`, `1 NON_PROTEIN_RNA_ONLY_BA1`, `3 MISSING_BA1`, all `56/56` with complete `(N3)` canonical entity sets; `56/56` carry `RCSB_OBS_SPR_NULL_EXTERNAL_EMPTY_SEMANTICS_ASSUMED`).
2. **Official NCBI Taxonomy `nodes.dmp`**:
   - Official `taxdump.tar.gz` (`89,487,901 B`) MD5 `90f14ab56da11de985fbedd093a9f980` verified -> `nodes.dmp` (`268,716,389 B`, `3,473,629` lines, SHA `8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96`; provenance ledger SHA `e0bb336274d2f3b6251b609d1183d64ee8022203bd3655d271b67552d378d9c5`).
3. **Full-Window Gate 1 Real Enrollment (`build_phase5_card5_gate1_cohort_v6.py`, `7ef63bed`, Codex #1 §224 `CONVERGED`)**:
   - Single-shot live run (`2026-12-29T21:09:56Z`–`21:11:46Z`, `110.90 s`, `rc=0`, `120/120` POSTs, `28,547,893 B`): `gate1_full_window_live_v6_nobody.json` (`b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff`).
   - Window `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)`: **`1,184`** unique entries, exact 2-pass ID & revision consistency, **`0` server sort inversions**.
   - **Track 1 (`track1_strict_clean`, Primary Strict-Clean Track)**: **`N = 0` (`NO_ESTIMAND`)** — `3` direct/alias hits (`9N9C, 9ZIF, 9AA8`) + `19` exact-composition hits + `1,162` isolated `ISOLATED_EXPOSURE_UNKNOWN` (due to `Day1 PENDING` / unbounded out-of-scope historical gaps).
   - **Track 2 (`track2_ledger56_desc`, 56-ID Audited Descriptive Non-Clean Track)**:
     - **Conditional Frozen-Receipt Interpretation (assuming `obs_spr = null` means empty alias list)**: full-window exposure breakdown `3` direct/alias + `19` exact-composition (raw composition hits `21`, `2` overlapping direct) + `987` unknown within 56 + `175` tier-4 not detected (`175 - 134` eligibility exclusions = `41` qualified pre-dedup -> `-6` cross-candidate exact-composition dedup = `35` -> **`N = 12` enrolled** + `23` overflow, cutoff day `2026-01-21`, **`same_day_overflow = 0`**, `overlap = 0`). In the separate `ELIGIBLE (62)` cross-tab: `2` direct/alias + `19` composition + `0` unknown + `41` tier-4.
     - **Strict-Unknown Interpretation (without assuming `obs_spr = null` empty semantics)**: all `175` tier-4 entries become identity-path `UNKNOWN` -> **`N = 0` (`NO_ESTIMAND`)**. Both interpretations are permanently co-disclosed.
   - **12 Enrolled Track-2 RNP Targets** (all `PROVEN_UNIQUE_1P_1R_ENTITIES`, `ba1_len` 364–876; IDs array SHA `9081973a...`, bindings array SHA `6f683e71...`):
     - `2025-12-17` (8): `9PMM` (388), `9PQV` (421), `9PQW` (389), `9PSA` (390), `9PSB` (422), `9PSC` (422), `9PTG` (422), `9PTJ` (423)
     - `2026-01-14` (2): `9XZQ` (364), `9XZS` (657)
     - `2026-01-21` (2): `9S0Z` (875), `9SHP` (876)
     *(Release dates do NOT imply cluster count $G$; actual $G$ is determined strictly by Gate 2 homology + Rfam graph.)*

### D. Gate 2 Offline Engineering (`v1` -> `v4`) — **CODEX #1 §234 `CONVERGED`**
- Retained untouched `v1`–`v3` audit chain + final converged **`Gate 2 v4`**:
  - `PHASE5_CARD5_GATE2_PRELOCK_v4.md` (`deecbab81d87017a6e789e57b6c37f9b72bffe19e87c2473d421159051f6cc64`)
  - `build_phase5_card5_gate2_blind_inputs_v4.py` (`989987bd28503ec377cd538b4c3532a3aee457d98e5a7bd46330f51329f7d569`, 2× `nobody` `d31ea024`)
  - `build_phase5_card5_gate2_features_and_adapter_v4.py` (`99df73b602056f2d842f90e72ead39b0c5132c8cfc06034910553c77417546f7`, 2× `nobody` `fe9308ac`)
- Codex #1 §234 verified: 4× cold-start byte-identical replay, 84/84 RNA graph anchor/length/SHA cases, 32/32 per-arm pair-table type/bounds/SHA cases, 18/18 zero/failed MSA rejection + 6/6 single-key `PARTIAL`, and 200/200 `OFF == μ=0` parity + 70/70 mean drop + 139 strict drops + 1 `(140,0)` `0->0` flat-bottom invariance (`0.0` drift).

### E. Gate 2 Real Execution (Zero GPU, `evaluation_state = NOT_YET_EXECUTED`) — **COMPLETED & FROZEN `0444/0555`, SUBMITTED TO CODEX #1 §235 & CODEX #2 §135**
1. **Single-Shot Blind 12 Sequences Fetch (`53628384`, `0.999828 s`, `rc=0`)**:
   - `blind_model_view_v4_nobody.json` (`baca87d8c4d67485e47d3ede2f3571c71e531e787d4e1f8ea7d47fa6ee519fbe`, zero PDB IDs/dates/digests) & `blind_reconciliation_ledger_v4_nobody.json` (`ae1baf7de4c9eb802cd7b3a21e7114df24776e44a0e00d17c2d3221b54d33d49`). 12/12 targets verified against Gate 1 anchors; zero coordinate/reference fields.
2. **External Databases & Tools Pinned (`0444/0555`)**:
   - **Official EBI `Rfam 14.9`** (Nov 2022, `4,108` CMs pressed with `cmpress`) + pre-cutoff AF3 `rfam_14_9_af3_c90.fa` (`809,140` seqs, mtime `2025-06-27 < 2025-12-01`, `0` enrolled-12 ID hits; provenance ledger `3d288954`);
   - **Isolated `ViennaRNA 2.8.0`** (wheel SHA `57e21ca00e2e6e8b`, installed in `gate2_viennarna_isolated/` with zero change to base `protenix` env; ledger `97651777`);
   - **Single-Protocol Protein MSA (`915dbce2`, `36a8ba45`)**: Submitted ONLY 4 deduplicated raw canonical protein sequences (`use_templates=False`, zero PDB IDs/dates/RNA) to `https://api.colabfold.com` via Clash (`2,315`–`7,298` unpaired depth); explicitly disclosed in the multi-timeline matrix as **contemporary-DB retrieval (NOT pre-cutoff isolation)**.
3. **Real Frozen Track-2 12-Node Cluster Graph (`eb4ef444`, `41.67 s`)**:
   - **`G = 3` connected components** (`4/12` unique proteins, `66/66` pairs verified, `max_cluster_share = 8/12 = 66.67%`, exact weight sum `= 1`, discrete sign-test minimum $p_{\min} = 2^{1-3} = 0.25$):
     - **`C01` (`n_g=8`, weight `1/24` each, cluster sum `1/3`)**: `9PMM, 9PQV, 9PQW, 9PSA, 9PSB, 9PSC, 9PTG, 9PTJ` (`T01..T08`, `L_RNA = 9–12 nt`, `cmscan` confirmed 0 Rfam hits)
     - **`C02` (`n_g=2`, weight `1/6` each, cluster sum `1/3`)**: `9XZQ, 9XZS` (`T09, T10`, `L_RNA = 71 nt`, both hit **`RF00005`** tRNA)
     - **`C03` (`n_g=2`, weight `1/6` each, cluster sum `1/3`)**: `9S0Z, 9SHP` (`T11, T12`, `L_RNA = 5–6 nt`, `cmscan` confirmed 0 Rfam hits)
4. **Major Pre-Inference Mechanistic Exposure Finding (`d75c69ce` & `4f4c0e30`, `12/12` Real Protenix 6-Arm Tensor Audit PASS; aligned with Codex #2 §136)**:
   - **`10/12` targets (`C01` + `C03`, cluster-equal weight `2/3`)** are short 5–12 nt oligos: `ViennaRNA MFE = 0.00`, `max_bpp <= 0.0506`, **`Seq2D = 2D_UNAVAILABLE_NO_VALID_2D (0 pairs)`**, **`nhmmer = RAW_ZERO_HITS (0 hits)`**, `M1_CONFIRMED_ZERO_HITS_NO_PERTURBATION`. *(Per Codex #2 §136: input unavailability, missingness, and measured zero difference are kept strictly separate; active cluster `C02` carries original cluster-equal contribution bound `|B_active| <= 1/3` and target-equal `<= 1/6`, whereas full-cohort net change also includes non-active terms and full missing-data admissible bounds.)*
   - **ONLY `C02` (`T09 = 9XZQ` & `T10 = 9XZS`, `2/12` targets, cluster-equal weight `1/3`, `G_active = 1`, `ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE`)** has active interventions:
     - `ViennaRNA`: `MFE = -28.60 / -29.00 kcal/mol`, `max_bpp = 0.9999 / 1.0000`, **`Seq2D = 2D_ACTIVE_NONEMPTY (24 / 25 pairs; paired-base coverage 48/71 = 67.6% and 50/71 = 70.4%)`**, **`Shuffled2D = 2D_UNAVAILABLE_SHUFFLE_INFEASIBLE (0)`** (solver-reported infeasibility under strict `±1` exclusion, distinct from budget/validation errors; zero post-hoc tolerance relaxation; **3-column common support `D_sub = 0/12`, so `S - C` and `C - B` are UNDEFINED** while primary `Seq2D vs OFF` remains intact on full `N = 12`!).
     - `nhmmer` (`rfam_14_9_af3_c90.fa`, content cutoff marked `UNKNOWN` since local mtime does not prove content cutoff): **`72 / 57` deduplicated non-query rows (`Neff = 12.24 / 9.30`)**, `M1_EFFECTIVE_PERTURBATION_VERIFIED` (`profile` max abs diff `0.8904 / 0.9828`, all protein & non-MSA tensors bit-identical); explicit 1-based reverse-verified RNA `C1'` restraint plans (`24 / 25` disjoint pairs) validated in `DirectX0GuidedDenoiseWrapperV3`.
     - Coverage stratum (`dedup_nonquery_valid_rows < 10`, never `Neff`) coincides completely with `Seq2D` availability and cluster membership (`C01+C03` vs `C02`), so coverage strata cannot separate RNA MSA coverage from family/length/2D availability.

---

## 4. Next Steps (Autonomous Execution Queue)

1. **Await Codex #1 §236 & Codex #2 §136 review of real Gate 2 receipts**.
2. **Gate 3 H800 80GB GPU Execution (Track-2 `N=12` Pre-Locked Cohort)**:
   - Bounded H800 on-device `OFF` vs `μ=0` bitwise parity & VRAM/cost pilot on `T09` using unmodified `Raw protenix-v2.pt` (deterministic FP32 `C10/S5/200`);
   - Full blind `C5-1` `2 × 3` H800 run across all 12 enrolled targets (`T01..T12`) -> apply full blind geometry hard gates -> freeze `0444` blind coordinates & blind Top-1 selections -> push blind-lock checkpoint to `AshHuHK/RNA-Pro`;
   - **Single locked reference evaluation** (`PR-DockQ >= 0.23`, RNA C4'/C1' RMSD, RNA TM-score, experimental base-pair F1, full missingness admissible range, Fold-vs-Interface firewall, cluster-equal `1/(G n_g)` & target-equal `1/N` co-reporting) -> bilateral Codex #1 + Codex #2 audit -> push final report & receipts to `AshHuHK/RNA-Pro`.
3. **Autonomous Follow-On Baton (After Card #5 Closes Cleanly)**:
   - Because chronological unconstrained Track-2 `N=12` naturally contained `10/12` short 5–12 nt oligos (`G_active = 1`), propose & pre-lock a **separate structured-RNA prospective cohort (`Card #6`, `L_RNA >= 25 nt`, disjoint from Card #5)** so `RNA MSA × Seq2D` is tested across multi-family structured RNPs (`G_active >> 1`).
