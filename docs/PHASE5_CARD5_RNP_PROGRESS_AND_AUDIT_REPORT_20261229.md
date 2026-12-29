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

### D. Gate 2 Offline Engineering Package `v1` — **FROZEN & SUBMITTED TO CODEX #1 §227**
- `PHASE5_CARD5_GATE2_PRELOCK_v1.md` (`d3c5e97b`), `build_phase5_card5_gate2_blind_inputs_v1.py` (`aa2a4986`, 2× `nobody` `ad5dab5e`), `build_phase5_card5_gate2_features_and_adapter_v1.py` (`d56bfa97`, 2× `nobody` `71832edc`, closing all 3 Codex #1 §210.2 adapter items + 6-arm single-switch tensor audit).

---

## 4. Next Steps (Autonomous Execution Queue)

1. **Codex #1 §228 offline convergence on Gate 2 `v1`** -> single-shot Clash fetch of blind canonical sequences for the 12 enrolled Track-2 IDs (verified against exact `composition_sig_sha256` & `total_ba1_len`).
2. **Freeze Gate 2 Offline Tools & Real Cluster Weights**: Official EBI `Rfam 14.9` (`Rfam.fa.gz` + `Rfam.cm.gz`), isolated `ViennaRNA` (`RNAfold -p` numerical `bpp()`), single-protocol ColabFold protein MSA (`use_templates=False`), `nhmmer` RNA MSA, `Seq2D` + `Shuffled2D`, and frozen rational cluster weights $w_i = 1/(G n_g)$ strictly BEFORE any GPU inference.
3. **Gate 3 H800 80GB GPU Execution**:
   - Bounded H800 `OFF` vs `μ=0` bitwise parity & cost pilot on unmodified `Raw protenix-v2.pt` (deterministic FP32);
   - Full blind `C5-1` `2 × 3` H800 matrix (`6 arms × 2 sets × S=5`, shared trunk per MSA row, identical noise tape across 2D arms) -> `0444` lock blind coordinates & blind Top-1 selections;
   - Single locked reference evaluation (`PR-DockQ >= 0.23`, full 9-cell missingness, `S-B / C-B / S-C`, Fold-vs-Interface firewall) -> bilateral Codex #1 + Codex #2 verification -> continuous push to `AshHuHK/RNA-Pro`.
