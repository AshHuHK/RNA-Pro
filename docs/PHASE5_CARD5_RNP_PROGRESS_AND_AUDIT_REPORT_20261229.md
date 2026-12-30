# Phase 5 Card #5 — RNP Direct-`x_0` RNA 2D & RNA MSA Autonomous Research Progress & Audit Report (2026-12-30)

> **Scope & Honesty Banner**:
> - **Current Evaluation Status**: **`LOCKED_EVALUATION_COMPLETED_ONCE` — BILATERALLY `CONVERGED` & CLOSED** (**Codex #1 §256 `CONVERGED`** + **Codex #2 §142 `CONVERGED`**; `n_evaluated = 12/12` targets, `480/480` slots, `520` native interface records, zero arithmetic discrepancies across independent recomputations).
> - **Official Bilateral-Converged Headline Conclusion** (verbatim §141/§142 wording):
>   > *Within the conditional Track-2 cohort (`N=12`, `G=3`; both Track 1 strict-clean and Track 2 strict-unknown have `N=0`), neither within-row `Seq2D (μ=0.1)` comparison increased primary delivery-inclusive binary passes (`2/12` across all 4 arms; target-equal `1/6`, cluster-equal `1/3`; `0` gains / `0` losses on all pairwise transitions; interactions `0`), with small continuous differences of mixed direction (no equivalence margin pre-specified, so true zero effect is not claimed). On the auxiliary unconstrained raw Top-1 binary endpoint (`Y_raw`), cross-row `M1 (RNA MSA)` added `1` newly passing target (`T09 = 9XZQ`, raw Top-1 `0.024672/0.018045 -> 0.389779/0.234455`; full cohort `10/12 -> 11/12`, `CE +1/6`, `TE +1/12`), which did not convert to a primary deliverable pass under the raw geometry gate and was accompanied by worsening in other metrics (raw `clashes<1.5Å` `+9.00` on `C02`, `BP F1` `-0.029007` on `20/120` defined slots).*
> - **Governance**: Strict 3-agent bilateral audit (`AGY` lead × `Codex #1` offline engineering/math/code audit × `Codex #2` written statistical/disclosure audit).
> - **Base Weights (Unmodified)**: `Raw protenix-v2.pt` (zero weight fine-tuning; deterministic FP32).
> - **Zero-Leakage Firewall**: Zero reference access during Gate 0–3B (`eval_state = NOT_YET_EXECUTED`); single locked `v4` reference evaluation executed ONLY after Codex #1 §252 / §254 convergence on frozen blind predictions (retaining `v3`'s separate pre-scoring `T01` download halt record `418297d8` intact).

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

### E. Gate 2 Real Execution & Supplemental Full-Key Audit (Zero GPU, `evaluation_state = NOT_YET_EXECUTED`) — **CODEX #1 §238 & CODEX #2 §138 `CONVERGED`**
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

- **Gate 2 Supplemental Full-Key Raw-Byte, Atom-Map & Delivery Manifest (`3240254b`, `b18b4e01`)**: Audited all `48/48` tensor keys raw-byte SHA/dtype/shape across all 12 targets (`0/48` changed on 10 zero-hit targets; ONLY the 8 allowed MSA keys changed on `T09/T10`; all `33` model-entry keys + `238` RNA `C1'` reverse mappings verified), locked explicit 25-file anonymized allowlist and pre-locked Gate 3 empty-plan execution policy (`480` executed slots + `240` `NOT_EXECUTED_CONTROL_UNAVAILABLE` `Shuffled2D` slots = `720` planned slots). Both **Codex #1 §238** and **Codex #2 §138** reached **`CONVERGED`**!

### F. Gate 3A H800 80GB On-Device Parity Pilot (`v1` -> `v2` -> `v3`, Strictly `x_raw` ONLY, `evaluation_state = NOT_YET_EXECUTED`)
- **Unmodified Base Model**: `Raw protenix-v2.pt` (`8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`), deterministic FP32 `C10/S5/200`, `TF32=False`, Math SDPA, `LAYERNORM_TYPE=torch`, `localrel_included_in_3b = False`.
- **`Gate 3A v2` (`4243845a`, CPU 2× `15be5699`, H800 T09 pilot `4807fd67`, external ledger `82c5548d`)** — **Codex #1 §242 ACCEPTED `T09/M0/u` 200/200 stepwise parity & CPU positive controls** (requesting 5 pre-batch hardening guards before full 12-target launch):
  - `off_vs_mu0_200step_exact_parity = 200/200` (`first_diff_step = None`, every `x_noisy`, `t_hat`, `x0_out`, CPU/CUDA RNG SHA, final coords `c5b7b0d9...`, and all 3 confidence logits tensors bit-identical);
  - `Seq2D (μ=0.1, 24 C1' pairs)`: active strictly steps `90..159` (`70/70`), `350/350` strict per-sample Cauchy energy drops, `0.0 Å` non-constrained atom drift, peak step `0.27468 Å`, final max atom Euclidean diff `2.163013 Å`, peak VRAM `11.084 GiB`;
  - `M1 vs M0` controlled full-row 10-cycle MSA tape identical across all 10 cycles (`zz_diff = 846.52`, `ss_diff = 480.50`).
- **`Gate 3A v3` (`68293918`, CPU 2× `0e5dde00`, H800 T09 pilot `b3909071`, external ledger `2e5f2185`)** — **CODEX #1 §244 `CONVERGED`** (Full Closure of All 5 §242 Pre-Batch Protections; ZERO change to model/sampling semantics; `v1`/`v2` untouched):
  1. Independent canonical 20-AA + 4-RNA CCD topology verifier (`OXT`/`OP3` terminal rules, consecutive `C-N`/`O3'-P` & endpoints, intra-residue bonds, duplicate/missing atom guards; `12/12` real blind targets verified `topology_complete = True` on CPU with locked `topology_sha256` digests);
  2. Read-only `BaseX0CaptureProbe` + FP64 cumulative guidance path length (`T09` live `overall_max_atom_cum_disp_A = 17.97459 Å`, `overall_mean_constrained_atom_cum_disp_A = 4.405577 Å`) strictly separating true pre-cap clipping (`[0, 350]` / `[0, 16800]`, `pre_cap_max = 0.27468 Å`) from near-cap realized, plus pre-`zip` vector validation & zero-plateau invariance;
  3. Full `.pt`/`.json` blind-lock cross-check (all 8 group SHAs + 40 per-sample slot SHAs + selection consistency) + atomic whole-target `COMMIT_{tid}.json` admission marker;
  4. Non-mutating derived trunk key snapshot (`m0 == m1 == ["d_lm", "pad_info", "relp", "v_lm"]`), `observed_cutoffs == [16384]*10`, 10-cycle protein `msa`/`deletion_value`/`has_deletion` parity, shared 3-input SHA checks, and independent 200-step RNG-only projection digest (`75b72897...`);
  5. Strict RFC 8259 JSON (`allow_nan=False`), unified `null` missingness, and exact `Errata v1.2` L33–39 disjoint status mapping (`1024`-case exhaustive verified: `781 / 32 / 211`), preserving `raw_unconstrained_top1_idx` when all 5 raw scores are finite.
  - **Bit-Identity Proof**: H800 `T09 v3` coordinates (`c5b7b0d9...` & `f488a3df...`) are **100% bit-identical** to untouched `v2` pilot `4807fd67`.

### G. Gate 3B Full 12-Target Blind `C5-1` & Independent Blind-Lock Audit `v2` — **COMPLETE & FROZEN (`0444/0555`, Zero Reference Access!)**
- **Gate 3B Full 12-Target H800 Blind Run (`68293918`, Pure `x_raw`, `localrel_included_in_3b = False`)**:
  - Executed as `nobody -I -B`, `CUDA_VISIBLE_DEVICES=0` (NVIDIA H800 80GB), `2026-12-29T23:18:20Z` -> `2026-12-30T01:49:20Z`, external wall `9059.892917 s` (`2h 31m 0s`, internal `9046.45 s`), `rc=0`.
  - Frozen outputs (`0444/0555`, zero PDB IDs/dates inside blind artifacts):
    - Master Blind Lock: `gate3_c5_1_blind_lock_v3_nobody.json` (`942,491 B`, SHA `63b21ad2757d1dffbb61cd1e9158099141d2bfbaff02776b1fbab71334790410`)
    - External Ledger: `live_gate3b_c5_1_blind_v3_external_ledger.json` (`10,168 B`, SHA `e64a498b70a3a383be18787a30090bda6f865529852207aae4a3ac743257e244`)
    - Run Log: `live_gate3b_c5_1_blind_v3_run.log` (`13,692 B`, SHA `4f302ebff28a051e283435ddc49a9b41e6612f89e6048adc459c3fc700b81d1c`)
  - Exact counts: `12/12` targets committed (`COMMIT_T01..T12.json`), **`96` executed groups (`480` slots)** + **`48` `NOT_EXECUTED_CONTROL_UNAVAILABLE` groups (`240` `Shuffled2D` slots)** = `720` planned slots.
- **Gate 3B Independent Blind-Lock Audit `v2` (`audit_phase5_card5_gate3b_blind_lock_v2.py`, `5e22f79b`, Codex #1 §248 ACCEPTED)** — **`ALL_GATE3B_BLIND_LOCK_AUDITS_V2_PASS = True`**:
  - Executed as `nobody -I -B`, `CUDA_VISIBLE_DEVICES=""`, external wall `1123.510763 s`, `rc=0`.
  - Frozen Receipt: `gate3b_independent_blind_lock_audit_v2_nobody.json` (`39,137 B`, SHA `6b97b092d4340baadb6e2581e07dae6f739d0e5306a34e615ab219bc37be16e8`); External Ledger (`1,377 B`, SHA `7b6ece826081915d191ed4e7f2bc1e119c3f520dff4e1bf9ea27f09267d17c0b`).
  - Verified: 5-way topology reconstruction & full 480-slot geometry/selection re-verification, `12/12` cross-row `M0/M1` protein MSA & step-RNG parity, `T09` batch-vs-pilot (`b3909071`) **100% bit-identical** (`m0_off_u` and `m0_seq2d_u`).
- **Pre-Unseal Blind Observations (`evaluation_state = NOT_YET_EXECUTED`, zero reference access)**:
  - **Raw `Protenix-v2` Geometry Feasibility Bottleneck**: Across all `480` raw executed slots (`x_raw` ONLY), only `40/480` (`8.3%`) satisfy the strict zero-break/zero-clash/zero-ring-piercing gate (`24/96` executed groups `SELECTED_PENDING_REF_EVAL`: `T01` `v`, `T07` `v`, `T11` `u/v`, `T12` `u/v`; `72/96` `NO_SOLUTION_ALL_5_INFEASIBLE`; failure modes: `380/480` intra-residue CCD bonds `> 2.2 Å`, `260/480` steric clashes `< 1.5 Å`, `65/480` ring piercings, `6/480` `O3'-P` breaks, `0/480` `C-N` breaks or chiral flips). Both `Y_prim` (delivery-inclusive) and `Y_raw` (`raw_unconstrained_top1`) + continuous `S=5` slot-matched contrasts will be co-reported in Gate 3C.
  - **Blind Agreement Between `M1 (RNA MSA)` & `Seq2D` on Active `C02` (`T09`, `T10`)**: `Seq2D` executed `70/70` active steps with zero clipping (`[0,350]`) and `0.0 Å` non-constrained drift. Under `M1 (RNA MSA ON)`, the mean constrained atom cumulative guidance path length dropped by **34% on `T09`** (`4.41/4.58 Å` -> `2.95/2.94 Å`) and **26% on `T10`** (`5.20/5.31 Å` -> `3.90/3.88 Å`), indicating the MSA-informed trunk places base-paired stems closer to canonical `[9.8, 11.4] Å` C1'-C1' distances before guidance!
- **Companion Full-Interface DockQ 2.1.3 Worker `v2`** (`dockq_card5_full_iface_worker_v2.py`, `c100a1f2`) & **Gate 3C Evaluators `v3` (`1d711d09`) -> `v4` (`c58e84e4`, 2× `db93848d`)** — **Codex #1 §250 / §252 / §254 `CONVERGED`**:
  - **Transparent Pre-Scoring Halt Disclosure (`v3`, `02:15:56Z–02:15:57Z`)**: First Gate 3C `v3` attempt fetched `T01=9PMM` and safely failed closed BEFORE scoring any prediction (`first_score_visible_utc = null`, `completed_tids = []`, frozen untouched at `gate3c_c5_1_global_single_exec_ledger.json` `418297d8`) because RCSB's `-assembly1.cif.gz` uses placeholder `_entry.id = "XXXX"`. `v4` (`c58e84e4`, Codex #1 §254 `CONVERGED`) added strict cross-file `_struct.title` + unique `_entity_poly` exact binding whenever `-assembly1.cif.gz` carries `XXXX`, and ran on fresh isolated `v4` paths.

### H. Gate 3C `v4` Single Locked Reference Evaluation (`PHASE5_CARD5_C5_1_LOCKED_ONCE_V4_20261230`) — **COMPLETE, FROZEN & BILATERALLY `CONVERGED` (Codex #1 §256 + Codex #2 §142)**
- **Execution Proof**: `2026-12-30T02:22:59Z` -> `02:26:55Z` (`fetch_started 02:23:01Z`, `first_ref_downloaded 02:23:02Z`, `first_score_visible 02:23:09Z`), external wall `236.030340 s` (internal `233.535 s`), `rc=0`, Clash proxy `http://127.0.0.1:7890` (prior `v3` pre-scoring `T01` download halt `02:15:56Z–02:15:57Z`, `first_score_visible_utc = null`, preserved separately as `418297d8`):
  - **Locked Report**: `gate3c_c5_1_locked_reference_evaluation_v4_root.json` (`2,274,150 B`, `0444`, SHA `b22a54252b0d6438ee355f77755bb0955be7bc89994e7705b19961efd0237e0f`)
  - **Global Single-Exec Ledger `v4`**: `gate3c_c5_1_global_single_exec_ledger_v4.json` (`1,670 B`, `0444`, SHA `455b88a691565792c1739bbf516603b4bd6909634506b8f0dbf4359f0facc065`, `state = COMPLETED_ONCE`, `completed_tids = [T01..T12]`)
  - **External Ledger `v4`**: `live_gate3c_c5_1_locked_eval_v4_external_ledger.json` (`2,452 B`, `0444`, SHA `9675b6fdf23eca044e3b78f18183dfdd0547d6c99600e9b0f7cf43a58bf72a82`)
- **Reference Verification**: `12/12` `native_self_check_ok = True`, `0` self anomalies, `0` unmapped polymer residues, `100%` `EXACT_FROM_LABEL_SEQ_ID`, `12/12` exact Gate 1 authoritative entry revision + `XXXX` title/entity_poly binding + bijective chain check, **`480/480` complete PR interfaces (`520` native interface records, `D = 1`, zero missing)** (`T10=9XZS` has 2 PR interfaces `['AB', 'AC']`; 11 others have `['AB']`).
- **Locked Binary Results (`Y_prim` Delivery-Inclusive vs `Y_raw` Raw Unconstrained Top-1 Aux; Dual-Weight Leave-One-Cluster-Out & Standalone Interaction Rows)**:
  | Endpoint & Contrast | Cluster-Equal `A` (`G=3`) | Target-Equal `A` (`N=12`) | `D` & Admissible Range (`CE` / `TE`) | 9-Cell (`00/01/10/11`, pairwise only) | Leave-One-Cluster-Out (`C01/C02/C03`: `CE` \| `TE`) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **`Y_prim` (Primary, pure `x_raw`) — All Executed Pairwise Contrasts** | **`0`** | **`0`** | `1`, `[0,0]` / `[0,0]` | `10 / 0 / 0 / 2` | `(0, 0, 0)` \| `(0, 0, 0)` |
  | **`Y_prim` Interaction `(M1_Seq2D-M1_OFF)-(M0_Seq2D-M0_OFF)`** | **`0`** | **`0`** | `D_all4=1`, `[0,0]` / `[0,0]` | *(diff-of-diffs; N/A)* | — |
  | **`Y_raw` (Aux, no geom gate) — `M0_Seq2D vs M0_OFF`** | **`0`** | **`0`** | `1`, `[0,0]` / `[0,0]` | `2 / 0 / 0 / 10` | `(0, 0, 0)` \| `(0, 0, 0)` |
  | **`Y_raw` (Aux) — `M1_Seq2D vs M1_OFF`** | **`0`** | **`0`** | `1`, `[0,0]` / `[0,0]` | `1 / 0 / 0 / 11` | `(0, 0, 0)` \| `(0, 0, 0)` |
  | **`Y_raw` (Aux) — `M1_OFF vs M0_OFF` & `M1_Seq2D vs M0_OFF`** | **`+1/6` (`+0.1667`)** | **`+1/12` (`+0.0833`)** | `1`, `[1/6,1/6]` / `[1/12,1/12]` | **`1 / 1 (T09) / 0 / 10`** | **`(1/4, 0, 1/4)` \| `(1/4, 0, 1/10)`** |
  | **`Y_raw` Interaction `(M1_Seq2D-M1_OFF)-(M0_Seq2D-M0_OFF)`** | **`0`** | **`0`** | `D_all4=1`, `[0,0]` / `[0,0]` | *(diff-of-diffs; N/A)* | — |
  - *Primary Delivery Breakdown*: Across all 4 arms, `2/12` pass (`T11, T12`, `CE 1/3`, `TE 1/6`), `2/12` pass on 1 set only (`T01 v`, `T07 v`, `u` infeasible), and `8/12` have both sets infeasible (`40/480` slots feasible, all `40/40` above `0.23`; `420/480` raw slots above `0.23`). Active subgroup `C02` (`T09, T10`) `Y_raw` `M1 vs M0`: original cohort contribution `CE +1/6` (`D=1/3`), `TE +1/12` (`D=1/6`); within-subgroup renormalized conditional mean `CE +1/2` (`D=1`), `TE +1/2` (`D=1`), `G_sub = 1`.
- **Locked Slot-Matched Continuous Results (`S=5 × 2 = 10` slots/target; Active `C02` = `20` slots across `T09=9XZQ` & `T10=9XZS`; `3D BP F1` defined ONLY on `20/120` slots, `UNDEFINED_ZERO_NATIVE_BP` on `100/120`)**:
  | Contrast (`C02` Active `n=20` Slots) | `PR-DockQ` (`imp/wor`) | `PR-Fnat` (target-eq) | `RNA C1' RMSD (Å)` | `RNA TM (C3')` | `3D BP F1` (`20/120` def) | `clashes<1.5Å` | Pairwise Concordance vs `PR-DockQ` (`C02` 20 slots) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`M0_Seq2D vs M0_OFF`** | `+0.000006` (`16/1`) | `+0.000000` | `+0.001926` (`3/17`) | `+0.000028` (`11/9`) | `+0.001765` (`1/0`) | `+0.05` (`2/4`) | Small mixed-sign diffs (no equivalence margin) |
  | **`M1_Seq2D vs M1_OFF`** | `-0.000024` (`9/10`) | `+0.000000` | `+0.002798` (`0/20`) | `-0.000041` (`7/13`) | `0.000000` (`0/0`) | `+0.15` (`2/4`) | Small mixed-sign diffs (8 slots `|ΔDQ|>3e-5`, max `1.18e-4`) |
  | **`M1_OFF vs M0_OFF`** | **`+0.168795` (`18/2`)** | **`+0.171818` (`10/0`)** | **`-3.1982` (`19/1`)** | **`+0.060368` (`19/1`)** | `-0.029007` (`7/13`) | `+9.00` (`6/14`) | **Each pair (`TM`, `C1'`, `C4'` vs `DQ`) individually `17/20` both-imp (`0` both-wor); 3-way intersection `16/20`** |
  - *Full-Cohort Weighting & Selected-Top1 Note*: Full 120-slot `M1_OFF vs M0_OFF` `ΔPR-DockQ`: target-equal **`+0.028133`**, cluster-equal **`+0.056265`** (`30`-interface unweighted `ΔFnat` on `C02` = `+0.114545`); raw unconstrained Top-1 (24 sets) target-equal `+0.024441`; geometry-filtered common deliverable 6 sets `0` (`0` comparable active `C02` sets).
  - **Per-Target Active `C02` Breakdown**:
    - **`T09 (9XZQ, 2026-01-14, 1 iface AB)`**: `M0_OFF` raw Top-1 `0.024672 / 0.018045` (5-slot mean `0.0208 / 0.0169`, `C1' RMSD 7.58 / 7.75 Å`); **`M1_OFF` raw Top-1 `0.389779 / 0.234455`** (`M1_Seq2D` `0.389692 / 0.234437`; `10/10` slots `>= 0.23`, 5-slot mean `0.3406 / 0.3517`, `C1' RMSD 3.73 / 3.68 Å`, `RNA TM 0.458 / 0.452 -> 0.526 / 0.522`, `BP F1 0.811 / 0.795 -> 0.821 / 0.821`; `0/10` raw geometry feasible).
    - **`T10 (9XZS, 2026-01-14, 2 ifaces AB/AC)`**: `M1_OFF` lowered `RNA C1' RMSD` `6.31 / 6.53 -> 4.05 / 3.92 Å` (`RNA TM 0.423 / 0.403 -> 0.455 / 0.474`), while complex `fnat` remained `0` on both interfaces (`PR-DockQ` `0.024 / 0.020 -> 0.030 / 0.035`), `BP F1` decreased `0.938 / 0.963 -> 0.872 / 0.878`, and raw clashes rose `21.4 -> 36.0`.
  - **Non-Active `10/12` Targets (`C01 + C03`)**: `C01` (`9PMM..9PTJ`) had `rawTop1 DQ = 0.48–0.79` (`8/8` `Y_raw = 1`, `0/8` `Y_prim = 1`); `C03` (`9S0Z, 9SHP`) had `rawTop1 DQ = 0.73–0.84` (`2/2` `Y_raw = 1`, `2/2` `Y_prim = 1`).
  - **Mechanistic Boundary**: `Seq2D` executed 70 active steps, yet end-state metrics showed no binary gain and very small mixed-sign continuous changes; baseline high `BP F1` (`0.80–0.96`) and the 40 unguided final steps are observed conditions, while late-step washout remains an untested hypothesis rather than a proven causal mechanism.
- **Permanent Cohort & Inference Caveats**: Track 1 strict-clean `N=0`; Track 2 strict-unknown `N=0`; Track 2 conditional `N=12, G=3` (theoretical sign-test floor `p_min=0.25` only if 3 independent non-zero fair signs; here `0` non-zero clusters for primary within-row and `1` for auxiliary cross-row); active `G_active = 1` (`ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE`, 20 slots are not 20 independent targets); `Shuffled2D` `D_sub = 0/12` (`S-C`/`C-B` unestimable); protein MSA contemporary-DB fixed background; `rfam_14_9_af3_c90.fa` content cutoff `UNKNOWN`.

---

## 4. Next Steps (Autonomous Execution Queue — Card #5 CLOSED, Launching Card #6!)

1. **Phase 5 Card #5 — CLOSED (`Codex #1 §256 CONVERGED` + `Codex #2 §142 CONVERGED`)**.
2. **Autonomous Follow-On Baton — Phase 5 Card #6 (LAUNCHING NOW)**:
   - **Motivation from Card #5**: (a) `M1 (RNA MSA)` yielded a single-cluster auxiliary rescue on `9XZQ` (`0.02 -> 0.39/0.2345`) and `-3.20 Å` RNA folding gain on `C02`, but Card #5 had only **`G_active = 1`** (`RF00005` tRNA); (b) raw `Protenix-v2` geometry failures rejected `9/11` raw passes (`Y_prim = 2/12` vs `Y_raw = 11/12`).
   - **Card #6 Dual Thrust**: (1) Scout & pre-lock a **prospective structured-RNA multi-family RNP cohort (`L_RNA >= 25 nt`, strictly disjoint from Card #5's 12 IDs, targeting `G_active >= 4`)**; (2) Pre-lock **blind `LocalRel` physical safety-valve** (local clash + CCD covalent bond repair, zero reference access) alongside **RNA MSA (`nhmmer` / `cmsearch`)** so RNA MSA improvements convert cleanly into **deliverable `Y_prim` passes** across multiple independent RNA families!
