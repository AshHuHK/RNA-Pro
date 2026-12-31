# Phase 5 Card #2B Stage-1 Report — Simulated Sparse Distance-Information Recovery (Dev Calibration)

> **Evidentiary Label (Locked Pre-Run)**: *Simulated Sparse Distance-Information Recovery (Dev Calibration on `n = 3` Already-Exposed Zero-Point RNP Targets: `9N9C`, `8ZQ9`, `8CBO`) — NOT Real Wet-Lab Validation, NOT Uninformed Blind Test. Stage-2 Prospective Validation Remains Strictly Deferred (`gate_passed = False`).*
> **Gate Definition Version & Date**: 2026-12-28 locked v5 definition (`eval_phase5_card2b_stage1.py`, SHA-256 `8965fba99555f8ac99bd458750ca9bc61b4e6b96e6d54b1afb93d97511e20c4a`) — requires `3/3` completeness across all 5 primary contrasts (`Base_U`, `PermNull`, `Terminal_Opt`, `Rerank_FixedPool`, `Rerank_EqualCost`) on both `Fnat_unrestrained` (pooled `common ±2`) and `DockQ`, exact rational (`Fraction`) strict `> 0` signs, and target-level `P1 ∧ P2` dual-set `v2` pass (`added >= 1, lost == 0, missing == 0`) on primary arm `W_early_Clean_fixedTop1`.

---

## 1. Executive Verdict

**Stage-1 Dev Gate: FAILED (`gate_passed = False`).**

1. **Zero rescue under the locked Stage-1 schedule**: Across all 3 exposed zero-point RNP targets (`9N9C`, `8ZQ9`, `8CBO`) and all 12/12 `(target × set × packet)` cells (`0` missing across all 5 primary contrasts on both `Fnat_unrestrained` and `DockQ`), intact `0..199` sparse-distance VJP guidance with `VJP_BUDGET = 0.08`, `VJP_RMS_FLOOR = 0.01`, and 16 even steps (`W_early = 90..120`, `W_mid = 122..152`) **did not rescue any target**:
   - `targets_uv_pos_vs_base_and_permnull`: **`[]` (`0 / 3`)**
   - `W_early_Clean_vs_Base_U` (fixed Top-1): macro `ΔFnat_unres = -0.01076` (`-589/54750`), macro `ΔDockQ = -0.00024`
   - `W_early_Clean_vs_PermNull` (fixed Top-1): macro `ΔFnat_unres = -0.00948` (`-35993/3796000`), macro `ΔDockQ = -0.00020`
   - `W_early_Clean_vs_Terminal_Opt` (fixed Top-1): macro `ΔFnat_unres = -0.02205` (`-99751/4524000`), macro `ΔDockQ = -0.01070`
   - `W_early_Clean_Huber_vs_Rerank_EqualCost` (`k_eq = 1`, `S = 5`, identical to `Rerank_FixedPool` on `64/64` set-packets): macro `ΔFnat_unres = -0.00061` (`-6103/10074000`), macro `ΔDockQ = +0.00463`
   - `W_early_Clean_Huber_vs_Rerank_OverspendSens` (`k_over = 2`, `S = 10` on `64/64`): macro `ΔFnat_unres = +0.02686` (`2345279/87308000`, `uv+ = 0/3`), macro `ΔDockQ = +0.00545`
   - Dual-set `v1` and `v2` pass gates (`P1 ∧ P2` vs `Base_U`): **`0` added, `0` lost, `0` missing** across primary `W_early_Clean_fixedTop1` AND all 9 auxiliary arms (`0/3` pass everywhere; max `W_early` Clean DockQ across all 60 structures was `0.0407`).
2. **Primary Quantitative Root Cause (VJP Trajectory Autopsy — Confirmed Directly from Blind Lock Logs)**:
   - **~10× Step-Size Choking by All-Atom `g_rms` vs `VJP_RMS_FLOOR = 0.01`**: The `K = 5` sparse distance potential touches only ~10 atoms out of `8,016–10,807` atoms (`~0.1%`). Normalizing `dx` by **all-atom** `g_rms = sqrt(mean_N ||g_i||^2)` shrinks `g_rms` by `~1/sqrt(N)` down to **`0.0006–0.0018`** across all 24 Clean trajectories (`6×–17×` below `VJP_RMS_FLOOR = 0.01`).
   - Consequently, `scale = (0.08 * t_hat) / sqrt(g_rms^2 + 0.01^2)` was choked to **6%–15%** of the trust-region budget (`saturated_frac = 0.000` on all `1,024` early + `1,024` mid steps!). Total cumulative displacement was only `5.5–12.2 Å` in `W_early` and `1.6–2.8 Å` in `W_mid` against initial restraint violations of `50–90 Å`.
   - **Measured proof of under-excitation**: Mean Clean input restraint satisfaction (`<= 18.0 Å`) was only **`16.7%` in `W_early_fix`** and **`15.0%` in `W_mid_fix`** vs **`11.7%` in unguided `Base_U`** (<1 of 5 restraints satisfied!). By contrast, `Terminal_Opt` reached **`88.3%` (`fixedTop1`) / `95.0%` (`huberTop1`)** satisfaction. Thus Stage-1 failed to actually enforce the sparse restraints inside diffusion (especially on largest target `8CBO`, where `g_rms = 0.0006` left `W_early_Clean_vs_Base_U` `ΔFnat = 0.00000` on all 4 cells).
3. **Secondary Structural Diagnosis (`Terminal_Opt` Contrast — Dual Warning)**:
   - Even when `Terminal_Opt` satisfied `80%–100%` of true Clean restraints (`L = 0.00–2.74`):
     - Its atom-wise elastic phase severely damaged covalent geometry (`51/64` C–N breaks, `48/64` O3'–P breaks, `56/64` protein chiral flips, `58/64` RNA chiral flips), whereas `Base_U`, `W_early`, and `W_mid` kept covalent geometry clean (`0/64` breaks, `0–1/64` chiral flips, `0/64` `<1.5 Å` clashes on fixed Top-1).
     - On **`8CBO`** (`tRNA`), `Terminal_Opt` (Clean) recovered `uF = 0.2759` (`u:P2`) and `0.3103` (`v:P2`) from `0.0000` (`DockQ` doubled `0.025–0.032 -> 0.050–0.056`, max `0.0710`), while `PermNull Terminal_Opt` stayed at `uF = 0.0000, DockQ = 0.0156–0.0172`.
     - On **`9N9C`** and **`8ZQ9`** (zero RNA MSA), satisfying `5/5` Clean crosslinks rigidly/elastically still yielded `DockQ = 0.0082–0.0291` and `uF = 0.0000–0.0720`, showing that moving an already misfolded RNA post-hoc cannot rescue the interface; whether **properly excited** diffusion-time TFG (fixing the sparse-gradient normalization bottleneck without breaking geometry) can co-fold/re-dock remains an untested hypothesis for a Stage-1b diagnostic iteration.
4. **Stage-2 Policy**: Stage-2 prospective validation and sealed `late` (`>= 2025-07-01`) remain **strictly closed and untouched**.

---

## 2. Provenance, Execution Record & Input-Contract Verification

### 2.1 Immutable File SHA-256 Registry
| Artifact | Path (under `RFM_rnp_exec/` or `RFM_discuss/`) | SHA-256 |
|---|---|---|
| Runner (blind GPU, `nobody`) | `phase5_card2b_sparse_tfg/run_phase5_card2b_stage1.py` | `334a8266d1cdb0727021f814c9f36cffd7b29fefceae5d86684455308dc61952` |
| Distance Ops | `phase5_card2b_sparse_tfg/sparse_dist_ops.py` | `65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba` |
| Packet Builder | `phase5_card2b_sparse_tfg/build_stage1_packets.py` | `a7f9fc7825ae48e0c3bd78b6756ef9bbc6af5358e8d7d3e1e2209349fa088f53` |
| Public Summary | `phase5_card2b_sparse_tfg/stage1_public_packet_summary.json` | `28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3` |
| Sealed Manifest (anchored) | `phase5_card2b_sparse_tfg/eval_sealed_2b/stage1_sealed_manifest.json` | `4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b` |
| Frozen Evaluator v5 (`0444`) | `phase5_card2b_sparse_tfg/eval_phase5_card2b_stage1.py` | `8965fba99555f8ac99bd458750ca9bc61b4e6b96e6d54b1afb93d97511e20c4a` |
| Blind Lock (`0444`) | `phase5_card2b_sparse_tfg/stage1_run_locked/stage1_blind_lock.json` | `f7ebe4d6b42d6ae3b9ed9dd39a11ac06b59e3dc787c413e34759d1c8d87bd867` |
| GPU External Wallclock (`0444`) | `phase5_card2b_sparse_tfg/stage1_run_locked/external_wallclock.log` | `ac011bb9ff30a187d7efd836ef5aba03e87fb19a9d3a8ed4f332a12b26c5b149` |
| Nobody Pre-Unblind Check (`0444`) | `phase5_card2b_sparse_tfg/stage1_run_locked/pre_unblind_check_nobody.json` | `07a0647d2da0e54c5b04c259e25bd65b54acb0f5321f9676d279ebcad6713fbe` |
| Nobody Arith+Loss Check (`0444`) | `phase5_card2b_sparse_tfg/stage1_run_locked/pre_unblind_arith_and_loss_check_nobody.json` | `0ba27f05348cb5f2f8db7de930d6352a09f5b620f500fdc59bb2e47c7a24b053` |
| **Locked Eval Report JSON (`0444`)** | `phase5_card2b_sparse_tfg/stage1_run_locked/stage1_eval_report.json` | **`0d80ced6a19f85e0d896c4cbb7d5fa7a906765d5c87b190bba4003a11f968aeb`** |
| Root Eval Log (`0444`) | `phase5_card2b_sparse_tfg/stage1_run_locked/eval_root.log` | `5170da82dee8da95b76c06bf9c13772bad6142b069b6eee3460c7707710a3ebd` |
| Root Eval Wallclock (`0444`) | `phase5_card2b_sparse_tfg/stage1_run_locked/eval_root_wallclock.log` | `629112dd3a2698473a350bd1ad3b4b3bfa4f94cfc682baa81840ecfe08155dba` |

- **External Auxiliary Dependencies Verified**: `phase4b_bound_worker.py` (`0313af9f...`), `eval_stage_a_gate_only.py` (`e024827f...`), `eval_cond4c_9zif.py` (`7866e9e9...`), `phase4_regression_tests.py` (`35661cc0...`), `local_em_ops.py` (`9d17573b...`), `p5_2b_lock_arithmetic.py` (`9bb46a17...`), Base checkpoint `protenix-v2.pt` (`8f931f97...`).
- **Execution Wallclock**:
  - Blind GPU run (`nobody`, UID 65534): `2026-12-28T12:48:38Z -> 22:47:48Z`, `NOBODY_RC=0`, `NOBODY_EXT_S = 35,950.77 s` (`9N9C = 9,772.73 s`, `8ZQ9 = 11,224.67 s`, `8CBO = 14,878.17 s`; sum `35,875.57 s`, outer wrapper/init diff `75.20 s` included in total external cost). Peak reserved VRAM: `9N9C 16.957 GiB`, `8ZQ9 42.670 GiB`, `8CBO 47.363 GiB` (of `79.096 GiB`).
  - Per-packet marginal timing ratio (`W_early` marginal time / chunk-1 `Base_U` + rerank cumulative time, per Codex #1 §71 exact verification across all 64 set-packets): **min `1.111928×`, median `1.202073×`, max `1.228117×`** (chunk-1 left `>= 12.937 s` headroom; chunk-2 exceeded budget by `>= 80.921 s`).
  - Single locked root evaluation (`EVAL_RC=0`): `2026-12-28T22:51:41Z -> 23:26:43Z`, internal `wall = 2,098.48 s`, external `EVAL_EXT_S = 2,101.97 s`.

### 2.2 Empirical Verification of Input Contracts & Evaluation Hygiene (Codex #1 §71 & Codex #2 §67/§68)
1. **Pre-Unblinding Blind Integrity**: `PRE_UNBLIND_PASS = true`; `verify_lock(lock) = 256/256`; `2,240/2,240` recomputed `RelV2` Huber losses matched lock with `max_abs_diff = 0.0`; all 6 `(target, set)` 200-step `TFG_Zero` max step parity diffs were `0.0`; `0` non-finite samples and `0` VJP fallbacks across all 2,048 guided steps.
2. **Exact Denominator Agreement vs `stage1_public_packet_summary.json` (6/6 Match)**:
   - `9N9C`: `P1` `pm2 = {'A:C': 72, 'B:C': 20}`, `pm4 = {'A:C': 27, 'B:C': 3}`; `P2` `pm2 = {'A:C': 115, 'B:C': 10}`, `pm4 = {'A:C': 73, 'B:C': 6}`.
   - `8ZQ9`: `P1` `pm2 = {'B:A': 104}`, `pm4 = {'B:A': 55}`; `P2` `pm2 = {'B:A': 73}`, `pm4 = {'B:A': 28}`.
   - `8CBO`: `P1` `pm2 = {'C:F': 0, 'D:F': 0, 'E:F': 25}`, `pm4 = {'C:F': 0, 'D:F': 0, 'E:F': 9}`; `P2` `pm2 = {'C:F': 2, 'D:F': 0, 'E:F': 27}`, `pm4 = {'C:F': 0, 'D:F': 0, 'E:F': 16}`.
3. **Complete Within-Entity Chain Maps & PR Interface Coverage**:
   - Native and predicted entity copy counts matched identically on all 3 targets (`9N9C: 2+1`, `8ZQ9: 1+1`, `8CBO: 4+1+1`).
   - Across all **832 / 832** evaluated Top-1 records: `532` `complete_dockq_exact_match`, `300` `complete_dockq_copy_swap_vs_contact`, **`0`** incomplete / missing / cross-entity / non-bijective / non-finite-DockQ records.
   - Official `BOUND_WORKER` PR interface key coverage was **100% uniform** across all Top-1s and all `Base_U` 5-sample sets: `9N9C ('A:c', 'B:c')` (`312/312`, `120/120`), `8ZQ9 ('A:B',)` (`312/312`, `120/120`), `8CBO ('C:T', 'D:T', 'E:T')` (`208/208`, `80/80`).
4. **Shared Baseline & Equal-Cost Disclosure**:
   - `shared_base_P1_P2_verified = {'u': True, 'v': True}` on all 3 targets (all non-empty, finite `DockQ`, non-None `v1/v2`).
   - Because `k_eq_chunks = 1 (S=5)` on **64/64** set-packets (`k_overspend_sens_chunks = 2, S=10` on **64/64**), `Rerank_EqualCost` and `Rerank_FixedPool` matched identically on **64/64** set-packets (`0` mismatches). Both columns are reported per pre-locked schema, with explicit caveat that they share the identical `S=5` evidence and do not independently test expanded-pool reranking (which is probed only via the overspending `S=10` sensitivity column).

---

## 3. Pre-Locked Stage-1 Results

### 3.1 Macro Summary Across All 13 Pre-Locked Contrasts (`n = 3` Targets, `12/12` Cells Complete, `0` Missing)

| Contrast | Complete `ΔFnat_unres` (common ±2) | Exact `Fraction` | `u&v > 0` Targets | Complete `ΔDockQ` | Role |
|---|---:|---:|:---:|---:|---|
| **`W_early_Clean_vs_Base_U`** | `-0.01076` | `-589/54750` | `0 / 3` | `-0.00024` | Primary #1 (Gate) |
| **`W_early_Clean_vs_PermNull`** | `-0.00948` | `-35993/3796000` | `0 / 3` | `-0.00020` | Primary #2 (Gate) |
| **`W_early_Clean_vs_Terminal_Opt`** | `-0.02205` | `-99751/4524000` | `0 / 3` | `-0.01070` | Primary #3 (Gate) |
| **`W_early_Clean_Huber_vs_Rerank_FixedPool`** | `-0.00061` | `-6103/10074000` | `0 / 3` | `+0.00463` | Primary #4 (Gate completeness) |
| **`W_early_Clean_Huber_vs_Rerank_EqualCost`** *(S=5, =FixedPool)* | `-0.00061` | `-6103/10074000` | `0 / 3` | `+0.00463` | Primary #5 (Gate) |
| `W_early_Clean_Huber_vs_Rerank_OverspendSens` *(S=10)* | `+0.02686` | `2345279/87308000` | `0 / 3` | `+0.00545` | Overspend sensitivity |
| `W_early_Clean_NativeTop1_vs_Base_U` | `-0.00847` | `-232/27375` | `0 / 3` | `-0.00076` | Selector sensitivity |
| `W_mid_Clean_vs_Base_U` | `+0.00114` | `1/876` | `0 / 3` | `+0.00030` | Window sensitivity |
| `W_mid_Clean_vs_W_early_Clean` | `+0.01190` | `1303/109500` | `1 / 3` (`9N9C`) | `+0.00054` | Window contrast |
| `W_early_Clean_vs_Drop1` | `-0.01252` | `-47537/3796000` | `0 / 3` | `-0.00095` | Drop1 robustness |
| `W_early_Contam20_vs_Drop1` | `+0.00114` | `1/876` | `0 / 3` | `-0.00073` | Contam20 vs Drop1 |
| `W_early_Contam20_vs_Base_U` | `+0.00291` | `11033/3796000` | `1 / 3` (`8ZQ9`) | `-0.00002` | Contam20 vs Base |
| `W_early_Contam20_vs_PermNull` | `+0.00418` | `229/54750` | `1 / 3` (`8ZQ9`) | `+0.00001` | Contam20 vs PermNull |

### 3.2 Per-Target Primary Contrasts & Secondary Estimators (`common ±2`, `common ±4`, `spatial 8 Å`, `primary_iface`, `common_defined_iface_equal`, `DockQ`)

| Target (Baseline `Base_U` fixTop1 `u/v` Q) | Contrast | `dF (u / v)` | `dF (uv)` | `prim_if` | `comm_if_eq` | `±4` | `spatial 8 Å` | `ΔDockQ (uv)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`9N9C`** (`0.0199 / 0.0206`, max10 `0.0209`) | `W_early vs Base_U` | `-0.0160 / -0.0280` | `-0.02200` | `-0.02391` | `-0.01196` | `-0.01266` | `-0.02243` | `-0.00207` |
| | `W_early vs PermNull` | `-0.0200 / -0.0280` | `-0.02400` | `-0.02609` | `-0.01304` | `-0.01582` | `-0.02661` | `-0.00227` |
| | `W_early vs Terminal_Opt` | `-0.0120 / -0.0320` | `-0.02200` | `-0.02174` | `-0.02337` | `-0.03165` | `-0.02479` | `-0.00144` |
| | `Huber vs EqCost(S5)=FP` | `+0.0609 / -0.0040` | `+0.02846` | `+0.03560` | `+0.01780` | `+0.02700` | `+0.03431` | `+0.01170` |
| | `Huber vs OverS(S10)` | `+0.0609 / -0.0040` | `+0.02846` | `+0.03560` | `+0.01780` | `+0.02700` | `+0.02723` | `+0.01026` |
| **`8ZQ9`** (`0.0115 / 0.0118`, max10 `0.0171`) | `W_early vs Base_U` | `+0.0000 / -0.0205` | `-0.01027` | `-0.01027` | `-0.01027` | `-0.00893` | `-0.01003` | `+0.00087` |
| | `W_early vs PermNull` | `+0.0048 / -0.0137` | `-0.00445` | `-0.00445` | `-0.00445` | `+0.00000` | `-0.01016` | `+0.00128` |
| | `W_early vs Terminal_Opt` | `+0.0048 / +0.0000` | `+0.00240` | `+0.00240` | `+0.00240` | `+0.00000` | `-0.00755` | `-0.00781` |
| | `Huber vs EqCost(S5)=FP` | `+0.0000 / -0.0205` | `-0.01027` | `-0.01027` | `-0.01027` | `-0.00893` | `-0.00743` | `+0.00135` |
| | `Huber vs OverS(S10)` | `+0.0048 / -0.0205` | `-0.00787` | `-0.00787` | `-0.00787` | `-0.00893` | `-0.00482` | `+0.00183` |
| **`8CBO`** (`0.0316 / 0.0247`, max10 `0.0323`) | `W_early vs Base_U` | `+0.0000 / +0.0000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00048` |
| | `W_early vs PermNull` | `+0.0000 / +0.0000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00039` |
| | `W_early vs Terminal_Opt` | `+0.0021 / -0.0952` | `-0.04655` | `-0.05741` | `-0.05741` | `+0.19618` | `-0.05697` | `-0.02284` |
| | `Huber vs EqCost(S5)=FP` | `+0.0000 / -0.0400` | `-0.02000` | `-0.02000` | `-0.02000` | `+0.00000` | `+0.01429` | `+0.00085` |
| | `Huber vs OverS(S10)` | `+0.0000 / +0.1200` | `+0.06000` | `+0.06000` | `+0.06000` | `+0.13889` | `+0.06620` | `+0.00426` |

- **All-5 Same-Index Paired Summary (`Clean` vs `Base_U`, 20 structures per target)**:
  - `9N9C`: `W_early` meanQ `0.0176` (max `0.0407`, `ΔQ = +0.00203`, `ΔF = +0.00089`); `W_mid` meanQ `0.0157` (`ΔQ = +0.00016`, `ΔF = -0.00040`); `Terminal_Opt` meanQ `0.0223` (max `0.0437`, `ΔQ = +0.00671`, `ΔF = +0.00698`).
  - `8ZQ9`: `W_early` meanQ `0.0137` (max `0.0230`, `ΔQ = +0.00282`, `ΔF = +0.00474`); `W_mid` meanQ `0.0115` (`ΔQ = +0.00059`, `ΔF = +0.00178`); `Terminal_Opt` meanQ `0.0150` (max `0.0275`, `ΔQ = +0.00415`, `ΔF = -0.00548`).
  - `8CBO`: `W_early` meanQ `0.0307` (max `0.0323`, `ΔQ = +0.00034`, `ΔF = -0.00200`); `W_mid` meanQ `0.0308` (`ΔQ = +0.00047`, `ΔF = +0.00200`); `Terminal_Opt` meanQ `0.0508` (max `0.0710`, `ΔQ = +0.02046`, `ΔF = -0.01917`).
- **2×2 RNA 2D Proxy Interaction (`union_2x2_endpoints_by_entity`, 4-cell same-digest verified on all slots)**:
  - `9N9C` (`status="ok"`): `u = 0.0` (`0/1`), `v = +0.02459` (`3/122`, driven by `3/61` on `v:P1 Both` vs `0` on other cells).
  - `8ZQ9` (`status="ok"`): `u = +0.00241` (`17/7068`), `v = +0.03707` (`131/3534`, baseline noise level `0–3/76`).
  - `8CBO`: `status = "not_applicable"`.
  - No meaningful 2×2 rescue because neither crosslink nor RNA 2D proxy restraints overcame the all-atom `g_rms` choking.

### 3.3 Restraint Satisfaction, `PermNull` Separation, Geometry & Chirality Audit

1. **Input Restraint Satisfaction (`<= 18.0 Å`, Mean over 12 `Clean` or `PermNull` Cells)**:
   - `Base_U` (on Clean): **`11.7%`** (`0.00–0.20`) | `EqCost_S5`: `10.0%` | `OverS_S10`: `13.3%`
   - `Clean W_early` (`fixedTop1` / `huberTop1`): **`16.7%` / `21.7%`** (max `0.40` — `< 1.1 / 5` restraints satisfied!)
   - `Clean W_mid` (`fixedTop1` / `huberTop1`): **`15.0%` / `11.7%`**
   - `Clean Terminal_Opt` (`fixedTop1` / `huberTop1`): **`88.3%` / `95.0%`** (min `0.80` on fixedTop1!)
   - **Native accidental satisfaction of `PermNull` (`<= 18 Å`, per `stage1_public_packet_summary.json`, denom = 5)**: `9N9C P1/P2 = 0/5, 1/5`; `8ZQ9 P1/P2 = 2/5, 1/5`; `8CBO P1/P2 = 2/5, 2/5` (mean `26.7%`).
   - **Predicted `PermNull` satisfaction (own PermNull vs accidental Clean)**:
     - `PermNull W_early`: own **`16.7%`**, accidental Clean **`13.3%`**
     - `PermNull W_mid`: own **`21.7%`**, accidental Clean **`13.3%`**
     - `PermNull Terminal_Opt`: own **`88.3%`**, accidental Clean **`15.0%`**
2. **Geometry by Mode (Across All 64 Set-Packets Each)**:
   - `Base_U`: `brk_cn=0, brk_op=0, ch_p=0, ch_r=0, pierce=0, cl15=0, newSN>0=12/64`
   - `W_early` (`fixedTop1` / `huberTop1`): `brk_cn=0/0, brk_op=0/0, ch_p=1/0, ch_r=0/0, pierce=0/0, cl15=0/2, newSN>0=34/43`
   - `W_mid` (`fixedTop1` / `huberTop1`): `brk_cn=0/0, brk_op=0/0, ch_p=0/0, ch_r=0/0, pierce=1/1, cl15=0/0, newSN>0=18/31`
   - `Terminal_Opt` (`fixedTop1` / `huberTop1`): **`brk_cn=51/52, brk_op=48/46, ch_p=56/54, ch_r=58/59, pierce=1/2, cl15=0/0, newSN>0=33/36`** (severe covalent & chiral breakdown during elastic post-hoc deformation).
3. **Chirality Mirror Diagnostic**: `mirror_preferred = True` occurred exclusively on **`8ZQ9`** (`Base_U 12/24`, `EqCost_S5 13/24`, `W_mid 10/24`, `W_early 2/24`, `Terminal_Opt 2/24`) — consistent with severely misfolded global RNA topology on `8ZQ9` (`Base_U Q = 0.0117`), `0` on `9N9C` and `8CBO`.

---

## 4. Mechanistic VJP Autopsy & Implications for Next Step

| Target (`N_atoms`) | Window | Mean `g_rms` (all-atom) | `g_rms / rms_floor(0.01)` | `sat_frac` | Sum `applied_dx_rms` (16 steps) | `BaseL -> finalRel` (typical Clean) |
|---|---|---:|---:|---:|---:|---:|
| `9N9C` (`8,016`) | `W_early` | `0.0008–0.0012` | `0.08–0.12` | `0.000` | `8.1–12.2 Å` | `69.9 -> 69.8`, `67.7 -> 14.0` |
| `9N9C` (`8,016`) | `W_mid` | `0.0015–0.0017` | `0.15–0.17` | `0.000` | `2.0–2.7 Å` | `69.9 -> 65.4`, `67.7 -> 55.0` |
| `8ZQ9` (`9,464`) | `W_early` | `0.0007–0.0009` | `0.07–0.09` | `0.000` | `8.2–10.3 Å` | `77.1 -> 73.9`, `68.8 -> 68.8` |
| `8ZQ9` (`9,464`) | `W_mid` | `0.0010–0.0018` | `0.10–0.18` | `0.000` | `1.6–2.8 Å` | `77.1 -> 55.8`, `68.8 -> 59.5` |
| `8CBO` (`10,807`) | `W_early` | `0.0006–0.0007` | `0.06–0.07` | `0.000` | `5.6–8.6 Å` | `86.8 -> 85.6`, `62.9 -> 57.9` |
| `8CBO` (`10,807`) | `W_mid` | `0.0011–0.0015` | `0.11–0.15` | `0.000` | `1.6–2.3 Å` | `86.8 -> 78.2`, `62.9 -> 59.4` |

**Key Conclusion**: Stage-1 cleanly falsified the locked `vjp_budget=0.08 / rms_floor=0.01 / 16-step` configuration AND pinpointed the exact quantitative failure mode: all-atom RMS normalization diluted sparse 10-atom gradients by `~1/sqrt(N_atoms)` far below `rms_floor = 0.01`, preventing diffusion-time TFG from ever closing the `50–90 Å` global restraint violations (`ownSat` stayed at `16.7%`). Simultaneously, `Terminal_Opt` (`ownSat = 88%–95%`) demonstrated both a positive signal on `8CBO` (`uF` `0.00 -> 0.28–0.31` on `P2` vs `0.00` for `PermNull`, though with broken covalent geometry) and a stark warning on zero-MSA `9N9C/8ZQ9` (`DockQ ~ 0.01–0.03` even at `5/5` restraint satisfaction). Any Stage-1b diagnostic iteration must remain strictly on these exposed dev targets and resolve both (a) sparse-gradient scale/windowing (`rms_floor` / `vjp_budget` / wider early-to-mid schedule so `ownSat` genuinely reaches high satisfaction *during* diffusion with clean geometry) and (b) the question of whether diffusion-time co-folding can overcome misfolded RNA on `9N9C/8ZQ9` where rigid/elastic `Terminal_Opt` failed.
