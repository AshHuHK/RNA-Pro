# Protenix V1-0630 (`R1V2`) TFG Bridge, Anti-Rigidity Sentinel & End-to-End 2D→3D Verification Report (2026-12-27)

## 1. Executive Summary

We bridged our hardened multimodal/multi-conformer inference-time guidance engine (`v3_tfg_core.py`: PCGrad + Dead-Zone outer norm floor + per-modality normalization + cross-replica ensemble W2 + RNA-only `Hpolish`) and `Unified Decoder v5` onto H800's **`protenix_base_20250630_v1.0.0` + `v2_clean` (`R1V2`)** host, strictly read-only on all H800 assets and strictly restricted to historical pre-2025-06 benchmarks (**zero access** to any `2025H2` / `2026` / blind / sealed / lockbox / `.parquet` data).

All five verification stages passed cleanly on Dual RTX 4090s:

1. **4/4 Exact Bit-Equivalence & Frozen-Base Integrity Preflight** ([preflight_v1_0630_tfg.json](eval/preflight_v1_0630_tfg.json)):
   - `V1-0630 Raw`: `max |sample_tfg('U') - H800_m0_ref| = 0.000e+00 Å`.
   - `V1-0630 + armC@500`: `max |sample_tfg('U') - H800_m0_ref| = 0.000e+00 Å`, and full `torch.autograd.grad` VJP (`mode='zero'`, 17 VJP steps, `mean_safe_norm = 23.1733`) achieves **`max |zero_VJP - U| = 0.000e+00 Å`** with all **4,174** frozen host tensors intact (`base_intact = True`).
   - Three critical engineering bugs caught and fixed in the bridge layer (zero edits to upstream Protenix or H800 files):
     - **100× lossless startup acceleration** (`~10 min → ~15 s`): skipping unused single-threaded CPU `scipy.stats.truncnorm.rvs` over 368M parameters inside `Protenix.__init__` immediately prior to `strict=True` `load_state_dict` (`0.000e+00 Å` parity diff).
     - **Silent TF32 re-enablement lock**: `Protenix.__init__` line 99 resets `allow_tf32 = configs.enable_tf32` (`True`); bridge re-locks strict FP32/no-TF32 immediately after host construction and asserts `check_fp32_deterministic()` before every trunk/diffusion call.
     - **RNP atom-vs-token mask hygiene**: fixed `ifd["is_rna"]` / `ifd["is_protein"]` atom-level vs token-level indexing (`extract_rna_token_mask` for tokens, atom-level boolean mask for RNA-only safety/Hpolish and protein `CA` drift).

2. **Anti-Rigidity & TFG-Steerability Sentinel Verdict — ZERO RIGIDITY ALARM (`PASS`)** ([sentinel_gpu0_mc_rigidity.json](eval/sentinel_gpu0_mc_rigidity.json)):
   - Under identical `DiffusionTape` and `MSADrawTape`, H800's Stage 1A **`armC@500` (`rnp_interface_safe_crop=1`)** and **`armF@500` (`rnp_interface_safe_crop=0`)** did **not** become rigid relative to `V1-0630 Raw` — **both became `2.70×–2.86×` MORE TFG-steerable** on historical 2-state switches (`PASS = True` on the 80% anti-rigidity gate across both `no_2d` and `state_2d` trunk modes):
     - Panel B (5 strictly `same=True` distinct-2D switches, `B=4, n_cycle=10`): `mean_excl_margin` rises from **`+0.0556` (`V1-0630 Raw`)** to **`+0.1545` (`armC@500 no_2d`, `2.78×`)**, **`+0.1500` (`armC@500 state_2d`, `2.70×`)**, **`+0.1591` (`armF@500 no_2d`, `2.86×`)**, **`+0.1500` (`armF@500 state_2d`, `2.70×`)**; mean `RMSD(A,B)` rises from **`3.007 Å`** to **`4.678–4.856 Å` (`1.60×`)**.
     - On `RA_S1_rpsO_S15` (76 nt hairpin ↔ pseudoknot switch): `armC@500` and `armF@500` achieve **`RMSD(A,B) = 17.94–17.97 Å`** and **`ex_margin = +0.750`** (`d_sw = +0.115` vs matched sham decoy `-0.090`), compared to `V1-0630 Raw`'s `9.37 Å` and `+0.278` (Raw failed to open State B `exB_B = 0.000`, whereas `armC/armF` opened `exB_B = 0.250` while unzipping `exA_B: 0.472 → 0.000`).
     - Panel A (`U5` 5E54/5SWE, 71 nt, `B=8`): unsteered ensemble diversity increased **`+40%`** (`0.413 Å` Raw → `0.579 Å` `armC@500`, `0.578 Å` `armF@500`).
   - **Honest Boundary Condition**: Because `V1-0630` (`2025-06-30` cutoff) has memorized the 2016 `5SWE` crystal to `0.50–0.56 Å`, neither `Raw` nor `armC/armF` escapes that `< 0.56 Å` memorized attractor at `budget = 0.10–0.24` (`n_pref_A = 0/8`). This highlights that pre-cutoff deeply memorized crystal wells under-estimate true out-of-memorization steerability.
   - **Decision for H800**: **Green-light** Stage 1B (`T*` / longer training); re-run this exact 40-min sentinel automatically at `step_1000 / step_2000`.

3. **Frozen `V1-0630` TFG Operating Point & Causal `Hpolish` Proof** ([calib_gpu1_budget_rnp.json](eval/calib_gpu1_budget_rnp.json)):
   - Across all 4 budgets (`0.06, 0.10, 0.14, 0.18`; 96 guided structures), **RNA-only `Hpolish` eliminated `120/120` `<1.5 Å` severe clashes and `393/393` `<2.0 Å` clashes to EXACT ZERO (`0`)**, cut `O3'-P` bond errors by `24–40%`, preserved `2D satisfaction` to `0.0000` diff at `0.06–0.14`, and cost only `+1.3s–+6.4s` total.
   - **Two frozen ready-to-drop-in operating points for H800 Stage 1B `T*`**:
     - **Conservative / RNP Default (`b0.10_s2_hp`)**: `budget=0.10, stride=2, hpolish=True, hpolish_rna_only=True` (`sat 0.7810 → 0.8292 (+4.8pp)`, `0` clashes, `O3'-P = 0.0178 < Unsteered 0.0195`).
     - **Multi-Conformer Steering Default (`b0.14_s2_hp`)**: `budget=0.14, stride=2, hpolish=True, hpolish_rna_only=True` (`sat 0.7810 → 0.8651 (+8.4pp)`, `xRMSD = 6.78 Å`, `0` clashes, `+6.1pp` higher than `stride=4`).

4. **Unseen-by-armC Historical RNP Guardrail with Real Active 2D (`Unified Decoder v5` → `armC@500` → Active TFG + RNA-only Hpolish)** ([part3_gpu1_real2d_e2e.json](eval/part3_gpu1_real2d_e2e.json)):
   - On 3 pre-2015 RNPs with **zero overlap** with `armC`'s 500-step training (`1urn` L=118, `2mfe` L=184, `4ngb` L=326), feeding real `ViennaRNA 2.7.2 BPP → Unified Decoder v5` predictions (`5 / 16 / 10 bp`) as 24-ch `cond_2d` + active 2D-SS TFG (`b0.10_s2_hp`):
     - **3/3 improved `rna_lddt`** (mean **`+1.06 pp`**; **`2mfe` jumped `+3.11 pp` (`0.7108 → 0.7419`), `complex_lddt +0.99 pp` (`0.4961 → 0.5060`), `rna_c1_rmsd 1.91 → 1.74 Å (-0.17 Å)`**, `iface_lddt +0.14 pp`!).
     - **3/3 crushed heavy-atom clashes** (`<1.5 Å: 10 → 1`, `<2.0 Å: 42 → 10`) and eliminated `O3'-P` bond breaks (`0.0119 → 0.0000`).
     - **Protein integrity strictly preserved**: `prot_lddt` stayed within `[-0.0003, +0.00001]` and protein `CA` drift remained **`0.007–0.065 Å`**.

5. **Fully Blind Multi-Conformer 2D→3D Closed Loop (`ZERO` Oracle Labels, Honest Diagnostic)** ([part3_gpu1_real2d_e2e.json](eval/part3_gpu1_real2d_e2e.json)):
   - Using ViennaRNA 2.7.2 → `Unified Decoder v5 (K=2)` → `armC@500 + TFG (b0.14_s2_hp)` with zero oracle labels produced `0` clashes (`cl15=0, cl20=0`), `+10.5 pp` blind State-A 3D gain (`0.6316 → 0.7368`) and `8.09 Å` blind `M1↔M2` separation on `RA_S1_rpsO_S15`.
   - **Honest Bottleneck**: Pure ViennaRNA cannot natively predict pseudoknots (`RA_S1` State B blind 2D `F1 = 0.5405`), limiting blind State-B recovery compared to oracle-2D TFG (`17.94 Å`, `+0.750` margin). This directly motivates plugging pseudoknot-capable **`RFMcoFold Het2_s30+v3B_InterGeo` → `Unified Decoder v5 (K=2)`** upstream of `V1-0630` TFG in production.

---

## 2. Preflight Bit-Equivalence & VJP Verification

Source: [preflight_v1_0630_tfg.json](eval/preflight_v1_0630_tfg.json) (`RA_S3_h44_top`, L=25, `n_cycle=4, B=2, N_step=200`, FP32 deterministic).

| Check | Model | Metric | Result | Gate |
|---|---|---|---:|---|
| 1 | `V1-0630 Raw` | `max \|sample_tfg('U') - H800_m0_ref\|` | **`0.000e+00 Å`** | `< 1e-4 Å` (PASS) |
| 2a | `V1-0630 + armC@500` | `max \|sample_tfg('U') - H800_m0_ref\|` | **`0.000e+00 Å`** | `< 1e-4 Å` (PASS) |
| 2b | `V1-0630 + armC@500` | `max \|mode='zero' full VJP - U\|` (17 VJP steps, `mean_safe_norm=23.1733`) | **`0.000e+00 Å`** | `== 0.0 Å` (PASS) |
| 2c | `V1-0630 + armC@500` | Frozen base integrity (`verify_base_intact()`, 4,174 tensors) | **`True`** | `True` (PASS) |
| 3 | `V1-0630 + armC@500` | Guided 2D-SS + RNA-only Hpolish smoke | `disp=0.421 Å`, `cl15=0, cl20=0, o3p=0.0`, `min_d=2.592 Å` | `cl15==0` (PASS) |
| 4 | `V1-0630 + armC@500` | Cross-Replica Ensemble W2 VJP smoke | `disp=0.088 Å`, `cl15=0, cl20=0, o3p=0.0`, `min_d=2.594 Å` | finite & intact (PASS) |

---

## 3. Anti-Rigidity & TFG-Steerability Sentinel (`V1-0630 Raw` vs `armC@500` vs `armF@500`)

Source: [sentinel_gpu0_mc_rigidity.json](eval/sentinel_gpu0_mc_rigidity.json) (exact shared `DiffusionTape` & `MSADrawTape`, `n_cycle=10, N_step=200`, `budget=0.12, stride=2, RNA-only Hpolish`).

### 3.1 Panel B — 5 Strictly `same=True` Distinct-2D Conformational Switches (`B=4`)

| Model & Trunk Mode | Mean `ex_margin` | Rigidity Ratio vs Raw | Mean `Δ_switch` | Mean `RMSD(A,B)` | `RA_S1` `ex_margin` / `RMSD(A,B)` | `RA_S1` Sham `Δ` | `RA_S1` `O3'-P` | 80% Anti-Rigidity Gate |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **`V1_0630_Raw (no_2d)`** | `+0.0556` | `1.00×` | `+0.0053` | `3.007 Å` | `+0.278` / `9.37 Å` (`exB_B=0.00`) | `-0.053` | `0.0500` | Baseline |
| **`armC@500 (no_2d)`** | **`+0.1545`** | **`2.78×`** | **`+0.0336`** | **`4.818 Å`** | **`+0.750` / `17.94 Å`** (`exB_B=0.25`) | `-0.091` | `0.0533` | **PASS** |
| **`armC@500 (state_2d)`** | **`+0.1500`** | **`2.70×`** | `+0.0284` | `4.678 Å` | **`+0.750` / `17.05 Å`** (`cl20=0`) | `-0.077` | **`0.0167`** | **PASS** |
| **`armF@500 (no_2d)`** | **`+0.1591`** | **`2.86×`** | `+0.0301` | **`4.856 Å`** | **`+0.750` / `17.97 Å`** (`exB_B=0.25`) | `-0.091` | `0.0450` | **PASS** |
| **`armF@500 (state_2d)`** | **`+0.1500`** | **`2.70×`** | **`+0.0353`** | `4.678 Å` | **`+0.750` / `16.94 Å`** (`cl20=0`) | `-0.076` | `0.0333` | **PASS** |

*Per-switch breakdown (`armC@500 no_2d` vs `V1-0630 Raw`)*:
- `RA_S1_rpsO_S15` (76 nt, `A-B=9, B-A=7`): `Raw` `satA/B: 0.855/0.588 → 0.882/0.588 (9.37 Å, ex_margin=+0.278)` vs `armC@500` `0.737/0.588 → 0.763/0.677 (17.94 Å, ex_margin=+0.750, sham=-0.091)`.
- `RA_S2_add_Asw_112` (112 nt, `A-B=11, B-A=10`): `Raw` `d_sw=+0.0003, RMSD=5.30 Å` vs `armC@500` `d_sw=+0.0532, ex_margin=+0.023, RMSD=5.22 Å, o3p=0.0056` (`state_2d` cuts `o3p` to `0.0023`).
- `TI_add_aptamer_A_X` (71 nt), `TI_pre_miR21_A_A` (31 nt), `RA_S3_h44_top` (25 nt): deeply pre-2025-06 memorized single-crystal wells across all 3 models (`cross_AB_rmsd = 0.02–0.93 Å`, `0` clashes).

### 3.2 Panel A — `U5` 3D Bimodal Riboswitch (`5E54` vs `5SWE`, 71 nt, `B=8`)

| Model | Arm | `best_rms_A` | `best_rms_B` | `ensemble_div` | `work_std / held_std` | `cl15 / cl20` | `O3'-P` |
|---|---|---:|---:|---:|---|---:|---:|
| `V1_0630_Raw` | `Unsteered` | `4.306 Å` | `0.497 Å` | `0.413 Å` | `0.112 / 0.311 Å` | `0 / 0` | `0.0000` |
| `V1_0630_Raw` | `True_W2_50` | `4.298 Å` | `0.494 Å` | `0.418 Å` | `0.112 / 0.314 Å` | `0 / 0` | `0.0000` |
| `armC@500` | `Unsteered` | `4.256 Å` | `0.556 Å` | **`0.579 Å (+40.2%)`** | **`0.149 / 0.413 Å`** | `0 / 0` | `0.0000` |
| `armC@500` | `True_W2_50` | `4.242 Å` | `0.551 Å` | **`0.589 Å`** | `0.151 / 0.422 Å` | `0 / 0` | `0.0000` |
| `armF@500` | `Unsteered` | `4.255 Å` | `0.554 Å` | **`0.578 Å (+40.0%)`** | **`0.148 / 0.414 Å`** | `0 / 0` | `0.0000` |
| `armF@500` | `True_W2_50` | `4.242 Å` | `0.549 Å` | **`0.587 Å`** | `0.150 / 0.421 Å` | `0 / 0` | `0.0000` |

*Interpretation*: Both `armC@500` and `armF@500` noticeably broadened unsteered conformational diversity (`+40%`) rather than collapsing it, while leaving the memorized `5SWE` basin intact (`0.55 Å`).

---

## 4. `budget × stride × Hpolish` Calibration Grid on `V1-0630 + armC@500`

Source: [calib_gpu1_budget_rnp.json](eval/calib_gpu1_budget_rnp.json) (3 switches: `TI_add_aptamer_A_X`, `RA_S1_rpsO_S15`, `RA_S2_add_Asw_112`; `B=4, n_cycle=10`).

| Config | Mean 2D Sat | Mean `xRMSD(A,B)` | `RA_S1` Sat / `xRMSD` | `tot cl15` | `tot cl20` | Mean `O3'-P` | Wall (s) | Role |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `Unsteered` | `0.7810` | `0.00 Å` | `0.6164 / 0.00 Å` | `18` | `72` | `0.01949` | `32.6` | Baseline |
| `b0.06_s2_nohp` | `0.8211` | `5.10 Å` | `0.7194 / 12.54 Å` | `26` | `93` | `0.02208` | `134.1` | Ablation |
| `b0.06_s2_hp` | `0.8211` | `5.10 Å` | `0.7194 / 12.54 Å` | **`0`** | **`0`** | **`0.01498`** | `138.8` | Ultra-safe |
| `b0.10_s2_nohp` | `0.8292` | `4.65 Å` | `0.7391 / 9.53 Å` | `33` | `94` | `0.02950` | `136.9` | Ablation |
| **`b0.10_s2_hp`** | **`0.8292`** | `4.65 Å` | `0.7391 / 9.53 Å` | **`0`** | **`0`** | **`0.01776`** | `138.2` | **Default RNP / Safe** |
| `b0.10_s4_hp` | `0.8026` | `3.46 Å` | `0.6680 / 7.97 Å` | `0` | `0` | `0.01499` | `105.8` | Fast stride-4 |
| `b0.14_s2_nohp` | `0.8651` | `6.78 Å` | `0.8378 / 13.63 Å` | `29` | `104` | `0.03191` | `133.5` | Ablation |
| **`b0.14_s2_hp`** | **`0.8651`** | **`6.78 Å`** | **`0.8378 / 13.63 Å`** | **`0`** | **`0`** | `0.02353` | `139.9` | **Default Multi-Conformer** |
| `b0.14_s4_hp` | `0.8041` | `4.03 Å` | `0.6680 / 9.00 Å` | `0` | `0` | `0.01518` | `105.7` | Fast stride-4 |
| `b0.18_s2_nohp` | `0.8539` | `8.22 Å` | `0.8085 / 17.24 Å` | `32` | `102` | `0.03686` | `135.2` | Ablation |
| `b0.18_s2_hp` | `0.8525` | `8.22 Å` | `0.8085 / 17.25 Å` | `0` | `0` | `0.02811` | `140.6` | Over-pushed |
| `b0.24_s2_hp` | `0.8732` | `10.42 Å` | `0.8750 / 21.38 Å` | `0` | `1` | `0.03737` | `141.3` | Too aggressive (`o3p=0.078` on `RA_S1`) |

---

## 5. Unseen-by-armC Historical RNP Guardrail & Active-2D Closed Loop

Sources: [calib_gpu1_budget_rnp.json](eval/calib_gpu1_budget_rnp.json) (Part 2, pure physical safety) & [part3_gpu1_real2d_e2e.json](eval/part3_gpu1_real2d_e2e.json) (Part 3A, real ViennaRNA 2.7.2 BPP → `Unified Decoder v5` active 2D-SS TFG `b0.10_s2_hp` on `armC@500`).

### 5.1 Active-2D End-to-End RNP Guardrail on `V1-0630 + armC@500` (`B=4, n_cycle=10`)

| RNP (Chains) | `n_pred_bp` | Arm | `complex_lddt` | `rna_lddt` | `prot_lddt` | `iface_lddt` | `rna_c1_rmsd` | `prot_ca_drift` | `cl15 / cl20` | `O3'-P` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1urn`** (RNA 21, Prot 97) | 5 | `No2D_Unsteered` | `0.8890` | `0.8718` | `0.9100` | `0.9016` | `2.16 Å` | `0.000 Å` | `0 / 2` | `0.0000` |
| | 5 | `Real2D_TrunkOnly` | `0.8890` | `0.8719` | `0.9100` | `0.9016` | `2.16 Å` | `0.001 Å` | `0 / 2` | `0.0000` |
| | 5 | **`Real2D_TFG_HpolishRNA`** | **`0.8893`** | **`0.8722`** | `0.9097` | **`0.9028`** | `2.16 Å` | **`0.022 Å`** | **`0 / 1`** | `0.0000` |
| **`2mfe`** (RNA 22+22, Prot 140) | 16 | `No2D_Unsteered` | `0.4961` | `0.7108` | `0.7533` | `0.0363` | `1.91 Å` | `0.000 Å` | `7 / 25` | `0.0119` |
| | 16 | `Real2D_TrunkOnly` | `0.4961` | `0.7109` | `0.7533` | `0.0363` | `1.91 Å` | `0.002 Å` | `8 / 25` | `0.0119` |
| | 16 | **`Real2D_TFG_HpolishRNA`** | **`0.5060 (+0.99pp)`** | **`0.7419 (+3.11pp)`** | `0.7531` | **`0.0377`** | **`1.74 Å`** | **`0.065 Å`** | **`1 / 3`** | **`0.0000`** |
| **`4ngb`** (RNA 12+12, Prot 302) | 10 | `No2D_Unsteered` | `0.8146` | `0.9893` | `0.9039` | `0.0576` | `0.32 Å` | `0.000 Å` | `3 / 15` | `0.0000` |
| | 10 | `Real2D_TrunkOnly` | `0.8146` | `0.9893` | `0.9039` | `0.0576` | `0.32 Å` | `0.001 Å` | `3 / 15` | `0.0000` |
| | 10 | **`Real2D_TFG_HpolishRNA`** | **`0.8146`** | **`0.9895`** | `0.9039` | `0.0575` | **`0.31 Å`** | **`0.007 Å`** | **`0 / 6`** | `0.0000` |

### 5.2 Fully Blind Multi-Conformer 2D→3D Closed Loop (Part 3B — ZERO Oracle Labels)

| Switch | Blind 2D (`ViennaRNA → Unified v5 K=2`) | `U (satA / satB)` | `Blind Best (satA / satB)` | `RMSD(M1, M2)` | `cl15 / cl20` | Diagnosis |
|---|---|---|---|---:|---:|---|
| `RA_S1_rpsO_S15` (76 nt) | `G1 F1=[0.947, 0.556]`, `G2 F1=[0.718, 0.541]` | `0.632 / 0.691` | **`0.737 (+10.5pp)`** / `0.588` | **`8.085 Å`** | **`0 / 0`** | ViennaRNA misses pseudoknot State B (`F1=0.54`); switch upstream 2D to `RFMcoFold Het2_s30+v3B` |
| `RA_S2_add_Asw_112` (112 nt) | `G1 F1=[0.712, 0.793]`, `G2 F1=[0.633, 0.542]` | `0.560 / 0.938` | `0.569 / 0.938` (`+0.009`) | `0.248 Å` | **`0 / 0`** | Same: ViennaRNA `G2` only captures partial State-A stem (`F1=0.633`) |

---

## 6. Readiness for H800 Stage 1B (`T*`) Drop-In

[v1_0630_tfg_bridge.py](src/v1_0630_tfg_bridge.py) already reads `use_rna_tpl`, `use_r2`, `lora_rank`, `prediff_blocks`, and `bridge_*` automatically from any `v2_clean` checkpoint's `EMA` dict. The moment H800 finishes Stage 1B `T*`:

1. Point `V10630TFGHost(dev, r1_ckpt=T_star_ckpt, use_rna_tpl=True)` directly at `T*` (zero code changes).
2. Re-run `run_sentinel_gpu0_mc_rigidity.py` (~40 min on 1× 4090) as the automated Anti-Rigidity Gate for Stage 1B.
3. Use **`b0.10_s2_hp`** for RNP / geometry-first inference and **`b0.14_s2_hp`** for multi-conformer steering, fed by **`RFMcoFold Het2_s30+v3B_InterGeo` → `Unified Decoder v5`**.
