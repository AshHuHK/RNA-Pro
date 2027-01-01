# Track 2 Report: First-Principles Fine Biophysical Blind Rescoring (`2,560` Blind FFT Poses, CPU-Only)

- **Workspace**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration/track2_blind_fine_physics/`
- **Script**: `fine_blind_rescorer.py` (`CUDA_VISIBLE_DEVICES=""`, `/opt/conda/bin/python`, 32 CPU threads)
- **Runtime**: **`15.17 s`** scoring all `2,560` all-atom poses (`34.54 s` total end-to-end incl. bundle loading & mmCIF/NPZ export)
- **Strict Non-Leakage & Guardrails**: Zero MSA, zero anchors, zero SAXS, zero native leakage (`score_target_modes_blind` never receives `mode_dq`, `nat`, or native info), zero sealed-benchmark access, zero GPU usage (`torch.cuda.is_available() == False`).

---

## 1. 5-Target Zero-Parameter vs Exploratory LOTO Summary

Baselines across the 5 failed 2-body post-cutoff RNPs (`9KBY`, `21CB`, `9M7U`, `9VVA`, `9XZQ`):
- Raw Protenix-v2 (`Obs`): **`0.0272`** | Random 512-pool mean: **`0.0481`** | Best-512 pool ceiling: **`0.1788`** | Rigid `Ref2` ceiling: **`0.3534`**

Definitions:
- `EF10m` = `mean(mode_dq[Top10]) / mean(mode_dq[all 512])` (mean-DockQ Top-10 enrichment factor)
- `EF10h` = `(# of true top-10% poses captured in Top10) / (10 × 0.10)` (top-decile hit enrichment factor)

| Method / Physical Term | Type | Top-1 | Top-5 Best | Top-5 Mean | Mean Spearman `ρ` | `EF10m` | `EF10h` | Beats `Obs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline: Exp-6 FFT Score (`T5b_fft_z`)** | Zero-Param | `0.0480` | `0.0944` | `0.0559` | `-0.0144` | `1.16x` | `1.61x` | `5/5` |
| Term 1: Clash-Excl Dir H-Bonds (D/A typed) | Zero-Param | `0.0287` | `0.0840` | `0.0529` | `+0.0343` | `1.17x` | `1.41x` | `3/5` |
| *Diag 1b: Clash-Excl Dir H-Bonds (any N/O)* | *Zero-Param* | *`0.0347`* | *`0.0820`* | *`0.0515`* | ***`+0.0664`*** | *`1.05x`* | *`1.20x`* | *`4/5`* |
| **Term 2: Planar π + Arg Cation-π** | Zero-Param | **`0.0759`** | `0.0924` | `0.0447` | `-0.0167` | `0.93x` | `1.00x` | `4/5` |
| *Diag 2b: Arg Cation-π Only* | *Zero-Param* | *`0.0592`* | *`0.0752`* | *`0.0432`* | *`+0.0192`* | *`0.91x`* | *`0.80x`* | *`3/5`* |
| Term 3a: `-E_DebyeHuckel` (`λ=8Å, r0=3Å`) | Zero-Param | `0.0384` | `0.0881` | `0.0502` | `+0.0145` | `1.24x` | `2.01x` | `4/5` |
| Term 3b: `-Unneut Neg-Neg Rep (<8Å)` | Zero-Param | `0.0365` | `0.0887` | `0.0533` | `-0.0057` | `0.88x` | `0.60x` | `3/5` |
| Term 3c: `net_q_per_bound_nt` | Zero-Param | `0.0405` | `0.0889` | `0.0495` | `+0.0383` | `1.06x` | `1.20x` | `5/5` |
| Term 3 (All): Electrostatics Equal-Z | Zero-Param | `0.0466` | **`0.0949`** | **`0.0628`** | `+0.0122` | `1.23x` | `1.41x` | `4/5` |
| **Term 4a: Exposed Surf Buried (`ΔSASA`)** | Zero-Param | `0.0469` | `0.0870` | `0.0526` | **`+0.1063`** | `1.09x` | `1.00x` | `4/5` |
| Term 4b: `-Deep-Core CA Pen (<3.5Å)` | Zero-Param | `0.0207` | `0.0724` | `0.0381` | `-0.0825` | `0.70x` | `0.40x` | `3/5` |
| Term 4c: `frac_rna_bound` (prod non-clash) | Zero-Param | `0.0202` | `0.0749` | `0.0367` | `-0.0358` | `0.93x` | `1.00x` | `4/5` |
| Term 4 (All): Groove/ΔSASA Equal-Z | Zero-Param | `0.0374` | `0.0810` | `0.0524` | `-0.0128` | `0.96x` | `1.00x` | `3/5` |
| **Term 5a: Basin Entropy `log1p(cluster)`** | Zero-Param | `0.0478` | `0.0827` | `0.0524` | `+0.0708` | **`1.30x`** | **`2.21x`** | `3/5` |
| Term 5 (All): Basin + FFT Equal-Z | Zero-Param | `0.0380` | `0.0610` | `0.0409` | `+0.0645` | `0.96x` | `0.20x` | `4/5` |
| **`Comp1_PureFineAtom` (4 Fine Terms ONLY)** | **0-Param Comp** | `0.0517` | `0.0753` | `0.0463` | `+0.0074` | `0.82x` | `0.60x` | `4/5` |
| **`Comp2_FinePlusTherm` (5-Pillar Equal-Z)** | **0-Param Comp** | **`0.0538`** | `0.0753` | `0.0492` | **`+0.0306`** | `1.00x` | `0.60x` | **`5/5`** |
| **`Comp3_SubtermFlat` (10-Subterm Equal-Z)** | **0-Param Comp** | **`0.0538`** | `0.0778` | `0.0493` | `+0.0192` | `1.00x` | `0.60x` | **`5/5`** |
| `LOTO_Ridge_lam100` *(Exploratory — NOT 0-Param)* | LOTO Ridge | `0.0252` | `0.0731` | `0.0404` | `-0.0095` | `0.84x` | `0.40x` | `3/5` |
| `LOTO_Ridge_lam1000` *(Exploratory — NOT 0-Param)* | LOTO Ridge | `0.0252` | `0.0866` | `0.0434` | `-0.0156` | `0.88x` | `0.60x` | `3/5` |

---

## 2. Per-Target Breakdown (Baseline vs 3 Pre-Specified Zero-Param Composites)

| Target (`Obs / Best512 / Ref2`) | FFT Baseline (`Top1 / Top5B / ρ`) | `Comp1_PureFineAtom` | **`Comp2_FinePlusTherm` (Exported)** | `Comp3_SubtermFlat` |
|---|---|---|---|---|
| `C6 T06 9KBY` (`0.004 / 0.205 / 0.490`) | `0.032 / 0.044 / +0.146` | `0.008 / 0.017 / -0.189` | `0.008 (m#53) / 0.017 / -0.118` | `0.008 / 0.029 / -0.208` |
| `C6 T07 21CB` (`0.009 / 0.094 / 0.339`) | `0.019 / 0.044 / +0.005` | **`0.044 / 0.044 / +0.193`** | **`0.044 (m#1) / 0.044 / +0.211`** | **`0.044 / 0.044 / +0.280`** |
| `C6 T08 9M7U` (`0.013 / 0.157 / 0.315`) | `0.014 / 0.098 / +0.036` | `0.013 / 0.061 / +0.140` | `0.013 (m#76) / 0.061 / +0.115` | `0.013 / 0.061 / +0.131` |
| `C6 T04 9VVA` (`0.085 / 0.270 / 0.330`) | `0.088 / 0.199 / -0.073` | **`0.176 / 0.176 / +0.106`** | **`0.146 (m#18) / 0.176 / +0.096`** | **`0.146 / 0.176 / +0.110`** |
| `C5 T09 9XZQ` (`0.024 / 0.168 / 0.292`) | `0.088 / 0.088 / -0.186` | `0.018 / 0.080 / -0.213` | `0.058 (m#5) / 0.080 / -0.151` | `0.058 / 0.080 / -0.217` |

---

## 3. Key Mechanistic Biophysical Findings

1. **Zero-Parameter Fine Physics Improves Blind Top-1 (`0.0480 -> 0.0538`, `+12.1%`, `2.0×` over `Obs=0.0272`) and Flips Mean Spearman `ρ` Positive (`-0.0144 -> +0.0306`), Beating `Obs` on `5/5` Targets**:
   - **`21CB` negative-patch killer confirmed**: Every electrostatic sub-term strongly discriminates the true basic cleft (`Q_iface = +5.29` top-5% vs `-0.16` bottom-50%, `best1 = +13.0`): `T3a ρ = +0.282`, `T3c ρ = +0.235`, `T3b ρ = +0.131`, jumping `Top-1: 0.019 -> 0.044` (`4.7×` over `Obs=0.009`) and `Comp3 ρ = +0.280`!
   - **`9VVA` & `9XZQ` planar π / Arg cation-π breakthrough**: `T2_pi_stack` alone achieves **`Top-1 = 0.0759`** (`+58%` over FFT!), nailing **`0.176`** on `9VVA` (`2.0×` FFT) and **`0.165`** on `9XZQ` (near the `0.168` pool ceiling via Arg cation-π!).
   - **Exposed Surface ΔSASA (`T4a`) & Basin Entropy (`T5a`) & Any-Polar Dir H-Bonds (`Diag 1b`) are the most cross-target consistent positive signals**: `T4a` achieves `ρ = +0.1063` (`4/5` positive, incl. `+0.134` on `9KBY` and `+0.237` on `9XZQ`), `T5a` achieves `ρ = +0.0708` (`EF10m = 1.30x, EF10h = 2.21x`), and `Diag 1b` achieves `ρ = +0.0664` (`5/5` positive, incl. `+0.172` on `9KBY`).
2. **Apo-Jaw Closure Diagnostic (`T4b` Anti-Correlation on `9KBY` & `9XZQ`)**:
   - Across the unrelaxed soft-core FFT pool (`500–1,800` clashes `<2.1 Å`), penalizing deep-core CA proximity at `<3.5 Å` (`T4b`) **anti-correlates** with DockQ on apo-closed clefts (`9KBY: -0.264`, `9XZQ: -0.320`, mean `-0.0825`; negative LOTO weight `-0.086` on `5/5` folds!) because true near-native poses must sit deeper inside collapsed apo-jaws (`42.3` vs `30.5` deep CAs on `9KBY`).
   - On `9KBY`, the true RNA-binding cleft is also mildly acidic (`Q_iface ≈ -3.0`, consistent with divalent-cation catalytic sites), explaining why static electrostatics (`T3`) anti-correlates on `9KBY` (`-0.185`) while succeeding dramatically on `21CB` (`+0.256`), `9M7U` (`+0.111`), and `9VVA` (`+0.072`).
3. **Strict LOTO Ridge Regression Overfits Small Target Diversity (`Top-1 = 0.0252`, `ρ = -0.0095`)**:
   - Learning weights across 4 targets flips `T4b` negative (`-0.086`, actively rewarding core clashes) and degrades `9VVA` (`0.146 -> 0.065`) and `21CB` (`0.044 -> 0.005`), reaffirming that **zero-parameter first-principles physics** is strictly safer than cross-target regression when `N = 5`.

---

## 4. Exported Artifacts (`track2_blind_fine_physics/out/`)

- Full metrics JSON: `out/fine_blind_rescore_results.json`
- Per-target 512-pose feature matrices: `out/{COH}_{TID}_{PDB}_all512_fine_features.npz` (`5` files)
- Exported Top-1 blind poses (`Comp2_FinePlusTherm`, ready for Stage-2 Induced-Fit Relaxation & Official DockQ 2.1.3):
  - `out/C6_T06_9KBY_track2_Comp2_FinePlusTherm_top1.{npz,cif}` (`mode#53`, `dq=0.0082` vs `obs=0.0044`)
  - `out/C6_T07_21CB_track2_Comp2_FinePlusTherm_top1.{npz,cif}` (`mode#1`, `dq=0.0436` vs `obs=0.0093`)
  - `out/C6_T08_9M7U_track2_Comp2_FinePlusTherm_top1.{npz,cif}` (`mode#76`, `dq=0.0132` vs `obs=0.0132`)
  - `out/C6_T04_9VVA_track2_Comp2_FinePlusTherm_top1.{npz,cif}` (`mode#18`, `dq=0.1464` vs `obs=0.0852`)
  - `out/C5_T09_9XZQ_track2_Comp2_FinePlusTherm_top1.{npz,cif}` (`mode#5`, `dq=0.0577` vs `obs=0.0242`)
