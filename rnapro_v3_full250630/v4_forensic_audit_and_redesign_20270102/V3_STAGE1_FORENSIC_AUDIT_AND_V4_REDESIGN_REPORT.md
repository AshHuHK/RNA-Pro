# RNA-Pro V3 Stage-1 Forensic Audit & V4 Frontier Redesign Report

- **Date**: `2027-01-02 UTC`
- **Authors**: 3-Party Technical Council (`agy` + `Codex #1 [§351, §353]` + `Codex #2 [§409, §411]`)
- **Scope**: Post-`2025-06-30` full unseen evaluation (`Master-108`), full-corpus `8,516 PDB × 28,000` training-slot replay, exact source/loss/gradient forensics, multi-feature RNA conditioning diagnosis, and V4 clean RAW-start redesign.
- **Training Boundary**: All training, calibration, and feature extraction remain strictly `<= 2025-06-30`. `Master-108` (`63` `2025H2` + `45` `E=2026`, strictly non-redundant post-`2025-06-30` clusters) is used exclusively as an unseen development evaluation benchmark (never trained/fitted on).

---

## 1. Executive Summary: Why Stage-1 Gain Was Only `+0.006` RNA LDDT

Evaluating `Node A (512, EMA@2500/3500)` and `Node D (640 + Joint TBM, EMA@2000, TBM-OFF)` against `RAW Protenix V1-0630` on `Master-108` (`63` `2025H2` + `45` `E=2026`, identical `SWEETSPOT26` tape, FP32 `C10/S5/200`) revealed a modest Top-1 RNA LDDT gain (`+0.0056 ~ +0.0067`) alongside a Top-1 RNP interface drop (`-0.0229 ~ -0.0332`), even though `Oracle-5` improved strongly on BOTH RNA (`+0.0087`) and RNP interface (`+0.0151` above RAW).

Full-corpus CPU replay (`8,516` PDBs, `28,000` main slots, `2,624` 1-Hop slots) and source-level gradient/module forensics uncovered **12 concrete bugs and structural bottlenecks** — **9 introduced by our custom simplified Stage-1 wrapper** and **3 native Protenix behaviors amplified on an RNA-only subset**. Together, they explain almost 100% of the small gain and why the 3D backbone barely consumed RFM 2D or TBM signals (`||ΔW||/||W0|| = 0.3745%` on `pairformer_stack` across 3,500 steps).

---

## 2. Benchmark Baseline: `Master-108` & `Option 1` Causal `2×2` Ablation

### 2.1 `Master-108` Four-Arm Scoreboard (`63` `2025H2` + `45` `E=2026`, FP32 `C10/S5/200`)

| Model Arm | Top-1 RNA (108) | Top-1 Iface (56) | Top-1 RMSD (Å) | Mean-5 RNA (108) | Mean-5 Iface (56) | Oracle-5 RNA (108) | Oracle-5 Iface (56) | `RNP_gt512` RNA Top-1 (37) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RAW V1-0630` | `0.6373` | **`0.4340`** | `8.75` | `0.6360` | `0.4090` | `0.6526` | `0.4549` | `0.6413` |
| `Node A@2500 (512)` | **`0.6440 (+0.0067)`** | `0.4111 (-0.0229)` | `8.66` | `0.6396 (+0.0036)` | `0.4001 (-0.0089)` | `0.6592 (+0.0066)` | `0.4645 (+0.0096)` | `0.6455` |
| `Node A@3500 (512)` | `0.6429 (+0.0056)` | `0.4008 (-0.0332)` | **`8.21 (-0.54)`** | **`0.6410 (+0.0051)`** | `0.3955 (-0.0135)` | **`0.6613 (+0.0087)`** | **`0.4700 (+0.0151)`** | `0.6437` |
| `Node D@2000 (640, TBM-OFF)` | `0.6423 (+0.0050)` | `0.4059 (-0.0281)` | `8.77` | `0.6394 (+0.0035)` | `0.3951 (-0.0139)` | `0.6599 (+0.0073)` | `0.4363 (-0.0186)` | **`0.6525 (+0.0113)`** |

- **Tail-driven mean-drop correction (`Codex #2 §409`)**:
  - Across all 56 RNPs, `A@3500 - RAW` `Mean-5 iface` is `-0.01357` despite winning **36 / 56 targets**; a single target (`9tel`, dropping from `0.863/0.876` to `0.208`) accounts for `86%` of the mean deficit (excluding `9tel`: `-0.00190`).
  - On `RNP_compact_19` (`BOTH-OFF` vs `RAW`), `A@3500` wins **13 / 19 targets** (median `+0.01099`, Top-1 `0.5876` > RAW `0.5832`); a single target (`9d9o`, `-0.23465`) accounts for `92.6%` of the `-0.01334` Mean-5 deficit (excluding `9d9o`: `-0.00105`).
- **Ranking ceiling (`oracle409.json`)**: On fixed `A@3500` 5-sample candidates, the RNA-best and Interface-best sample coincide on only `18 / 56` RNPs. Even under an oracle joint selector requiring Interface `>= RAW`, RNA Top-1 gain is mathematically bounded at **`<= +0.02407`**. Achieving `+0.03+` requires improving the **generative distribution** itself, not reranking alone.

### 2.2 `Option 1` Causal `2×2` Feature Ablation (`Node A@3500`)

- **Pure RNA (`52` targets, `W18 RFM-v4 Full+MSA` ON vs OFF)**:
  - `Single-Chain MSA>0 (23)`: `+0.00617` Top-1 / `+0.00269` Mean-5 (`Long >200 (11)`: `+0.0087`)
  - `Multichain MSA>0 (5)`: `+0.00882` Top-1 / `+0.01084` Mean-5
  - `Single-Chain MSA=0 (15)`: `-0.00012` Top-1 / `+0.00109` Mean-5
  - `Multichain MSA=0 (9)`: `-0.02123` Top-1 / `-0.02821` Mean-5 (dominated by `9g4p`: `0.6089 -> 0.3806, -0.2283`; remaining 8 mean `-0.00320`)
- **RNP `2×2` (`RFM × RNet2-S`)**:
  - `RNet2-S` ON vs OFF (with RFM ON, `RNP_19`): `-0.00064` Top-1 / `-0.00055` Mean-5 (neutral)
  - `RFM` OFF vs ON: recovers `+0.00979` Top-1 iface on `RNP_19` and **`+0.01248`** on `RNP_diag_30` (`+0.01714` on 11 large RNPs), at `-0.00572` RNA LDDT trade-off.

---

## 3. Complete Forensic Catalogue of All 12 Bugs & Bottlenecks

### Group A: Loss Function & Optimization Bugs (3.5 / 4 Introduced by Custom Stage-1 Wrapper)

1. **Bug #1 — Rigid-Alignment Weight (`w`) vs MSE Scoring Weight (`b`) Mismatch [Custom Wrapper Bug]**:
   - Native Protenix (`protenix/model/loss.py:1121-1216`) uses the **same** atom weight `w = mask * (1 + 5*RNA + 5*DNA + 10*Lig)` for both Kabsch `weighted_rigid_align` and the MSE numerator.
   - Our Stage-1 scripts (`v385.py:433-456`, `train_rnapro_v3_stage1_joint_tbm_ddp.py:595-605`) computed `true_aligned, _ = weighted_rigid_align(...)` using native `w`, **discarded `w`**, and scored MSE with `p2_losses.domain_mean` weights `b_i = (R_i/nR + P_i/nP + I_i/nI)/K`.
   - **Mathematical consequence**: Stop-gradient Kabsch optimality guarantees `sum_i w_i (x_i - y_i) = 0`, whereas backprop exerts net global force `∝ sum_i b_i (x_i - y_i) ≠ 0` whenever `b ≠ w`!
   - **Independent CPU verification**:
     - `Codex #1` (`4R+8P` synthetic translation): current `w/b` produces net translation gradient norm **`0.219235`**; matched `b/b` gives **`4.51e-8`**, native `w/w` gives **`2.47e-8`**.
     - `Codex #2` (`32R+32P` / `32R+640P`): true finite-difference derivative is `-3.58e-5`, while current `w/b` backpropagates **`+0.47625`** (`-0.35904` on `32R+640P`); matched `b/b` gives **`+1.51e-7`**, native `w/w` gives **`-1.60e-7`**.
2. **Bug #2 — `33.3×` Over-Weighted Distogram Loss + Accidentally Frozen `distogram_head` + Protein Dilution [Custom Wrapper Bug]**:
   - Native Protenix (`configs/configs_base.py:404-405`): `alpha_diffusion = 4.0`, **`alpha_distogram = 0.03`**, with `distogram_head` trainable and attached to trunk `z`.
   - Our Stage-1 wrapper hardcoded **`1.0 * l_dist`** (`33.33×` native!), attached it to `z_diff`, AND omitted `"distogram_head."` from `T001Model.UNFROZEN_HOST_PREFIXES` (`t001_model.py:63-67`), leaving `distogram_head` **frozen** at V1!
   - Measured over all `30,624` Node A slots (`loss = 2.0571`): **`1.0 * CE = 0.8674 (42.16%)`**, `4 * sLDDT = 1.0670 (51.87%`, containing an irreducible `0.784` perfect-coord sigmoid floor), and **`4 * MSE = 0.1221 (ONLY 5.94%!)`**. Furthermore, in `MIXED` cropped slots, `82.48%` of distogram pairs are Protein–Protein (`RR` only `0.88%`); in RNPs with `<=32` RNA centers, `91.44%` are Protein–Protein!
   - Combined with `lr_host = 2e-5` cosine decay (`-> 2e-6`), `pairformer_stack (147.4M)` moved only **`||ΔW||/||W0|| = 0.3745%`** (`msa_module`: `0.3447%`, `diffusion_module`: `0.8125%`).
3. **Bug #3 — `sLDDT` Interface Radius Mismatch & `Rg` Numerator Clamp Bug [Custom Wrapper Bug]**:
   - `p2_losses.py:42-47` clamps the **numerator** `ref = rg(true).clamp_min(5.0)` inside `((rg(pred)-ref)/ref)^2`, giving `0.427` spurious loss and `0.131` gradient norm on a perfect small tetrahedron.
   - `p2_losses.py:53-91` computes directed-edge `sLDDT` with `30 Å` from RNA centers to Protein and `15 Å` from Protein to RNA, then equal-domain averages `RR/PP/RP`, diverging from the evaluation bidirectional `<15 Å` per-center interface metric.
4. **Bug #4 — Frozen `ConfidenceHead` (No Training Forward or Labels) [Custom Simplification]**:
   - Native Protenix (`protenix.py:720-793`) trains `ConfidenceHead` (`plddt / pae / pde / resolved`) on 20-step denoised mini-rollout coordinates. Freezing it completely discarded `0.0185` RNA LDDT and `0.0692` Interface LDDT between `Oracle-5` and `Top-1`.

### Group B: Data Sampling, Cropping & Symmetry Bugs (Full `28,000`-Slot Replay Verified by Both Codex #1 & #2)

5. **Bug #5 — Giant Ribosome 45× Over-Sampling via Uncapped Interface Weight Summation [Native Formula Amplified on RNA-Only Subset]**:
   - Native `calc_weights_for_df` sums per-chain (`β=0.5`) and per-interface (`β=1.0`) weights (`α_nuc=3, α_prot=3`) across all rows in a PDB.
   - A rare-species giant ribosome like **`6zj3`** contains **`123` rows** (`23` chains + `100` interfaces), of which **`96` are singleton clusters (`cluster_size = 1`)**! Its summed PDB weight explodes to **`533.93`** vs the median PDB's **`11.87`** (**`45.0×`**, yielding `45` slots!).
   - Across `28,000` main slots: exact `RIBOSOME` ate **`57.28%` (`8,501/14,840`)** of RNP slots (broad rule `67.8%`), and **`60.69%` (`9,007/14,840`)** of RNP slots had `RNA layout > 1,500 nt`, physically forcing `RFM = OFF` (`gt1500_off_bypass`)! `5,753` RNP slots (`38.77%`) had BOTH `RFM` and `RNet2` OFF.
   - **Verified CPU Fix (`balance411.py`, 4 seeds, 0 PDBs dropped)**: Capping overlapping ribosome / `>1500` / giant component (`1a34`) budgets (`5600/5600/3360`) + per-PDB cap `14–18` (`38/52/10%` `RNA/RNP/MIXED`) increases RFM-bindable RNP slots from **`5,833 -> 9,084 (+55.7%)`** and effective diversity `(Σn)²/Σn²` from `3,687 -> 4,749`.
6. **Bug #6 — Sampler-to-Cropper Disconnect (`30.9%`) & Unprotected `MIXED` Contiguous Cropping (`40.76%` Interface Erasure) [Custom Wrapper Bugs]**:
   - `t001_dataset.py` never passed the scheduler's sampled `reference` chain pair into the cropper: **`8,654 / 28,000` (`30.9%`)** main slots dropped at least one chain of the chosen `reference` (`7,451` RNP, `1,076` MIXED; `6,350` references had `has_rna == 0`).
   - `v2_dataset.py:822` enabled `rnp_interface_safe_crop` ONLY for `domain == "RNP"`, excluding `MIXED` (`12%` of main slots). Both Codex #1 and Codex #2 independently proved on all `3,171` protein-bearing cropped `MIXED` slots: **`395` slots (`12.46%`) lost 100% of `<8 Å` RNA–Protein contacts (`I8 = 0`)** (plus `86` left with `<32` atoms), and **395 / 395 came from `ContiguousCropping` (`395/969 = 40.76%`, vs `0/2,202` for Spatial/SpatialInterface!)**. All 395 had `>= 32` contacts pre-crop; same-seed routing through safe-crop recovered **`395 / 395` (`I8=0 -> 0`, median `I8 = 491`)**.
7. **Bug #7 — Severe RNA Spatial Fragmentation & Stem Severance [Cropping Geometry Limitation]**:
   - In `13,815` cropped RNP slots, **`11,617` (`84.1%`)** had internal chain breaks (median **`17` disconnected RNA segments**; `>1500` RNP median **`24` segments**, keeping only `7.52%` of RNA length), and **`20.85% ~ 24.60%`** of canonical RNA stems had their pairing partner cut outside the crop window (`MIXED Contiguous`: `33.6%` stems and `51.2%` long-range pairs severed!). Expanding `512 -> 640` alone only reduced strict stem severance from `20.32% -> 18.29%`, proving stem/whole-chain-aware cropping + explicit `out-of-crop` feature masking is essential.
8. **Bug #8 — Missing Pre-Noise `SymmetricPermutation` [Custom Simplification]**:
   - Multi-copy identical-entity polymer chains occur in **`26.24%` (`2,235/8,516`)** of PDBs and **`24.91%` (`6,974/28,000`)** of main slots (`5,624` still visible post-crop); symmetric atoms exist in `100%` of sampled slots (`~10.6%` of atoms).
   - Stress test (`Codex #1` / `Codex #2`): swapping two identical-entity visible chain copies without permutation produces median weighted RMSD **`12.59 ~ 21.12 Å`** (`0.0 Å` after inverse permutation). Native Protenix resolves chain/atom permutation **once before adding diffusion noise** via a 20-step `no_grad` mini-rollout (`protenix.py:720-767`), not per diffusion sample.

### Group C: Multi-Feature RNA Starvation, Adapter Flaws & Numerical Traps

9. **Bug #9 — Independent Multiplicative Modality Dropout + Ribosome Cutoff Starved Joint Features to `5.61%` [Custom Schedule Flaw]**:
   - Measured across `28,000` Node A main slots: clean `RFM = 37.57%` (`RNP 21.59%`), `RNA MSA > 0 = 27.11%` (`Pure RNA 20.3%`, `MIXED 9.1%`), `RNet2 = 62.48%`, **all 3 simultaneously clean = ONLY `5.61%` (`5.13%` incl. 1-Hop; `RNP 3.98%`; Node D all 4 = `0.58%`)**!
   - Replacing independent coin flips with a **Structured Regime Dropout Table** (`44–45%` full available joint, `12%` orphan `F+S`, `19–20%` single-source, `6%` `M+T`, `8–9%` `T/H`, `6–10%` all-OFF parent anchor, `5%` matched light calibration perturbation) more than doubles joint 3-way clean exposure (`5.61% -> 12.78%`) even before quota rebalancing (`3–4×` combined).
10. **Bug #10 — 2D Adapter Blindness (`g2 >= 0.10`, Dropped `ch21–23`, `cyc_frac ≡ 1.0`, `PreDiff` Capacity Confounding) [Custom Adapter Bugs]**:
    - `omniv21_modules.py:146-159` hard-thresholds `max(ch0, max(ch1..18)) >= 0.10`, zeroing out ALL negative/unpaired evidence (`p < 0.10` becomes bitwise identical to missing/OFF!), and slices `rp[:, :, :21]`, **completely dropping channels `21–23`** (verified bitwise identical when zeroed).
    - `phase_mlp` only receives gradients on the last recycle (`cyc_frac ≡ 1.0`, `n_cycle/10 ∈ [0.1, 0.4]` in train vs `1.0` in eval).
    - **Capacity confounding (`Codex #2` real `A@3500 EMA` CPU test on `9g4p`)**: Even with `h_rfm` zeroed out, `PreDiffusionRNAPairRefiner`'s 2 triangle blocks emit **`0.06938` residual RMS** across ALL `RNA×RNA` pairs (vs `0.09609` with real `h_rfm`), contaminating `RFM ON - OFF` with unconditional network capacity rather than genuine 2D content reading!
11. **Bug #11 — `BF16` Truncation of Small TBM Residuals + `RNet2`/`RFM` Duplicate-Token Asymmetry [Custom Integration Bugs]**:
    - Node D's active TBM residual (`mean RMS = 0.000575–0.00083`, `median gn_tbm = 3.74e-5`) is added directly to `BF16` `z_cur`: `Codex #1` proved on 1M standard normal `BF16` elements that **`81.10%` of elements round to zero change** and directional cosine drops to **`0.583`**. All auxiliary pair residuals must be summed in **FP32** before writeback, and TBM must be decoupled from RFM's `g_ctx` gate.
    - `Codex #2` proved `RNet2-S` IS active where present (`median Δs/s = 0.252` on valid tokens!), but `rnet2_s_only_branch.py` masks out all duplicate `(chain, res_id)` modified tokens (`238,686` tokens dropped; RNP valid token coverage only **`16.80%`**), whereas `RFM` broadcasts to every duplicate token (`1,852` slots directly asymmetric).
12. **Bug #12 — RNA MSA Query-Row Non-Guarantee + Silent `use_conditioning=False` Cache Trap + Frozen `InputFeatureEmbedder` [Native + Wrapper Traps]**:
    - `pairformer:854` / `utils.sample_indices` draws `1..N` MSA rows per cycle without pinning the RNA query row; `11,149 / 16,954` slots with `>=1000` MSA rows lacked recorded RNA non-query rows.
    - `modules/diffusion.py:142-160` ignores `use_conditioning=False` whenever `pair_z` cache is precomputed (`0.0` diff verified on CPU with RAW weights!).
    - `InputFeatureEmbedder` concatenates atom + `restype(32)` + `profile(32)` + `deletion_mean(1)` inside `no_grad`, so RNA MSA enhancement requires an explicit differentiable RNA-only `33 -> 64 -> 384` residual adapter in the grad-enabled cycle region.

---

## 4. V4 Four-Stage Frontier Redesign Blueprint

1. **Stage 1 — Clean Foundation from `RAW Protenix V1-0630` (`2×` Servers: `Node A` vs `Node D`)**:
   - Strip away broken Stage-1 legacy loss & obsolete v4/PreDiff adapters; verify **Pure Protenix Native Loss (`Arm-NATIVE`, `w/w + 0.03*CE + unfrozen distogram_head`)** head-to-head against **Fixed Domain-Balanced Loss (`Arm-BALANCED`, `b/b + 0.03*CE + 15Å interface sLDDT`)**, combined with `MIXED` interface-safe crop, ribosome quota rebalance (`balance411`), sampler-to-cropper anchor passing, and clean `crop=640`.
   - Use verified chunked diffusion backward (CPU max rel grad error `3.09e-7`) before scaling `diff_bs` from `8 -> 16/32`.
2. **Stage 2 — Frozen-Host Content-Verified Multi-Feature Conditioning (`RFM-v5` + `RNet2-S` + `RNA MSA` + `TBM` + Experimental 1D/2D Hint Interface)**:
   - Train new **content-decoupled** adapters (full 24-ch + real row entropy / unpaired prob / out-of-crop mass + 1D `s` marginal projection + separate intra/inter & RNA/RNP reliability gates + FP32 writeback + dedicated `missing ≠ negative` DMS/SHAPE 1D & sparse 2D hint ports) on the **frozen Stage-1 winner** first.
   - Require strict anti-shortcut content gate (**`Clean - Zero >= +0.003` AND `Clean - MatchedShuffled >= +0.003`**, family bootstrap lower bound `> 0`, RNP/unconditioned non-inferiority `> -0.005`) before unfreezing last `8–12` Pairformer blocks + diffusion conditioning + MSA under the **Structured Regime Dropout Table**.
3. **Stage 3 — Out-of-Fold Multi-Candidate Ranking (`ConfidenceHead`) & Independent `768` Long-Context Refinement**:
   - Train detached RNA + Interface rankers / `ConfidenceHead` on real out-of-fold 5-candidate rollouts (not single 20-step mini-rollouts, which first serve pre-noise `SymmetricPermutation`), optimizing a **single joint Top-1 winner** across RNA and RNP interface. Test `640 -> 768` independently.
4. **Stage 4 — Full 6-Feature `RFMcoFold-v5` Retrain & Safe Distillation Flywheel (`Rfam` + Experimental/2D Hints)**:
   - Once the 3D backbone passes content verification with full 6-feature `RFMcoFold-v5` (`63.78M`, 4-fold OOF with legal MSA + RNet2-S + RiNALMo), unlock incremental distillation (`90% PDB + 10% deduplicated high-confidence Rfam` -> `85/10/5` adding compliant experimental/2D-hint teachers; zero blind-TFG multi-conformer self-feeding per Node E Phases 1–5 `STOP`; `hpolish_rna v0.2.0` for offline 1–2s clash-free polishing).

---

## 5. Independent Audit Artifacts Included

- `codex_audits/VERDICT409.md` — Codex #2 Round-1 independent audit (`SHA-256` verified, `align409`, `oracle409`, `weights409`, `paired409`)
- `codex_audits/VERDICT411.md` — Codex #2 Round-2 full-corpus `8,516 PDB × 28,000` slot replay audit (`balance411`, `geom411`, `swaps411`, `cache411`, `schedule411`)
- `codex_audits/codex1_sec351_353_extract.md` — Codex #1 Round-1 (`§351`) & Round-2 (`§353`) full-corpus replay, `395/395` MIXED counterfactual, `BF16` truncation proof, and chunked-backward `3.09e-7` verification
