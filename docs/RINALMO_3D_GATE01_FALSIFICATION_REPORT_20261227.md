# Direct `RiNALMo` Injection into `Protenix V1-0630 (R1V2)` — Complete Gate 0a / Gate 0b / Route C / Gate 1 Empirical Falsification Report (2026-12-27)

## 1. Executive Verdict: **CLEAN EMPIRICAL `KILL` (Current No-RNA-MSA Frozen-Host Regime)**

Following a strict three-way independent brainstorm and adversarial review (`Antigravity × Codex #1 × Codex #2`), we executed the full **Gate 0a → Gate 0b (`B32 vs D` + Conditional Route `C`) → Gate 1 (128-update Dual-4090 `AdamW` + 20-Block Paired `S5` Evaluation)** falsification protocol on strictly pre-2025-06-30 historical pure-RNA assemblies (`train_abc_clean_v2.jsonl`; strictly read-only on all H800 assets; **zero access** to `2025H2` / `2026` / blind / sealed / lockbox data).

**Headline Finding:**
Direct injection of frozen **`RiNALMo Giga v1` (`1280-d`)** last-layer embeddings into frozen **`Protenix V1-0630` + frozen parent `armC@500` (`R1V2`, `enable_rna_msa=False`, 24-ch `RFMcoFold` active)** yields **NO statistically or practically meaningful 3D accuracy gain** across ANY tested site (`Route D`, `Route B32`, or `Route C`):

- **Gate 0a (8/8 Engineering & Invariance Checks)**: **ALL 8/8 PASSED (`0.000e+00`)** — verifying exact Step-0 bit-equivalence, exact `0.000e+00` joint-vs-separate B32+D gradient parity, exact `0.000e+00` `z_diff/distogram` invariance under non-zero B32/D, `100%` BF16 write-back at operating dose, `0.000e+00` RNP full-assembly hard bypass (`1urn`, `2mfe`), `0.000e+00` `1,533 nt` sliding-window → `384`-crop gather parity (`3j28`), and `4,174` frozen host tensor integrity (`verify_base_intact() == True`).
- **Gate 0b (`B32 vs D` Joint-Graph Screen on 12 Disjoint Blocks + Automatic Conditional Route `C` Probe)**:
  - Both `B32` (`-0.0072%`, `7/12` vs Shuffled) and `D` (`-0.0079%`, `7/12` vs Shuffled) showed tiny directional alignment but **FAILED** the `≥ 9/12` Gate 0b threshold.
  - Conditional **Route `C`** (`z_st` intra-chain rank-16 bilinear before `core.refine`) was **even weaker** (`-0.0041%`, `7/12` denoising; `-0.0026%`, `6/12` long-range `|i-j|>=12` distogram CE vs Shuffled), ruling out an `s`-only false negative.
- **Gate 1 Definitive 3D `S5` Showdown (Route `D`, `r=32`, 128 `AdamW` updates on 32 Train blocks → Paired `S5` on 20 Strictly Disjoint Eval Blocks / 20 Unseen-by-armC PDBs, `n_cycle=10, B=5, N_step=200`)**:
  - **`Parent armC@500 (Off)`**: **`Mean5 C1' RMSD = 5.0879 Å`**, `Best5 = 4.6135 Å`, **`rna_lddt = 0.6283`**.
  - **`Route D — Real RiNALMo`**: `Mean5 = 5.1482 Å` (**`+0.0604 Å [-0.0035, +0.1495]` WORSE than Parent**, `10/20` improved), `Best5 = 4.7189 Å` (`+0.1054 Å` worse), `rna_lddt = 0.6254` (`-0.0029` worse).
  - **`Route D — Same-NT-Shuffled`**: `Mean5 = 5.1499 Å` (`+0.0620 Å [-0.0017, +0.1518]` vs Parent), `rna_lddt = 0.6254` (`-0.0029`).
  - **Contextual LM Effect (`Real − Same-NT-Shuffled`)**: **`-0.0017 Å [-0.0049, +0.0012]` (`9/20`)**, **`Best5 = -0.0003 Å [-0.0073, +0.0048]` (`5/20`)**, **`lDDT = -0.00003` (`3/20`)** — **indistinguishable from zero** even on hard targets (`Mean5 > 4 Å`, `n=11`: `-0.0044 Å [-0.0091, +0.0003]`) and no-2D-prior targets (`n=3`: `-0.0054 Å [-0.0186, +0.0023]`).

**Why this happened (Scientific Convergence with Literature):**
1. Our system **already exploits `RiNALMo`** at the two places where sequence language models provide maximum leverage: (a) upstream 2D `RFMcoFold` (feeding 24-ch pair/LW probabilities across 12 Pairformer depths) and (b) Stage 1B RNA 3D template retrieval (`build_rna_tpl_v2.py`).
2. In the **no-RNA-MSA** regime with a frozen diffusion head, injecting a `0.5%` residual perturbation into `s_trunk` acts as an uncalibrated single-representation drift (`+0.060 Å` regression identically for both Real and Shuffled!) rather than supplying decodable 3D global geometry — directly echoing the independent OpenReview `AIDO.RNA` ablation (`p.6–7`, where late-stage RNA-LM fusion without RNA MSA scored `TM 0.431` vs `0.450` for the no-MSA fine-tuned baseline, and only helped when combined with RNA MSA `0.472 vs 0.441`).

**Actionable Decision:**
- **KILL** direct `RiNALMo` trunk/diffusion injection on the current no-RNA-MSA `V1-0630 + R1V2` branch — saving H800 GPU-days and avoiding a `+0.06 Å` regression on Stage 1B `T*`.
- **Reopen trigger (strictly conditional)**: Only re-test if a future H800 architecture enables **real RNA MSA (`M_H`) + joint trunk/diffusion co-adaptation** (where MSA × LM synergy is scientifically plausible).
- **Higher-ROI Immediate Alternatives Identified by Our 20-Block Eval**:
  1. **RNA-only `Hpolish`**: Unsteered `armC@500` produced `666 <1.5 Å` and `977 <2.0 Å` clashes across the 20 pure-RNA eval blocks (`8hzd` alone had `282` severe clashes at `0.80 Å` RMSD), making our verified RNA-only `Hpolish` tail an immediate free geometry win.
  2. **Route F (SIRGE-Style Frozen `RiNALMo` + SE(3) Geometry 3D Candidate Reranker)**: Zero 3D trunk/diffusion edits, targeting the observed **`0.4744 Å`** `Mean5 − Best5` recoverable gap (`4/20` blocks with `gap > 1.0 Å`: `6gzk 1.49 Å`, `8tsv 1.17 Å`, `2mi0 1.03 Å`, `2n6w 1.02 Å`).

---

## 2. Dataset Split & Physical-Chain `RiNALMo Giga v1` Cache Provenance

Source: [split_and_cache_manifest.json](eval/split_and_cache_manifest.json) (strictly pre-2025-06-30 `train_abc_clean_v2.jsonl`).

- **Strict `block_g`-Disjoint Pure-RNA Split (`35 ≤ L ≤ 384`, `n_prot_tokens == 0`)**:
  - **Train**: `32` disjoint `block_g`s (`42` rows; 1 balanced rep/block = `32` blocks used in Gate 0b & Gate 1).
  - **Gate-0 Screen**: `12` disjoint `block_g`s (**`12/12` individual PDBs unseen by `armC@500`**).
  - **Gate-1 Eval**: `20` disjoint `block_g`s (**`20/20` individual PDBs unseen by `armC@500`**).
  - *Transparency note*: Because H800's `armC@500` block sampler visited `≥1` PDB from all 273 pure-RNA blocks (`20–384 nt`), Screen & Eval blocks are strictly disjoint from the LM Train blocks and consist 100% of individual PDBs unseen by `armC@500` (incremental diagnostic over frozen parent `armC@500`).
- **RiNALMo Extraction**: `90` unique physical RNA chains extracted in `13.1 s` via official `RiNALMo Giga v1` (`protenix1` env, FP32 compute, float16 store), including `3j28` (`L = 1,533 nt`, 2-window `win=1022 / stride=768 / end-anchored / triangular blend`, `adj_cos_mean = 0.65`, `finite_all = True`).

---

## 3. Gate 0a — Complete 8/8 Engineering & Invariance Audit

Source: [gate0a_engineering_audit.json](eval/gate0a_engineering_audit.json) (`99.4 s` on RTX 4090 GPU 0).

| # | Check | Target(s) | Measured Result | Gate |
|---|---|---|---|---|
| 1 | Frozen host (4,174 tensors) & parent `armC@500` SHA | All | `base_4174_intact = True`, `parent_armC_sha_unchanged = True` | **PASS** |
| 2 | Step-0 strict bit-equivalence (`Off` vs `Zero-Init B32+D`) | `4xw7` | `max\|ds\| = 0.000e+00`, `max\|dz\| = 0.000e+00`, `\|dloss\| = 0.000e+00` | **PASS** |
| 3 | Non-zero `B32+D` `z_diff` & `distogram` invariance | `4xw7` | `z_diff_invar = 0.000e+00`, `disto_invar = 0.000e+00` | **PASS** |
| 4 | Joint `B32+D` single-backward vs separate-backward parity + Step-2 `down.grad` | `4xw7` | `joint_diff_B = 0.000e+00`, `joint_diff_D = 0.000e+00`, `\|\|down.grad\|\| = 6.64e-4` | **PASS** |
| 5 | Phase-1 RNP Full-Assembly Hard Bypass (non-zero `B32+D`) | `1urn`, `2mfe` | `diff_s = 0.000e+00`, `diff_z = 0.000e+00` (`1urn` & `2mfe`) | **PASS** |
| 6 | Long-chain `L > 1022` sliding window → 384 spatial crop gather | `3j28` (`1,533 → 384`) | `matched = 384/384`, `max_diff = 0.000e+00` | **PASS** |
| 7 | Multi-chain independence + Route `C` pair bilinear recompute grad | `1f27` (2 chains, 452 pairs) | `\|\|C.out_proj.grad\|\| = 1.6357e-7` (`> 0`) | **PASS** |
| 8 | Per-row `1%` relative RMS clamp + BF16 write-back + `shuffled_nt` norm parity | `4xw7` | `BF16 nz = 1.000` (B32 & D), `rel_rms <= 0.005`, `shuf_norm_diff < 1e-4` | **PASS** |

---

## 4. Gate 0b — Joint `B32` vs `D` Screening & Conditional Route `C` Probe (12 Disjoint Screen Blocks)

Source: [gate0b_b32_vs_d_and_c_probe.json](eval/gate0b_b32_vs_d_and_c_probe.json) (`462.5 s` on RTX 4090 GPU 0; `sigma in {1.5, 12.0} × 2 draws`, exact paired noise).

| Route | Screen `rel_rms` | vs `Zero` (`n_win/12`) | vs `Same-NT-Shuffled` (`n_win/12`) | vs `NT+Pos-Only` (`n_win/12`) | Long-Range Disto CE vs Shuf | Gate 0b (`≥9/12`) |
|---|---:|---:|---:|---:|---:|---|
| **`B32`** (block 32 `s_cur`) | `0.00108` | `-0.0157%` (`8/12`) | `-0.0072%` (`7/12`) | `-0.0126%` (`8/12`) | `0.0000%` (invariant) | **FAIL** |
| **`D`** (pre-diff `s_trunk`) | `0.00016` | `-0.0152%` (`8/12`) | `-0.0079%` (`7/12`) | `-0.0132%` (`8/12`) | `0.0000%` (invariant) | **FAIL** |
| **`C`** (cond. `z_st` rank-16) | `0.00117` | `-0.0061%` (`7/12`) | `-0.0041%` (`7/12`) | — | `-0.0026%` (`6/12`) | **FAIL** |

*Why we proceeded to a fast 9-minute Gate 1 check on `D`*: Because `s_trunk` had large RMS and Gate 0b froze a random `1280→32` down-projection, `D` only wrote `0.016%` rel RMS yet aligned directionally across all 3 negative controls and matched `B32` (`-0.0005%`). Caching the 32 frozen `n_cycle=10` trunks allowed full 128-step `AdamW` (`down + up`) + 20-block `S5` verification in under 9 minutes on Dual 4090s to remove all residual doubt.

---

## 5. Gate 1 — Definitive 128-Update Dual-4090 Training & 20-Block `S5` Evaluation

Sources: [eval20_parent_armC_s5.json](eval/eval20_parent_armC_s5.json), [g1_D_real_r32_s20261227.json](eval/g1_D_real_r32_s20261227.json), [g1_D_shuf_r32_s20261227.json](eval/g1_D_shuf_r32_s20261227.json).
Both arms trained `128` effective updates (`grad_accum=4`, `512` micro-draws = 16 epochs over 32 Train blocks, `lr=0.01`, cosine schedule, `EMA=0.95`, `r=32`, reaching full `rel_rms = 0.00500` operating envelope by step 64) under identical frozen `armC@500` trunks (`n_cycle=10`), identical schedule, and identical noise seeds.

### 5.1 Main Block-Equal `S5` Comparison (`n = 20` Strictly Disjoint Pure-RNA Blocks, `n_cycle=10, B=5, N_step=200`)

| Arm | `Mean5 C1' RMSD` | `Δ Mean5` vs Parent (95% Boot CI) | `Best5 RMSD` | `Mean5 rna_lddt` | `Ensemble Div` | `cl15 / cl20` | `base_4174_intact` |
|---|---:|---|---:|---:|---:|---:|---|
| **`Parent armC@500 (Off)`** | **`5.0879 Å`** | `0.0000 Å` | **`4.6135 Å`** | **`0.6283`** | `1.5114 Å` | `666 / 977` | `True` |
| **`Route D — Real RiNALMo`** | `5.1482 Å` | **`+0.0604 Å [-0.0035, +0.1495]`** (`10/20` win) | `4.7189 Å` | `0.6254 (-0.0029)` | `1.5755 Å` | `658 / 971` | `True` |
| **`Route D — Same-NT-Shuffled`** | `5.1499 Å` | **`+0.0620 Å [-0.0017, +0.1518]`** (`9/20` win) | `4.7192 Å` | `0.6254 (-0.0029)` | `1.5428 Å` | `663 / 968` | `True` |

### 5.2 Paired Contextual LM Isolation (`Real − Same-NT-Shuffled`, 10,000 Block Bootstrap)

| Slice | `n` | `Δ Mean5 (Real − Shuf)` [95% CI] | `n_win` (`Real < Shuf`) | `Δ lDDT (Real − Shuf)` | Verdict |
|---|---:|---|---:|---:|---|
| **All Disjoint Eval Blocks** | 20 | **`-0.0017 Å [-0.0049, +0.0012]`** | `9 / 20` | **`-0.00003`** (`3/20`) | **NULL / KILL** |
| Hard Targets (`Parent Mean5 > 4 Å`) | 11 | `-0.0044 Å [-0.0091, +0.0003]` | `8 / 11` | `~0.000` | **NULL / KILL** |
| No 2D Prior (`prior == disabled`) | 3 | `-0.0054 Å [-0.0186, +0.0023]` | `1 / 3` | `~0.000` | **NULL / KILL** |
| `Best5` All Eval Blocks | 20 | `-0.0003 Å [-0.0073, +0.0048]` | `5 / 20` | — | **NULL / KILL** |

**Final Decision**: **KILL** direct `RiNALMo` injection (`Routes D, B32, C`) on the current no-RNA-MSA `Protenix V1-0630 + R1V2` architecture; do **not** spend H800 compute on this branch; keep `RiNALMo` at its proven upstream roles (`RFMcoFold` 2D + `build_rna_tpl_v2` RNA 3D template retrieval) and focus next on **H800 Stage 1B `T*` + RNA-only `Hpolish` + optional Route F (`SIRGE`-style candidate reranker)**.
