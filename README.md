# RNA-Pro: High-Capacity Protenix V1-0630 RNA & RNP Co-Folding, Certified TBM, Dual-Track Distillation & Multimodal TFG

> **Strict Scientific Discipline & Zero-Leakage Firewall**:
> - Base checkpoint: `protenix_base_20250630_v1.0.0.pt` (strict pre-cutoff `<= 2025-06-30` training corpus `train_abc_clean_v2.jsonl`, `7,413` bioassemblies + audited `<5Å` hub-capped `onehop_5A_clean_pool_v1.jsonl`, `1,873` non-RNA RBP assemblies).
> - All development evaluations use strict deterministic FP32 (`TF32=False`, `C10/S5/200`), identical `MSADrawTape` + `DiffusionTape`, dual O3'-P denominators (`1,613` legacy / `1,622` covalent), and cryptographic SHA-256 receipts (`SHA256SUMS`).
> - **`E=2026` (`>= 2026-01-01`), `Sealed71`, `Lockbox`, and `MC-BlindTest` remain 100% SEALED and UNTOUCHED.**

---

## 1. Repository Map

| Directory | Contents |
| :--- | :--- |
| `docs/` | Complete Master Reports, 3-party (`AGY × Codex #1 × Codex #2`) converged architecture & V2/V3 Master Plan blueprints, TBM Search3D v2 integration report, TFG bridge & anti-rigidity report, RiNALMo Gate 0/1 falsification report, and RNA MSA acceleration analysis. |
| `flagship_v1_0630/` | Flagship V1-0630 Final (`Option β`, `2,500 × 8 = 20,000` crops on 2× H800, `36/47/12/5`, `IndClip`, explicit global-denominator DDP sync): full training/dataset/audit/Stage-2 scripts, `onehop_audit/` receipts, 5/5 2×H800 smoke receipt, Stage-1 same-tape 3-arm `D=2025H2 (23/23)` eval JSONs, Stage-2 same-coordinate `frozen_v1` vs `nat125` eval JSONs, and `SHA256SUMS_LAUNCH` / `SHA256SUMS_STAGE12`. |
| `big_lever_ablations/` | Complete paired ablation scripts & verified eval JSONs for `T001@2000` (`U-NoRFM` vs `U-CleanRFM` on `D=2025H2` & clean `Inner-Val v2`), `T002` (`NativeRNATemplateEmbedder`), `T003` (`IndClip` + `t3>=0.25` inference-only falsification), and `T004` (`ConfidenceHead` 5-head zero-variance comparison). |
| `tbm_search3d_v2_adapter/` | Newly refreshed `P0 Unbounded GPU Search3D v2 (tm_mode=1)` audit summaries + sealed H800 certified template adapter (`h800_tbm_adapter/`: `H3` physical `ledger/` vs `accepted/<build_id>/` split + `attach_verified`, `H2` 111-col `V2RNATemplateBridge` vs 108-col `NativeRNATemplateEmbedder` contract suite, `H1a` shadow reranker). |
| `tfg_v1_0630_bridge/` | Verified `V1-0630` Training-Free Guidance (`v3_tfg_core.py`: PCGrad + Dead-Zone + Ensemble W2 + RNA-only `Hpolish`) bridge (`0.000e+00 Å` zero-guidance parity, `~40×` startup acceleration, `2.78×–2.86×` anti-rigidity pass) and evaluation artifacts. |
| `phase5_rnp_directx0_cohort/` | **NEW (2026-12-29 Live Track)**: Phase 5 Card #5 independent post-cutoff RNP cohort (`[2025-12-01, 2026-12-01)`) & Zero-VJP Direct-`x_0` RNA 2D × RNA MSA (`Raw protenix-v2.pt`) pre-locks (`v1.0` + `Errata v1.1–v1.5`), audited Gate 0–2 code, frozen Gate 1 live receipts (`1,184` window -> Track 1 `N=0` / Track 2 `N=12` conditional), and Gate 2 offline `v1` package. See [`docs/PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md`](docs/PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md). |

*(Model checkpoints `.pt`, raw coordinate `.npz`, and sealed evaluation data are intentionally excluded via `.gitignore`.)*

---

## 2. Verified Milestone Results — `Flagship V1-0630 Final` (`D=2025H2`, 23 Unseen Post-Cutoff Structures)

All three arms evaluated under the **exact same `eval_t001.py` `D2025H2|RNA_MSA_ON` random tape** (`FP32`, `C10/S5/200`, independently re-scored by Codex #1 & Codex #2 to `< 1e-14` max lDDT diff):

| Metric (`D=2025H2`, 23 targets) | `M = Raw+MSA` (same tape) | `C = T001@2000` (same tape) | **`F = Flagship@2500`** (pre-registered endpoint) | `F − M` Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Pure RNA (12)** T1 / M5 / O5 | `0.5742 / 0.5705 / 0.5793` | `0.5716 / 0.5763 / 0.5887` | **`0.5864 / 0.5882 / 0.6040`** | `+0.0122 / +0.0177 / +0.0247` |
| **Pure RNA Novel-6** T1 / M5 / O5 | `0.4472 / 0.4435 / 0.4517` | `0.4449 / 0.4538 / 0.4725` | **`0.4759 / 0.4779 / 0.5013`** | `+0.0286 / +0.0344 / +0.0496` |
| **RNP RNA (11)** T1 / M5 / O5 | `0.6258 / 0.6356 / 0.6681` | `0.6356 / 0.6570 / 0.6931` | **`0.6555 / 0.6705 / 0.6965`** | **`+0.0297 / +0.0349`** (`9/11W`, `wLOO +0.0046/+0.0106`) |
| **RNP Interface (11)** T1 / M5 / O5 | `0.4288 / 0.4288 / 0.4471` | `0.4105 / 0.4394 / 0.4719` | **`0.4640 / 0.4575 / 0.4910`** | **`+0.0351 / +0.0286`** (**`9/11W`, `p=0.0322`, `LCB95=+0.0085`, 6/6 subgates PASS**) |
| **RNP Protein (11)** T1 / M5 | `0.8287 / 0.8285` | `0.8267 / 0.8276` | **`0.8298 / 0.8309`** | **`+0.0011 / +0.0024`** (5% clean 1-Hop RBP prevents forgetting) |
| **RNP Complex (11)** T1 / M5 | `0.7639 / 0.7638` | `0.7606 / 0.7652` | **`0.7706 / 0.7704`** | `+0.0067 / +0.0065` |
| **Top-1 O3'-P Covalent Breaks** (RNA/RNP) | `0.0000 / 0.0053` | `0.0000 / 0.0114` | **`0.0000 / 0.0000` (`0/1,622`)** | **4/4 O3'-P gates PASS** |
| **Formal 20-Gate Pass Count (vs `M`)** | — | `8/20` (`T1 3/10, M5 5/10`) | **`11/20` (`T1 6/10, M5 5/10`)** | `+3` Top-1 gates over `C` |
| **Stage-2 `ConfidenceHead` (`nat125`)** | — | — | **`RETAIN_FROZEN_V1`** | `0/23` Top-1 switches (`0.00e+00` frozen parity) |

### Key Open Limitations & 3-Party Converged Master Plan (`docs/`)
See the complete multi-round converged Master Plan [`docs/RNA_Pro_终极升级总方案_V2底座_Search3Dv2_TFG回灌蒸馏与全栈优化_20261229.md`](docs/RNA_Pro_终极升级总方案_V2底座_Search3Dv2_TFG回灌蒸馏与全栈优化_20261229.md) (signed off by `AGY × Codex #1 §275 × Codex #2 §287`):
1. **Phase 0 (`0.9–2.0h` GPU + CPU split)**: Rebuild strict super-component `Inner-Val v3` (mega 6,044-PDB component locked in Train; exact feasible matched-exposure step cap solved after graph closure) + 32-step `crop_size=512` VRAM/throughput probe (`<70 GiB`, fixed `diff_bs`) + same-coord clash/noise decomposition.
2. **Phase 1a/1b (`26.9–34.8h` matched-exposure core mainline)**: V2 clean base (clash loss reweighting, Pure RNA cluster-uniform sampling, decoupled `new_2d` schedule `floor 30% / rfm_drop 0.15`, selective long-RNP `crop_size=512`, `F3` large-RNP truth) + out-of-component `Native + Pairwise` ranking head (fixing `pairAcc 0.42` & `S1 > S5` inversion before evaluating `S5 -> S15`).
3. **Phase 2 (`H4 -> H3 -> H2` Certified TBM Plugin, `10.7–23.9h`)**: Strict per-fold full-pool re-search + `accepted/<build_id>/` + frozen-trunk 111-col `V2RNATemplateBridge` (only triggered if `>=32` independent supported pure-RNA components pass real-weight preflight; `Search3D v2` restricted to unseen inference shadow / audited non-PDB covariates).
4. **Phase 3 (Dual-Track Zero-Leakage Distillation — D1 High-Throughput Filtered Self-Distillation & D2 Privileged Experimental/Multi-Conformer TFG Fed Back Into Protenix)**: Strict `C − B` (+ `C − J`, `C − A`, separate `C+Hpolish vs C`) and Generation-vs-Reranking (`G − U > 0`, `G − J > 0`, beating same-pool reranking & equal-time unguided resampling) gates before scaling into `V3`.
5. **Phase 4 (`E=2026` Single Sealed Blind Test)**: Unlocked ONLY after all hard gates + repeat-seed confirmation + single frozen release candidate + explicit user approval.
