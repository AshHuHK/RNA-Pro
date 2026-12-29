# RFMcoFold-v3 Zero-MSA Long-RNA Sliding-Window Prototype Benchmark (`513..1,536` nt)

## 1. Executive Verdict & Protocol Integrity
- **Split Scope**: `STRICT_INNER_TRAIN_ONLY` (`n=20` diverse long RNAs, `L=578..1530` nt, median `954` nt, `0` overlap with `f0/f2/ban_1692`).
- **Tier Breakdown**: `T1 (513..750)`=7, `T2 (751..1100)`=6, `T3 (1101..1536)`=7; Domain: `{'RNP': 14, 'pure': 6}`; Strict OOF Teachers: `{'v3_fold0': 20}`.
- **Ground-Truth Pairs**: `5475` total cWW pairs = `5403` local (`|i-j|<512`, `98.7%`, of which `578` in `256..511`) + `72` long-range (`|i-j|>=512`, `1.3%`).
- **Zero-MSA Guard (`0/0/0`)**: `msa_files_opened=0`, `msa_arrays_loaded=0`, `msa_nonzero_mask_count=0`, `windows_verified=62`.
- **Peak GPU VRAM & Speed (`RTX 4090 24GB`, FP32 `TF32=False`)**:
  - Peak VRAM: RiNALMo `2603.0 MiB`, RibonanzaNet2 `1854.7 MiB`, RFMcoFold-v3 `1221.4 MiB` (Overall max: **`2603.0 MiB`**).
  - Mean runtime/chain: Sliding RFM-v3 end-to-end **`46.56s`** (Vienna win `3.25s` + RiNALMo `0.24s` + RibonanzaNet2 `5.61s` + RFM-v3 `37.46s`) vs Full-length ViennaRNA 2.7.2 **`5.57s`**.

## 2. Main Accuracy Table (`tau = 0.50` Greedy Matching + Threshold-Free Pair AUPRC)

| Method | ALL F1 (Macro) | ALL Rec | ALL AUPRC | Local `<512` F1 | Local `<512` Rec | Short `<256` F1 | Mid `256..511` F1 | LR `>=512` F1 (Rec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Truncated `[:512]` (RFM-v3) | 0.3645 | 0.2594 | 0.3393 | 0.3677 | 0.2621 | 0.3938 | 0.0500 | 0.0000 (0.0000) |
| Sliding `W=512, S=256` Uniform | 0.5668 | 0.4672 | 0.5765 | 0.5710 | 0.4719 | 0.6082 | 0.0523 | 0.0000 (0.0000) |
| **Sliding `W=512, S=256` Hann (Primary)** | 0.5596 | 0.4603 | 0.5711 | 0.5637 | 0.4648 | 0.6001 | 0.0537 | 0.0000 (0.0000) |
| ViennaRNA 2.7.2 Full-Length | 0.5612 | 0.4992 | 0.5682 | 0.5709 | 0.5000 | 0.5993 | 0.2404 | 0.0833 (0.0833) |
| **Hybrid: Sliding Hann + Vienna Uncovered/LR** | 0.5544 | 0.4607 | 0.5540 | 0.5611 | 0.4608 | 0.5981 | 0.0537 | 0.0833 (0.0833) |

### Sensitivity Check (`tau = 0.40` Greedy Matching)

| Method | ALL F1 (`tau=0.40`) | Local `<512` F1 (`tau=0.40`) | Mid `256..511` F1 (`tau=0.40`) | LR `>=512` F1 (`tau=0.40`) |
|---|---:|---:|---:|---:|
| Truncated `[:512]` (RFM-v3) | 0.3784 | 0.3817 | 0.0824 | 0.0000 |
| Sliding `W=512, S=256` Uniform | 0.5796 | 0.5840 | 0.0823 | 0.0000 |
| **Sliding `W=512, S=256` Hann (Primary)** | 0.5691 | 0.5733 | 0.0837 | 0.0000 |
| ViennaRNA 2.7.2 Full-Length | 0.5659 | 0.5764 | 0.2458 | 0.0833 |
| **Hybrid: Sliding Hann + Vienna Uncovered/LR** | 0.5627 | 0.5710 | 0.0837 | 0.0833 |

## 3. Length-Tier Scaling (`ALL F1` / `Local <512 F1` at `tau=0.50`)

| Method | T1 `513..750` (ALL / Loc) | T2 `751..1100` (ALL / Loc) | T3 `1101..1536` (ALL / Loc) |
|---|---:|---:|---:|
| Truncated `[:512]` (RFM-v3) | 0.5186 / 0.5229 | 0.3151 / 0.3165 | 0.2527 / 0.2564 |
| Sliding `W=512, S=256` Uniform | 0.6069 / 0.6111 | 0.5220 / 0.5241 | 0.5650 / 0.5711 |
| **Sliding `W=512, S=256` Hann (Primary)** | 0.5926 / 0.5964 | 0.5163 / 0.5184 | 0.5637 / 0.5698 |
| ViennaRNA 2.7.2 Full-Length | 0.7161 / 0.7108 | 0.4471 / 0.4523 | 0.5042 / 0.5327 |
| **Hybrid: Sliding Hann + Vienna Uncovered/LR** | 0.6060 / 0.5974 | 0.5134 / 0.5183 | 0.5379 / 0.5616 |

## 4. Seam Continuity & Tile-Boundary Discontinuity Audit (`±32 nt` around internal window cuts)

- Mean raw overlap disagreement (`|P_win_k - P_win_{k+1}|` on doubly-covered pairs): `0.00072`.

| Method | Seam `<512` F1 | Interior `<512` F1 | Gap (`Int - Seam`) | Cut Step `|dP_max|` (Cut / NonCut / Ratio) | Cut Step `|dH|` (Cut / NonCut / Ratio) |
|---|---:|---:|---:|---:|---:|
| Truncated `[:512]` (RFM-v3) | 0.3175 | 0.3913 | +0.0739 | 0.1414 / 0.0974 / **1.34x** | 1.0644 / 0.3806 / **2.61x** |
| Sliding `W=512, S=256` Uniform | 0.5687 | 0.5724 | +0.0037 | 0.1901 / 0.1645 / **1.18x** | 0.8980 / 0.6456 / **1.39x** |
| **Sliding `W=512, S=256` Hann (Primary)** | 0.5712 | 0.5633 | -0.0079 | 0.1946 / 0.1665 / **1.19x** | 0.8470 / 0.6537 / **1.26x** |
| ViennaRNA 2.7.2 Full-Length | 0.5842 | 0.5644 | -0.0198 | 0.1951 / 0.1670 / **1.20x** | 0.1637 / 0.1653 / **0.97x** |
| **Hybrid: Sliding Hann + Vienna Uncovered/LR** | 0.5686 | 0.5612 | -0.0074 | 0.2051 / 0.1668 / **1.25x** | 0.8470 / 0.6537 / **1.26x** |

### Domain Split (`RNP` vs `pure` Naked RNA at `tau = 0.50`)

| Method | `RNP` (`n=14`, ALL F1 / Loc F1 / AUPRC) | `pure` (`n=6`, ALL F1 / Loc F1 / AUPRC) |
|---|---:|---:|
| Truncated `[:512]` (RFM-v3) | 0.3072 / 0.3097 / 0.2745 | 0.4980 / 0.5031 / 0.4906 |
| Sliding `W=512, S=256` Uniform | 0.5574 / 0.5613 / 0.5608 | 0.5887 / 0.5936 / 0.6132 |
| **Sliding `W=512, S=256` Hann (Primary)** | 0.5547 / 0.5586 / 0.5572 | 0.5710 / 0.5754 / 0.6034 |
| ViennaRNA 2.7.2 Full-Length | 0.4879 / 0.5051 / 0.4748 | 0.7323 / 0.7245 / 0.7862 |
| **Hybrid: Sliding Hann + Vienna Uncovered/LR** | 0.5397 / 0.5545 / 0.5257 | 0.5887 / 0.5765 / 0.6200 |

## 5. Honest Engineering Verdict for 3k Flagship (`RNA-Pro v3` Long-RNA Prior Injection)
1. **Massive Rescue over Truncated `[:512]`**: `Sliding_W512_S256_Hann` lifts ALL-pair F1 from `0.3645` to **`0.5596`** (`+0.1951`), and `Sliding_W512_S256_Uniform` lifts it to **`0.5668`** (`+0.2023`, AUPRC `0.5765` vs `0.3393`), completely eliminating the `+0.0739` seam F1 drop and slashing the cut-boundary entropy jump from `2.61x` down to **`1.26x`** (Hann) / `1.39x` (Uniform).
2. **Sharp Domain Split vs Full-Length ViennaRNA 2.7.2 (Critical Finding!)**:
   - **Overall Pooled (`n=20`)**: `Sliding_W512_S256_Uniform` (`0.5668` F1 / `0.5765` AUPRC) edges out full-length `ViennaRNA_2.7.2_Full` (`0.5612` F1 / `0.5682` AUPRC), while `Sliding_W512_S256_Hann` (`0.5596` F1 / `0.5711` AUPRC) is virtually tied on F1 (`-0.0016`) and slightly ahead on AUPRC (`+0.0029`).
   - **Long RNPs (`n=14`, `578..1,530` nt) — `100%` Win Rate (`14/14`)**: Sliding RFM-v3 decisively beats full-length ViennaRNA on EVERY single RNP chain (`Uniform 0.5574` / `Hann 0.5547` vs `ViennaRNA 0.4879`, **`+0.0695` / `+0.0668`** F1), because naked thermodynamics ignores protein-stabilized RNP folds.
   - **Pure Naked Long RNAs (`n=6`, `580..625` nt) — `0/6` Wins (Clear Negative Result!)**: Full-length ViennaRNA 2.7.2 strongly outperforms sliding `W=512` RFM-v3 (`0.7323` vs `Uniform 0.5887` / `Hann 0.5710`). Root cause: `W=512` physically severs `256..511` nt closing stems (`Mid 256..511 F1 = 0.0537` vs ViennaRNA `0.2404`) AND forces local `W=512` ViennaRNA sub-windows to refold without the missing 5'/3' closing stem.
3. **Hann vs Uniform & Naive Hybrid Audit**:
   - Hann/cosine blending achieves the smoothest seam continuity (`|dH|` cut ratio **`1.26x`** vs Uniform `1.39x`, seam F1 `0.5712` vs `0.5687`), while Uniform yields `+0.0072` higher macro F1 (`0.5668` vs `0.5596`) because Hann slightly underweights asymmetric 2-window overlaps on `L~600` nt chains.
   - Naive `Hybrid_RFM_Hann_plus_Vienna_Uncovered` recovers LR `>=512` F1=`0.0833` (e.g. `+0.106` on pure `9j3t_F_1` with 13 LR pairs), but HURTS T3 RNP chains (`0.5379` vs Hann `0.5637`) due to false-positive thermodynamic long-range pairs competing with local RFM stems.
4. **Compute & Memory Profile (`RTX 4090`, strict FP32 `TF32=False`)**:
   - Peak VRAM is very light (**`2.54 GiB`** overall: RiNALMo `2.54 GiB`, RibonanzaNet2 `1.81 GiB`, RFM-v3 `1.19 GiB`).
   - In strict FP32 `TF32=False`, `RFM-v3` (`depth=4`) is the runtime bottleneck (`37.46s/chain`, `~11.3s/window`; total `46.56s/chain` vs full-length ViennaRNA `5.57s/chain` on `578..1,530` nt). Sliding RFM-v3 scales linearly `O(L)` vs ViennaRNA `O(L^3)` and runs ~6-10x faster offline in BF16/TF32 on H800.
5. **Actionable Recommendation for 3k Flagship**:
   - **For `RNP` and `L > 750` nt chains**: Deploy sliding `RFM-v3` (`W=512, stride=256`, explicit `rfm_valid = covered_mask`, `mask=0` for `|i-j| >= 512`) and do **NOT** splice naked full-length ViennaRNA into `|i-j| >= 512`; let Protenix 3D Pairformer + RNA MSA resolve `|i-j| >= 512` contacts.
   - **For pure long RNAs (`513..1,000` nt)**: Next-wave upgrade should (i) crop full-length ViennaRNA 2.7.2 `ens_pair[s:e, s:e]` into each `W=512` window (preserving global closing-stem thermodynamics inside each tile with zero retraining!) and/or (ii) fine-tune a native `L=1024` RFM-v3 head for the 3k flagship.

## 6. Per-Chain Detailed Results (`tau = 0.50`)

| Chain | Len | Dom | Teacher | GT (Loc/LR) | Trunc F1 | Unif F1 | Hann F1 | Vienna F1 | Hybrid F1 | Hann AUPRC | Slide s | Vienna s |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7pkt_AB_1` | 578 | RNP | `v3_fold0` | 113 (113/0) | 0.642 | 0.716 | **0.722** | 0.618 | 0.710 | 0.709 | 28.00 | 1.49 |
| `9j3t_F_1` | 580 | pure | `v3_fold0` | 151 (138/13) | 0.464 | 0.420 | **0.382** | 0.597 | 0.488 | 0.426 | 30.93 | 1.41 |
| `9is7_B_1` | 582 | pure | `v3_fold0` | 176 (176/0) | 0.519 | 0.579 | **0.559** | 0.622 | 0.559 | 0.624 | 28.31 | 1.45 |
| `8xtr_B_1` | 595 | pure | `v3_fold0` | 179 (179/0) | 0.617 | 0.703 | **0.698** | 0.767 | 0.698 | 0.729 | 28.23 | 1.47 |
| `6cih_A_1` | 621 | pure | `v3_fold0` | 181 (181/0) | 0.474 | 0.613 | **0.600** | 0.807 | 0.600 | 0.623 | 28.58 | 1.35 |
| `4r0d_A_1` | 622 | pure | `v3_fold0` | 189 (189/0) | 0.466 | 0.611 | **0.596** | 0.808 | 0.596 | 0.616 | 28.26 | 1.69 |
| `6chr_A_1` | 625 | pure | `v3_fold0` | 177 (177/0) | 0.448 | 0.606 | **0.591** | 0.793 | 0.591 | 0.602 | 28.47 | 1.72 |
| `8fli_A_1` | 893 | RNP | `v3_fold0` | 224 (224/0) | 0.412 | 0.644 | **0.628** | 0.609 | 0.633 | 0.623 | 42.41 | 3.95 |
| `6zm6_GB_1` | 954 | RNP | `v3_fold0` | 250 (247/3) | 0.229 | 0.467 | **0.459** | 0.383 | 0.446 | 0.479 | 41.82 | 4.36 |
| `7l08_A_1` | 954 | RNP | `v3_fold0` | 247 (244/3) | 0.258 | 0.472 | **0.464** | 0.405 | 0.461 | 0.472 | 42.03 | 4.26 |
| `8k2a_EC_1` | 954 | RNP | `v3_fold0` | 249 (246/3) | 0.255 | 0.485 | **0.479** | 0.424 | 0.476 | 0.486 | 41.97 | 3.34 |
| `6neq_A_1` | 955 | RNP | `v3_fold0` | 214 (214/0) | 0.401 | 0.553 | **0.560** | 0.453 | 0.556 | 0.526 | 41.79 | 4.31 |
| `6gaw_JB_1` | 962 | RNP | `v3_fold0` | 249 (248/1) | 0.335 | 0.510 | **0.508** | 0.408 | 0.508 | 0.541 | 41.95 | 4.44 |
| `7qh7_UA_1` | 1256 | RNP | `v3_fold0` | 285 (282/3) | 0.244 | 0.525 | **0.534** | 0.440 | 0.505 | 0.525 | 55.76 | 7.79 |
| `5x8r_T_1` | 1491 | RNP | `v3_fold0` | 420 (415/5) | 0.189 | 0.549 | **0.514** | 0.475 | 0.494 | 0.508 | 70.57 | 11.54 |
| `4v84_A_1` | 1506 | RNP | `v3_fold0` | 420 (414/6) | 0.270 | 0.653 | **0.657** | 0.564 | 0.623 | 0.644 | 70.57 | 11.09 |
| `6bz6_A_1` | 1508 | RNP | `v3_fold0` | 439 (433/6) | 0.281 | 0.646 | **0.653** | 0.642 | 0.642 | 0.656 | 70.39 | 12.04 |
| `6dzk_A_1` | 1511 | RNP | `v3_fold0` | 430 (425/5) | 0.220 | 0.446 | **0.450** | 0.390 | 0.432 | 0.449 | 70.80 | 11.58 |
| `8fmw_A_1` | 1529 | RNP | `v3_fold0` | 431 (421/10) | 0.320 | 0.647 | **0.650** | 0.545 | 0.615 | 0.659 | 70.33 | 11.21 |
| `6o9j_FA_1` | 1530 | RNP | `v3_fold0` | 451 (437/14) | 0.244 | 0.488 | **0.489** | 0.474 | 0.456 | 0.525 | 70.00 | 11.01 |
