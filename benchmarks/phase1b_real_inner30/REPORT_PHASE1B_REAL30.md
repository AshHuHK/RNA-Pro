# Phase 1b 排序头 + Phase 2 TFG 多构象真实 30 靶 `S=10` 实战压测报告（严格 `inner_train`-Only）

- **严格防泄露范围**：全部 30 靶（跨 **29 个独立 `comp_id`**，`RNA=16 / RNP=9 / MIXED=5`，`L<=282`）严格取自 `inner_train.jsonl`（与 `f0/f1/f2/D/E` 及 `ban_1692` 零重叠），使用冻结 RAW 主干 `e850a6b1...` 生成 `300 + 300 = 600` 条真实 FP32 3D 结构；`RFM-v3` 2D 特征严格按 `routes.tsv` 无泄漏路由（18 靶 `v3_fold0/v3_fold1` + 12 靶经独立核验与 `v3_train_full.jsonl` 零 PDB/零序列重叠的 `v3_train_full`）；零修改只读 `$HUB/node4090/phase1b_ranking/`。

## 一、四路协同总表（`30` 靶 / `29` 独立 `comp_id` / `S=10`，严格 5×4 分组嵌套 CV）

| 方案 | Top-1 RNA lDDT | Top-1 主效用 | Oracle-10 RNA lDDT | Mean-10 RNA lDDT | 池多样性 `pwRMSD (Å)` | Top-1 `Clash>0.005` | Top-1 `O3'-P==0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RAW_S10 + Native` | `0.7135` | `0.6732` | `0.7287` | `0.7082` | `1.73` | `46.7%` | `90.0%` |
| `RAW_S10 + Phase1b_CV` | `0.7146` | `0.6740` | `0.7287` | `0.7082` | `1.73` | `46.7%` | `93.3%` |
| `TFG_MultiConf_S10 + Native` | `0.5233` | `0.4995` | `0.6576` | `0.5298` | `8.01` | `0.0%` | `100.0%` |
| `TFG_MultiConf_S10 + Phase1b_CV` | `0.6290` | `0.5980` | `0.6576` | `0.5298` | `8.01` | `0.0%` | `100.0%` |

### `comp_id` 聚类配对 Bootstrap（`B=2000`，`29` 独立分量）

| 对照 | 指标 | 均值差 `Δ` | `95% CI` | `P(Δ>0)` | 胜 / 平 / 负 |
|---|---|---:|---|---:|---|
| `RAW+P1b vs RAW+Native` | `rna_lddt` | `+0.0011` | `[-0.0043, +0.0063]` | `0.667` | `15/5/10` |
| `RAW+P1b vs RAW+Native` | `utility` | `+0.0008` | `[-0.0052, +0.0072]` | `0.605` | `13/5/12` |
| `RAW+P1b vs RAW+Native` | `clash_gt_0005` | `+0.0000` | `[-0.1000, +0.1000]` | `0.356` | `1/28/1` |
| `TFG+P1b vs RAW+Native` | `rna_lddt` | `-0.0846` | `[-0.1211, -0.0541]` | `0.000` | `4/0/26` |
| `TFG+P1b vs RAW+Native` | `utility` | `-0.0752` | `[-0.1109, -0.0468]` | `0.000` | `4/0/26` |
| `TFG+P1b vs RAW+Native` | `clash_gt_0005` | `-0.4667` | `[-0.6552, -0.2903]` | `0.000` | `0/16/14` |
| `TFG+P1b vs RAW+P1b` | `rna_lddt` | `-0.0857` | `[-0.1221, -0.0567]` | `0.000` | `5/0/25` |
| `TFG+P1b vs RAW+P1b` | `utility` | `-0.0760` | `[-0.1116, -0.0483]` | `0.000` | `5/0/25` |
| `TFG+P1b vs RAW+P1b` | `clash_gt_0005` | `-0.4667` | `[-0.6552, -0.3000]` | `0.000` | `0/16/14` |
| `TFG+P1b vs TFG+Native` | `rna_lddt` | `+0.1057` | `[+0.0612, +0.1506]` | `1.000` | `24/3/3` |
| `TFG+P1b vs TFG+Native` | `utility` | `+0.0984` | `[+0.0563, +0.1435]` | `1.000` | `24/3/3` |
| `TFG+P1b vs TFG+Native` | `clash_gt_0005` | `+0.0000` | `[+0.0000, +0.0000]` | `0.000` | `0/30/0` |
| `Oracle-10: TFG vs RAW` | `oracle10_rna_lddt` | `-0.0711` | `[-0.1005, -0.0457]` | `0.000` | `7/0/23` |

## 二、RAW_S10 池：4 模型族 × 4 档 Clash 罚项嵌套 CV 与 4 特征族消融

- **池最佳学习排序器**：`gbdt_pairwise` + `none`（`S=10` Top-1 效用 `0.6740` vs 原生 `0.6732`，`Δ=+0.0008`，`pairAcc_301=0.5920`；`S=5` 前缀 Top-1 效用 `0.6726` vs 原生 `0.6717`）。
- **OOF `RFM-v3` 先验覆盖**：`{'rfmv3_nomsa_chain_v3_train_full': 9, 'rfmv3_nomsa_asm_v3_train_full': 3, 'rfmv3_nomsa_chain_v3_fold1': 8, 'rfmv3_nomsa_chain_v3_fold0': 5, 'rfmv3_nomsa_asm_v3_fold1': 3, 'multichain_no_split_bypass': 1, 'rfmv3_nomsa_asm_v3_fold0': 1}`

### 4×4 模型族 × Clash 罚项全表（`all_4_families`）
| 模型族 | Clash 罚项 | Top-1 效用 | `Δ vs 原生` | Top-1 RNA lDDT | `pairAcc_301` | Top-1 `Clash>0.005` |
|---|---|---:|---:|---:|---:|---:|
| `native_baseline` | `none` | `0.6732` | `+0.0000` | `0.7135` | `0.5402` | `46.7%` |
| `native_baseline` | `soft_linear` | `0.6717` | `-0.0015` | `0.7123` | `0.5613` | `40.0%` |
| `native_baseline` | `soft_step` | `0.6738` | `+0.0006` | `0.7141` | `0.5264` | `40.0%` |
| `native_baseline` | `hard_lexicographic` | `0.6738` | `+0.0006` | `0.7141` | `0.5328` | `40.0%` |
| `linear_bt` | `none` | `0.6714` | `-0.0018` | `0.7140` | `0.5518` | `50.0%` |
| `linear_bt` | `soft_linear` | `0.6723` | `-0.0009` | `0.7150` | `0.5455` | `50.0%` |
| `linear_bt` | `soft_step` | `0.6667` | `-0.0065` | `0.7087` | `0.5486` | `43.3%` |
| `linear_bt` | `hard_lexicographic` | `0.6660` | `-0.0071` | `0.7091` | `0.5307` | `40.0%` |
| `mlp_ranknet` | `none` | `0.6699` | `-0.0033` | `0.7100` | `0.5423` | `50.0%` |
| `mlp_ranknet` | `soft_linear` | `0.6713` | `-0.0018` | `0.7121` | `0.5370` | `50.0%` |
| `mlp_ranknet` | `soft_step` | `0.6717` | `-0.0015` | `0.7113` | `0.5476` | `46.7%` |
| `mlp_ranknet` | `hard_lexicographic` | `0.6720` | `-0.0012` | `0.7116` | `0.5402` | `40.0%` |
| `gbdt_pairwise` | `none` | `0.6740` | `+0.0008` | `0.7146` | `0.5920` | `46.7%` |
| `gbdt_pairwise` | `soft_linear` | `0.6734` | `+0.0003` | `0.7121` | `0.5825` | `50.0%` |
| `gbdt_pairwise` | `soft_step` | `0.6733` | `+0.0001` | `0.7151` | `0.5729` | `40.0%` |
| `gbdt_pairwise` | `hard_lexicographic` | `0.6729` | `-0.0002` | `0.7146` | `0.5677` | `40.0%` |

### 4 特征族累积消融（`gbdt_pairwise` / `linear_bt`，`clash_mode=none`）
| 模型 | 特征族组合 | Top-1 效用 | `Δ vs 原生` | Top-1 RNA lDDT | `pairAcc_301` | Top-1 `Clash>0.005` |
|---|---|---:|---:|---:|---:|---:|
| `gbdt_pairwise` | `native_only` | `0.6646` | `-0.0086` | `0.7065` | `0.5180` | `53.3%` |
| `gbdt_pairwise` | `native_geom` | `0.6659` | `-0.0072` | `0.7058` | `0.5233` | `46.7%` |
| `gbdt_pairwise` | `native_geom_cons` | `0.6730` | `-0.0002` | `0.7154` | `0.5835` | `43.3%` |
| `gbdt_pairwise` | `all_4_families` | `0.6740` | `+0.0008` | `0.7146` | `0.5920` | `46.7%` |
| `linear_bt` | `native_only` | `0.6697` | `-0.0035` | `0.7111` | `0.4968` | `46.7%` |
| `linear_bt` | `native_geom` | `0.6697` | `-0.0035` | `0.7122` | `0.5190` | `50.0%` |
| `linear_bt` | `native_geom_cons` | `0.6722` | `-0.0010` | `0.7152` | `0.5624` | `53.3%` |
| `linear_bt` | `all_4_families` | `0.6714` | `-0.0018` | `0.7140` | `0.5518` | `50.0%` |

### 单族独立贡献 & 逐族留一消融（`gbdt_pairwise`, `clash_mode=none`）
| 子集 | 激活特征数 | Top-1 效用 | `Δ vs 原生` | Top-1 RNA lDDT | `pairAcc_301` |
|---|---:|---:|---:|---:|---:|
| `only_native` | `19` | `0.6646` | `-0.0086` | `0.7065` | `0.5180` |
| `only_geometry` | `14` | `0.6717` | `-0.0014` | `0.7138` | `0.5275` |
| `only_consensus` | `12` | `0.6738` | `+0.0006` | `0.7155` | `0.5999` |
| `only_rfm2d` | `10` | `0.6669` | `-0.0063` | `0.7089` | `0.4989` |
| `drop_native` | `36` | `0.6743` | `+0.0011` | `0.7161` | `0.5740` |
| `drop_geometry` | `41` | `0.6742` | `+0.0010` | `0.7145` | `0.5904` |
| `drop_consensus` | `43` | `0.6615` | `-0.0117` | `0.7040` | `0.5307` |
| `drop_rfm2d` | `45` | `0.6730` | `-0.0002` | `0.7154` | `0.5835` |

## 二、TFG_MULTICONF_S10 池：4 模型族 × 4 档 Clash 罚项嵌套 CV 与 4 特征族消融

- **池最佳学习排序器**：`gbdt_pairwise` + `none`（`S=10` Top-1 效用 `0.5980` vs 原生 `0.4995`，`Δ=+0.0984`，`pairAcc_301=0.7049`；`S=5` 前缀 Top-1 效用 `0.5306` vs 原生 `0.5126`）。
- **OOF `RFM-v3` 先验覆盖**：`{'rfmv3_nomsa_chain_v3_train_full': 9, 'rfmv3_nomsa_asm_v3_train_full': 3, 'rfmv3_nomsa_chain_v3_fold1': 8, 'rfmv3_nomsa_chain_v3_fold0': 5, 'rfmv3_nomsa_asm_v3_fold1': 3, 'multichain_no_split_bypass': 1, 'rfmv3_nomsa_asm_v3_fold0': 1}`

### 4×4 模型族 × Clash 罚项全表（`all_4_families`）
| 模型族 | Clash 罚项 | Top-1 效用 | `Δ vs 原生` | Top-1 RNA lDDT | `pairAcc_301` | Top-1 `Clash>0.005` |
|---|---|---:|---:|---:|---:|---:|
| `native_baseline` | `none` | `0.4995` | `+0.0000` | `0.5233` | `0.5302` | `0.0%` |
| `native_baseline` | `soft_linear` | `0.4995` | `+0.0000` | `0.5233` | `0.5302` | `0.0%` |
| `native_baseline` | `soft_step` | `0.4995` | `+0.0000` | `0.5233` | `0.5302` | `0.0%` |
| `native_baseline` | `hard_lexicographic` | `0.4995` | `+0.0000` | `0.5233` | `0.5302` | `0.0%` |
| `linear_bt` | `none` | `0.5937` | `+0.0942` | `0.6259` | `0.7200` | `0.0%` |
| `linear_bt` | `soft_linear` | `0.5937` | `+0.0942` | `0.6259` | `0.7200` | `0.0%` |
| `linear_bt` | `soft_step` | `0.5937` | `+0.0942` | `0.6259` | `0.7200` | `0.0%` |
| `linear_bt` | `hard_lexicographic` | `0.5937` | `+0.0942` | `0.6259` | `0.7200` | `0.0%` |
| `mlp_ranknet` | `none` | `0.5570` | `+0.0575` | `0.5887` | `0.6778` | `0.0%` |
| `mlp_ranknet` | `soft_linear` | `0.5570` | `+0.0575` | `0.5887` | `0.6778` | `0.0%` |
| `mlp_ranknet` | `soft_step` | `0.5570` | `+0.0575` | `0.5887` | `0.6778` | `0.0%` |
| `mlp_ranknet` | `hard_lexicographic` | `0.5570` | `+0.0575` | `0.5887` | `0.6778` | `0.0%` |
| `gbdt_pairwise` | `none` | `0.5980` | `+0.0984` | `0.6290` | `0.7049` | `0.0%` |
| `gbdt_pairwise` | `soft_linear` | `0.5980` | `+0.0984` | `0.6290` | `0.7049` | `0.0%` |
| `gbdt_pairwise` | `soft_step` | `0.5980` | `+0.0984` | `0.6290` | `0.7049` | `0.0%` |
| `gbdt_pairwise` | `hard_lexicographic` | `0.5980` | `+0.0984` | `0.6290` | `0.7049` | `0.0%` |

### 4 特征族累积消融（`gbdt_pairwise` / `linear_bt`，`clash_mode=none`）
| 模型 | 特征族组合 | Top-1 效用 | `Δ vs 原生` | Top-1 RNA lDDT | `pairAcc_301` | Top-1 `Clash>0.005` |
|---|---|---:|---:|---:|---:|---:|
| `gbdt_pairwise` | `native_only` | `0.5033` | `+0.0037` | `0.5223` | `0.5426` | `0.0%` |
| `gbdt_pairwise` | `native_geom` | `0.5947` | `+0.0952` | `0.6240` | `0.6333` | `0.0%` |
| `gbdt_pairwise` | `native_geom_cons` | `0.5980` | `+0.0984` | `0.6290` | `0.7120` | `0.0%` |
| `gbdt_pairwise` | `all_4_families` | `0.5980` | `+0.0984` | `0.6290` | `0.7049` | `0.0%` |
| `linear_bt` | `native_only` | `0.5141` | `+0.0146` | `0.5407` | `0.5609` | `0.0%` |
| `linear_bt` | `native_geom` | `0.5878` | `+0.0883` | `0.6166` | `0.6547` | `0.0%` |
| `linear_bt` | `native_geom_cons` | `0.5953` | `+0.0958` | `0.6262` | `0.7247` | `0.0%` |
| `linear_bt` | `all_4_families` | `0.5937` | `+0.0942` | `0.6259` | `0.7200` | `0.0%` |

### 单族独立贡献 & 逐族留一消融（`gbdt_pairwise`, `clash_mode=none`）
| 子集 | 激活特征数 | Top-1 效用 | `Δ vs 原生` | Top-1 RNA lDDT | `pairAcc_301` |
|---|---:|---:|---:|---:|---:|
| `only_native` | `19` | `0.5033` | `+0.0037` | `0.5223` | `0.5426` |
| `only_geometry` | `14` | `0.5699` | `+0.0704` | `0.6011` | `0.6098` |
| `only_consensus` | `12` | `0.5798` | `+0.0803` | `0.6101` | `0.6949` |
| `only_rfm2d` | `10` | `0.5156` | `+0.0160` | `0.5445` | `0.5640` |
| `drop_native` | `36` | `0.5940` | `+0.0944` | `0.6253` | `0.6993` |
| `drop_geometry` | `41` | `0.5876` | `+0.0881` | `0.6150` | `0.6989` |
| `drop_consensus` | `43` | `0.5830` | `+0.0834` | `0.6141` | `0.6452` |
| `drop_rfm2d` | `45` | `0.5980` | `+0.0984` | `0.6290` | `0.7120` |

## 三、只读 `phase1b_ranking/` 真实池边界审计记录（零修改原代码）

- phase1b_ranking/contracts.py::ALLOWED_SPLITS currently permits only `f0_dev_screen` & `f2_rank_fit` in CLI `fit-cv`; direct Python API (`load_inference_bank` + `extract_features_for_target` + `nested_cv`) ingested real `inner_train` 30x10 banks cleanly with ZERO modifications to `phase1b_ranking/`.
- phase1b_ranking/features.py::build_rfm_v3_provider defaults to `mode='eval_train_full'` (correct for f0/f2); for strict inner_train benchmarking we instantiated `RFMv3PriorProvider(mode='train_oof')` strictly following `routes.tsv` (18 targets via held-out OOF `v3_fold0/v3_fold1`, 12 out-of-RFM-corpus targets via `v3_train_full` verified 0 PDB & 0 seq overlap with `v3_train_full.jsonl`).
- On `eval_f0_v3` bank format (5 native columns exported), optional extended native columns ['nat_rna_plddt', 'nat_mean_pae', 'nat_iface_pae'] are cleanly masked False in `X_present` (zero NaN pollution).
