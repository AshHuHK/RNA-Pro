# `§33` `W5_4090_EVAL_V3_HARNESS_AND_TFG_DISTILL_PACK` 完整交付验收报告

- **时间与交付根目录**：`2026-12-30T09:36Z`｜`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w5_eval_v3_and_tfg_pack/`
- **合规零越界**：零改动任何既有/只读目录；零触碰 `f0/f1/f2/D_2025H2/E=2026/Sealed71/Lockbox/MC-BlindTest/Rfam 15.1/SHARC/Tb-seq`；全程 FP32、`TF32=False`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`LAYERNORM_TYPE=torch`、Math SDPA、`large_token_threshold=800`。

---

## 一、任务 1：Stage 1/2/3 统一评测引擎 `eval_flagship_v3_j2.py` 与 5 项端到端冒烟验收

- **主文件**：`eval_flagship_v3_j2.py`（`SHA-256 = e474663a78ce328f...`）｜冒烟脚本：`run_eval_j2_smoke.py`｜验收报告：`smoke_test_2targets/smoke_verification_report.json`
- **完整对接生产模块**：`unified_model_v3_j2.py`（`0d1e1406...`）+ `rfm_v4_provider.py`（`d5df621e...`）+ Node C `rnet2_s_only_branch.py`（`1eac9563...`, `rnet2_drop=0.0`）+ `nodeA/rnet2_cache_w0_46` & `phase0_full250630/rnet2_v4_union744`（`4,549/4,549`）+ `rna_msa_index_v3_8515.json` + 可选休眠/激活 `V2RNATemplateBridge` + `ema_eval.pt` / Raw V1-0630 基线加载 + `§32` 预测侧 PAE 4 标量导出（`160 B/靶`）+ 可选 `--run_pure_repair 1` 二级读出（调用 `physics_repair_v3_pure.py`，独立落盘 `derived_coords_pure/`，绝不覆写原生坐标）。
- **2 例 `inner_train` 公开旧靶（`4kyy` Pure RNA `L=41` + `1a1t` RNP `L=77`，`n_cycle=10, n_sample=2, n_step=200`，总耗时 `103.5s`）5 项实测全部 `PASS`**：

| 验收项 | 实测结果 | 关键量化证据 |
|---|---|---|
| **1. Step-0 零漂移（vs Raw Protenix V1-0630）** | **PASS** | `has_2d=True` + `rnet2_s_applied=True` + `tbm_applied=False` 下，`4kyy` 与 `1a1t` 全部 11 个输出数组（`pred_coords` + 9 标量 + `pred_iface_pae_present`）最大绝对误差 = **`0.0`（bit-exact）** |
| **2. `ema_eval.pt` 序列化与加载往返** | **PASS** | 完整 `ddp_resume_state.py` 格式 `ema_eval.pt` 存盘重载后，全部 11 个输出数组误差 = **`0.0`** |
| **3. `--run_pure_repair 1` 二级读出串接** | **PASS** | 原生 `.npz` SHA-256 **100% 未改动**；`derived_coords_pure/` 独立落盘；`1a1t` 非键 `<2.0 Å` 碰撞 **`30 -> 0`**（`0.18s`, `0` 手性翻转, `0` 回滚），`4kyy` `0 -> 0`（`0.03s`） |
| **4. `160 B/靶` 预测侧 PAE 4 标量 & GT 扰动不变性** | **PASS** | 内存破坏 `aa.coord` (`N(1234.5,500)`) 与 `aa.is_resolved=False` 后，全部 11 个数组误差 = **`0.0`**；`4kyy` `pred_iface_pae_present=False` (`rna_mean_plddt = 94.17 / 94.18`)；`1a1t` `pred_iface_pae_present=True`（**实证验证 `§32` 洞见**：两 draw 的 `iptm` 仅差 `0.0005` [`0.3942 vs 0.3937`]，而 `pred_iface_mean_pae` 清晰拉开 `1.18 Å` [`8.4339 vs 9.6139 Å`]！） |
| **5. `RNet2 s-only` 零 `z` 物理隔离** | **PASS** | `rnet2_s_applied=True`、`rnet2_z_allocated=False`、`rnet2_z_params=0`；峰值显存 `1.57 GiB (4kyy)` / `2.31 GiB (1a1t)` |

---

## 二、任务 2：Stage-2 `v3_tfg_core.py` Tier-1 5 项 `<=2025-06-30` 标准化提示包与 100% 特征补齐

- **主目录**：`tier1_tfg_hints_pack/`（详见 `tier1_tfg_hints_pack/README_TIER1_PACK.md`）
- **提示包规模与零禁用源检验**：
  - 统一封装全部 5 项 Tier-1 来源（`DANCE-MaP GSE182552` `1`、`XSI KtA` `1`、`DEER 5E54/5SWE` `1`、`RMDB` `124` [`87` classic + `37` 独立核验 `.rdat`]、`ArchiveII 609` `609` [`390` 双试剂 `2A3+DMS` + `219` 单试剂]），总计 **`736` 条标准化 JSONL 提示**（`tier1_hints_index.jsonl`）与 **`736` 个独立载荷 `.npz`**（`payloads/`），**100% `full_le1024`**、**100% `<=2025-06-30`**、**零禁用源**（含每个源对应的 `v3_tfg_core.py` 算子参数模板与 `Hpolish` 硬门禁）。
- **缺失链特征全量补齐（GPU 1 + 12 CPU，总耗时 `3m44s`）**：
  - 全包共 **`711` 条唯一 RNA 链（`<=1,500`）**：
    - **`RNet2 (w0..46)` `s-only`**：复用 `29` 条 + GPU 1 补齐 **`682` 条**（`89.9s`，`parity5_audit.json` **PASS** `max_abs = 0.001953125`）-> **`711 / 711 (100.0%)`** 覆盖；
    - **`RFMcoFold-v4` 物理零 MSA**：复用 `37` 条 + 补齐 **`674` 条**（ViennaRNA 2.7.2 `2.2s` + GPU 1 神经 `108.7s`，`parity3_audit.json` **PASS** `max_emb = 0.001953, max_react = 0.000000` bit-exact，逐文件断言严格仅含 4 键物理零 MSA）-> **`711 / 711 (100.0%)`** 覆盖；
  - 统一检索索引：`tier1_tfg_hints_pack/tier1_feature_lookup.json`（`711` 条唯一链双特征直达路径）。
