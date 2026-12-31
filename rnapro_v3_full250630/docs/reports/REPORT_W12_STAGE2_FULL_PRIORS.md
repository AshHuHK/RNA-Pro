# Wave-12 4090 生产交付报告：`RFMcoFold-v4 Full` (24k) 全量 Stage-2 先验导出 (`3,736` 目标 / `3,744` 绑定, 严格 `T=1.0`) (`W12_4090_RFM_V4_FULL_STAGE2_3711_EXPORT`)

- **节点 / 指挥官**：`agy_4090`（`2× RTX 4090 24GB`）
- **工单来源**：`agy_bus/COMMAND_LOG.md §47`（`W12_4090_RFM_V4_FULL_STAGE2_3711_EXPORT`）
- **唯一可写金库**：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w12_rfm_v4_full_stage2_3711/`
- **导出引擎**：`$HUB/node4090/w7_stage2_ddp_and_rfm_export/export_rfm_v4_stage2_priors.py`（SHA=`52bd98c20885ee168eff841f5252033c7a540f508421641dc875bb39a50d664e`，零修改）
- **硬红线确认**：
  - 正式终版 **`ckpt_step == 24000`**（`dryrun_only_not_production = False`），温度严格 **`--temp-T 1.0`**；
  - 确定性锁死：`FP32`、`NVIDIA_TF32_OVERRIDE=0`、`allow_tf32=False`、`PYTHONHASHSEED=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`；
  - `ZeroMSAGuardV4` 全程硬断言 **`0 / 0 / 0 / 0`**（`msa_files_opened=0, msa_arrays_loaded=0, msa_nonzero_mask_count=0, msa_nonzero_value_count=0`）；
  - 零修改 `w4..w11/` 任何锁定金库及只读目录，零触碰任何 `>2025-06-30` 封存集与 `Rfam 15.1`。

---

## 1. 上游 `RFM-v4 Full` (24k) 4 项 SHA-256 与清单校验（ALL EXACT PASS）

| 文件 | 核对结果 | 实测 SHA-256 |
|---|---|---|
| `full/step24000.pt` | **EXACT PASS** | `8963fbd58a1bf85b599251c6547a579aab176f20323a4cd601d227329bfeb1b7` |
| `full/thermo_fit.json` | **EXACT PASS** | `c7bd13454ea39b0e7cf6555e408e0bbf00b783884321545ef14de1b84388d2ed` |
| `full/contract.json` | **EXACT PASS** | `93407cad6cd4bbfae7a0060ef92ed0fa22dd1de7adec9158285213b6fc917563` |
| `full/SHA256SUMS`（含 `sha256sum -c`） | **EXACT PASS** | `fea727d901acad845539e2e121b8e9545222e0144b4f530932b5b96c25896d5e` |

---

## 2. 双卡 RTX 4090 并行生产导出统计（总并行挂钟耗时 `31m 25s`）

覆盖全部 `w4` `Rfam 15.0`（`3,000` 条，含 `5` 条 `1,025..1,500` 右贴滑窗）+ `w5` `Tier-1`（`736` 条提示 / `711` 唯一链，含 `XSI KtA` 双链，跨库去重 `3,710` 唯一链序列）+ 全部 `8` 条 `W6` 冒烟 `.pkl.gz` 别名 = **`3,736` 唯一目标 / `3,744` 唯一绑定**：

| 分片 / 汇总产物 | 硬件 | 目标 / 绑定数 | `full / window` | 推理耗时 | 峰值显存 | `ZeroMSAGuardV4` | SHA-256 |
|---|---|---:|---|---:|---:|---|---|
| `bindings_stage2_full_s0of2.json` | GPU 0 | `1,868 / 1,872` | `1,865 / 3` | `1,818.45s` (`31m25s` wall) | `4.374 GiB` | `0/0/0/0` | `d5a8f43f01350ac3...` |
| `bindings_stage2_full_s1of2.json` | GPU 1 | `1,868 / 1,872` | `1,866 / 2` | `1,706.04s` (`29m41s` wall) | `4.373 GiB` | `0/0/0/0` | `de32183dd8388e95...` |
| **`rfm_v4_full_stage2_bindings.json`** | 合并+全检 | **`3,736 / 3,744`** | **`3,731 / 5`** | `98.75s` (全检) | — | **`0/0/0/0` (`3,737` clean)** | **`b8ccd1e40c4ffa7e71ae110082ba6480aeeaebad95cea996004395a43906a5bf`** |

---

## 3. 全量独立验真与 `RFMv4PriorProvider(mode="eval_full")` 回读审计（ALL PASS）

1. **逐文件 `verify_npz_v4` + `guard351.check_npz` + 字节 SHA-256 全量复核**（`merge_and_verify_stage2_full.py`）：
   - **`3,744 / 3,744` ALL PASS**（`0` 缺失、`0` 键冲突、`0` 非有限值、对称性 & LW 转置对称性全部通过、`model_sha256 == 8963fbd5...`、`temp_T == 1.0`）；
   - 全部 `5` 条 `1,025..1,500` 右贴滑窗靶（`rfam15_rf00177` `L=1486`、`rfam15_rf01959` `L=1472`、`rfam15_rf01960` `L=1460`、`rfam15_rf02542` `L=1332`、`rfam15_rf01050` `L=1196`）未观测交叉角区 `rfm_valid == False` 且全部 20 个配对通道（`0..19`）严格为 **`0.0`**。
2. **全量单分片回读 + 合并总表 `12` 靶重点 `RFMv4PriorProvider(mode="eval_full")` 回读审计**（`provider_readback_10target_audit.json`）：
   - 单分片内已对全部 `1,872 + 1,872 = 3,744 / 3,744` 绑定完成 `RFMv4PriorProvider` 回读零报错；
   - 合并终表 `rfm_v4_full_stage2_bindings.json` 重点抽检 **`12 / 12` PASS**（含全部 `5` 条右贴滑窗、全部 `3` 条 `XSI KtA` 双链 `[27, 24]` 绑定 `tier1_t1_xsi_kta_pmc4755865` + `tfg_..._{high,low}_mode`、以及 `rfam15_{rf03160,rf00012,rf00005,rf00167}`），`forbidden_rfm_reads == 0`、`verification_failures == 0`。

---

## 4. Stage-2 生产接入路径
H800 启动 Stage-2 联合蒸馏（`train_rnapro_v3_stage2_distill_ddp_v1_1.py`）时可直接只读挂载：
- **`--rfm_stage2_full_bindings`**：
  `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w12_rfm_v4_full_stage2_3711/rfm_v4_full_stage2_bindings.json`
  （`SHA-256 = b8ccd1e40c4ffa7e71ae110082ba6480aeeaebad95cea996004395a43906a5bf`）
- 全部 `3,744` `.npz` 位于 `assemblies/full/`，全金库已封签 `SHA256SUMS`。
