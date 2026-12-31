# `§31` 任务 B1：Stage 2 `Rfam 15.0`（`30 <= L <= 1,500`）3,000 家族高多样性蒸馏池与双特征预计算交付报告

- **任务编号**：`W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP`（任务 B1）
- **交付根目录**：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w4_pae_and_stage2_prep/`
- **合规边界**：严格仅使用本地 **`Rfam 15.0`**（`/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz`、`README` 校验 `Release 15.0` + `RFMcoFold_deployment_20261202/assets/rfam15/{Rfam.cm,Rfam.clanin}`）；**零触碰 `Rfam 15.1`、`f0/f2/f1`、`D_2025H2`、`E=2026`、`Sealed71`、`Lockbox`、`MC-BlindTest`**；严格排除 `keep8515` 全部序列重复（联合剔除 `catalog.jsonl` `5,162` 条 + `feature_index_v4_nomsa.json` `11,503` 条，共计去重 `12,144` 个已知 RNA 序列哈希）。

---

## 一、`Rfam 15.0` 3,000 家族选池统计（`rfam15_distill_3000.jsonl`）

| 维度 | 实测指标 |
|---|---|
| 原始 `Rfam 15.0` 家族总数 / 合格唯一家族数 | `4,178` / `4,100`（剔除 `keep8515` 重复成员 `1,823` 条、`all < 30` `33` 家族、`all > 1,500` `4` 家族、跨家族精确重复 `1` 条） |
| 最终入选规模（`1` 家族 `1` 代表） | **`3,000` 个独立 `rfam_ac` / `3,000` 个独立 `seq_sha256`**（精确落在 `2,500–3,500` 目标中位） |
| 覆盖广度 | 覆盖全部 **`146` 个 Rfam clan** + 全部 **`23` 类 RNA 类型**（sRNA `644`、miRNA `599`、CD-box snoRNA `469`、Cis-reg `303`、HACA-box `268`、lncRNA `218`、leader `56`、riboswitch `52`、CRISPR `49`、ribozyme `35`、thermoregulator `35`、IRES `32` 等） |
| 长度分布与滑窗切分 | `min = 30`, `median = 93`, `p90 = 211`, `max = 1,486`；**`0` 条 `<30`**、**`0` 条 `>1,500`**；`<=1,024` 全长 **`2,995`** 条 + `1,025..1,500` 右对齐 `[0, L-1024]` 双窗 **`5`** 条（分档：`30..100`: `1,677`、`101..250`: `1,100`、`251..512`: `191`、`513..1024`: `27`、`1025..1500`: `5`） |
| 序列洁净度 | **`2,999 / 3,000`** 为 100% 纯 `ACGU`（`n_unknown_nt = 0`），全部 `>= 95%` 标准 `ACGU`（`T->U`，非 `ACGU->N`） |
| 强教师输入就绪度 | ① `rfam15_a3m/{rfam_ac}.a3m`：**`3,000`** 份标准 Protenix 可直读 A3M 种子比对（深度中位 `8`、均值 `24.58`，总占用 `20 MB`）；② `rfam15_ss_cons.jsonl`：**`2,656 / 3,000`** 家族带投影至代表链 0-based 坐标的 Stockholm `SS_cons` 2D 配对约束 |

---

## 二、双特征预计算与 Parity 验收（双 RTX 4090 + 12 CPU）

| 特征库 | 格式合同与物理边界 | Parity 门控实测 | 双 RTX 4090 实测性能与体积 |
|---|---|---|---|
| **`RNet2 (w0..46)` `s_rnet`**<br>(`rnet2_s_only/`) | 完全复刻 `nodeC_stage0/rnet2_v4_delta`：`cache_version = "RNET2_S_ONLY_W0_46_NODEC_V4"`，`PyTorch 2.7.1+cu126`，FP32 确定性（`TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, Math SDPA）；`<=1,024` 单窗、`1,025..1,500` `[0, L-1024]` FP32 求和均值后再转 FP16；含 `s_rnet, seq_len, n_unknown_nt, s_mask, window_starts, count, window_bits` | **`parity5_audit.json` PASS**<br>• 4090 `GPU0 == GPU1` **100% bit-exact** (`gpu0_vs_gpu1_4090_bitwise_exact=True`)<br>• 跨架构对比 H800 `nodeA/rnet2_cache_w0_46` 5 条预指短链：`max_abs = 0.001953125`（恰好 1 个 FP16 ULP，源于 Ada SM89 vs Hopper SM90 浮点归约末位舍入）<br>• `weights_sha256 = 06b5b78b...` 100% 一致 | **`3,000 / 3,000` 完成**（`2,995` 全长 + `5` 滑窗）<br>• 耗时：`393.9s (GPU0)` / `381.7s (GPU1)`<br>• 峰值显存：`6,464,994,304 B`（`6.02 GiB`，与 Node C H800 逐字节一致）<br>• 体积：`287 MB` |
| **`RFMcoFold-v4` 物理零 MSA 链特征**<br>(`rfm_v4_nomsa/`) | 完全复刻 `phase0_full250630/build_rfm_v4_delta_features.py`：`RiNALMo Giga 1280` + `RNet2 reactivity 10`（`<=1,024` 全长、`1,025..1,500` `[0, L-1024]` FP32 均值后再转 FP16）+ `ViennaRNA 2.7.2` `ens_pair/ens_res`；逐文件校验**仅含 `['emb', 'ens_pair', 'ens_res', 'reactivity']` 4 键，物理零 MSA 键** | **`parity3_audit.json` PASS**<br>• 对比 `nomsa_feature_cache` 3 条预指短链：<br>  `max_emb_diff = 0.001953125` (`< 5e-3`)<br>  `max_react_diff = 0.000000`（**bit-exact**） | **`3,000 / 3,000` 完成**<br>• ViennaRNA 2.7.2 (12 CPU)：`18.4s`<br>• 双卡神经提取：`391.0s (GPU0)` / `385.0s (GPU1)`<br>• 零 MSA 合库校验：`72.9s`（已清中间目录）<br>• 体积：`870 MB`（索引 `feature_index_rfam15_nomsa.json`） |

---

## 三、上游溯源 SHA-256

- `Rfam.seed.gz`: `b06ac74d772609e863c5e1906eb491d699e9d325c5f22f4fc78126a808ad0bed`
- `Rfam/README` (`Release 15.0`): `fd435d38b3e0a7307d60c1d25292ac627c54552f09c0cc7b7f6bec3aaa4540c4`
- `assets/rfam15/Rfam.cm`: `3ca4b9f40cfabf708ae20493240b69460d6a6fdb1ac93ba915c5c43a0074a2a8`
- `assets/rfam15/Rfam.clanin`: `7673c105ca4fea52eee19c01ba7ba9b5e76eed490ec126df09a039b2ae8f5d11`
- `catalog.jsonl` (`keep8515` 去重锚点): `5c1521dd1688aa3f9f1e6ee3412c469674f5737a3016021fdb5ab174f06f0d94`
