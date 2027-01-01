# ts14k_s10000 训练、选模与 Lig-W0 八靶交集审计

**严格时域结论为 FAIL。** 要求所有训练与选模标签在 2021-09-30 前或当日可得。MC 的监督来源标为 2025，且 MC 内部开发集确实参与评分。K23 别名和 CB、aux 上游标签时间也未全部闭合。按此门槛，不能用该权重宣称严格时域零泄漏。

**PDB 截断另计。** 主 PDB 训练、开发记录及 K23 代表 ID 均满足日期界限。八靶与已声明的 PDB ID 含别名交集为 0。未见八靶的晚期 PDB 结构监督直接进入训练或选模的证据。非 PDB 监督的来源年份不能据此推定为八靶结构泄漏，未注明 PDB ID 的来源也无法凭空排除所有关联。

## 复核

在项目根目录运行。复核使用 Python 3.11 标准库，检查输入文件指纹、逐行来源、样本交集和七个选模分数，并在内存重建 11 个文件逐字节比较。退出码 0 表示复现成功，时域结论仍为 FAIL。

```bash
set -e
L=team_rfm_protenix_g4_tfg_20261231/exp/lig_w0_v2/ts14k_lineage_audit
(cd "$L" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$L/sources.sha256"
CUDA_VISIBLE_DEVICES='' python3 -B "$L/audit.py"
```

`sources.sha256` 记录 85 个输入。项目内路径相对项目根，日期元数据使用清单所列绝对路径，仅接受 1900-01-01 之后且截至 2025-06-30 的 NA 发布日期。所有候选权重只做字节哈希。没有载入模型、访问封存集、打开原始归档或读取靶标结构。归档的声明哈希来自本地回执，见 `archive_lineage.tsv`。

## 权重和选模

以下 W15 指 `work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222`。W15 下 `runs/sweetspot_B_temporal_14k/best_scratch.pt` 的 SHA256 为 `16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18`。同目录 `DONE.json` 与 W15 下 `sweetspot_B_temporal_14k.log` 第 1–2 行确认随机种子 20261225、总步数 14000、内部最优步数 10000 和各池大小。

- W15 的 `train_rfmcofold_omni_scratch.py` 第 800–818、867–874、982–1086 行定义数据加载及随机抽流，第 1011–1033 行对 MC 监督反传。Wave16 报告第 50–54 行记载此系列的 MC 采样概率 0.10，脚本默认值 0.05。没有逐步采样回执，不能把在池记录数等同实际梯度更新数。
- 同脚本第 657–724、1111–1136 行定义内部评分和保存条件。纯 RNA 开发集 31 条与 MC 开发池 24 条用于评分。18 条 RNP 和 40 条严格负例仅用于监控。MC 和负例遇到特征打包失败会跳过，日志未给逐条纳入记录。纯 RNA 的 cWW F1、链间 F1、NC17 宏平均 AP 及 MC 分别占 40%、30%、20%、10%。`selection.tsv` 的 7 个复算分数全部与日志一致。第 10000 步 MC 为 0.6847，贡献 0.06847，总分 0.7026。单从已有分数减去 MC 项后最高仍是第 10000 步，余项和 0.63409。此计算不能消除训练期影响。
- `split_diagnostics.tsv` 显示严格负例开发集与 CB 训练集没有相同母序列，但其 7 条独立母序列全部出现在 aux 训练集，另有 4 条相同链和 1101 种相同 20-mer。该监控值不能充当独立负控。主训练与开发、MC 训练与开发对应两组均无整链或 20-mer 交集。

## 逐流证据

W15 的 `data/omni_temporal_*.jsonl` 中审计的 8 份清单共 5938 条、11420 链，均含重复出现。详见 `streams.tsv` 和 `lineage.tsv`。每条记录按流名和行号区分，行哈希采用 UTF-8、键排序、紧凑 JSON。汇总中的标记包括年份未证实，不能全部当成晚期阳性。W15 的 `build_wave15_scratch_corpus.py` 第 141–238、249–297、302–324、366–395 行提供组装与拆分依据。

| 来源 | 本地核对 | 日期结论 |
|---|---|---|
| 主 PDB | 逐条对照 Wave13 的 `OMNI_TEMPORAL_MANIFEST.jsonl`。训练 1902 条含纯 RNA 1095、结构化 RNP 596、未入池 211。开发 50 条含 1 条未入评估。 | 训练最晚 2021-09-29，开发最晚 2021-03-03。3AMT 在清单及 NA 索引分别为 2011-10-12 和 2011-10-19，均在界内。 |
| MC | 训练 1003 条分为 10C 的 654 条、37C 的 349 条。内部开发 24 条分别为 16、8。按 id、温度、组、i、j 关联 Track3 的 1250 条训练记录，核验整行及序列哈希。 | DRACO 的 Borovska 2025 推断标签。年份指来源版本，序列最早公开日期未知。 |
| K23 | 214 条逐行匹配 Track3 的 375 条上游记录及 K3 两份训练清单，分别为 131、83 条。185 个代表 ID，含别名共 195 个。 | 代表最晚 2021-09-08。构建器仅按代表筛日期。别名中 4 个逾期，1 个日期未知。 |
| CB | 训练 2031 条含正例 1336 条，其中 RNAStrAlign 882 和 bpRNA 454，另有 bpRNA 负例 695。还有 40 条开发负例。按完整切分视图回溯母序列、原始标注指纹，避免重复显示 ID 误配。 | 来源为 RNAStrAlign 及 SPOT 的 bpRNA TR0。回执缺少逐标注发布日期。 |
| aux | 674 条含单链 279、正例 267、负例 128。核验上游三份回执哈希、母序列与片段复原。 | 来源为 MXfold 的 canonical TR0，与 CB 的 SPOT 版分列。上游日期未全证实。 |

- MC 追溯至 `RFMcoFold_joint_real_20261214/SOURCE_FILES.json` 第 2–9 行、同目录 `REPORT.md` 第 25 行的 DOI 10.1038/s41587-025-02739-0 和 `src/prepare.py` 第 17–37 行。Track3 位于 `RFMcoFold_dual_20261215/track3_pdb_train`，其 `src/common.py` 第 7 行、`src/isolate.py` 第 35–41 行、`src/build.py` 第 3–17、50–53 行说明训练子集派生过程。只核对训练子集、代码和回执，未打开原始混合拆分。
- `k23_dates.tsv` 中 5V0J 的别名 8SXL 发布于 2023-05-31。6HMO 的别名 8CF2 发布于 2024-02-21，8R62 与 8R63 发布于 2024-03-06。5L00 的别名 9YD3 在允许窗口内未查到。别名出现不足以证明晚期结构贡献了监督。
- CB 由 `RFMcoFold_multibreak_20261203/long_training_20261204/data` 的 matched 和 screened_parents 追溯。K23、aux 的另一层来源位于 `RFMcoFold_K1234_training_unified_v4_20261203/data` 的 K3 及 aux/common。CB、aux 母序列经 `RFMcoFold_deployment_20261202/single_chain/normalized` 训练清单核对。

## 与 Lig-W0 八靶的交集

只用频道 `audits/lig_b43_review/w0_inputs.tsv` 的 ID 和序列，9BZC 依表为 89 nt。大写并将 T 换为 U，按单链整条相等或同向连续 20-mer 完全匹配，另查 CB、aux 原始母序列。未做反向、近似同源或任意链拼接。结果见 `target_hits.tsv`、`sequence_hits.tsv` 和 `decision.json`，其中 `w0_identity_count` 仅指声明 PDB ID 匹配的靶数。

- 整链相同为 2/8 靶共 5 链。7E9I 对应 3GCA、3Q50、6VUH、6VUI，7TD7 对应 2HOO。
- 含相同 20-mer 的为 4/8 靶，7E9I、7TD7、8D28、8U5J 分别命中 5、14、2、2 链。共 21 条记录的 23 链，已含整链命中，均属截止日前纯 RNA 训练池。其余流及未切母序列均未命中。
- 因此不能把这批靶标称为全新序列。上述历史序列交集与晚期 PDB 标签暴露应分开报告。

## 备选底座边界

`model_inventory.tsv` 列出核查的 16 个二维预测权重，含当前权重。初代 RFM-LW 含 MC 重放，二代及条件版继承该谱系。Wave14 的 4 个 temporal 候选从二代热启且有 1099 条 MC 重放池。Wave15 的 9 个 temporal 候选均有 1003 条 MC 训练池及 MC 开发评分，含两个 pure0 试验。Wave21 推理复用本次权重。上述范围内可证实仅用截止日前 PDB 且零辅助流的权重为 0。未对所有外部表征预训练及特征库日期作背书，也不推断其他位置一定没有合规权重。
