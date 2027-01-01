# §45 · W0 可用的纯 PDB 备选 RFM 审查

**未找到可以直接放行的备选。** 在 `work_rfm_lw_ssadapter_20261221` 的 Wave 14 与 Wave 15 记录中，13 个有 temporal 标签、完成记录及最佳检查点文件的训练任务全部启用了额外训练流。下述结论针对“仅用截断日前 PDB 主流、没有辅助流”这一严格备选条件。它不裁决经另一份审计证明合法的辅助流能否用于更宽的时间分层实验。

## 训练与选模

- **Wave 14** 的 4 个 temporal 任务都从 RFM-LW v2 热启动。即便是 `omni_temp_rnp0`，记录的 MC 回放池也有 1,099 条，预热 300 步后以 0.12 的概率抽取。前 300 步更新新头，随后解冻部分主干等模块。按家族分出内部验证集，按其分数选择检查点。证据见 `wave14_rfmcofold_omni_20261222/train_rfmcofold_omni.py` 第 448–485、516–529、552–565、596–628、700–723 行以及四份 DONE.json 和训练日志。
- **更早的 RFM-LW 家系** 继承 M1_v3，并混入未按本任务日期裁切的 v4 多链池及 MC、K23 回放。见 `train_rfm_lw.py` 第 45、355–389、543–546 行，`train_rfm_lw_v2_conv.py` 第 194–221、331–339 行。v1 与 v2 按晶体内部验证分数和 cWW 约束选模。条件头同样复用 v2 的冻结特征，内部校准选模，见 `dir3_cond_rfm_lw_20261222/train_cond_rfm_lw.py` 第 572–605、722–728 行。Wave 15 旧报告第 42–43 行记载清洗旧 K23 和 v4 池的原因，未重读这些混合来源的样本。
- **Wave 15** 9 个 temporal 任务的训练脚本随机初始化网络并依赖已有嵌入特征。检查了日志，未见训练恢复标记。其 `pilot_A_pure0_s1/s2` 仅关闭结构化 RNP 抽样。9 个任务的日志均列出 K23 214、MC 1,003、chainbreak 1,336 + 695、aux 674 和 MC 验证 24。K23 固定 0.15，chainbreak 和 aux 在正常阶段分别为 0.15、0.05，最后四分之一阶段均减半。主链路和辅助训练共享参数，屏蔽个别 LW 损失不能隔离主干。选模分数按纯 RNA cWW、跨链、NC17、MC 分别赋权 0.40、0.30、0.20、0.10。遍历各任务内部验证记录，重复取最大值，所得最佳步与全部 DONE.json 一致。见 `wave15_overnight_omni_20261222/train_rfmcofold_omni_scratch.py` 第 143–161、684–716、738–749、799–845、867–891、981–1087、1122–1136 行。此处检查的是来源和程序逻辑，未逐步重放优化器。
- **其他入口**。Wave 17 和 18 的 SSAdapter、OmniHinge 面向 3D 条件输入，不能单独从序列预测 cWW 与 LW18。Wave 21 的推理入口第 150 行复用 ts14k。NC Pack B 的 SeqDist 和随机初始化探针是对照，未见该脚本保存可用的独立 cWW + LW18 权重。其训练过的 RFM 分支又依赖旧 vNext-v3B。vNext 的 `src/train_vnext_v3.py` 第 15 行起引用 250630 数据栈，未找到可证明满足 2021 截断且纯 PDB 的独立运行证明。外部相关目录只做定向核查，未宣称穷尽所有历史项目。

## W0 靶点重叠

输入只取已冻结的 `audits/lig_b43_review/w0_inputs.tsv`。Wave 15 的 `omni_temporal_train.jsonl` 中纯 RNA 1,095 条，加入结构化 RNP 后 1,691 条，最晚发布日期均为 2021-09-29。纯 RNA 验证池 31 条，最晚 2020-06-10。按大写及 T→U 归一，比较单条训练链，与同一 PDB 的多条链按 PDB 去重。以下为候选训练池级别的序列重叠，无法由此推出每项实际被抽样，也无法由无重叠推出新家族。

| W0 靶点 | 纯 RNA 训练池整链相同的 PDB | 共享 20-mer 的 PDB 数 |
|---|---|---|
| 7E9I | 3GCA、3Q50、6VUH、6VUI | 5 |
| 7TD7 | 2HOO | 12 |
| 8U5J | 无 | 2 |
| 8D28 | 无 | 2 |
| 7EOI、8Q6N、9BZC、8KHH | 无 | 各 0 |

同一 PDB 为 0/8，整链相同为 2/8，共享连续 18 或 20 个已确定核苷酸均为 4/8。加入结构化 RNP 后这三项不变。纯 RNA 验证池无 18-mer 命中。这里没有读取 MC、链断裂数据或 aux 原始文件，以上重叠不覆盖这些辅助流、上游预训练及其他来源。

## 复核

脚本只使用标准库。对权重文件仅检查路径及非空，不打开、不反序列化。只读核查原始证据时从工作区根目录执行以下命令。若需重跑，先将 `inspect_alternatives.py` 放在同一实验下独立的新子目录，在空目录中用 `CUDA_VISIBLE_DEVICES="" python3 -B inspect_alternatives.py` 运行，避免覆盖归档。

```bash
d=team_rfm_protenix_g4_tfg_20261231/exp/lig_w0_v2/rfm_alternatives
sha256sum --quiet -c "$d/sources.sha256"
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
```

`run_metadata.tsv` 为训练任务和选模记录，`sequence_overlap.tsv` 列出每一靶在三个池中的结果，见证列只截取前三个共享片段的 PDB，整链见证列完整保留。`attempt1/` 为增加整链见证列前的首次输出，两次输入摘要及训练记录表均已逐字节对比。
