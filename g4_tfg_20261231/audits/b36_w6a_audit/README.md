# §36 · 三代 Protenix 的 Post21 RNA G4 独立审计

先看 [裁决和反例](VERDICT.md) 与 [逐靶对照](MATRIX.md)。[事先确定的判断口径](PLAN.md) 写于 v1-default Gate 0 运行期间，彼时已经知道 v0.5 历史结果和 A35 的 v2 工程安全数字。置信度、均匀缩放与阈值敏感性为诊断，不能用于挑样本或改写主结果。

## 范围和可比性

- 本机 Protenix_v3 的 README 第 65、66、68 行列出 v2、v1-default、v0.5 的 wwPDB 截断日 2021-09-30。configs/configs_model_type.py 第 41 行明确建议以 v1-default 公平比较版本。按 mmCIF 的 `_pdbx_audit_revision_history` 中 ordinal=1 重读 24 份正例文件和 6 份负例文件。要求唯一的首次日期等于历史最早日期，满足 2021-09-30 之后且不迟于 2025-06-30。没有调用 v1-2506，没有将隔离结构或密封测试集作为推理或指标输入。上述证据无法验证逐序列训练重叠，也无法推断模型见过多少 G4。
- 每个正例底座有 12 靶 × 5 个种子和实体组合。20261231 有 RNA、K2、LI2，20261239 只有 RNA、K2。合计 180 条轨迹，原始和尾修共 360 个终态。每个版本各自从单序列无参考图开始。v0.5 的种子 20261231 引用 Wave 1B 修复基线和空力离子，20261239 引用 Wave 5A B 的 RNA 和 A 的 slot0。v2 与 v0.5 另各有 3 个负例 × 2 个实体 × 2 个终态。跨卡复现和门测试不计新样本。
- 无 cWW 参考对的 7 靶称为纯 G4，另 5 靶称为茎+G4，这是操作分组。clean18 的 7 靶 5 族源自历史面板筛选，和纯 G4 的集合不同。一切差值按靶配对，两个种子分开，不把家族内结构当独立试验。排名关联使用 Spearman 秩相关，以平均秩处理并列，常量列缺失。相同靶两个种子另外以有信息的配对计算方向一致性，置信度或结果相等不算胜负。
- `release.tsv` 中关于历史折外 teacher 的字段仅用于复查 clean18 的来历。本轮没有使用这些 teacher。单序列无 MSA、无模板，首套审计与后续实验分别使用各自规定的底座。Board 旧条款中 v0.5 独占范围需限定到 §1–33。本组导入的冻结评测器全部在隐藏 CUDA 的独立进程内使用。

## 指标定义

- 来自 §3 的冻结有向图以 N1→O6 与 N2→N7 均在 [2.4,3.6] Å 认定一条真边。每个指定环需 4 条真边及碱基平面 RMS ≤0.65 Å。完整路径要求所有层成立，两相邻层双向高度在 [2.7,4.1] Å、横向偏移 ≤2.5 Å、倾角 ≤30°，非相邻层 O6 中心距 ≥5 Å。主图共 30 环 120 边，扩展图共 34 环 136 边。两套独立计数，不将两套分母相加。
- 七门逐项否决非键合跨残基距离 <1.5、<2.0 Å，O3′–P 缺失、<1.3、>2.0 Å，C1′ 非正手性及残基内 CCD 键在 [1,2] Å 之外。碰撞排除相邻共价 O3′–P，计入离子和 RNA、离子和离子。失败者仍进分母，安全环与安全路径计零。真边和连续误差用所有终态计算，另列安全真边。额外检查糖环 C2′、C3′、C4′ 与 CCD 理想手性的一致性。HpolishV2 的 bad_end 不覆盖所有碰撞。
- Reduce 4.17 和 Probe 2.18 作用于 RNA，PDB 序列化到 0.001 Å 后加氢，clashscore 为每千原子严重冲突数。离子由上述独立七门负责。Probe 非零不等于七门失败，七门通过不代表没有全氢冲突。本轮 v1-default 和 v2 的坐标与模型置信计算均为 FP32。CPU 在读取时不先舍入，逐项用 FP64 重算。另用独立的 FP32 连接图再次核对。
- 核心为指定 G 残基的共同重原子，C1′ RMSD 取全长上有参考坐标的共同位点。12 靶共 368/378 个 C1′ 可用。两者分别刚体配准，以靶为单位等权平均。lDDT30 使用共同重原子中参考距离 <30 Å 且不同残基的原子对，阈值 0.5、1、2、4 Å。旁侧 cWW 的分母为 5 条有茎参考共 51 对，可观测位置用冻结规则判定，召回计总命中除总标注，零分母留空。负例另按 Wave 3 报 cWW F1。
- 几何诊断中，2 个离子分配给不同层间隙，每间隙有 8 个 O6，计 [2.5,3.2] Å 接触。两层只有一处间隙。此相同区间为 K 和 Li 模型输出比较的操作量，不用作 Li 化学合理性判定。Jrev 和 Jswap 列是同一无力轨迹的反向、错层参考读数，本轮没有施加真图或错图引导。仅靠这些读数不能通过 TFG 的诱饵因果门。
- 所有负例对整条序列的 G 无掩码枚举有向四环，平面检查后对不相交的层做同一堆叠检验。3 个唯一序列为 9L6X_B、8K30_A、6XJQ_A。另列包含同序列结构的 6 条链，不将链副本作为额外独立样本。

## 产物导航

| 文件 | 用途 |
|---|---|
| [release.tsv](release.tsv)、[archives.sha256](archives.sha256) | 日期重读、输入与历史封存位置 |
| [哨兵](sentinel.tsv)、[v1 门](v1_gates.tsv)、[v2 门](v2_gates.tsv)、各版本 execution.tsv | 逐字节、轨迹来源、随机带及尾修 |
| [逐靶宽表](target_matrix.tsv)、[逐终态](endpoints.tsv)、[分层](panels.tsv)、[家族](families.tsv) | 主图和扩展图完整对比 |
| [配对差](paired_groups.tsv)、[按靶](paired_targets.tsv)、[按族](paired_family.tsv)、[双对照](both_controls.tsv) | 表中的前一实体及版本减去 vs 列，核心差负值为改善。路径、环、边与 cWW 命中用总计差，连续误差用逐靶均差 |
| [置信度靶间](rank_between.tsv)、[靶内](rank_within.tsv) | K2 同实体排名诊断 |
| [安全](safety.tsv)、[失败](failures.tsv)、[碰撞](collisions.tsv)、[断链](broken_links.tsv)、[全链](links.tsv) | 按实体和位点追查。碰撞、键位点采用从 1 起算的序列编号 |
| [负例](negative_groups.tsv)、[单链](negative_chains.tsv)、[原生折叠变化](negative_delta.tsv) | 序列和结构副本分报 |
| [有向边](contacts.tsv)、[离子](ion_geometry.tsv)、[非参考环](off_reference.tsv) | donor1 和 acceptor1 从 1 起，other0 及 recovered 从 0 起 |
| [等比缩放区间](scale_limits.tsv)、[拟合](scale_fit.tsv)、[距离敏感性](distance_sensitivity.tsv)、[8U5R_A 反例](counterexample_8U5R.tsv) | 仅在封存的预测上做事后诊断，不能计为新的结构结果 |
| [建议门槛](decision.json)、[家族明细](decision_by_family.tsv) | 给 §37 的小规模探索建议 |

## 复核顺序

封存后在本目录用 `sha256sum --quiet -c SHA256SUMS`、`bash archives.sh` 和 `sha256sum --quiet -c archive_inputs.sha256` 只读复核。GPU 1 的独立权重及源码核验见 [实验目录](../../exp/w6a_protenix_v1def_g4/README.md)。本目录所有输出使用全新的路径，禁止在原封存位置重跑写入。

CPU 使用 cpu.sh 隔离 GPU 和临时目录。执行顺序为 check_start.sh、archives.sh、release.py、execution.py、grade.py 和相同版本的 grade.py --repeat。v05、v2 与 v1 独立运行。第一次试读历史 v0.5 时发现 Wave 1B 只在 5 个早期靶记录 w1_exact。脚本调整为严格核对这 5 靶并核对其余靶字段缺失，同时验证 Wave 1B 的 Gate、12 靶 RNA 原生坐标、步数与随机带。该次试读没有写入评分结果。按独立版本检查完成后，independent.py 复算安全计数。negative.py、counterexample.py 对已锁定轨迹做附加检查。finish_stage.sh 记录 v1 封存和完整三代汇总的执行顺序。评分重复核对规范化后的整份 JSON，不只核对均值。
