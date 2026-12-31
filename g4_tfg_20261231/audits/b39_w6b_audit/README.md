# §39 · v1-default 新噪声确证、非 G4 反例与 Oracle 对照

[终审](VERDICT.md) 汇总判断，[无力分层表](CONFIRM.md) 按预定种子、靶和 8 个家族列出原始与尾修成绩。[PLAN.md](PLAN.md) 记录本轮评分前已知的工程信息与比较约定。GPU 1 代码和输入清单位于 [w6b_v1def_audit_runs](../../exp/w6b_v1def_audit_runs/README.md)。

## 数据隔离

- 无力正例仅用 20261240、20261241、20261242，12 靶分别输入 RNA、K2、LI2，共 108 条。20261231 和 20261239 的旧正例仅用于验证输入与种子独立性，不参与算分、选样或统计。三个种子衡量同一模型、同一批靶对新噪声的再现性。12 靶属于 8 个家族，重复采样不增加独立靶数。两次跨卡哨兵不重复计入。
- 负例为独立的 20261231 基线，共 13 个唯一序列、19 条参考链、12 个簇，各有 RNA 和 K2。Pre21 与 Post21 分表。不跨日期汇总构象准确率。整体 26/26 七门目标和假阳性计数仅用于面板完整性与否决标准。
- 重新从 mmCIF 的 `_pdbx_audit_revision_history` 查验 ordinal=1 唯一且为最早日期。24 份正例文件核对 12 个 PDB 的两套存档，另外检查 19 个负例 PDB。Post21 为 2021-09-30 之后、2025-06-30 及以前。模型权重只用 `protenix_base_default_v1.0.0.pt`，本地 README 第 66 行列 2021-09-30 为训练截止日。日期筛选不能排除训练同源。无 v1-2506 或密封数据参与。
- Oracle 单列 2 靶 × 3 种子 × 3 图共 18 条。无力对照取已经锁定的 K2，不重跑和重复计数。只有 Oracle 模型进程获准读取图索引，输入不含参考坐标。含真图、反向图与跨席错层图的预测均标为 Oracle。Jrev 保持第一席再反向，Jswap 交换第 1 层第 1 席与第 2 层第 2 席。各靶保持原 G 成员，Jswap 恰好替换 4 条有向边。
- 指标冻结在 [B36 的定义](../b36_w6a_audit/README.md)。只在完成清单核对之后由隔离 GPU 的 CPU 进程读参考。七门包含全 RNA 和离子的跨残基碰撞 <1.5、<2.0 Å，O3′–P 缺失、短于 1.3、长于 2 Å，C1′ 手性和 CCD 残基内键长异常。任何未通过者保留分母，安全环和安全路径计零。另核对 4 个糖环手性中心。RNA 使用 Reduce 4.17 / Probe 2.18，Probe 非零和七门失败分别报告。所有真边、连续误差均保留失败样本。
- 每条有向边要求 N1–O6 和 N2–N7 同时位于 [2.4,3.6] Å。4 条边与面 RMS ≤0.65 Å 构成一环，完整路径另要求层间高度、偏移、倾角及非邻层距离。30 主环与 34 扩展环分别读出。C1′ RMSD 按全长共同位点计算，12 靶合计 368/378 个可观测位点。lDDT30 基于跨残基参考距离小于 30 Å 的共同重原子对。旁侧 cWW 用可观测标注，5 条茎+G4 靶共有 51 对，其余 7 靶该列缺失。clean18 为另一个 7 靶 5 族子集。
- 面板合计采用环或路径总数除相应分母，连续值按靶等权。家族等权先在家族内按同样规则算比率或平均误差，再等权平均 8 族。有 cWW 标注的 3 个家族计入该列。K2 对参照的变化一律用前者减去参照。分别列出逐靶、逐种子、逐族和跨种子均值，不按真值选种子。未做外推总体的显著性宣称。
- 缩放反证取能同时满足有向双距离、平面、层间和安全要求的正比例区间。均匀缩放不改变角度或手性。uniform_upper 甚至忽略所有安全门，给出各环可能同时成立的最宽上界。实际预测与对照的最优缩放系数在刚体对齐后计算，仅为灵敏度诊断。
- 无掩码负例检验在全部 G 中搜索有向四环，独立按两种算法校验周期。任意两不相交合格环通过堆叠即为假路径。K2 相对 RNA 只要 cWW F1 或 lDDT30 降低 ≥0.1 或 C1′ RMSD 增加 ≥2 Å，记单链构象告警。另列 Probe 及七门。相同序列的副本仅作敏感性复验。

## 证据导航

| 文件 | 用途 |
|---|---|
| [日期](release.tsv)、[跨卡](sentinels.tsv)、[四组门](gates.tsv)、[新随机抽样](independent_draws.tsv) | 首次日期、输入哈希、独立噪声、坐标与置信头验证 |
| [正例终态](endpoints.tsv)、[主图有向边](contacts.tsv)、[离子](ion_geometry.tsv)、[非参考环](off_reference.tsv) | 216 个终态。contacts 的位点从 1 数，other0 与 recovered 从 0 数 |
| [分层合计](panels.tsv)、[等族均值](equal_family.tsv)、[各家族](rates_by_family.tsv)、[各靶](rates_by_target.tsv) | seed 为 all3 表示 3 次在相同靶上的合计或均值 |
| [逐种子配对](paired_groups.tsv)、[逐靶配对](paired_targets.tsv)、[逐族配对](paired_families.tsv)、[等权差](paired_macro.tsv)、[去掉单族](drop_family.tsv)、[两参照](joint_comparison.tsv) | 聚合和配对证据 |
| [缩放界](scale_limits.tsv)、[拟合](scale_fit.tsv)、[接触灵敏度](distance_sensitivity.tsv) | 固定主表之外的反证，变换结果不计作新预测 |
| [负例各组](negative_groups.tsv)、[负例链](negative_chains.tsv)、[负例变化](negative_delta.tsv) | 各时间层、唯一序列与结构副本分别披露 |
| [安全](safety.tsv)、[不安全终态](failures.tsv)、[碰撞](collisions.tsv)、[O3′–P](links.tsv)、[坏连接](broken_links.tsv) | 含离子。失败的坐标路径指向具体样本，原子和残基从 1 起算 |
| [引导记录](oracle_trace.tsv)、[三图与 F](oracle_arms.tsv)、[裁决](oracle_decisions.tsv)、[缩放](oracle_scaling.tsv) | Q 为参考主图，Jrev 与 Jswap 为实际施力的两种诱饵。self 为按命令图评价，判胜取主图安全路径 |

## 复验记录

封存后在本目录只读运行 `sha256sum --quiet -c SHA256SUMS` 及 `sha256sum --quiet -c parents.sha256`，随后可用 `bash check.sh` 复查 A38、B36 及外部权重。独立脚本均以 cpu.sh 执行，在新目录重跑时必须保持频道层级与冻结输入。脚本以独占写入保护结果。

1. check.sh 和 release.py 检查清单和日期，execution.py 检查门、逐臂元数据、随机带与跨卡哨兵。a、b、oracle 各批分别独立计算 grade.py 和 --repeat。a 对齐 A38 已锁定的 CPU 结果，b 与 oracle 无先前评分表，比较运行时 GPU 计数、第二套 CPU FP32 与重算的 FP64 读数。independent.py 另按 CCD 理想构型验证四个糖手性中心。
2. 第一次配对汇总中 paired_parts.py 缺少 KEYS 列名定义，confirm.log 记录中止。当时预测与评分均已锁定，前六张分析表已生成，逐组配对表尚未写出。paired_checked.py 补齐列名。resume.py 逐字段重算前六张表并确认一致，再输出三组配对明细和双参照表。随后按 confirm.sh 的余下步骤完成 safety39.py noforce 和 scale39.py。所有原始脚本、失败日志、补充脚本与补充哈希均保留。
3. finish.sh 处理另外 18 条 Oracle 轨迹及全量安全复核。oracle.py 核对引导过程中的逐步力量、配位分配、梯度步长、窗口、图变换和实际同带比较。历史评分器附带的 Jswap 几何字段仅反映旧图，不用作本轮诱饵判分。本轮 Jswap 只使用新图、实际施力终态与独立重算的 oracle_arms.tsv。每个文件的行数和两个 GPU 进程的终态索引由 seal39.py 验证。
4. 补充 stereo_review.py 采用标量三重积复核所有糖手性，给三组精度表加回实际命令臂并核对行序。仅此补充诊断检查额外手性，无事后改门。封存前核实 oracle_scaling.tsv 有 36 个终态各主图与扩展图两行，共 72 行。封存脚本按视图逐一核对，不改变评分表。
