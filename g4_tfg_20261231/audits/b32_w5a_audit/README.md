# Wave 5A 独立复核

[裁决与实证边界](VERDICT.md) · [评测口径](DECISIONS.md) · [预注册门实测](gates.tsv) · [每靶选槽](selections.tsv) · [安全统计](safety.tsv)

本目录对应 §30 预注册、§31 选择锁和 §32 评测。实验目录为 [w5a_controls](../../exp/w5a_controls/)，A 的原始运行位于 [w5a_static_enum](../../exp/w5a_static_enum/)。本目录读取数据及计算评测，无推理入口。GPU 只由对照目录的 gpu1.sh 和 run.py 启动。所有冻结归档只读。

## 评测分层

- [release.tsv](release.tsv) 由每靶两个已核对摘要的 mmCIF 独立读取 `_pdbx_audit_revision_history.ordinal=1`。12 个 PDB，8 家族，全部满足 2021-09-30 后且不晚于 2025-06-30。首发日不能排除同源序列或同家族记忆。折外组仅有 11 个靶，8FYH 无折，实际策略回落 K2_F。clean18 为 7 个靶，unrelated6 在 clean18 中剔除训练折含同族 8U5J_A 的 8U5R_A。面板有重叠，不能相加。
- 已知会形成 G4，另给参考模拟的层数 m，未提供实测 DMS。选择时没有使用参考分层、方向和坐标。10/11 个预测折含比被测靶较晚发布的面板结构，仅为回顾性折外评测。新种子不代表新靶。
- 主标注共 30 层，扩展 34 层。在 7Q48、7Q6L、7QA2 和 8F0N_A 上，主标注少一层。表内命令、层、残基编号从 0 开始，碰撞对中的残基名使用从 1 开始的编号。层方向按环的有向边确定，允许环循环移位与整条层序反转。

## 如何阅读

1. [panels.tsv](panels.tsv) 逐池、规则、面板、主/扩展标注和修复阶段给出安全环与完整路径。dR 和 dP 是相对同带 K2_F 的净差。hits 是端点实际真边数，不作安全折扣。安全失败的环、路径都按 0。F 也不安全且需回落时空选保留分母。RMSD 与 Probe 取有端点条目的均值。Best_guided 不含 F，缺少候选的 8FYH 空选，Best_with_F 含 F。两个离线上界都只在修复终点用标签选槽，原始端点沿用同一索引。各池和视图必须分别解释。
2. [slot_topology.tsv](slot_topology.tsv) 给出命令、覆盖、命令环中非参考层和未被命令却成功的参考层。[coverage.tsv](coverage.tsv) 汇总各池覆盖。[coverage48.tsv](coverage48.tsv) 用标签离线核对 48 图空间的可表示性，未选中的图没有跑模型，不能把图覆盖当成结构恢复。对每一靶 P6 的六槽都只有同一种分层。
3. [false_closure.tsv](false_closure.tsv) 的 scope=safe 只计过七门的引导槽，scope=all 也计未过门的几何自闭。rule=all_slots 或 extra_only 统计整池或新增两层序假设。具体规则行只计选中的非 F 槽，另列回落和空选。closure=ring 表示至少一个命令环，path 表示完整命令路径。错图由相应标注的有向连续覆盖定义，闭错环由具体命令环是否在参考中定义。n_nonref_self_rings 是所有有效命令环中的非参考环数。错误命令与错误预测结构是两个事件。
4. [matched_decoys.tsv](matched_decoys.tsv) 给出去重首选与两种诱饵的逐靶证据。Jrev 若等同原池槽则直接配对，不作重复样本。Jswap 交换层 0 席 0 和层 1 席 1，改变 4 条有向边。成员对照只比较同规模的 P6 与 P6_Jmax，见 [member_controls.tsv](member_controls.tsv) 与 [wrong_set_matched.tsv](wrong_set_matched.tsv)。Jmax 最大化相对预测集合的替换数，其与真实成员的交集只在评分后计算。受可用 G 数量所限，部分靶仅能替换 1–2 个位置。
5. [paired_baselines.tsv](paired_baselines.tsv) 对每个首选与 K2、RNA 两种无力基线配对。ctrl_scale_upper 放宽所有安全和堆叠条件，在任意统一正缩放下求最多能闭合多少参考环。[scale_by_endpoint.tsv](scale_by_endpoint.tsv) 又求解要求全部参考环、堆叠与七门同时通过的比例区间。正比例不改变手性符号及法向夹角，其他距离与平面残差线性变化。可行必须同时满足角度、手性、完整连接及所有区间交集，单看两个端点上下界不够。
6. [sensitivity_7SXP.tsv](sensitivity_7SXP.tsv) 是识别增益阈值敏感性的事后反例。仅该表含一行人工统一缩放，未计入任何模型指标。max_pair 列记录第一层最后一条闭合边的两个距离，max_HB_distance 取所有参考边的最大值。[uniform_fit.tsv](uniform_fit.tsv) 从 F 到预测对全 RNA 或主核重原子做去质心和保手性旋转拟合。fraction_reduced 是增加一个最优正比例后减少的残差平方和占比。该最优比例由坐标误差最小化求得，没有为路径成功而调参。缩放例子不能证明真实生成机制。
7. [trace.tsv](trace.tsv) 含 161 个实跑记录。[duplicate_runs.tsv](duplicate_runs.tsv) 独立按序列靶、实体、Tape、完整命令去重。[endpoints.tsv](endpoints.tsv) 有 322 行。A0 表示 K2_F，A1–8 为原池，W1–6 为错集，X1 为跨卡哨兵，S 与 R 分别表示跨席错层及池外反环向，RNA 为 RNA_F。[failures.tsv](failures.tsv) 列所有修复后七门失败，[collisions.tsv](collisions.tsv) 列含碰撞的端点和全部重原子对。Reduce 与 Probe 只处理 RNA，离子在完整系统的未舍入坐标上独立检验。

## 独立复核与可重复性

- 在本目录及实验目录分别运行 `sha256sum -c --quiet SHA256SUMS`。主归档的全部文件和嵌套清单另由 prepare.py 校验。冻结后切勿在原目录执行会生成文件的程序。
- prepare.py 只读实际折外集合与矩阵，层数从 A 的已锁候选复核，另与 §3 扩展口径比对。没有加载 A1 成员集。验证过的 Python 访问清单仅覆盖已记录的工作区文件读取。它不能证明整个系统在任何时刻的文件行为。完整候选的逐槽复原和预锁判定见 [prepare.log](prepare.log)、[prechecked.json](prechecked.json)。
- GPU 1 的 run.py 只接收无标签作业清单、摘要、序列、通用 CCD 与同带张量等运行必需输入。每次按种子重建全量张量并和 A 的档案逐位核对。先双零力，再对两条不同层数的非零力轨迹执行跨卡检查，最后执行全部预定对照。参见 [execution.json](execution.json) 与 [cross.json](cross.json)。仅去掉力记录中的计时列。CPU 和 GPU 无任何参考到选择的反馈路径。
- lock_controls.py 对原池及错集池使用完全相同的 FP32 特征与规则，另调用 selection.py 独立复算未舍入词典序。结果分别带读取摘要写入 original_locked.json 与 wrong_locked.json。grade.py 独立调用 §3–§9 冻结读出，对每一个原始与修复端点重新计算几何、CCD、手性、含离子碰撞及全氢指标。无掩码互斥环在全链 G 上显式遍历。每个池只使用本池选择锁落盘后的参考读出。任何 FP32 与 FP64 判定差均保留原选槽。见 [rank_check.tsv](rank_check.tsv)、[original_consistency.tsv](original_consistency.tsv) 和 [wrong_consistency.tsv](wrong_consistency.tsv)。
- 最终独立重跑完整评测，按固定编号比较所有未舍入字段，详见 [repeat.log](repeat.log)。脚本入口可在 finish.sh 检查。为避免覆盖历史结果，执行器按一次写入设计。prereg.sha256、readout.sha256、endpoint_method.sha256、tables_method.sha256 依次固定输入与选择、决策口径、终点评测及汇总脚本。机器可读的完整端点保存在 original_endpoints.json 和 wrong_endpoints.json，后者包含 B 的全部独立运行，含复验与 RNA 基线。

## 核查时修正的脚本问题

- 初版汇总入口 finish.sh 在生成补充拟合表时，按标签首字符 R 同时纳入了 RNA 基线和反环向。RNA 没有离子追加段，完整同带断言在写表前终止。核对发现在该步骤中混入的恰好是 12 条 RNA 基线。修正版 [similarity_checked.py](similarity_checked.py) 仅增加排除 RNA 的判断，保留原来的 5 条同带匹配诱饵。输出 88 个候选与 5 个诱饵在两种原子范围的共 186 行。正确的汇总入口见 [finish_checked.sh](finish_checked.sh)。原锁和首次执行记录保留。既有选择、评分与比较均未修改。
- 选择器的几何实现为双方共用的冻结 FP32 版本，独立核对另用 FP64 从原始坐标计算。权重与参考评估文件分别用已有摘要核验。报告中只把实际检查过的张量、输出、读取记录和源码视为证据。
