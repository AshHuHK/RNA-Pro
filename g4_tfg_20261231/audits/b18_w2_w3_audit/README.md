# §18 证据索引

本目录为独立 CPU 评测器和已封存报表。实验目录为 `exp/w2_w3_controls/`。A 的产物始终只读。每次 GPU 进程单独使用 gpu1.sh，先检查主机、空闲显存与分布式训练，再显式绑定设备 1。三进程各自重验零力门，Oracle、折外诱饵、无拓扑负例的输入白名单分别生效。跨卡哨兵不计入独立样本。

- `DECISIONS.md` 固定指标与分母。`selection.py` 和 `selection_audit.json` 包含三套选择的独立重建、56 个槽的清单与实际打开记录比对。A 生成端有频道内外部数据打开记录，排序器按源码与全部 56 个槽复核。此检查不替代对整个计算环境的系统调用追踪。未发现参考标签进入折外选择。教师的时间及家族局限仍按 §15 处理。
- `inputs.json` 列出输入归档。`execution.json` 分列 B 各进程实际打开记录、时间和摘要。`cross.json` 为跨卡坐标结果，`cross_safety.tsv` 为与 A 的 124 个端点逐项比对。原生 RNA 基线在 §11 目录中名为 RNA_RepairOnlyV2，raw 与直接原生预测逐字节一致，polished 是同一无力采样的 HpolishV2 支路。
- `endpoints.json` 和 `endpoints.tsv` 含所有 316 个端点，包括 24 条已封存的配对基线。`safety.tsv` 分组给出末端成败，`failures.tsv` 单列唯一未通过的修复轨迹。碰撞含离子，全氢 Probe 仅计 RNA。表中 full 指体系含全部离子，未使用 full 预测。末端安全不等于整个过程无碰撞。
- `selections.tsv`、`w2a_groups.tsv`、`w2a_paired.tsv` 和 `w2a_gates.tsv` 分别列出所选槽、等靶均值、配对差及准入检查。差值均为引导减对照，RMSD 与 clashscore 越低越好。R2 回落与无折回退在匹配 J 中复用同一无力轨迹。Best_of_Pool_Diagnostic 与 Best_of_Guided_Diagnostic 是事后标签选择，后一项不含无力，8FYH 保留为缺失。所有诊断上界禁止作为无标签排序证据。
- `recovery.tsv` 按原槽比较曾提供与未提供的主标环。`geometry_oof.tsv` 和 `geometry_layers.tsv` 分解 44 个输入的层几何、每个间隙对两离子的距离和落窗数。omitted_gaps 来自施力过程，不表示末端离子位置。层与 RNA 下标从 0 开始，碰撞清单中的残基从 1 开始。`isotropic_bound.tsv` 为 §15 相同的自由缩放分析，忽略安全限制，只给可行环数上界。
- `w2b_families.tsv`、`w2b_decisions.tsv` 和 `w2b_paired.tsv` 对每靶新种子单列。7Q48 来自 §15 既有五颗，未计入本轮 316 个端点。
- `w3_reference.tsv` 与 `references/` 只作离线参考，按缓存 mmCIF 的 ordinal=1 核准日期，按模型 1 作者链解析，保留插入码和可观测位置。`w3_sequences.tsv` 只含 13 个代表名、序列和校验值，供负例推理。`negative_chains.tsv`、`negative_deltas.tsv`、`negative_groups.tsv` 提供全部 19 条参考链细目、K2 减 RNA 配对差及分层均值。unique 行选 §16 指定的每序列一条代表，copies 行报全部参考副本，不能当作 19 份独立采样。
- `methods.sha256` 保留原评测锁。`run.log` 首遍已完成所有坐标计算，在汇总无力负例时，planes 字段的逐环平面误差列表与施力平面计数混用，造成类型错误。`run_final.py` 只把负例组的施力平面计数按 VJP=0 记为零，原列表保留在逐端点文件。全量重跑与首遍 316 个端点 JSON 的 SHA-256 完全相同。记录见 `repeat.log`。单列诊断使用 `extra18.py`。归档后请仅用 `sha256sum -c SHA256SUMS` 复核，复算应另开空目录以免覆盖冻结文件。
