# 场景 A 第四轮独立复核

[裁决](VERDICT.md) 使用 [执行前固定的读出](DECISIONS.md)。仅用于 2021-09-30 后至 2025-06-30 含当日的 12 条 Post21 RNA。已知形成 G4 是前提。三种输入信息量不同，单靶 8G 敏感性另外报告。没有真实 DMS 数据。算法没有输入具体分层、边或方向，包含动态四元环的先验。所有统计都限定本随机种子。

## 可复算证据

- `recheck_rfm.py` 只复核已冻结的折外预测来源与逐位 FP32 得分，独立复算原始 Slot1 的行列最大值规则。输出在 `recheck_rfm.log`。`prepare.py` 在单独 CPU 进程检查 A 的 859 项、60 份子清单、时间顺序、路由、文件访问与冻结基线。独立控制输入在 `../../exp/w4a_controls/plan.json`，仅包含待测集合及运行参数。评分前，B 的 GPU 进程只接收已选的匿名集合，没有打开参考结构或分支映射。跨卡比较通过事先记录的文件摘要和离线逐数组二次复核。Python 访问记录仅约束指定代码范围，不能证明未记录的系统级访问不存在。
- `input_check.json` 与 `members.tsv` 记录输入、同一物理输入对应的各逻辑分支、最大替换集合与成员覆盖。`membership_groups.tsv` 分列分支、子集、实际施力和可错集靶数。8FYH 在 A2 回落 F，主统计保留该靶，成员召回只算实际有折输入。
- `execution.json`、`cross.json`、`prefix.tsv` 记录逐位配对和工程复现。GPU 1 启动检查与 31 条运行详见实验目录的 `gpu1.log`、`gpu1/verified.json`。2 次跨卡复测单列。7QA2 的 u06、u07 独立构造出同一错集，T 两次均运行。另有 7SXP 的 u11 错集与 u09 原集合相同，C 和 T 各重复一次。按完整的靶、实体、种子、集合、臂去重后，79 次新实验对应 76 种输入，分支内配对全部保留。见 `duplicate_inputs.tsv`。
- `grade.py` 调用 §3、§6、§9 已锁的独立几何读出与 RNA Reduce/Probe，按 FP64 复算并单独检查含离子的全部碰撞对。新版 200 步按更新记录核验，旧版 F 没有 updates 字段，按 201 点冻结时间表、空引导、40 帧尾支和 §12 存档回查。每个端点的原始读数保存在 `main_endpoints.json` 与 `controls_endpoints.json`。`endpoints.tsv` 为精简表。`cross_safety.tsv` 与 A 的 100 个端点对表。`safety.tsv` 的不同分组相互重叠，不能纵向相加。`failures.tsv` 使用一基残基编号，其他集合及环使用零基编号。
- `dynamics.py` 从逐步记录的 O6 距离重新枚举配位指派，按原 FP32 运算次序，包括按舍入倒数缩放。对环通道逐步复核选择、一致性、已选边损失和启停。仅终点拥有完整原子坐标，另按 FP64 对所有终点独立求全局最小环代价。不从已选接触推断中间帧完整代价矩阵。`dynamic_groups.tsv` 中 step 含 early 和 late 两行，C 的环通道只作诊断。`step_checks.tsv` 和 `dynamic_endpoints.tsv` 保存逐行证据。
- `groups.tsv` 的 whole 为适用分支全集，J_matched 是有合法错集的同靶比较。`by_target.tsv`、`panel_gates.tsv`、`decisions.tsv` 和 `promotion.tsv` 分别展示逐靶结果、逐子集判据、决策和后续种子准入。`ion.tsv` 的差中差为 (K2_T−K2_F)−(LI2_T−LI2_F)，仅替换输入实体。对 RMSD 等误差指标越低越好。
- `paired_scale.tsv` 利用参考双接触和面误差约束的公共缩放区间计算控制结构安全环的宽松几何上界，忽略安全与堆叠。`unmasked_scan.tsv` 为补充全 G 无掩码扫描，两个不重叠合格环过堆叠筛选才计一对，此列并非完整参考路径。`historical_oracle.tsv` 和 `historical_8G_steps.tsv` 是跨轮同带诊断，施力窗口中的项和实现不同，不能当成纯信息消融或新样本。
- 队列排除重复后仍是同种子、同靶共享噪声的配对实验，不能作为独立重复。只可作本集合条件下的描述。原始清单复核可在本目录执行 `sha256sum -c SHA256SUMS --quiet`，在实验目录另查同名清单。历史目录冻结，不应就地重跑写文件的步骤。

## 运行顺序与实现更正

- 归档先核对各级 SHA，再用 CPU 进程 `recheck_rfm.py`、`prepare.py` 独立还原输入。GPU 进程仅在 `gpu1.sh` 设备和训练状态检查后启动。CPU 评测采用 `grade.py main`、`grade.py controls`，随后 `grade.py repeat` 独立重复，逐项比对全部数值。内部诊断按 `dynamics.py main`、`dynamics.py controls` 计算，`process25.py` 汇总。
- 初版制表时预估只有 7QA2 的 T 重复。全表键检查又找到 7SXP 跨原集和错集的两条重复。保留初版 `summary25.py` 的散列，执行 `tables.py` 代替它的主入口。仅修正物理输入数断言、核验重复文件并新增记录，调用相同的决策和分支函数。所有冻结终点、逻辑比较与门槛未改。`paired_history25.py` 用于历史诊断。
