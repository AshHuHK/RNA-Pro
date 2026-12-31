# Wave 5A 静态组层搜索与预测结构自洽筛选

这里交付 20261239 种子的候选、同带基线、预测和盲选。唯一主检验是 P6 + R_SelfCmd。P6+2 为另列的扩池分析。候选层内自闭与恢复参考结构是不同指标，只有后续独立评测可以裁决结构命中。

## 输入和适用范围

前提为已知目标可形成 G4，另给来源于参考模拟的层数 m。核心 G 来自历史回顾性折外预测。面板曾经被检查过，10/11 折存在较晚面板，8U5R_A 与训练中的 8U5J_A 同族。新种子只用于避免复用旧种子，不构成时间盲测或新靶独立验证。本波没有实测 DMS 或 NMR 输入。

候选由 `locks/lock_pools.py` 在独立无 GPU 进程中生成，白名单与逐靶矩阵访问见 `locks/pool_access.json`。输入仅含纯序列、已锁 RFM Top8/Top12、层数、折路由及核过整包和逐矩阵摘要的 cwh.npz。共有 11 个折外靶。8FYH 缺折，保留在总分母，所有规则只可回退安全的 F。

1. 将升序 4m 个 G 等分成 A/B/C/D，按段内位次构成层。固定 A 开头，槽 1..6 依次为 BCD、BDC、CBD、CDB、DBC、DCB。所有层使用同一环序。P6 只变环序，层成员固定。
2. 固定 A 升序，B/C/D 可正反，得到 8 个分层，每个 6 种环序。逐层按命令边顺序累加单精度 log(max(cWH[i,j],float32 最小正规数))。7 个其余分层各取最佳有向图，再取分层互异的前两名作为槽 7、8。平分按升降位次、环序号。完整池有 88 个槽，主池 66 个槽完全包含在内。
3. `inputs.sha256` 校验两份候选、全槽分数与预先锁定的二维选择。`prelaunch.sha256` 记录启动前的输入、GPU 实现和 CPU 选择规则摘要。唯一一份正处于收尾阶段的单测日志在快照生成后追加了一行 PASS。完整 1,093 字节保留为 `cpu/checks_complete.log`，原锁对应的 1,012 字节前缀保留为 `cpu/checks.log`。`verify/check_run.py` 核对两者仅差末行。所有原摘要、源代码和输入保持一致。
4. 候选与评分隔离。GPU 在频道内仅读扩池候选、三列序列表和两份通用 CCD 文件及运行源码、运行产物。未传概率、参考坐标或标签。CPU 选择只消费已封存的修复终点和预注册输入。完整的输入审计边界是 Python 文件打开钩子记录的工作区数据。

## 同带回放

使用已冻结的 v0.5.0、10 cycles、B=1、200 步，全部扩散与势计算为 FP32，禁用 AMP 和 TF32，启用 Math SDPA 和确定性算法。`src/engine.py` 相对 Wave 2A 的复用改动为种子和保存力数组。引导由 Wave 1C 的 `guides_c.build_c(a,seq,Q,(),'CoordTwoStage')` 原样提供。窗口 94..159 共 66 步，eff_amp 为 0.12，低于 12 的 23 步使用原有平面和孔径项，无重启。尾部固定 HpolishV2。

预测位于 `results/<id>/20261239/slot<整数>/`。槽 0 代表同靶 K2_NoForceV2。其余槽保留 `force.npy`，为 66 个返回给 VJP 的 FP32 力堆叠，形状 [66,1,n_atoms,3]。同靶目录另存 RNA_tape.npz 和 K2_tape.npz，后者只给 eps0 和 eps 追加两个离子。跨卡哨兵取 8K7W_A 与 8U5R_A 各自的槽 1。比对 raw.npz、raw_ions.npz、polished.npz、polished_ions.npz 与 force.npy。计时字段不属于物理量。

## 选择规则和复用接口

- `cpu/checks.py` 的 evaluate(folder,'polished',seq) 返回 FP32 重原子字典、两离子数组、独立七门及离子碰撞、RNA 的 Reduce/Probe 结果。纯 RNA 基线可用 evaluate_rna。安全资格由 all_safety_ok 决定，bad_end 不可代替。
- `cpu/self_geom.py` 的 self_cmd(x,ions,Q) 独立按命令图计算完整路径、有效环、双窗有效边和最优合法离子接触数。有效环要求 4 条有向边各两距离落在 [2.4,3.6] Å 且 40 点平面 RMS 不超过 0.65 Å。相邻层双侧投影高在 [2.7,4.1] Å，横移至多 2.5 Å，法向夹角不超过 30 度。三层还要求两端 O6 质心距至少 5 Å。离子按相邻八氧分组作最大落窗计数，窗口 [2.5,3.2] Å，两个间隙不能复用离子。
- unmasked(x,seq,m) 仅从全链 G 寻找候选，按循环移位去重，保留方向。统计封顶 m 的最大互斥有效环数，并检验是否存在 m 个互斥有效环组成的完整路径。两层链不能满足三层路径要求。
- `cpu/rules.py` 的 choose(rows,prelocked) 可供 B 对等规模错集池复用。rows 是以整数槽为键的字典，含 0 号 F。每个槽给 safe、clashscore、ranking_score、unmasked_path、unmasked_rings。引导槽另给 self_path、self_rings、self_edges、coord_contacts 和 sum_log_p。prelocked 是预锁的本池 2D 胜出槽号。使用完整精度，安全 F 的同分优先，其次最小槽。规则需要回退时若 F 也不安全，留空并计失败。只用 polished 选，raw 沿用同一索引。

|规则|安全资格与降序键|
|---|---|
|R_SelfCmd|至少一个有效命令环。完整命令路径、命令环数、命令边数、合法接触数、负 clashscore|
|R_SelfUnmasked_WithF|纳入 F。全链完整路径、最大互斥环数、负 clashscore。全零环回退安全 F|
|R_SelfPlusRFM|至少一个有效命令环。完整命令路径、命令环数、折外对数和、负 clashscore|
|R_Conf3D|在安全引导槽中按原生 ranking_score 选择|
|R_RFM2D_Only|开跑前锁定的单槽。若不安全只回退 F|
|R_Slot1_ABCD|固定槽 1。若不安全只回退 F|

## 验证入口

在本目录执行 `sha256sum -c SHA256SUMS --quiet`。输入链另可执行 `sha256sum -c prelaunch.sha256` 与 `sha256sum -c inputs.sha256`。子清单在对应目录内复核。运行时只读验证命令为 `bash cpu/cpu.sh verify/check_run.py --partial`。正式运行以独立进程生成一次性 `selection/selections_locked.json` 与访问记录，整目录原子发布，不允许覆盖。锁文件 `targets[id].slots` 记录特征、七门、Probe 及清单指纹，`targets[id].pools[pool].selected` 为规则到槽号映射，decisions 含资格与弃权原因。对照用的去重槽列表另见 `verify/choices.json`。

## 工程核验与盲选结果

Gate 0 全 200 步与窗口 66 次零力回放均逐位一致，最大差 0.0 Å。权重比对 4092/4092。共 12 个 F 和 88 条引导轨迹，5,808 次引导力均非零，低噪通道启用 2,024 次。12 个 RNA/K2 Tape 对按张量核验，候选与 F 完整同带。运行终检见 `static1/verified.json`、`verify/run.log` 及 `verify/arms.tsv`。

|修复端点|七门含离子通过|平均 RNA Probe clashscore|至少一个有效命令环且安全|完整命令路径且安全|
|---|---:|---:|---:|---:|
|F|12/12|5.171|不适用|不适用|
|P6|66/66|6.870|3|0|
|额外两槽|21/22|8.417|2|0|

唯一不安全的修复终点为 8TNS 槽 8，C1′ 手性非正 1 处。修复后 100 个终点含离子均无 <2 Å 非键重原子碰撞，95 个仍有非零全氢 Probe clashscore。七门独立复算与 GPU 日志 200 个端点的计数一致，原始及修复后明细见 `verify/safety.tsv`。

六规则两池合计 144 个选择在 `verify/check_selection.py` 中独立复算一致。主规则 P6 的非 F 为 7Q48、8F0N_A、8U5R_A 各槽 1。P6+2 的主规则另外选 7SXP 槽 8。两池没有任何候选完整闭合命令路径。部分自闭、无掩码成环和参考结构恢复必须分别评测。对照索引及具体 Jswap/Jrev 环在 `verify/controls_needed.json`，由 B 独立复核。这里未访问参考坐标或配对真值。
