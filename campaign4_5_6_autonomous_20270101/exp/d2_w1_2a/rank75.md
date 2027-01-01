# D2-P0-v1 参考域排序汇总

执行 `bash cpu.sh rank75.py`。程序只读取 groups.tsv、对应 ref 池的 kind/index/stratum/bin/hard 和 scores 的 contacts、I、E_、E0_。main 固定 d01–d06 与 w01–w08，joint 只描述 d01、d06。每个能量前缀要求 12 个主辅臂和 4×3 种子臂。核对池顺序、形状、分数类型及有限性，评分文件内逐行与池的对应关系由生成端保证。新建 rank/，拒绝覆盖。

- clean 排除 hard。all 保留 hard。clean_contact 在 clean 的同层内只比较接触数完全相同的姿态，层内按合法配对数加权。clean_noI 对 clean 使用单独提供的 E0_。
- near、mid 分别用 bin 0 和 1。层内 A = (近姿态能量更低的配对数 + 并列数 / 2) / 配对数。FP32 值精确比较，统计量和门槛用有理数计算，TSV 保留 12 位有效数字。先等权平均每种构象的有效层，再等权平均有效的 rigid、flex 两类。视图内全靶 near、mid 各至少 16 个且至少一对可比才计有效，否则整靶各臂固定 0.5。覆盖不足时仍展示局部诊断。
- targets、kinds、strata 分别记录逐靶、构象类型、层的 A。units 给出 Dev 族内均值或 W0 单靶值。summary 与 effects 按这些单位取中位数，差值为 full 中位数减对照中位数。seeds 报三个种子的单独结果及最低中位数与最少票数，两项可能来自不同种子。leaveout 每次删一整个 block 后重算。sources 记录池与评分文件 SHA256。
- 只在 main clean 评估排序子门。每单位 A ≥ 0.65 计一票，Dev 要求 3/3、W0 要求 6/8，且每个对照差值 ≥ 0.05。Dev 还要求每次留一各差值严格为正。rank_gate5 对 type、geo、dist、TrueForce、RepulsionOnly，rank_gate8 再纳入 J_perm_DA、J_shift_stack、NonSpec_Compress。其余臂及 joint 只作描述。
- effects 以 block 内靶均值配对，排除零差后做精确单侧符号检验。holm_split5/8 在单个 split 内调整，holm_both5/8 将两个 split 一起调整。检验为辅助诊断，不能取代覆盖、梯度或预测域判定。

合成自检用 `bash cpu.sh -c 'import runpy; runpy.run_path("runtime/rank75/synthetic.py")'`，记录见 runtime/rank75/test.log。集成测试将输入与输出重定向至临时目录，仅使用数值数组，验证了 1 个 rigid 层和 64 个 flex 层等权合并为 0.5、同接触筛选、无覆盖、精确符号及 Holm。测试日志中的数字均为合成例。
