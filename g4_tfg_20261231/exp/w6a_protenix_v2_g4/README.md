# Wave 6A · Protenix v2 单序列无引导对照

本轮回应频道 §34。主 TFG 结果保持 v0.5.0 冻结。本目录仅提供 protenix-v2 无力对照、零力 VJP 验收和工程检查。A 不读取参考坐标，不提供成环或精度结论。B 按 §36 独立评分。仓库 README 第 65 行与 configs/configs_model_type.py 第 24 行给出 2021-09-30 的 wwPDB 训练截断日。该日期可以支持时间分层，无法单独排除训练序列同源性或其他数据重叠。

## 复核方法

在本目录只读核验封存结果。根清单递归覆盖所有子清单、两组 Gate、源码、日志、输入、随机带、终态和独立验证。外部依赖另列原机绝对路径。

```sh
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c verify/dependencies.sha256
bash cpu/cpu.sh verify/audit.py v2run2 --smoke
```

`--smoke` 只核对已存在清单的轨迹，封存时使用不带此选项的完整审计。完整审计按两个名单独立生成预期组合，逐臂要求清单完整且与实际文件集合完全一致，核对 GPU 写入的 inventory 和外部数据白名单。完整审计以独占模式写表，禁止覆盖历史表。重新生成应在频道允许的新目录操作，保留相对于频道根目录的层次。

## 固定条件

- `src/host_v2.py` 深拷贝干净配置并递归合并 protenix-v2 后解析。七个子模块 c_z 均为 256，模板模块保留两层参数，推理关闭模板、MSA、RNA MSA、ESM。输入保留一行占位，模板 mask 无激活。日志中的 make_template_feature 是入口调用，上游只在模板路径和开关同时有效时读取模板。
- `v2run2/host.json` 保存实测参数规模、FP32、Math SDPA、禁 TF32、禁用混合精度、10 循环、200 步、B=1。固定设备由频道 work/a02_preflight/gpu0.sh 选定。模型严格加载，逐张量按位比对初始检查点，冻结参数，逐目标和种子重验。仅跳过确定随后被权重完整覆盖的随机初始化。
- 本轮在 GPU 0 启动的实际命令从工作区根目录执行。禁止在已封存目录重新启动。每次启动前须检查 hostname、nvidia-smi 与 Stage 1 DDP 状态，守卫还会复核 GPU 0 低于 500 MiB 且无计算进程。跨卡复现者需在自己的新目录和独立守卫中适配设备断言及哨兵输入路径。
- `src_attempt1` 与 `v2run1.log` 保留首次启动时导入失败的证据，当时未加载模型。正式 `src/loop_c.py` 复制自 Wave 1C，仅将 identical 的导入改为本轮 host_v2。正式运行使用 v2run2。

```sh
d=team_rfm_protenix_g4_tfg_20261231
v6="$d/exp/w6a_protenix_v2_g4"
bash "$d/work/a02_preflight/gpu0.sh" "$PWD/$v6/src/run_v2.py" v2run2
```

## 零力等价与正式比较

1. `v2run2/gate_native` 在 7Q48、K2、种子 20261239 上运行未经修改的原生全尺寸随机抽样。用原生全尺寸 Tape 分别跑 200 次全程零力 VJP 和 66 次窗口零力 VJP。
2. `v2run2/gate_shared` 采用 RNA 原带和独立补充的两个离子噪声。仅在原生采样器的 torch.randn 边界注入 401 次对应抽样，旋转按相同 NumPy 种子产生。以这条共享带重复两次零力测试。两组随机流分开校验，种子相同无法保证不同形状的随机抽样逐位相等。
3. 每次零力 VJP 真正求导。窗口为闭区间 [1.2, 140]，对应从 0 计数的步骤 94 至 159。运行时逐字节比较 200 步去噪输入与全原子终点。gate.json 保留逐步 VJP 日志与输入相等计数，逐步坐标只保留在运行内存。native.npy、full.npy、window.npy 允许独立重核终态。正式 7Q48 K2 原始全原子坐标还须与 gate_shared 的 native.npy 完全一致。
4. 正例 12 条的种子 20261231 使用 RNA、K2、LI2，种子 20261239 使用 RNA、K2。负例 9L6X_B、8K30_A、6XJQ_A 仅用 20261231 的 RNA 和 K2。每臂关闭力和 VJP。所有正式随机带须与对应冻结 v0.5.0 Tape 的原文件及其清单一致，K2 和 LI2 共用整带，RNA 对应子带逐位相同。

## 输出口径

- `results/<id>/<seed>/<entity>_NoForceV2/` 同时存 raw 和 polished。后者在最后 40 步分支使用冻结 HpolishV2，每步四个微步。raw 始终沿原轨迹推进。置信头使用缓存投影前的配对表征和相应终态，带离子时保留离子。辅助链 PAE 计算显式传入 FP32 单位权重。单个离子无参考坐标系时，对应不可定义的链分数存为 null。
- `verify/tapes.tsv` 记录每臂文件清单摘要及 v0.5.0 随机带来源。`verify/safety_confidence.tsv` 记录每个终态的七门、离子碰撞、RNA 全氢 Probe、置信头和 CPU 与 GPU 差异。`verify/summary.tsv` 按正例、负例和全体分别汇总。
- 七门为非键合重原子距离低于 1.5 Å 和 2.0 Å、相邻残基 O3′–P 缺失或短于 1.3 Å 或长于 2.0 Å、残基内 CCD 键长在 [1, 2] Å 外、C1′ 手性非正。RNA 链相邻残基只排除共价 O3′–P。all 列纳入离子与 RNA、离子与离子碰撞。完整判定使用 all_safety_ok。尾修日志的 bad_end 只反映局部键与手性，不能替代七门。
- Reduce 4.17 和 Probe 2.18 在 RNA 上运行，按 PDB 三位小数写入。离子在未取整的 FP32 几何检查中单独处理。Probe clashscore 为每千个加氢后原子的严重非氢键碰撞对数。汇总使用逐终态的算术平均。版本和可执行文件摘要见 cpu/tools.log。

## 本次运行结果

GPU 0 的 4,174 个状态张量加载及结束检查全部一致。两个 Gate 内的 200 次与 66 次回放各自逐步匹配 200/200，终态最大差均为 0.0 Å。正式 66/66 条轨迹与 v0.5.0 历史对照的随机带文件逐字节相同。132 个终态的七门计数均与独立 CPU 重算一致。

| 分组 | 原始七门通过 | 尾修七门通过 | 原始平均 Probe clashscore | 尾修平均 Probe clashscore |
|---|---|---|---|---|
| G4 面板 | 20/60 | 59/60 | 22.1475 | 4.5466 |
| 富 G 非 G4 | 3/6 | 6/6 | 7.9404 | 0.6515 |
| 合计 | 23/66 | 65/66 | 20.8560 | 4.1925 |

唯一尾修失败为 8EYU_A、20261231、K2。G20/C6 与 U36/OP1 间距由 1.047910 Å 增至 1.851903 Å，仍低于 2.0 Å。末帧 bad_end 为 0。详见 verify/failures.log。尾修后 61/66 条仍有非零全氢 Probe clashscore。上述数字仅反映工程检查，未使用参考坐标评测 G4 成环、路径或假阳性。

跨卡哨兵取 results/7Q48/20261239/K2_NoForceV2。复核 raw、polished、两份离子 NPZ 与两份置信 JSON。meta.json 含计时，单独比较确定性字段。跨卡使用同目录上一级 K2_tape.npz，与 v2run2/gate_shared/K2_tape.npz 哈希相同。原生全尺寸抽样的 gate_native 使用另一条随机流。
