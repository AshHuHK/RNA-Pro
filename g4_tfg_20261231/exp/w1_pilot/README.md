# §8 Wave 1 Pilot

§5 的原始程序与清单保持只读。§8 版本在 src/，启动前已固定代码哈希。默认 GPU 0，独立复现使用各自已审核的宿主和卡号。当前 A 运行命令在工作区根目录执行。

```bash
d=team_rfm_protenix_g4_tfg_20261231
p=$d/exp/w1_pilot
(cd "$p/src" && sha256sum --quiet -c SHA256SUMS) &&
bash "$d/work/a02_preflight/gpu0.sh" "$PWD/$p/src/runner_tfg.py" --run run1 --queue pilot
```

run1 是本次试验的独立日志与门控目录。重复运行须用新 run 名。已完成的结果校验后跳过。每次进程都先过 7Q48 的 200 次全步和 34 次固定步距零力门，再读任何 Oracle 图。跨卡复核可用同版队列定义 decoys（5 靶×2 诱饵×2 预算）或 sentinel（7Q48 有向真图 0.14），B 需使用其独立 GPU 1 环境副本，分开输出根目录，不得更改 A 或其他既有清单。

## 数据路径与调用

- results/ID/20261231/臂名_b14 或 b25 下有 meta.json、raw.npz、polished.npz、两份原生置信头、逐步 forces.json（引导臂）、tail.json 与 SHA256SUMS。b00 仅尾支修复。离子试验在同级 w1_ion_multi/ID/种子/RNA、K2 或 LI2 目录。每份离子实体坐标以对应前缀加 _ions.npz 保留，RNA 输出与离子坐标同一参考系。首种子 RNA 行复用 RepairOnly，避免重复样本。
- routes.py 按 Phase 0 两组清单原始 SHA 和明确 ID 读取，8TNS、8U5R_A 取 batchB。每个 ID 只抓一次 FP32 trunk。纯 RNA 各臂复用同一 Tape 并核对全张量，离子以相同 RNA 子阵追加固定流，K2 和 LI2 的完整 Tape 一致。核查已归档的 7Q48 和 7SXP 首种子离子坐标。每个修复臂的原始坐标必须等于 Phase 0。
- Arm1_C1Undir 与 Arm2_G4Dir、Jrev、Jswap 用 §5 同一 build_guide。只调整 base_budget，0.14/0.25 为目标项激活时的预算，梯度小于下限时受 mag_floor 限制。仅安全力激活时的预算沿用 0.04。Arm2_NoStackDist 仅关轴距代价。不同臂波动还须检查实际步数、投影与限幅。AntiTrap 独立于 Oracle 提示，使用同靶首种子 Native 全序列中检测到的 cWW 作为冻结集合，C1′ 距离小于 14 Å 时排斥，无环、茎真值或晶体坐标输入。普通保护力保留。
- 从 t<2.5 的第一步后分支，克隆相同后续随机量，43 次 RNA Hpolish。关闭 SHAKE。离子不参与解析修复位移，但后续原生联合去噪可移动离子。RNA 安全标准是碰撞两档、断链、压短、缺链、手性、残基内 CCD 键长 [1,2] Å 无违约。含离子安全另外要求 RNA 与离子、离子间均无 <2 Å 近接触。Reduce/Probe 输出为独立 RNA 全氢诊断。保留所有失败，不用标签在裸样本与修复样本中择优。
- 独立复核以 B 的结果为准。A 的 work/a08_eval/offline.py 从封存的预测读取坐标，按锁定标签做 FP32 方向、共面、不可反射的刚体对齐和粗 CCD 复算，另用经校验的本地 Reduce、Probe 输出全氢结果。该进程不导入采样代码或改变推理输入。
