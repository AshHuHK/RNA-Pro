# Wave 1C · K2 联合引导与单次重启

GPU 0 单次正式队列，共 76 条轨迹，152 个终点。旧版 7 条无力、无重启 K2 配对对照按原哈希复用，14 个终点另列。所有标签仅来自已授权 Post21 面板。含拓扑的臂为 Oracle 机制验证。

## 设计和复现

- 逐臂设计见 `src/design.py`，独立核对参见 `offline/score.py`。第 1 组按 §13 实列的 3+3+5 个方法逐一保留，5 个新种子共 55 条。第 2 组 4 个其他靶的首种子加 7Q48 的 3 个旧种子，各跑 3 臂共 21 条。补了 7Q48 旧 3 种子的 CoordTwoStage 和首种子的 NoForce_Restart，以免错误地将 CoordHog 当作未重启对照。新种子与旧种子分层。
- 仅 Protenix v0.5.0，10 cycles，B=1，200 步 FP32，重启额外 17 步。每个种子先生成纯 RNA 原生轨迹与 Tape，5 个新种子的原生文件在 `native/7Q48/<seed>/`，旧 Tape 由 `routes.py` 校验后读取。K2/LI2 完整带按实体名保存在 `results/<id>/<seed>/`。RNA 子阵完全不变。离子为独立实体，未给离子坐标或浓度。所有无力臂只从序列和实体输入推理，不用环标签。相邻层 O6 只用于含配位的臂，ExplicitCoord 仅给层成员。CoordHog 叠加有向边，CoordTwoStage 在 t<12 加 plan 0.20 与 pore_minr 0.15，均不给竞争茎。与 Wave 1B 一样固定 HpolishV2 的 40 步尾支。
- 窗口使用 t_hat。扩散步按 0 起算，首次 t<8 在 i=142，t 最接近 24 在 i=126。完成 142 后，当前状态对应 schedule[143]。加 sqrt(schedule[126]²−schedule[143]²) × eps_restart，再使用独立第二程的旋转、平移和原生 churn 噪声重放 126..142，随后仍取原带 143..199。这样不会重复计算首次 churn。第二程带使用 seed+200000，单次加噪使用 seed+300000，共用 `tape_restart.npz`。无重启对照不读取或使用第二程。重启比较同时改变噪声和步数。原生 Gate 0 与重启后零力 Gate 分列。
- 各臂的 `meta.json` 提供输入、哈希、增益和安全检查，`step_stats.json` 记录 pass2 标志，`forces.json` 和 `tail.json` 记录引导、修复，`raw*.npz` 与 `polished*.npz` 保存全重原子和离子坐标。无力臂不写 forces。A 没有运行双 J。B 的独立工作区可复用 sentinel 与 decoys 定义，其中 decoys 枚举全部旧条件的两种图，是可取子集的上限。独立副本读取 A 的新原生与第二程 Tape，并校验 K2 主带。
- `run1/gate/gate.json` 保存正式零力验证，`run1/verified.json` 保存模型终检。GPU 启动前日志见 `run1.log`。每个脚本会在自己的工作目录写输出，本归档只读。

## 结果与审计

- `offline/rows.tsv`、`controls_w1b.tsv` 是全量新端点与旧对照。核心误差和 Probe（RNA 全氢）越小越好。全体系碰撞计入离子。锁定 RNA 七门之外，另要求离子与其他重原子无 <2 Å 的碰撞。主与扩展环不合并。
- `offline/factor.tsv`、`restart.tsv`、`paired.tsv`、`effects.tsv`、`admission.tsv` 按设计聚合，core/clashscore 保留原单位，配对差为前减后。资格列尚待独立双 J。
- `cpu/analysis_plan.md`、`plan.log` 冻结配对和同臂置信度诊断。`cpu/signed_delta.tsv` 和 `signed_mean.tsv` 逐种子和均值将 core、clashscore 两个差值取反以统一改善方向。`same_arm_ranking.tsv` 记录每一臂全部种子分数与首选，不参与通过门槛。未跨实体、方法或 raw/polished 混排。一个靶标的五个种子不能替代五个靶标。
- `cpu/layers.tsv`、`stacks.tsv`、`paths.tsv`、`coord_gaps.tsv` 为离线几何诊断。rc 标明对应间隙是否用于引导，7Q48 的第 3 层仅限扩展评测。
- `trace/{runs,steps}.tsv` 和 `strict.log` 记录不含真值的逐步复核。CPU 复现旋转，CUDA 高斯数组由同带哈希、重生成比对和子阵核验约束。无力臂没有每步施力日志。

在本目录中运行下列命令，只读核验全部内容。

```bash
sha256sum --quiet -c SHA256SUMS
for folder in src run1 run1/gate offline trace cpu native/*/*/ results/*/*/*/; do
  (cd "$folder" && sha256sum --quiet -c SHA256SUMS) || exit 1
done
```
