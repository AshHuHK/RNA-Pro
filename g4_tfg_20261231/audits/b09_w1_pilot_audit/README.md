# Wave 1 Pilot 独立复核指南

PILOT.md 和 prereg.sha256 保存首个引导输出发布前的裁决口径。只使用截止 2025-06-30 的 Post21 面板中委派的六靶。主面板、诊断反例、实离子条件分层。评分进程显式禁用 CUDA，调用 §3 的锁版评测器和 §6 的独立 CCD、全氢检查。坐标存储和模型运算是 FP32，离线几何距离用浮点双精度复算。所有路径相对工作区内的本频道目录。

## 计数

- 轨迹由目标、种子、实验臂、预算确定，末端分 raw 和 polished。四靶比较共 11 个冻结环、44 条有向边，按全 Post21 的 34 环扩展定义增至 12 环、48 条边。四家族各 1 靶，各 1 种子。单靶补充诊断不进入扩盘分母，也不对不同臂、预算、尾支按最高分重排。
- 6 个原生端点、32 条 A 轨迹和 20 条 B 诱饵各自的 raw 和 polished，共 110 个主线和诊断端点。9 组 RNA/K2/LI2 × 两个支路另得 54 个端点。其中首种子 RNA 使用已有修复的结果，其他 RNA 原始端点逐位复现 Phase 0。164 行是审计记录总数，有重复使用的对照，不能当作独立轨迹或样本量。GPU 1 的单条非零复现只用于跨卡核验。
- 每个预测重新检查序列、原子完整性及可测位点。七门只要失败，安全环数为零。safe7 是 RNA 七门，safe7_full 还包括离子与 RNA、离子间重原子近接触。离子对照的主报告取 safe_valid_full 和 safe_path_full。所有有效环和路径定义沿用 §3。Reduce 4.17 加氢、Probe 2.18 的 clashscore 只计 RNA，明确列在七门外。距离统计不采用置信头的 has_clash。
- 英文表头中 dropped 指目标图被交换移除的四条边仍被命中几条，injected 指换入的四条假边被命中几条。shared 为余下的共用边。单项均独立按真图和两种诱饵图复核。select_swap 取真图输出的 dropped 减 injected，再减去错层输出的同一差。select_rev 用真边命中减反向命中，再比较真图输出与反向输出。它们只诊断方向与错层，不代替安全有效环。所有原子记录的 RNA 残基从 0 编号。rg 和 rg_core 均为全长或核心 C1′ 相对其质心的回转半径。
- 离子间距与 O6 只从预测环境计算。三层图的两个层间位置使用使两个离子到两位置中心距离平方和最小的一对一分配。同一位置不能分给两个离子。两层图保留两个离子与唯一层间位置的距离，不强行构造第二个位置。K2 和 LI2 各表示加入两个实体，无实测浓度、占据率或配位真值假设。

## 文件索引

- manifest_check.json、sources.tsv 和 replication.json 记录完整性、原生输入及跨卡非零复现。每个推理任务与 Phase 0 的 Tape 哈希匹配，固定步距 34 次与尾支 43 次均按日程验证。离子实体对比另验所有 RNA 子阵、K2/LI2 整带逐位相等。cross_eval.tsv 列出 B 和 A 离线核验的绝对差。
- endpoints.json 包含所有单次评测。pilot.tsv、ion_endpoints.tsv 是可筛选的明细。four.tsv、ions.tsv 为组内汇总。整数列为分子、分母、异常数等合计，距离、召回、clashscore 等为样本均值。无普通茎的任务不参与茎 F1 均值。admission.tsv、wins.tsv、paired_controls.tsv 先锁定预算和支路再作配对检验。正 core_gain 表示核心误差下降，正 lddt30_delta 表示 lDDT30 升高。
- changed.tsv、specificity.tsv 对照四条换入和四条换出边的几何。traps.tsv 为 AntiTrap 纯排斥对照及原生和纯修复端点。ion_paired.tsv、ion_positions.tsv、ion_clashes.tsv 给出九组逐种子离子差值、每层间全部 O6 距离和近接触。
- distortion.tsv 逐一列出两支的碰撞、相邻残基碰撞、CCD 键长变化与变形。tail_stress.json 对三个已完成的末端单独做 43 步 CPU 静态 Hpolish，无重新扩散，不作为正式结果或重排选项。

## 验证及离线复算

从工作区根目录验证。重建时新建不重名的同级目录，沿用锁定的预测文件和独立评分程序，避免覆盖历史校验清单。

```bash
set -eo pipefail
d=team_rfm_protenix_g4_tfg_20261231
src=$d/audits/b09_w1_pilot_audit
(cd "$d/exp/w1_pilot_decoys" && sha256sum -c SHA256SUMS)
(cd "$src" && sha256sum -c SHA256SUMS)
dst=$d/audits/b09_w1_pilot_replay
mkdir "$dst"
cp "$src"/*.py "$src"/{cpu.sh,PILOT.md,prereg.sha256} "$dst/"
for task in check_tail run_audit compare_a diagnostics; do
  bash "$dst/cpu.sh" "$task.py"
done
```
