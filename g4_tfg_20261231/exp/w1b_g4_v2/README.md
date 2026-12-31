# Wave 1B · Post21 RNA G4

本目录记录 GPU 0 的单次预排 92 条轨迹。推理仅用 Protenix v0.5.0，10 cycles，单样本，200 步，FP32。两轮 Gate 0 都在任何非零引导之前。复核时从本目录执行以下只读命令。

```bash
sha256sum --quiet -c SHA256SUMS
for folder in src run1 run1/gate offline trace cpu results/*/*/*/; do
    (cd "$folder" && sha256sum --quiet -c SHA256SUMS) || exit 1
done
```

## 分母和输入

- 在 `src/design.py` 和独立 `offline/score.py` 各自枚举了 92 个唯一任务。首种子 12 靶各跑 RNA、K2、LI2 无力对照，7Q48 和 7SXP 再补两种子。共 48 条无力，26 条 RNA 引导，18 条离子引导。无力轨迹跨队列去重。seed 为 20261231、20261232、20261233。
- RNA 的 16 个噪声记录来自 Phase 0 的 batchA、batchB，路由由 `../../exp/w1_pilot/src/routes.py` 固定。离子版本只延长 eps0 与 eps 的末尾两原子，每对 K2、LI2 的完整 Tape 相同。相应 `results/<id>/<seed>/` 内保存输入与两份离子 Tape。每个实体、方法、幅度使用独立目录，裸坐标和修复坐标沿同一随机轨迹末 40 步作两分支。K2、LI2 为两个共扩散的独立实体。无盐浓度或离子位置输入。
- 无力对照和 AntiTrap 均不查环标签。AntiTrap 固定本种子未引导 RNA 终点检出的 cWW 对。其余 42 条含 Oracle 拓扑。ExplicitCoord 只使用相邻层成员集，按离子不复用的最小平底能量匹配。CoordHog 另加有方向的 N1–O6 和 N2–N7 项。7Q48 仅使用主标签两层，即一个间隙。第三层只用于离线扩展评测。模型置信度分实体保存，未跨实体排序或择优。
- `src/safe7_v2.log` 对 52 个旧版终点及一个离子案例做静态复验。CCD 原表只给连接关系，`src/ccd_targets.json` 记录 CCD 单体理想坐标来源哈希、键长和 1–3 距离。此为几何近似，单体理想几何不等同于聚合物精修。每次候选微步检查新增违规，既有错误允许逐步修复。相邻跨残基排斥豁免共价和实际 1–3 近邻。保留 1–4 的 C3′ 对 OP1、OP2、O5′。不使用 SHAKE。
- `run1.log` 含 GPU 空闲检查和每条轨迹日志。Gate 0、权重核验和分支结果分别见 `run1/gate/`、`run1/verified.json` 和 `results/`。跨卡非零复现及双诱饵需另行独立执行，不能将本目录内的 Oracle 结果解读为盲测。

## 复核索引

|文件|用途|
|---|---|
|`offline/rows.tsv`|逐终点坐标哈希、主及扩展图、核心重原子 RMSD、原 cWW 保留、七门与额外离子碰撞、仅 RNA 的 Reduce+Probe 全氢 clashscore|
|`offline/{main4,panel12,ion_targets}.tsv`|四主靶、首种子全体与两靶三种子的分组统计。每组的 raw、polished 分开，按靶或种子等权|
|`offline/{paired,repair,budget}.tsv`|相同实体和 Tape 下对照差、修复差、VJP 次数与各臂扩散耗时|
|`cpu/{panel_fixed,register}.tsv`|首种子无力对照逐靶及全体终点 cWW 序号。序号从零开始|
|`cpu/{layers,stacks,paths,coord_gaps}.tsv`|方向边、单层残差、堆叠、额外平面环、离子到 O6 及间隙中心距离。rc 为该间隙是否收到显式配位提示|
|`cpu/repair_qa.tsv`|噪声路由核验、回退、微步拒绝、终点键长及 1–3 距离偏差、局部 C1′ 距离变化|
|`cpu/v1_check.tsv`|仅在旧版裸终点做四项归一向量诊断。其投影分量不表示旧版中间步经 PCGrad 或 VJP 的实际占比|
|`cpu/decoy_geometry.tsv`|双 J 与目标图在有向边、层成员及层间八配位成员上的交集|
|`trace/{steps,runs}.tsv`|引导强度、权重、退化与能量读出，详细定义见同目录 README|

所有清单封存后只读。不得在本目录上重跑会写入结果的脚本。复现应使用独立副本。即使末端没有硬违规，仍要复核全氢和局部几何。单种子小面板不估计总体效应。缺少 K2 仅有向、LI2 联合引导等配对臂，无法估计完整的因子交互。
