# §3 独立评测与复现实验

本目录在所有非零引导样本揭盲前固化。坐标只用于外部评测。仅 runlist_Post21.tsv 和 runlist_Pre21.tsv 供原生推理程序读入，三列为 ID、完整序列和 SHA-256。oracle_decoys.json 只允许用于标明 Oracle 的对照。盲选程序不能读本目录的其他标签、坐标或掩码。按完整 RNA 序列采样，单链、无离子、无配体，缺位不裁剪。参考结构存在配体、蛋白或多聚装配时，这是缺条件的单链预测任务。

## 数据来源及复核

- census.py 只读两个本地 mmCIF 库中的指定 ID。比较各副本 ordinal=1 的日期，核实与最早修订日一致。日期界线分别截止 2021-09-30 和 2025-06-30，均含端点。panel.tsv 是截止日内明细，任何统计分 Pre21.tsv、Post21.tsv。Post2506* 隔离，禁止拿来设阈值或回流。9HR 系列按作者链给出含 GTP 的几何候选，副本不扩增样本数。controls.tsv 只含上游复核的 26 条，不补入预先排除的 5 条。
- 对照固定作者链，mmCIF 规范序列与 routes.tsv 链哈希逐字一致。列出装配描述与不含水的非聚合物清单，非聚合物存在不等同于口袋占据。参考用模型 1 正占有率重原子，共有原子和每残基占有率总和最大的替代构象，平手取字母序。索引均为 label_seq_id 减 1。reference/index.json 记录作者编号、label 链、修饰、插入码、替代构象、C1′ 及原注释可见位。reference/*.npz 存有坐标，层序以原链接图两端中字典序较小的环为首，反转层序不改变层邻接。层内只合并循环移位。NMR 不按预测挑模型，nmr.tsv 单列主层全部 90 个模型对同一冻结标注的几何检查。
- 只读核验 fold1/2/3 对应训练清单及 folds.jsonl 哈希。按 PDB、链哈希和矩阵键查路由，对原始及规范序列核同 PDB、全同、整段包含和共享 18-mer。未审基础预训练数据，不把这些检查称为绝对未见。frozen_candidates.json 非空只是文件覆盖，未认证其独立 OOF 来源。rmdb.py 仅读本地公开 ARCHII 两个 RDAT 的序列注释。无匹配不外推到其他库。
- 所有诊断基于本地资产。Reduce 和 Probe 在 PATH 中未检出，未给出全氢碰撞分数。

## 预定独立评测

- 评测进程只读已提交预测。evaluate.py 接受带 xyz[B,N,3] 的单链 FP32 文件，经原子完整性、序列、重复键和有限性检查，再以双精度做几何统计。模型采样本身全程 FP32。每条轨迹单独保存结果。全链及核心 C1′、核心全部同名重原子分开作禁止反射的 Kabsch 拟合。主分母是模型 1 可观察且双方同名原子，报告计数。RNA TM 用固定序列 C3′ 对应、可比残基归一，尺度按 [US-align RNA 参数](https://raw.githubusercontent.com/pylelab/USalign/master/param_set.h)，多起点迭代加权拟合近似最大值，与自由重排 US-align 分开。lDDT 取跨残基参考距离 <30 Å 的重原子对，绝对误差分别 <0.5、1、2、4 Å 四项平均，另报 15 Å。
- 双距离几何代理为 i→j 的 N1–O6 与 N2–N7 均在闭区间 [2.4,3.6] Å，无氢角度，不能作为直接氢键观测。4 条全中计闭环，40 点面 RMS ≤0.65 Å 计有效环。双侧 O6 中心高各 [2.7,4.1] Å、横移各 ≤2.5 Å、无向法向夹角 ≤30°，且隔层距离 ≥5 Å 计相邻关系有效。path_ok 要求全部标注层与邻接恢复，不排斥其他环，额外几何环单列。参考以历史 links 为主，扩展层只作敏感性分析。Jrev 反向全部环，Jswap 在相邻层互换一席，最小化有向边序距排序后的 L1 改变量，层数、G 集和普通茎不变。效果均对真目标计分。
- 普通茎为历史 canonical 标注与观测区内 AU、GC、GU 几何接触的集合 F1。序距 ≥4，C1′ 距离 [8.5,12] Å，至少两条指定接触在 [2.4,3.6] Å。保留多配对以惩罚堆积，空真值报 NA 和预测数。cww_self.tsv 给出代理与原注释的差异。
- 跨残基重原子无序对，含相邻，仅排共价 O3′–P，报 <1.5 和 <2.0 Å。全序列每个连接统计 >2.0 Å、<1.3 Å、缺失及 [1.52,1.70] Å 外数。safety_ok 要求前三类连接异常、两档碰撞和 C1′ 手性非正数均零。手性取从 C1′ 指向 O4′、C2′、糖苷 N 的三向量行列式。safe_path 要求 safety_ok 和 path_ok。χ 偏差 >90° 单列。以上检查不能排除所有糖环变形、相邻键异常或路径穿链。
- 同一臂裸坐标和同预算抛光坐标均保留。零碰撞结论须逐输出验证，未过安全门的样本保留并按失败计。参考结构自身若缺原子，单列缺失连接，不以跨缺口插值补坐标。

## 重放

在工作区根目录执行下列只读校验及单结构评测。重建时应将脚本复制到本频道 audits 下同层新目录，按 census.py、runlists.py、rmdb.py、validate.py、reference_sensitivity.py 顺序运行。仅当有 GPU 复现任务时从新的同层目录运行 bash gpu1.sh gate0.py replica1，然后执行 replicate.py。gate0.py 为 A 的复现实验原脚本，host05.py 只改 GPU 断言和注释。独立评测和反例代码无模型依赖。

```bash
b=team_rfm_protenix_g4_tfg_20261231/audits/b03_panel_audit
p=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
(cd "$b" && sha256sum -c SHA256SUMS)
sha256sum -c "$b/inputs.sha256"
"$p" -B "$b/evaluate.py" 7Q48 "$b/replica1/native.npz"
```
