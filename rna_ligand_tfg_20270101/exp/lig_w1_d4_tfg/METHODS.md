# §48 执行细节和复验入口

## 两条轨道

- D4 在两底座各自的原生无镁 L0 完整池上执行，切勿把同一预测的三个终态当独立样本。无参考精修仅用预测端拓扑、CCD 化学图、序列、原子名和坐标。分母与排名沿用 §46。终态为 raw、fixed_budget、with_rollback。主判断采用带回退的输出。发现集的家族划分暂沿用 §46，不能由此推定新折叠泛化。
- ORACLE DIAGNOSTIC 仅诊断 3 个 Type-A 发现靶。标签生成进程使用这 3 个公开参考。引导进程仅能接收冻结的 2D 类别及端点或者无序足迹残基下标，无配体真值坐标、配体朝向、参考距离或原子对映射。补充对照是无标签 C1′ 回转半径压缩。诊断只用 protenix-v2 L0。对照与方法共用同一组 9 条原始无力基线，均只计一次。未调用任何 RFM 权重。
- PLAN.md 锁定目标和超参数。ANALYSIS.md 补足 §43 区段数约束与分析口径。D4 与 Oracle 的能量、评测和预测脚本分离。CPU 推理不允许读取任何参考坐标。使用 B 评测器时独立进程读取早已授权的公开发现集参考。严格禁止在其他封存数据上运行。

## 预测端几何约束

hpolish_v3.py 的 API 不接受样本名、参考或排名。polish_batch.py 在驱动端用 ID 找出固定输入，按冻结的无构象配体图排序，输出再恢复原子顺序。通过 Python audit hook 拒绝读取频道内的评测表、Oracle 标签、参考元数据和其他脚本产物。blind_chem.py 仅提取已锁 SHA 的 §46 化学与几何工具函数，避开直接加载模块时会读取的含参考元数据的全局表。PoseBusters dock 的 RNA 走受体 ATOM 通道，按 B 的 22 项布尔和适用诊断值、CCD 四面体及 E/Z 判别。此工具没有专门校准 RNA 的相互作用。第三方 CPU 化学工具以及 B 的离线高精度交叉验证沿用冻结原配置，神经推理、可微能量、坐标和几何优化全程 FP32。

- 按真实预测拓扑检查全部 RNA 残基内键（1 至 2 Å）、相邻 O3′–P（B 原生安全门 1.3 至 2.0 Å，任何接受修改的结构要求 1.52 至 1.70 Å）以及四个核糖中心的有向体积符号。体积绝对变化加二次惩罚并记录，符号为硬约束。碰撞统计排除 RNA 同残基及相邻 O3′–P，配体内排除拓扑距离不超过两键的原子对。原始已全安全时直接复制文件，无需将原生合格但窄区间外的磷酸链强行改写。
- RNA 每原子位移上限 1.48 Å。配体只有最多 0.22 Å 的整体平移，冻结其键、键角、芳环、E/Z 和所有内部非键距离。因此预存的配体内部错误不会凭空修复。配体内远程非键出现在势能和硬门中，其距离在可行域内恒定。RNA–RNA 及配体远程非键势目标 2.135 Å。RNA–配体为 0.75 倍 RDKit 元素 VdW 半径之和与 2.45 Å 底线取高，含 C 对底线 2.55 Å，再加 0.075 Å。邻接表半径包含双端最大位移，精修后按硬门重新核查。
- 三阶段 L-BFGS，强 Wolfe 线搜索。固定预算上限依次 48、72、96 次迭代，硬约束势权重 24、256、4096，允许优化器满足停止准则后提前结束。无按结果重试。保留短程残基内距离和共价结构的弹性约束。任何未能通过安全门、窄链、位移、手性、配体内部距离不变和排斥余量的修改均回退。既保留未经回退的固定预算结果，也保留原坐标和原因。重复运行用不同 CPU 进程直接比较坐标 FP32 的整型位表示。
- Probe 只覆盖 RNA，与 PoseBusters、重原子 <2 Å 安全门分列。未设 Probe 分数阈值。Probe 不参与优化、回退或选样。

## 诊断输入及引导

labels/ 保存初始无坐标标签和分箱可行性证据。实际输入只用 block_labels.json。原来的错口袋没有匹配片段数，故在任何非零引导前中断 gpua1 零力预检并加强约束。gpua1 无引导轨迹。match_blocks.py 以连续片段长度和间隔分解枚举，check_blocks/ 另用动态规划复核。8D28 的唯一额外臂标为 relaxed，仅作描述。全图诱饵满足每节点总度、类别与间距箱联合分布，无真边交集。未固定逐节点分类度或每对碱基组合。特别是 7EOI 唯一一条 NC 不能在固定逐点 NC 度下改变，不能把全图变化解释为独立 NC 效应。所有 2D 边均参与能量，没有特定模板时用通用边缘极性或近距项。具体损失、近似、CPU 不变性与梯度核验见 energy/。

run_blocks.py 从已封存 W0 的源码中固定选用捕获、原子映射、特征摘要与 Gate 0 逻辑。重建输入/特征并核对 W0 的 SHA 和张量。读入同靶、同种子完整 tape.npz，逐张量比较重新生成的带并在每臂结束后再验。10 个循环、200 步、FP32、Math SDPA、TF32 禁用、B=1、模板/MSA/ESM 禁用。不启动原生引导。先验 7EOI 20270101 的全 200 步零力 VJP 和实际 66 步窗口的零力 VJP，任一输入或终点不等就中止。逐臂保存 trace.json、steps.json 和原生 raw_conf.json。步骤 94 至 159 覆盖相同 66 步，去噪预测的负能量梯度按每样本原子 RMS 归一，归一后经去噪网络 VJP。去噪输入端的请求原子 RMS 为 0.10 × t × envelope(t)，冻结 loop_c 有分母下限与逐原子上限。记录实际值，固定请求不保证实际逐步剂量相等。保留 W0 开始至首次施力前 95 个输入的一致性证据。未对每靶调参或按参考选种子。

lock_diag.py 在评测前验证全部摘要、时间带、预算、图和臂，冻结各臂原生排序。ranks.tsv 的 w0_rank 对应原生同带种子，rank 为该臂自身的原生首选，排序分为原生 ranking_score，降序、同分小种子优先。主诊断先在每靶三种子配对，再等权平均家族。额外列出固定 W0 排名和独立臂首选。独立首选允许跨种子变化，不能充当同带因果比较。

## 复核与索引

从实验目录只读验证。需要 B 的 §46 封存目录及其原始依赖。代码只应在同深度的新空副本重新生成产物。

```bash
set -euo pipefail
sha256sum --quiet -c SHA256SUMS
for c in plan upstream polish native d4 analysis blocks ranks oracle
do
  sha256sum --quiet -c "$c.sha256"
done
for d in labels check_blocks energy probe_audit gpua2 gpua2/gate0
do
  (cd "$d" && sha256sum --quiet -c SHA256SUMS)
done
bash cpu.sh lock_diag.py
bash cpu.sh repeat_blind.py native
bash cpu.sh repeat_blind.py oracle
```

- poses/<底座>/<靶>/<种子>/<臂>/ 下存三个 NPZ 坐标终态和 polish.json。三种终态均保持 W0 的字段、精度、单位和原子顺序。NoForce 的原始置信度、元数据和随机带保持在各自 W0 原目录 results/<靶>/<种子>/L0/，诊断臂的 tape 直接取同组 v2 W0 的原件。诊断臂的元数据与原始置信度在各自目录。
- eval/ 是 CPU 侧封存评测。按实际坐标字节和方法摘要复用重复姿态，保留完整分母。eval/all/poses.tsv 含逐终态指标与诊断明细位置。checks_all/decision_audit.tsv 逐行复核安全门、回退、位移与哈希，d4.tsv、top1_changes.tsv、drop_family.tsv 汇总 D4，oracle.tsv、paired.tsv、per_family.tsv、effects.tsv、sensitivity.tsv 记录诊断对比。RNA_alerts.tsv 仅在出现预定义的 RNA 恶化时生成。
- native_guard.log 和 native_guard2.log 记录 CPU 预检时审计钩子拒读本方法自有 PLAN.md、cpu.sh 的失败，已仅补这两个白名单路径。对应的初始程序以 initial_guard*.py.orig 留存，历史初始摘要只用于溯源。第一次正式优化前另行锁定 polish.sha256。诊断早停程序 run_diag.py 及未用初始摘要 diag.sha256 只供审计。正式执行文件是 run_blocks.py 与 blocks.sha256。
- 空目录重建时先按上述输入摘要锁定源码和输入，执行 bash cpu.sh polish_batch.py native。按 eval/README.md 复算 native。GPU 仅由频道内 work/a02_preflight/gpu0.sh 启动，执行前必须再次在本机运行 hostname && nvidia-smi，确认无 Stage 1 DDP、GPU 0 <500 MiB、无计算进程。守卫接收新实验 run_blocks.py 的绝对路径和 gpua2 作为参数。finish_cpu.sh gpua2 读取同名日志，增量精修，最终锁定排序后才进行统一参考评测。勿在已封存目录重跑生成命令。

## 完整归档

验证现成产物也可使用 bash cpu.sh validate.py，复查本轮与 W0 三个上游归档。seal.sh 仅用于新目录首次封存，保留 eval/cache 的完整逐姿态评分以及各阶段日志，跳过 runtime、tmp、Python 字节码与离散标签和能量单测的临时缓存。dose.py 从 66 步明细分解实到量与请求量的差距。motion.py 仅比较同种子预测端位移，固定原子名，不重新拟合配体。报告中的 0.0 Å 指零力等价门，与预测误差分开。
