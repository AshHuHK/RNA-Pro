# §54 A2  Hpolish V3.1 数值核

本目录仅用人工创建的坐标和小图测试。核不读文件，不接收样本名、参考、轨迹、得分或名次，不根据目标分支。上游 W1 V3.0 代码的指纹见 `upstream.sha256`。正式使用仅需原样复制 `hpolish_v3_1.py`。执行环境见 `cpu.sh`，要求 CPU、FP32、单线程、确定性运算，关闭 CUDA 和 TF32。

## 接口

```python
g = Geometry(coords, seq, token, names, elements, bond_table, ideal, ligand,
             chain_lengths=lengths, n_protein=np_heavy, n_ions=ni)
fixed_budget, with_rollback, info = polish(g, chemical)
```

- `coords` 是以 Å 为单位的有限 float32 数组，形状为 N×3。仅重原子，依次为 RNA、各配体拷贝、蛋白、离子。蛋白和离子的行数须显式传入，缺省均为零。这两块坐标逐位冻结。
- `seq` 按链拼接，仅用 ACGU。RNA 的整数 token 跨链连续从 0 起，非 RNA 均 ≥ RNA 核苷酸数。每个 RNA token 内原子名唯一。以 `chain_lengths` 给出各链核苷酸数，缺省单链。O3′–P 仅在链内相邻残基间建立。键表和四个糖中心有向体积的理想符号表沿用 V3.0。
- `ligand` 可为单个去氢 RDKit Mol、多拷贝 Mol 列表、None、空列表或单个空 Mol。每个拷贝按传入 Mol 顺序提供原子。无配体时 `chemical=None`，PB 与立体标志记为未适用。有配体时必须提供 `chemical(xyz)`，输入同顺序全坐标副本，输出至少含全部配体的布尔值 `pb_pass`、`stereo_ok`。如提供 `pb_complete`，也必须为真才能通过。回调须只使用预测侧信息。
- `info` 含 `skipped`、`rollback`、`why`、`stages`、`raw`、`fixed_budget`。原始检查通过则原样跳过。未通过才优化，预算后若出现保护条件失败则第二个输出逐位退回原始坐标。跳过时不单独启动软排斥。

## 适用范围

1. 支持无配体输入。零拷贝时无配体变量、内距、化学判据及除以原子数的操作。每个非空配体拷贝独立刚性平移，最大 0.22 Å，检查拷贝内所有原子对的距离变化及拷贝间碰撞。RNA 单原子位移上限 1.48 Å。保留糖 C1′ 到 C4′ 的有向体积保护和共价键检查。纳入蛋白与 RNA、配体、离子间的接触。固定蛋白内部几何不参与本核的合格判定。
2. RNA 跨残基非键重原子对及 RNA–配体对使用单位权重软排斥。每对附加势为 `max(2.55-d,0)^2 - max(2.00-d,0)^2`，2.55 Å 及以上归零，2 Å 以下斜率封顶，绝对值 1.10。保留 V3.0 硬项权重 24、256、4096 和对应的 L-BFGS 迭代上限 48、72、96。邻居候选按运动上限覆盖阈值，报告中的局部最小距离只反映候选集合，空集记为 null。

## 可复核性

在本目录运行以下命令。合成测试用小图和模拟化学回调验证分支、梯度、坐标以及报告，未运行真实 PB、Probe 或任何真实预测评测。结果仅说明数值行为。

```sh
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c upstream.sha256
cmp first_extended.log synthetic.log
mkdir -p runtime
set -o pipefail
bash cpu.sh synthetic.py 2>&1 | cmp - synthetic.log
```

两轮记录一致。每轮有 14 次带返回值的合成测试调用，另查缺失回调拒绝、四个糖中心符号和软项梯度。无配体优化的重复调用逐字节对照了两套坐标并比较了完整报告。所有测试均检查冻结部分的位级一致性。测试中发生的预期回滚及具体原因保留在日志中。
