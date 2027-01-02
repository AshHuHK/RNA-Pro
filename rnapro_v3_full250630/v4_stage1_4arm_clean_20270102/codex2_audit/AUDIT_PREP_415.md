# §415　V4 Stage 1 独立验收准备

**PREP_ONLY**　2027-01-02 UTC。CPU 128–223，CUDA 隐藏。准备套件通过普通与优化模式联跑，尚待 §357 主包清单、双机实测和独立评测数据。无 GPU 作业、生产训练、上线或发布授权。

## 联调实测

`CPU_PREP415.json` 记录本次主实现快照、原始数据摘要、各项误差与负控。入口参数为 `--prepare --fast --physical 32`。两个子进程规范化结果摘要均为 `8bf6b1e3ae921f96d347fd73c9c1d9bb41cab6d64538dd38137677804482bf40`。联调中源码变更触发过拒收，所列结果来自相同稳定快照的完整复跑。

1. 审核目录与主实现各 14 个 Python 源文件，均无 ast.Assert。核 Python 3.12.9、依赖版本及 113 个外部 Python 文件。RAW 摘要 `e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611`。运行时未初始化 CUDA，受监控的导入及打开操作无禁用分支命中。P2 数据加载器确实导入旧共享文件中的坐标工具，豁免仅限摘要为 `0e19d8cb6191069a50ac31f79626917e53088b58d40f6d66be11536d7af13b34` 的该工具来源。未加载旧 F/S/T 或 PreDiff 模型和特征。监控只覆盖本次 Python 路径。
2. 独立重算 20,000 主槽、8,516 个 PDB，分配摘要 `362695d84ef974973c8cfb58f60fae9cf4916b7d3d6fe0386d1e091b8482add3`。五个 500 步窗口各 RNA/RNP/MIXED 为 1520/2080/400，同步无重复。937 个双秩带辅槽的步骤，合计 1,874 辅槽，分数运算核权重恰为 1/20。按种子重算 drop=.25，实际停用 4,992 个主槽。
3. 全带 21,874 条回执逐一核索引、选择摘要、UID 标志、参考链及端点。RNP 10,400、MIXED 1,925 个原有正接触槽全部仍为正，历史 395 条身份相符。四次显式回退中两次未保全参考链，槽 17232/17308 各留 1,852/2,673 个接触端点。34 个唯一装配由源坐标复算并重放，含所有回退、最大装配和 19 个正接触样本，丢失 0。其余槽依据全带回执，未全部从源坐标重建。
4. 六种 Query 插入、重排、开关路径，64 个随机种子核同行与无放回抽样。核停用列 profile、deletion_mean 和蛋白列不变，另测模板日期与 Q−60。真实同视图槽 4730/9937 分别有 0/8 行非 Query，四轮抽样首行正确。日期负控与抽样不覆盖所有实际模板。
5. 两臂共 14 个密算对照，含严格 8/15/30 Å、259 原子分块、空域和纯域，另拒绝错权、无效 σ 及 SVD 故障。MSE/SL 最大标量差 4.06e−7/9.50e−8，最大梯度差 2.49e−7/1.86e−9。四组方向有限差分最大绝对差 6.49e−6。+200 Å、σ=.5 时 4×MSE 逐样本与整体平移梯度最大范数 A 9.69e−8、D 7.08e−8，均低于 1e−6。刚体 SL 的距离残差位于绝对值折点附近，直接 FP64 与 FP32 的符号差导致梯度最大差 A 8.40e−6、D 2.04e−5。仅该例的 SL 反向另用同精度密算对照，误差 ≤2.91e−11，保留 FP64 前向及原始差异。
6. MSA、Pairformer、去 Fourier 的 diffusion、距离头分别可训 3,001,024、147,400,704、203,257,073、8,256 参数。RAW 距离头真实 CE 反传，头梯度范数 0.0545664，输入梯度 0.000439964，更新、EMA、恢复和冻结摘要通过。另用边界替身测真实 micro 调度和损失连通。两秩 CPU Gloo 以微型模型调用实际 Run，核均值、独立裁剪、断点字节、随机状态、2→3 重放和连续超限第 10 步暂停。整网 GPU 性能仍待测。
7. 决策程序通过 8 条分支、2 个非法数组、11 个面板负例。合成样本双模式 CLI 输出逐字节一致，不能据此判定真实胜臂。冒烟模板拒绝 16 类不完整或漂移输入，日志字段另有 6 个负例。错误主包 SHA 两种模式均拒收且不生成成功文件。

## 复验

在本目录使用指定 CPU 环境。先用 §415 给出的审核清单摘要核对本目录，再用 Codex #1 §357 独立公布的包清单摘要作为 `PKG`。不要从待审包自取信任根。下列输出路径必须事先不存在。

```bash
set -euo pipefail
cd /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/stage1_v4_clean_20270102/codex2_audit
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
W=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_414
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s  SHA256SUMS\n' "$AUDIT" | sha256sum --check --strict -
sha256sum --check --strict --quiet SHA256SUMS
taskset -c 128-223 "$PY" -B audit_v4_s1.py --package-sha256 "$PKG" --physical 32 --out "$W/cpu_${PKG}.json"
```

父进程自动同时启动普通 `-B` 与 `-O -B` 两个隔离的 CPU 子进程，比较完整规范化 JSON，任一拒收或结果不同就不写成功回执。正式模式检查主包清单覆盖、启动器、成对 CPU 证据、依赖和入口，拒绝 `--fast`。默认分层抽取 32 槽，额外纳入全部显式回退及最大原子槽。`--physical full` 将独立源坐标复算与重放扩展到全部 21,874 槽，耗时和共享存储读取量更大。两档均核对全带记录。准备模式 `--prepare --fast` 仅用于联调，省略会被 RAW 完全覆盖的截断正态随机初始化，随后逐一核对载入后的每个键及张量。

## 双机回执与评测决策

```bash
taskset -c 128-223 "$PY" -B audit_runs.py --package-sha256 "$PKG" --runs "$A_ROOT" "$D_ROOT"
taskset -c 128-223 "$PY" -O -B audit_runs.py --package-sha256 "$PKG" --runs "$A_ROOT" "$D_ROOT"
taskset -c 128-223 "$PY" -B gate413.py "$PANEL" --roster-sha256 "$ROSTER_SHA" --packet-sha256 "$PANEL_SHA"
```

- 直接验签时按 NATIVE、BALANCED 顺序传入臂目录，每个下面应有 `smoke/`、`replay/` 和 `stress/`。只读取经授权的本地运行产物。核两机节点不同，其他硬件与环境票据一致，RAW 初态和冻结区与 CPU 证据相符，27 份预取记录与实际输入逐项吻合，首步公共前向一致。核 3 步两秩输入、损失、分项梯度、学习率、分组裁剪、EMA 和每卡 reserved ≤68 GiB。压力步须含最大原子槽和槽 2，均 640 token、实际深度 16,384、四次循环。对第 2、3 步和重放第 3 步核清单、旁签及嵌入元数据，以 CPU mmap 读取权重，独立重算参数、EMA、优化器和每秩 RNG，按带核下一步游标。原跑和重放逐位比对状态及详细记录，峰值只核上限。仅有日志不能证明隐藏的运行行为，冻结区依赖已签源码的逐步守卫。
- 另备 `SMOKE_TEMPLATE.json` 供独立采集两秩的归一化证据。空模板会被拒收。填入外部采集且已签的数据，用主入口正式命令增加 `--smoke "$PACKET" --smoke-sha256 "$PIN"`。它校验上报摘要的一致性，实际文件以 `audit_runs.py` 复算为准。若缺逐秩字段，保留待验，禁止用人工补造摘要代替。
- 面板结构见 `receipt_tests.gate_fixture()` 的合成演示。靶名册摘要为 `audit_common.key(sorted([[id,domain], ...]))`，从锁定的 Master-108 名册独立提供。包摘要是原 JSON 文件的 SHA-256。核 RAW、EMA、同前端、同种子带与评分器、FP32 C10/S5/200，按 ID 配对 108 个 RNA 和 56 个接口，Mean-5 用 seed 413 的 10,000 次百分位区间。500 只止损，1000 判单留，2500 判胜或按合格均值提名。列出跌幅 ≥0.10 的靶，同一 `winner` 另报 Top-1。须另审原始评测身份、赢家选择、蛋白、几何和留一敏感性，脚本无上线授权。

