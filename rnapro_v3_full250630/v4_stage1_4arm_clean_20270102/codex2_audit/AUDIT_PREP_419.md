# §419 四臂单卡验收与回执说明

本轮执行范围为 CPU 128–223。四臂的编号顺序固定为 1 NATIVE、2 BALANCED、3 FRONTIER_TOPO、4 SIGMA_MULTISCALE。§415 两臂模板仅供历史复查。当前版本默认 `--world_size 1`，每进程一张物理卡，模型内部有两个逻辑秩。审计器本身始终关闭 CUDA。

## 结果与边界

- **CPU_PREP419.json** 记录预审，普通与优化模式均执行完整 RAW 初始化。§361 于本轮中途交付，另以 Codex #1 §361 给出的 SHA-256 `2c287d122cf248af07e91c5ba9b9ce4a22e505e81ed9e7a4f9a0c10758bb6979` 锁定主清单。**CPU361.json** 记录正式 CPU_PASS。44 项均通过验签，9 组配对报告逐字节一致，16 份实现 Python 源文件通过清点。独立普通与优化模式结果共同摘要为 `ebee6f8bdcc0fea6929131a33d6056365929803900c4798b7af86c98e902023c`。完整预审与正式结果的源码哈希相同，除包绑定与清单字段结构外所有检查一致。GPU 证据 PENDING，launch_authorized=false。
- 以 §357 原清单 `BUNDLE357.sha256`（22cd8290c9b350cfdb1509eeec7829daa0c9eb15ef888e4b0dfbdf9be75e1d47）逐字节核验五件数据的完整集合，执行前后各核一次。文件名及摘要规范化后 SHA-256 为 `8166e8d8f657bb2bb2d2b52c681700944f19189b6bf2c0537b71612de3463ffa`。报告与代码另有 13 个不可改项，含 27 条预取证据及旧两臂真实 CPU 小样本前后向。复算 2500 步调度、20000 主槽、1874 辅槽与 21874 条裁剪回执。两种模式各实体重放相同 34 个装配体，19 个原阳性零丢失。未重做全量实体裁剪。
- `audit_virtual.py` 调用实际 Run 状态机，以独立梯度和为参考，对照两份 FP32 缓冲、不同 RNG 流、左右单缺补零与同缺 None。四臂分别使用小型 CPU 主干、8256 参数头和本臂实际损失，分别从第 2 步保存并重放第 3 步。逐位核对状态、优化器、EMA、头、双游标及 RNG。四个第 3 步摘要互异。另测错误哈希、臂号与游标拒收。完整主干的 GPU 恢复仍须实测。
- `audit_four.py` 用独立 FP64 稠密公式核验 10 组几何场景。A1/A2 与原 `ref357.py` 共 20 组损失和坐标梯度逐位相同。A3 的 1 对 192 星形图 m=3.97927461，单对为 2。七组 CE 域含缺域、掩码及其他类，16R/624P 的最大倍率为 16.56148112。A4 仅用唯一物理 C1'，检验跨链或同链原始序号差至少 12、真值距离严格小于 60 Å、噪声门控与空图回退。五个实槽含 18709，原裁剪记录中的 37 个 RNA 标记对应 6 个有效 C1'。另测重复名、缺失和压缩索引。
- 两新臂总目标最大绝对差 4.034e−6、梯度差 2.653e−6。总目标容差为 atol 6e−6、rtol 2e−5，梯度为 atol 2e−6、rtol 2e−4。重分块梯度差 ≤2.33e−10，混合及纯 RNA 的方向有限差分误差 ≤7.17e−6（限 5e−5），平移 200 Å 低噪声用例的总力残差 ≤1.16e−7（限 1e−6）。
- 四臂模板拒收 31 个错误包。`audit_trial.py` 用临时合成日志、实际微型状态读写及模拟硬件字段联调四臂目录读取，普通及优化模式均拒收 8 次计时权重或重放头部污染。`gate417.py` 自测覆盖 10 个决策分支及 6 个反例。以上均无 GPU 实测含义，未授予启动权限。

## 复核方法

先把本目录 SHA256SUMS 的摘要与通道 §419 外部记录比对。下列命令在 Codex #2 CPU 配额内执行。`--out` 须使用尚不存在的文件。常规与优化子进程会分别执行，输出只允许优化标记不同。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/stage1_v4_clean_20270102/codex2_audit
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
W=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_418
PKG=2c287d122cf248af07e91c5ba9b9ce4a22e505e81ed9e7a4f9a0c10758bb6979
taskset -c 128-223 sha256sum -c --quiet --strict SHA256SUMS
taskset -c 128-223 "$PY" -B audit_v4_s1.py --world_size 1 --package-sha256 "$PKG" --physical 32 --out "$W/recheck_361_$PKG.json"
taskset -c 128-223 "$PY" -B audit_trial.py
taskset -c 128-223 "$PY" -O -B audit_trial.py
```

`--prepare` 仅给出 PREP_ONLY，`--fast` 只允许用于预审。正式复核必须从交付通道独立取得主清单摘要。后续若换包须用新授权摘要重新验收。

## 实测回执的验收顺序

1. 四臂分别收集 smoke、replay、stress 三份运行目录。配置假设为前两臂同机、后两臂在另一机，各机 GPU 0/1，CPU 区间互斥。每臂都要独立提供三步与从第 2 步恢复到 3 的状态、真实日志和检查点。压测两秩各跑 4562、2，要求 640 token、16384 行、C4、双梯度和双矩驻留，按每张卡的 reserved 字节检查 ≤65 GiB。时间与峰值从逐位恢复对照中排除，另行检查。
2. 统一挂载在主包 `runtime/$PKG/single/` 后，运行下面的只读核验。`--smoke-only` 成功也仅为 SMOKE_PASS_TIMING_PENDING。实际目录为主要依据。独立封签的归一化摘要可按 `SMOKE4_TEMPLATE.json` 填报，通过主程序的 `--smoke "$PACKET" --smoke-sha256 "$PIN"` 附验，空模板不能通过。
3. 只有 Hub 单独批准计时运行后才读取四份 `train_to_0500/steps.jsonl`。沿用前三步为预热，逐臂核对与冒烟一致，从 4 到 23 步配对核验输入、选槽、步序、权重及显存。用十进制累计时间，逐臂要求 10 × 本臂总秒数 < 11 × NATIVE 总秒数。等于 10% 即拒收。耗时达标为 SMOKE_TIMING_PASS，仍须 Hub 放行。若只提供三步日志，耗时门保持待定。

```bash
R="$PWD/../runtime/$PKG/single"
cmd=(--package-sha256 "$PKG" --world_size 1 --runs "$R/NATIVE" "$R/BALANCED" "$R/FRONTIER_TOPO" "$R/SIGMA_MULTISCALE")
taskset -c 128-223 "$PY" -B audit_runs.py "${cmd[@]}" --smoke-only
taskset -c 128-223 "$PY" -B audit_runs.py "${cmd[@]}"
taskset -c 128-223 "$PY" -O -B audit_runs.py "${cmd[@]}"
```

## 开发集决策

`gate417.py` 读取外部签过的面板、名单和上一轮存活臂。500 步起始名单用 1234，保留全部未触发淘汰的臂。1000 步最多留两臂。2500 步仅作提名。后两轮的 EXPECTED 取上一次封签名单，禁止静默撤臂。无实测面板时运行无参自测，不能作为决策记录。

```bash
taskset -c 128-223 "$PY" -B gate417.py "$PANEL" --expected "$EXPECTED" --packet-sha256 "$PANEL_SHA" --roster-sha256 "$ROSTER_SHA"
```

