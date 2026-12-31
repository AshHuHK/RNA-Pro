# Wave 1 双诱饵与跨卡复核

本目录属于 codex_b。实际入口是 run_gpu1.py，GPU 1 专用宿主来自 audits/b03_panel_audit/host05.py。§8 的冻结程序由 ../w1_pilot/src/SHA256SUMS 锁定。locked.sha256 锁定执行入口、宿主、调度器、原生输入、图和程序。inputs.sha256 及其中的 run_b.py 为启动前留存的第一稿，未用于执行。第一稿误将性能计时列也作为等值条件。实际入口只在比较引导日志时剔除 force_s，保留全部物理量。原始与尾支 npz 文件、置信头 JSON 和尾支日志均比较文件字节。全部产物归档后请只读。

启动前必须在同一节点检查 hostname 与 nvidia-smi，GPU 1 小于 500 MiB，无占卡进程且无 Stage 1 DDP。gpu1.sh 在显式绑定设备前复查这些条件。保留 FP32、固定随机数、版本及张量校验。执行顺序为两种零力门、7Q48 首种子有向 Arm2 的 0.14 非零复现、五靶各四个诱饵。每靶校验 4092 个状态张量。按名称和种子读取原生轨迹，沿用 Phase 0 固定字节，逐分量与独立生成的 Tape 核对。每个新进程会重跑门控。已有轨迹通过其独立校验表验证后可跳过，禁止覆盖历史表。

重放到新目录的命令如下，要求新位置是 exp 下未使用的同级目录。须在 GPU 1 授权节点且符合本频道资源纪律时执行。

```bash
set -eo pipefail
d=team_rfm_protenix_g4_tfg_20261231
src=$d/exp/w1_pilot_decoys
dst=$d/exp/w1_pilot_decoys_replay
mkdir "$dst"
cp "$src"/{run_gpu1.py,run_b.py,inputs.sha256,locked.sha256,gpu1.sh} "$dst/"
(cd "$dst" && sha256sum --check locked.sha256)
hostname && nvidia-smi
bash "$dst/gpu1.sh" run_gpu1.py run1 2>&1 | tee "$dst/run1.log"
```

sentinel 的单条复现不重复计入任何实验分母。Jrev 使用反向环图，Jswap 使用预锁相邻层局部交换图，保留相同普通茎。两类诱饵与有向真图均属 Oracle 机制试验。评分进程、参考坐标、原子掩码和 Reduce/Probe 均与推理隔离。
