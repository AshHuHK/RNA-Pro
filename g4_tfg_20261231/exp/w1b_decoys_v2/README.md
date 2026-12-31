# Wave 1B 配对复现与诱饵

仅使用授权的 GPU 1。gpu1.sh 在每次 Python 进程前先执行 hostname 和 nvidia-smi，复核节点、训练进程、设备占用及计算进程，再显式绑定 1。在共享主机上禁止自行改动卡号或在已有训练的节点启动。硬件门失败时退出该次启动，保留原始记录。正式实验使用 §11 冻结程序，import 前检查哈希并先加载 §3 GPU 1 宿主。除设备号外基座、主扩散步、拓扑、力、日程、数据和抛光与 A 使用同一版本。每个进程独立重过两条零力门，之后读取单个分子的 Oracle 拓扑，不加载参考坐标。

- run1/gate/ 是 200 和 66 次零力校验，sentinel/ 为 7Q48 首种子无离子 HogOnly 0.12 非零跨卡复现。decoys/ 为 5 靶双预算纯 RNA 20 条和 2 靶 3 种子 K2 CoordHog 同配方 12 条。K2 全量 Tape 按同种子生成，并和 A 的对应归档逐位核验。
- 按 §11 补做 7SXP 首种子 TwoStage 0.12 的匹配对照。posthoc1/gate/ 和 two_stage/ 另存真图跨卡对照及两种诱饵。该结果只诊断已发现的成功例，不能扩大原分母。2 次非零复现不作为独立样本。
- 每次进程使用全新运行名，正式归档不可续写。重放脚本需放在 exp 下新建的同级目录。各目录均用独立清单核验。执行时先确认该节点及 GPU 1 仍获授权，检查训练状态。下一条 GPU 命令仅可在前一条完全结束、显存和训练进程再次核实后运行。

```bash
set -eo pipefail
d=team_rfm_protenix_g4_tfg_20261231
src=$d/exp/w1b_decoys_v2
dst=$d/exp/w1b_decoys_v2_replay
mkdir "$dst"
cp "$src"/{gpu1.sh,run_gpu1.py,extra_pair.py,locked.sha256,extra_inputs.sha256} "$dst/"
(cd "$dst" && sha256sum -c locked.sha256 extra_inputs.sha256)
hostname && nvidia-smi
bash "$dst/gpu1.sh" run_gpu1.py run1 2>&1 | tee "$dst/run1.log"
hostname && nvidia-smi
bash "$dst/gpu1.sh" extra_pair.py posthoc1 2>&1 | tee "$dst/posthoc1.log"
```
