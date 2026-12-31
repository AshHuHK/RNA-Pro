# C-W1-3 置信头实验与标定

当前交付包括原生宿主干跑、条件式父模型加载、断点恢复和四臂离线评分。签名时仅有 CPU 证据。双 H800 吞吐、峰值和 250 步 ETA 需由排卡后的真实回执确认。新头无部署授权。训练时冻结参考头并复制独立边车。回退时直接使用父模型原头。

## 运行入口

在 Node C 拿到排卡后，从 nodeC_wave1 执行。每次输出必须用新名称。所有入口使用 ops/env.sh 指定的 Python，关闭字节码与 TF32，检查未开启优化。

```bash
. ops/env.sh
cd "$CF"
sha256sum --strict --quiet -c SHA256SUMS
CUDA_VISIBLE_DEVICES=0,1 bash launch.sh dry dry01 3
```

dry 接受 3、4 或 5 步。首三步为 8、8、10 槽。每次写入同名目录、旁置 .log 和 .check.json。先核对 dry01/head_0002.json 的 sha256 与第 2 步日志及实物，恢复到新目录。原跑已生成完整报告时，脚本自动比较各步权重、梯度、预测摘要、逐例损失、最终优化器和 EMA。原跑被中断时可从已校验的第 2 步回执继续，无法声称与完整原跑逐位相同。

```bash
D2=$(sha256sum dry01/head_0002.pt | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES=0,1 bash launch.sh resume restore01 3 dry01 "$D2"
```

单卡计时使用签名面板内 7q4l，235 个 token、8,268 行 MSA，独立工程种子 20261231。bank 写完后核验 bank.json 摘要。rescore 使用已验干跑末步的独立边车，复用冻结的输入、主干和坐标。

```bash
CUDA_VISIBLE_DEVICES=0 bash launch.sh bench bench01
B1=$(sha256sum bench01/bank.json | cut -d' ' -f1)
D3=$(sha256sum dry01/head_0003.pt | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES=0 bash launch.sh rescore arms01 bench01 "$B1" dry01 "$D3" 3
```

每次运行结束保留完整目录及旁置日志、检查回执。回传目录名、SHA256SUMS 的 SHA、.log 与 .check.json 的 SHA。训练另回传 run_config.json、各步 step 文件、两份 head 回执与权重、report.json、必要时 restore.json。计时与四臂另回传 bank.json、comparison.json、per_target.json、两个 timing.json 的 SHA。不要重建候选来代替离线评分。保留失败现场，用新目录重试。

## 如何看报告

- report.json 分列优化器登记数、逐步有梯度的张量与元素数、发生变化的张量覆盖元素数和最终逐元素实变数。12,901,966 个参数全部进入 AdamW。原生头 lower_bins 和 upper_bins 各 39 个元素用于分箱，实测无梯度。预期反传触达 246 个张量、12,901,888 个元素。两秩均未触达的参数保持 grad=None，避免误施加权重衰减。CPU 手段无法替代 H800 上的实变数检查。
- 每步使用两秩各四主，辅步各另加一辅，每个候选四分之一例权。同步采用 FP32 总和除二，然后全头裁剪到 1。拒绝全局监督全空。梯度范数为裁剪前值，grad_norm_after 为裁剪后值。step 日志含分项、分母、单例权重、原生噪声日程、实际扩散调用计数、模板摘要和 CUDA 计时。
- timing.estimate_hours 按首步一次、热纯主 155 次、热辅步 94 次外推，不覆盖初始化、侧车写入和离线评估。三步时两类热态各一个观测，须附带样本量和原始步时。恢复跑包含重复启动成本，应以原始连续跑估算。峰值以各秩实测 allocated 与 reserved 字节记。CUDA 事件跨度包含流空闲，另看墙时。
- 四臂按 F、C、FP、CP 在相同坐标排序。S4/200 取 S5/200 前四抽，S4/20 另作同噪声前缀配对。每个目标实际 9 条轨迹、1,080 候选去噪步。先验证原生头复算与原始标量和预测数组摘要完全相同，再评新头。GT 独立保存，仅在四臂排名确定后进入质量及校准函数。输入拓扑来自已签白名单，未执行结构修复。
- 比较结果含 C−F、CP−FP、FP−F、CP−C 及交互项，置信预测、校准、首选切换、Oracle、Regret、并列、几何与覆盖。四标量和 P1b 冻结采用 W5/W8 原函数，纯 RNA 界面显式缺失。50,000 次成对组件重采样，先聚合目标内种子。六项保护指标及五个比较作预算内 Bonferroni 区间校正。单目标计时无区间推断价值。换排序与教师筛样独立判为未定。

## 数据与边界

- 执行时验证 freeze02_3500、生产 OOF 6,107、s-only 744 增量与主库、RNA MSA 357、原生宿主、已批准方案和相关实现。训练池保留 8,516 主和 1,873 辅。按确定性哈希在三个域各预留 8 个完整、24 至 512 token、单成员独立折组件。面板共 24 个，父模型和既往调参未证明全流程独立，仅供机制检查。无长于 512 的整例评估证据。
- 训练序列在对应池内无放回。700、1060、240 个主槽和 188 个辅槽，共 2,188 个不同 PDB。94 个辅步由相邻 floor(94t/250) 差决定。每秩辅权 25/188，主权均分余量。C1 的全局 250 步均值辅权 5%。使用已验证的安全裁剪和原始槽种子，另设 rollout 种子。
- cpu_pkls.json 对全数训练、机制面板和额外 32 个非训练辅槽核验内容 SHA、公开日期、PKL 日期、token 数和解析掩码下坐标有限性。dual_dates_full.json 单列全部双日期及证据。签名首次公开日保持不变。蛋白模板上界取两者中较早日减 60 天。未知日期、自身或超期模板直接拒绝。RNA A35 采用已冻结的签名公开日期、供体修订日期与 Q−60 天候选顺序。未读未来集、禁用名单或 Full 训练外先验。
- C10 主干与扩散全程 eval 和 no_grad。FP32 关闭 TF32，训练侧扰动及特征 dropout 全关，保留真实缺失。4 抽由两组各 2 抽经过 20 步原生噪声日程获得，逐抽对独立头反传。采用原生 PAE、PDE、pLDDT 与 0.10 倍 resolved，无排名损失。每项登记可用分母，PAE/PDE 零分母使用接图零值，缺少全部解析监督时中止。
- 预热 20 步至 2e-5，余弦至 2e-6，AdamW β 为 .9 和 .999，ε 为 1e-8，衰减为 1e-4。EMA 固定 .985。按槽位重新播种主干、扩散各组、随机旋转和各抽头。恢复时校验源代码、调度、生成器、优化器历史和参数顺序，仅恢复完整全局步。

## 经另行决策后使用正式父模型

以下是条件入口，当前无正式父模型加载或过门证据。PARENT 为 ckpt_step_3500/ema_eval.pt，PARENT_SHA 为外部核定 SHA。正式训练在第 25 步起每 25 步写重启快照，第 125 步仅归档，第 250 步为唯一可重评终点。续跑须指定新目录并追加 --resume 路径及 --resume-sha 实物摘要。

```bash
. ops/env.sh
cd "$CF"
sha256sum --strict --quiet -c SHA256SUMS
parent_opts=(--parent-ema "$PARENT" --parent-sha "$PARENT_SHA")
CUDA_VISIBLE_DEVICES=0,1 "$PY" -B -u -m torch.distributed.run --standalone --nproc_per_node=2 --max-restarts=0 \
  train_stage15c_confidence_c1.py --mode ema-study --steps 250 --workers 2 --out fit01 "${parent_opts[@]}"
CUDA_VISIBLE_DEVICES='' "$PY" -B verify_run.py fit01
CUDA_VISIBLE_DEVICES=0 "$PY" -B -u eval_stage15c_4arms.py bank --out panel01 "${parent_opts[@]}"
CUDA_VISIBLE_DEVICES=0 "$PY" -B -u eval_stage15c_4arms.py rescore --out scores01 --bank panel01 --bank-sha "$BANK_SHA" \
  --sidecar fit01/head_0250.pt --sidecar-sha "$HEAD_SHA" "${parent_opts[@]}"
```

只有经独立验收的 1.5A-640 父模型可改用 checkpoint_0500/ema_eval.pt，并在所有入口给 parent_opts 加 --main-window 640 --accepted-640。辅槽总为 512。带桥时须另加 --bridge-ema 路径、--bridge-sha 摘要、--accepted-bridge。只认相同父、相同窗、固定 true_geom、500 数据步的已签结果。禁止以旧 512 桥替代在 640 父上重做的交互试验。桥读取器从已钉住的本机 A35 源代码抽取，仅扩大可验证主窗的 token 数上界至 640，强制确定性前四、三点非共线、关闭互一致性。

## 签名与复核

根目录 SHA256SUMS 只覆盖交付时的 CPU 证据及实现，后续每个新目录单独签名。cpu_v1 保留首版原生同头 CPU 重放证据和对应源码，cpu_v2 记录双日期改动后的中间复核。根目录为现行实现。请勿在已封签目录中重跑会写入同名 CPU 文件的测试。可使用如下只读校验。

```bash
sha256sum --strict --quiet -c SHA256SUMS
CUDA_VISIBLE_DEVICES='' "$PY" -B verify_eval.py cpu_bank
CUDA_VISIBLE_DEVICES='' "$PY" -B verify_run.py dry01
CUDA_VISIBLE_DEVICES='' "$PY" -B verify_run.py restore01 --against dry01
```
