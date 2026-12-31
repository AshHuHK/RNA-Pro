# Wave 1B 轨迹读出

从工作区根目录运行。脚本只需 Python 与 NumPy，进程内禁用 CUDA，临时文件仅在本目录。每次读取已有清单并重新生成两个 TSV。首次命令只做合成与历史 7SXP 控制验证，不写读出表。第二条可在运行中反复执行。第三条用于最终快照，计数或验证失败会报错。

```bash
p=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
t=team_rfm_protenix_g4_tfg_20261231/exp/w1b_g4_v2/trace
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HOME="$PWD/$t" TMPDIR="$PWD/$t"
"$p" -B "$t/trace.py" --self-test
"$p" -B "$t/trace.py"
"$p" -B "$t/trace.py" --strict
```

## 范围与字段

- `runs.tsv` 一条已完成任务一行。先逐项核对现有清单、源清单摘要和同靶同种子同实体尺寸的 Tape 哈希。未完清单跳过，摘要错误中止。`--strict` 需要 92 条任务、44 条非零引导、12 条指定离子无力基线、2904 个引导步。仅引导任务和 7SXP、7Q48 的 K2/LI2 NoForceV2 计算终点几何。其余任务仅入清单，标记 readout=False。
- `steps.tsv` 一条引导步一行，按 name、seed、entity、arm、eff_amp 和 i 关联。每臂核验 66 步连续、噪声递减、日志与实际权重同步、早晚阶段正确。零基索引 94–136 为早期，137–159 为晚期。切换阈值 t≤12。真实离散日程的最后一次引导 t 约 2.002 Å，后续 40 步低于 1.2 Å，无额外引导。
- `*_first/min/last` 仅来自各项实际启用的日志，取去噪预测坐标的施力前值，最小值并列取最早步。未记录的模态留空。各项最低点可以出现在不同步骤。`*_raw/polished` 单独按原始 Q 和终点坐标离线算得，不能从这些读出推断未记录的中间轨迹。AntiTrap 与 NoForce 均要求原任务无环标签。原始 Q 专用于离线读出。ExplicitCoord 的层内排序不提供环方向。
- `actual_over_t` 为实际更新 RMS 除以 t，`actual_over_request` 为实际除以请求。请求等于 eff_amp × 平滑包络 × t。分母下限触发条件为 VJP RMS < 0.01。由此复算封顶前 RMS，实际值低于它超过相对 5e-6 加绝对 1e-8 Å 时标记 `cap_inferred`。同时检查逐步 RMS 和全程最大分量的必要上限。现有日志没有逐原子更新，无法独立验证每个原子的 2.8t 上限或统计触顶原子数。
- 几何用 NumPy FP32，包络按宿主标量公式复算。损失为均值 ½ dist²，单位 Å²。hog 使用 N1–O6 与 N2–N7、窗 [2.5,3.3] Å。pair 使用同边 C1′、窗 [8.8,11.8] Å。coord 取相邻层各四个 O6 与所选离子的 [2.5,3.2] Å 窗，枚举不复用离子的匹配，最小损失并列取字典序首个。离子编号从 0 开始，`o6_in` 按层间接触计，三层中间四个 O6 各对两个离子计数。`active_pairs` 为 AntiTrap 固定对当前 C1′ 距离小于 14 Å 的数量。以上窗只对应引导目标，正式安全和有效环判据由独立评测器计算。
