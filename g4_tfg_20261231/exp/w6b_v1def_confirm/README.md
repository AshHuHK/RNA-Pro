# Wave 6B · v1-default 两颗新种子与 13 条非 G4 对照

按 §37 执行 A1 和 A2。主 TFG 研究的 v0.5.0 结果保持冻结。本目录是单序列、无拓扑、无引导的 v1-default 复核，使用冻结的 HpolishV2。A 只做工程检查。是否成环、通过完整路径、产生假阳性或损害原有折叠，交由 B 独立盲评。模型声明的 wwPDB 截断日为 2021-09-30，仅支持按发布日期分层。新种子衡量同一面板上的重复性，不增加独立靶点或家族数。

## 组合与交接

- `results/<id>/<seed>/<entity>_NoForceV2/` 含 raw、polished 两份坐标及其原生置信头输出。K2 与 LI2 另存离子 NPZ。置信头读出使用投影前的配对表征，保留离子，显式使用 FP32 辅助链 PAE 单位权重。离子缺少参考坐标系时，对应的链统计可为 null。完整的模型输入和随机带在各实体目录的上一级。
- `audits/b18_w2_w3_audit/w3_sequences.tsv` 中 13 条唯一非 G4 序列沿用 Wave 3 的种子 20261231，每条 RNA 和 K2 各一臂。9L6X_B、8K30_A、6XJQ_A 为 Post21，其他十条为 Pre21。这里只统计唯一序列。独立检查 Wave 3 的输入内容与随机带文件，按 26 条逐一匹配原清单。
- `audits/b03_panel_audit/runlist_Post21.tsv` 的 12 个 G4 靶点使用 20261240 和 20261241 两颗新种子，每个组合各运行 RNA、K2、LI2。发现种子不计入本轮。第三颗种子由 B 独立执行，未合并至本目录。每个靶与种子共享 RNA 噪声前缀、旋转、平移和时间表。K2 与 LI2 共用相同的完整随机带。验证脚本还检查两个新种子的随机抽样不同。
- B 的两个跨卡哨兵分别使用 `results/7Q48/20261240/K2_tape.npz` 与 `results/8K30_A/20261231/K2_tape.npz`。逐文件比对同级 K2_NoForceV2 下的 raw.npz、polished.npz、两份离子与两份置信文件。meta.json 含计时，单独比较确定性字段。所有 K2 带均可在 verify/tapes.tsv 中查到原文件摘要。

## 运行与核验

`src/` 从 §36 的独立 v1-default 源码复制并适配设备、待测序列、种子、清单完备性和 Gate 输入哈希。兼容文件名中的 v2 表示旧的引擎命名。单独新进程验证实际模块路径，深拷贝初始配置后仅合并 protenix_base_default_v1.0.0。严格加载 368,484,735 个参数，4,174 个状态张量逐位核对，逐组重验。七个子模块 c_z=128，c_m=64，模板模块两层，四处 hidden_scale_up 均关闭。无 MSA、无模板、无 ESM，仅保留一行占位。10 循环，200 步，B=1，全程 FP32、确定性算法、Math SDPA，禁用 TF32 和 AMP。

在 7Q48、20261240、K2 上分别做两种 Gate 0。gate_native 走原生全尺寸噪声。gate_shared 只在原生 torch.randn 边界注入 401 次共享抽样，旋转复用相同 NumPy 种子。每组分别执行全 200 次和窗口 66 次真实零力 VJP，窗口为 [1.2, 140]。逐步检查输入与最终全原子坐标。gate.json 记录每步 VJP 日志、200 个原生输入哈希和两组回放输入哈希，终点保存为 NPY。正式 K2 raw 拼回离子后再与 gate_shared 的原生结果比对。两个 Gate 的随机流各自独立核验。

实际启动前用 hostname、nvidia-smi 和进程表复核 GPU 0 空闲且无 Stage 1 DDP。守卫再次检查并仅绑定 GPU 0。原始启动命令从工作区根目录执行，复现时请另建同层级副本，原归档须保持只读。

```sh
d=team_rfm_protenix_g4_tfg_20261231
w6="$d/exp/w6b_v1def_confirm"
bash "$d/work/a02_preflight/gpu0.sh" "$PWD/$w6/src/run_v1.py" v1run1
```

以下只读命令在本目录运行。完整审计使用不带 --smoke 的入口，严格按 98 个组合及 196 个终态核对后独占写表。--smoke 仅对现有清单做复算，不写文件。

```sh
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c verify/dependencies.sha256
bash cpu/cpu.sh verify/audit.py v1run1 --smoke
bash cpu/cpu.sh verify/failures.py v1run1
```

`verify/safety_confidence.tsv` 保存终态指标，`verify/summary.tsv` 按种子和阴性分层汇总，`verify/by_entity.tsv` 再按实体拆分。七门使用未取整 FP32 预测重算。检查跨残基及离子非键距离低于 1.5 Å 和 2 Å、缺失或短于 1.3 Å 或长于 2 Å 的相邻 O3′–P、残基内 CCD 键长在 [1, 2] Å 外及 C1′ 手性非正。只排除跨残基共价 O3′–P。用 all_safety_ok 判断，末帧 bad_end 不覆盖碰撞。失败全部留在分母。Reduce 4.17 / Probe 2.18 在 RNA 上运行，以 PDB 三位小数加氢。汇总 clashscore 为逐终态每千原子严重碰撞数的算术平均。离子接触在未取整坐标上另审。

## 实测工程结果

两种 Gate 的全程和窗口零力 VJP 共四次，逐次 200/200 输入哈希匹配，终态最大差均为 0.0 Å。正式哨兵全原子 raw 与共享带原生结果逐位一致。37 组输入均按要求配对，26 个非 G4 随机带文件与 Wave 3 逐字节一致，24 对 K2 和 LI2 完整带一致。196 个终态的 CPU 与 GPU 七门计数差异为 0。102 份子清单均通过校验。

| 分组 | 原始七门 | 尾修七门 | 原始平均 Probe clashscore | 尾修平均 Probe clashscore |
|---|---|---|---|---|
| 20261240 | 8/36 | 36/36 | 29.9020 | 3.9085 |
| 20261241 | 5/36 | 35/36 | 30.6237 | 4.9760 |
| 非 G4 Post21 | 2/6 | 5/6 | 20.7033 | 3.9793 |
| 非 G4 Pre21 | 8/20 | 20/20 | 10.5446 | 1.1010 |
| 共计 | 23/98 | 96/98 | 25.6534 | 3.7320 |

正例 K2 的 24 条原始终态中 7 条通过七门，尾修后全部通过。非 G4 的 K2 尾修后通过 12/13。两条失败的尾修轨迹中，6XJQ_A、20261231、K2 的 9 对低于 2 Å，最短 C29/OP2 与 G49/N1 为 1.304928 Å。8F0N_A、20261241、LI2 的 27 对低于 2 Å，最短 G21/C4′ 与 U36/OP2 为 1.077581 Å。两例均为 RNA 内部碰撞，末帧 bad_end 均为 0。尾修后仍有 79/98 条非零 Probe 分数。详见 verify/failures.log 和 verify/summary.tsv。
