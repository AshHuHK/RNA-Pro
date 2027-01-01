# A2 离线评测复核

工作目录为 `exp/c6_w2_openmm_bench`。先完成独立的无参考最小化。已有完整 `inputs.tsv` 后可同步运行下列命令。评分只用 CPU，最多 3 个单线程工作进程。缓存、HOME 和临时文件放在 `eval/runtime/`。生成实验总清单后脚本禁止再写入。

```bash
bash cpu.sh eval/finish.py --baseline --wait
bash cpu.sh eval/report.py
(cd eval && sha256sum --check artifacts.sha256)
```

`--baseline` 会逐条重算输入并核对旧分数。若已在同一代码版本用 `score.baseline()` 生成 raw.jsonl 与 raw_check.tsv，可省略此选项。`--wait` 等待 manifest.tsv 正式完成，期间增量核验 manifest.partial.tsv。每条轨迹的输出只计一次。最终清单必须覆盖输入清单中的全部 65 个 case_id。运行中仅在 CPU 上使用 OpenMM 已完成的坐标及回执，没有调用 OpenMM 重跑、干预最小化或修改选择。

## 独立输入与对照

- 单体只取 `c6_w1_fb_rfm` 冻结九靶的 27 条原始官方 CIF。以旧 inventory.tsv 的 SHA 和 ordinal 1 日期核验授权的公开链 A。照录冻结评测对首位 GTP 的 PA、O1A、O2A 命名映射与 G 原子掩码。历史指标取 per_call.tsv 中 joint、raw 行。
- RNP 只取 `hp3_w2_foldbench_v2` 与 `hp3_w2_foldbench_v1def` 的 fb04 至 fb08 共 30 条官方 CIF。复用 `audits/hp3_w2_audit/masks/` 对应五份已冻结坐标及标签映射，检查日期、原始参考指纹、共同 C1′ 与 CA 数。沿用该目录 physical62.py、shape62.py 的口径，以 FP32 重算几何和距离。旧指标只比较 scores.tsv 中对应的 raw 行。
- W0 仅取 v2 L0 八个已冻结原生排名第一的输入。逐字节对照 hp3_w1_dev/integration/v4_a 的原始 CIF 与本次从原 NPZ 导出的 CIF。复用 `audits/lig_w0_triage/lig_eval_core.py` 的授权参考及配体对称、立体化学、PB 0.7.1 评测。参数失败保留状态与输入数值，输出指标留空。
- 三组都用冻结 `allatom.py` 的 RNA-only Reduce/Probe 方案。只向工具传入 RNA，按预测文件中重原子的固定名字计算，未删除重碰撞或缺失记录。原始离散字段逐项一致。连续指标单列 FP32 与旧数值实现的差异，绝对差达 0.001 即中止。外部工具内部使用原生数值类型。

## 输出文件

- REPORT.md 解释分母、成对变化与局限。summary.tsv 和 summary.json 按面板与底座汇总，RNP 合计行重复展示，targets.tsv 按靶标和底座汇总。
- pairs.tsv 保留 65 行，包含 status、阶段、原始路径、计时、指纹、raw_、out_ 和 delta_ 列。所有差值均为输出减输入。失败例的 out_ 和 delta_ 留空。failures.tsv 保存错误信息。checks.tsv 核对输出字段、回执、能量变化和硬件约束。
- raw.jsonl 与 out.jsonl 存放逐轨最完整的数值和原子对明细。raw_check.tsv 保存冻结原始指标复核。artifacts.sha256 由 report.py 生成，仅覆盖本子目录的正式产物，不替代实验总清单。
- 原始全组与成功子集的计数分别以 raw_all_ 和 raw_paired_ 开头。out_ 与 delta_ 只对成功配对统计。safe_yield 为实际交付且通过安全的结构数，safe_full_fraction 分母为全部尝试，safe_success_fraction 分母为成功坐标输出数。交付率为零时不推断未产生坐标的几何性质。
