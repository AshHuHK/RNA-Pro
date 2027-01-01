# §51 A1 · 四臂冻结后离线复算

## 运行

只在所有姿态、无参考排名和配对清单冻结后计算正式分数。入口从本目录执行，进程仅用 CPU。代码不生成引导图，不访问确证集，不给新臂重新排名。

```sh
set -eo pipefail
sha256sum --quiet -c methods.sha256
bash run.sh all --workers 4 2>&1 | tee all.log
```

脚本检查实验根目录的 poses.sha256，路径采用从实验根目录生成的 poses/v2/靶点/种子/臂名/文件名。运行前后核验清单与文件摘要。48 条轨迹各需三个状态，共 144 个 NPZ，按原子顺序和元数据与同种子 W0 对照逐一比对。NoForce 的 raw 坐标还必须与对应 W0 原始坐标逐位一致。任何未匹配或缺失均中止，无部分结果模式。

- 底座仅 v2 L0。四靶为 7EOI、9BZC、8D28、8KHH，种子为 20270101、20270102、20270103。各靶点各种子均包含 NoForce、Blind_RFM_PurePre21_TFG、J_2D_shuf、NonSpec_Compress 四臂。终态为 raw、fixed_budget、with_rollback。
- 开发检查命令为 `bash run.sh smoke --workers 1`。只计算 W0 的 v2 7EOI 20270101 原始无离子姿态。单例指标与 B 冻结的 W0 seeds.json 逐字段相等。验证对应结果使用 smoke.sha256。所有缓存按方法摘要、靶点、原子顺序和完整 FP32 坐标摘要去重，逐行保留分母。
- B 的冻结源码、评测依赖及原生排名先校验。直接调用 §46 的 evaluate.measure，仅在子进程内用当前预测路径替换 sample。PoseBusters 0.7.1 dock、RNA Reduce/Probe、四糖手性、对称校正 L-RMSD、lDDT-PLI、RNA lDDT30 等保持原口径。FP32 坐标与几何主计算，沿用离线 Horn 双精度交叉核查和第三方 CPU 工具的内部精度。只有评测端可见参考。由独立 CPU 环境运行冻结 lw.annotate，调用 evaluate.lw 计算 FR3D、RNApolis 和严格共识的 cWW / NC17。12 条 NoForce raw 全部逐字段复验 W0。
- 主要输出为 all/poses.json 和 all/poses.tsv，以 base、target、seed、arm、state 联接。w0_rank、w0_ranking_score、native_top1 始终表示该配对种子的 W0 排序。新臂的实际排名由外层无参考冻结清单独立决定。diagnostic 对四臂均为 false。expected_tape_sha 为应复用的 W0 摘要，实际带由引擎审计。details_file 和 annotation_file 为相对此目录的逐原子诊断及配对标注路径。
- all/native_top1.tsv 只含 NoForce 的 W0 原生首选。all/summary.tsv 提供逐臂计数与算术均值，正式配对比较交给外层分析。all/coverage.json 记录终态、去重指标和 PB/Probe 覆盖数。all/frozen_inputs.json 写入正式输入清单摘要。PB 或 Probe 覆盖不完整时保留逐行明细并返回非零状态。

原始样本的低误差与安全有效判定均沿用 W0 规则，不按硬门重新选择种子。原生和各干预臂按相同种子成对核查。未使用任何真值引导或诊断臂。归档后只读，不再向此目录写入结果。
