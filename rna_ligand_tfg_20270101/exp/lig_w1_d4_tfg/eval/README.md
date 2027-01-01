# §48 独立 CPU 复算

此目录仅作预测冻结后离线评估。使用 §46 冻结的 `audits/lig_w0_triage`，原生排序在该目录的 ranking.json 中固定。只接受 7E9I、7EOI、7TD7、8Q6N、8U5J、9BZC、8D28、8KHH 的无离子 L0，诊断臂仅 v2 的 7EOI、8D28、8KHH。读取预测与参考的脚本不可导入推理或精修进程。

## 调用

在本目录运行。下列命令分别用于单例复核、完整 NoForce 和包括 45 条诊断轨迹的完整复核。若严格置乱不可行而预注册的实际矩阵不同，使用实际冻结的诊断臂数替换 45 并记录差异。

```sh
set -euo pipefail
bash run.sh smoke --workers 1
bash run.sh native --workers 4 2>&1 | tee native.log
bash run.sh all --expect-diag 45 --workers 4 2>&1 | tee all.log
```

- smoke 读取 v2、7EOI、20270101 的 §46 原始冻结预测，不需要新文件。全指标与 §46 seeds.json 逐字段精确一致，缓存复算已核对 smoke.sha256。PB 完整覆盖、Probe 成功和姿态有效是三个不同判定。
- native 严格要求 48 条 NoForce 原始轨迹及其三种终态，共 144 行。all 读取相同基线，另加发现的所有 Diag_* 臂。使用 --expect-diag 检验冻结数量。诊断的确切臂名与预算由外层实验清单独立复核。可用 --partial 仅对已完成三种终态的冻结轨迹增量预计算，结果目录追加 _partial，不能当作全量结果。完成后须运行无 --partial 的正式复核。
- 输入为 `../poses/<base>/<target>/<seed>/<arm>/{raw,fixed_budget,with_rollback}.npz`。要求除 xyz 外的所有列都与同底座、靶点、种子 W0 L0 逐位相同，NoForce raw 的 xyz 必须也逐位相同。每条 NPZ 必须在整个评测过程中保持冻结。脚本不读取精修选择或回退判据。用外层 polish.json 独立统计实际回退。
- 缓存按方法摘要、靶标、原子顺序和逐位坐标摘要去重，同姿态只算一次。每次仍输出全部分母。并发运行通过锁阻止。归档后脚本拒绝写回。

## 文件与口径

- 每个阶段输出同名子目录。poses.tsv 和 poses.json 每行一条终态，按 base、target、seed、arm、state 连接。w0_rank 和 w0_ranking_score 仅为同底座同靶同种子的 W0 排序，native_top1.tsv 仅含 NoForce 原生首选，诊断不得用原生排名选择最佳种子。expected_tape_sha 是该轨迹应使用的 W0 带，实际带由引擎记录另审。summary.tsv 是逐臂样本计数和算术均值，正式裁决按外层 PLAN.md 配对统计。coverage.json 报完整率及方法摘要。
- 导入原版 evaluate.measure，仅在工作进程内将 sample 改为当前路径的 lig_eval_core.pred。保留 §46 逐姿态的全部度量、物理门、糖手性、对称映射后的 L-RMSD、lDDT-PLI、PoseBusters 0.7.1 dock、RNA Reduce/Probe 与原始诊断。坐标、几何主计算用 FP32。§46 离线 Horn 双精度交叉校验和第三方 CPU 工具依旧按原配置执行。所有 NoForce raw 指标须逐字段等于冻结 W0 数据。PB 缺失或 Probe 失败的表先保存，再返回非零状态。
- RNA 标注通过独立 CPU Python 环境调用同一 lw.annotate，用冻结参考 annotations.jsonl 与原版 evaluate.lw 计算 FR3D、RNApolis 与严格共识 cWW 和 NC17。同为空时 F1 留空。每行 details_file 指向逐原子、PB 细节，annotation_file 指向预测配对表，均为相对本目录的路径。
- `safe`、`valid` 严格继承 §46 定义。额外收紧的 O3′–P 窄区间计数在 outside_narrow 中，仅对实际接受的修改作硬门检查。有效定义始终为 L-RMSD 严格小于 2 Å 且通过 §46 全门。
