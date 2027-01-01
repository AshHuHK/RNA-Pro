# §46 公开 RNA–小分子发现集的独立复验

主裁决见 VERDICT.md。PLAN.md 与 methods.sha256 在查看原始预测的准确率前冻结。TEMPORAL.md 单列训练、开发和特征来源审计。为遵守写入目录限制，统一评测器在本目录 lig_eval_core.py，推理在 exp/lig_w0_v1def，参考坐标与原生排名由不同进程处理。

## 验证已有归档

在项目根运行下列指令。validate_results.py 只读核对跨卡哨兵、成分配对、输入与归档、名次、逐样本明细和汇总分母。lineage.py 从本地训练和选模日志重建时域反证，不需要运行任何上游项目代码。

```bash
set -e
d=team_rfm_protenix_g4_tfg_20261231
(cd "$d/exp/lig_w0_v2" && sha256sum -c --quiet SHA256SUMS)
(cd "$d/exp/lig_w0_v1def" && sha256sum -c --quiet SHA256SUMS)
cd "$d/audits/lig_w0_triage"
for p in SHA256SUMS methods.sha256 ranking.sha256 deps_eval.sha256 deps_lw.sha256 lineage_inputs.sha256 wheel.sha256
do
    sha256sum -c --quiet "$p"
done
bash cpu.sh validate_results.py
bash cpu.sh lineage.py
```

## 从预测重新评测

在本频道 audits 下使用相同深度的新空目录，只复制 methods.sha256 清单所列的源码、数据及摘要文件、清单本身和 validate_results.py，保留上下游冻结预测与输入。勿在封存目录就地覆盖。依赖以 deps_eval.log、deps_lw.log 和两个 shell 启动器为准。runtime 为本次私有工作目录，不在归档清单内。PoseBusters 无依赖 wheel 由 wheel.sha256 固定。deps_eval.sha256 还核验安装文件，迁移时只将其中指向本次私有 runtime 的目录前缀替换为新目录，在独立临时清单比对。跨路径复算不应改动任何既有清单。两套启动器都隐藏 GPU，不访问盲测数据。以同机同环境为例，在新目录执行以下命令，原目录的 runtime 仍在时可以沿用其只读依赖核查。

```bash
set -euo pipefail
mkdir -p runtime
bash cpu.sh -m pip download --no-deps --no-cache-dir --only-binary=:all: --dest runtime posebusters==0.7.1
sha256sum --quiet -c wheel.sha256
bash cpu.sh -m pip install --no-index --no-deps --no-compile --target runtime/pb runtime/*.whl
bash score.sh lock
bash score.sh annotate
bash score.sh measure
bash score.sh repeat
bash score.sh summarize
bash cpu.sh validate_results.py
```

## 成果索引

- pairing.json、ranking.json 记录先于评分冻结的完整性审计和 32 个独立原生候选池。锁定脚本不导入参考结构函数。L0、L0_MG2 只在各自成分内按原生分数降序，同分取较小种子。所有跨卡哨兵与重复副本均只计一次。
- seeds.tsv 是逐样本总表。RNA 跨残基、RNA–配体、配体内部、RNA–Mg、配体–Mg、Mg–Mg 依次为 rr、rl、ll、ri、li、ii，后缀 15 和 20 分别为严格小于 1.5 和 2.0 Å。per_pose/ 保存逐碰撞距离、每条 O3′–P、糖翻转、键错误、PoseBusters 所有判定和适用诊断值、Mg 距离。缺少有效参考 Mg 时的预测位点不能据此认定为真实假阳性。PB dock 将 RNA 归为受体 ATOM，借用库的 protein 通道，评估的是该配置的几何兼容性，未校准 RNA 特有能量。Probe 只评 RNA。
- top1.tsv 在每行提供原生首选的全部指标、几何最优候选、通过安全门的最佳候选、任一严格命中的上界。best3_geometric.tsv 给几何最优的全部指标，无安全候选时最佳安全留空。按引用真值取得的最优姿态仅为上界。types.tsv 报 A–D，E_changes.tsv、E_per_target.tsv 与 E_groups.tsv 分别报种子、首选与控制组的含镁对无镁差值。same_seed 固定同一随机前缀，top1 允许组成变化带来排名改变。
- panel.tsv 为全八靶与删除 8U5J 后的总计，by_seed.tsv 为每颗种子，family.tsv 为各暂定家族，sensitivity.tsv 为八次单族删除及全量均值。家族表二元值取平均，计数表直接计数。RNApolis 与 FR3D 的逐边列表在 annotations.jsonl，reference_pairs.tsv 记录参考分母。两边都没有边时 F1 留空，对应均值报告可计算样本数。PRE_1A60 仅作解析器单元测试，不参与 96 条预测的分母。
- 过程中保留了早期诊断记录。synthetic.log 最初因列名大小写检查失败，synthetic3.log 使用最终化学检查。test_summary.log 的合成记录最初缺两列，test_summary2.log 已补齐测试输入。rfm_route.log 早期未引入类别映射，rfm_route2.log 已导入。deps_lw_init.log 与 deps_lw_location.log 记录命名空间及来源路径核查，最终以 deps_lw.log、deps_lw.sha256 为准。ordinal_initial 和 ordinal_skip 仅作初始文件头查找记录，最终用 ordinal.py 的完整 ordinal.tsv。上述诊断均先于公开参考评分。
- forensics.py 对原生排序分数重算，并以独立矩阵检查逐类别非键碰撞和 PB 半径阈值。posthoc.py、atom_breakdown.py 在判定冻结后作辅助解释，结果见 mg_contacts_posthoc.tsv、lig_support_posthoc.tsv 和 top1_atom_posthoc.tsv，不能用来重选姿态。若在同层新目录重跑这些诊断，须先复制对应脚本并按上述指令完成统一评分。
