# Wave 1B 独立复核说明

## 范围和分母

- 主审计基于 §10 的 92 条 A 轨迹和 32 条匹配诱饵。每条保留 raw、polished，合计 248 行。两次非零跨卡复现、静态压力测试和 TwoStage 补充控制均不进入这个分母。raw 与 polished 是同一轨迹的两支。无力 RNA 的 raw 是 Phase 0 原生端点，逐位核对。四主靶、诊断靶、12 靶无力首种子普查及两靶各三种子的机制对照有重叠，不能累加。每个三种子组只代表一个靶。
- 时间与参考均沿用 §3 公开 Post21 分层。主面板 12 靶 8 族、30 环。扩展口径 34 环，仅作敏感性报告。主 Pilot 4 靶分别为 7Q48、7SXP、8Q4O、8U5R_A，共 11 环，扩展 12 环。clean18 为 7 靶 5 族。推理使用的输入、来源、程序与坐标分开核查。本次没有检验折外 2D 概率模型的盲选效果。
- 实离子不提供坐标。NoForceV2 仅改变实体组成。ExplicitCoord 使用真实层成员及层序但不使用环方向。CoordHog 提供真实层成员及有向环。Jrev、Jswap 在同样条件下替换环图。HogOnly、TwoStage、同边 C1′ 和这些实离子引导均为 Oracle 机制诊断。AntiTrapV2 仅从 Native 预测确定排斥对。禁止不同实体组成的置信度混排。
- 锁定七门统计均不删除失败。safe7 为 RNA，safe7_full 加查离子与 RNA、离子与离子距离。实离子主判据读 safe_valid_full、safe_path_full。残基间重原子对仅剔除 O3′–P 共价对。CCD 残基内键界限为闭区间 [1,2] Å。RNA 全氢分使用独立 Reduce 4.17 加氢与 Probe 2.18 碰撞统计，在七门外报告。全氢分升高为退化。所有 RNA 编号从 0 开始。
- 锁版评测器不改动，测量器只读 §3/§6/§9 脚本。为覆盖全板，在独立 CPU 进程内把 §9 的六靶白名单扩展到锁定的 12 条 Post21 序列。推理严格 FP32。独立 CPU 的坐标测量用双精度，核对 GPU 端计数与另一组的 FP32 结果。各档位、支路和靶标在同簇内配对，无按结果重新选档。ring_recall 等为逐靶或同靶多种子比例均值，整数为原始计数合计。

## 复核与数据索引

- DECISIONS.md、prereg.sha256 指定主口径。EXTRA.md、extra.sha256 指定 §11 之后增加的诊断。independent_inputs.py 只读 CCD 单体及声明的图，monomers.tsv 复核理想坐标导出的键与跨两键距离，gap_sets.tsv 核对诱饵实际替换的原子成员。CCD 的连接表不包含理想键长。
- manifests.json、cross.json、cross_score.tsv 核对两组归档、非零跨卡物理轨迹与 A 的离线计数。只对数值输出作逐位比较，排除耗时测量。输入的 66 次 VJP 使用实际 t_hat，逐步检查有效步长、梯度下限和幅度包络。n_floor 为分母触及 0.01 的次数，n_capped 为实际整步 RMS 比考虑下限后的上限低超过数值容差的次数，无法据此确定封顶的原子数。n_rejected 是尾支内 160 个微步中完全拒绝的次数。bad_end 允许保留已有违规，各项终点重新检查。静态 CPU 测试 static.tsv 在 V1 已抛光的端点上再施加 40×4 个 V2 微步，不含模型去噪。
- endpoints.json、all.tsv 保存主试验所有单轨迹坐标评分。main4.tsv、main_pairs.tsv、admission.tsv、traps.tsv 为四靶和错配诊断。0.16 无同档 C1′，主设计 TwoStage 无同配方 J，列出的比较为参考。twostage_posthoc.tsv 仅为 7SXP 0.12 第一种子事后匹配验证。主试验 control_rings 指对同靶 Native、RepairOnly、Arm1 0.12 和两种同档 HogOnly 诱饵均严格多安全环，并过 Native 核心降幅门槛。strict 另需核心误差分别严格更小。decoy 自洽环不参与真图计分。
- survey.tsv、survey_groups.tsv 按 12 靶首种子与 clean18 分层，含每种实体的严格全体系计数。ion_summary.tsv、ion_admission.tsv、ion_delta.tsv、ion_pairing.tsv 保存三种子轨迹。K2 同版本无力为对应基线，双 J 只精确匹配 CoordHog。no_J_increase 按两种诱饵各自相对 K2 无力的总安全环和总安全路径均不增加。beats_both_J 是真图在安全环和路径都严格高于两诱饵。给出两种判断避免混淆。coord_interaction 是 K2/LI2 × 显式配位有无的配对差中差，不能作为离子与有向力超加性证据。
- changed.tsv、direction.tsv 列 4 条换出真边 dropped、4 条换入假边 injected 及共用边 shared。exchange_selectivity 取真图的 dropped−injected 减去 Jswap 的同一差。directed_selectivity 对真边和反向边仿此计算。保留全链和核心回转半径。ion_sites.tsv 报间隙中心最近的一对一匹配。site_by_cost.tsv 对各间隙按八个 O6 的 [2.5,3.2] Å 平底势最小代价作注入匹配，定位与八点全部入窗分开计数。
- tail.tsv、tail_groups.tsv 报所有轨迹前后变化及相邻残基。matched_v1.tsv 的 28 条同输入无力轨迹用于比较 V1 与 V2 两个完整尾支，起始步也改变。distance_sensitivity.tsv、distance_by_group.tsv 只做距离上界扰动，主裁决始终用 3.60 Å。stereo.tsv 另查四个核糖手性中心与 CCD 符号的一致性。cww_scope.tsv 列全长 cWW 与锁定注释覆盖统计的差异。

## 从工作区根目录复核

用新建同级目录离线重建。预测文件和已有清单只读。GPU 重放命令另见 exp/w1b_decoys_v2/README.md。

```bash
set -eo pipefail
d=team_rfm_protenix_g4_tfg_20261231
src=$d/audits/b12_w1b_audit
(cd "$d/exp/w1b_decoys_v2" && sha256sum --check SHA256SUMS)
(cd "$src" && sha256sum --check SHA256SUMS)
dst=$d/audits/b12_w1b_replay
mkdir "$dst"
cp "$src"/*.py "$src"/{cpu.sh,DECISIONS.md,prereg.sha256,EXTRA.md,extra.sha256} "$dst/"
for task in independent_inputs static12 run_audit compare12 secondary stereo posthoc12; do
  bash "$dst/cpu.sh" "$task.py"
done
```
