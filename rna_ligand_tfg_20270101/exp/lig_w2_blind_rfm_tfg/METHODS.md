# §51 A1 · 执行与复验

## 冻结条件

本轮唯一推理图源是 exp/lig_w1_rfm_pure21/blind_preds_w0，盲图生成时无结构参考。extract_blind.py 先验证上游完整哈希、序列摘要、预测权重摘要与 18 个阈值，再从 edges_w0.tsv 转换 1 基为 0 基，核对 NPZ 概率和每条边。置乱图取 B 的 chem_count_alignment.json 已有候选。主方法使用冻结全部阳性边，不按概率重新加权。每靶保持节点总度、有向类别与序列间距五箱的联合计数，以及可按 AU/GC/GU 模板处理的 cWW 条数。真实盲图与置乱抽样的端点对交集均为 0，未约束逐点分类度或全部碱基组合。

| 靶 | 阈值图边数 | 非 cWW | 常规 cWW 数（两图相同） | 分类端点计数变化 |
|---|---|---|---|---|
| 7EOI | 17 | 1 | 15 | 4 |
| 9BZC | 32 | 2 | 29 | 8 |
| 8D28 | 8 | 0 | 8 | 0 |
| 8KHH | 26 | 0 | 24 | 0 |

因此只能评判全图方法，不能从本轮分离 NC17 特异效应。严格时间口径是训练和开发首发日，不能排除未知同源或早期条目的后续修订。四靶的无力基线曾公开评分。此处“盲”表示预测阶段严格不向方法提供靶标参考标注、配体真值和评测结果，四靶是发现集，不具备独立新集确证意义。

## 引擎与剂量

1. 与 W0 相同的 protenix-v2、FP32、禁 TF32、Math SDPA、10 循环、200 步、B=1。严格复用 12 个随机带，逐一完整重建核对，完整输入特征与原子次序哈希一致。三个 GPU 进程分时独占 GPU 0，均先重验 7EOI 原始与零力 VJP 全程 200 步、实际窗口 66 步，原生每一步输入与 W0 逐位相同，最大终点差要求 0.0 Å。参数状态 4,174 项冻结不变。
2. 无力臂直接复用 v2 L0 W0 原始 NPZ。三条施力臂各 12 条，作用于 RNA 的能量和 W1 完全一致。无直接配体坐标力。走去噪器 VJP，时间窗索引 94..159。loop_matched.py 对 W0 的唯一变化是把 VJP 原子 RMS 分母下限 0.01 降到 1e−18。eff_amp=0.04 事先锁定，按时间表和包络给出请求原子 RMS。无按靶改参。若满足平底势，应保持零力。预算门检逐轨比较实际原子 RMS 的步和，三组两两都须在 [0.90, 1.10]。
3. 首次 gpubl1 的逐步断言误将零梯度时的零位移当失败，在 8D28 第一颗的终态写入前退出。见 RESUME.md。第二次 gpubl2 重新过门，逐字节校验已有预测，保留已完成的 18 条，只对余下部分继续计算。在 8D28 第二颗发现实际总剂量比偏至 0.7753，按门中止。第三次 gpubl3 重新过门，按同一冻结盲图实际开关时序同步控制臂。见 MATCH.md。排除首次两颗未匹配的各两条对照，4 条纯剂量试验保留在 calibration/，不进评分，最终 36 条只有 20 条沿用旧数据，另 16 条由 gpubl3 计算。零梯度步骤绝不人为补力、改图或重选种子。对照臂额外按盲图时序停力，属于条件对照。预定的逐轨剂量门不变。
4. 同一冻结 HpolishV3 v3.0、同一化学门、同一 CCD 图应用于全部 48 条。原始、固定预算、带回退分别保存。位移、碰撞和回退说明见各臂的 polish.json。手性、化学、键及窄窗按 W1 规则。核对 NoForce 三态与已封存 W1 摘要，另进程重新精修逐位复核。

## 文件

- poses/v2/<ID>/<seed>/<arm>/ 为三态预测与日志。原子字段沿用 W0，FP32 XYZ 单位 Å。非零臂 steps.json 保存每步请求实到值与配对标签、原始能量和梯度，trace.json 保存 200 个去噪输入哈希。无力轨迹、原始置信度和各臂共用真实随机带按 ID 和种子读取 ../lig_w0_v2/results/<ID>/<seed>/L0/。
- budgets.tsv 和 ratios.tsv 分别为逐轨和逐对核对。ranks.tsv 是参考评分前冻结的原生 ranking_score 各臂内部降序，平分用较小种子优先。raw 首选原封沿用到两个尾修终态。比较表中 own 为各臂的首选，fixed_W0 为无力首选的同带种子，paired 为同靶同带的全部种子，先按靶均值再家族等权。首选跨种子时不能视作同带因果比较。
- eval/all/poses.tsv 复算 §46 PoseBusters、手性、全安全、RNA Reduce/Probe、L-RMSD、PLI、RNA lDDT30 及共识 LW 指标。checks_all/ 下 arms.tsv、effects.tsv、per_family.tsv、sensitivity.tsv、own_top1.tsv 和 gates.tsv 分列明细，逐样本回退核对在 decision_audit.tsv。RNA_alerts.tsv 可能在不同终态和选样方式重复同例，不得直接加总。graph_outcomes.py 为评分完成后的次要分析，检查参考可评估端点内冻结图边的共识命中、正确约束和其余约束在生成结构中的实现数，不能导入推演端。
- 复核现有归档用 sha256sum -c --quiet SHA256SUMS、bash cpu.sh verify.py、bash cpu.sh lock.py、bash cpu.sh repeat_blind.py all。原始阶段与续跑均保留，旧流程日志不能替代最终完成凭证。使用独立新目录重建时运行 extract_blind.py，并按已有清单核验源文件。GPU 0 必须先行 hostname && nvidia-smi 确认空闲、无 Stage 1 DDP，再由 work/a02_preflight/gpu0.sh 启动指定脚本。首次进程 run_blind.py gpubl1 的原始断言会按上述原因停止。续跑使用 resume_blind.py gpubl2。在 gpubl2 按门退出后，按 isolate_unmatched.py 将首两组非匹配对照单列封存，复验摘要，然后以 matched.py gpubl3 执行最终时序匹配。首轮增量精修日志另存 first_pass/。若另建全新目录直接用 matched.py 统一计算、无复用旧结果，也要按照对应版本重新固定来源摘要和审计目录。切勿对已冻结 W0、W1 与本归档写入。
