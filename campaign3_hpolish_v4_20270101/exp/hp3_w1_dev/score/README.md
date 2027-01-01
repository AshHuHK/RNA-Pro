# W0 L0 开发集 CPU 离线复评

从 `exp/hp3_w1_dev` 执行。首条命令重建 48 行原始输入清单，其余各条可独立运行。示例中的 `v4_x` 需替换为已写完的开发版本。

```bash
bash score/run.sh --manifest-only
bash score/run.sh --versions raw --top1 --probe-only --jobs 6 --out baseline16
bash score/run.sh --versions raw --jobs 6 --out baseline
bash score/run.sh --versions raw v31 v4_x --top1 --probe-only --jobs 6 --out trial_probe
bash score/run.sh --versions raw v31 v4_x --top1 --jobs 6 --out trial_top1
bash score/run.sh --versions raw v31 v4_x --jobs 6 --out trial_all
```

## 来源与隔离

- 评测只枚举冻结的 W0 L0，两个底座各 8 个靶标，每靶 3 颗种子。`score/w0.tsv` 中的 raw 路径相对频道根。每个底座每靶按 W0 的 ranking_score 降序核对名次，同分取较小种子。首选固定为原生第一名，评测分数不会改变选择。
- 除 `raw` 外的版本逐个读 `poses/<版本>/<底座>/<ID>/<seed>/with_rollback.npz`。版本允许 `v31` 或以 `v4` 开头的字母数字、下划线、连字符标识。相同的 W0 token、res_name、atom_name、element 和原子顺序为输入要求。仅坐标可改变，要求有限 float32，形状与相应 raw 一致。任何缺失、校验失败都会停止生成本次报告。
- 未指定 raw 时自动加入原始对照。每个原始输入按 W0 的 raw_sha 校验，重算指标与对应封存的 W0 `per_pose` 逐字段对照。所有版本和所有姿态使用同一离线评测器。无模型推理，无重新排名。快速通道无结构参考访问。完整通道通过 W0 冻结函数只访问相同 8 个公开 W0 参考。
- `--top1` 只需冻结首选对应的 16 个输入。默认评测完整 48 个输入，同时给出 16 个首选分层。`--probe-only` 仅运行 RNA Reduce / Probe。CPU 进程数设为 `--jobs`，每进程数值库单线程，GPU 隐藏。每次运行请为 `--out` 指定独立目录名，重复的目录名会覆盖同名报告，缓存与目录名独立。

## 输出与判读

`score/reports/<out>/poses.tsv` 和 `poses.json` 按每个版本、每条轨迹记录冻结名次、输入摘要、指标以及对应逐轨迹差值。`summary.tsv` 报告首选和全量的分底座及合计。`strata.tsv` 分靶标、种子、原排名。所有 delta 默认相对同一底座、靶标与种子的 raw。Probe 为碰撞对数之和，clashscore 为每个姿态按加氢后每千原子归一的分数再取均值。PLI、L-RMSD、C1′ 等为算术均值，安全、有效、PB 和各类几何违例为计数。最差单样本变化见 min_delta_pli 及 max_delta_lrms。

完整通道直接调用 W0 的 score_frame、crossfit、physical、pose 和 assess_probe，保留同一口袋拟合、对称置换、PB 0.7.1 dock、CCD 立体和 RNA 接触定义。safe 为重原子几何、配体立体和完整 PB 三者通过，valid 另需对称校正口袋 L-RMSD 严格小于 2 Å。O3′–P 窄窗额外计数，不混入原始 W0 安全定义。Probe 单独评价 RNA，不纳入 safe。未计算 L0 无关的镁位点评测及 2D 注释。

`gates.json` 逐项输出 §57 的首选阈值。Probe 采用合计严格小于 323、分底座分别不超过 151 与 172 的口径。PLI 差值按每层分别对照 −0.01。仅在 `complete_48=true` 时才具备完整 48 条轨迹的所有指标，快速筛查和仅首选不代替完整结果。

## 缓存与复算

`score/cache/probe` 以 W0 原样渲染的 RNA PDB 文本 SHA256 为键，`score/cache/full` 以靶标、排序后的 RNA 原子名与 FP32 坐标、CCD 顺序配体坐标为键，完整记录逐接触明细、PB 子测试及量值。两类缓存按内容复用，加入 `--refresh` 强制重算并与已有缓存精确对照。源文件和报告采用各自摘要。可在报告目录核查如下。

```bash
sha256sum --quiet -c outputs.sha256
sha256sum --quiet -c inputs.sha256
```
