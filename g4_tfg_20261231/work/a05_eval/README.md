# §5 复现口径

程序分推理、条件先导与离线核查。推理只读已锁三列清单，按 §4 明确点名选 6 个 ID。TSV 文件实际按 ID 排序，未按行号截前 6 个。三种子按全板轮次执行。保存完整配置输入、原生重原子坐标、DiffusionTape、置信输出和逐样本 SHA 清单。已完整的样本重跑时校验并跳过，不重写清单。

```bash
d=team_rfm_protenix_g4_tfg_20261231
a=$d/work/a02_preflight
t=$d/exp/p0_native_post21/batchA
bash "$a/gpu0.sh" "$PWD/$t/batch.py"
```

- 推理前执行 GPU 状态检查。7Q48 首种子须复现 §2 的 native.npz 和 tape.npz。其他 RNA 原生样本由同一原生采样入口独立抽样，同种子复刻的 Tape 另存。更换引导臂时校验 Tape 内容并直接重放文件。
- 在单独的副本上调原生 run_confidence_head。conf.json 的 plddt 为 0 到 100 的原生摘要，per_atom_plddt 为 0 到 1。pde、pae 为含对角的完整 token 矩阵均值，单位 Å。gpde 为接触加权版本。ranking_score 原生输出。只将上游辅助链间 PAE 的缺省全一权重显式换为 FP32。离子分支置信头包含离子，无参考框架的辅助值可能为 null。
- 条件先导在同一序列和首个种子上，RNA 直接取自已验证的 Batch A。按 json_parser.py 的 ion 语法附加 K 或 LI 实体，count 取预定数量。共用原有 RNA 的每次噪声和所有旋转平移，离子噪声由种子加 100000 的独立流产生，K1 取 K2 的第一份，K2 与 LI2 的 Tape 完全相同。原生无引导扩散按显式 Tape 重放，所有原子一起居中；将 RNA 和离子坐标分别保存在同一参考系的 native.npz 和 ions.npz。输入原子数变化会影响联合居中和特征，离子实体个数不能换算为溶液浓度。此对照没有加盐浓度、阴离子和实验验证，RNA 几何安全统计另列最近离子距离，不能当作离子配位证明。
- check_outputs.py 是离线评测程序，仅读已封存预测、既定环索引与扩展口径，不参与采样。用 FP32 独立核几何边、平面、碰撞、手性、链接，输出 first.tsv、batch.tsv、ions.tsv，不做跨体系排名。第一行按 sample 计数，合计仅用于工程核查。生物统计由 B 先对种子聚合再按靶与家族复核。

## 本次存档的复核

从工作区根目录执行下面的命令。每次重算明细须输出到新文件，既有 TSV 均留档。

```bash
d=team_rfm_protenix_g4_tfg_20261231
for sub in exp/p0_native_post21/batchA exp/p0_ion_pilot exp/w1_g4_tfg work/a05_eval; do
  (cd "$d/$sub" && sha256sum --quiet -c SHA256SUMS) || exit 1
done
python3 -B "$d/work/a05_eval/summarize.py"
```

ion_geometry.tsv 逐离子保存距 RNA 的最近距离、与 RNA 的近接触数、两离子间距和最近 8 个 O6。3.3 Å 是探索性邻域计数截断，不推断化学配位效力。ion_ranking.tsv 从各臂 conf.json 的 summary_confidence 提取。原生模型给单链 ipTM=0，多链分数中 ipTM 占权重 0.8，不作跨输入组成的比较指标。RNA-only 与实离子输入不在同一个置信度池排序。

CPU 冷启动构造对照由 work/a02_preflight/bench.sh 运行，日志在同目录下 cpu.log，独立校验清单在 cpu_benchmark/。这是先快速构造、再原生构造的单次 CPU 测试，不包括权重加载、推理或数据读取。GPU 条件完整性另以推理前后权重逐字节复查为准。
