# Phase 0 独立核验

所有表的结构分数由独立 CPU 进程计算。A、B 推理用同一锁定引擎、相同 FP32 配置与同版置信函数。完整清单行序与 §4 的分组示例有出入，按 §4 指名的两组 PDB ID 运行，断言交集为空、并集为 Post21 的 12 条。逐原子数据以模型 1 的可比位点作评测，推理过程中不读取参考坐标、拓扑或缺位表。置信头读取私有副本。

## 输出和方法

- native.json 为逐样本明细。native.tsv、targets.tsv、strata.tsv 分别为每种子、每靶和四个报告层的统计。no_stem 表示无冻结普通茎，with_stem 表示有冻结普通茎。clean18 与前两层相交，不能合并加总。每靶 3 种子，先在靶内均值再等权汇总与直接样本平均相同。无参考茎的 F1 空缺。安全有效环均值统计每个样本的有效环比例，安全不通过时置 0。环数和有向边数另报分子分母，不把 36 个样本当独立靶标。
- ranking.tsv 按安全、原生 ranking_score、低种子号排序。所有种子不安全时盲选留空。事后最小核心 RMSD 和事后最大环数仅诊断。与 RNA-only 相比，加入离子改变了链数和 ipTM 的适用性，不跨组成直接比较原生 ranking_score。
- 失败标记允许同时出现。F1 是至少两个连续反向堆叠的非目标 cWW 几何配对 (i,j)、(i+1,j−1) 涉及冻结核心。F2 是六项安全检查任一失败。F3 是几何路径未恢复，含断环、未成环、层关系错误。F4 是完整安全路径。主类优先级为 F4、F2、F1、F3。额外给出每项独立标记，防止掩盖共存机制。它们是终点失败现象，不能据此识别动力学因果。
- 预测坐标按 A 提供的元数据或 B 的哈希表复核。每条核查三份种子 Tape 的差异、步数和形状。离子实验逐位比较所有旋转、平移、日程、sample_id 与 RNA 噪声子阵列。另核 K2、LI2 的整个 Tape 一致。所有未加离子的参考行与独立原生坐标逐位一致。所有离子坐标单列，未参与 RNA 拟合或普通茎和环的计数。ion_geometry.tsv 另报含离子全体系的两档距离数和每个离子到预测层的 8 个 O6 距离。
- b03_panel_audit/evaluate.py 原封不动。额外以本地 CCD 的 A/C/G/U 重原子键表检查残基内键长是否超出 [1,2] Å，作为粗筛。此项单独报告，没有改动已锁定的安全分。全氢复核用本地 Reduce 4.17 加氢与 Probe 2.18，RNA 预测坐标保留到 PDB 的 0.001 Å。重叠 ≥0.4 Å 的 bo 原子对去重并扣除 hb，除以加氢后原子数乘 1000 得 clashscore。仅 RNA，未加入离子。氢接触不等同于重原子距离阈值。
- 7Q48 mmCIF 样品细节有 2 mM KCl。7SXP 生长液为 80 mM NaCl，[Balaratnam 等的原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11623308/)说明在结晶前另用 50 mM KCl 折叠。buffer.tsv 的 buffer_K 仅表示给定 mmCIF 样品或结晶字段正则匹配，modeled_K 表示条目有 K 实体。未列出不能推断无 K。给 1 或 2 个孤立离子是模型输入干预，不等同于浓度、占据率或实测的 K/Li 差异。
- SSAdapter 数据核查只取训练和开发索引，按 state_id 把 v4 训练行与 FR3D 清单对应。核对当前副本与原路径哈希，按原训练权重复算采样，结合日志稀疏记录与 bad_loss 计数给出下界。全池日期计数基于训练清单的 release_date。决定性证据为有正学习率且记录 loss 的 9HRD、9HRG 训练步，日期已在 §3 用两份 mmCIF 的 ordinal=1 交叉验证。没有打开冻结评测集、读取其标签或使用相关权重推理。

## 重放与文件边界

在工作区根目录用以下命令验证现有产物。离线重建可将本目录的脚本和 validation_tools.sha256 复制至同一 audits 目录下新建的同级目录，依次执行 adapter_audit.py、buffer.py、bonds.py、kernel_check.py、scale_native.py native、scale_native.py ions、ion_audit.py。计算脚本通过 cpu.sh 运行，核与工具从固定路径只读导入。GPU 原生重跑需从新的同级批次目录使用 gpu1.sh，保持已有产物及校验表不变。

```bash
d=team_rfm_protenix_g4_tfg_20261231
b=$d/audits/b06_p0_and_kernel_audit
n=$d/exp/p0_native_post21/batchB
(cd "$b" && sha256sum -c SHA256SUMS)
(cd "$n" && sha256sum -c SHA256SUMS)
sha256sum -c "$n/inputs.sha256" "$b/validation_tools.sha256"
```
