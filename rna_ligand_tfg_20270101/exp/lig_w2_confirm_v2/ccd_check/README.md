# Wave 2 配体 CCD 与装配核查

本目录只做 §50 A2 指定 8 条的配体输入和结构元数据核查。家族独立性、训练重叠、盲测入组决策由主流程另核。全程 CPU，未加载模型参数，未向模型输入任何目标结构坐标。

## 结果

Protenix-v2 的实际 InferenceDataset.process_one 与 build_ligand 两条路径均给出全 1 的配体 ref_mask，合计 **191/191**。8 例模型 1、装配 1 中各有一份目标配体，无目标配体共价连接。191 个重原子的名称、元素和顺序完全一致，206 条重原子键的端点也与冻结 CCD 图和输入原子表一致。这里核查的是键端点，未把 CIF 的单双键表达与 RDKit 芳香化后键级作等价断言。实验正占有为 **190/191**，其中 1 个原子仅部分占有。模型掩码不能替代实验占有率。

|PDB / CCD|模型数|重原子 / 有效掩码 / 正占有|原生 ACGU 和配体核查|
|---|---:|---:|---|
|7KVU / 2ZY|1|22 / 22 / 22|A1 为聚合物内 GTP，严格排除。其 O3′ 与 A2 的 P 共价连接，1.562 Å。|
|7FHI / 53D|11|32 / 32 / 32|通过，NMR 只取模型 1。|
|8ZNQ / NAZ|10|34 / 34 / 34|通过，NMR 只取模型 1。|
|7RWR / FMN|10|31 / 31 / 31|通过，NMR 只取模型 1。|
|8T5O / TAC|1|32 / 32 / 32|配体通过。O11、O12 各有 Mg 配位。RNA 只有 111/124 位有正占有重原子。|
|7WII / NPR|1|18 / 18 / 17|排除。聚合物 A1 为 GTP，C17 占有率 0.000 且列入未观察或零占有原子表，O18 为 0.400。|
|8ZAU / GUN|1|11 / 11 / 11|排除。A63 为聚合物内 1MA，另有游离 PO4。|
|9IWF / XAN|1|11 / 11 / 11|XAN 完整。RNA 聚合物本身全为 ACGU，另有共价 5′ 端 GTP，需明确端基及家族处理口径。|

9IWF 装配 1 的 RNA 是 A 链，GTP 在 C 链，O3′ 与 A 链第 1 个 G 的 P 形成 1.560 Å 共价键。此 GTP 不应另作自由配体。L 链 XAN 为唯一自由有机配体，O6 有 Mg 配位。装配 2 不计。8T5O 的 RNA label_seq_id 1–4、113–114、118–124 缺失，比较 RNA 时要按原编号保留掩码。8T5O 的 TAC 与 9IWF 的 XAN 均有 metalc 记录，统计中将配位与共价连接分开。

## 证据与复现

- eligibility.py 先从公开 NA 发布日期表验证全部 8 个 ID 均在 2021-10-01 至 2025-06-30 内，随后仅打开这 8 份本地 CIF，逐一要求 _entry.id 与修订序号 1 日期一致。structure.sha256 固定元数据和这 8 份来源。
- inputs.py 仅生成 CPU 特征检查所需的 canonical RNA 和 CCD。为完整测试所有候选，含 GTP 或 1MA 的聚合物在此检查采用 CIF 的 canonical 投影，正式筛查仍按原始聚合物逐位审计。cpu_inputs.json 是核查用数据，正式清单由主流程另行冻结。
- probe.py 禁用 MSA、模板、ESM 和 GPU，检查 CPU FP32 ref_pos 有限，验证真实配体掩码及输入键连接。进程审计钩子阻止读取目标 CIF 和模型权重。host.sha256 记录 Protenix 特征代码与冻结 CCD 库。features.json 存储原子表、掩码、无向键和参考特征摘要，不存坐标。
- graphs.json 沿用 Wave 0 的 graph、names、elements、smiles、perms、ref_conf_id、rdkit 七字段。图来自 SHA 校验后的 CCD RDKit pickle，去氢、保留立体化学、去除全部构象，按手性计算自同构。compare.py 重新解析图并核对键、立体 SMILES、自同构和零构象。各配体均为单连通组分。
- audit.tsv 逐条记录实验方法、装配、链、原始序列修饰、正占有、共价与配位记录以及筛查理由。8 个装配 1 的生成算符均为单一恒等变换。PASS 仅表示通过本目录内的原生聚合物与配体初筛。

复现时复制 launcher.sh、eligibility.py、inputs.py、probe.py 和 compare.py 至新的空目录，依次执行以下命令。已冻结目录只读。输出使用排他创建。

```bash
bash launcher.sh inputs.py
bash launcher.sh probe.py
bash launcher.sh compare.py
```
