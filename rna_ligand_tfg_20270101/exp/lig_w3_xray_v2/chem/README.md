# Wave 3 X-Ray 装配与配体化学核查

5 靶清单与 curation/proposed_inputs.tsv 的 SHA-256 一致，均为 1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec。所有 CPU 特征来自序列、CCD 和拷贝数，未加载模型参数或读取目标结构作为特征。只核查由策展组指定的 8 条优先候选和 9BUN。家族独立性及 20-mer 检查另见策展组报告。

## 5 靶化学与特征结果

装配 1 中有 8 份自由配体，共 228/228 个重原子完整且占有率均为 1，实际输入掩码 228/228 全有效，242 条重原子键端点一致。配体共价连接为 0，金属配位为 3。8HB8 第二份 NMN 有 1 条 Ba 配位，8TG4 的 9SO 有 2 条 K 配位。描述符不包括离子、溶剂和添加剂。

|PDB|参考配体 label_asym_id@算符|Protenix 各链原子数，按 RNA、蛋白、配体排序|原子合计|令牌合计|
|---|---|---|---:|---:|
|8HB8|NMN B@1、C@1|1186，22，22|1230|99|
|8K7W|2ZY B@1、B@2|1054，1054，22，22|2152|142|
|7EDL|GET C@1、E@1|491，491，34，34|1050|114|
|8TG4|9SO E@1|106，1644，40|1790|251|
|9BUN|FH8 H@1|1037，32|1069|80|

8K7W 整个二聚体按操作 1 和 2 展开。7EDL 的 C 和 E 是不同配体实例，不能只取一份。9BUN 只取装配 1 的 A 链与 H 配体，其他装配不进入评估。8TG4 的 B 是 RNA、A 是蛋白，输入按 RNA 优先建立，蛋白内有 CYS168–CYS193 二硫键记录，距离 2.039 Å。此信息只留在结构审计表中，不注入盲测输入。配体的链顺序仅固定输入布局，评测中的一对一拷贝匹配由评测方处理。

## 排除与诊断

- 7WIE 的首位是 GTP，7DG 有两个重原子占有率低于 1，最低为 0.346。
- 7V2Z 含 445 个聚合物残基，ATP 的 31 个重原子只观察到 14 个。CCD 输入虽可建，不能据此认定参考配体完整。
- 8JOZ 含 370 个聚合物残基且 RNA 有修饰。
- 8KBF 两份 OJC 的占有率分别为 0.97 和 0.96。三核苷酸 C、D 链的末位 O3′ 与首位 P 间距分别为 1.598 Å、1.600 Å，支持闭环。其线性输入仅检查多拷贝布局，不能代表参考中的环状聚合物。

## 文件和边界

- input_xray.py 提供 describe_xray(row)，仅使用 seq、protein、ccd、n_lig。相邻同序列拷贝合并为一个实体并设置 count。id 和附加列不输入模型。test_descriptor.py 独立检查顺序、拷贝、非法输入、忽略额外列和固定 SHA。
- panel.tsv、graphs.json 和 features.json 只含通过核查的 5 靶。graphs.json 沿用 Wave 0 的手性图与自同构字段，所有构象均已移除。features.json 含零基半开原子、令牌区间、实际有效掩码数和布局摘要。
- eligibility.py 要求先查公开发布元数据且全部日期在 2021-10-01 至 2025-06-30，再打开名单中的本地 CIF，逐项验证 ordinal 1 日期。compare.py 仅检查模型 1、生物学装配 1，按 Gemmi 装配生成器及算符枚举实例。原子占有、完整性、名称顺序、元素及邻接分别核查。比较的是键端点，不断言芳香化前后键级表达相同。自由性依据 struct_conn，区分共价及金属配位。assembly.tsv 和 copies.tsv 记录逐例与逐拷贝证据。
- priority/ 是前四条特征与首批八个 CCD 的探测结果。project.py 仅追加三条标准序列的 CPU 测试，其中 9BUN 入组，7V2Z 与 8KBF 只做诊断。allcpu/ 收录所有九种 CCD 与七条标准序列的输入结果。两次独立检查的公共字段逐项相同。两条修饰序列只做配体检查。
- probe.py 限定 CPU、FP32，关闭 MSA、模板、ESM。审计钩子阻止特征进程打开目标 CIF、模型权重或项目内其他目录。核验冻结 components.cif 与 RDKit pickle 后检查 build_ligand 和完整 InferenceDataset.process_one。逐链验证残基、令牌、原子名称及元素、键连接、参考位置和掩码。版本和外部依赖摘要见 allcpu.log、allcpu/host.sha256、structure.sha256。tmp/cpu_inputs.json 是七条 CPU 检查输入，勿作为 5 靶盲测清单。

在新空目录复制全部 Python 文件、launcher.sh、priority.tsv 和 panel.tsv 后可按下列顺序复现。当前目录已冻结。

```bash
bash launcher.sh project.py
bash launcher.sh probe.py priority
bash launcher.sh probe.py allcpu
bash launcher.sh compare.py
bash launcher.sh test_descriptor.py
```
