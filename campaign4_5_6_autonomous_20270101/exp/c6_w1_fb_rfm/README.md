# FoldBench monomer_rna §79

结论见 RESULTS.md，逐靶表见 per_target.tsv。所有结构数据仅限已指定公开名单，未经许可不得混入封存评测。训练和开发库均以 §49 冻结清单为准。不能根据 v2 在这部分结构的分数推断其时间盲测性能。

## 审计路径

1. 在本目录以 sha256sum -c --quiet SHA256SUMS 检查归档。重放应从空白的同层目录开始，复制实际使用的代码和必要只读依赖。仅在当前频道授权范围内重放。脚本按实际目录层级和名称做路径验证，避免在已封存结果中启动。runtime 为处理器缓存，不入档。
2. inventory.py 绑定 15 项的 ordinal 1、assembly 1 和显式序列。family.py 与 declared.py 将 20-mer、编辑距离、题名预警和声明家族 ID 分列。训练语料只认已钉住的 712 个 ID，额外查家族标签只解析这 712 行和本次 15 行。按 init.lock 及 engine.sha256 审计生成后的 foldbench_inputs.json 与只含序列的 GPU 主机。
3. 序列推理经 gpu1.sh 调用 run_foldbench.py v2 gpu1a。先核主机状态、GPU 1 <500 MiB、无其他计算进程、无 Stage 1 DDP。另一次启动前也要重复预检。严禁在已有归档追加轨迹。首份单独的零力与原生重复用于逐位检验，不计入候选。CPU 精修用 audits/c6_w1_audit/monomer_v4.py F，读取本次官方 CIF。每个结果有 200 个扩散输入哈希、原始随机带、置信分数、特征签名及官方写出文件。native.json 固定排序。
4. Vienna 环境执行 blind.py thermo。protenix CPU 环境执行 forward.py rfm，原样导入 §49 模型、阈值和前向。独立锁 blind，再由 lock_j.py 生成 J_2D_shuf。每图为 1 起点无向简单图，real 与 exact.edges 均按 i、j、LW 类别、原概率排列。先看 exact.usable。桶对照与精确图分开，未换过半或非最优解均不具发射资格。wave2.json 记录发射清单和每靶哈希。该数据只证明图层的匹配程度，真正的受力剂量还要看每步位移。
5. annotate79.py 复用 §62 精度、双工具和核验函数。以主模型正占有率、完整碱基端点作为可评分掩码，统一 label_seq_id，保留有向 LW。lDDT30 用 30 Å 范围内不同残基的共有重原子对以及 0.5、1、2、4 Å 阈值。report79.py 同时算 Top1、三种子、逐工具分数。recheck79.py 从原始数组独立重解码并重算 54 个 C1′ RMSD、控制图和 F1。sensitivity.py 单列完整碱基子集与 Probe 反例。依赖包的只读文件指纹见 deps.sha256，交叉文件路径以本目录为起点。
6. 初次 CPU 预备运行的错误日志保留。rfm.log 为导入命名冲突，最终采用 forward.py 和 rfm2.log。compare.log 为输出字典键重复，改由 report79.py 输出表。verify.log 暴露初稿假定全位点碱基完整的问题，recheck79.py 按原评分掩码独立验证并显式断言 8HB8 缺测位点。未改写 GPU 轨迹、优先序、掩码或主阈值。
