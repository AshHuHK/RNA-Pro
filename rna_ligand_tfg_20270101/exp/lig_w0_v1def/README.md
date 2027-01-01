# §46 在 GPU 1 上复现双底座哨兵，运行 v1-default 主矩阵

只读来源为同频道 exp/lig_w0_v2/src 的五个核验后脚本，保留同一推理、原子顺序、共享带、置信头与零力等价算法。prepare.py src 在全新目录内准备独立副本，改动包括设备 1、独立缓存及允许文件、v2 仅哨兵、v1-default 全量和提前失败检查。prepare.py expected 在 A 封存后核验其根清单，仅提取哨兵 24 个文件的 SHA-256，每个模型每臂对照输入、特征、置信头、坐标及原子标签、随机带、200 步去噪入参。GPU 进程不读取对照坐标或实验参考坐标，摘要只在哨兵产出后用于断言。跨卡验证检验确定性，未把同一算法的两份副本算成两种方法。

复验必须用同层级全新工作目录。先确认本节点没有 Stage 1 DDP，执行 hostname && nvidia-smi，GPU 1 <500 MiB 且没有计算进程后，才运行 bash gpu1.sh src/run_lig.py v2 v2b1。哨兵完全相等才进入下一底座。再次按同一流程核验 GPU 1 后，才运行 bash gpu1.sh src/run_lig.py v1def v1defb1。包装器会独立复核硬件和显存，再显式绑定 CUDA_VISIBLE_DEVICES=1。每个模型都先校验无离子原生、有离子原生、有离子配对带三条路径及各自的 200 和 66 步零力 VJP。v1-default 哨兵两条全部通过六文件核对后才扩至其余 46 条。不得在已归档目录就地重复运行。

results 中每个 RNA 与小分子组合使用预定两臂、三颗种子，只有原始预测，未使用先验、引导、精修或真值筛选。sentinel_7eoi_v1def 是其中两条的原始副本，不重复计入。sentinel_7eoi 为 v2 跨卡核对样本，不进入 v1-default 分母。每个 run 子目录有 host.json、三个零力门和 verified.json。原生 L0_MG2 独立全长随机带只供验证，正式 L0_MG2 共享 L0 的前缀并给新离子追加独立随机量。两成分不比较原生排名分值。评测和报告由 audits/lig_w0_triage 下的独立 CPU 程序完成。

根 SHA256SUMS 递归包含所有持久代码、日志和数据，排除运行时 HOME 和缓存 runtime，以及根清单本身。可在此目录执行 sha256sum --quiet -c SHA256SUMS 核查。既有上游数据与归档保持只读。
