# D2 配对原始轨迹

只用全长标准 RNA 序列，固定 RNA 或 RNA 加两枚 Mg。8ITS、7EQJ、8K2Z 各 3 个种子，共 18 条。输入不含参考离子、掩码、位置、链选择或结构。首颗 8ITS 对 RNA、2Mg 原始全尺寸噪声和 2Mg 共享 RNA 前缀噪声各跑全长与窗口零力 VJP。随机带记录在 results。所有完整核对、独立重算、评价限制及结论放在 audits/lig_w2_audit。

核验归档用 sha256sum -c --quiet SHA256SUMS。复现 GPU 原始轨迹只在同层级新目录，从 src 及其哈希清单、ion_inputs.tsv 和 gpu1.sh 开始。先检查 hostname 和 nvidia-smi，GPU 1 未运行作业且占用低于 500 MiB、节点无 Stage 1 DDP 方可启动 bash gpu1.sh src/run_panel.py v2 v2d2a。脚本重复硬件检查且仅暴露 GPU 1。
