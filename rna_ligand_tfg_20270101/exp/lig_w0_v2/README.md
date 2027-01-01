# Lig-Wave 0 · GPU 0 原始推演与时间审计

本目录交接给 §46 独立评测。§44 冻结的输入仅来自 `audits/lig_b43_review/w0_inputs.tsv`，哈希为 `c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868`。盲进程只接受 RNA 序列、给定配体 CCD 身份和预先指定的离子臂。输入名称固定为 rna_ligand，PDB 代码仅用于查表、分组和落盘。输出未读取实验口袋或参考结构，也未计算命中率。9BZC 使用锁定表中 89 nt，§44 的 90 nt 为文字差异。

## 文件与跨卡复现

- `results/<ID>/<seed>/{L0,L0_MG2}/` 存 v2 每组结果。L0 含 RNA 和一个给定配体，L0_MG2 额外加两枚 MG。8 靶使用相同的 20270101、20270102、20270103 三颗种子。未对给定靶使用晶体中观察到的离子数。
- `sentinel_7eoi/` 和 `sentinel_7eoi_v1def/` 分别是两底座 7EOI、20270101 的双成分哨兵。v2 这一对在 results 原样复制一份，仅计一次。v1-default 哨兵不计入 v2 矩阵。
- `raw.npz` 中 xyz 为 [1, N, 3] FP32，单位 Å。其余数组为 atom_name、element、chain_id、res_name、res_id、token。第一个分段为 RNA，第二段为配体，末段为可选的两枚 MG。各段原子数见 meta.json 的 n_rna、n_lig、n_mg。token 为 0 起始索引，res_id 为原生编号。全程只存原始终态，未运行尾修。
- 跨卡比较 raw.npz、raw_conf.json、input.json、features.json、tape.npz 与 steps.json。meta.json 含运行时间与代码路径相关摘要，仅对确定性字段逐项比较。对每个模型、构成和输入独立核验。禁止将不同模型的去噪输入强求相等。ranking_score 只适用于同模型、同靶、同组成之内的排序。
- `src/host_v1.py` 与 `src/host_v2.py` 分别复制自 §38 和 §35 已封存的独立宿主。每次启动只导入一种架构。B 复现应在自己的目录适配设备断言、运行缓存白名单、输出目录以及哨兵范围。先按设备纪律检查，不修改本归档。源代码完整性由每个独立目录自己的清单约束。

## 确定性与等价

两种模型均独立深合并配置，10 循环、200 步、B=1、FP32、确定性算法、Math SDPA、关闭 MSA/RNA MSA/模板/ESM/TF32/AMP。主模型 4,174 个状态张量均逐位核对，冻结且不积累梯度。原生置信头使用未投影的 pairformer 表征，辅助链 PAE 以 FP32 单位权重读出。无局部参考框架的离子链分数可能为 null。ranking_score、pLDDT、PDE 和 PAE 须为有限值。

每对随机带先生成 L0 的全尺寸噪声，以 seed + 100000 的独立生成器补齐 MG 的初始噪声与逐步噪声。原有原子顺序、平移、旋转和时间表均保持一致。L0 全尺寸原生抽样本身就是其共享带。L0_MG2 额外核对完整原生随机流和共享带，后者仅在原生抽样入口注入 401 份高斯张量，旋转复用相同 NumPy 种子。每种流分别运行 200 次全程和 66 次窗口真实零力 VJP。每步输入保留哈希，原生与两次回放终态保留 NPY。正式无引导哨兵再独立回放一次，须与对应共享带原生输入哈希和终点完全一致。

## 复核

在本目录做只读检查。原始宿主与缓存的指纹见 verify/dependencies.sha256。下方 --smoke 复核已落盘清单和对应终态。完整核验在封存前运行，不带 --smoke 时额外核对 50 个输出、25 对随机带、完整 inventory 和两个模型同一哨兵的输入，独占创建 verify/matrix.tsv。脚本仅可在新目录重新生成。CPU 脚本由 verify/cpu.sh 禁用 GPU。

```sh
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c verify/dependencies.sha256
bash verify/cpu.sh recheck.py v2r1 v1defr1 --smoke
```

本机 GPU 调用以工作区根为起点，使用 `bash "$d/work/a02_preflight/gpu0.sh" "$PWD/$d/exp/lig_w0_v2/src/run_lig.py" v2 v2r1`，待 GPU 释放后另做 v1def v1defr1。两次均先运行 hostname 和 nvidia-smi，守卫还检查 Stage 1 DDP、卡 0 占用低于 500 MiB 和无计算 PID。禁止在本封存路径再次运行。

## 本次实测

两个模型的 L0、L0_MG2 原生流、L0_MG2 共享流各做全程和窗口验收，共 12 次最大差均为 0.0 Å，每次 200 步输入分别完全一致。两种模型各 4,174 个检查点状态张量加载与结束均一致。两个模型的同成分哨兵输入、原子布局、特征哈希表和完整随机带一致。验证仅限 GPU 0，GPU 1 复现另由 B 执行。

v2 48 个正式原始终态和 v1-default 2 个额外哨兵均已完成，25 对随机带的 RNA 与配体部分逐字节相同。还在 CPU 独立重建 48 个输入的 7 组原子特征，逐一匹配全部 50 个推演结果的对应哈希。详情见 verify/input_hashes.json、verify/recheck.log 与 verify/matrix.tsv。65 个子清单复核通过。

## 2D 审计结论

`ts14k_lineage_audit/` 重建了 8 份训练与开发清单，共 5,938 条记录。按所有训练和选模标签最晚 2021-09-30 可得这一条件，ts14k_s10000 为 FAIL。主 PDB 和 K23 代表 ID 的时间条件成立。MC 的训练与选模使用标为 2025 年的非 PDB 监督，另有 4 个较晚 K23 别名和 1 个未定别名，CB/aux 证据不全。没有证据证明这 8 个靶点的晶体坐标直接进入训练。8 个 PDB ID 直接命中 0，整链命中 2，精确 20-mer 命中 4，序列命中均来自较早的 RNA 训练池。审计脚本独立重建的 11 个文件一致，85 个来源哈希通过。

`rfm_alternatives/` 核查了 Wave 14/15 的 13 个 temporal 训练任务，均包含辅助流。其范围与时间审计的权重清单重叠，数量不可相加。没有在已核查来源内找到可直接放行的纯 PDB 备选。以上审计仅针对训练谱系。原始配体推演未加载这些 2D 权重。
