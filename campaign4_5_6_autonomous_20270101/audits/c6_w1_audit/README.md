# §79 三臂采样独立复验

本目录只写入独立复验结果，不改写原训练库、A 的实验、任何历史清单或旧评测器。冻结判据位于 exp/c6_w1_fb_rfm/PLAN.md 和 exp/c6_w1_tts_v2/PROTOCOL.md。封存后可运行 sha256sum -c --quiet SHA256SUMS。runtime 仅为 CPU 库的缓存和临时文件，不纳入结果。脚本按本频道实际目录结构校验路径，禁止在本归档追加实验。

## 顺序与用途

- cpu.sh 屏蔽 GPU。common.py 限定写入目录、核验哈希并检查停止状态。独立 V4 进程和随机带进程只消费具备完整单次 SHA 的预测。A 目录提交最终 SHA 后，peer79.py 重新核查各条轨迹与本次消费的签名。
- pairing.py 逐行对比 A 的宿主和原始实现，限定设备号替换、eta、gamma、lambda 与 Euler 步幅表达式，另验证主机和采样程序预锁哈希。与原有 W0 的 7EOI、20270101 对比，直接比较 native、full、window 三份数组和 200 步输入哈希。新配置的原生同轨佐证是 A 的注册钩子记录。B 复核原始证据与随机带，未新增独立 GPU 抽样。每个固定靶与种子下，S0、S1、S2 的 6 个带数组逐位比较，同时核输入、原子、特征及 24 个旧默认轨迹的来源。审计输入路径、代码及留存证据不能证明所有训练历史绝对无泄露。
- independent_v4.py A 从 A 的原始 NPZ 独立重建高精度 CIF，重跑原始 §58 发布包，PB 开，Probe 关，固定 CPU 单线程。失败按包内规则原样回退。只用未舍入 ranking_score 和较小种子优先的固定规则。monomer_v4.py F 是单体官方 CIF 入口。v4F.log 记录最初自有目录输出被拦，v4F2.log 为限域放行后的完整结果。
- blind_safety.py 从原始及导出坐标重新计算冻结 §46 物理项与 PoseBusters 0.7.1 全 22 项，独立调用 Reduce 和 Probe。排序不使用参考、Probe 或实验指标。safety79.py 的初次断言在 7E9I、20270101 上把包内总安全错当成单独几何，PB 的 minimum_distance_to_protein 在该次失败。safety2.lock 钉住纠正后的字段比较，几何、完整 PB、立体化学须同时通过。预运行缓存用签名回验，最终又与 A 全量比对。仅当 blind_selection.json、native.json 与 tapes.json 全部就绪，score79.py 才读取实验坐标。
- 实验坐标按公开首发日和文件哈希复核。口袋取距配体重原子 10 Å 内的参考 C1′，使用 proper Kabsch 后按合法配体自同构取最小 RMSD，严格小于 2 Å。每臂 5 轨中任意完整有效是池上限，原生 Top1 和安全过滤 Top1 是两种独立盲策略。全不安全计为未交付。主交付使用 V4。对照为同一选择对应的原始结构，Probe 报冲突数之和及千原子比率，PLI 比较逐轨差值的均值。跨臂采用完全相同的靶和种子。
- pairs.tsv 为每臂每版每靶的十种种子对。cross_arm.tsv 在同靶同种子下比较 S1 或 S2 与 S0。对齐口袋，配体不再单独拟合，SciPy 以 FP64 验证。rollup79.py 额外比较前三颗与全部五颗种子。误差对单一真值的标准差与样本之间的距离分别报告。成因涉及网络条件、采样、数据和评分，不能凭一个离散度断定。
- 复核顺序为先读 gates.tsv、target.tsv、paired_harm.json、pool_by_k.tsv，再核 scores.tsv、pairs.tsv 和 safety 下的逐条 JSON。peer.json 报告与 A 的逐条比较结果。协议、输入和脚本的摘要见各 lock 文件，失败记录与更正均保留。
