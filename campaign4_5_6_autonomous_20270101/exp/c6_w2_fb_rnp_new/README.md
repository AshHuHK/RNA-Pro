# §82　FoldBench RNP-Exp 原始预测

本目录保存序列输入、GPU 1 预测、逐步随机带和官方写出。评分、结构对照、复验及所有表格在频道内的 audits/c6_w2_audit。以各目录 SHA256SUMS 的相对路径为准。部署缓存 runtime 不属于交付物。

## 对象和限制

- 先读 PLAN.md、panel.tsv、identity.tsv、panel.lock、locked.time。源为 §59 公开 FoldBench 清单。匿名名称 rx01 至 rx06 仅决定输入次序。面板先定，未凭预测或精修结果筛除任何一轨。
- 8GXB、9AUR、7YGL 均在原 35 个紧凑界面内。按本次筛查与可用范围仅确认三个合适的新族，另从同一 70 项公开库选 8JOZ、8P7B、8SJ7 三个较长界面。六组分别长 158、250、188、370、369、479 个聚合物残基。不能宣称鉴定出 6 个不超过 350 的全新紧凑界面，筛查未证明所有未纳入对象都不可能合格。
- 6 组对既有 fb04 至 fb09 共 36 对，相互 15 对，共 51 对全局蛋白比对。按 §59 的匹配数除以较长全长，最大 0.239437。蛋白标签不同，不能排除远缘同源。8JOZ 和 8P7B 均涉及 tRNA 修饰，另报剔除 8P7B 的敏感性结果。
- 一条蛋白链加一条标准化 RNA 序列。模型输入不含额外装配链、离子、配体、非标准共价键、修饰或实验坐标。9AUR 的桥连及另一抗体链均未建模。8P7B 尾端 84、85 无参考原子，前一可见残基距蛋白超过 55 Å。8SJ7 参考存在备选构象，按占有率优先，平局时优先空白或 A。远端缺位保留在输入，仅从真值掩码排除。相应界面数量与化学上下文不等于完整天然装配。
- 首次预测盲指本次包开发隔离和无精修反馈。面板筛选使用公开结构检查完整性，未排除基座训练接触。请勿把这些数据称为基座训练截止日后的密封数据。

## 校验与复跑

先从目录内执行 `sha256sum -c --quiet SHA256SUMS`。引擎只接收 fb_rnp_exp_inputs.json 的两条序列和预设种子。engine.sha256、src/SHA256SUMS 与 writer.sha256 固定宿主和官方写出源码。两个底座分别是 protenix-v2 与 protenix_base_default_v1.0.0，FP32、单序列、无模板、10 cycles、200 steps、每种子一份。每次 GPU 进程的设备预检和占用见 gpuv2.log 与 gpuv1.log。只用 GPU 1。所有 GPU 复跑均需先在新运行目录中进行相同检查，不允许写回本目录。

sentinel_rx01 为 20270401 重复哨兵，不计正式分母。gpuv2 与 gpuv1 的 gate0 存 full、window、native 原始轨迹核验，verified.json 存正式产物索引。results 以下按底座、rx 序号、种子查找。raw.cif 与 predictions 中的单样本官方文件逐字节一致。pre_cterm.npy 单列官方末端氧坐标修正前的输出。离线独立复核见审计目录 gates.tsv、tapes.tsv 和 fold/verified.json。

curate.log 留存首次预处理漏记 OMU 的失败。修正 OMU 的标准母体 U 后，curate2.log 记录成功策展，随后封存面板并启动推断。首次预处理失败没有产生任何正式预测。
