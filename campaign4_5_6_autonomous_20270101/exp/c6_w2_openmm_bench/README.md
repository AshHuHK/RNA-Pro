# OpenMM 经典物理对照

本目录仅使用原始预测、冻结排名置信和通用化学模板。模型精度评估由独立评测端完成。所有成功与失败均占用原分母。该对照基于真空最小化，未加入隐式溶剂、溶剂离子或第三方小分子参数。

## 单份调用

```bash
bash openmm_cpu.sh input.cif output.cif receipt.json
```

三个路径均按调用方当前目录解析。输出文件与回执不得已存在。接受标准 Protenix 输出的单模型重原子 CIF，每行一个完整 atom_site 原子，全占据，无 altloc 和插入码。仅改写 Cartn_x/y/z，其他字段和原顺序保留。成功退出码 0。参数化失败退出码 2，仅保留 JSON 回执。其他运行错误退出码 1。STOP 或 PAUSE 启动检查退出码 3。调用方若需自有临时区，可先设置 `OPENMM_RUNTIME` 为绝对路径，其 plugins 子目录须为空或仅含指定 CPU 插件链接。
外部复验建议运行 `bash readonly.sh INPUT.cif OUTPUT.cif RECEIPT.json`。包装器将缓存设为回执同目录下的 `.openmm_runtime`，明确拒绝输出到本归档树内。它调用同一锁版 CLI，不改变力场、步数或精度设置。

## 固定方法

- 环境 `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/boltz_design/bin/python`，Python 3.10，OpenMM 8.4.0.post2，NumPy 1.26.3。每轨使用独立冷启动进程。CPU 插件单独加载，仅 CPU 和 Reference 可见。加氢与最小化显式选 CPU，线程 1，DeterministicForces=true。CUDA 设备为空，未选择默认平台。
- CIF 重原子输入、输出均为 FP32。采用 OpenMM 原生 CPU 数值实现，CPU 平台 `supportsDoublePrecision()` 返回 false，无可设置的 Precision 属性。此属性不足以证明所有积分器、优化器和能量累加操作逐项 FP32。每个回执记录平台、运行时属性、XML、坐标和方法指纹。环境关键文件见 `environment.sha256`。
- 原子拓扑按链和残基逐项构建，使用标准键和 OpenMM 的二硫键识别。若首位 RNA 带 OP3，在内部将原 OP3 作为 OL3 现成的 OHE 末端模板并显式连接原首位 P，添加其 HOP3。该方案保留单质子化末端磷酸，不删减任何重原子。原始原子到内部拓扑为一一映射，输出时还原 OP3 所属残基。无额外拟合或理想化重原子。
- 加载 `amber14/protein.ff14SB.xml` 和 `amber14/RNA.OL3.xml`。固定种子 20270101，Modeller.addHydrogens 采用同一力场、pH 7 与 CPU 平台。标准 OL3 和 ff14SB 之外的 CCD 不引入额外模板。构建系统使用 NoCutoff 和 HBonds。所有蛋白、RNA 及可参数化的输入重原子均施加谐和位置约束，势为 ½ k Σᵢ‖rᵢ−rᵢ⁰‖²，k = 10 kcal mol⁻¹ Å⁻² = 4184 kJ mol⁻¹ nm⁻²。蛋白主链在该对照中允许受约束移动。
- 加氢阶段使用原生 Modeller 例程，随后单独运行 LocalEnergyMinimizer，容差 10 kJ mol⁻¹ nm⁻¹，最大迭代参数 200。成功指进程生成有限坐标、重原子身份映射完成且归档通过，未断言收敛到全局最低点或通过外部安全门。若任一步骤失败，记录失败原因为 `param_fail` 或 `crash`，不以原输入回退冒充成功。每份回执的能量是同一系统含谐和约束的最小化前后势能，禁止跨靶比较绝对值。

## 输入、运行与复核

`inputs.tsv` 含 27 份原始 RNA 单体 CIF、30 份原始 RNP CIF 和 8 份 W0 v2 L0 预测。前两类与原始直出字节相同。W0 按 20270101–03 三种子原生 ranking_score 降序、同分小种子，先选 Top1，再以 §58 同一个 .9g 编码函数无损导出。输入来源相对频道根目录，其他输入和输出路径相对本目录。

```bash
sha256sum -c method.sha256
sha256sum -c environment.sha256
bash cpu.sh prepare.py
bash cpu.sh batch.py --jobs 6
bash cpu.sh verify.py
bash cpu.sh batch.py --repeat --jobs 6
bash cpu.sh verify.py --repeat
```

每个命令重入时校验已有完整条目并跳过，未提交条目可恢复。首轮与复跑分别写入 results 和 repeat。跑批以最多 6 个独立单线程 CPU 进程执行。先运行 W0，之后大文件优先。清单的 elapsed_s 是父进程自提交前至检测子进程退出的墙钟时间，包含冷启动、读写、加氢、系统构建与最小化，按约 40 ms 轮询。process_s 是子进程中脚本启动至生成回执前的墙钟时间。minimize_s 仅测最终最小化。因并发共享节点，此处为本机并发下观测值。比较速度时应区分冷启动与内核耗时。失败时间和成功时间分列。

`manifest.tsv` 与 `repeat.tsv` 各含全部 65 条，失败时 output 和 output_sha 为空。`integrity.tsv` 用独立 Gemmi 复核每份成功输出的非坐标元数据和重原子顺序。`timings.tsv`、`timings_repeat.tsv` 分列各组状态及中位耗时。`reproducibility.tsv` 逐条核对状态、失败原因和成功 CIF 字节与最大坐标分量差。临时区 runtime 中冷启动预检不计入面板。
