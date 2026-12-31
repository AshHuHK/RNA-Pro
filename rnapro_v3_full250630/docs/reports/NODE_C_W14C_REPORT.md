# Node C · C-W1-6 作者交付

**W14c_S2FIX381_1 · 仅隔离调试 · Stage 2 生产 HOLD**

依据 Hub Wave-1 通道 §23。Node C 负责实现与作者回归，独立终审交由 Node 4090、Codex #2。生产禁用名单的交叉复核也留给 Node 4090。未更改上游写档器和前五项冻结产物。本包没有生产训练或评测授权。

## 可复验结论

| 检查 | 结果 | 核验证据 |
|---|---|---|
| 原生 Stage 1 父档 | 两种 Python 模式均加载 3,831 个张量，47 个异常逐项按预期拒绝 | parent/NON_PRODUCTION_DEBUG_native_02_* |
| Node C 原四套件 | 68 + 192 + 235 + 196 = 691，普通与优化模式逐项一致 | regression/w14c_author_regression 与 qa/NON_PRODUCTION_DEBUG_adapter_OPT_01 |
| NEXT377 回归 | 原 121 个 ID 完整保留。扩展后每轨 179/179，含 156 个反例和 CLI 检查 | regression/w14c_author_regression |
| 教师与调度 | 每轨 110/110，含 30 个原案、35 个补充、6 个 CLI、39 个真实包对照。修复原 19 个漏报 | auth/NON_PRODUCTION_DEBUG_report381.json |
| 学生与预取 | 每轨 58/58 及一次真实恢复 CLI 拒绝。含 11 项学生漏报、8 项 worker 对照和四槽实取 | consumer/NON_PRODUCTION_DEBUG_consumer_report.json |
| 在线完整复查 | 普通与 -O 各 26 个实际槽及 11 个专项，29 份输入摘要和 8 个异常首因均一致 | qa/NON_PRODUCTION_DEBUG_optimized26 |
| 外部授权 | 每轨 49 个干净解释器反例，另有 13 个直接评测调用反例，检查首因及实际输出 | parent/NON_PRODUCTION_DEBUG_exec_04_* 与 qa/NON_PRODUCTION_DEBUG_eval_direct_* |
| H800 实际推理 | 6u79，37 个 RNA token，787 个原子，10 轮、5 个样本、200 步，Full6107、RNet2 S-only 与置信头均实收 | parent/NON_PRODUCTION_DEBUG_eval_03* |
| 双卡学生 | 26 槽、3 步、保存第 2 步、重放第 3 步，9 项检查通过。另有逐参数梯度记录 | gpu/NON_PRODUCTION_DEBUG_h800_02_student 与 gpu/NON_PRODUCTION_DEBUG_grad_01_student |

各组有交集，不能累加为独立样本量。四套件的标准入口按其约定在普通 Python 运行，优化模式另用 qa/adapter_optimized.py 直接调用相同四套件并比较结果。15 个 src 模块以及回归工具的 ast.Assert 计数为零。未把上游源码算入此范围。

## 父档与授权

仅认可当前签定的 Stage 1 smoke_ckpt_step_0002 互操作正例。检查外部 SHA256SUMS 和成员集合、metadata 的 step、游标及共享摘要、state.pt、ema_eval.pt、嵌套 contract、宿主、开关、头和休眠桥。恢复后两个 rank 各自重读父档，确认训练参数与 EMA 的 4 个桥张量不变。旧扁平父档和 step 0 均不能进入当前业务命令。授权来自先于候选生成固定的本地调试文件，CLI 必须同时给出固定路径和摘要。历史 W14b 夹具只在兼容性回归中使用。

| 对象 | SHA-256 |
|---|---|
| 调试授权第二版 | c06f2824d1b88e97be8df3246e2a633ef00caa14a6a67852a9ea4395109a1f1f |
| Stage 1 父档 SHA256SUMS | 996a315616f6e260b9335b2586bd1893415c1ea4d89908626fa307a2cf68c59a |
| Stage 1 父档 ema_eval.pt | b8cb28b11e939b7f955c05608a574bcd85231ddabea956848e0be61dc1741aa7 |
| 置信头 | ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd |
| 学生第 2 步 SHA256SUMS | bdf04ce381876c2b1236e8db33d983a172345655d33bf784e23e47af53d0cb65 |
| 学生第 3 步 live | 22a026c63f44a74c95f381db0e88801011a88b601c562c651c809ab86aac4f4e |
| 学生第 3 步 EMA | 6135adaf6833a8176b8d5cf0363b4ec4971cb1961f0c6712280932cb3b51d0ca |

## 样本与拒绝记录

第一批调试名册的 RF00167 入池。XSI 高态有两处非键冲突，DANCE 两态均未过几何门，按原规则整对拒绝。保留第一批授权和运行证据。第二批预先固定四个 W15 DMS 目标，重算同一个 Rfam。ADD71 入池，RNAPZ11、TRNAPH 和 NEIL1 分别因 19、6、1 处非键冲突拒绝。未调阈值或更换种子择优，调度只用第二批。DMS 单态只检验工程消费，不可用于同序列 SHAPE 独立性能比较。

完整读回 8,516 + 1,873 个真实包。三步实际消费 13 个真实 PDB 槽、2 个 1-Hop、9 个 Rfam 和 2 个 TFG。两条 ADD71 槽在无丢弃对照均实取 MSA。正式调试流中槽 5 发生合法在线丢弃，槽 16 实际混排 209 行、原始 RNA 计数 208、非查询 207，RNet2 有效 71。78 次循环核验、42 次有效 S 注入。超过特征长度限制的 3D 样本仍在原计划中。

采用公开日期正向筛查、Q−60 天和自命中核验。19 条链共 69 个实际模板均满足约束。7og4 排程日期为 2021-06-23，原始包和日期记录为 2021-05-05。按较早日期取 2021-03-06 的模板截止线，核过其中 3 条链、12 个模板。未改槽日期。未读取密封盲集或生产禁用名单内容。

## 数值与隔离

双卡基准各步用时 [61.69, 39.15, 42.84] 秒，峰值已分配显存 [28.5, 27.1] GiB，首步包含预取等待。损失依次为 [2.2698020257816216, 2.2014361840411256, 2.3059400295364023]。连续和断点重放的游标、输入、逐槽损失、原始整步损失、裁剪前梯度范数、live 与 EMA 均严格一致。额外独立运行对 3831 个参数按名记录 dtype、形状、空梯度掩码与原始梯度字节摘要。同一 rank 比较本地归约前、归约后裁剪前、优化器输入三个时点，两 rank 比较后两个时点。第 2、3 步均有 3,200 个梯度张量经裁剪发生字节变化。额外取证带来的时间不计入基准。

前两次评测未显式启用确定性算法，坐标最大绝对差 0.000118255615234 Å。定稿入口锁定随机种子、确定性算法、FP32 与注意力后端。两张 H800 独立运行相同 6u79，五条噪声轨迹一致，11/11 个预测数组在原生类型下逐字节相同，坐标最大差 0.0 Å。此结论仅覆盖这一非盲样本与该运行环境。AGY 先前的验收记录对应 receipts/eval02/ 的版本。评测定稿后由 leader_C 使用同一脚本重跑全量双轨，最终记录在 regression/w14c_author_regression/。

原输出检查器未识别调试子目录内 Kalign 的原生文件名，原检查记录保留。另跑真实预取按 rank、文件长度与摘要重建每次 114 对临时文件，其中原始 76 对、重放 38 对。没有无法解释的输出。consumer 的开发轮 real01 捕获到并发新增的文档和报告工具，正式采用静默重跑 real02。早期脚本快照和失败日志仅用于追溯，最终结论以 qa/NON_PRODUCTION_DEBUG_closure.json 及其中列出的正式清单为准。

## 复核入口

在本目录中运行下列只读校验。第一条核全包，第二条检查证据间的依赖和结论，第三条核对原共享盘上的 227 个外部文件。两份各约 7.1 GB 的本地调试断点已纳入全包。其他节点如需复验应使用相同挂载路径。历史生成脚本只供审阅，直接重跑会与已封目录冲突。

```bash
sha256sum --strict --quiet -c SHA256SUMS
python3 -B qa/validate.py
sha256sum --strict --quiet -c qa/external.sha256
```

根清单按本目录为基准。consumer 和 qa/NON_PRODUCTION_DEBUG_optimized26 的清单也从本目录核验。其余子清单从所属目录核验。根清单不含运行环境缓存、中间开发命令、交棒回执和持续更新的通信心跳。GPU 子清单直接覆盖 776 项，另有 4 个大文件通过子目录清单及根清单覆盖。详细输出另见 auth/README.md、consumer/README.md 和 gpu/README.md。

| 子清单 | SHA-256 |
|---|---|
| auth/SHA256SUMS | a6a100e1a86e0196304784abb08f893a1dce6c871c3bc7e5817dcb9e376744a2 |
| consumer/SHA256SUMS | 69dac39e9fd26b337db2de59100516fe930a465e65e61d520e55b2c73b403f12 |
| gpu/SHA256SUMS | 0b34575fdde813898efdd6ab051a4806e36905d12c6940f38fb277efbf51d693 |
| regression/w14c_author_regression/SHA256SUMS | 6909d63bd0fdd6e75b1819195bde5e47f0702464d2b3f95875bb58e89246a3da |
| qa/NON_PRODUCTION_DEBUG_optimized26/SHA256SUMS | 660ae61de49b4d5cc0fd22bc072fa33d61d5160a309483a9e8e5d9c06bcd603c |
| parent/NON_PRODUCTION_DEBUG_eval_03_gpu0/SHA256SUMS | a445e78f332d067b53354949ba8f475a5ca9530b890779b762b83224cb706bc3 |
| parent/NON_PRODUCTION_DEBUG_eval_03_gpu1/SHA256SUMS | 9baecdd20faafa43fe4472be4ee005f1c6f51073bd0cf044417bf8eb01ca8534 |
| gpu/NON_PRODUCTION_DEBUG_h800_02_teachers/SHA256SUMS | eda41f6bfcd544049c04c3252ec3fa0bb7808b0b47e4bd803163f5dcc014553f |
| gpu/NON_PRODUCTION_DEBUG_h800_02_plan/SHA256SUMS | 85665fdec3c4eb79b7aaa0371969579f9e1def585fc0a8d5326a40b5cd82cd1c |
| gpu/NON_PRODUCTION_DEBUG_h800_02_student/SHA256SUMS | 5c4ab7df31c50dfc71d77a87680e85591a579068a119ed74fb372fbfc5ae6cdf |
| gpu/NON_PRODUCTION_DEBUG_grad_01_student/SHA256SUMS | e05b70bf12799a93e1aa183b7ca3edda89c2d8f2921286a8f299026d9428ea17 |
