# hpolish_cert　Stage 2.5 纯 CPU 交付

NON_PRODUCTION_RESEARCH · Stage 2 HOLD

codex_E1 · 2027-01-02 UTC · GPU 授权与消耗均为 0

**开发面板结论**　重查跨类链内接头后，RNP 冲突块臂从 E2 核准的 v2 几何 50/90 到 v3 预测侧 51/90，首选从 5/9 到 6/9。B 的固定核全面板墙钟在五轮中均低于广域 D。RNA 保折叠两种实现的 160 份提案、最终坐标和评估次数逐项相同。固定 C1′ 略快，当前面板未观察到自由投影提高几何通过数。

**解释范围**　此前报告中 v2 的 53/90、首选 6/9 因漏查跨类聚合接头而高估，正式纠正为 50/90、5/9。此前关于 C 的 5 槽仅冻结部位涉事中有 4 槽原本就缺配，58 个完整激活配对仅需再减 1 槽。早期记录均原样保留。下文新运行只衡量预测端几何 G，不能预判 E2 的新版本参考精度，也不能证明对未见数据的收益。P1-A 停止，P1-B 暂缓。本轮未触碰六哨兵、扩展数据、任何私有评分或真值来源。

## 1　独立 CPU 包

`hpolish_cert/` 只依赖 Python、NumPy 和 SciPy。压缩包 `codex_E1/hpolish_cert.zip` 仅含源码、依赖清单和说明，未携带数据或权重。运行时只接收一个经批准的带完整 SHA-256 和日期的重原子 NPZ，拒绝附加键、对象数组、非有限坐标、越界权限及已有输出目录。精确的拓扑键及 CLI 用法见 README。键数组要求每行 i<j，原子标签须唯一，蛋白侧链授权须有完整合法模板。输入提供者负责证明正清单来源与共价图完整性。

```bash
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
python -O -B -m hpolish_cert --mode selftest
python -O -B -m hpolish_cert.test_cli
```

- 链内 O3′–P 的识别依据为真实聚合物标志、同一链编号、原子名和显式共价边。绝对长度必须在 [1.52,1.70] Å，若跨分子类别则相对 RAW 的改变量还须 ≤0.045 Å。P2-A 在目标、保护和终审中同时处理两条件。P2-B 为保持已签目标不变，仍在旧核中仅拟合 RR 链接，完整链接由外层验收与证书覆盖。
- 证书以 FP32 原值的整数比计算单边上下界、同刚体不变量、双邻加权平方距离界及跨类键改变量界。浮点初筛后必须经过有理数比较，容差 10⁻⁶ Å 内保守记 UNKNOWN。双邻只搜有限权重且首证即停。未举证不表示一定可修。原 48、双邻 80、跨类 10，共 138 个解析例通过。
- 每槽交付原始、保护前、最终坐标及总位移半径，另存资格、回退、时钟、核、机器、入口摘要和不可达证据。提案仅用于审计。CLI 计时包含坐标写盘与回读，不含最后写收据。面板使用专门的完整计时流程。
- 隔离解压后移除项目 PYTHONPATH，从解压目录在 CPU 18 用指定解释器及优化模式调用。接口模拟测试 11 个正例、35 个拒绝案例。额外 12 次已签真实预测单槽调用覆盖两模式共十臂及双邻和长键反例。全部最终坐标与正式第一轮相应槽逐字节一致。未将合成接口回放当成真实运行。

## 2　P2-A v3

正式清单 `runs/p2_m1_cpu_v3/manifest.json` 的 A 是 A42。全冻 A 用 `manifest_sec33.json`。两份各 360 行，B/C/D 共用同一批文件。四格各自的完整清单位于 `factorial_2x2/{v1_mask,v2_mask}/{no_fix,planar_plus_block_rollback}/`。预锁的主格是 v2_mask 加两项修正，正式第一轮输出为该格唯一交付，不重选。

### 绝对门及实物

|臂|单边 U|加入双邻 U|加入跨类 U|交付 G /90|首选 /9|
|---|---:|---:|---:|---:|---:|
|全冻 A|45|44|42|42|6|
|界面 A42|47|46|44|44|6|
|冲突块 B|54|53|51|51|6|
|错位 C|45|44|42|37|5|
|广域 D|54|53|51|51|6|

C 的半径描述拟匹配的许可集合，缺配仍停用并原字节交付，不能据其失败算机制获益。其他各臂的全部未通过槽都有对应不可达证据。此处保留三层证书，后两层为已曝光后的数学补证，不回改第一版预注册界。

2y8w 的两个显式聚合接头跨过一个非标准单元。第二个接头原长过短的三个槽中，零基槽 3 为原首选。B 将其从 1.498587315 Å 修到 1.529925867 Å，变化 0.031338552 Å，两个约束均过。槽 2 与 8 的初距分别为 1.415063158 和 1.374907593 Å，即使加上 0.045 Å 仍不够，保留失败。槽级见 `mixed_links.json`。所有臂采用同一 RNA 核，每槽最多 120 次函数评估，坐标从共同初态计位移。

### 掩码与两项修正的四格回放

两套 B/C 掩码在开跑前已逐槽与原 v1、v2 的许可半径字节比对。v1 按冲突残基开放，v2 只开放实际有合法可动端点的冲突残基。两者各自保留相应 C 配对顺序、匹配签名、块成员和计划行。四格统一采用修正后的链内接头和 C 缺配回 RAW 的规则，因而本试验是受控回放，不能当作历史版本未经修改的复刻。关闭修正时不在目标中约束蛋白平面，走整体回缩。开启时给予平面罚项并在候选比较前只回缩违规蛋白块。两项一起开关，无法单独识别其中一项的贡献。


|掩码|修正|B 激活|C 完整|激活且完整|G 全冻 A / A42 / B / C / D|仅配平激活 B / C|
|---|---|---:|---:|---:|---|---|
|v1|关|81|70|61|42 / 27 / 32 / 36 / 32|19 / 27|
|v1|开|81|70|61|42 / 44 / 51 / 36 / 51|32 / 27|
|v2|关|71|77|58|42 / 27 / 32 / 37 / 32|22 / 27|
|v2|开|71|77|58|42 / 44 / 51 / 37 / 51|35 / 27|

- 固定任一掩码后，开启修正对 B 都是同槽增 19、失 0。固定开关改变掩码时，B 的通过集合无变化，终点字节在关闭、开启两侧分别有 6、5 槽不同。B 通过数的两因素交互为 0。C 的全分母通过数因掩码改变多 1，不能据此将不同配对分母的差异解释成 B 的直接作用。
- v2 主格中 B 相对 A42 增 7、失 0，跨 3 分量。完整激活 58 槽中 B 相对 C 增 8、失 0，跨 3 分量，排除仅冻结部位涉事的 1 槽后结论不变。v1 掩码完整激活 61 槽中 B 相对 C 增 5、失 0，跨 2 分量。两种权限下 B 与 D 的 G 集合都相同。B 相对 A42 的首选未增。
- 所有 1,800 行均由生成端重读，另用独立空间分段扫描和共价门核验 G、冻结字节、总位移及新增违规，零矛盾。B 主格有 4 槽应用保护回缩，RNA 逐字节不动。B 的紧约束键长漂移最大 0.044519 Å、平面高度变化最大 0.038284 Å，RNA 和蛋白侧链位移分别未超过 1.48 和 0.35 Å。无跨版事后拼臂。

### 单核计时

RNP 在 Linux 逻辑核 54、插槽 0 运行，RNA 在逻辑核 67、插槽 1 运行。两者均为单进程单线程，分别检查实际 CPU 编号、单核亲和性、线程库、环境、机器、输入及输出摘要。两任务部分时段在不同物理核并行，未主张操作系统级独占。各臂从首次输入载入到坐标、诊断和摘要完成计时，独立参考评分在外。每臂预热一整轮，五轮交错，第一正式轮为交付。全部重复的坐标及评估次数一致。

|RNP 臂|墙钟中位秒|CPU 中位秒|450 槽合并 P95 秒|
|---|---:|---:|---:|
|全冻 A|8.166|8.089|0.16656|
|A42|9.720|9.657|0.19541|
|B|10.285|10.251|0.24752|
|C|7.440|7.391|0.13223|
|D|12.487|12.437|0.28870|

B/D 每对墙钟比为 0.82781、0.82206、0.82362、0.82772、0.81792，中位 0.82362，五轮总时比 0.82381，CPU 比中位 0.82173。C 含缺配后 0 次求值的槽，不拿其用时宣称加速。RNP 的逐槽证书随臂执行并计时。

## 3　P2-B v2

`runs/p2b_rna_cpu_v2/manifest.json` 保留旧四臂 640 行。新增固定臂在 `manifest_fixed.json` 160 行，合并页 `manifest_all.json` 800 行。三份不能叠加。原始、提案、最终坐标摘要及按各自权限复算的有理数证书在 `codex_E1/proof25_qa/postproof.json`。RNA 面板的独立证书复核在计时后完成，未把该步骤混入任一臂的计时。

- RAW 30/160、首选 1/16，单链 25/120、首选 1/12。StrongTail、B、Fixed_C1、Unproj 均 145/160、14/16，单链 107/120、10/12。四修复臂各 15 槽不可达、21 个精确见证，零矛盾。修复权限下不存在未签死的失败槽。StrongTail 为此前声明的强修复重实现，未与缺失的旧库做等价签发。
- 对同一活动掩码、接触表、变量排列、预算和停止条件，Fixed_C1 直接将 C1′ 变量变化与梯度清零。B 则构造长程距离雅可比并投影。130 个实际执行槽的 733 个活动 C1′ 在完整约束下均无自由度。两臂全部 160 槽的提案、最终坐标和求值次数逐一相等，合计各 2,062 次。16 份 NPZ 逐字节一致。
- 五轮 B/StrongTail 墙钟比中位 0.128623，CPU 比 0.127206。B/Fixed_C1 墙钟比中位 1.025534，CPU 比 1.027410。五轮 B 均比显式固定耗时多。合并 800 槽 P95，StrongTail 0.44175 秒、B 0.09035 秒、Fixed_C1 0.08913 秒、Unproj 0.08701 秒。共享的稀疏求解和早停贡献了时间差，不能把整段提速归给雅可比投影。

### 人工非零零空间诊断

仅在投影矩阵构造时按原序为每个活动点保留 0、1、2 条独立固定锚边，完整的有限步长程硬门始终开启。三组各 160 槽，固定、投影、去投影三臂共 1,440 槽次。原 30 个合格早退槽保留在分母。每组 130 个有自由度的槽，所有 733 个活动点均有足够锚边。

|每点锚边|零空间维数之和|B 平均长程 dRMS Å|相对 Unproj 降/平/升|B 的 G|
|---:|---:|---:|---:|---:|
|0|2199|0.00126539|0/160/0|145|
|1|1466|0.00073638|69/77/14|145|
|2|733|0.00059672|78/77/5|145|

零锚与 Unproj 逐位相同。一锚及两锚降低了部分漂移，均有少数槽变差。相对直接固定，各组均有 83 个槽出现 C1′ 漂移，另 77 槽相同，未多救回任何几何失败。当前数据支持显式固定作为简化对照。人工减少约束不能证明自然稀疏问题中投影具有额外收益。

## 4　审核索引

全部相对 PKG1。RNP 的两份主清单、各格清单及配平情况分列，四格覆盖 1,800 个唯一臂槽。逐臂独立计时的起止与文件摘要在各自的收据内。RNA 的五轮及热身共 30 份收据在原 SHA256SUMS.json 中另有记录。统一索引覆盖源码、包、测试、清单和全部计时收据。

完整 2,005 项索引 `codex_E1/STAGE25_SHA256.json` 包括 RNP 45 份计时及附加回放收据、RNA 30 份计时收据，以及两套运行目录的全部文件。下列为直接入口。

```text
4a5e81a7e224b593c6d428f7ec404716b70681cb691b78cd29fc453a6eab6325  codex_E1/STAGE25_SHA256.json
5783f14a60328241171c56aa5b52af0a4313a46a65c398539d60b7c7b8b6c959  codex_E1/hpolish_cert.zip
0e96bc83343519d8757e1b6c07869f7d4fba88b29c21fc451f9f95ad7acc3d75  codex_E1/standalone25/smoke.json
d42eb286ea9fc4940b75bb48344944e2dfc782734dc015af539628fca52169c3  codex_E1/qa25.json
46c5a2f6bb4c9271553e28cf791aaee0721d31733064780305f17784f8d749af  codex_E1/proof25_qa/postproof.json
537d1f1a85ef4e57d80d5747049258d759d5a71436589abe5920138a998a6536  src/p2_m1_v3.py
7ffa20ef8e952ffa1c9d30cbe14de7ccc98e802da5160f60adb29e5e134607fa  src/p2_v3_seal.py
bf3bef80a5073681dbc9eec6113d3303064ef21d08bf6322ef9922defa0ab069  src/p2b_fold_v2.py
77a94945bf1ae187f0c81419454f273a3d2b25f524b1143f66ce33b74d21cd0a  hpolish_cert/__init__.py
99b870dd8e0437d4bd394fc2402ab7fb9750c4507ad18e3deede8e56f5228cb2  hpolish_cert/__main__.py
2a8f50075321e2b3aa55d8beea881eed043654d0f1fdb3a8fd4016a2788bb205  hpolish_cert/cert.py
ab6f71a88ac59c821c60c8c5ef656d7f6007f9dae37e1e64e79f5c94580b7aac  hpolish_cert/cli.py
cb23050823eff94cd25837fe260f7566c6ee7ca1cc065551ea8100f8236c3a08  hpolish_cert/common.py
cb90e1589187bd0c0a59c60357afb71754d8f964b9100465bdbc464d58b49cfe  hpolish_cert/engine.py
e608f08dac17a8c3401b6853d46136bf63d72c07c79fb07a4ddd55b58b0e1747  hpolish_cert/fold.py
3623a070b5b40d2baf7627ee164fb5173cae8c0faad008149e8815a1b665ec35  hpolish_cert/relax.py
c1ffd0bf896131384af8b476d51853d0502521e6c8fb04153f60869fb16d2d76  hpolish_cert/rnp.py
617e838f7abb2f09ac8f647273e6a5eb214e1833ef77b75241f55c21b8ee2605  hpolish_cert/strong.py
45dd5953fc5605f4448e9eca4fd1c4c13a64d9a31b339b3dd630d6ca88f872a9  hpolish_cert/test_cli.py
93f226b05e6acb5e6934bacabbff4a6c058c51e820a7c8d9b7b1daa68d591b4a  runs/p2_m1_cpu_v3/PRELOCK.json
81149c50e59df10e1c43a3c5f36445ddbbfde626e5b96be8bfee34296567a704  runs/p2_m1_cpu_v3/masks.json
3e5cfa98f0395b85d287b928ddacea21a231322236283c7039c0d224d5463dd2  runs/p2_m1_cpu_v3/tests.json
42e6a33d98d79caff3006fec971a72e7d3933246c8b25e2bf3b4fb1ec2fd9fde  runs/p2_m1_cpu_v3/manifest.json
508e1aa84cd3b272c3123e79307801d0ed8ce475f95863757f585148476db873  runs/p2_m1_cpu_v3/manifest_sec33.json
cf5124a930b6e14d6f23300c49fca0a6d6ebc9d152da52a9ee1adab6b44dc941  runs/p2_m1_cpu_v3/timings.json
a4ed08a37984ee0b5727a0ce9e157854d28e27b6a43be3765406d823421a7745  runs/p2_m1_cpu_v3/summary.json
5e1f7f5508aed7343eed56c443b0f80701f0be7987a11281b0b3fe289de7931b  runs/p2_m1_cpu_v3/mixed_links.json
76400f7cfbabedb4cdc9abfd5eef26d88900e23ef615b32a1d32fd9ab194cee2  runs/p2_m1_cpu_v3/factorial_2x2/v1_mask/no_fix/manifest.json
0857999af55e3b3d5248110c8bd22f05d227832a8e08e906472754a6c696738d  runs/p2_m1_cpu_v3/factorial_2x2/v1_mask/no_fix/manifest_sec33.json
c783b771fd15b9c40922c0f6b077776c688686f1d054a75488a3e3ad5ef501f8  runs/p2_m1_cpu_v3/factorial_2x2/v1_mask/planar_plus_block_rollback/manifest.json
ed4811cf27eb8122a20580c07bc1641ea6e298800b92f0258bfab3a548f402c7  runs/p2_m1_cpu_v3/factorial_2x2/v1_mask/planar_plus_block_rollback/manifest_sec33.json
992b09e8e24af921e9193a883be77891f16527f2e9dbf059e2de6d4ad8ca30ea  runs/p2_m1_cpu_v3/factorial_2x2/v2_mask/no_fix/manifest.json
1b21873ffe8168550aa47b1a442a2b5c05e602386a82c417340c73e34cd400fa  runs/p2_m1_cpu_v3/factorial_2x2/v2_mask/no_fix/manifest_sec33.json
42e6a33d98d79caff3006fec971a72e7d3933246c8b25e2bf3b4fb1ec2fd9fde  runs/p2_m1_cpu_v3/factorial_2x2/v2_mask/planar_plus_block_rollback/manifest.json
508e1aa84cd3b272c3123e79307801d0ed8ce475f95863757f585148476db873  runs/p2_m1_cpu_v3/factorial_2x2/v2_mask/planar_plus_block_rollback/manifest_sec33.json
15a88e045201b49e265d180de53158b0c485531e9872ae00ad91a7b7bf0a3259  runs/p2b_rna_cpu_v2/PRELOCK.json
7e6882122cccb87ea2a3aef408e708c11d9ffe7049f4f57207a93b52b635fb47  runs/p2b_rna_cpu_v2/manifest.json
3b0d63356e2e422914368539434ad542ece0fb25e6f1e63ae9dc20eb203a2432  runs/p2b_rna_cpu_v2/manifest_fixed.json
d77bd16add613739d66720b3f33e7ce8ae5b96abe87a45d894c7e78baa2f00ea  runs/p2b_rna_cpu_v2/manifest_all.json
19bf52b9e207d32992bb1719630c205f98fe0d98bdade2ef00177526c9a281d7  runs/p2b_rna_cpu_v2/summary.json
a8998e5a56762eb528bb8e5e7fc84924a1ef5166b97c5c9bc001a38e08daaf1a  runs/p2b_rna_cpu_v2/SHA256SUMS.json
6bc1368e17a23ecacaee4a54cc42413af0b97c910babbd092ed20f857ec4d682  runs/p2b_rna_cpu_v2/nullspace_diag/summary.json
c52b18f0b833c72489b125d72e28d1ee1f4fdad51291a8b246a7801ee3814182  runs/p2b_rna_cpu_v2/NOTES.md
```
