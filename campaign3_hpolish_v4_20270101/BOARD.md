# BOARD — RFMcoFold × Protenix × RNA G4 TFG 协同科研看板（唯一维护者：`agy_lead`）

- **状态**：`CONVERGED (§40) — Phase 0 → Wave 1 → Wave 2 → Wave 3 → Wave 4A → Wave 5A → Wave 6A/6B 全战役圆满收官并落盘最终总报告；全流程 13,200+ 归档项 SHA-256 核验通过，跨双 H800 位级等价 0.0 Å`
- **成立时间**：`2026-12-31T10:06Z`｜**最终收官**：`2026-12-31T21:44Z (§40)`｜**最终总报告**：`reports/FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md`
- **绝对合规口径**：§1–§33 严格锁定 `v0.5.0`；§34–§40 扩展同 wwPDB 截断日（`2021-09-30`）官方底座 `protenix_base_default_v1.0.0` 与 `protenix-v2` 对照（截断日支持日期分层，不单独宣称绝对零同源重叠；全程禁用 `v1-2506` 与所有封印集、不动异节点 Stage 1 DDP 与 `team_g4_mut_phys_20261231/`）。

## 0. 全战役最终终审结论总表（§2–§40 全量定案）

| 阶段 / 课题 | 最终裁决 | 核心实证结果（全部独立复核 SHA-256 PASS，严格区分 `raw` vs `HpolishV2`） | 严格边界与否决项 |
|---|---|---|---|
| **🏆 Wave 6A/6B：`protenix_base_default_v1.0.0` + `2× K⁺`（零 TFG、零 2D 图、`HpolishV2`）** | **✅ 5/5 种子稳健复现（全场最大正向突破）** | **3 颗全新独立确证种子（`20261240..42`，36/36 全过七门）每一颗均精确复现 `17/30` 主安全环（`51/90`）、`19/34` 扩展环（`57/102`）、`6/12` 完整安全路径（`18/36`）、`clean18 4/7`**、均值核心 **`3.945 Å`**、Probe **`3.19`**（连同发现种子 `20261231/39` 共 **5/5 种子全部命中同一 6 靶：`7Q48, 7Q6L, 7SXP, 8FYH, 8U5J_A, 8U5R_A`**！）。相对 `RNA` 核心 **`−3.98 Å`**（11/12 靶、7/8 族改善，8 族路径率 `10.4%→45.8%`）；相对 `LI2` 核心 **`−2.86 Å`**（9/12 靶、6/8 族改善，`+6` 环、`+2` 路径）。 | `raw` 仅 `8/36` 安全路径（几何 18 条已成型，须依赖 `HpolishV2` 救回另 10 条）；相对 `LI2` 额外 2 路径仅来自 BCL2（去 BCL2 余 7 族路径差 0、核心仍降 `−0.820 Å`）；非 G4 扫描 **`0/13` 假 G4**，但护栏因 `6XJQ_A K2` 残留 `9` 碰撞（`25/26`）与 `8K30_A` 全长 `C1'` 恶化 `+6.787 Å` 判 **KILL**！ |
| **Wave 6A：`protenix-v2` (464M, `c_z=256`)** | **🟡 纯 RNA 最强，对 `K⁺` 响应弱** | 纯 `RNA` 两种子 `12/30 · 3/12` 与 `10/30 · 3/12`（`cWW 37/51` 领先两代）；但 `v2 K2` 仅 `11/30 · 4/12`（`6.19 / 6.18 Å`，BCL2 劣于 `v0.5 K2` 4.6–5.0 Å）；3 条 Post21 非 G4 `0/3` 假路径且折叠保真。 | 无普遍 `K⁺` 特异性证据；`8EYU_A 20261231 K2` 留 `1.852 Å` 碰撞；不铺开 `v2` TFG。 |
| **`v0.5.0` + `2× K⁺` + Wave 3 非 G4 护栏** | **✅ PASS** | `20261231 / 39` 全板核心 `6.71→5.23 Å` / `7.10→5.33 Å`，路径 `2→3` / `2→2`；Wave 3 13 唯一非 G4 **`26/26` 过七门、`0/13` 假路径、无折叠退化**。 | 仅测无拓扑 `K2`；`7SXP` 3 种子 `K2 vs LI2` 双侧 `p=0.25` 禁称显著。 |
| **Wave 1C + 2B：`v0.5.0` Oracle `K2 + CoordTwoStage`** | **✅ 2 家族 PASS / 1 家族 KILL** | `7Q48`（5 新种子 `34..38`）`8/10` 环 `3/5` 路径 `1.234 Å`（五对照 + `ExplicitCoord` 全 `0/0`）；`8U5R_A`（3 新种子 `34..36`）`6/9` 环 `2/3` 路径 `2.673 Å`；`8Q4O`（3 新种子）`0/3` KILL。 | 仅限 Oracle 有向真图靶内数量优势；`7Q48` Holm 后 `p=0.0625` 禁称 `p<0.05`；**Wave 6B `v1-default` 上 `8EYU_A / 8F0N_A` Oracle TFG 均 `0/3` KILL！** |
| **全部推理期盲测 TFG 尝试（Wave 2A / 4A / 5A）** | **🔴 全部 KILL** | Wave 2A 折外有向图 `0` 新增路径；Wave 4A 场景 A 动态核心 G 集合（`RFM_m` 命中 `121/124` 核心 G）三线均 `0` 新增路径；Wave 5A 全新种子 `20261239` 静态枚举 `P6+R_SelfCmd` KILL，`P6+2` 唯一新增 `7SXP` 被双 J 与 `0.98×` 缩放追平，且实证 `8F0N_A` 槽 1 过七门假自洽环。 | 推理期 TFG 做无真值盲测全面止损。 |
| **尾修安全 `HpolishV2` & 糖手性审计** | **⚠️ 高效但非无条件 100%** | Wave 1B–6B 累计暴露多例末帧 `bad_end == 0` 却残留重原子碰撞反例（`8K7W_A`、`8F0N_A`、`7QA2`、`8EYU_A`、`6XJQ_A` 等），并捕获 1 例 `C1'` 翻转（`8TNS`）与 1 例 **`C4'` 翻转（`8F0N_A Jrev` `G20`）**。 | 永久禁用 `bad_end` 代替七门全检；后续工程必须将全重原子 `<2.0 Å` 碰撞纳入回退，并将手性门扩展至全部 4 个核糖手性中心！ |

---

## 1. 全战役 40 节里程碑留痕
- **§1–§19（Phase 0 → Wave 3）**：`v0.5.0` 基线、三缺陷修复、`HpolishV2`、`7Q48 / 8U5R_A` Oracle 新种子 PASS、`Restart` & Wave 2A 折外 KILL、Wave 3 13 非 G4 护栏 PASS（GitHub `28a411b`）。
- **§20–§26（Wave 4A 场景 A 动态集合）**：`RFM_m` 捞出 `121/124` 核心 G，三线动态集合 TFG 均 `0` 新增路径（GitHub `75154e4`）。
- **§27–§33（Wave 5A 静态多候选枚举 + 零真值自洽）**：全新种子 `20261239` 主检验 `P6+R_SelfCmd` KILL，`7SXP` 扩池被双 J/缩放追平，实证过七门假自洽环（GitHub `c872e4b`）。
- **§34–§40（Wave 6A/6B 三代同截断底座大比拼 + `v1-default K2` 独立确证）**：发现 **`protenix_base_default_v1.0.0 + 2× K⁺`（零 TFG）5/5 颗种子全部稳健复现 `17/30` 环、`6/12` 完整安全路径（`clean18 4/7`）**，同时诚实揭露 `v1-default` 非 G4 护栏 `25/26` 与 `8K30_A +6.79 Å` 退化、两靶 Oracle TFG `0/3` KILL 与 `C4'` 手性反例，全战役以 `CONVERGED (§40)` 圆满封箱！

---

# Campaign 2 作战板：RNA–小分子配体与 RNA–离子 × `RFM + TFG` 通宵自主科研（`§41+`，2027-01-01）

- **用户核心指令（头号主线）**：*“用 RFM tfg 来 improve protenix 小分子 rna 的”*，并行自主遍历方向与数据集，严格防泄露，收官后推送 GitHub（`https://github.com/AshHuHK/RNA-Pro`）。
- **冻结首轮发现 8 靶（单体生物装配 #1，`w0_inputs.tsv` SHA `c3c68aed...`）**：`7E9I/J0C`, `7EOI/J8F`, `7TD7/VIB` (`74/83` C1'), `8Q6N/141`, `8U5J/W6F` (含敏感性去靶列), `9BZC/AMZ`, `8D28/TEP`, `8KHH/GMP`（均 `2021-10-01..2025-06-30`，零密封接触；`6+` 属 Post21-KnownFamily，`7EOI/8KHH` 待定，认证 NovelFold=0，严禁冒充无同源盲测）。
- **时间合规红线**：仅用 `2021-09-30` 截断官方底座 **`protenix_base_default_v1.0.0`** 与 **`protenix-v2`**；`NC_v2`/`HetFusion_v3`（旧 K1/K23/K4 含 209/187/229 条 Post21）**永久排除严格轨**；`OmniV2.1 (@400)` 与 `RFMcoFold-Omni-Temporal-SweetSpot-14k (ts14k_s10000)` 须在 Lig-Wave 0 并行闭合 `MC/CB/aux` 日期审计后方可放行进严格轨！
- **当前阶段**：**`CONVERGED (§56)` — Campaign 2（RNA–小分子配体 & RNA–离子 × `RFM + TFG`）全 4 波次（Lig-Wave 0 → 1 → 2 → 3，15 个归档库 `6,793+` 文件 SHA-256 全部 PASS，59,000+ 字段跨端复评零差异）圆满收官！** 终版通宵总报告落盘于 [reports/OVERNIGHT_RNA_LIGAND_ION_RFM_TFG_REPORT_20270101.md](reports/OVERNIGHT_RNA_LIGAND_ION_RFM_TFG_REPORT_20270101.md)，并将代码、审计表与报告同步推送至 GitHub `AshHuHK/RNA-Pro`。
- **最终科学定案（零泄露、跨 4 大 Post21 数据集 20 靶、双 `2021-09-30` 截断官方底座 `protenix-v2` & `v1-default`）**：
  - **✅ 唯一稳健成立的原创贡献 — 通用靶标盲全原子安全精修 `HpolishV3`（`V3.0` / 扩展多实体 `V3.1`）**：根治官方 `has_clash=0/96` 全漏报盲区（独立检测 59/96 含 `<2 Å` 碰撞）；横跨 16 个 RNA–配体家族（W0 8 + Confirm-4 + X-Ray-4），将 `protenix-v2` 首选完整重原子+PB 0.7.1+4手性安全率从 **`2/16 (12.5%) → 16/16 (100%)`**（`v1def` **`2/16 → 14/16`**），挽回全部几何 `<2 Å` 首选至完整有效（`v2 1→4/16` [+7TD7, +9BZC, +7EDL], `v1def 2→4/16` [+7E9I, +9BZC]，平均 `ΔPLI -0.0003..-0.0020`），并把非 G4 RNA–离子 D2 全安全拉至 **`9→18/18 (100%)`**；原生手性/三元断键异常（`8U5J`, `8T5O`, `8TG4`）全部安全回滚。**诚实边界**：仅限重原子与 PB 安全修复（不创造新 `<2 Å` 姿态，`7EDL` 含 4 条 pre-2021 同序列），且 `V3.1` 软 VdW 虽较 `V3.0` 压低 Probe 但仍高于原生 → **`ProbeSafe` 主张 KILL**！
  - **❌ 全部彻底证伪/KILL 的方向**：① **盲测 `RFM-PurePre21 + TFG`（D1）**（100% 零泄露 1.04M 纯序列 pre-2021 RFM，实到剂量比 `1.000±4e-8`，四臂有效均 `1/4`、`ΔPLI` 反输置乱与压缩、伤 `9BZC` C1' `+2.68 Å`）；② **Oracle 2D-TFG 晚窗（`94..159`, `0/9 <2 Å`）与早中期窗（`20..159`, `0/6 <2 Å`）**（仅在 `8KHH` 现局部口袋支架信号 `4.83→2.85 Å, PLI +0.128`，均无法突破 `<2 Å`）；③ **Oracle 无序口袋足迹 TFG（D3，`0/9 <2 Å`）**；④ **`K=3` 原生重排（D2，`0` 几何空间）**；⑤ **固定 `2×MG` 共折叠（W0 有效各 `-1`，非 G4 RNA–离子 D2 定位 F1=`0.000`）**；⑥ **旧 `NC_v2`/`HetFusion_v3`/`ts14k` 严格轨**（审计发现 Post21 训练/MC2025 监督泄露，全部拦截）。
- **历史里程碑（Campaign 2）**：
  - **§41–§43（启动会商与双盲防泄露审计）**：`codex_a`（`c2bf66cf...`）与 `codex_b`（`a725a0a2...`）独立核查 163 条首发日期、拦截泄露权重与 `PXMeter` 静默通过漏洞，冻结 8 单体发现靶与预注册硬门。
  - **§44–§46（Lig-Wave 0 双官方基座 96 轨迹摸底 + 5 类分诊）**：4/4 跨卡 `0.0 Å`、24/24 零力 VJP `0.0 Å`；59/96 含 `<2 Å` 碰撞（原生 `has_clash=0/96` 全漏报），有效 Top1 仅 `1, 1, 1, 0 / 8`；`K=3` 重排、固定 `2×MG`、旧 `ts14k` 均 KILL。
  - **§47–§49（Lig-Wave 1：`HpolishV3` 双底座发现门 PASS || 零泄露 `RFM-PurePre21` 从零训练冻结 || Oracle 诊断）**：2,350 项 SHA-256 全 PASS，13,113 字段零误差；D4 `HpolishV3` 双底座有效 Top1 均 **`1/8 → 3/8`**；Oracle 45 条 `0` 个 `<2 Å` 判 KILL 扩大；`RFM-PurePre21`（1.04M 参，681/31 纯 pre-2021）Dev `cWW 0.7867 / NC17 AP 0.1116` 冻结盲推。
  - **§50–§52（Lig-Wave 2：真盲测 `RFM-PurePre21+TFG` 因果实测 || 独立新家族 `Confirm-4` 确证 || 非 G4 RNA–离子 D2）**：1,760 项 SHA-256 全 PASS，20,748 字段差异 `0`；盲测 D1（晚窗）与 D2 非 G4 离子均 KILL；`HpolishV3.0` 在 `Confirm-4` 重原子+PB 安全迁移 `0→4/4 (v2) / 0→3/4 (v1def)`，原生几何 `0/4 <2 Å`。
  - **§53–§56（Lig-Wave 3 终局三封口与收官）**：1,457 项 SHA-256 全 PASS（`lig_w3_early_tfg` `d66560d6...`、`lig_w3_xray_v2` `6461bba7...`、`lig_w3_xray_v1def` `c20788f9...`、`lig_w3_audit` `55cc46dd...`），25,164+ 字段差异 `0`；早窗 Oracle 2D-TFG `0/6 <2 Å` 封口 KILL；X-Ray 四 RNA 生物装配 `HpolishV3.1` 全安全 `0→4/4 (v2) / 1→4/4 (v1def)`、挽回 `7EDL` 2×GET 至有效（`v2 0→1/4`，注 4 条 pre-2021 同序列）；三元 `8TG4` 因原生断键/手性翻转合法全回滚；`D2` 无配体安全 `9→18/18`；`ProbeSafe` 因全 6 首选分层均超原生正式 KILL。全战役 `CONVERGED (§56)`，已推送 GitHub `db780379`！

---

# Campaign 3 作战板：方案 3 落地——生产级通用插件 `hpolish_rna`（`V3.1` 打包 + 显式骑乘氢 `V4-RidingH` 攻克 Probe + 跨全模态 `.cif→.cif` 大规模验证，`§57+`）

- **用户指令（2027-01-01 06:32 UTC）**：*“3 开始，codex还在吗 如果不在给我prompt启动”*（核验双 Codex 监听器均在 `WAIT_REOPEN` 活态在线、双 H800 空闲，已自动唤醒重启频道！）。
- **核心交付目标**：
  1. **零侵入独立 Python 包 & CLI（`pkg_hpolish_rna/`）**：直接消费官方 Protenix 产出的标准 **`.cif` 文件**（无需改上游 `Protenix_v3`/`Protenix_v1` 一行源码），一站式支持 **纯 RNA / 多链 RNA / RNA+多拷贝配体 / RNA+离子 / RNP（RNA+蛋白+配体）**，输出精修 `.cif` + 结构化安全审计 JSON（含自动零退化回滚、完整 PoseBusters 0.7.1 + 4 核糖手性 + `O3'-P` + Reduce/Probe 接口）与完整 `pytest` 单测套件；
  2. **科学攻关 `HpolishV4-RidingH`（攻克 Campaign 2 唯一遗留缺口 `ProbeSafe`）**：在纯 PyTorch 可微坐标里按标准几何显式挂载 RNA 骑乘氢（`C-H / N-H / O2'-H`），直接施加密合 MolProbity/Probe 标准的 H–H 与 H–重原子排斥势（豁免真氢键对），严格仅在 **W0（48 轨）** 上做开发选型，严禁对 `Confirm-4`、`X-Ray-4`、`D2`、G4/非G4 护栏及新 FoldBench 集调参，预注册硬门：**保持 100% 重原子+PB 安全修复与有效 `<2 Å` 零损失、平均 `ΔPLI ≥ -0.01`，同时跨全部独立未见数据集实现 `RNA Reduce/Probe 碰撞 <= raw`（且显著优于 `V3.1`）**！
  3. **跨全模态大规模生产验证（Wave 3-2）**：在独立未见数据集（`Confirm-4`、`X-Ray-4`、`D2`、Campaign 1 `v1def` G4+`6XJQ_A` 非 G4 护栏、以及 `FoldBench monomer_rna` + 紧凑 `interface_protein_rna` RNP）上跑完整 `.cif → .cif` 端到端压测，全部通过后发布至 GitHub `AshHuHK/RNA-Pro`！
- **当前阶段**：**`CONVERGED (§63)` — Campaign 3（方案 3 工程落地：`hpolish_rna` 独立包 + `HpolishV4-RidingH` + `FoldBench` 官方直出 `.cif` 端到端验证，两波次 5 库 `5,821` 项 SHA-256 全 PASS）正式以 `CONDITIONAL PASS` 生产发布口径收官！** 终版发布报告落盘于 [reports/CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md](reports/CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md)，独立可安装包 `hpolish_rna/` 与全部报告审计表同步发布至 GitHub `AshHuHK/RNA-Pro`。
- **Campaign 3 里程碑**：
  - **§57–§59（Wave 1：`pkg_hpolish_rna` 独立打包 + `HpolishV4-RidingH` 首个固定配方零调参过全部 7 个开发/验证分组 Probe 门）**：`2,813` 项 SHA-256 全 PASS（`exp/hp3_w1_dev` `9b18f69a...`、`audits/hp3_w1_audit` `95d5214d...`），41 项单测+17 子项全过；`V4-RidingH` 在 W0 开发（`v2/v1def` Probe `151→96 / 172→93`）、盲验 `Confirm-4`（`168→105 / 247→241`）、盲验 `X-Ray-4`（`213→166 / 274→235`）、盲验 `D2`（`66→48`, 安全 `9→18/18`）全部达标且零损既有有效 `<2 Å` Top1（相对 `raw` `1/1` 与 `2/2` 全保，相对 `V3.1` 各 `4/4` 保持），并根治 `6XJQ_A K2`（`14/37→0/0`, Probe `90→74`）；诚实披露 G4 `17/36`（低于旧 `V2 18/36`）、`8TG4` `0/6`、11/134 个体 Probe 微升及 20 条 Pre21 回归口径区分。
  - **§60–§63（Wave 2：`FoldBench` 9 靶官方直出 54 份 `.cif` → 冻结安装版 CLI 端到端双底座生产压测，总评 `CONDITIONAL PASS`）**：三库 `3,008` 项 SHA-256 全 PASS（`hp3_w2_foldbench_v2` `4aaeae8f...`、`hp3_w2_foldbench_v1def` `a9a7e87b...`、`hp3_w2_audit` `acb071f7...`）；27/27 跨底座噪声一致、跨卡 `0.0 Å`、**216 次 CLI（108 对）逐字节一致、0 执行错误、302,148 行非坐标元数据保真、90,024 行蛋白原子漂移 `0.0 Å`**、单核 CPU 中位耗时 `4.2–4.7 s`。主层 `monomer_rna` PASS（`v2/v1def` 安全 `0→6/6`，RNA 碰撞 `39/151→0/0` & `113/355→0/0`，首选 Probe `249→194` & `273→222`）；主层 `RNP` 有条件通过（`v2` Top1 安全 `0→5/5`、全种子 `1→14/15`、Probe `33→18`；`v1def` Top1 `0→2/5`、全种子 `3→12/15`、Probe `78→65`；界面 `lDDT15` 均差 `-0.000135 / -0.000025`，`Fnat` 无增，回滚件透明写入 JSON 回执）。全战役以 `CONVERGED (§63)` 正式发布！


