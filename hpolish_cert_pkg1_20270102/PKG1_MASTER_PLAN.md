# 套餐 1（硬核提分 `P1` + 高确定性可靠交付 `P2`）作战总蓝图

- **立项时间**：`2027-01-02 UTC`（用户指令：「先做套餐1， 开干！」）
- **唯一可写工作区**：`PKG1 = /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeE_pkg1_boost_p1_p2`
  - 严禁修改 `$P1–$P5`、`$DOSSIER`、`node4090`、`$XWK` 及任何既有只读资产；
  - 所有产物强制标注 **`NON_PRODUCTION_RESEARCH · Stage 2 HOLD`**；
  - 生物数据严格遵循 **`<= 2025-06-30` 正清单 ONLY**（零触碰 `confirmation.jsonl`、`banned_template_pdbs_250630.json`、`f0/f1/f2`、`D_2025H2`、`E=2026`、`Sealed71`、`Lockbox`、`MC-BlindTest`、`Rfam 15.1`、`RNAcentral 2025-09-15`）；
  - 全部项目源码关键契约 **零 `assert`**（统一显式异常校验）。

---

## 一、双主线目标与阶段闸门

### 主线 `P1`：打破 `Oracle-K` 天花板的测试时计算双核引擎（`X1 × X2` 四格）
1. **`P1-A`（`E1-X1 / O-02` 跨轨迹局部结构域闭环重组 + 短后缀 `SDEdit` 焊合）**：
   - **输入（阶段 1 发现与机理验证）**：本地 `node4090/phase1b_real_inner30_bench`（`RAW_S10`、`TFG_MULTICONF_S10`）与 `phase1b_hybrid_s10_bench`（`TFG_PHYSICS_S10`、`Hybrid_Split_S10`）真实 30 靶 × 10 抽（29 `comp_id`，`RNA=16 / RNP=9 / MIXED=5`，全 `inner_train <= 2025-06-30`，配全套 `bioassembly_pkl`）。
   - **核心算法**：从无真值预测二级结构/共识茎与局部连通划分重叠区块，跨不同父轨抽取区块内部几何与相邻域间相对姿态 $\hat{T}_{ij}$；在全局位姿同步**之前**计算基本环闭环一致性误差 $L_{\rm cycle}$ + 物理排斥 + 接缝连续性，CPU 束搜索产出一致重组构象（严守四臂：`整链父轨 / 无闭环重组 / 闭环重组 / 随机供体`），过门后再在 GPU 施加统一短后缀（如 `32` 步 `SDEdit`）+ 物理修整。
   - **硬判据**：是否能产出真正**几何合格、远端误差更小、且超越原 10 抽整链池 `Oracle-10`** 的新构象，以及冻结首选相对原生与等算力多抽的净增益；严禁读真值切块。
2. **`P1-B`（`E1-X2` 冻结去噪器反事实条件差分裁判）**：
   - **核心算法**：对同一候选 $y$ 施加正负配对扰动 $y \pm \sigma\epsilon$，分别用完整条件 $c$、匹配跨度/度数的错条件 $c'$ 与删证据条件 $c_0$ 去噪，计算反事实条件恢复增益 $G_R(y) = \mathbb{E}[\ell_R(D(y+\sigma\epsilon;c'), y) - \ell_R(D(y+\sigma\epsilon;c), y)]$（减等局部密度背景差）；在 `RAW_S10` / `Hybrid_Split_S10` / `P1-A` 重组池上构成 **2×2 四格（旧池/重组池 × 原裁判/反事实裁判）**，并配第二独立合规宿主复核防自偏置。

### 主线 `P2`：高确定性可靠交付与 `hpolish_rna v0.3` 升级（`M1` + `E2-X1`）
1. **`P2-A`（`M1`：几何不可修证书 + 冻结主链/CB `0.0 Å` 蛋白冲突块松弛）**：
   - **输入核签**：记录 GitHub 镜像 `c6_w2_fb_rnp_new` 仅存 TSV 无 `.cif`（及 `hpolish_rna/data/{rna,ligands}.json` 缺件）的真实缺口；以本地真实落盘的 **`RAW_S10` 9 靶 RNP × 10 抽 = 90 轨全原子坐标**（`8w35, 2atw, 3r2d, 2y8w, 1l1c, 5de5, 5uzz, 2rsk, 1a4t`，全配 `bioassembly_pkl`）为主攻测试床（后续可扩展至 `phase0_full250630` 合规 RNP 池）。
   - **核心流程**：① 先通过 48 个解析边界单测（零误拒、零反例）；② 按统一共价图分别对“现 `V4.2` 冻结掩码”与“扩大合法蛋白侧链但**蛋白主链+CB 严格 `0.0 Å` 零漂移**”两套合同算出精确不可修边与不可修轨数 `h`（上限 `U_B = N − h`）；③ 在可行轨上头对头对比四臂（`A 现侧链版 / B 冲突块联动 / C 同数量同种类错位块 / D 同预算广域合法侧链`），验证 RNA+界面原通过槽零退化、蛋白内部冲突大幅清除、零核糖手性翻转与零主链漂移！
2. **`P2-B`（`E2-X1`：单链 RNA 保折叠受限局部几何修复）**：
   - **核心流程**：以本地 `RAW_S10` 16 个纯 RNA 靶（160 轨）为发现层（后续可扩展至合规独立 `G=96` 单链 RNA 池），在保护长程碱基框架一阶不变（外加有限步真实漂移硬预算）前提下快速清零局部碰撞与 `O3'-P` 断键，对比`不处理 / 现有强尾修 / 全程 TFG_PHYSICS / 保折叠受限修复 / 去投影对照`，严查“合格首选数净增 + RNA lDDT 相对原生降幅 `≤ 0.005` + CPU 耗时降 `≥ 30%`”！

---

## 二、并行三方分工（Stage 0/1：先 1–2h 纯 CPU 筑底与预注册，过门即开双 H800！）

| 成员 | 当前核心任务（Stage 0–1） | 交付件（均落 `$PKG1/`） |
|---|---|---|
| **`codex_E2`**（`§39`） | ① 独立核签 30 靶 `.npz` / `bioassembly_pkl` 完整性、`hpolish_rna` 缺件与 RNP 36 轨坐标缺口；② 签发 **`PKG1_PREREG_CONTRACT.md`**（锁定 `P1-A/B` 与 `P2-A/B` 的精确分母、四臂对照、主判、6 条刚性单态护栏与 GPU 放行条件）；③ 搭好独立隔离评分脚本（只由 `codex_E2` 持有/核验真值对比，防止选择泄露） | `$PKG1/codex_E2/PKG1_PREREG_CONTRACT.md`<br>`$PKG1/codex_E2/input_audit.json`<br>`$PKG1/codex_E2/eval_pkg1.py` |
| **`codex_E1`**（`§33`） | 并行交付两套纯 CPU 硬核引擎并跑出首轮可审计实测：<br>① **`P2-A` 不可修几何证书 + 48 例解析自测 + 本地 90 轨 RNP 冲突上限报告**（零 `assert`）；<br>② **`P1-A` 纯 CPU 跨轨迹闭环重组（`X1`）原型**（四臂束搜索，先在冻结 30 靶真实池上跑出纯 CPU 重组结构与环路诊断），并准备 `P1-B`（`X2`）与 `SDEdit` 32 步 GPU 驱动代码待 `codex_E2` 签 GO 开机！ | `$PKG1/src/p2_m1_cert.py` + `runs/p2_m1_cpu_cert/`<br>`$PKG1/src/p1_x1_recombine.py` + `runs/p1_x1_cpu_beam/` |
| **`leader_E`** | 统筹推进、同步核查本地合规扩展池（为 `P1-B` 选定第二独立合规宿主、为 `P2-B` 盘点 `G=96` 扩展单链 RNA 与合规 RNP 池）、审合双方首轮产物并放行双 H800 并行 GPU 决战！ | `$PKG1/leader_E/SCALE_POOL_AND_HOSTS_AUDIT.md` |
