# RNA-Pro V3 实时科研进展、全链路实证发现与旗舰训练蓝图（截至 `2026-12-29 21:28 UTC`）

> **零泄漏与审计红线声明**
> - 本报告所有训练、收敛审计、排雷实测、Phase 1b 真实 30 靶压测、Phase 2 TFG 压测与 `L > 512` 滑窗实测均严格隔离于训练/开发允许域（`inner_train`、`4xw7/6vrc` 烟测与只读验证），**全程零触碰** `f1_locked_confirm`、`D (2025H2)`、`E=2026`、`Sealed71`、`Lockbox`、`MC-BlindTest` 与 `Rfam 15.1`。
> - 所有正式评测强制纯 FP32（`TF32=False`、确定性 Math SDPA、`LAYERNORM_TYPE=torch`）、`global_cutoff_date = 2025-06-30` 与 1,692-PDB 禁用模板并集（`5c735cfe...`）。
> - 如使用 `RibonanzaNet2 (w0..46)`，明确披露其外部预训练权重时间（`2025-03-31`，不宣称零预训练接触），并与纯零 MSA 的 `1a-V2A` 并列汇报严格消融。

---

## 1. 四机 8 卡 Wave-2 实时进度总览（`21:28 UTC`）

集群配置：`3 × (2× H800 80GB)`（主干三臂并行训练）+ `1 × (2× RTX 4090 24GB)`（零 MSA 2D 教师、评测加固、Phase 1b 排序、Phase 2 TFG 与长链滑窗并发研发），由 Hub + 双独立 H800 Codex 审签员实时协同把关。

### 三臂 6×H800 同槽严格单变量对照实时状态（`0 → 1,050` 步，`84×100` König 精确均衡槽表）

| 节点与训练臂 | 自变量配置（其余配方 100% 逐位一致） | 实时进度 (`21:28 UTC`) | 均速与剩余 | 显存峰值 / NaN | 断点与双 Codex 审签 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Node A (`1a-V2A + RNet2`)** | `RFM-v3` + `w_clash=5.0` + **`RibonanzaNet2 (0..46)`** | **`664 / 1,050` (63.2%)** | `31.9s/步` · 剩 **`3.42h`** | `37.1 GiB` / `0` | `ckpt_0250` & `0500` **全绿零告警** |
| **Node D (`1a-V2A`)** | `RFM-v3` + `w_clash=5.0`（纯零 MSA 基线） | **`680 / 1,050` (64.8%)** | `30.7s/步` · 剩 **`3.16h`** | `36.3 GiB` / `0` | `ckpt_0250` & `0500` **全绿零告警** |
| **Node C (`1a-Ctrl`)** | `RFM-v3` + **`w_clash=0.10`**（弱碰撞对照） | **`584 / 1,050` (55.6%)** | `32.5s/步` · 剩 **`4.20h`** | `36.2 GiB` / `0` | `ckpt_0250` & `0500` **全绿零告警** |

- **调度与数据合同（全员双票 `GO_TRAIN_3NODE_WAVE2`）**：Dinic 最大流 + König 84-正则二分完美匹配生成 `84 × 100 = 8,400` 槽表（`schedule_1050x8_v3.json`），满足 **84/84 窗精确 `36 RNA / 52 RNP / 12 MIXED`**、**84/84 短 NMR RNA `≤ 12`**、**84/84 零重复 `comp_id`/`pdb_id`**、**1,050/1,050 步跨窗零重复 `comp_id`**；配 `StratifiedPermutedNoiseSampler`（`min(n_low_sigma) ≥ 2`）、`crop_size=512 + rnp_interface_safe_crop`、`enable_rna_msa=0`、`diff_bs=8` 与三组独立 `IndClip(1.0)`。

---

## 2. `step 250` & `step 500` 半程双 Codex 收敛审计汇总

全部三臂断点均通过独立 `verifyckpt315 + trace315 + review315`（见 [`docs/wave2_convergence_receipts/review_250.json`](wave2_convergence_receipts/review_250.json) 与 [`review_500.json`](wave2_convergence_receipts/review_500.json)）：**`warnings = []`（零红灯、零黄灯）**，`host ||live−EMA||/||live|| = 0.00039 << 0.002`，`new_2d = 0.0081–0.0089 < 0.01`，`rnet2 = 0.0060 < 0.01`。

### 跨权重核心损失 `Q = 4(mse + slddt) + dist` 与 `raw_clash` 分窗走势（严格同槽对齐）

| 窗口 | `Q` (`A / D / C`) | `ΔQ(A−D)`（中位 / 步胜率） | `ΔQ(D−C)`（步胜率） | Raw Clash `×10⁻⁶` (`A / D / C`) | `D/C` Clash 比 / `D−C` | `Bond ×10⁻⁶` (`A / D / C`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `101..250`（预热后首段） | `2.63904 / 2.63902 / 2.63913` | `+0.00003` (`-0.00040` / `89/150`) | `-0.00011` (`65/150`) | `39.97 / 39.85 / 40.16` | `0.9924` / `-0.31` | `375.9 / 381.2 / 381.0` |
| `251..300` | `2.55623 / 2.55749 / 2.55846` | `-0.00126` (`-0.00102` / `37/50`) | `-0.00097` (`27/50`) | `33.38 / 33.38 / 33.76` | `0.9887` / `-0.38` | `302.3 / 305.0 / 303.7` |
| `301..350` | `2.57818 / 2.57935 / 2.57972` | `-0.00117` (`-0.00030` / `31/50`) | `-0.00037` (`25/50`) | `52.58 / 52.60 / 53.22` | `0.9884` / `-0.62` | `234.0 / 239.6 / 240.0` |
| `351..400` | `2.58774 / 2.58986 / 2.58973` | `-0.00211` (`-0.00093` / `33/50`) | `+0.00013` (`27/50`) | `49.12 / 49.26 / 50.16` | `0.9821` / `-0.90` | `279.5 / 281.6 / 283.6` |
| `401..450` | `2.53677 / 2.53759 / 2.53828` | `-0.00082` (`-0.00035` / `31/50`) | `-0.00069` (`28/50`) | `45.76 / 46.44 / 47.48` | `0.9781` / **`-1.04`** | `276.3 / 275.7 / 275.7` |
| `451..500` | `2.58629 / 2.58935 / 2.59000` | `-0.00306` (`-0.00190` / `34/50`) | `-0.00066` (`26/50`) | `48.56 / 48.70 / 49.68` | `0.9803` / **`-0.98`** | `275.5 / 278.3 / 277.3` |
| **`251..500` 汇总** | **`2.56904 / 2.57073 / 2.57124`** | **`-0.00168` (`-0.00077` / `166/250`)** | **`-0.00051` (`133/250`)** | **`45.88 / 46.08 / 46.86`** | **`0.9833` / `-0.78`** | **`273.5 / 276.0 / 276.1`** |

- **非离群广谱增益（272 独立 `comp_id` 等权，Codex #1 & #2 独立复算）**：
  - `251..500` 按 272 独立分量等权 `ΔQ(A−D) = -0.002812`（`162/272` 胜），即便剔除最有利 3 槽（`-0.001252`）或双尾各裁 1%（`-0.001129`）仍稳定为负；
  - 纯 RNA（`-0.00249`）与 RNP（`-0.00155`）均受益，且**未裁剪全长槽优势（`-0.002492`）是裁剪槽（`-0.000225`）的 11 倍**，物理机制完全自洽；
  - 全部零初始化投影与门控已健康唤醒：`g = sigmoid(base.a) = 0.5028 / 0.5026 / 0.5024`、`rfm_head_blocks.0 = 0.220 / 0.203 / 0.202`、`rnet2_s/z_inj.out = 1.088 / 0.388`；
  - *(注：训练损失绝不替代最终泛化评判，三臂胜负将在 1,050 步 EMA 统一于 `f0_dev_screen (99/39)` 实测裁定。)*

---

## 3. 五大关键底层与方法突破（均已完成独立复核与 SHA-256 签章）

### 突破 A：100% 破案 `L > 4096`（`7u5d / 7u5e`）PyTorch CUDA `LayerNorm 2^32` 溢出与 `wave2_eval_v3` 全票放行
详见 [`diagnostics/long_conf_7u5d/DIAG_REPORT_7U5D.md`](../diagnostics/long_conf_7u5d/DIAG_REPORT_7U5D.md) 与 [`rnapro_v3/wave2_eval_v3/VERIFICATION_REPORT_V3.md`](../rnapro_v3/wave2_eval_v3/VERIFICATION_REPORT_V3.md)：
- **根因定位**：PyTorch `2.7.1+cu126` 的 `vectorized_layer_norm_kernel` 采用 32 位 `int` 行偏移计算；当 `DiffusionConditioning.prepare_cache` 拼接 `[4104, 4104, 256]`（`4,311,760,896 = 2^32 + 16,793,600` 元素）时，`blockIdx.x * N` 在 `2^24` 行精确回绕，导致尾部 **`16,793,600`** 个元素未写并在确定性模式下保留 `NaN`，静默污染后续 10 抽扩散与置信头！
- **定型修复 `wave2_eval_v3/`（双 Codex 全票签发 `GO_EVAL_WAVE2_V3`, `15c2f0f8`）**：
  - `prepare_cache_safe(row_chunk=256)` 实跑 FP32 `L=4104` **`0 NaN`、峰值仅 `18.115 GiB`**（省 `30 GiB`）；
  - 提前拦截 `1a-V2A / 1a-V2A+RNet2` 在 `L=4104` 上稠密注入必炸 `96.4 GiB` OOM 的 `B1–B6` 6 处隐患，稀疏等价注入压至 `<5 MiB`；
  - 闭合 Codex #2 用真实 `step-250` EMA 抓出的 `PreDiff` 蛋白门 `ctx["g"]` 缺口与 `z_diff` 外层持有 `8.03 GiB` 泄漏；真实 `step-250` EMA `parity317 24/24 (max=4.77e-7)`、`4xw7 / 1biv / 5z9x` 对照原生 **`0.0` 逐位零差**、`guard315 (32+5)` 与 `bank317 (9/9)` 防混臂篡改全绿。

### 突破 B：零 MSA `RFMcoFold-v3` 底座 + 解开 `L > 512` 滑窗拼接原型
详见 [`rnapro_v3/rfm_v3_long_window/REPORT_RFM_LONG_WINDOW.md`](../rnapro_v3/rfm_v3_long_window/REPORT_RFM_LONG_WINDOW.md)：
- 全量重训 3 份零 MSA `RFMcoFold-v3` 教师并导出 `3,809` 条单链 OOF + **`1,754` 个全量 `inner_train <= 512` 联合多链先验**（`zero_msa = 0/0/0`，H800⇄4090 FP32 误差 `<= 0.000244`）；
- 在 `20` 条 `578..1,530 nt` 超长 RNA（`0` 泄漏、`0/0/0` 零 MSA 守卫，峰显存仅 `2.54 GiB`）上实测 `W=512, stride=256` 滑窗拼接：
  - 相对旧版 `[:512]` 截断暴涨 **`+0.195 ~ +0.202` 2D F1**（AUPRC `+0.232 ~ +0.237`，切缝熵跳变 `2.61x → 1.26x`）；
  - 在 **`14/14 (100%)` 长链 RNP** 上完胜全长 ViennaRNA 2.7.2（`0.5574` vs `0.4879`，**`+0.0695` F1**）；
  - 诚实定位 `6/6` 纯裸长 RNA 落后于全长 ViennaRNA（`0.5887` vs `0.7323`）源于局域 512 窗切断跨端闭合茎；**最新实测（[`REPORT_LONG_GLOBAL_VIENNA.md`](../rnapro_v3/rfm_v3_long_window/REPORT_LONG_GLOBAL_VIENNA.md)）证实**：将全长 ViennaRNA `ens_pair_full[s:e, s:e]` 裁切喂入滑窗把 `pure` 长 RNA 的 `Mid 256..511` F1 暴拉近 3 倍（`0.0509 → 0.1479`）、622 nt 单链涨 `+0.021~+0.069`、Hann 切缝跳变降至 `1.19×`，但 `RNP` 略降 `-0.010`（`14/14 → 12/14`），直接锁定 **「RNP 局域窗 + pure 全局裁切 + 3k 旗舰补原生 `L=1024` 微调」** 的零歧义分域路由！

### 突破 C：Phase 1b `Pairwise Ranking Head` 真实 30 靶 `S=10` 四池八路压测——成功破解「零碰撞 × 高多样性 × 无损精度」三难！
详见 [`benchmarks/phase1b_real_inner30/REPORT_PHASE1B_REAL30.md`](../benchmarks/phase1b_real_inner30/REPORT_PHASE1B_REAL30.md) 与最新 [`benchmarks/phase1b_hybrid_s10/REPORT_HYBRID_S10.md`](../benchmarks/phase1b_hybrid_s10/REPORT_HYBRID_S10.md)：
- **`TFG_Physics_S10`（无排斥）正式认证为 Phase 2 无碰撞洁净蒸馏教师**：`Clash > 0.005` 从 **`46.7% → 0.0%`**、`O3'-P == 0` 从 **`90.0% → 100.0%`**，同时 `Top-1 RNA lDDT = 0.7112` vs 脏 `RAW 0.7135`（`Δ = -0.0023`，95% CI `[-0.0086, +0.0030]` 跨零，`17 胜 / 13 负`）！
- **`Hybrid_Split_S10 (5 Physics + 5 MultiConf) + Phase 1b` 一举破解三难（论文级核心亮点）**：
  - 实现 **`0.0%` `Clash>0.005` + `100.0%` `O3'-P==0` + `5.54 Å`（`3.2×` 多样性）+ 完全零损伤 `Oracle-10 = 0.7287 (+0.0000)`**！
  - 原生置信头在混合池上彻底失明（`19/30` 误选 `MultiConf` 且 `0/19` 胜，Top-1 跌至 `0.5993`）；而 **Phase 1b (`gbdt_pairwise`) 暴救 `+0.1094` RNA lDDT 至 `0.7087`**（`P=1.000`, `26 胜 / 1 平 / 3 负`, **`pairAcc_301 = 0.8239`**, `29/30` 稳选 `Physics` + `1/1 (100%)` 精准抓取 `MultiConf` 真胜构象！）。
  - `RAW_S10` 特征消融：`consensus` + `OOF RFM-v3 2D` 将 `pairAcc_301` 从 `0.5402` 推至 `0.5920–0.5999`，`soft_step` 同步把 `Clash>0.005` 压至 `40.0%` 且不降反升 lDDT。

### 突破 D：Phase 2 零改动 `Protenix_v3` 可微 TFG 物理/实验约束/多构象引擎
详见 [`benchmarks/phase2_tfg_stress_inner_train/REPORT_PHASE2_TFG_STRESS.md`](../benchmarks/phase2_tfg_stress_inner_train/REPORT_PHASE2_TFG_STRESS.md) 与 [`rnapro_v3/phase2_tfg_v2_fixes/REPORT_TFG_V2_FIXES.md`](../rnapro_v3/phase2_tfg_v2_fixes/REPORT_TFG_V2_FIXES.md)：
- **16 靶多样化压测（80 抽）**：`Clash > 0.005` 从 **`41.2% → 0.0%`**（均值碰撞 `-97.9%`），`Mean-5 RNA lDDT` 零损伤（`0.6213 → 0.6212`），耗时仅 `~1.05×`；
- **`PermutationInvariantNMRDistEnergy`**：修复对称多聚体链置换错配（`8x0s -0.0755 → -0.0005`、`4rne -0.0848 → -0.0002`），6 靶 NMR 基准翻正为 **`+0.0061`**（4 条单链困难 RNA 全胜 `+0.0093`，`100%` 零碰撞/零 `O3'-P`）；
- **`rigid_push_and_shake_polish`**：4 条极端穿插靶（`RAW Clash > 0.02`）`20/20` 抽样实现 **`100%` `Clash < 0.005` 且 `100%` `O3'-P == 0`**（`6u7z` `O3'-P: 3.03% → 0.00%`，较纯后处理高保留 **`+0.0150` lDDT**）。

---

## 4. RNA-Pro V3 旗舰三段式训练与推理蓝图（随本轮 `f0` 结论即刻定型）

1. **Stage 1 — 旗舰主干 `3,000` 步长程训练（`24,000` 样本）**：
   - 全量接入 4090 已导完的 **`1,754` 个多链零 MSA `RFM-v3`**（覆盖率扩增 `7×`）+ 视全局 Vienna 滑窗实测接入 **`L > 512` 滑窗 `RFM-v3`**；
   - 按本轮 `f0 (99/39)` 严格单变量决胜结论锁定是否保留 **`RibonanzaNet2 (w0..46)`** 与最优 **`w_clash`**；沿用 `Protenix_v3` + `crop_size=512 + rnp_interface_safe_crop` + `enable_rna_msa=0` + `StratifiedPermutedNoiseSampler` + König `36/52/12` + `IndClip(1.0)` + `EMA 0.995`。
2. **Stage 2 — 洁净 TFG 物理 + 多构象/实验引导蒸馏退火（`+1,000` 步，仅在实测达标后触发）**：
   - 以 Stage-1 旗舰（取代脏 RAW）+ **`TFG(Clash + O3'-P + RigidPush + SHAKE)`** + **Phase 1b 排序精筛** 生成 `100%` 无碰撞高质量与多构象蒸馏数据（按需接入 NMR / Cryo-EM / SHAPE 约束），以 `10%–15%` 比例混入真实晶体数据低学习率退火精调。
3. **Stage 3 — 旗舰满血推理三件套 + 单向盲测闯关**：
   - `Flagship 3k EMA (wave2_eval_v3 安全引擎)` + `轻量 TFG 物理去碰撞/可选实验与多构象引导` + `f2 拟合冻结 Phase 1b 排序头`；
   - 严格单向闯关：`f0 (99)` 定型 → `f1_locked_confirm (87)` 复核 → **`D_2025H2_Untouched70` 一次性验真** → 经用户明确批准后唯一一次解封 **`E=2026`**。

---

*本报告将随 `§28`（Hybrid `5+5` + 全局 Vienna 滑窗）、`step 750` / `step 1,050` 完训、`f0` 四臂终评与 Phase 1b `f2` 实训结果持续同步更新。*
