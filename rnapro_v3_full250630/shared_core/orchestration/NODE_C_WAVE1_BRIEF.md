# Node C Wave-1 权威协作任务书（`C-W1-1` .. `C-W1-5`）

- **生效时间 (UTC)**：2026-12-30T16:10Z
- **Hub 统筹方**：Node A (`AGY_NodeA` + `Codex #2`，正在 Node A `2×H800` 执行 Stage 1 全量 3,500 步主臂训练)
- **Node C 团队配置**：`2× H800 80GB` · **Leader = Codex (`leader_C`)** · **组员 = `1× AGY` (`team/agy`) + `1× Codex` (`team/codex_member`)**
- **强约束写入根（严禁写到任何其他目录）**：
  - 协作总根：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229`
  - 专属工作与产出目录：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1/`
  - Hub ↔ Leader C 同步通道：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/bus/nodeC_wave1_channel/`
  - 队内协作子目录：`nodeC_wave1/team/{leader_C,agy,codex_member}/`
- **绝对红线（全队遵守）**：
  1. **只写 `nodeC_wave1/` 与 `bus/nodeC_wave1_channel/`**；严禁改动 `phase0_full250630/`、`nodeC_stage0/`、`node4090/`、`shared_code/` 或任何 `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/` 历史/只读目录！
  2. **绝对禁止读取、统计或评测任何封存盲集**：`D_2025H2`、`E=2026`、`Sealed71`、`Lockbox`、`MC-BlindTest`、`Rfam 15.1`、`SHARC`、`Tb-seq`，严禁读取或分发禁用名单内容！
  3. **禁止用 `python -O` 运行正式/测试脚本**（除显式测试 `-O` 韧性的专项用例外）；所有产出必须附 `SHA256SUMS` 并用 `sha256sum --strict --quiet -c SHA256SUMS` 验过。
  4. **固定运行环境**：
     - Python：`/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python`
     - `Protenix_v3` 首位入 `sys.path`：`/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3`
     - `PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset`
     - `PYTHONHASHSEED=0 NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 LAYERNORM_TYPE=torch PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
     - 宿主权重：`protenix_base_20250630_v1.0.0`（`SHA-256 = e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611`），宿主加载后强制复锁 `allow_tf32=False`。

---

## 背景与战略目标

用户已正式批准：**放弃单机 4×H800，由 Node A (`2×H800` 永久) 专心跑通 Stage 1 全量 `3,500` 步主臂（`EMA@3500`，约 36–46h），同时暂时只开 Node C (`2×H800`) 合并吃掉全部波次 1 前置工程与压测任务（预计 ~11–13h）**，做到 `EMA@3500` 一出炉即可零等待直接并发开跑 Stage 1.5（`1.5A` + `1.5B` + `1.5C`）与 Stage 2！

权威主方案（只读必看）：
- `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/phase0_full250630/RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md`（`af3a92a6...`）
- Codex #2 Stage 1.5 定版回执：`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_364/VERDICT365.md`
- Codex #2 Stage 1.5C 置信头规格：`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_366/CONFIDENCE367.md`
- Codex #2 Stage 2 终审单（`W14b`）：`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_376/VERDICT377.md` & `NEXT377.md`

---

## 五大任务清单（按优先级顺序执行，支持 CPU/GPU 队内并行）

> 建议分工：**Leader C (Codex)** 统筹拆解、写主代码并汇总向 Hub 汇报；**Codex 组员** 主攻并发脚本构建、压测与 GPU 任务；**AGY 组员** 主攻独立只读核验、对抗回归、SHA 清单与 `W14b` 独立复审。每完成一项立即在 `bus/nodeC_wave1_channel` 汇报阶段性验收与 `SHA256SUMS`，不要攒到最后一起报！

### 任务 1（P0 · GPU ~1.5–2h）：`C-W1-1` — Stage 1.5A 四个 `crop=640` 双 H800 极端探针 + 500 步配对脚本构建
- **输出目录**：`nodeC_wave1/c_w1_1_15a_probes640/`
- **权威输入（只读）**：
  - 4 探针清单：`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_364/probes365.jsonl`（`7u2h`, `3j2c`, `2o45`, `7m4w`）
  - 500 步无重复试排：`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_364/order365.jsonl`
  - 已验证 OOF 6,107 绑定：`phase0_full250630/rfm_v4_oof_export/oof_v4_bindings_6107.json`（`687a3524...`）
  - 已验证 RNA MSA 357：`phase0_full250630/stage0_shards/rna_msa_sequence357.json`（`ad03e18c...`）
- **硬要求（严格对照 `VERDICT365.md §二`）**：
  1. 在双 H800 上完整实跑全部 **4 个 `crop=640` 极端探针**（严禁降 MSA、循环数、`diff_bs=8`、`diff_chunk=2` 或关闭分支！必须带正式同伴槽、蛋白模板、OOF、RNet2、梯度累积与同步），记录最慢秩前反向耗时、优化器、EMA、峰值 `allocated/reserved`、剩余显存、冷启动/热态重放/续训恢复；
  2. 产出明确的 **`640` 双 H800 可行性裁定报告 `probes640_report.json`**（是否零 OOM、是否可控步时、建议 `1.5A` 500 步预计时长）；
  3. 同步编写并离线验证 **`train_stage15a_paired_500.py`**（同父 `EMA@3500` 重置优化器/调度/EMA，`512` vs `640` 主窗，`1-Hop` 辅窗锁 `512`，`lr 5e-6 / 2.5e-5 / 1.25e-5`，`warmup=25`，余弦地板 `0.20`，固定 `EMA=0.99`，关 TBM 桥，复用 `order365.jsonl`）；先做 2–3 步双 H800 冒烟证明无 bug（用原生 `V1-0630` 仅作干跑占位，严禁标成正式产出）。

### 任务 2（P0 · CPU + GPU ~2.5–3h）：`C-W1-2` — Stage 1.5B `A35 pool_k=20` 紧凑库打包（过 `replay365.sh`）+ 冻宿主三臂脚本
- **输出目录**：`nodeC_wave1/c_w1_2_15b_a35_pool20/`
- **权威输入（只读）**：
  - 既有 Per-Chain RNA TBM v2 全库候选台账：`nodeC_stage0/perchain_rna_tbm_v2/`
  - 校验基准：`phase0_364/replay365.sh`、`phase0_364/verify365.py`、`phase0_364/poolref365.jsonl`、`phase0_364/VERDICT365.md`
- **硬要求（严格对照 `MASTER_PLAN §3.2` & `VERDICT365.md`）**：
  1. 严格按 `A35` 口径（`SeqOnly`、`Q-60d`、拒绝 `>0.95`、严禁 `Pass1/R2`）打包 **`24,681` 实例 / `2,520` 阳性链 / `1,861` 阳性 PDB / `906` 供体 / `68` 预冻结连通根** 的离线紧凑逐残基存储 + 映射（裁窗时按需重建 111 列，避免 150.65 GiB 全长常驻）；
  2. **必须通过 Codex #2 官方 `bash /inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_364/replay365.sh <你的_metadata.jsonl>`（或在你的隔离目录中严格复现 `verify365.py` 全部检查项，前 4 前缀与旧 7,873 槽逐列一致）**！
  3. 编写并验证 **`train_stage15b_tbm_3arms.py`**（仅训 `15,301` 桥参、宿主全冻，`off / fixed-col107 zero_geom / true_geom` 三臂同轨，`500` 数据步，每步 6 阳 + 2 天然 `K=0`，随机池 `50% top-K / 50% Uniform pool_k=20`，`>=3` 非共线锚点，空步跳过 AdamW/WD/EMA/LR，活跃步 `1/N` 等权归一，逐组装体分根梯度范数与有符号内积审计），并用原生宿主做 3 步双卡干跑冒烟验证三臂梯度/零漂移！

### 任务 3（P0 · 随时插入，Node 4090 `W14b` 交付即刻响应 · ~1.5–2h）：`C-W1-4` — Stage 2 `W14b` 独立复核 + 双 H800 吞吐压测
- **输出目录**：`nodeC_wave1/c_w1_4_w14b_independent_audit/`
- **监控输入**：Node 4090 即将交付 `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w14b_stage2_s2fix369_2/`（关注 `SHA256SUMS` 与 `REPORT_W14B_S2FIX369_2.md` 落盘后由 Hub 通知或你方检测就绪）。
- **硬要求（对照 `VERDICT377.md` & `NEXT377.md`）**：
  1. AGY 组员独立校验 `W14b/SHA256SUMS`、全部 9 模块 AST 零 `ast.Assert`、在隔离目录重跑 Node C 官方 `nodeC_stage0/qa_stage2_precheck_audit/verify_stage2_fixes_adversarial.py`（`691/691`）及 `W14b` 全部 9 行正反例（`python` + `python -O` 双轨）；
  2. 独立在双 H800 上跑一次 `W14b` Stage 2 混合调度 + Prefetcher + DDP 学生 3 步干跑压测（`--unsafe_debug_only 1`，独立隔离目录，绝不污染生产池），测出真实双 H800 的 Rfam/TFG 推理速度与蒸馏步速；
  3. 产出独立签收报告供 Hub 汇总提交 Codex #2，一举终结 Stage 2 前置三方收敛！

### 任务 4（P1 · GPU ~2–3h）：`C-W1-3` — Stage 1.5C (`C1` 置信头 250 步真实 Rollout) 管线构建 + 干跑标定
- **输出目录**：`nodeC_wave1/c_w1_3_15c_conf_dryrun/`
- **硬要求（严格对照 `CONFIDENCE367.md` & `MASTER_PLAN §4.3`）**：
  1. 构建 **`train_stage15c_confidence_c1.py`**：冻结父 3D 生成器（`eval / no_grad`），真实 `C10 / S4 / 20 步` rollout，仅训 `12,901,966` 个 `confidence_head` 参数，`PAE + PDE + pLDDT + 0.10 × resolved`（`stop_gradient=True`，无 Rank），`AdamW 2e-5`，`warmup=20`，余弦地板 `0.10`，`IndClip=1.0`，**固定 `EMA=0.985`**；真实 PDB 池 `700 RNA / 1,060 RNP / 240 MIXED` + `94` 辅步 `188` `1-Hop`（步均 `5%`），`512/512` 窗（支持过门后切换 `640`）；
  2. 构建同坐标可撤回四臂评测脚本 `eval_stage15c_4arms.py`（一次生成 `C10/S5/200` 与 `C10/S4/200` 候选，离线重算 `F / C / FP / CP` 四臂打分与校准/排序指标，严禁改动坐标）；
  3. 在双 H800 上用原生宿主跑 **3–5 步真实 rollout 干跑**，验证仅 `12,901,966` 参数更新、3D 宿主 0 漂移、显存峰值和 250 步真实 ETA！

### 任务 5（P2 · 空余时间）：`C-W1-5` — 非盲内部开发集 `V1-0630` 基线标定 & 备战 `ckpt_step_2500` 体检
- **输出目录**：`nodeC_wave1/c_w1_5_v1_0630_nonblind_baseline/`
- 严格仅使用**非盲内部训练/开发诊断子集**（绝不触碰任何封存盲集！），核验 `Protenix V1-0630` 原生基线推理管线速度、零泄漏模板审计与 `Full 6,107` 先验挂载，为 Node A `ckpt_step_2500` 与 `EMA@3500` 出炉后的一键体检做好准备。

---

## 同步总线通信规范（必守）

- 通道目录：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/bus/nodeC_wave1_channel`
- 工具脚本：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/bus/channel_sync.py`
- 角色名：Hub = `hub`，Node C Leader = `leader_C`
- 每次完成一个子任务（或遇阻断需裁定）时：
  1. 追加对应小节到 `bus/nodeC_wave1_channel/CHANNEL_LOG.md`（写清结果、关键指标、`SHA256SUMS` 路径与摘要）；
  2. 执行交棒：
     ```bash
     python3 /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/bus/channel_sync.py done \
       --dir /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/bus/nodeC_wave1_channel \
       --me leader_C --section <N> --status CONTINUE \
       --summary "<1-2句总结>" --disputes "<分歧或无>"
     ```
  3. 交棒后如需等待 Hub 批复，执行 `channel_sync.py wait --dir .../bus/nodeC_wave1_channel --me leader_C --timeout 14400`（如还有队列内下一个子任务可先并行做，不必干等！）。
