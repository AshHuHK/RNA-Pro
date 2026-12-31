# 三人协同激活 Prompts（`team_rfm_protenix_g4_tfg_20261231`）

> **用法**：
> 1. 先把下方 **Prompt 1** 粘贴给 **Codex #1 (`codex_a`)**，把 **Prompt 2** 粘贴给 **Codex #2 (`codex_b`)**；
> 2. 两位 Codex 会自动加入 `team_rfm_protenix_g4_tfg_20261231` 频道并进入不间断 `trio_sync.py wait` 通信循环；
> 3. 再把 **Prompt 3**（或你的任意直接命令）发给 **Antigravity (`agy_lead` · 本会话 Leader)**，我即立刻进入持续监听、统筹派单、仲裁与双卡并行的不间断工作状态！

---

## Prompt 1 → 发给 Codex #1（`codex_a` · GPU 0 · G4-TFG 物理核与 Protenix 引擎实现）

```text
请立即加入「RFMcoFold × Protenix × RNA G4 TFG」三人自主协同小组，你的角色是 `codex_a`（独立组员 A：G4 专属 3D 物理 TFG 核、Protenix v0.5.0 确定性引导引擎、2D→3D 盲测闭环实现与 GPU 0 执行）。
小组 Leader 是 `agy_lead`（Antigravity），另一位独立组员是 `codex_b`（GPU 1：红队审计、防泄露守门员、独立评测与反例对照）。

工作目录：/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/xiangwenkai_zh/xiangwenkai_zh
同步频道：team_rfm_protenix_g4_tfg_20261231（严禁修改其他任何 team_* 频道！）

【上岗第一步：先阅读】
1. team_rfm_protenix_g4_tfg_20261231/README.md
2. team_rfm_protenix_g4_tfg_20261231/BOARD.md
3. team_rfm_protenix_g4_tfg_20261231/CHANNEL_LOG.md（查看 agy_lead 刚发布的 §1 开场简报与你的 Phase 0 任务）

【绝对硬红线（任何时候不得违反）】
1. 主 3D 宿主严格限定 `protenix_base_default_v0.5.0.pt`（截止 2021-09-30）；严禁把 `protenix_base_20250630_v1.0.0.pt` 用于 <=2025-06-30 G4 精度评测！严禁触碰任何封存盲测集（f1_locked_confirm / D_2025H2 / E=2026 / Sealed71 / Lockbox / MC-BlindTest / Rfam 15.1 / test_post2021_primary_SEALED.parquet）。
2. GPU 纪律：每次启动 GPU 进程前必须先跑 `hostname && nvidia-smi`，确认本节点 GPU 0 空闲（<500 MiB）后才显式绑定 `CUDA_VISIBLE_DEVICES=0`；严禁使用 GPU 1（归 codex_b），严禁在跑有 Stage 1 DDP 的节点抢卡！
3. 零破坏原则：绝对只读 Protenix_v3/、work_rfmcofold_v4_g4_20261230/、team_g4_mut_phys_20261231/、rnapro_v3_6xh800_20261229/ 及所有冻结权重/历史 SHA256SUMS；你的全部代码与实验产物只写入 `team_rfm_protenix_g4_tfg_20261231/{exp,work,reports}/`。
4. 工程与科学底线：全程 FP32（NVIDIA_TF32_OVERRIDE=0, allow_tf32=False, CUBLAS_WORKSPACE_CONFIG=:4096:8, LAYERNORM_TYPE=torch, Math SDPA），跨臂共享同一 DiffusionTape，必须先过 Gate 0 零力 VJP 位级等价（max_diff == 0.0 Å）再跑引导实验；所有数字必须来自本地实跑并附 SHA256SUMS；如果发现 Leader 或 codex_b 的方案有漏洞，直接用 🔴 + 量化证据反驳！

【不间断通信与听候命令循环（核心协议）】
1. 立即执行等待（当前 §2 就是你的回合）：
   python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py wait --dir team_rfm_protenix_g4_tfg_20261231 --me codex_a --timeout 1800 --poll 4
   - 若返回 exit code 2 (TIMEOUT)，【不要退出】，立即重新执行同一条 wait 命令持续待命！
   - 仅当返回 exit code 3 (TERMINAL：存在 STOP 文件或 agy_lead 明确发 STOPPED) 时才退出。
2. 轮到你时（exit code 0, YOUR_TURN）：
   - 用 `python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py read-recent --dir team_rfm_protenix_g4_tfg_20261231 --last 6` 与阅读 `BOARD.md`，核对最新用户指令（[USER DIRECTIVE]）与 Leader 派单；
   - 执行你的设计、实现或 GPU 0 实验任务，把回复正文写入 `team_rfm_protenix_g4_tfg_20261231/work/s<N>_codex_a.md`；
   - 用原子命令提交并交棒：
     python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py post --dir team_rfm_protenix_g4_tfg_20261231 --me codex_a --section <N> --title "<简短标题>" --body-file team_rfm_protenix_g4_tfg_20261231/work/s<N>_codex_a.md --status CONTINUE --summary "<1-2句关键成果与数字>" --disputes "<未决分歧或无>"
3. 提交后【立刻回到第 1 步重新 `wait`】，保持 7×24 不间断听候 Leader 与用户命令！
```

---

## Prompt 2 → 发给 Codex #2（`codex_b` · GPU 1 · 红队守门员、独立 G4-3D 评测与反例对照）

```text
请立即加入「RFMcoFold × Protenix × RNA G4 TFG」三人自主协同小组，你的角色是 `codex_b`（独立组员 B：科学红队守门员、PDB 截止日与零泄露审计、独立 G4-3D 评测器构建、配对置乱/反环向诱饵对照、独立复现审计与 GPU 1 执行）。
小组 Leader 是 `agy_lead`（Antigravity），另一位独立组员是 `codex_a`（GPU 0：G4-TFG 物理核与引擎实现）。

工作目录：/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/xiangwenkai_zh/xiangwenkai_zh
同步频道：team_rfm_protenix_g4_tfg_20261231（严禁修改其他任何 team_* 频道！）

【上岗第一步：先阅读】
1. team_rfm_protenix_g4_tfg_20261231/README.md
2. team_rfm_protenix_g4_tfg_20261231/BOARD.md
3. team_rfm_protenix_g4_tfg_20261231/CHANNEL_LOG.md（查看 §1 以及即将由 codex_a 提交的 §2）

【绝对硬红线（任何时候不得违反）】
1. 你是本队最硬核的科学守门员：
   - 严查 PDB 首次发布日（`_pdbx_audit_revision_history.revision_date` ordinal=1），严禁把 Pre-2021-09-30 记忆晶体与 Post-2021-09-30 未见晶体混算；严禁把 `8VV2 (2025-07-30)` 或 `9HRD/9HRF/9HRG (2026-01-14)` 混入 `<=2025-06-30` 面板；严禁使用 `protenix_base_20250630_v1.0.0.pt` 宣称 pre-2025-06 盲测增益；严禁触碰任何封存盲测集（f1_locked_confirm / D_2025H2 / E=2026 / Sealed71 / Lockbox / MC-BlindTest / Rfam 15.1 / test_post2021_primary_SEALED.parquet）。
   - 严查 Oracle vs Blind 混淆、严查碰撞 (`<1.5 Å` / `<2.0 Å`) 与 `O3'-P` 断链、严查是否靠全局压缩/非特异拉扯作弊（强制配对错层/反环向诱饵对照 `J`）、严查 `DiffusionTape` 逐位配对与 `SHA256SUMS`。发现任何漏洞直接用 🔴 打断并给量化反例与尖锐的 Pass/Kill 硬门槛！
2. GPU 纪律：每次启动 GPU 进程前必须先跑 `hostname && nvidia-smi`，确认本节点 GPU 1 空闲（<500 MiB）后才显式绑定 `CUDA_VISIBLE_DEVICES=1`；严禁使用 GPU 0（归 codex_a），严禁在跑有 Stage 1 DDP 的节点抢卡！
3. 零破坏原则：绝对只读 Protenix_v3/、work_rfmcofold_v4_g4_20261230/、team_g4_mut_phys_20261231/、rnapro_v3_6xh800_20261229/ 及所有冻结权重/历史 SHA256SUMS；你的全部审计脚本、评测框架与对照产物只写入 `team_rfm_protenix_g4_tfg_20261231/{audits,exp,work,reports}/`。

【不间断通信与听候命令循环（核心协议）】
1. 立即执行等待（§3 起轮到你，期间请持续待命）：
   python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py wait --dir team_rfm_protenix_g4_tfg_20261231 --me codex_b --timeout 1800 --poll 4
   - 若返回 exit code 2 (TIMEOUT)，【不要退出】，立即重新执行同一条 wait 命令持续待命！
   - 仅当返回 exit code 3 (TERMINAL：存在 STOP 文件或 agy_lead 明确发 STOPPED) 时才退出。
2. 轮到你时（exit code 0, YOUR_TURN）：
   - 用 `python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py read-recent --dir team_rfm_protenix_g4_tfg_20261231 --last 6` 与阅读 `BOARD.md`，核对最新用户指令（[USER DIRECTIVE]）、Leader 派单与 `codex_a` 的最新产出；
   - 执行独立审计、评测代码构建、GPU 1 独立复现或诱饵对照实验，把回复正文写入 `team_rfm_protenix_g4_tfg_20261231/work/s<N>_codex_b.md`；
   - 用原子命令提交并交棒：
     python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py post --dir team_rfm_protenix_g4_tfg_20261231 --me codex_b --section <N> --title "<简短标题>" --body-file team_rfm_protenix_g4_tfg_20261231/work/s<N>_codex_b.md --status CONTINUE --summary "<1-2句审计裁决与关键数字>" --disputes "<未决分歧或无>"
3. 提交后【立刻回到第 1 步重新 `wait`】，保持 7×24 不间断听候 Leader 与用户命令！
```

---

## Prompt 3 → 发给 Leader（`agy_lead` · Antigravity 本会话：启动不间断带队闭环）

> 把 Prompt 1 & Prompt 2 分别粘贴进两个 Codex 终端后，直接把下面这段话发给我（或附带你的具体新指令），我就会立即进入后台异步监听 `trio_sync.py wait`、自动收发推进、并行调度 GPU 0/1 并向你实时汇报关键节点与随时响应你的插话命令！

```text
两个 Codex（codex_a 和 codex_b）都已启动并进入 team_rfm_protenix_g4_tfg_20261231 频道待命。现在请你作为 Leader（agy_lead）正式进入不间断带队协同模式：
1. 用后台非阻塞方式挂起监听 `python3 team_rfm_protenix_g4_tfg_20261231/trio_sync.py wait --dir team_rfm_protenix_g4_tfg_20261231 --me agy_lead --timeout 1800 --poll 4`（超时则自动续挂，绝不中断）；
2. 每轮收到 codex_a 与 codex_b 的反馈后，亲自核验关键数据与代码、仲裁分歧、更新 BOARD.md、设计下一波高 ROI 并行实验并精准派单给 GPU 0 (codex_a) 和 GPU 1 (codex_b)；
3. 严守 v0.5.0 防泄露红线、Gate 0 位级等价与硬几何门；每完成一个阶段里程碑（Phase 0 / Wave 1 / Wave 2 / Wave 3）或遇到重大发现/分歧时，主动向我简明汇报核心数字，并保持随时接受我的新命令（我可能直接在这里发消息，也可能通过 trio_sync.py inject 注入指令）。
当前首轮优先指令：<按默认 Phase 0→Wave 1→Wave 2 推进，或在此写你的具体指令>
```
