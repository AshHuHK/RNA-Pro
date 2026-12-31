# C-W1-5　V1-0630 非盲训练内诊断

**NON_PRODUCTION_DEBUG**。仅用于实现核查、推理计时、模板和条件特征审计。此处查询来自已签主训练带，Full 教师也可能见过这些样例。不能由这些分数估计泛化、选点、放行教师或指称同源隔离。EMA@2500 只作预注册的完整性和几何应急体检，唯一默认主端点仍是 EMA@3500。未读取禁用名单、封存材料或盲测面板。

## 已完成的 CPU 验证

- [全量 Full 核验](full6107_check.json) 逐件检查了全部 6,107 个文件，共 8,197,635,137 字节。对齐 freeze02 的原始链身份时按导出程序的 asym_id_int 数值顺序排列，原目录有 24 个组装体的列举顺序不同。每件复验文件 SHA、模型 SHA、温度 1.0、零 MSA 标志、原始链摘要、残基映射和窗口标志，执行原 guard351.check_npz。6,067 个整布局和 40 个贴右滑窗的掩码通过，2,409 个超长组装体保留 3D，未读取其先验。该全量核验不代表在宿主推理中调用过全部样例。
- [面板](diagnostics.json) 固定三例及所有读取的条件文件摘要。[CPU 报告](cpu_check.json) 核对两臂的全长输入、真实 RNA MSA 原始计数、深度特征和逐件模板证据，17 个边界及篡改对照符合预期。条件臂经实际 eval_full 提供器和 S-only 对齐，未读 z。三例均由两个入口分别重建，公共张量 SHA 相同。
- 真机 CPU 用已签原始宿主在 6u79 运行 C1/S1/2 步短程连通性检查，原生和条件 Step-0 各一次。两臂排名、RNA 置信度、坐标字节和所记录的随机状态相同，条件臂 37 个 S 位置实际到达 L308，残差 RMS 为零。此短程样例 36 条 O3′–P 全部越出宽带，不能作为结构质量或 GPU 速度证据。未在 CPU 跑 C10/S5/200，未加载未来的正式训练检查点。
- 宿主 SHA-256 为 `e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611`。原始置信头通过完整 state_dict 的键、形状、dtype、字节流重算得 `ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd`。运行前后复验，逐次前向关闭 TF32。CPU 报告还固定了 94 个实际项目代码来源的 SHA。

| 训练样例 | 类型 | 首次公开 | token | 原子 | MSA 总行 | RNA 非查询行 | 实选蛋白模板 | 条件臂 RFM 有向对 | S 有效位 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6u79 | RNA | 2020-08-26 | 37 | 787 | 3 | 1 | 0 | 1,332 | 37 |
| 7kub | RNA | 2022-06-01 | 60 | 1,278 | 60 | 58 | 0 | 3,540 | 60 |
| 6las | RNP | 2020-01-01 | 175 | 1,962 | 10,419 | 1 | 4 | 2,970 | 55 |

## 审计范围

[local_gate.py](local_gate.py) 固定解释器和只读输入路径，限制项目数据访问和写入。日期以签名 freeze02 目录、PKL 和公共 release_date_cache 三路交叉验证。查询 PKL 和 S 缓存都只解析已验签字节。公共蛋白索引、历史日期和废弃映射以 SHA 锁定，按 357 原串索引和 sourcemap 重算 RNA A3M 的 SHA。蛋白 MSA 和模板候选缓存先通过历史查询和日期白名单选取，再固定动态来源 SHA，重放时在解析字节前强制核验。

评测直接调用 T001BioassemblyFeaturizer，保留蛋白 MSA 和蛋白模板。避开会读取禁用名单的整套训练、评测和预取入口。沿用 StrictCutoffTemplateFeaturizer，显式把输入筛选集合约束为公开日期不晚于 2025-06-30。加载每件候选缓存前再验合法日期、Q−60d、非自身、非废弃。选择后重验每件供体及模板掩码。6las 的上限为 2019-11-02，实际入选 3pgw_A、5mqf_X、4pr6_A、1oia_A，距查询分别 3,290、1,015、7,420、9,466 天。有效原子位置 6,351，RNA 位模板掩码全空，实选越界 0。此结论限定首次公开日、自命中、废弃和指定模板路径，不推断历史坐标修订日期或预训练暴露。

[engine.py](engine.py) 在原装 Protenix.forward 上执行，固定单模型种子、FP32、关闭修复与 MC dropout、标签为空。原生臂使用原宿主，无 RFM、RNet2 或 TBM。条件臂只替换主干调用为 UnifiedFlagshipV3J2Model.forward_trunk 与 refine_pair，使用真实 Full 6,107 绑定、T=1、S-only、原置信头和休眠桥。历史训练文件仅用 AST 选取必要的适配器类，避免导入旧训练入口。两臂共享原生扩散和置信计算。Step-0 初始零输出仅作挂载及一致性检查。各循环记录深度、S 有效位、残差和随机状态摘要。GPU 运行只接受实际指派的单张 H800，输出时延含前向和少量审计开销，模型初始化和每例特征准备分别计时。

先在原生 ranking_score 原值上选最大值，同分取较小抽号。锁定首选后才取本组装体已解析 C1′ 坐标算 30 Å 邻域的按中心 lDDT，另对输入提供的 O3′–P 边统计宽/紧越界。后两项仅供内部检查，不替代第 369 节完整几何和拓扑门。三例样本量很小，含冷启动，单次测量不足以估计稳定吞吐。

## 运行

以下命令都从本目录运行。重放不使用 Python 优化模式。GPU 命令仅供 Leader 排卡后调用。每次采用全新的小写字母、数字或下划线标签。每臂 C10/S5/200，完整保存 3 个目标的 15 个原生候选和排名原值。每个结果目录独立生成并复核 SHA256SUMS。

```bash
sha256sum --strict --quiet -c SHA256SUMS
bash run_w1_5.sh cpu
bash run_w1_5.sh gpu 0 native w1a
bash run_w1_5.sh gpu 1 conditioned_step0 w1a
bash run_w1_5.sh compare w1a w1a conditioned_step0
```

两条 GPU 命令可由 Leader 分别并行调度，也可同卡按顺序执行。比较入口会逐件复验哈希和未舍入首选、公共输入及随机状态。Step-0 要求坐标和排名完全一致，否则比较失败。

以下命令仅在 Hub 外部核签对应检查点之后使用。参数必须是对应 ckpt_step_NNNN/SHA256SUMS 的完整外部批准摘要。入口固定查找 stage1_2gpu_official_20261230/train_stage1_3500，先验 metadata.json、state.pt、ema_eval.pt 及宿主、训练带、休眠桥和 EMA 键、形状、数据类型。只加载校验过的评测 EMA。缺件、摘要错误或条件不全均报错，禁止退回 Step-0。

```bash
bash run_w1_5.sh gpu 0 ema2500 w1b "$APPROVED_2500_SUMS_SHA"
bash run_w1_5.sh compare w1a w1b ema2500
bash run_w1_5.sh gpu 0 ema3500 w1c "$APPROVED_3500_SUMS_SHA"
bash run_w1_5.sh compare w1a w1c ema3500
```

[checks.py](checks.py) 和 [prepare.py](prepare.py) 为初次取证脚本。已签包内不要重写输出。只读重放全量先验可用下方命令，主流程只复验所选目标条件与全量核验证据。

```bash
cd /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1
. ops/env.sh
export CUDA_VISIBLE_DEVICES=''
cd "$E"
"$PY" -B -c 'import checks; checks.scan_full(write=False)'
```
