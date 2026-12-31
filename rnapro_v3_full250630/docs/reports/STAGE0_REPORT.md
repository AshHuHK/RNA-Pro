# Node C · RNA-Pro V3 Stage 0

截至 2026-12-30 13:53:45 UTC，Node C 已完成 C-S0-1 至 C-S0-8 本轮工单。Hub 已签收[正式训练](ops/section7.md)、[两折导出](ops/section9.md)和[四步压测](ops/section11.md)，[逐链模板](ops/section13.md)已由 Hub 在第 14 节签收。[Full 与新压测回执](ops/section15.md)已由 Hub 第 16 节签收，最后一折由 Node A 导出。[前置审计回执](ops/section17.md)已交给 Hub，[W13 v2 复核](qa_stage2_precheck_audit/receipt_w13/README.md)仍有阻断，等待 Hub 回合。可直接查看[两折先验汇总](rfm_v4_oof_export/summary.json)、[AGY 续岗提示](team/AGY_LISTEN.md)和[小组任务记录](team/leader_C/)。所有本机交付以下均用相对路径，校验和见 [DELIVERABLES.sha256](DELIVERABLES.sha256)。[小组讨论](team/README.md) 与 [Hub 回执 1](ops/section1.md)、[回执 3](ops/section3.md)、[回执 5](ops/section5.md) 可追踪工作分配及交接。

## C-S0-1 标注

RNApolis 0.11.5 与 FR3D 交叉核对使用 32 个 worker。奇数半区 3,581 个白名单 PDB 已全部对账，与偶数半区无交集。首次公开日不晚于 2025-06-30。主脚本退出码 0，耗时 2,703.28 秒，产生 4,530 个投影视图。[主标注](rnapolis_v4/shard_nodeC_odd/annotated_full_assemblies.jsonl) · [所有 ID 的结局](rnapolis_v4/final_rows.jsonl) · [核验报告](rnapolis_v4/final_audit.json) · [原始错误](rnapolis_v4/shard_nodeC_odd/annotation_errors.jsonl)

| 状态 | 全分片 | 布局长 ≤1,500 | 布局长 >1,500 |
|---|---:|---:|---:|
| 标注成功 | 2,925 | 1,870 | 1,055 |
| 无符合原脚本长度门槛的 RNA | 641 | 641 | 0 |
| 仅有磷原子或为空 | 9 | 4 | 5 |
| 模型 1 缺少可用重原子 | 6 | 0 | 6 |
| 合计 | 3,581 | 2,515 | 1,066 |

6 个读取错误对应的 CIF 均通过源哈希复核，823,391 行原子记录的占有率全部为 0。[逐文件归因](team/codex/20261230T081703Z_read_error_6.md)。无效观测保留错误标记，不据此产生阴性标签。成功仅表示注释器执行成功，仍需检查与目录的链映射。

另有 [短链补标与对照](short_rescue/README.md)，仅将原脚本的链长门槛在独立进程内从 11 放宽为 1。757 例中 747 例标注成功，640 例序列多重集完全匹配，其中 563 例原本无合格 RNA，77 例原本仅缺短链。按 Hub 第 4 节意见保留候选作后续评估，未自动并入基线。3D 样本均保留。

## C-S0-2 单残基条件

[716 条增量](rnet2_v4_delta/manifest.json) 在双卡分别重算同 5 条旧缓存、共 10 次逐字节差值为零后写入。679 条整链、37 条贴右双窗，先用 FP32 对重叠位置求和、计数和平均，再转 FP16。窗口位码和掩码明确标出未观测位置。旧 3,805 条按清单核对，增量全部检查。[独立核验](qa_rnet2/validated.json) · [真实装配](qa_rnet2/real_crop_check.json)

[合并目录](rnet2_v4_union743/verification.json) 另含 Hub 生成的 27 条增量。已验证兼容现有 Provider 的 delta_dir，共 743 条，与旧缓存合计 4,548 个唯一键。27 条仅作 CPU 文件与结构核查，未另行推理或核对原序列 N 位置。

[宿主接入说明](rnet2_s_only_unit_check/README.md) · [双卡验收](rnet2_s_only_unit_check/acceptance.json) · [混合微批补测](qa_mixed/mixed_audit.json)。初始输出逐位一致，第一批输出权重梯度范数 0.613353074。全空、单侧活跃、跨进程续步及累积后追加空微批均通过。测试使用真实缓存和独立宿主注入点，完整 3D 宿主训练尚未在本机运行。

## C-S0-3 前置验证

[Fold 1 预览 5 步](_smoke5_rfm_v4_fold1/nodeC_audit.json) 已通过，四项 MSA 计数均为 0，拟合读取 943 个新增与 98 个旧二聚体。最长抽样 160，不能用于推算极限显存。Hub 已更新训练器以支持父链特征切片和恢复。[新版 4→5 步重放](qa_rfm_resume/replay.json) 中，模型、EMA、优化器、CPU 与 CUDA 随机状态逐字节一致，采样器状态与指标一致。

[旧预览清单审计](qa_rnet2/fold1_preview_audit.json) 记录窗口、二聚体和链多重集问题，仅对应当时的预览。Hub 第 4 节确认已采用[贴右窗口参考规则](qa_rfm_windows/README.md)，其余问题须按新冻结清单复核。正式训练请以第 6 节及后续回执为准。

## C-S0-3 正式训练

| 设备 | 折 | 种子 | 训练行 | 清单不同 PDB | 完成步数 | 输出 |
|---|---:|---:|---:|---:|---:|---|
| H800 0 | 1 | 20261232 | 12,890 | 4,649 | 14,000 | [日志](rfm_v4_runs/fold1.log) · [明细](rfm_v4_runs/fold1/updates.jsonl) |
| H800 1 | 2 | 20261233 | 12,639 | 4,349 | 14,000 | [日志](rfm_v4_runs/fold2.log) · [明细](rfm_v4_runs/fold2/updates.jsonl) |

[冻结输入哈希](rfm_v4_runs/inputs.sha256) · [AGY 首批独立核查](team/agy/20261230T083129Z_CS03_first50_sync_audit_PASS.md) · [Codex 采样复算](team/codex/rfm_fold_qa/evidence.json) · [双卡监控日志](rfm_v4_runs/supervise.log)

两卡在首 500 步均出现长度 1,024 的样本，平均步时分别为 0.637 和 0.619 秒，峰值显存 39.51 和 37.55 GiB。两折清单含相同的 4,851 个辅助来源行，这些行无逐行日期字段。PDB 的首次公开日和折号均已对照 8,516 条白名单。按官方种子独立重放与实际样本逐槽对账，每折 28,000 个样本槽分别抽到 3,067 和 3,074 个不同 PDB。该数反映有放回采样，保留量见表格及原始清单。

[折与宿主映射审计](qa_final_folds/candidate_412ecfbab2d6_5085487120df.json) · [跨窗掩码核验](qa_final_folds/reconstructed_windows.json)。Fold 1 和 Fold 2 各自与留出规范序列交集为零。Full 的 41 组标注布局双窗均覆盖所有原位，4,322 条可由另一窗核查的出窗配对全部掩码。以宿主原链和顺序严格比较，40 个宿主长布局的 80 个预期窗中有 34 个与标注窗完全相同。OOF 已依冻结宿主清单重建坐标。新收录的 4v3p 长 5,122，关闭相应长布局特征，保留 3D 样本。

[启动](rfm_v4_runs/start.sh) · [单折验收](rfm_v4_runs/finish.py) · [进度监控](rfm_v4_runs/supervise.py) · [双折交棒](rfm_v4_runs/handoff.py)。验收要求两折均正常退出、步号连续、逐槽采样匹配、损失和梯度有限、四项 MSA 计数全零、八个断点可重载并通过 SHA-256 复验。上述核查全部通过。正式断点的采样器状态已与种子复算结果对比，前三个保存点恢复后的 10 步样本均与实跑一致。正式训练过程中未中断，跨进程逐字节重放模型更新使用的是预览数据。

### 最终指标与复核

| 折 | 训练耗时 | 峰值显存 | 末 100 步平均槽损失 | 梯度范数中位数 | 四项 MSA 计数 | 证据 |
|---|---:|---:|---:|---:|---|---|
| 1 | 2.506 小时 | 39.520 GiB | 0.637240 | 2.08411 | 0 / 0 / 0 / 0 | [核验](rfm_v4_runs/fold1/final_audit.json) · [校验和](rfm_v4_runs/fold1/SHA256SUMS) |
| 2 | 2.451 小时 | 37.598 GiB | 0.676612 | 2.10075 | 0 / 0 / 0 / 0 | [核验](rfm_v4_runs/fold2/final_audit.json) · [校验和](rfm_v4_runs/fold2/SHA256SUMS) |

以上为训练指标。Hub 已锁定 freeze01 和 T=1.0。[AGY 终步独验](team/agy/20261230T110054Z_CS03_milestone_14000_PASS.md) · [采样器核对](qa_live_ckpt/check14000.json) · [AGY 续岗提示](team/AGY_REJOIN.md)

## 宿主导出预检

[宿主请求统计](qa_host_export_precheck/host_export_precheck.json) · [逐键缺口](qa_host_export_precheck/missing.jsonl) · [短链二聚体候选](host_dimer592/README.md) · [CPU 装配复核](host_dimer592/verification.json)

宿主有 6,067 个整布局、40 组双窗和 2,409 个特征关闭布局。原目录中 4,066 个父链都有路径。由于宿主保留 11 nt 以下短链，原目录缺少 592 个二聚体，涉及 742 个 PDB。独立补算后，按三处目录核对的 2,362 个键全部命中。Hub 已于第 8 节核准，实际导出作为第三个只读目录使用。对 Fold 1 和 Fold 2 的复验使用各自训练清单拟合的参数。未使用留出数据重新拟合。

[父链文件审计](qa_host_chains/summary.json) · [零矩阵逐链重算](qa_zero_recheck/result.json)。4,066 条父链形状、FP16 类型和有限性均通过。297 条链的 ens_pair 全零，其中 44 条长于 20 个残基。按同版 ViennaRNA 和原生成器 >1e-5 的保留阈值重算，297 条的 ens_pair 和 ens_res 均逐字节一致。此结论仅表明缓存与该算法输出一致。

## C-S0-4 折外先验与 2D 诊断

Hub 第 8 节核准 14k 步 EMA、freeze01、T=1.0 和第三个二聚体目录。3,817 个 NPZ 逐文件通过 guard351 与原位映射核查，覆盖 308,074 个 RNA 残基。两折共有 3,791 个整布局和 26 个双窗。5,845,480 个跨窗未观测的有向非对角残基对均显式掩码。两个折的其余 503 个布局仅关闭 RFM 特征，保留 3D 样本。正式导出和诊断的四个 MSA 计数均为零。

| 折 | 整布局 | 双窗 | OFF | 绑定 | 逐文件核验 | 校验和 |
|---|---:|---:|---:|---|---|---|
| 1 | 1,895 | 13 | 251 | [Fold 1](rfm_v4_oof_export/fold1/bindings_oof_fold1_s0of1.json) | [报告](rfm_v4_oof_export/fold1/guard351_report.json) | [1,912 项](rfm_v4_oof_export/fold1/SHA256SUMS) |
| 2 | 1,896 | 13 | 252 | [Fold 2](rfm_v4_oof_export/fold2/bindings_oof_fold2_s0of1.json) | [报告](rfm_v4_oof_export/fold2/guard351_report.json) | [1,913 项](rfm_v4_oof_export/fold2/SHA256SUMS) |

**接入提示**　有 13 个目标在 freeze01 目录中记录的链数组顺序与导出时按数值 asym_id_int 排序的结果不同。请用 (asym_id_int, pos1) 回映。按物理位点核对后，全部窗口位码一致，包括 9dtr。两个 guard351_report.json 中包含逐个映射，[独立映射检查](qa_export_lineage/lineage.json) 列出完整差异和缺失核验。

### 折外诊断

| 折 | 代表数 | 参与宏 F1 的块数 | 微 F1 | 宏 F1 | 已知标签行 | NLL@1 |
|---|---:|---:|---:|---:|---:|---:|
| [1](rfm_v4_oof_export/fold1/diag_eval_fold1.json) | 669 | 553 | 0.889122 | 0.8394 | 40,600 | 0.611299 |
| [2](rfm_v4_oof_export/fold2/diag_eval_fold2.json) | 660 | 525 | 0.887433 | 0.8533 | 37,756 | 0.618862 |
| 合计 | 1,329 | 1,078 | 0.888308 | ≈0.8462 | 78,356 | ≈0.614943 |

诊断选取非 NMR、非窗口的折外 2D 标注代表，每块一条。67 块没有可评分标签。另 184 块的预测和真值都为空，保留有效行参与 NLL，宏 F1 略过这些块。微 F1 按边计数汇总，宏 F1 和 NLL 分别按评分块数和标签行数加权，后两项基于每折经舍入的均值。2D 代表有 105 个与宿主链序列多重集不完全相同，不能将诊断分数直接推广到全部宿主布局。拟合温度仅作诊断，所有导出文件固定使用 T=1.0。见[诊断分母与限制](qa_diag_eval/README.md)。

**运行记录**　[第 8 节校验差异](rfm_v4_oof_export/pin_note.json) 记录了 Fold 2 权重摘要中多写的一位 0。实物、已签收的第 7 节、SHA256SUMS 和断点核验均一致，正式导出器的来源检查通过。首次运行在内核内存等待期间未产生目标文件。仅对作业子进程关闭透明大页后重新启动，最长 Fold 1 目标的独立试验和生产文件哈希一致。详见[运行记录](qa_export_runtime/README.md)。

## C-S0-5 双卡隔离压测

[完整报告](qa_stage1_stress357/stress357_report.json) · [口径与复核](qa_stage1_stress357/README.md) · [13 个真实 PKL 对齐检查](qa_stage1_stress357/cpu13/summary.json) · [校验和](qa_stage1_stress357/SHA256SUMS)

四个指定步骤按冻结顺序执行了四次实际更新，共 32 个样本槽位。逐步检查确认双卡的当前模型参数和 EMA 各自一致、冻结参数完整、TF32 禁用，所有梯度及损失有限。两个 rank 均未发生显存溢出。步时包含数据等待、额外的梯度对照和跨卡哈希比对。

| 步骤 | 检查 | 峰值分配 GiB，卡 0 / 1 | 峰值保留 GiB，卡 0 / 1 | 慢卡用时 |
|---|---|---|---|---:|
| 34 | 单卡空 RNet2，8/8 参与，裁剪前双卡均值最大差 0 | 23.26 / 25.26 | 25.80 / 28.57 | 66.43 秒 |
| 320 | 双卡空 RNet2，权重、AdamW 状态、EMA 精确不变 | 27.50 / 26.51 | 29.67 / 30.62 | 64.07 秒 |
| 485 | 双卡空 RFM，权重、AdamW 状态精确不变 | 25.93 / 25.87 | 29.67 / 30.62 | 42.04 秒 |
| 1722 | 1z58 实测 512 个 token、11,032 个原子、4 次循环、16,384 行 MSA，RNA 非查询深度 16,382 | 26.05 / 24.04 | 31.26 / 30.62 | 45.80 秒 |

第 485 步的 2D EMA 继续平滑，最大变化为 2.2167×10⁻⁶。原实现仅对空 RNet2 和 TBM 跳过 EMA。四个指定步骤未回放此前全部步数，不产生正式训练断点。仅在隔离压测中关闭尚未完训的 Fold 3，以公开日白名单预筛模板，保留原有截止与选后审计。未访问密封集或其排除 ID 表。独立 CPU 检查使用生产 provider 对 13 个真实 PKL 完整回映，4,234,816 个有效有向对，验证失败和禁止读取各为 0。

## C-S0-6 逐链模板离线扩建

[完整报告](perchain_rna_tbm_v2/perchain_tbm_v2_summary.json) · [规则差异与打包方法](perchain_rna_tbm_v2/README.md) · [独立根算法](perchain_rna_tbm_v2/roots/README.md) · [真实链块验证](perchain_rna_tbm_v2/bridge/summary.json) · [校验和](perchain_rna_tbm_v2/SHA256SUMS)

6,160 个 PDB 共 9,572 条长度 10..1024 的 RNA 查询链，3,846 条唯一序列。供体库 9,557 条物理链。复用 657 条 Rfam 15.0 缓存，新增 3,189 条。家族覆盖门槛 0.60 和 0.50 下分别有 1,047 和 1,075 条唯一序列命中。每个查询仅从异 PDB、异别名且末次修订不晚于查询前 60 天及全局截止日的供体中筛选。未用 Pass-1 预测或查询几何打分。
 
| 规则 | 命中序列 | 命中物理链 | 命中 PDB | 全程阳性槽 / 根 | 末段阳性槽 / 根 |
|---|---:|---:|---:|---:|---:|
| 旧单链冻结基线 | 122 | 181 | 181 | 467 / 25 | 133 / 18 |
| 全库沿用原冻结函数 | 781 | 2,520 | 1,861 | 4,715 / 78 | 1,394 / 51 |
| 第 12 节严格档 | 779 | 2,477 | 1,852 | 4,673 / 78 | 1,379 / 52 |
| 第 12 节扩展档 | 847 | 2,668 | 1,973 | 5,073 / 82 | 1,501 / 54 |

各项在裁剪和随机丢弃之前计算。分母为全程 20,000 个主槽及末段 6,000 个主槽。根数先在本档全部供体链接上合并，再统计实际命中的根。旧基线在末段随机丢弃后有 74 槽、15 个固定根。**新档尚未实测裁剪及随机丢弃，不能据此放行正式 J2。**

原冻结函数让 CM 补足一致率，第 12 节明列的条件让 CM 补足直接覆盖率。为便于比较同时交付三份隔离产物。旧基线 181 个阳性 NPZ 全部逐字节复现。新档和对照共 7,665 个 NPZ、23,587 个槽，采用与原版一致的 17 数组压缩格式，逐槽在内存展开并实测 111 列，全部通过。

7qtn、2mff、5zkj 三例在默认零投影下写回精确为零。启用非零投影探针后全部 1,508 个支持位置有响应，105,433 个域外位置以及跨链和非 RNA 位置残差均为零。5zkj 使用 747 个真实 token 中的 256 个，其余两例使用完整轴。原始宿主提供模板编码器，输入上下文为固定种子随机张量。逐链按 aid 绑定仅在隔离检查中使用。

## C-S0-7A Full 推理先验

[合并绑定](rfm_v4_full_export/bindings_full_6107.json) · [全量映射](qa_full_lineage/lineage.json) · [逐文件审计](rfm_v4_full_export/guard351_report.json) · [宿主读取](rfm_v4_full_export/consumer_check/summary.json) · [校验和](rfm_v4_full_export/SHA256SUMS)

仅供推理和评测。两张 H800 使用 24,000 步 EMA、T=1.0，导出 3,054 和 3,053 个目标。共 6,067 个整布局、40 个双窗，8,353,866 个未共同观测的有向非对角位置均有显式掩码。MSA 四项计数全零。2,409 个超长目标保留在 3D 目录中。生产读取器实测 35 个真实 PKL，包括所有 24 个链序例外和 4 个超长旁路。逐通道和掩码比对通过，零越权读取，超长样本未开启 NPZ。

## C-S0-7B 新冻结带隔离压测

[逐步回执](ops/section15.md) · [六步报告](qa_stage1_stress363/stress363_report.json) · [输入复核](qa_stage1_stress363/provider/inputs363_report.json) · [输出复核](qa_stage1_stress363/provider/result_check/result_check.json) · [校验和](qa_stage1_stress363/SHA256SUMS)

使用 freeze02_3500 的 6 个指定步，48 个主槽及 4 个 1-Hop，所有槽与独立 CPU 重放一致。只绑定 4,200 个真实 OOF，临时旁路 1,907 个 Fold 3。未启动正式 Stage 1 或生成续训断点。实测峰值分配 28.26 GiB，峰值保留 34.13 GiB。第 2048 步 rank 1 槽 16381 的 7md7 有 11,051 个原子，16,384 行 MSA，其中 RNA 非查询 16,382 行。双卡每步冻结检查和数值检查全过。RNet2 全局空时跳过所有更新。2D 全局空时参数与优化器状态逐位不变，EMA 按原逻辑平滑，逐步复算误差为零。

10 槽先验可用，9 槽启用编码器。槽 163 的 8rec 最大证据 0.08636，低于 0.10，故跳过。详见[逐槽重放](qa_stage1_stress363/gate/gate_slots.json)。

## C-S0-8 旧代码审计和独立验收套件

[报告及复验入口](qa_stage2_precheck_audit/README.md) · [十文件逐行清单](qa_stage2_precheck_audit/audit_stage2_codebase.json) · [独立自测](qa_stage2_precheck_audit/selftest.json) · [参考交叉验证](qa_stage2_precheck_audit/crosscheck/adapter369_results.json) · [负对照](qa_stage2_precheck_audit/crosscheck/negative_results.json) · [校验和](qa_stage2_precheck_audit/SHA256SUMS)

本轮仅用 CPU。旧版有舍入跨门、修复抵扣、顺序敏感、缺首选支持、手性自比较、错误深度和静默回落等问题。独立自测重复两遍字节相同，四组 S2-FIX-369.1 数值参考适配通过，故障适配四组均拒绝。112 个合成几何案例中旧版放行 102 个，独立规则通过 44 个。基于历史 CCD 的镜像和单中心翻转全部检出。签名验证使用模拟文件，尚未验收 W13 的生产调用路径。Stage 1 和 Stage 2 保持暂停。

## W13 v2 独立复核

[发布清单核对](qa_stage2_precheck_audit/receipt_w13/README.md) · [隔离重放](qa_stage2_precheck_audit/receipt_w13/verification.json) · [六项测试](qa_stage2_precheck_audit/review_w13/README.md) · [AGY 本地复核](team/agy/20261230T135335Z_review_w13_local_audit_PASS.md)

发布清单中核对了 8 份业务源码和 4 份说明、测试或摘要，未读其余 18 份试跑产物。9 次隔离重放结果相同。合法深度对照全部匹配。几何 112 例中额外放行 21 例，0.65 边界随排列翻转，读取函数仍会接纳缺批准凭据的合成记录。所有结论仅针对测试路径和对应字节。阶段一和阶段二均未开训。
