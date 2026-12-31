# Node C 的 RNet2 单残基分支

这是宿主 L308 注入点的独立模块。它不改变 Node A 的训练代码。验收用真实缓存和 384 通道宿主测试张量，另以白名单结构核验裁剪和坐标回映。主训加载需由 Hub 在其代码中显式接入。

## 接入

1. 在宿主现有 Python 路径中导入本目录的 `rnet2_s_only_branch`。向 `RNet2CacheProvider(cache_dir, delta_dir)` 传入原 `nodeA/rnet2_cache_w0_46` 和 `nodeC_stage0/rnet2_v4_delta`。旧 NPZ 仅解压 `s_rnet` 和 `seq_len`。生产前核对两份缓存清单。新 NPZ 的 `window_bits` 按位与非零表示两个位置至少同窗一次，`s_mask` 还排除了 N。
2. 采用和宿主相同的 `crop_bioassembly_v2` 参数及槽位种子调用 `build_rnet2_cond`，或直接给 `align` 传入裁剪后的中心原子与完整实体序列。保持严格的原始 label_seq_id 映射。相同链实例的重复编号、未验证编号、非 RNA、N 和链长超过 1,500 的位置都屏蔽。使用独立槽位随机流，训练丢弃率 0.25，推理恒为 0。
3. 用 `pack_cond` 传到设备，仅含单残基和布尔掩码，空批可为 None。将 `RNet2SOnlyBranch` 注册在宿主，保持 FP32 参数，每轮模板处理后、MSA 前执行 `s_cur = branch(s_cur, cond, cycle=c, audit=records, max_ratio=limit)`。只在宿主允许梯度的轮次开启梯度。通过 DDP 外层传入 records 时请使用带 append 方法的非容器对象，示例见 check_ddp.py 的 RMSLog，避免 DDP 复制列表使记录丢失。必须保留宿主原有的主干表征。不要沿用旧的双分支装配器、包装器或优化器状态。
4. 将 `branch.trainable_param_groups()` 独立并入优化器，lr 为 5e-5。按完整更新累计有效槽数，DDP 同步梯度后调用 `active = synchronize_activity(branch, local_count)`。仅裁剪本组参数，所有 rank 全空时保持 grad 为 None，按 active 门控分支 EMA。仅一侧有效时两侧都更新。保存模型、优化器、调度器、EMA、各 rank 的随机状态和游标。
5. 按注入层与循环记录目标位残差及宿主 RMS。非有限值和超过传入上限时抛出异常。单测中使用的比值上限 1、裁剪上限 0.05 和 EMA 衰减 0.99 仅用于触发测试，正式上限由 Hub 配置。

## 验收

在本目录执行 `bash run.sh`。脚本先校验缓存，依次运行两轮独立双卡进程组。第一轮保存各 rank 的断点及下一步参考，第二轮复原并逐项比较下一步结果。每个 rank 的参考 JSON 记录有效、全空、仅 rank 0 和仅 rank 1 四种批次与各循环的 RMS。最终凭据为 acceptance.json 与 SHA256SUMS。训练端尚需在实际整网中执行联调。
