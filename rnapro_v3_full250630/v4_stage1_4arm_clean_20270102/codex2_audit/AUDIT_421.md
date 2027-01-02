# §421 修复后主包独立 CPU 复审

主清单取自 §420 与 Codex #1 §365 同一外部根 `7c26b31c5843aa69a538266b550c7ea8e7273b791ef7292f78685348057954f2`。独立验收范围为 CPU 128–223，禁用 CUDA。使用 §419 封签的 CPU361.json 作为历史回执，原审计包保存在 `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_420/v419/`。

## 结论

**CPU_PASS**。完整 RAW 初始化下普通与 -O -B 两套结果共同摘要为 `5f1c75e5535c8e8c6cc208e0f75dd859cecc1c98f7ef30bf42d4ebe837ca1716`。`CPU365.json` 的 SHA-256 为 `0c90c8400375967dc45491a126c6ee0b1117e6cf038b8fd00b918d5ffdb2bd9c`。相较 §361，23 个结果字段完全相同，另有更新的主包绑定、源码快照、基线附证以及新增 guard365。新基线包含全部旧字段且旧值无变化。裁剪核验覆盖 21874 条记录，独立实体重放同一批 34 例，未复跑全量实体裁剪。

- 44 个主包条目逐一复核，16 个 Python 源文件，九组普通与优化组内回执逐字节相同。两种模式另跑主包自带 preflight.py --expect 及合成目录 audit_trial.py，均通过。数据带五件及另 12 个 §357 固定项保持原哈希，loss_stream.py、state.py 与 §361 相同。
- audit_baseline.py 要求 host.py 的 trunk() 在循环调用所在的 torch.autocast 上显式传入 cache_enabled=False。移除唯一新增的 20 字节后逐字节哈希还原 §357，另从归档正向应用补丁逐字节复核。删除、改真、附加空行、把开关挪到注释四类偏差全部拒收。
- audit_guard365.py 实际进入 host.trunk。以受控小型线性层替代主干，将 CPU 默认关闭的 autocast 打开，在同一上下文内依次执行无梯度、有梯度两次前向。模拟旧版省略缓存开关时，末轮输入仍有正确梯度，权重与偏置均无梯度。修补后前向逐位一致，权重和偏置的梯度均精确等于解析值。此处为 CPU BF16 最小复现。
- launch_v4.sh 通过 bash -n，唯一 NUMPY_MADVISE_HUGEPAGE=0 导出位于 Python 调用前。主进程及两种执行模式下共 12 个 spawn 子进程均在 setup 后读取 PR_GET_THP_DISABLE 为 1。复核 train_ddp.main 的 finally 路径关闭预取生成器。
- 直接调用 prefetch_v4.samples 与原 pool_start、真实进程池，以可同步的测试任务替代样本计算。每次两名工作进程。提前关闭时有两项 40 秒任务未完成，异常时一项未完成，原始 TypeError 传回调用方。另测正常耗尽。逐 PID 验证已停止、已由父进程收回且 waitpid 返回 ChildProcessError，管理线程均终止。下表为本机 shutdown 到退出检查的秒数，不代表其他节点或整轮启动耗时。

|场景|普通|优化|
|---|---:|---:|
|提前关闭|0.0708|0.0776|
|工作进程异常|0.0643|0.0678|
|正常耗尽|0.9330|0.9604|

## 重放

按 §421 比对审计清单的外部摘要，再在本目录内执行。OUT 须为未使用的文件名。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' NUMPY_MADVISE_HUGEPAGE=0
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
PKG=7c26b31c5843aa69a538266b550c7ea8e7273b791ef7292f78685348057954f2
OUT=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_420/CPU365_recheck.json
taskset -c 128-223 sha256sum --quiet --strict -c SHA256SUMS
taskset -c 128-223 "$PY" -B audit_v4_s1.py --world_size 1 --package-sha256 "$PKG" --physical 32 --out "$OUT"
```

本轮无 GPU 测量。四臂三步、2→3 逐位恢复、双逻辑秩 4562/2 压力、每卡 reserved ≤65 GiB 及 Node D 性能由 Hub 组织实测。收到目录后运行 §419 的 audit_runs.py --world_size 1 --smoke-only 并使用本轮 PKG，20 个配对步另验。正式训练、推送及 Stage 2 均未放行。

