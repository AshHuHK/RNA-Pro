# Wave 2A 与 Wave 2B · GPU 0 归档

本归档仅报告执行、选择和无参考安全检查。真值解封、成环与路径判定、核心误差以及双诱饵比较由独立复核人另行完成。

## Wave 2A 的隔离边界

这是回顾性折外 2D 候选到 v0.5.0 的评测。既往折外教师的时间和家族限制仍然适用。生成进程、选择器和已知拓扑确认进程分开运行。2A 的候选全部先落盘，选择锁定后才启动 2B。此处隔离指程序执行与评分边界，研究组此前已研究过同一面板。

- 生成入口为 `src/run_oof.py`。仅从校验过的 `oof_candidates.json` 取候选及相邻关系。序列来自 `runlist_Post21.tsv`，与候选序列逐项核对。特征仅包含 RNA 和两个 K 实体。该进程的 Python 文件打开钩子检查本频道外部输入，`oofrun1/verified.json` 列出读到的两份面板输入、两份通用 CCD 几何表和 11 份 Wave 1B 的同种子 K2 Tape，另有代码、模型和运行时依赖。未读取参考坐标、已知环或候选评分。
- `src/engine.py` 以固定 FP32 v0.5.0 处理输入，10 cycles，单样本，200 步。T 使用 66 次 VJP、0.12 幅度，40 个 HpolishV2 修复尾步，共享随机记录，不重启。2 层和 3 层直接走冻结的 Wave 1C。4 层在全部层施有向势，低噪阶段叠加平面和最小孔径项，另按两离子到三个间隙的六种单射取最小代价。完整日志保留平局和未分配间隙。完全平局按首个字典序分支，代价相同未必意味着梯度相同。
- 每槽位对应 `oof/<id>/20261231/slot<N>/`，其 `meta.json` 记录折、槽、提示、输入哈希和安全检查。`verify/check_oof.py` 只检查日志、Tape 和清单。`verify/oof_log.json` 给出汇总。无折的 8FYH 保留在分母并固定为 F。
- 独立选择器 `src/lock_selection.py` 读取槽位和同带 K2 无力对照 F 的安全及原生置信度，按预定规则锁定 `selection/selections_locked.json`，单列独立清单。槽编号从 1 开始，0 为 F。R0 取第一槽，R1 在七门含离子通过的候选里选修复后 ranking_score 最高者，R2 还兼容 F。并列按槽号升序。raw 保持完全相同的选择。未读取 raw 排名、坐标内容或参考标签。三规则对应 `targets[id].selected`，所有输入路径和哈希位于 `targets[id].slots`，相对路径从本频道根目录算起。锁定后执行 `verify/verify_selection.py`，列出 17 个去重非 F 槽供双诱饵复核，见 `verify/decoy_slots.tsv`。
- 四层有 264 个分配步，全部唯一最优。全 44 槽仅有一次双零代价平局，位置见 `verify/selection_check.log`。四层频繁略过同一个间隙，因此应单独复核四层候选，勿将两个 K 解释为同时约束全部间隙。

## Wave 2B 的已知拓扑确认

- `family_src/run_family.py` 先读并核验 2A 独立选择锁，再以新进程启动同版宿主并重过 Gate 0。仅给 8U5R_A 和 8Q4O 的 K2_CoordTwoStage 三层已知环，不输入茎或参考坐标。其余两臂仅 RNA 或 RNA 加 K2。每靶种子 20261234、20261235、20261236，共 18 条。运行结束时再次核验选择锁。
- `family/<id>/<seed>/` 保存该种子直接原生预测及 RNA、K2 两份 Tape。同一 RNA 子阵，离子噪声单独扩展。K2 两臂使用完整同带。各方法目录命名为 `RNA_NoForceV2`、`K2_NoForceV2` 和 `K2_CoordTwoStage`。逐位核对和后验检查见 `verify/family.log`，状态复验及选择锁摘要见 `famrun1/verified.json`。

## 安全与只读校验

两波原始和修复坐标、离子、置信头、力及尾支都可独立复算。选择锁定后，`cpu/endpoint_safety.py` 按已封存的输出生成 `cpu/{oof,family}_safety.tsv`。全氢数值仅针对 RNA，用 Reduce + Probe 检查。重原子硬门另计离子。全氢结果不进入排序。

从本目录执行以下只读校验。严禁在归档原位重跑推理或重写选择。

```bash
sha256sum --quiet -c SHA256SUMS
for folder in src family_src oofrun1 oofrun1/gate famrun1 famrun1/gate cpu verify selection oof/*/*/slot*/ family/*/*/*/; do
    (cd "$folder" && sha256sum --quiet -c SHA256SUMS) || exit 1
done
```
