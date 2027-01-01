# 原生预测导出核验

从本实验根目录运行。需要可导入 Gemmi 和 NumPy 的 Python。默认使用 PATH 中的 python3，可通过环境变量 PYTHON 指定解释器。运行脚本关闭 GPU、字节码及数值库多线程。输入路径仅取自本实验内固定的 27 个结果目录、2 个哨兵目录和冻结序列输入。

```bash
bash writercheck/run.sh --one sentinel_fb01/v1def
bash writercheck/run.sh
(cd writercheck && sha256sum --quiet -c outputs.sha256 && sha256sum --quiet -c inputs.sha256)
```

单份检查仅输出到标准输出。完整检查要求 29 份全部到齐，才生成 checked.tsv、summary.json 及输入和输出校验清单。正式归档后可用最后一条命令只读验证。

- 在每个目录核对原生 predictions 下的 CIF 与 raw.cif 字节一致。用 Gemmi 读回所有坐标，以 uint32 逐位核对 raw.npz 中导出后的 FP32 坐标。另检查 pre_cterm.npy，仅蛋白末端 O 和 OXT 允许变化，保留最近的 O，独立以 FP32 复算 OXT 反射，允许 CPU 与 GPU 计算顺序导致的误差上限 2×10⁻⁵ Å。此限值仅适用于反射复算，导出坐标要求逐位一致。
- 以原始输入序列建立预期链和实体，核对 _entity、_entity_poly、_entity_poly_seq、_chem_comp 的标识及 _atom_site 链序、残基、原子名、元素、模型、占据率和 NPZ token。只使用预测输入与输出，无参考结构。此处核对结构文件内部一致性，不计算预测精度。
- CIF 的 B 因子等于官方原始逐原子 pLDDT 乘 100 后取两位小数。官方 full_data 的 atom_plddt 则直接在 0 到 1 的尺度取两位小数。两者分别与原始逐原子向量做 FP32 逐位对照。另对照 summary_confidence JSON，并以无舍入向量复算均值。对全局 0 到 100 的均值、链及链对 0 到 1 的均值，允许不同 FP32 归约次序的绝对误差分别为 5×10⁻⁵ 和 5×10⁻⁷。ranking_score 按官方表达式复算，允许 10⁻⁵ 的绝对误差。
- v2 哨兵与同输入同种子的第一个正式结果核对 CIF、原始 NPZ 和置信 JSON 的 SHA256。两个不同底座的预测不要求相同。核验报告只汇总导出完整性，不合并独立性分层进行质量评价。
