# Campaign 3 化学接口独立核验

## 结果

正式化学模块在 W0 的 48 条原始 L0 上与 Wave 0 纯化学函数的 528 个字段全部相同。覆盖 8 个配体、两个宿主和 3 个种子。每条逐项比较 11 个字段，包括立体化学判断、原子手性和双键 E/Z 错误数与明细、PB 的检查数、完整性、通过状态、失败和缺失清单，以及原始浮点 energy_ratio。w0.tsv 保存每条原始预测的 SHA 和差异字段。比较不读取目标结构、分数、排名或其他面板。

tests.log 记录带 PoseBusters 0.7.1 的 12 项单测全部通过。without_pb.log 中无 PB 依赖的环境下 11 项通过，唯一跳过的是调用真实 PB 引擎的用例。trial.log 是早期 9 项测试。synth.cif 和 tmp/ 中的文件均为合成测试夹具，含故意损坏的 JSON 反例。合成样例覆盖 CIF 与压缩 CIF、图顺序与元素校验、氢原子移除、理想坐标不进入姿态、R/S 和 E/Z 反例、混合分子类型、重复配体、无配体及多链 RNA 加蛋白与 Mg 的受体掩码。

## 接口与边界

- prepare_chemistry 返回按每份输入原子顺序排列的 RDKit 重原子图及化学回调。无配体时返回空列表和 None。回调使用原图顺序进行化学检查，每份独立对全部聚合物和离子评估。配体之间的碰撞交由几何模块判定。
- 包内 data/ligands.json 逐字节来自 Wave 0 的 8 种无构象图。显式指定的 components.cif、components.cif.gz 或可信 graphs.json 替代内置库。任何理想坐标在图构建后都会被移除。缺图、分子不连通、命名或元素不匹配将抛出带 code 的 ChemistryError。
- pb 为 on 时要求 0.7.1。依赖缺失时 on 抛出 PB_UNAVAILABLE，auto 返回 unavailable。off 对应 disabled。后两种状态均明确给出 pb_pass=None、pb_complete=False。PB 运行失败或者无法区分离子与聚合物时抛出代码化异常。缺失某项必须的数值或布尔输出时，检查结果标记为不完整。
- 本核验只验证无参考配体化学接口与 W0 等价性，未验证完整公开 CCD 字典的全量覆盖，尤其是复杂配合物、非常规键型与非常见离子。

## 复验

在同级新建空目录复制 run.sh 与 check_w0.py，选择带有 NumPy、RDKit、Gemmi、pytest 的 Python 解释器。脚本以相对路径查找本地 W0 PB 依赖，包代码本身没有工作区路径依赖。下列命令仅用于新目录。

```bash
bash run.sh -m pytest -p no:cacheprovider -q ../pkg_hpolish_rna/tests/test_chemistry.py
PB=no bash run.sh -m pytest -p no:cacheprovider -q ../pkg_hpolish_rna/tests/test_chemistry.py
bash run.sh check_w0.py
```
