# Wave 6B · GPU 1 复现、确证与 Oracle 控制

本目录对应 §37 的 B1、B2、B3。物理 GPU 1，经 gpu1.sh 检查本机、Stage 1 进程、设备占用 <500 MiB 且无计算进程后绑定。两次启动各自核查，v1-default 独立载入 368,484,735 参数和 4,174 个状态张量，c_z=128，模板模块两层但输入不使用模板或 MSA。10 循环、200 步、B=1、FP32 Math SDPA，禁止 AMP 和 TF32。权重白名单只含 protenix_base_default_v1.0.0.pt。原始与冻结 HpolishV2 尾修的两个终态和各自置信头均保存。

## 独立无力预测

`src/run_v1.py` 的输入只包括正负例序列清单、建模所需的 CCD 定义与两个哨兵指定的随机带。文件访问守卫禁止读本频道真值数据。两个哨兵先按种子重建随机带并与 A38 逐位比对，随后在 GPU 1 上独立预测。另跑完整的 20261242 正例。共 38 条在 `results/`，根记录在 `v1run1/`。

| 组 | 数量 | 范围 |
|---|---:|---|
| 跨卡复现 | 2 | 7Q48 20261240 K2 和 8K30_A 20261231 K2，严禁纳入正式统计第二次 |
| 确证 | 36 | 12 靶 20261242 各 RNA、K2、LI2，合并 A38 的 20261240 和 20261241 形成三种子确证 |

## 单独的 Oracle 进程

只有 `oracle39.py` 用到 `graphs.json`，输入为已经锁定的参考层索引及按 §37 构造的反向和跨席错层图。所有索引从零起。真图 Q、反环向 Jrev 和错层 Jswap 都用同一冻结 CoordTwoStage 核，参数 0.12、窗口 66 步，RNA 主体和两枚 K 的噪声均来自对应无力 K2 的完整随机带。运行时再次重建并逐位核查。每条记录保存 meta.json 的 oracle=true、slot、rings、66 次 force.npy 及 forces.json 和 step_stats.json。坐标在 `oracle/<id>/<seed>/<slot>/`。这一组的 18 条均与无力确证和负例分开，不用于无图推理绩效。

## 校验和复现

封存后仅只读执行 `sha256sum --quiet -c SHA256SUMS` 与 `sha256sum --quiet -c dependencies.sha256`。核验另一组外部引擎锁使用 `sha256sum --quiet -c oracle.sha256`。独立评测见 [B39](../../audits/b39_w6b_audit/README.md)。

如需在授权的全新同层级实验目录复现，只复制 src、gpu1.sh、graphs.json、oracle39.py、oracle.sha256 及 dependencies.sha256，保留冻结上游路径。实际运行命令如下，两次必须按序单独检查节点和显卡，勿在存档目录运行。

```bash
bash gpu1.sh src/run_v1.py v1run1
bash gpu1.sh oracle39.py oracleRun1
```
