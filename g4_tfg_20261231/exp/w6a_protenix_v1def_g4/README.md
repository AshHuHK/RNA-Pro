# §36 · Wave 6A 无力对照与 v2 复现

本实验位于三代底座横向比较中的 GPU 1 部分。仅使用 Protenix 本地说明列为 2021-09-30 截断的 v1-default 与 v2。用户禁止的 20250630 权重不在白名单。使用序列输入、空 MSA 占位、模板 mask 无激活、FP32 确定性、Math SDPA、B=1、10 循环、200 步扩散、冻结 HpolishV2 和相同置信头读出流程。原始预测及尾修分开保存，推理不读参考结构或环列表。

## 封存内容

- `sentinel/` 由 A35 已冻结的 `src/` 复制，改为 GPU 1 守卫并将入口限定为 7Q48、20261239、K2。读取 A 的同源随机带，独立按种子重建并逐位核对后重跑。输出在 `v2run1/`。哨兵不计为新的统计样本。
- `src/` 为另一个独立进程的源码。沿用 A35 回放和尾修代码，文件名中的 v2 保留兼容导入；权重与配置由 `host_v2.py` 中唯一的 `NAME = 'protenix_base_default_v1.0.0'` 及校验值限定。从干净配置深拷贝后只合并该模型。核验 c_z=128、c_m=64、模板模块两层、四个 hidden_scale_up 均关闭及严格载入的 368,484,735 个参数。未在 v2 对象上修改模型。
- `v1run1/` 包含主机信息、外部输入记录、全程与窗口两个 Gate 0 及清单。原生全尺寸噪声和 RNA 前缀共享噪声分别比较。运行中逐步记录 200 次去噪输入相等计数，落盘三份终态坐标与 VJP 记录，不含逐步坐标快照。4,174 个检查点张量在载入、两种门、各目标种子组及全程结束检查。 
- `results/` 每条正例在 20261231 运行 RNA、K2、LI2，在 20261239 仅运行 RNA、K2。结果目录名 NoForceV2 指尾修引擎版本。共 60 条。本次 v1-default 不推演负例。
- `gpu1.sh` 和两个日志保留实际设备检查。先检查 hostname 与 nvidia-smi，拒绝 Stage 1 DDP、占用 ≥500 MiB 或已有进程，再显式绑定物理 GPU 1。未使用 GPU 0。

## 只读复验

在本目录执行 `sha256sum --quiet -c SHA256SUMS`，外部依赖在同目录用 `sha256sum --quiet -c dependencies.sha256` 核验。完整 CPU 独立终审在 [b36_w6a_audit](../../audits/b36_w6a_audit/README.md)。

若要独立复现，需要在本频道新的 `exp/` 子目录保持相同层级，只复制 `src/`、`sentinel/` 与 `gpu1.sh`。原始命令如下，分别先复核本节点设备与 Stage 1 状态，两次进程先后运行。禁止在本已封存目录重启。

```bash
bash gpu1.sh sentinel/run_v2.py v2run1
bash gpu1.sh src/run_v1.py v1run1
```
