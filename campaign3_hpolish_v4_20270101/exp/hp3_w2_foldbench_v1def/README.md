# §62 GPU 1 独立复跑和 v1-default 原生文件

预登记在 PLAN.md 与 ../../audits/hp3_w2_audit/PLAN.md。只给预测端匿名 foldbench_inputs.json。单序列 FP32 模型，Math SDPA，B=1，10 循环、200 步，不使用模板和引导。GPU 1 独占检查存入两份 gpu*.log，另有外层预检。gpuv2a 为 v2 哨兵，gpuv1a 为 v1-default 哨兵与后续 27 条。两个哨兵都做完整和窗口零力核对。每次预测都旁观并比对 401 次原生高斯样本、200 次原生旋转和调度表。未修改抽样值。四份哨兵的跨设备原生特征、噪声、200 步、坐标、置信 JSON 和官方 CIF 位同，见独立评测目录 gates.tsv。

prepare.py 记录共享运行脚本与 W0 宿主的源摘要。当前目录的 src 副本仅适配 GPU 1 检查。run_foldbench.py 同步自 A 的修正后版本，独立替换本目录读写范围、任务分配和随机旋转旁观检查。未修改 Protenix 或历史代码。使用原生 sample_diffusion 与置信头，保留官方推理中 C 末端 O/OXT 修正前后数组，未经文件后编辑的 DataDumper.dump_predictions 直出存入 results/fbNN/种子/predictions/，raw.cif 是同字节拷贝。此处对用户链路的实测从该 CIF 文件开始，未运行联网搜索或服务器默认配置。

cli/ 复用双方统一安装、调度脚本，隔离离线安装 §58 的原始 wheel，核对 11 个 payload 文件、两层软件摘要与 V4 物理核。每份原始 CIF 分别执行 v31、v4_allh，CPU 单线程，各两次，pb=off、probe=off。完整 CLI 命令、耗时及返回码见 cli/runs.tsv。0 包括接受或原样通过，1 是按规则退回原件，均按实际交付文件计分。原生排序见 native.tsv。独立评分、日期和缺测核查在 ../../audits/hp3_w2_audit/。本目录不读取参考，不以内部回执替代外部指标。

封存后在本目录执行 `sha256sum --quiet -c SHA256SUMS`。根清单只排除自身及运行时临时/缓存目录。勿在原位重跑生成脚本。
