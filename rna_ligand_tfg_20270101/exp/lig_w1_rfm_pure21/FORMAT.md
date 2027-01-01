# RFM-PurePre21 的复核与下游接口

## 使用边界

训练和开发数据清单取自 §46 固定的 pure_candidates.tsv。清单里有序列文件行号与行哈希，src/pin.py 只解码命中的记录，按 PDB 首发日与 author 链绑定本地 mmCIF，prep/ids.jsonl 记录坐标哈希。这里的时间口径是首次发布日。没有独立保存的 2021 年版坐标快照，无法排除后续修订。这里的 Pure 表示清单来源、参数从零开始、无外部神经特征，不能据此认定所有原始结构均属纯 RNA 聚合物或训练和测试间绝无未知同源。

训练阶段没有 W0 输入。prep/counts.tsv 与 prep/labels 含 712 条记录的映射、标签与缺失计数。训练中仅一个工具支持的标签也按 0.32 计入，主指标只用双工具有向共识。每个结构在拼接相邻链时插入 8 个空位，fit1/dev_truth.npz 里的 ij 是这种布局中的零基序号。训练与评估条件详见 PROTOCOL.md。模型有两个从相同随机状态开始的版本，序列版本把 BPP 通道归零。Vienna 对照不提供 LW 类别，把同一分数复制到 17 类只用来衡量无方向的检索基线。

## 从头复核的顺序

所有重放请在同层级的新实验目录里做，保留原有归档。完整性检查可以直接在归档目录执行。

```bash
sha256sum -c --quiet SHA256SUMS
for path in src prep fit1 decisions frozen blind_preds_w0
do
  (cd "$path" && sha256sum -c --quiet SHA256SUMS)
done
```

准备阶段依次用 cpu.sh 启动 src/pin.py，用 annotate.sh 启动 src/label.py，用 vienna.sh 启动 src/thermo.py train，最后由 cpu.sh 运行 src/bind_labels.py 和 src/test_network.py。准备前创建 runtime 与 prep 目录。预先保留 PROTOCOL.md，复制至 prep，用 sha256sum 对 prep 中所有文件及 src 中的源码分别制表，两份清单里的路径都是各自目录的相对路径。决策脚本的清单须与本归档一致。训练入口为 src/train.py fit1，经 gpu1.sh 启动。在本机核验 hostname 和 nvidia-smi、GPU 1 占用小于 500 MiB 且无计算进程、无 Stage 1 DDP 后方可启动，输出保存为 fit1.log。脚本只暴露 GPU 1。

训练完成才运行 decisions/finish.sh。它先固定所有开发集预测、校验 32 个检查点，再以正样本排名和 sklearn 交叉检查开发评估。frozen/criteria.json 保存两档赢家、阈值、相对收益、留一敏感性及 GPU 与 CPU 的差异，frozen/model.pt 是胜出权重的逐字节副本。frozen/omit_one.tsv 是固定胜者后逐一删除结构的影响。frozen/omitted_decisions.tsv 将每个结构排除后按其余 30 条重选模型、阈值并只在被排除的结构作判定。这两项仅作内部敏感性读数。正式选模、阈值都保留 31 条完整开发的结果。开发集经过反复选择，不能充当外部效能证据。

## 盲推文件

程序先对 frozen/SHA256SUMS 验证，再提取指定 ID 和 RNA 序列。盲推进程只允许访问选中的权重、决策定义及序列输入，不读标签、原始结构、配体和评分。CPU FP32 推断两次，第二次隐去 ID，要求输出逐位相同。序列版不采用热力学分数。保留序列和物理计算记录用于验证确定性。额外 8 靶只存预测，不在本轮打分。

- blind_preds_w0 目录下每个发现靶一个 NPZ。extension 子目录为另 8 靶预留。使用 numpy.load(path, allow_pickle=False) 读取。seq_sha 为序列 ASCII SHA256，model_sha 为权重文件 SHA256。
- lw18 维度为 L × L × 18，cww 等于第 0 通道，nc17 等于其余 17 通道。单链序列按给定全长零基编号。classes 给出顺序，reverse 是交换两端后的通道映射。对角为零。每条有向边只需在 i < j 方向消费一次。
- cww 是两个方向的有未配对选项的行 softmax 概率的几何均值。非经典类别逐通道用 sigmoid，未做外部校准，可能在同一残基或位置对上给出多个预测。thresholds 是 18 个通道各自的固定使用阈值。边用大于等于阈值判定。
- edges_w0.tsv 仅含 8 发现靶，i 和 j 均为 **从 1 开始** 的原始序列位置。接入当前引导模块时两列各减 1。不得删除缺测位点再编号。不得按参考补边、二次挑权重、降低阈值或强制凑够非经典边。若无非经典边，需将相应对比标为无法识别。
