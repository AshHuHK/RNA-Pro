import json
from pathlib import Path
D=Path(__file__).resolve().parent
assert not (D/'SHA256SUMS').exists()
rs=json.loads((D/'per_target.json').read_bytes())
text="""# §79 方向 C 配对复验

**本版停止。** 预先冻结的 RFM-PurePre21 在 6 个全 C1′、标准核苷的单链靶上，cWW F1 平均 0.5426。原生 protenix-v2 按完整精度 ranking_score 选出的 Top1 为 0.7298，差值 −0.1872。6 靶有 5 负 1 平。没有一靶严格超过 +0.10。指定家族 ID 等权后差值 −0.2250。此前把开发集 0.787 与另一模型在两个不同样本上的结果相减，无法估计这里的配对效应。

## 逐靶读数

前六个标准靶按原始 CSV 次序列出，随后是三个仅 5′ GTP 标准化的敏感性靶。RNA lDDT30 与 C1′ RMSD 是三维输出指标。ViennaRNA 没有 NC17 分类头。V 指 ViennaRNA 2.7.2 的 Turner 2004 BPP 大于 0.5。R 指冻结 RFM，P 指原生 v2。所有 F1 为双工具同向共识，真值只用于评分。J 换边按精确跨度统计。

|PDB|可评估位点|R cWW|V cWW|P cWW|R−P|R NC17|P NC17|P lDDT30|P C1′ Å|J 换边|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for r in sorted(rs,key=lambda z:z['tier']=='normalized'):
    text+='|'+r['id']+'|'+str(r['n_eval'])+'|'+'|'.join(format(r[k],'.4f') for k in ['rfm_cww','bpp','v2_cww','gap','rfm_nc17','v2_nc17','r30','c1'])+'|'+str(r['J_changed'])+'/'+str(r['J_edges'])+'|\n'
text+="""
## 分母与交集

- inventory.tsv 逐一重验首次发布日期、坐标 SHA、装配 1 的唯一聚合物副本 A、正占有率模型 1、C1′、修饰、O3′–P 与旁观分子。15 项的 ordinal 1 均在 2023-01-18 至 2024-10-30。旁观分子一律不输入。8V1I、8V1H、8FZA、7SXP、7ZJ4 缺 C1′，包括坐标存在但占有率为零的情形。沿用 §59 范围，8UTG 只登记审计元数据，不进入结构预测、图生成或打分。7WII、7WIA、8XZR 只在另列的端基标准化层。5′ GTP 映射 G，保留共有原子和首磷酸相应原子。
- frozen 的 681 train、31 dev 逐条校对当时的 SHA 与 ordinal 1。仅使用允许的训练元数据和本次指定 ID。全部 15 项与这两组的连续链内 20-mer 及原链家族 ID 交集均为空，9 个入模项还通过了 16/18-mer 检查。declared.tsv 使用原建库 OMNI_FULL_MANIFEST 的家族字段，回核 712/712 历史标签一致。ID 表示相连的序列集合，未验证生物分类。标准 6 项仅有 3 个 ID，8UPT、9BUN、8HB8、9G7C 都落在 F02484。不能将 6 项解释为 6 个独立家族。亦无证据证明其他模型的全部历史训练序列与此集无交集。
- family.tsv 另存预注册的过宽题名、序列相似和相连标签检索结果。strata.tsv 的 overlap 只表示这个保守筛查命中。比如候选以同配体、不同类别的 preQ 或泛 tRNA 被收紧，题名中的菠菜叶绿体还会误中同名适配体。此列不能当成已确认的家族共享。叠加全部保守筛查后仅 9G7C 留下，差 −0.2259。完整碱基层去掉 8HB8 后为 0/5，均值差 −0.1937。无旁观分子标准层为 0/2，均值差 −0.1660。3 个端基标准化靶也为 0/3。sensitivity.tsv 列出全部读数。
- 8HB8 的 C1′ 和磷酸二酯连接完整，26、27 位缺碱基。按 §62 预设双方同掩码比较 53/55 位。complete_bases.tsv 记录遗漏。因匿名化推理之前已有 §59、§62 和前轮其他任务曝光，本次是配对发现集。依据参考答案筛选后重复使用只能用于探索。
- hpolish_rna v4_allh 作用于官方原生 CIF。几何安全从 6/27 到 27/27。非键合 <1.5 Å 与 <2 Å 分别从 50、212 到 0、0。四糖手性错误、断链前后均为 0。RNA Probe 冲突 1351 → 918，但 8FB3 的 Top1 种子 20270302 为 8 → 9。单轨 C1′ 误差最大绝对变化 0.00875 Å。6 靶 Top1 cWW 均值不变，lDDT30 均值 0.40269 → 0.40277。这些是局部、混合参考条件的描述，无法支持整体折叠提升。
- 8UPT 的 V 基线为 0.5882，单个读数超过 v2 0.4138。9G7C 的 V 为 0.3093，低于 v2 的 0.3509。不能借换先验或个例筛选挽救预注册的 RFM 主假说。J_2D_shuf 已在真值评分前按预测层锁定。8UPT 和 9G7C 的精确 J 满足至少半数换边，其他 7 个没有通过。分桶只作诊断。wave2.json 发射清单为空。
"""
with (D/'RESULTS.md').open('x') as f:f.write(text)
