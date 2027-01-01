"""Render audit tables from locked measurements; no pose selection or filtering."""
from tabulate82 import *
modes=[A0,O,A1,A2,A3];names={A0:'原始',O:'OpenMM',A1:'V4.0',A2:'V4.2 默认',A3:'V4.2 侧链'}
def fmt(v,n=6):
    if v is None or v=='':return '—'
    if isinstance(v,(float,np.floating)):return f'{v:.{n}f}'
    return str(v)
def num(q,k):
    if k in ('wall_median','body_median','solver_median'):return fmt(q[k],3)
    if k=='mode':return names[q[k]]
    if k=='status':return '/'.join(str(q[t]) for t in ['accepted','unchanged','rollbacks']) if q['mode'] not in (A0,O) else '—'
    if k=='flips':return '/'.join(str(q[t]) for t in ['sugar1','sugar2','sugar3','sugar4'])
    return fmt(q.get(k))
def grid(headers,rows):
    assert rows and all(len(q)==len(headers) for q in rows)
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']+['---:']*(len(headers)-1)]+rows)
def table(vs,heads,fields):
    return grid(heads.split(),[[num(q,k) for k in fields.split()] for q in vs])
def select(vs,pn,groups=['all'],rank='all'):
    return [q for q in vs if q['panel']==pn and q['group'] in groups and q['rank']==rank]
def main():
    f=load(S/'fold_summary.json');l=load(S/'legacy_summary.json')
    lines=[]
    def p(t):lines.append(t)
    def unit(pn,rank='all'):
        a=select(f,pn,rank=rank)
        p(table(a,'模式 分母 输出成功 接受/原样/回退 安全 窄窗安全 RNA<1.5 RNA<2 O3′短 O3′断 缺链 异常键 糖翻转1/2/3/4 Probe 升高轨',
                'mode n success status safe safe_narrow rr15 rr20 link_short link_break link_missing bond_bad flips probe_clashes probe_clashes_vs_raw_incr'))
        if pn=='RNP':
            p(table(a,'模式 界面<1.5 界面<2 蛋白跨残基<1.5 蛋白跨残基<2 加蛋白门安全 全图<1.5 全图<2 新增<1.5 新增<2 移动原子数 主链含CB最大Å 蛋白最大Å',
                    'mode rp15 rp20 pp15 pp20 safe_plus_pp pp_all15 pp_all20 pp_new15 pp_new20 p_moved bb_cb_max p_max'))
            p(table(a,'模式 界面lDDT15 Δ界面 最差Δ界面 Fnat ΔFnat 全参考Fnat 反向Fnat 半移Fnat Fnat为零轨 其中安全轨 蛋白lDDT15',
                    'mode i15 i15_vs_raw_delta i15_vs_raw_min fnat fnat_vs_raw_delta full_fnat fnat_reverse fnat_shift zero_fnat zero_fnat_safe p15'))
        p(table(a,'模式 RNA-lDDT30 ΔRNA 最差ΔRNA C1′RMSD ΔC1′ 个例最大ΔC1′ 主体秒 进程秒 墙钟秒 墙钟数 能量升高',
                'mode r30 r30_vs_raw_delta r30_vs_raw_min c1 c1_vs_raw_delta c1_vs_raw_max body_median elapsed_median wall_median wall_n energy_rise'))
    p('# §82　独立复验全表')
    p('以下均保留失败和回退，按初始底座的原生置信分锁定首选，分数相同时取较早种子。接受指交付修改，原样指原先通过，回退指未满足交付条件而保留输入。OpenMM 输出成功仅表示产生可读结果。Δ 为同轨相对原始结构的变化。距离单位 Å。表中“升高轨”指相对原始的 RNA Probe 坏接触数升高。')
    p('RNA 及界面安全要求无 <2 Å 跨残基非键碰撞、核苷内异常键、糖中心翻转、缺失或超出 [1.30,2.00] Å 的 O3′–P。窄窗另要求所有 O3′–P 在 [1.52,1.70] Å。加蛋白门再要求无跨残基蛋白非键 <2 Å。全图按 ff14SB 标准残基重原子键及肽键排除 1–2 对，包含残基内非键，保守计入近距 SG–SG。硫近邻敏感性另存 RNP_precision.tsv。')
    p('## 新 RNP 全量')
    unit('RNP')
    p('## 新 RNP 首选')
    unit('RNP','top1')
    p('## 新 RNP 分层')
    p('compact 对应原清单内三个紧凑界面，long 对应补充的三条较长链。drop8P7B 排除唯一存在远端 RNA 未观测位点的样本。')
    for rank in ['all','top1']:
        p('### '+('所有种子' if rank=='all' else '首选种子'))
        a=select(f,'RNP',['v2','v1def','compact','long','drop8P7B'],rank)
        p(table(a,'组别 模式 分母 安全 加蛋白门安全 界面<2 蛋白跨残基<2 Probe 升高轨 界面lDDT15 Fnat 主体秒',
                'group mode n safe safe_plus_pp rp20 pp20 probe_clashes probe_clashes_vs_raw_incr i15 fnat body_median'))
    p('## 单体 9 靶全量')
    unit('MON')
    p('## 单体 9 靶首选')
    unit('MON','top1')
    p('## 8UPT 较早种子复验')
    p('与上面 27 轨无重叠，单列 20270201 至 20270203，每底座三轨。')
    unit('old8UPT')
    p('## 配体和离子回归')
    p('PB 仅适用于配体。有效要求原冻结的配体安全标准和 L-RMSD <2 Å。RNA_MG2 另用离子匹配，空格以破折号表示不适用。T1 为历史压力组，未加入 66 轨主面板。')
    for rank in ['all','top1']:
        p('### '+('所有种子' if rank=='all' else '首选种子'))
        a=[w for pn in ['C4','X4','D2','T1'] for w in select(l,pn,rank=rank)]
        p(table(a,'分组 模式 分母 安全 窄窗安全 PB 有效 全<1.5 全<2 O3′短 O3′断 糖翻转1/2/3/4 Probe 升高轨 PLI L-RMSD RNA-lDDT30',
                'panel mode n safe safe_narrow pb_pass valid2 full15 full20 short_link break_link flips probe_clashes probe_clashes_vs_raw_incr pli lrms lddt30'))
        p(table(select(l,'D2',['RNA_MG2'],rank),'含镁模式 分母 安全 匹配2Å 匹配3Å Mg-F1-2 Mg-F1-3','mode n safe tp2 tp3 mg_f1_2 mg_f1_3'))
    p('## G4 与分日期阴性对照')
    p('本组使用固定轨迹和原主环标签，无首选重排。PreRegression 仅用于历史回归。G4 的 valid_rings 为环数，安全成栈按整条路径计。')
    p(table([q for pn in ['G4','PostGuard','PreRegression'] for q in select(l,pn)],'组别 模式 分母 安全 窄窗安全 安全成栈 安全环 安全边 反环向 错层 无掩码环 伪路径 全<1.5 全<2 Probe 升高轨 核心C1′',
            'panel mode n safe safe_narrow safe_path safe_rings safe_hits Jrev_path Jswap_path unmasked_rings false_paths full15 full20 probe_clashes probe_clashes_vs_raw_incr core_c1'))
    p('## 组内成对差值')
    p('下表先在家族内平均配对差值，再枚举全部家族符号翻转。首选保留各底座各靶的固定一轨。差值按前者减后者，Probe 越小越好。双侧 p 值为探索性统计，未校正多重比较。不同种子不作为独立家族，单体 7WIA 与 7WII 同属 THF-II。')
    c=read(S/'family_contrasts.tsv')
    rows=[]
    for q in c:
        pn=q['panel'];a,b=q['method'],q['reference'];t=q['endpoint']
        if q['group']!='all':continue
        if pn=='RNP' and (a,b) in [(A3,A2),(A3,A1),(A3,O),(A2,A1)] and t in ('safe','safe_plus_pp','probe_clashes','i15','fnat'):pass
        elif pn=='MON' and (a,b) in [(A2,A1),(A2,O)] and t in ('safe','probe_clashes','r30','c1'):pass
        elif pn=='G4' and (a,b)==(A2,A1) and t in ('safe_path','probe_clashes'):pass
        else:continue
        rows.append([pn,q['rank'],names[a],names[b],t,q['targets'],q['n_pos'],q['n_neg'],q['n_tie'],fmt(float(q['avg_change'])),fmt(float(q['p_signflip']))])
    p(grid('组别 排名 前者 后者 指标 家族数 正 负 平 家族均差 双侧p'.split(),rows))
    p('## 运行时间与复验')
    p('仅比较 CPU 处理阶段。主体秒为算法调用的中位耗时。OpenMM 包括加氢和力场建立，扣除脚本启动开销。hpolish 为进程内常驻调用，Python 及包导入开销另计。共享节点的原批次并发度变化，原始墙钟单列。下表固定每个靶 v2 第一颗种子，按任务绑定同一 CPU 后逐个运行各方法，9 个单体和 6 个 RNP 均不根据成绩筛选。V4.0 正式结果采用原 v0.1.0，计时重放采用 v0.2.0 兼容入口，逐份核对坐标。')
    times=read(S/'time_summary.tsv')
    p(grid('组别 模式 样本 主体中位秒 进程墙钟中位秒 逐对OpenMM耗时比中位数'.split(),[[v['panel'],names[v['mode']],v['n']]+[fmt(float(v[k]),3) if v[k] else '—' for k in ['median_body','median_wall','median_ratio_om_to_method']] for v in times]))
    save(D/'RESULTS.md',('\n\n'.join(lines)+'\n').encode())
if __name__=='__main__':main()
