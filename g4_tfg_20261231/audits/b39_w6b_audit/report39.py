"""Generate no-force readouts with independent time strata, not Oracle samples."""
from tables import *
def line(seq):return '| '+' | '.join(map(str,seq))+' |'
def head(seq):return [line(seq),'|'+'|'.join(['---']*len(seq))+'|']
def fmt(a,f,n=3):return '—' if a[f]=='' else f"{float(a[f]):.{n}f}"
def frac(a,f,d):return f"{a[f]}/{a[d]}" if int(a[d]) else '—'
def make(b):
    dat=rows(D/'panels.tsv')
    eq=rows(D/'equal_family.tsv')
    groups=rows(D/'paired_groups.tsv')
    paired=rows(D/'paired_macro.tsv')
    yield '# 三颗新种子独立确证 · v1-default 无力对照'
    yield ''
    yield '仅用 20261240、20261241、20261242。三次同靶均值用于评价采样复现。累计分母表示靶与种子组合数，独立靶仍为 12 个。所有非安全结构保留分母，真边与连续误差使用全部坐标。All12、clean18、pure、stem 分别为全体、历史筛选集、无和有旁侧 cWW 标注。后两者为互斥组，clean18 与其重叠。'
    for t in ('polished','raw'):
        yield ''
        yield '## '+('HpolishV2 尾修' if t=='polished' else '原始预测')
        yield ''
        for panel in PANELS:
            yield '### '+panel
            yield ''
            yield from head(['种子','实体','过门','主环','路径','扩展环','扩展路径','真边','核心 Å','C1′ Å','lDDT30','cWW','Probe'])
            for a in dat:
                if a['stage']!=t or a['panel']!=panel:continue
                yield line([a['seed'].replace('all3','合计'),a['entity'],frac(a,'safe7_full','n'),frac(a,'safe_valid_full','n_ring'),frac(a,'safe_path_full','n'),
                  frac(a,'ext_safe_valid_full','ext_n_ring'),frac(a,'ext_safe_path_full','n'),frac(a,'hits','n_edge'),
                  fmt(a,'rms_core_AA'),fmt(a,'rms_C1'),fmt(a,'lddt30'),frac(a,'cww_tp','cww_gold'),fmt(a,'clashscore',2)])
            yield ''
        yield '### 八家族等权'
        yield ''
        yield '过门、环、路径、cWW 均为家族内比率再平均，只有提供 cWW 标注的家族计入该列。'
        yield ''
        yield from head(['种子','实体','过门','主环','路径','扩展环','扩展路径','核心 Å','C1′ Å','lDDT30','cWW','Probe'])
        for a in eq:
            if a['stage']==t:yield line([a['seed'].replace('all3','三次均值'),a['entity']]+[fmt(a,k) for k in ('gate','rings','path','ext_rings','ext_path','rms_core_AA','rms_C1','lddt30','cww','clashscore')])
        yield ''
        yield '### K2 减去同种子参照'
        yield ''
        yield from head(['种子','参照','主环变化','路径变化','核心 Δ Å','改善靶 /12','等族核心 Δ Å','改善族 /8','C1′ Δ Å','lDDT30 Δ'])
        for a in groups:
            if a['stage']==t and a['panel']=='All12':
                yield line([a['seed'],a['vs_entity'],a['delta_safe_valid_full'],a['delta_safe_path_full'],fmt(a,'delta_rms_core_AA'),a['wins_rms_core_AA'],
                        fmt(a,'equal_family_delta_rms_core_AA'),a['family_wins_rms_core_AA'],fmt(a,'delta_rms_C1'),fmt(a,'delta_lddt30')])
        yield ''
        yield '### 逐靶三次合计'
        yield ''
        yield '每格为安全主环总数、完整安全路径总数、核心 RMSD 均值（Å），分母是每次主环数的三倍及 3 次路径判定。'
        yield ''
        yield from head(['靶','族','环分母','RNA','K2','LI2','未过门的实体与种子'])
        for k in IDS:
            cols=[];fails=[]
            for e in ents(0):
                rs=[b[V,k,s,e,t] for s in SEEDS];g=aggregate(rs)
                cols.append(f"{g['safe_valid_full']} / {g['safe_path_full']} / {g['rms_core_AA']:.3f}")
                fails.extend(e+' '+str(r['seed']) for r in rs if not r['safe7_full'])
            yield line([k,IDX[k]['family'],3*len(primary(k)),*cols,', '.join(fails) or '—'])
if __name__=='__main__':
    check_process()
    text='\n'.join(make(confirm()))+'\n'
    assert len(text.splitlines())>160
    with (D/'CONFIRM.md').open('x') as f:f.write(text)
