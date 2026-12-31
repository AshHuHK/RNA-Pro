"""Generate the human-readable target matrix without optimizing over samples."""
from tables import *
def head(labels):
    return ['| '+' | '.join(labels)+' |','|'+'|'.join(['---']*len(labels))+'|']
def line(cells):return '| '+' | '.join(str(z) for z in cells)+' |'
def fmt(r):
    label=('✓' if r['safe_path_full'] else '·') if r['safe7_full'] else '×'
    return f"{r['safe_valid_full']}{label} / {r['hits']} / {r['rms_core_AA']:.2f}"
def build(b,versions):
    titles={'v05':'v0.5','v1':'v1-default','v2':'v2'}
    yield '# Wave 6A 逐靶对照'
    yield ''
    yield '表格每格按顺序给出安全主环数、主图真边数、核心重原子 RMSD（Å）。✓ 表示完整安全路径，· 表示过七门但未成完整路径，× 表示七门未通过。真边与 RMSD 仍按实际坐标计算。主图每层 4 条有向边。星号列标记 clean18。'
    yield ''
    yield '扩展图、可观测 C1′ 数、全链 RMSD、lDDT30、cWW 及置信度见 [逐靶宽表](target_matrix.tsv)。[逐终态长表](endpoints.tsv) 可按实体、种子、阶段筛选。'
    for t in ['polished','raw']:
        for s in (Y,Z):
            for e in ents(s):
                yield ''
                yield '## '+('尾修' if t=='polished' else '原始')+f' · {s} · {e}'
                yield ''
                yield from head(['靶','族','★','层']+[titles[v] for v in versions])
                for k in IDS:
                    yield line([k,IDX[k]['family'],'★' if IDX[k]['clean18'] else '',len(primary(k))]+[fmt(b[v,k,s,e,t]) for v in versions])
                yield ''
                yield from head(['组别','底座','过门','安全环','路径','真边','核心 Å','C1′ Å','lDDT30','cWW','Probe'])
                for name,ks in PANELS.items():
                    for v in versions:
                        a=aggregate(select(b,v,s,e,t,ks))
                        ratio=lambda i,j:f"{a[i]}/{a[j]}"
                        yield line([name,titles[v],ratio('safe7_full','n'),ratio('safe_valid_full','n_ring'),ratio('safe_path_full','n'),
                                    ratio('hits','n_edge'),f"{a['rms_core_AA']:.3f}",f"{a['rms_C1']:.3f}",f"{a['lddt30']:.3f}",
                                    ratio('cww_tp','cww_gold') if a['cww_gold'] else '—',f"{a['clashscore']:.2f}"])
if __name__=='__main__':
    check_process();b=read_result(VERSIONS)
    with (D/'MATRIX.md').open('x') as f:print(*build(b,VERSIONS),sep='\n',file=f)
