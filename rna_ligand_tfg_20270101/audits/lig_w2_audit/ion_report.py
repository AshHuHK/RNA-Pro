"""Compare RNA-only energy adapter with fixed metal positions as a labelled sensitivity analysis."""
from scoring import *
from statistics import mean
Z=X/'ion_sensitivity'
def path(r):return Z/r['target']/str(r['seed'])/r['state']/r['arm']/'raw.npz'
def adapted():
    code=inspect.getsource(measure_ions)
    s="I/'results'/k/str(r['seed'])/a/'raw.npz'"
    assert code.count(s)==1
    # Same scorer and same reference mapping. Only the local path to a prediction differs.
    fn={};exec(compile(code.replace(s,'path(r)'),'<ion_sensitivity_path>','exec'),globals(),fn)
    return fn['measure_ions']
def main():
    init=load(X/'ion_seeds.json');jobs=[];cache={q['raw_sha']:q for q in init}
    for q in load(X/'rank_ion.json')['ranks']:
        root=Z/q['target']/str(q['seed'])
        w=load(root/('status_'+q['arm']+'.json'))
        assert w['source']==q['raw_sha']
        for stage in ['fixed_budget','with_rollback']:
            r=dict(q,state=stage,raw_sha=w[stage+'_sha'],skip=w['skipped'],rollback=w['rollback'])
            p=path(r);assert sha(p)==r['raw_sha']
            if r['raw_sha'] not in cache:cache[r['raw_sha']]=adapted()(r)[0]
            t=cache[r['raw_sha']]
            assert t['safe']==w['raw' if stage=='with_rollback' and w['rollback'] else 'fixed_budget']['safe']
            jobs.append((p,q['target'],r['raw_sha']))
            if len(jobs)==1:out=[]
            out.append(dict(t,**r))
    dedup={q[-1]:q for q in jobs};annotations(list(dedup.values()))
    for r in out:r.update(lw_scores(r['target'],r['raw_sha']))
    table(X/'ion_sensitivity.tsv',out)
    combined=[dict(q,state='raw') for q in init]+out
    summary=[]
    for t in ['raw','fixed_budget','with_rollback']:
        for arm in ['RNA','RNA_MG2']:
            for selector in ['top1','paired']:
                a=[r for r in combined if r['state']==t and r['arm']==arm and (selector=='paired' or r['rank']==1)]
                z=dict(state=t,arm=arm,selection=selector,n=len(a))
                for k in 'safe safe_narrow full15 full20 rr20 ri20 ii20 outside_narrow break_link short_link missing_link tetra_fail bond_bad tp2 tp3 probe_clashes predicted_bridges'.split():
                    z[k]=sum(r[k] for r in a)
                for k in 'c1 lddt30 cww_f1 nc17_f1 all_f1_2 all_f1_3 all_safe_f1_2 all_safe_f1_3 clashscore'.split():
                    v=[r[k] for r in a if r[k] is not None];z[k]=mean(v) if v else None
                summary.append(z)
                print(t,selector,arm,'safety',z['safe'],'<2',z['full20'],'TP',z['tp2'],z['tp3'],'L',z['lddt30'],'safe-F1',z['all_safe_f1_2'],z['all_safe_f1_3'])
    table(X/'d2_summary.tsv',summary)
    table(X/'d2_top1.tsv',[r for r in combined if r['rank']==1])
if __name__=='__main__':main()
