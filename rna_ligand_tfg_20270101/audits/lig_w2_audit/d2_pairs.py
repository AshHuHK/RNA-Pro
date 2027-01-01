"""D2 target-specific effects. Diagnostic only, no ligand-test imputation."""
from common import *
from statistics import mean
def contrasts():
    rows=load(X/'ion_seeds.json')
    pairs=[];summary=[]
    for selection in ('top1','paired','RNA_top1_fixed'):
        def group(arm):
            return {(r['target'],0 if selection=='top1' else r['seed']):r for r in rows if r['arm']==arm and (selection!='top1' or r['rank']==1)}
        a,b=group('RNA'),group('RNA_MG2')
        assert a.keys()==b.keys()
        for k in sorted({r['target'] for r in rows}):
            block=[]
            for t in a:
                if t[0]!=k or (selection=='RNA_top1_fixed' and a[t]['rank']!=1):continue
                x=a[t];y=b[t]
                alarm=[j for j in ('full15','full20','break_link','short_link','missing_link','bond_bad','tetra_fail') if y[j] and not x[j]]
                block.append(dict(rule=selection,target=k,seed=y['seed'],rna_seed=x['seed'],new=alarm,lost_safe=x['safe'] and not y['safe'],
                    **{'delta_'+j:y[j]-x[j] for j in ('lddt30','c1','cww_f1','nc17_f1','all_safe_f1_2','all_safe_f1_3','full15','full20','probe_clashes')}))
            assert len(block)==(3 if selection=='paired' else 1)
            pairs.extend(block)
        z=[r for r in pairs if r['rule']==selection]
        for omit in ['',*sorted({r['target'] for r in z})]:
            q=[r for r in z if r['target']!=omit]
            diff={k:mean(r[k] for r in q) for k in q[0] if k.startswith('delta_')}
            win=len(set(r['target'] for r in q if r['delta_all_safe_f1_2']>0))
            loss=sum(r['lost_safe'] for r in q);red=sum(bool(r['new']) for r in q)
            summary.append(dict(rule=selection,omit=omit,n=len(q),alerts=red,lost_safe=loss,wins=win,**diff,
                  passed=win>=2 and diff['delta_lddt30']>=-.01 and diff['delta_all_safe_f1_2']>=.1 and not red))
    return pairs,summary
def verify_counts():
    z=load(X/'ion_seeds.json');hits=[]
    for r in z:
        s=load(X/'ion_details'/(r['raw_sha']+'.json'))
        assert all(t>0 for t in s['occupancy'])
        for c in ('2','3'):
            v=s['pairs'][c];assert r['tp'+c]==len(v)
            if not v:continue
            for i,j,x in v:
                assert s['elements'][j]=='MG' and 0<=x<=float(c) and x==s['d'][i][j]
                hits.append(dict(target=r['target'],seed=r['seed'],rank=r['rank'],threshold=c,distance=x,ref=s['ion_ids'][j],safe=r['safe']))
    return hits
if __name__=='__main__':
    pairs,summary=contrasts();hits=verify_counts()
    for s in summary:
        if not s['omit']:print(dump(s))
    print(dump(hits))
    table(X/'d2_paired.tsv',pairs);table(X/'d2_leave_out.tsv',summary);put(X/'d2_hits.json',hits)
