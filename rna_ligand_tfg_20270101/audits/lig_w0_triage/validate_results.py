"""Recompute success counts, annotation F1, composition effects and all gates from the saved evidence."""
from lig_eval_core import *
from lock import guard,arms,seeds,models,sentinel,pair,check_gate,jobs
from itertools import product
guard(D,'ranking.sha256');guard(D,'methods.sha256')
q=load(D/'ranking.json'); m=load(D/'seeds.json')
assert len(m)==96 and [r['id'] for r in m]==[r['id'] for r in q]
for base,d in models.items():
    assert guard(d)==load(D/'pairing.json')['pins'][base]
    assert len(sentinel(base))==2
    for j,b in jobs(d):assert len(check_gate(j,b))==3
    for name,seed in product(Q,seeds):
        for row in pair(base,name,seed):
            rank=next(r for r in q if r['id']==row['id'])
            assert all(rank[k]==v for k,v in row.items())
for r,s in zip(q,m,strict=True):
    z=load(D/'per_pose'/(r['id']+'.json'));u=z['metrics'];g=z['details']
    assert z['locked']==r and all(s[k]==v for k,v in u.items())
    assert len(g['links'])+s['missing_link']==s['n_nt']-1
    for d in [1.5,2.0]:
        t=str(int(d*10))
        counts=collections.Counter(k for k,x,y,v in g['collisions'] if v<d)
        assert all(s[k+t]==counts[k] for k in ['rr','ll','rl','ri','li','ii'])
        assert s['full'+t]==sum(counts.values()) and s['noion'+t]==sum(counts[k] for k in ['rr','ll','rl'])
    assert s['bond_bad']==len(g['bond_errors']) and len(g['sugar'])==s['tetra_fail']==sum(s['sugar'+str(i)] for i in range(1,5))
    for tag,add in [('full',''),('noion','_noion')]:
        t=g['pb_'+tag]
        passed=all(v is True for v in t['tests'].values()) and len(t['tests'])==22
        assert passed==s['pb_pass' if tag=='full' else 'pb_noion']
        chem=passed and not (t['lig_stereo'] or t['lig_ez'])
        okay=chem and not any([s['missing_link'],s[tag+'20'],s['bond_bad'],s['tetra_fail']]) and all(1.3<=v<=2 for _,v in g['links'])
        assert okay==s['safe'+add] and (okay and s['lrms']<2)==s['valid'+add]
    for k in ('cww','nc17','fr_cww','fr_nc17','rna_cww','rna_nc17'):
        n=s[k+'_true']+s[k+'_pred']
        assert s[k+'_f1']==(2*s[k+'_tp']/n if n else None)
    assert s['A']==(s['pocket_c1']>2.5 or any(s[k+'_true']>=3 and s[k+'_f1']<.5 for k in ('cww','nc17')))
    assert s['B']==(s['lrms']>=2 and s['pocket_c1']<2.5)
    assert s['D']==(s['lrms']<2 and not s['safe'])
for base,arm in product(models,arms):
    for omit in (False,True):
        table=next(r for r in read(D/'panel.tsv') if r['base']==base and r['arm']==arm and r['selection']=='top1' and r['omit_8U5J']==str(omit))
        counts=collections.Counter()
        for k in Q:
            if omit and k=='8U5J':continue
            group=sorted((s for s in m if (s['base'],s['target'],s['arm'])==(base,k,arm)),key=lambda s:(-s['ranking_score'],s['seed']))
            assert [s['rank'] for s in group]==[1,2,3]
            first=group[0]
            for key in ('A','B','D','safe','geo2','geo4','valid','valid_noion'):counts[key]+=int(first[key])
            counts['C']+=int(first['lrms']>=2 and any(t['lrms']<2 for t in group))
            counts['any_valid']+=int(any(t['valid'] for t in group))
            counts['C_valid_gap']+=int(not first['valid'] and any(t['valid'] for t in group))
        assert all(counts[k]==int(table[k]) for k in counts)
for r in read(D/'E_changes.tsv'):
    x,y=[next(s for s in m if s['base']==r['base'] and s['target']==r['target'] and s['seed']==int(r[c]) and s['arm']==a) for a,c in zip(arms,['seed_L0','seed_MG'])]
    assert y['lrms']-x['lrms']==float(r['d_lrms']) and y['valid']-x['valid']==int(r['d_valid'])
    if r['selection']=='same_seed':assert x['seed']==y['seed']
    else:assert x['rank']==y['rank']==1
print('PASS 96 locked inputs and outputs, 48 matched pairs, 4 sentinels, 12 gates, 32 ranks, all group counts and 64 Mg contrasts.')
