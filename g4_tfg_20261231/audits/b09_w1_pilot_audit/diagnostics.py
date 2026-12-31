"""Additional failure-mode tables. Retain all paired cases, including zeros."""
from report import *
def ion_contacts(rs):
    rows=[]
    for r in rs:
        if r['phase']!='ion' or r['arm']=='RNA':continue
        k=r['id']; f=T/r['source']
        with np.load(f) as data:x=frozen.atoms(data,0,IDX[k]['seq'])
        with np.load(f.with_name(r['stage']+'_ions.npz')) as data:ions=data['xyz'][0].astype(float)
        ds=[]
        for i,p in enumerate(ions):
            for (res,n),pos in x.items():ds.append([i,res,n,float(np.linalg.norm(p-pos))])
            for j,z in enumerate(ions[:i]):ds.append([i,j,'ion',float(np.linalg.norm(p-z))])
        bad=sorted([y for y in ds if y[-1]<2],key=lambda y:y[-1])
        assert len(bad)==r['ion_lt20']
        _,short=anatomy(k,f)
        rows.append(dict(id=k,seed=r['seed'],arm=r['arm'],stage=r['stage'],hits=r['hits'],valid=r['valid'],
                       safe_rna=r['safe7'],safe_full=r['safe7_full'],ion_lt20=len(bad),ion_contacts=bad,
                       rna_lt20=len(short),adjacent=sum(v[2]-v[0]==1 for v in short),
                       nearest_rna_clash=min(short,default=None,key=lambda x:x[-1]),outliers=r['outliers'],
                       bad_bonds=r['intra_out'],clashscore=r['clashscore'],max_mid=r['max_mid'],
                       min_o6=r['assigned_d8_min'],max_o6=r['assigned_d8_max']))
    out('ion_clashes',rows)
def directional(rs):
    matched=[]
    seek={(r['id'],r['arm'],r['budget'],r['stage']):r for r in rs if r['phase']=='pilot'}
    for k in G5:
        for b in (.14,.25):
            for st in STAGES:
                q,v,j=[seek[k,arm,b,st] for arm in (A2,J1,J2)]
                val=seek[k,'Native',0.,'raw']
                assert val['tape']==q['tape']==v['tape']==j['tape']
                # Difference-in-differences cancels shared edges and generic contacts.
                spec=(q['dropped']-q['injected'])-(j['dropped']-j['injected'])
                rev=(q['hits']-q['Jrev_hits'])-(v['hits']-v['Jrev_hits'])
                matched.append(dict(id=k,group=q['target_group'],budget=b,stage=st,
                    q_hits=q['hits'],rev_true=v['hits'],swap_true=j['hits'],q_rev=q['Jrev_hits'],rev_self=v['Jrev_hits'],
                    q_removed=q['dropped'],q_added=q['injected'],swap_removed=j['dropped'],swap_added=j['injected'],
                    swap_self=j['Jswap_hits'],swap_shared=j['shared'],q_shared=q['shared'],
                    select_swap=spec,select_rev=rev,denom_swap=4,denom_rev=q['n_edge'],q_safe=q['safe7'],
                    rev_safe=v['safe7'],swap_safe=j['safe7'],rg_native=val['rg'],rg_q=q['rg'],rg_rev=v['rg'],rg_swap=j['rg'],
                    core_rg_native=val['rg_core'],core_rg_q=q['rg_core'],core_rg_rev=v['rg_core'],core_rg_swap=j['rg_core']))
    out('specificity',matched)
    for stage in STAGES:
        for b in (.14,.25):
            z=[v for v in matched if v['stage']==stage and v['budget']==b and v['group']=='main']
            print('specificity',stage,b,{key:sum(r[key] for r in z) for key in ['q_removed','q_added','swap_removed','swap_added','swap_shared','select_swap','select_rev']})
if __name__=='__main__':
    from distortion import anatomy
    assert not (B9/'SHA256SUMS').exists()
    rs=load(B9/'endpoints.json')
    ion_contacts(rs);directional(rs)
