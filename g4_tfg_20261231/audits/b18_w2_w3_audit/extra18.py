"""Post-lock geometry diagnostics requested at §17. No slot or trajectory is reselected."""
from common18 import *
from compaction import bound
from wave2 import VR,PA
def evaluate_slots(records):
    slots=[];layer_details=[]
    for r in records:
        if r['phase']!='oof' or r['variant']!='Q':continue
        k=r['id'];n=r['slot'];s=r['stage']
        p=T/r['source']
        with np.load(p) as d:x=frozen.atoms(d,0,IDX[k]['seq'])
        q=O[k]['candidates'][n-1]['candidate']['rings']
        g=frozen.rings(x,q)
        with np.load(p.parent/(s+'_ions.npz')) as z:ions=z['xyz'][0].astype(float)
        distances=[]
        for a,b in zip(q,q[1:]):
            octet=frozen.points(x,[(i,'O6') for i in a+b])
            d=np.linalg.norm(octet[None]-ions[:,None],axis=2)
            distances.append(dict(count=((d>=2.5)&(d<=3.2)).sum(-1).tolist(),mean=d.mean(-1).tolist(),
                mid=np.linalg.norm(octet.mean(0)-ions,axis=-1).tolist(),cost=(.5*np.square(d-np.clip(d,2.5,3.2)).mean(-1)).tolist()))
        slots.append(dict(id=k,slot=n,stage=s,score=r['ranking_score'],layers=len(q),edges_input=g['hits'],input_rings=g['valid'],
            path_input=g['path_ok'],edges_truth=r['hits'],rings_truth=r[VR],path_truth=r[PA],core=r['rms_core_AA'],
            cww=r['n_cww'],cww_tp=r['cww_tp'],cww_ref=r['cww_gold'],clashscore=r['clashscore'],
            geometry_input=distances,omitted_gaps=r['omitted_gaps'],assignment_ties=r['assignment_ties']))
        for graph,Q in [('input',q),('label',IDX[k]['rings0'])]:
            for i,row in enumerate(Q):
                t=frozen.rings(x,[row])
                st=frozen.stack(x,row,Q[i+1]) if i+1<len(Q) else {}
                layer_details.append(dict(id=k,slot=n,stage=s,graph=graph,layer=i,indices=row,contacts=t['dist'],hits=t['hits'],
                    plane=t['plane'][0],valid=t['valid'],next_stack=st.get('ok'),next_heights=st.get('heights'),next_offsets=st.get('offset'),tilt=st.get('tilt')))
    assert len(slots)==88
    output('geometry_oof',slots);output('geometry_layers',layer_details)
    return slots
def more(records):
    values={(r['phase'],r['id'],r['seed'],r['slot'],r['stage'],r['variant']):r for r in records if r['phase']!='negative'}
    comparisons=[]
    for (phase,k,s,n,t,u),guide in values.items():
        if u!='Q' or (phase=='oof' and (k,n) not in selected()):continue
        for target in ('K2','Jrev','Jswap'):
            match=values[phase,k,s,0 if target=='K2' else n,t,target]
            assert match['tape']==guide['tape']
            limits=bound(match)
            comparisons.append(dict(phase=phase,id=k,seed=s,slot=n,stage=t,control=target,
              guide_rings=guide[VR],guide_paths=guide[PA],ctrl_rings=match[VR],ctrl_paths=match[PA],
              **limits,beyond_uniform=guide[VR]>limits['scale_upper'],ratio_rg=guide['rg']/match['rg'],
              ratio_core_rg=guide['rg_core']/match['rg_core'],guide_hits=guide['hits'],ctrl_hits=match['hits'],
              guide_dropped=guide['dropped'],ctrl_dropped=match['dropped'],guide_inserted=guide['injected'],ctrl_inserted=match['injected']))
    assert len(comparisons)==(len(selected())+6)*6
    output('isotropic_bound',comparisons)
if __name__=='__main__':
    data=load(D/'endpoints.json')
    evaluate_slots(data);more(data)
def violations(records):
    from distortion import anatomy
    from scipy.spatial import cKDTree
    failures=[]
    for z in records:
        if z['stage']!='polished' or z['safe7_full']:continue
        k=z['id'];s=W3[k] if z['phase']=='negative' else IDX[k]['seq']
        with np.load(T/z['source']) as data:x=frozen.atoms(data,0,s)
        keys=list(x);pairs=[]
        for i,j in cKDTree(frozen.points(x,keys)).query_pairs(2.):
            m,a=keys[i];n,b=keys[j]
            if n<m:m,n,a,b=n,m,b,a
            if m==n or (m+1==n and (a,b)==("O3'",'P')):continue
            d=frozen.d(x,m,n,a,b)
            if d<2:pairs.append([d,s[m]+str(m+1),a,s[n]+str(n+1),b])
        assert len(pairs)==z['lt20'] and sum(r[0]<1.5 for r in pairs)==z['lt15']
        q={t:z[t] for t in ('phase','id','seed','slot','variant','full_lt15','full_lt20','ion_lt15','ion_lt20','missing_link','short_lt13','break_gt2','c1_wrong','outliers','bond_max','n_rejected','backtracks','n_bad_tails','last_bad','clashscore','pred_sha')}
        failures.append(dict(q,rna_pairs_1based=sorted(pairs)))
    if failures:output('failures',failures)
if __name__=='__main__':violations(data)
