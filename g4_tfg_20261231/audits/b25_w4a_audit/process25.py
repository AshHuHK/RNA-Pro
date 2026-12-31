"""Engineering counts and internal diagnostics. No reference outcome used in generation."""
from shared import *
from grade import gate,cross,paircheck

def verification():
    gate(A/'setrun1',False);gate(A/'setrun2')
    gate(E/'gpu1')
    paths=load(E/'gpu1/verified.json')
    assert paths['methods_sha']==sha(E/'locked.sha256')
    jobs=[j for j in grid() if j[0] in ('J','ion','replica')]
    assert len(jobs)==31
    allow={B3/'runlist_Post21.tsv',B6/'ccd.json',A11/'src/ccd_targets.json'}
    allow.update(data(j[1],j[3]) for j in jobs)
    assert paths['external_data']=={str(p.relative_to(T)):sha(p) for p in allow}
    assert paths['inventory']=={str(folder(j).relative_to(E)):sha(folder(j)/'SHA256SUMS') for j in jobs}
    assert set(tuple(x) for x in paths['groups'])=={(j[1],Z,j[3]) for j in jobs}
    inventory=load(A/'setrun2/verified.json')['inventory']
    rows=[]
    for j in grid():
        p,m=read_job(j)
        q,k,uid,e,arm,s=j
        if q=='S':
            assert inventory[uid+'/'+arm]==dict(path=str(p.relative_to(A)),sha=sha(p/'SHA256SUMS'))
        if arm!='C':continue
        qq=folder((q,k,uid,e,'T',s))
        a,b=[np.load(z/'force.npy',allow_pickle=False) for z in (p,qq)]
        assert a.shape==b.shape and a[:31].tobytes()==b[:31].tobytes()
        z=np.flatnonzero((a!=b).reshape(66,-1).any(axis=-1))
        assert not len(z) or z[0]>=31
        rows.append(dict(run=q,id=k,uid=uid,n_equal_before=31,first_unequal=int(z[0])+94 if len(z) else None,
                         n_diff_after=len(z),force_C=sha(p/'force.npy'),force_T=sha(qq/'force.npy')))
    assert len(rows)==32
    assert load(D/'cross.json')==json.loads(json.dumps(cross()))
    dup=paircheck(*[folder(j) for j in jobs if j[0]=='J' and j[2] in ('u06','u07') and j[4]=='T'])
    out('prefix',rows)
    save_json('execution',dict(A=sha(A/'SHA256SUMS'),methods_sha=sha(E/'locked.sha256'),n_groups=len(paths['groups']),
              external_data=paths['external_data'],duplicate_7QA2=dup,force_pairs=len(rows)))
def sm(rs):
    def count(fn):return sum(1 for r in rs if fn(r))
    def collect(k):return [r[k] for r in rs if r.get(k)!=None]
    def avg(k):
        a=collect(k);return mean(a) if a else None
    def total(k):
        a=collect(k);return sum(a) if a else None
    def high(k):
        a=collect(k);return max(a) if a else None
    return dict(n=len(rs),n_trajectories=len(set(r['trajectory'] for r in rs)),groups_full=total('groups_full'),
                matched_mean=avg('groups_matched'),intersection_mean=avg('best_intersection'),
                coord_assigned=total('coord_hit'),coord_possible=total('coord_total'),all_assigned_hit=total('coord_all'),
                covered_mean=avg('coord_covered'),kk_mean=avg('kk'),kk_window=total('pore_ok'),
                hog_double=total('hog_edges'),hog_true_membership=total('hog_true_set'),hog_correct_rings=total('hog_true_ring'),
                hog_correct_edges=total('hog_true_edge'),coord_tie=count(lambda r:r['coord_ties']>1),
                hog_tie=count(lambda r:r['hog_ties']>1),coord_gap=avg('coord_gap'),hog_gap=avg('hog_gap'),
                coord_change=total('coord_switch'),hog_change=total('hog_switch'),change_den=len(collect('coord_switch')),
                n_active=total('active'),nonzero=total('force_nonzero'),floor=total('floor'),capped=total('capped'),
                pre_min_fail=total('pre_min_fail'),max_subopt=high('selected_minus_min'),max_abs_energy_diff=high('logged_minus_min_abs'))
def diagnostic():
    rs=load(D/'dynamic_main.json')+load(D/'dynamic_controls.json')
    assert len(rs)==79*68 and not any(r['pre_min_fail'] for r in rs)
    byjob=collections.defaultdict(list);groups=collections.defaultdict(list);bytarget=[];grand=[]
    for r in rs:
        byjob[r['trajectory']].append(r)
        for phase in ([r['stage']] if r['stage']!='step' else ['step','late' if r['t']<25. else 'early']):
            groups[r['run'],r['arm'],r['size'],phase].append(r)
    for name,z in byjob.items():
        hv=[r for r in z if r['stage']=='step'];assert len(hv)==66
        for stage in ('step','late'):
            q=hv if stage=='step' else [r for r in hv if r['t']<25.]
            bytarget.append(dict(trajectory=name,stage=stage,**sm(q)))
    for (run,arm,size,phase),rr in groups.items():grand.append(dict(run=run,arm=arm,size=size,phase=phase,**sm(rr)))
    out('dynamic_groups',grand);out('dynamic_targets',bytarget)
    out('dynamic_endpoints',[r for r in rs if r['stage']!='step'])
    out('step_checks',[r for r in rs if r['stage']=='step'])
    print('assignments',len(rs),'n12',sum(r['size']==12 for r in rs),'endpoint differences',max(r.get('selected_minus_min',0) for r in rs),
          max(r.get('logged_minus_min_abs',0) for r in rs))
if __name__=='__main__':verification();diagnostic()
