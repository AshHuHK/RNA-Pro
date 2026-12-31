"""Recheck all coordination choices from logged distances, and endpoint quartet costs from atoms."""
from shared import *
from itertools import product
f=np.float32
@lru_cache(None)
def pairs():
    # Enumerate K0's 8 positions first. K1 must bind the unassigned four, then four of K0's eight.
    U=set(range(12));options=[]
    for x in combinations(range(12),8):
        y=U-set(x)
        for overlap in combinations(x,4):
            one=sorted(set(x)-set(overlap))
            options.append(([list(overlap),one,sorted(y)],list(x)+[12+i for i in sorted(y|set(overlap))]))
    options.sort(key=lambda t:t[0])
    assert len(options)==34650
    return [a for a,b in options],np.array([b for a,b in options],np.int32).T.copy()
def well(x,lo,hi):
    x=np.asarray(x,dtype=f)
    return (x-np.clip(x,f(lo),f(hi)))**2*f(.5)
def eight(w):
    return ((w[0]+w[1])+(w[2]+w[3]))+((w[4]+w[5])+(w[6]+w[7]))
def coord(c,n):
    x=np.array(c['all_d'],f)
    assert x.shape==(2,n) and np.isfinite(x).all()
    costs=well(x,2.5,3.2)
    if n==12:
        G,tab=pairs()
        d=costs.reshape(-1)[tab]
        raw=eight(d[:8])+eight(d[8:])+well(f(c['kk']),3.,4.)
        arr=raw*(f(1.)/f(17.));best=int(arr.argmin())
        assert G[best]==c['groups']
        selected=[tab[:8,best].tolist(),(tab[8:,best]-12).tolist()]
        which=[0,1]
    else:
        raw=eight(costs.T);arr=raw/f(8.);best=int(arr.argmin())
        selected=[list(range(n))];which=[best]
        assert c['groups']==[] and c['ion']==best
    assert len(arr)==c['candidates'] and c['indices']==selected and best==c['best_idx']
    assert float(arr[best])==c['loss'] and int((arr==arr[best]).sum())==c['ties']
    assert f(np.partition(arr,1)[1]-arr[best])==c['gap']
    ok=(x>=f(2.5))&(x<=f(3.2));sel=np.zeros_like(ok)
    for ion,v in zip(which,selected):sel[ion,v]=True
    assert x[sel].tolist()==sum(c['contacts'],[])
    assert (ok&sel).sum(1).tolist()==c['by_ion'] and int((ok&sel).sum())==c['in_window']
    assert ok.sum()==c['all_hits'] and ok.any(0).sum()==c['all_covered'] and (ok&sel).any(0).sum()==c['assigned_covered']
    return int(raw[best]>raw.min())
@lru_cache(None)
def covers(n):
    # Minimum ring direction for each quartet and every unordered partition.
    quads=list(combinations(range(n),4))
    ids={q:i for i,q in enumerate(quads)}
    def rec(S):
        if not S:
            yield [];return
        for q in combinations(sorted(S),4):
            if q[0]!=min(S):break
            for more in rec(S-set(q)):yield [ids[q]]+more
    P=np.array(list(rec(set(range(n)))),np.int32)
    V=np.array([[(q[0],)+v for v in permutations(q[1:])] for q in quads],np.int32)
    assert len(P)==(5775 if n==12 else 35)
    return P,V
def endpoint(p,st,s,c,h):
    k=p.parents[2].name
    with np.load(p/(st+'.npz')) as a:x=frozen.atoms(a,0)
    with np.load(p/(st+'_ions.npz')) as a:ions=a['xyz'][0].astype(float)
    def get(name):return np.array([x[i,name] for i in s],float)
    def dist(a,b):return np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1)
    n=len(s);o=get('O6');d=dist(ions,o)
    assert np.allclose(d,c['all_d'],rtol=2e-6,atol=1e-6) and same(np.linalg.norm(ions[0]-ions[1]),c['kk'])
    hh=np.stack([dist(get('N1'),o),dist(get('N2'),get('N7'))],axis=-1)
    i,j=np.array(h['edges']).T
    assert np.allclose(hh[i,j],h['contacts'],rtol=2e-6,atol=1e-6)
    C=.5*((hh-np.clip(hh,2.5,3.3))**2).mean(-1)
    parts,rr=covers(n)
    costs=C[rr,np.roll(rr,-1,axis=-1)].sum(-1)
    optimum=costs.min(1)[parts].sum(1).min()/n
    picked=C[i,j].mean()
    assert same(optimum,h['loss']) and same(picked,optimum)
    return float(picked-optimum),abs(float(h['loss'])-float(optimum))
def analyze(j):
    q,k,uid,e,arm,S=j
    p,m=read_job(j);s=sorted(S);n=len(s)
    timepoints=temps(data(k,e));on=[(i,float(t)) for i,t in enumerate(timepoints) if 1.2<=t<=140.]
    assert [i for i,t in on]==list(range(94,160)) and sum(t<25 for i,t in on)==35
    assert [i for i,t in enumerate(timepoints) if t<1.2]==list(range(160,200))
    logs=load(p/'forces.json');diag=load(p/'diagnostics.json');updates=load(p/'step_stats.json')
    forces=np.load(p/'force.npy',allow_pickle=False)
    assert m['vjps']==len(updates)==len(logs)==len(forces)==66
    assert forces.dtype==np.float32 and forces.shape==(66,1,m['atoms'],3) and np.isfinite(forces).all()
    true=set(tuple(e) for z in ex(k) for e in frozen.edges(z))
    layers={frozenset(z) for z in ex(k)}
    def oriented(cycle):
        i=cycle.index(min(cycle));return tuple(cycle[i:]+cycle[:i])
    directed={oriented(x) for x in ex(k)}
    P,V=covers(n)
    out=[]
    for ii,row in enumerate(logs+[diag['raw'],diag['polished']]):
        st='step' if ii<66 else STAGES[ii-66]
        c,h=row['coord'],row['hog']
        pre=coord(c,n)
        assert h['candidates']==len(P)*6**(n//4)
        z=h['best_idx']
        rr=[V[k1,a1].tolist() for k1,a1 in zip(P[h['partition_idx']],h['orientations'])]
        assert z==h['partition_idx']*6**(n//4)+sum(v*6**i for i,v in enumerate(reversed(h['orientations'])))
        assert h['rings']==rr and h['edges']==[list(edge) for r in rr for edge in frozen.edges(r)]
        hh=np.array(h['contacts'],dtype=f)
        assert hh.shape==(n,2) and np.isfinite(hh).all()
        pc=well(hh,2.5,3.3).mean(-1)
        assert np.allclose(pc,h['selected_costs'],rtol=1e-6,atol=1.e-7)
        assert same(float(pc.mean()),h['loss'])
        inside=(hh>=f(2.5))&(hh<=f(3.3))
        assert h['in_window']==int(inside.sum()) and h['both']==int(inside.all(1).sum())
        groups=[set(x) for x in c['groups']]
        exact=sum(set(x) in groups for x in rr) if groups else None
        ov=max(sum(len(x.intersection(y)) for x,y in zip(groups,v)) for v in permutations(rr)) if groups else None
        assert exact==row['groups_matched'] and ov==row['best_intersection']
        global_rings=[[s[i] for i in z] for z in rr]
        dat={**record(j),'stage':st,'coord_loss':c['loss'],'hog_loss':h['loss'],
             'coord_ties':c['ties'],'hog_ties':h['ties'],'coord_gap':c['gap'],'hog_gap':h['gap'],
             'coord_hit':c['in_window'],'coord_total':c['total'],'coord_covered':c['assigned_covered'],
             'raw_covered':c['all_covered'],'coord_all':int(c['in_window']==c['total']),
             'ion':c['ion'],'hits_0':c['by_ion'][0],'hits_1':c['by_ion'][1],'kk':c['kk'],
             'pore_ok':int(3.<=c['kk']<=4.) if n==12 else None,
             'hog_hit':h['in_window'],'hog_edges':h['both'],'hog_total':h['total'],
             'groups_matched':exact,'best_intersection':ov,'groups_full':int(exact==3) if n==12 else None,
             'pre_min_fail':pre,'assigned_rings':global_rings,
             'hog_true_edge':sum((s[a],s[b]) in true for a,b in h['edges']),
             'hog_true_set':sum(frozenset(z) in layers for z in global_rings),
             'hog_true_ring':sum(oriented(z) in directed for z in global_rings)}
        if st=='step':
            u=updates[ii];i,t=on[ii];flag=arm=='T' and t<25.
            assert (u['i'],u['pass2'],u['eff_amp'],u['t'])==(i,False,.12,t) and row['t']==t and row['hog_active']==flag
            assert {k:v for k,v in row['weights'].items() if v}==({'set_coord':1.0,'set_hog':1.0} if flag else {'set_coord':1.0})
            assert set(row['terms'])==({'set_coord','set_hog'} if flag else {'set_coord'})
            for key,v in row['terms'].items():assert same(v['info']['loss'],row[key[4:]]['loss'])
            for v in ['coord','hog']:assert row[v]['changed']==(logs[ii-1][v]['best_idx']!=row[v]['best_idx'] if ii else None)
            req=t*.12*env(t);pred=req*min(u['vjp_rms']/.01,1.)
            assert same(u['requested_rms'],req,1e-12) and 0<=u['actual_rms']<=pred+max(1.,pred)*1.e-5
            dat.update(i=i,t=t,active=flag,coord_switch=c['changed'],hog_switch=h['changed'],
                 force_nonzero=int(np.any(forces[ii]!=0)),floor=u['vjp_rms']<.01,capped=u['actual_rms']<pred-max(1.,pred)*1.e-5,
                 requested=req,actual=u['actual_rms'])
        else:
            gap,delta=endpoint(p,st,s,c,h)
            dat.update(selected_minus_min=gap,logged_minus_min_abs=delta)
        out.append(dat)
    return out
def run(part):
    # The two shuffled checks are byte-identical to the primary trajectories.
    cohort={'main':('S',),'controls':('J','ion')}[part]
    jobs=[j for j in grid() if j[0] in cohort]
    assert len(jobs)==(50 if part=='main' else 29)
    full=[]
    for j in jobs:
        data=analyze(j)
        assert len(data)==68
        full.extend(data)
        print('VERIFIED',ikey(j),len(full),flush=True)
    save_json('dynamic_'+part,full)
if __name__=='__main__':run(sys.argv[1])
