"""Post-lock sensitivity diagnostics. No resampling or promotion of transformed structures."""
from tables import *
from grade import ions
VIEWS={"main":"","extended":"ext_"}
def paths(r,p):return r[p+'safe_path_full']
def rings(r,p):return r[p+'safe_valid_full']
from scipy.spatial import cKDTree
def shortest(x,ion):
    keys=list(x)
    vals=np.vstack((np.array(list(x.values())),ion))
    result=[]
    for i,j in cKDTree(vals).query_pairs(5.):
        if j<len(x):
            (a,u),(b,v)=keys[i],keys[j]
            if a==b or (b-a==1 and (u,v)==("O3'",'P')) or (a-b==1 and (v,u)==("O3'",'P')):continue
        result.append((float(np.linalg.norm(vals[i]-vals[j])),i,j))
    d,i,j=min(result)
    name=lambda t:keys[t] if t<len(keys) else ('ion',t-len(keys))
    return d,(name(i),name(j))
def coordinates(r):
    p=(T/r['source']).parent;st=r['stage']
    with np.load(p/(st+'.npz')) as z:x=frozen.atoms(z)
    ion=ions(p,st) if r['entity']!='RNA' else np.empty((0,3))
    return x,ion
def intervals(r):
    k=r['id'];x,ion=coordinates(r)
    d,pair=shortest(x,ion)
    # All distances scale linearly. Positive scale preserves signs and tilt angles.
    safety_lo=max(2./d,1.3/r['min_link'],1./r['bond_min'])
    safety_hi=min(2./r['max_link'],2./r['bond_max'])
    invalid=bool(r['c1_wrong'] or r['missing_link'] or r['missing_intra'])
    assert (not invalid and safety_lo<=1.<=safety_hi)==r['safe7_full']
    for view,p in VIEWS.items():
        y=primary(k) if view=='main' else extended(k)
        z=frozen.rings(x,y)
        spans=r[p+'scale_intervals']
        lo=max(v[0] for v in spans);hi=min(v[1] for v in spans)
        bad_angle=any(v['tilt']>30 for v in z['stacks'])
        for v in z['stacks']:
            for h in v['heights']:
                lo=max(lo,2.7/max(h,1e-18));hi=min(hi,4.1/max(h,1e-18))
            hi=min(hi,2.5/max(1e-18,max(v['offset'])))
        if len(y)==3:
            far=float(np.linalg.norm(frozen.plane(x,y[0])[0]-frozen.plane(x,y[2])[0]))
            lo=max(lo,5./max(far,1e-18))
        assert (lo<=1<=hi and not bad_angle)==z['path_ok']
        lo=max(lo,safety_lo);hi=min(hi,safety_hi)
        possible=not (invalid or bad_angle) and lo<=hi
        assert (possible and lo<=1<=hi)==bool(paths(r,p))
        if possible:
            factor=(lo+hi)/2
            assert frozen.rings({a:v*factor for a,v in x.items()},y)['path_ok']
        yield dict(id=k,version=r['version'],entity=r['entity'],seed=r['seed'],stage=r['stage'],view=view,shortest_A=d,closest=pair,
                   safety_low=safety_lo,safety_high=safety_hi,safety_invariant_failure=invalid,
                   stack_bad_angle=bad_angle,full_low=lo,full_high=hi,feasible=possible,
                   feasible_by_compression=possible and lo<=1.,full_observed=bool(paths(r,p)),
                   observed_rings=rings(r,p),uniform_upper=r[p+'scale_upper'],shrink_upper=r[p+'compress_upper'])
def fit_scale(x,y):
    x=x-x.mean(axis=0);y=y-y.mean(axis=0)
    u,_,vt=np.linalg.svd(x.T@y)
    R=(u*[1,1,np.linalg.det(u@vt)])@vt
    assert np.isclose(np.linalg.det(R),1.)
    x=x@R
    beta=float(np.sum(x*y)/np.sum(x*x))
    assert beta>0
    base=float(np.sum((x-y)**2));resid=float(np.sum((x*beta-y)**2))
    assert np.isclose(base-resid,(1-beta)**2*np.sum(x*x))
    return dict(best_factor=beta,rmsd_rigid_A=math.sqrt(base/len(x)),rmsd_scaled_A=math.sqrt(resid/len(x)),
                fraction_reduced=1.-resid/base if base>1.e-12 else None)
def matched(b,versions):
    for v,s,k,t in product(versions,(Y,Z),IDS,STAGES):
        g=b[v,k,s,'K2',t];y,_=coordinates(g)
        for e in base(s):
            r=b[v,k,s,e,t];x,ion=coordinates(r)
            assert set(x)==set(y) and g['ref_tape']==r['ref_tape']
            if e=='LI2':assert g['tape']==r['tape']
            keys=sorted(x)
            info=fit_scale(*(np.array([z[key] for key in keys]) for z in (x,y)))
            gg=frozen.rings({k0:info['best_factor']*w for k0,w in x.items()},primary(k))
            yield dict(version=v,id=k,stage=t,seed=s,entity=e,atoms=len(keys),**info,base_rings=r['safe_valid_full'],
                    base_path=r['safe_path_full'],scaled_geometric_rings=gg['valid'],scaled_geometric_path=gg['path_ok'],
                    K2_rings=g['safe_valid_full'],K2_path=g['safe_path_full'],K2_hits=g['hits'],base_hits=r['hits'])
def window(r,low,high):
    ds=np.asarray(r['dist']).reshape(-1,8)
    hit=(ds>=low)&(ds<=high)
    edges=hit.reshape(-1,2).all(axis=1)
    valid=hit.all(axis=1)&(np.asarray(r['plane'])<=.65)
    stk=all(a['ok'] for a in r['stacks'])
    x,_=coordinates(r);Q=primary(r['id'])
    if len(Q)==3:stk=stk and np.linalg.norm(frozen.plane(x,Q[0])[0]-frozen.plane(x,Q[2])[0])>=5.
    ok=r['safe7_full']
    return int(edges.sum()),int(valid.sum()) if ok else 0,bool(stk and valid.all() and ok)
def limit(r):
    # The single most distant required contact in the primary panel.
    a=np.array(r['dist']);i,h=np.unravel_index(a.argmax(),a.shape)
    j,l=[v for q in primary(r['id']) for v in frozen.edges(q)][i]
    return dict(longest_A=float(a.max()),contact=f"G{j+1}/{frozen.HB[h][0]}-G{l+1}/{frozen.HB[h][1]}",
                shortest_contact_A=float(a.min()),upper_margin_A=3.6-float(a.max()))
def windows(rs):
    for r in rs:
        info=limit(r)
        for high in (3.4,3.5,3.6,3.7,3.8,3.9):
            edge,valid,path=window(r,2.4,high)
            if high==3.6:assert (edge,valid,path)==(r['hits'],r['safe_valid_full'],r['safe_path_full'])
            yield dict(version=r['version'],id=r['id'],entity=r['entity'],seed=r['seed'],stage=r['stage'],
                       upper_A=high,hits=edge,safe_rings=valid,safe_path=path,**info)
if __name__=='__main__':
    check_process();b=read_result(VERSIONS)
    positive=[r for r in b.values() if r['id'] in IDS]
    out('scale_limits',[x for r in positive for x in intervals(r)])
    out('scale_fit',matched(b,VERSIONS))
    out('distance_sensitivity',windows(positive))
