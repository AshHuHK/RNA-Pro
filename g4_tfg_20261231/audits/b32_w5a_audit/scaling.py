"""Post-hoc geometry sensitivity. No generated model trajectories or re-ranking."""
from panels import *
from grade import ions,coord
from scale_native import bonds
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
    p=path(r['id'],r['tag']);st=r['stage']
    with np.load(p/(st+'.npz')) as z:x=frozen.atoms(z)
    ion=ions(p,st) if r['entity']=='K2' else np.empty((0,3))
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
        yield dict(id=k,tag=r['tag'],stage=r['stage'],view=view,shortest_A=d,closest=pair,
                   safety_low=safety_lo,safety_high=safety_hi,safety_invariant_failure=invalid,
                   stack_bad_angle=bad_angle,full_low=lo,full_high=hi,feasible=possible,
                   feasible_by_compression=possible and lo<=1.,full_observed=bool(paths(r,p)),
                   observed_rings=rings(r,p),uniform_upper=r[p+'scale_upper'],shrink_upper=r[p+'compress_upper'])
def sensitivity(s):
    k='7SXP';y=primary(k)
    for tag,scale in [('A0',1.),('A0',.98),('A2',1.),('A7',1.),('A8',1.)]:
        r=s.row(k,tag);x,ion=coordinates(r);seq=IDX[k]['seq']
        center=np.mean(np.array(list(x.values())),axis=0)
        x={a:(v-center)*scale+center for a,v in x.items()};ion=(ion-center)*scale+center
        chiral=sum(frozen.determinant(x,i,b)<=0 for i,b in enumerate(seq))
        test=frozen.safety(x,len(seq));intra=bonds.audit(x,seq)
        d,_=shortest(x,ion)
        assert min(intra['bond_min'],test['min_link'])>=1 and not any((chiral,intra['missing_intra'],intra['outliers'],
                test['lt15'],test['lt20'],test['missing_link'],test['short_lt13'],test['break_gt2'],d<2.))
        g=frozen.rings(x,y);probe=allatom.assess_probe(x,seq)
        yield dict(id=k,tag=tag,factor=scale,synthetic=(scale!=1),self_rings=r['self_rings'] if scale==1 else None,
          true_hits=g['hits'],true_rings=g['valid'],true_path=g['path_ok'],coord_contacts=coord(x,ion,y),
          max_HB_distance=max(max(pair) for pair in g['dist']),max_pair=g['dist'][3],
          shortest_nonbond_A=d,lt15=0,lt20=0,breaks=0,chirality=chiral,outliers=intra['outliers'],safe=True,
          bond_min=intra['bond_min'],bond_max=intra['bond_max'],min_O3P=test['min_link'],max_O3P=test['max_link'],
          O3P_out152_170=test['out152_170'],core_rg=scale*r['rg_core'],**probe)
if __name__=='__main__':
    if sys.argv[1:] == ['main']:
        s=Scores(True)
        for d in sensitivity(s):print(d)
        print(list(intervals(s.row('7SXP','A0')))[0])
    else:
        s=Scores()
        out('scale_by_endpoint',(z for r in s.rs for z in intervals(r)))
        out('sensitivity_7SXP',sensitivity(s))
