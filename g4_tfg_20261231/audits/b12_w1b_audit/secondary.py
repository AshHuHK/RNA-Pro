"""Post-hoc robustness only, with the main 3.60 Å cutoff unchanged."""
from common12 import *
def sensitivity(rs):
    detail=[];groups=defaultdict(list)
    for r in rs:
        if r['entity']=='RNA' or r['id'] not in SPECIAL:continue
        k=r['id'];seq=IDX[k]['seq'];q=IDX[k]['rings0']
        with np.load(T/r['source']) as z:x=frozen.atoms(z,0,seq)
        straight=all(np.linalg.norm(frozen.plane(x,a)[0]-frozen.plane(x,b)[0])>=5.0 for i,a in enumerate(q) for b in q[i+2:])
        layer_ok=straight and all(u['ok'] for u in r['stacks'])
        ds=np.array(r['dist']).reshape(len(q),4,2)
        for hi in [3.40,3.50,3.55,3.60,3.65,3.70,3.80]:
            contact=np.all((ds>=2.4)&(ds<=hi),axis=-1)
            valid=contact.all(axis=1)&(np.array(r['plane'])<=.65)
            path=bool(valid.all() and layer_ok)
            if hi==3.6:
                assert int(valid.sum())==r['valid'] and path==r['path_ok'] and int(contact.sum())==r['hits']
            row=dict(id=k,seed=r['seed'],stage=r['stage'],entity=r['entity'],arm=r['arm'],upper=hi,
                     contacts=int(contact.sum()),valid=int(valid.sum()),safe_valid=int(valid.sum()) if r['safe7_full'] else 0,
                     path=path,safe_path=path and r['safe7_full'],min_contact=float(ds.min()),max_contact=float(ds.max()),
                     layer_max=ds.max(axis=(1,2)).tolist(),max_plane=max(r['plane']),layer_geometry=layer_ok)
            detail.append(row)
            groups[k,r['stage'],r['entity'],r['arm'],hi].append(row)
    summary=[]
    for (k,st,e,a,hi),g in groups.items():
        assert len(g)==3
        summary.append(dict(id=k,stage=st,entity=e,arm=a,upper=hi,**{m:sum(r[m] for r in g) for m in ('contacts','valid','safe_valid','path','safe_path')}))
    output('distance_sensitivity',detail);output('distance_by_group',summary)
def coord(rs):
    detail=[]
    for r in rs:
        if r['entity']=='RNA':continue
        k=r['id'];f=T/r['source']
        with np.load(f) as data:x=frozen.atoms(data,0,IDX[k]['seq'])
        with np.load(f.with_name(r['stage']+'_ions.npz')) as data:ions=data['xyz'][0].astype(float)
        for graph,q in [('main',IDX[k]['rings0']),('extension',EXT.get(k,IDX[k]['rings0']))]:
            if graph=='extension' and k not in EXT:continue
            sites=[frozen.points(x,[(i,'O6') for i in u+v]) for u,v in zip(q,q[1:])]
            assert 1<=len(sites)<=2
            assignments=[]
            for order in permutations(range(2),len(sites)):
                d=np.array([np.linalg.norm(ions[m]-o,axis=1) for m,o in zip(order,sites)])
                cost=float(.5*np.square(d-np.clip(d,2.5,3.2)).mean())
                assignments.append((cost,order,d))
            cost,order,d=min(assignments,key=lambda a:a[0])
            for i,slot in enumerate(order):
                centers=sites[i].mean(axis=0)
                detail.append(dict(id=k,stage=r['stage'],entity=r['entity'],arm=r['arm'],seed=r['seed'],graph=graph,
                    gap=i,ion=slot,sites=len(sites),cost=cost,center=float(np.linalg.norm(ions[slot]-centers)),
                    in_window=int(((d[i]>=2.5)&(d[i]<=3.2)).sum()),shortest=float(d[i].min()),longest=float(d[i].max()),
                    o6_distances=d[i].tolist(),full_safety=r['safe7_full']))
    output('site_by_cost',detail)
def cww(rs):
    out=[]
    for r in rs:
        k=r['id'];seq=IDX[k]['seq'];obs=IDX[k]['FR3D_observed']
        with np.load(T/r['source']) as z:x=frozen.atoms(z,0,seq)
        pred=set(map(tuple,frozen.cww(x,seq,range(len(seq)))))
        comparable=set(map(tuple,r['cww_pred']))
        assert comparable<=pred
        if comparable!=pred:
            out.append(dict(id=k,stage=r['stage'],seed=r['seed'],entity=r['entity'],arm=r['arm'],eff_amp=r['eff_amp'],
                            all_pairs=len(pred),annotated=len(comparable),excluded=sorted(pred-comparable),
                            missing=sorted(set(range(len(seq)))-set(obs))))
    print('cWW mask differences',len(out));output('cww_scope',out)
def direction(rs):
    index={(z['id'],z['seed'],z['entity'],z['arm'],z['budget'],z['stage']):z for z in rs}
    out=[]
    for z in rs:
        if z['arm'] not in (HOG,H):continue
        j1,j2=(J1,J2) if z['arm']==HOG else (CJ1,CJ2)
        rev,swap=[index[z['id'],z['seed'],z['entity'],a,z['budget'],z['stage']] for a in (j1,j2)]
        assert rev['tape']==swap['tape']==z['tape']
        entry={k:z[k] for k in ('id','seed','entity','arm','budget','stage','n_edge','n_ring')}
        for tag,x in [('true',z),('rev',rev),('swap',swap)]:
            for key in ('hits','Jrev_hits','Jswap_hits','shared','dropped','injected','rg','rg_core','safe_valid_full','safe_path_full','rms_core_AA','clashscore'):
                entry[tag+'_'+key]=x[key]
        entry['directed_selectivity']=(z['hits']-z['Jrev_hits'])-(rev['hits']-rev['Jrev_hits'])
        entry['exchange_selectivity']=(z['dropped']-z['injected'])-(swap['dropped']-swap['injected'])
        out.append(entry)
    output('direction',out)
if __name__=='__main__':
    checked(D,'extra.sha256')
    rs=load(D/'endpoints.json')
    sensitivity(rs);coord(rs);cww(rs);direction(rs)
