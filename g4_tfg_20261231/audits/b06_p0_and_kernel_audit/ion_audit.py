"""Ion-inclusive clash inventory and observed O6 distances, independent of model ranking."""
from scale_native import *
from itertools import combinations
rs=load(D/'ions.json')
out=[]
for r in rs:
    k=r['id']; arm=r['arm']; q=IDX[k]['rings0']
    f=ION/k/arm
    n=0 if arm=='RNA' else int(arm[-1])
    cols=dict(id=k,arm=arm)
    x=frozen.atoms(np.load(f/'native.npz'))
    pos=np.zeros((0,3)) if n==0 else np.load(f/'ions.npz')['xyz'][0].astype(float)
    if n:
        assert all(str(e).upper()==arm[:-1] for e in np.load(f/'ions.npz')['element'])
        t=load(f/'input.json')[0]['sequences']
        assert t[1]['ion']=={'ion':arm[:-1],'count':n} and t[0]['rnaSequence']['sequence']==IDX[k]['seq']
    ds=[float(np.linalg.norm(p-y)) for p in pos for y in x.values()]+[float(np.linalg.norm(a-b)) for a,b in combinations(pos,2)]
    pairs=[]
    for i,p in enumerate(pos):
        sites=[]
        for j,(q1,q2) in enumerate(zip(q,q[1:])):
            o=np.array([x[v,'O6'] for v in q1+q2])
            d=np.linalg.norm(o-p,axis=1)
            sites.append(dict(j=j,mid=float(np.linalg.norm(o.mean(0)-p)),minA=float(d.min()),maxA=float(d.max()),
                          mean=float(d.mean()),sd=float(d.std()),octet=d.tolist()))
        pairs.append(sites)
    hit=[]
    for g in r['dist']:
        if min(g)<2.4 or max(g)>3.6: hit.append(g)
    out.append(dict(**cols,rna_lt15=r['lt15'],rna_lt20=r['lt20'],full_lt15=r['lt15']+sum(z<1.5 for z in ds),
                    full_lt20=r['lt20']+sum(z<2.0 for z in ds),missing_edges=hit,site=pairs))
    print(k,arm,out[-1]['full_lt15'],out[-1]['full_lt20'],[(v['j'],round(v['mid'],2),round(v['minA'],2),round(v['maxA'],2)) for pool in pairs for v in [min(pool,key=lambda a:a['mid'])]])
table(D/'ion_geometry.tsv',out)
