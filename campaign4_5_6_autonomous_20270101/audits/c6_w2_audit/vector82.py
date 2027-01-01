"""On a scalar reduction discrepancy, require the original test also with a separate vectorized norm."""
from base82 import *
def compare_receipt(phys,z,a,raw,pose,ref,key,mode,which):
    try:return phys.concordance(z,a)
    except AssertionError:pass
    out=z.copy();p=raw if which=='before' else pose
    x={(i,n):pt for (g,i,n),pt in zip(p['keys'],p['xyz']) if g=='r'}
    edges=[(x[i,u],x[i,v],i,u,v) for i,t in enumerate(ref,1) for u,v in phys.bonds[t] if (i,u) in x and (i,v) in x]
    first=np.asarray([v[0] for v in edges]);second=np.asarray([v[1] for v in edges]);d=np.linalg.norm(first-second,axis=1)
    j=int(d.argmax());v=float(d[j]);ulp=float(np.spacing(np.float32(v)))
    assert v==a['bond_max'] and v>2 and z['bond_bad'] and not z['safe']
    assert abs(v-z['bond_max'])==ulp
    out['bond_max']=v
    result=phys.concordance(out,a)
    put(D/'reductions'/(key+'_'+mode+'_'+which+'.json'),dict(key=key,mode=mode,gate=which,bond=edges[j][2:],scalar=z['bond_max'],batch=v,fp64=np.linalg.norm(first[j].astype(float)-second[j]),ulp=ulp,safe=z['safe']))
    return result
