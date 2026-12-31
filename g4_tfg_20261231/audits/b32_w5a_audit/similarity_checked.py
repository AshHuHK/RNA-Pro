"""How well a *single* isotropic scale describes each new prediction relative to F."""
from scaling import *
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
def fit_rows(s):
    for k in IDS:
        f=s.row(k,'A0');x,ion=coordinates(f)
        for t in candidates('P6plus2',k)+[q for q in jobs[k] if q != 'RNA' and q[0] in ('R','S') and (k,q,'polished') in s.t]:
            actual=s.row(k,t);y,j=coordinates(actual)
            assert set(x)==set(y) and f['tape']==actual['tape']
            for mode in ('all_RNA','primary_core'):
                keys=sorted(x) if mode=='all_RNA' else [r for r in sorted(x) if r[0] in set(sum(primary(k),[]))]
                info=fit_scale(*(np.array([z[key] for key in keys]) for z in (x,y)))
                g=frozen.rings({key:info['best_factor']*v for key,v in x.items()},primary(k))
                yield dict(id=k,tag=t,region=mode,atoms=len(keys),**info,base_HB_max=max(max(z) for z in f['dist']),
                      observed_HB_max=max(max(z) for z in actual['dist']),scaled_HB_max=max(max(z) for z in g['dist']),
                      observed_rings=rings(actual),scaled_geometric_rings=g['valid'],observed_path=paths(actual),scaled_geometric_path=g['path_ok'])
if __name__=='__main__':out('uniform_fit',fit_rows(Scores()))
