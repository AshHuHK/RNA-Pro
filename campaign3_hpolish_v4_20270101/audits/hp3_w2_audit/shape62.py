"""Reference-masked geometry on canonical label positions, no chain/permutation optimization."""
from facts import *
def align(x,y):
    mx=x.mean(0);my=y.mean(0)
    u,s,v=np.linalg.svd((x-mx).T@(y-my))
    r=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
    assert np.linalg.det(r)>.9999999
    return lambda w: (w-mx)@r+my
def rms(x,y):return float(np.sqrt(((x-y)**2).sum()/len(x)))
def lddt(x,y,protein,ids):
    totals=collections.Counter();parts=collections.Counter();n=len(x)
    for i in range(0,n,128):
        end=min(n,i+128)
        a=cdist(y[i:end],y[i:]);b=cdist(x[i:end],x[i:]);difference=np.abs(a-b)
        keep=(np.arange(i,end)[:,None]<np.arange(i,n)[None,:])&(ids[i:end,None]!=ids[None,i:])&(a<30)
        left=protein[i:end,None];right=protein[None,i:]
        good=sum(np.asarray(difference<t,dtype=np.uint8) for t in [.5,1.,2.,4.])
        for key,mask in [('p',left&right),('r',~(left|right)),('i',left!=right)]:
            if not mask.any():continue
            for radius in (15,30):
                valid=mask&keep
                if radius==15:valid&=(a<15)
                totals[key,radius]+=int(valid.sum());parts[key,radius]+=int(good[valid].sum())
    out={}
    for radius in (15,30):
        for c in (totals,parts):c['c',radius]=sum(c[t,radius] for t in ['p','r','i'])
        for k in ['p','r','i','c']:
            field=k+str(radius);z=totals[k,radius]
            out['pairs_'+field]=z
            out[field]=parts[k,radius]/(4*z) if z and (k!='c' or protein.any()) else None
    return out
def contacts(pts,protein,ids):
    pr=np.flatnonzero(protein);rn=np.flatnonzero(~protein)
    ix,jx=np.where(cdist(pts[pr],pts[rn])<5.)
    return {(int(ids[i]),int(ids[j])) for i,j in zip(pr[ix],rn[jx])}
def shape(x,y,r,mask):
    common=sorted(x.keys()&y.keys());protein=np.asarray([g=='p' for g,i,a in common])
    ids=np.asarray([i for g,i,a in common]);uid=ids+protein.astype(int)*10000
    xx,yy=[np.array([a[k] for k in common],dtype=float) for a in (x,y)]
    out=lddt(xx,yy,protein,uid)
    out.update(n_common=len(common),n_missing_ref=len(x)-len(common),n_missing_pred=len(y)-len(common))
    ca=np.asarray([g=='p' and a=='CA' for g,i,a in common]);c1=np.asarray([g=='r' and a=="C1'" for g,i,a in common])
    assert ca.sum()==mask['n_ca'] and c1.sum()==mask['n_c1']
    out['c1']=rms(align(xx[c1],yy[c1])(xx[c1]),yy[c1])
    detail=dict(ref_only=sorted(y.keys()-x.keys()),pred_only=sorted(x.keys()-y.keys()))
    assert out['r30'] is not None
    if protein.any():
        fit=align(xx[ca],yy[ca]);out['dock_c1']=rms(fit(xx[c1]),yy[c1]);out['ca']=rms(fit(xx[ca]),yy[ca])
        ref=contacts(yy,protein,ids);pred=contacts(xx,protein,ids)
        assert ref and len(ref)<=int(r['inter_residue_contacts_5A'])
        hits=len(pred&ref);out.update(n_contacts=len(ref),pred_contacts=len(pred),tp_contacts=hits,fnat=hits/len(ref),
            precision=hits/len(pred) if pred else None,contact_f1=2*hits/(len(ref)+len(pred)))
        detail.update(ref_contacts=sorted(ref),pred_contacts=sorted(pred))
        ordered=sorted({i for g,i,a in common if g=='r'})
        # Fixed controls preserve the number of predicted contacts and their protein marginals.
        for key,order in [('reverse',ordered[::-1]),('shift',ordered[len(ordered)//2:]+ordered[:len(ordered)//2])]:
            remap=dict(zip(ordered,order))
            wrong={(a,remap[b]) for a,b in pred}
            assert len(wrong)==len(pred)
            out['fnat_'+key]=len(ref&wrong)/len(ref)
    return out,detail
