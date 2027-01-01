"""Independent interface readout using the original files again, plus a rigid-motion control."""
from cif62 import *
from reference import ref
from scipy.spatial.transform import Rotation
def controls(row):
    k,b,m,s=row['code'],row['base'],row['mode'],row['seed']
    p=folder(b,k,s)/'raw.cif' if m=='raw' else cli(b,k,s,m)/'polished.cif'
    check(p,row['pose']);mask=load(D/'masks'/(k+'.json'))
    block=gemmi.cif.read_file(str(p)).sole_block()
    data=rows(block,'atom_site','label_asym_id label_seq_id label_atom_id Cartn_x Cartn_y Cartn_z')
    tab={('p' if row['n_p'] and h=='A' else 'r',int(i),a):np.asarray([u,v,w],np.float32).astype(float) for h,i,a,u,v,w in data}
    truth={(h,i,n):np.asarray(v) for h,i,n,v in mask['data']}
    assert truth.keys()<=tab.keys()
    same=sorted(truth);refx,pred=[np.array([d[t] for t in same]) for d in [truth,tab]]
    r=np.array([g=='r' for g,i,a in same]);idx=np.array([i for g,i,a in same])
    anchor=np.array([g=='r' and a=="C1'" for g,i,a in same])
    x=refx[anchor];y=pred[anchor];x-=x.mean(0);y-=y.mean(0)
    q,f=Rotation.align_vectors(x,y)
    e=float(np.sqrt(np.mean(np.sum((q.apply(y)-x)**2,axis=1))))
    assert abs(e-row['c1'])<1e-8
    out=dict(id=row['id'],c1_difference=abs(e-row['c1']),common=len(same))
    if row['n_p']:
        i,j=np.flatnonzero(r),np.flatnonzero(~r)
        xt,yp=[np.linalg.norm(z[i,None,:]-z[None,j,:],axis=-1) for z in [refx,pred]]
        sets=[]
        for t in [xt,yp]:
            a,d=np.nonzero(t<5);sets.append({(int(idx[i[s]]),int(idx[j[u]])) for s,u in zip(a,d)})
        assert len(sets[0])==int(cases[k]['inter_residue_contacts_5A'])==row['n_contacts']
        assert len(sets[1])==row['pred_contacts'] and len(sets[0]&sets[1])==row['tp_contacts']
        for R in (15,30):
            delta=np.abs(xt-yp)[xt<R]
            val=sum(np.count_nonzero(delta<t) for t in (0.5,1.,2.,4.))/(4*len(delta))
            assert val==row['i'+str(R)]
            out['interface_'+str(R)]=val
        out.update(fnat=len(sets[0]&sets[1])/len(sets[0]),contact_count=len(sets[0]))
    # A second all-RNA reference neighborhood with no cdist or reused block reduction.
    ind=np.flatnonzero(r);X=refx[ind];Y=pred[ind];ids=idx[ind]
    n_all=n_good=0
    for start in range(0,len(X),100):
        last=min(len(X),start+100);steps=np.arange(start,last)
        d=cdist(X[steps],X,'sqeuclidean')
        a,bx=np.where((d<900)&(ids[steps,None]!=ids[None,:])&(steps[:,None]<np.arange(len(X))[None,:]))
        delta=np.abs(np.sqrt(d[a,bx])-np.linalg.norm(Y[steps[a]]-Y[bx],axis=1))
        n_all+=len(delta);n_good+=sum(np.count_nonzero(delta<t) for t in (.5,1.,2.,4.))
    assert n_all==row['pairs_r30'] and n_good/(4*n_all)==row['r30']
    out['r30']=n_good/(4*n_all)
    return out
def check_all():
    jobs=load(D/'scores.json');assert len(jobs)==162
    with ProcessPoolExecutor(max_workers=4) as pool:res=list(pool.map(controls,jobs))
    print('independent checks',len(res),'RNP',sum('fnat' in t for t in res),'max fit error',max(t['c1_difference'] for t in res))
    put(D/'secondary.json',res)
    if not (D/'secondary.tsv').exists():table(D/'secondary.tsv',res)
if __name__=='__main__':check_all()
