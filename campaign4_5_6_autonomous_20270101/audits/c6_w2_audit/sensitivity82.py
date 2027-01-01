"""Secondary checks only. Frozen cutoffs, coordinates and safety decisions stay untouched."""
from fold82 import *
from scipy.spatial import cKDTree
from functools import lru_cache
@lru_cache(None)
def truth(name):
    if name.startswith('fb'):return reference.ref(name)[0]
    return ref(name)[0]
def test(r):
    k=r['key'];mode=r['mode'];n=r['name'];y=truth(n)
    if r['panel']=='DEV':
        cif62.cases=oldcase;u=f"{r['base']}/{n}/{r['seed']}"
        if mode=='raw':p=oldfolder(r['base'],n,r['seed'])/'raw.cif'
        elif mode=='openmm':p=OM/'results'/('rnp_'+u.replace('/','_'))/'out.cif'
        else:p=A/'poses'/mode/u/'polished.cif'
    else:
        assert r['panel']=='RNP'
        cif62.cases=cases;p=pinned(k) if mode=='raw' else dst(k,mode)/'final.cif'
    z=cif62.decode(n,check(p,r['pose']).read_bytes());x=dict(zip(z['keys'],z['xyz'],strict=True))
    common=sorted(y.keys()&x.keys());pflag=np.array([g=='p' for g,i,a in common])
    P=sum(pflag);assert pflag[:P].all() and not pflag[P:].any()
    X,Y=[np.array([v[a] for a in common],float) for v in (x,y)]
    a=cKDTree(Y[:P]).sparse_distance_matrix(cKDTree(Y[P:]),15.0002,output_type='coo_matrix')
    i,j=a.row,a.col+P;vals=[];detail=[]
    for dtype in (np.float32,np.float64):
        obs,refd=[np.linalg.norm(q.astype(dtype)[i]-q.astype(dtype)[j],axis=1) for q in [X,Y]]
        diff=np.abs(obs-refd);take=refd<15
        scores=take[:,None]&(diff[:,None]<np.array([.5,1.,2.,4.],dtype=dtype))
        score=scores.sum()/(4*take.sum())
        vals.append((int(take.sum()),score,diff,scores,take))
    u,v=vals
    assert v[0]==int(r['pairs_i15']) and abs(float(r['i15'])-v[1])<1e-12,(k,mode,v[:2],r['i15'])
    for l in np.flatnonzero((u[3]!=v[3]).any(1)|(u[4]!=v[4])):
        detail.append(dict(key=k,mode=mode,p=common[i[l]],r=common[j[l]],diff32=u[2][l],diff64=v[2][l],hits32=u[3][l],hits64=v[3][l],take32=u[4][l],take64=v[4][l]))
    raw=oldfolder(r['base'],n,r['seed'])/'raw.cif' if r['panel']=='DEV' else pinned(k)
    original=cif62.decode(n,raw.read_bytes())
    ctr=original['xyz'].astype(float);pdb=z['xyz'].astype(float)
    ss=[t for t,(_,_,name) in enumerate(z['keys']) if name=='SG']
    maybe=[(i,j) for i,j in itertools.combinations(ss,2) if np.linalg.norm(ctr[i]-ctr[j])<2.30]
    count=sum(np.linalg.norm(pdb[i]-pdb[j])<2 for i,j in maybe)
    row=dict(panel=r['panel'],key=k,mode=mode,target=r['target'],rank=r['rank'],i15_fp32=u[1],i15_fp64=v[1],i15_delta=u[1]-v[1],pairs32=u[0],pairs64=v[0],flips=len(detail),
        ss_possible=len(maybe),ss_below20=count,pp_legacy=int(r['pp20']),pp_graph=int(r['pp_all20']),pp_without_ss=int(r['pp_all20'])-count,
        safe_if_no_ss=(str(r['safe'])=='True' and int(r['pp_all20'])-count==0),ss_pairs=[[z['keys'][i],z['keys'][j],np.linalg.norm(pdb[i]-pdb[j])] for i,j in maybe])
    return row,detail
def run(kind):
    rs=[r for r in (read(D/'dev_verified/scores.tsv') if kind=='DEV' else load(D/'fold/all.json')) if r['panel']==kind and r.get('ok',True)]
    with ProcessPoolExecutor(2) as pool:results=list(pool.map(test,rs))
    rows=[x[0] for x in results];diff=sum([x[1] for x in results],[])
    tab(D/(kind+'_precision.tsv'),rows);put(D/(kind+'_diff.json'),diff)
    v=max(rows,key=lambda x:abs(x['i15_delta']))
    print(stamp(),kind,len(rows),len(diff),v['key'],v['mode'],v['i15_delta'])
    if kind=='DEV':
        a=read(A/'eval/main/poses.tsv');y,=[t for t in a if t['mode']=='v42_rnp' and t['base']=='v2' and t['target']=='fb08' and t['seed']=='20270202']
        score,=[w for w in rows if w['key']=='v2_fb08_20270202' and w['mode']=='v42_rnp']
        assert abs(float(y['i15'])-score['i15_fp32'])<1e-7
if __name__=='__main__':run(sys.argv[1])
