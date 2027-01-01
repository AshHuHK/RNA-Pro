"""All candidates. Regenerate random tensors; do not call A75 proposal, data, energy or evaluation code."""
from frames76 import *
from itertools import permutations
def reference_rms(y):
    return (y.square().sum(-1).mean(-1)).sqrt()
def loss(fr,x):
    v=fr['v'];perm=fr['perms'];c=len(v)
    matrix=[[reference_rms(x[:,i,None]-v[j,perm]).min(1).values for j in range(c)] for i in range(c)]
    return t.stack([t.stack([matrix[i][j] for i,j in enumerate(order)]).amax(0) for order in permutations(range(c))]).amin(0)
def cd(x,y):return t.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist')
def derived(fr,x):
    c=len(fr['v']);m=fr['mol'];rx=receptor(fr)
    pairs=t.from_numpy(np.triu(Chem.GetDistanceMatrix(m)>2,k=1))
    mask=t.block_diag(*([pairs]*c))
    cross=t.zeros_like(mask)
    if c==2:cross[:len(pairs),len(pairs):]=True
    rmin=[];imin=[];xmin=[]
    for z in x.split(32):
        pts=z.flatten(1,2)
        rmin.append(cd(pts,rx).amin((1,2)))
        distances=cd(pts,pts)
        assert mask.any()
        imin.append(distances[:,mask].amin(1))
        xmin.append(distances[:,cross].amin(1) if c>1 else t.full((len(z),),1.e4))
    r=t.cat(rmin);i=t.cat(imin);q=t.cat(xmin);v=loss(fr,x)
    return dict(L=v,rna_min=r,intra=(i<2),cross=(q<2),hard=(r<2)|(i<2)|(q<2),bin=t.bucketize(v,t.tensor([2.,4.]),right=True).int(),
                clash15=t.minimum(t.minimum(i,q),r)<1.5)
def generate(name,dom,kind,fr,kin):
    v=fr['v'];n=4096;c=len(v)
    rng=tape_rng('D2-P0-v1',name,dom,kind)
    def axis():
        a=t.randn((n,c,3),generator=rng)
        return a/t.linalg.vector_norm(a,dim=2,keepdim=True).clamp_min(1e-6)
    sizes=t.rand((n,c,1),generator=rng)
    lengths=t.where((t.arange(n)%2==0)[:,None,None],sizes*.9,sizes*1.8+1.7)
    translation=axis()*lengths
    rotation=axis()*t.rand((n,c,1),generator=rng)*.42
    if kind=='flex':
        rot=((2*t.rand((64,c,kin.nrot),generator=rng)-1)*.44)[t.arange(n)//64]
    else:rot=t.zeros((n,c,kin.nrot))
    q=t.cat((translation,rotation,rot),-1)
    x=kin.apply(v.repeat(n,1,1),q.reshape(n*c,-1)).reshape(n,c,v.shape[1],3)
    return q,x
def count(bin,hard):
    raw=t.bincount(bin,minlength=3);clean=t.bincount(bin[~hard],minlength=3)
    return dict(n=bin.numel(),hard=int(hard.sum()),near=int(clean[0]),mid=int(clean[1]),far=int(clean[2]),
                raw_near=int(raw[0]),raw_mid=int(raw[1]),raw_far=int(raw[2]))
def equal(r,vals):
    for k,z in vals.items():assert r[k]==str(z),(r['name'],r['domain'],k,r[k],z)
tapes={};rows={};anchors=defaultdict(list);strata={}
for phase in ['train','coverage']:
    for r in read(A/(phase+'_v1.tsv')):rows[r['name'],r['domain']]=r
    for r in read(A/(phase+'_tape.tsv')):tapes[r['name'],r['domain'],r['kind']]=r
    for r in read(A/(phase+'_anchors.tsv')):anchors[r['name'],r['domain']].append(r)
    for r in read(A/(phase+'_strata.tsv')):strata[r['name'],r['domain'],int(r['stratum'])]=r
seedbook={(r['name'],r['domain'],r['kind']):int(r['seed64']) for r in read(A/'seeds.tsv')}
assert len(seedbook)==len(rows)*2==98 and len(tapes)==88
for tag,h in seedbook.items():assert h==numbered('D2-P0-v1',*tag)
@t.no_grad()
def task(pair):
    stop();name,dom=pair;entry=rows[pair];g=groups[name]
    fr=frame(name,dom);v=fr['v'];kin=Kinematics(fr['mol'],fr['anchor'][0])
    base={key:val if val not in ('True','False') else int(val=='True') for key,val in g.items() if key!='key'}
    base['domain']=dom
    equal(entry,base)
    assert entry['file']==f'data/{name}_{dom}.npz'
    fp=check(A/entry['file'],entry['sha256'])
    with np.load(fp,allow_pickle=False) as z:ref={key:t.from_numpy(z[key]) for key in z.files}
    ntypes=1+int(kin.nrot>0);n=4096*ntypes
    assert len(ref['x'])==n
    blocks=[];slices=[];issues={};observers=[]
    for j in range(ntypes):
        kind=['rigid','flex'][j];key=(*pair,kind)
        q,x=generate(name,dom,kind,fr,kin)
        vals=derived(fr,x)
        part=count(vals['bin'],vals['hard'])
        assert seedbook[key]==int(tapes[key]['seed'])
        equal(tapes[key],dict(**base,kind=kind,nrot=kin.nrot,copies=len(v),atoms=v.shape[1],perms=len(fr['perms']),
                          tape=digest(q),pose=digest(x),receptor=digest(receptor(fr)),**part))
        idx=t.arange(4096);level=(1+idx//64)*j
        for k,y in dict(q=q,x=x,kind=t.zeros_like(idx)+j,index=idx,stratum=level,**vals).items():
            if k=='clash15':continue
            old=ref[k][4096*j:4096*(j+1)]
            assert y.shape==old.shape and y.dtype==old.dtype
            if digest(y)!=digest(old):issues[k]=[int((y!=old).sum()),float((y.float()-old.float()).abs().max())]
        for s in level.unique().tolist():
            row=count(vals['bin'][level==s],vals['hard'][level==s])
            prod=row['near']*row['mid']
            equal(strata[name,dom,s],dict(**base,kind=kind,stratum=s,pairs=prod,**row))
            slices.append(prod)
        blocks.append(vals)
    assert not issues,(name,dom,issues)
    z={k:t.cat([p[k] for p in blocks]) for k in blocks[0]}
    for b in (0,1):
        sub=z['bin']==b;free=sub&~(z['intra']|z['cross'])
        safe=z['rna_min'][free]
        observers.append(dict(**base,bin=b,n=int(sub.sum()),lt15=int((z['clash15']&sub).sum()),lt2=int((z['hard']&sub).sum()),
        RNA_lt2=int((sub&(z['rna_min']<2)).sum()),internal_lt2=int((sub&z['intra']).sum()),copies_lt2=int((sub&z['cross']).sum()),
        max_RNA_min_if_internal_ok=float(safe.max()) if len(safe) else None,clean=int((sub&~z['hard']).sum())))
    stats=count(z['bin'],z['hard']);ok=stats['near']>=16 and stats['mid']>=16 and sum(slices)>0
    result=dict(**base,**stats,matched_strata=sum(y>0 for y in slices),pairs=sum(slices),eligible=int(ok))
    equal(entry,result)
    for r in anchors[pair]:
        rank=int(r['rank']);af=frame(name,dom,max(rank,1));x=af['v' if rank==0 else 'anchor'];z=derived(af,x[None])
        equal(r,dict(**base,ligand=digest(x),receptor=digest(receptor(af)),L=float(z['L'][0]),hard=int(z['hard'][0])))
    return dict(**result,n_anchors=len(anchors[pair]),n_slices=len(slices),n_tapes=ntypes,delta_fields=0),observers
def run(workers=4):
    keys=sorted(rows)
    graphdb()
    with ProcessPoolExecutor(workers) as ex:out=list(ex.map(task,keys))
    reco=[r for r,d in out];detail=[x for r,d in out for x in d]
    assert sum(z['n_slices'] for z in reco)==len(strata)
    decision={};audit=[]
    for k,s,d in [('dev','dev','ref'),('w0_ref','w0','ref'),('w0_pred','w0','pred'),('train','train','ref')]:
        v=[r for r in reco if r['domain']==d and r['split']==s];n=len(v)
        good=[r for r in v if r['eligible']];families=len({r['block'] for r in good})
        num=sum(r['wrong'] and r['near']>0 for r in v)
        if s!='train':
            ok=len(good)>=6 and num>=2 if s=='w0' else families==3 and len(good)*4>=n*3
            decision[k]=dict(covered=len(good),covered_blocks=families,n=n,passed=ok,wrong_near=num)
        audit.append(dict(phase=k,entries=n,n_eligible=len(good),blocks=families,no_pairs=[r['block'] for r in v if not r['pairs']],
                       **{field:sum(t[field] for t in v) for field in ['n','hard','near','mid','pairs','n_tapes','n_slices','n_anchors','delta_fields']}))
    assert decision['dev']['passed'] and decision['w0_ref']['passed'] and not decision['w0_pred']['passed']
    decision['mode']='reference_only';assert decision==load(A/'coverage_gates.json')
    return reco,detail,decision,audit
if __name__=='__main__':
    print(splits(),flush=True)
    for p,h in [('coverage.lock','da3f088be2feecdfe9ff733b023a0176c5ca0b2b4addab3be95ea0e12e3f50a1'),('train_pool.lock','76e750625505449152731c5e1ccce499d0b470c16ff176faf334c2f57a3217ea')]:print(p,locks(A/p,h))
    r,d,g,k=run()
    print(g,k,flush=True)
    table(D/'coverage.tsv',r);table(D/'clashes.tsv',d);put(D/'decision.json',g);table(D/'stages.tsv',k)
