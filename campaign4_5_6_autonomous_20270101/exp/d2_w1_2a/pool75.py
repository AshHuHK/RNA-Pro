"""D2-P0-v1 score-free oracle proposal tape. No scoring modules."""
from base75 import *
from kinematics import Kinematics
from concurrent.futures import ProcessPoolExecutor
import inputs75
N=4096
def perturb(name,domain,kind,kin,v):
    rng=gen('D2-P0-v1',name,domain,kind)
    C=len(v)
    def unif(*s):return t.rand(*s,generator=rng)
    def unit():
        u=t.randn(N,C,3,generator=rng)
        return u/u.norm(dim=-1,keepdim=True).clamp_min(1.e-6)
    q=t.zeros((N,C,6+kin.nrot))
    r=unif(N,C,1)
    r[::2]*=.9;r[1::2]=1.7+1.8*r[1::2]
    q[:,:,:3]=r*unit();q[:,:,3:6]=unit()*unif(N,C,1)*.42
    if kind=='flex':
        assert kin.nrot
        q[:,:,6:]=((2*unif(64,C,kin.nrot)-1)*.44).repeat_interleave(64,0)
    else:assert kind=='rigid'
    z=kin.apply(v.repeat(N,1,1),q.flatten(0,1)).view(N,*v.shape)
    return z,q
def lrms(x,v,perms):
    # Lowest worst-copy loss over all copy assignments and all legal atom symmetries.
    C=len(v); assert C in (1,2)
    costs=t.stack([t.stack([rms(x[:,i:i+1]-v[j][perms]).amin(1) for j in range(C)],1) for i in range(C)],1)
    if C==1:return costs[:,0,0]
    return t.minimum(t.maximum(costs[:,0,0],costs[:,1,1]),t.maximum(costs[:,1,0],costs[:,0,1]))
def classify(x,frame,kin):
    B,C,K,_=x.shape
    rx=t.cat([v[2] for v in frame['chains']])
    out=collections.defaultdict(list)
    def add(**kwargs):
        for k,v in kwargs.items():out[k].append(v)
    for sl in chunks(B):
        z=x[sl];R=cd(z.reshape(-1,3),rx).view(len(z),-1).amin(1)
        I=kin.hard(z.flatten(0,1)).view(len(z),C).any(1)
        X=(cd(z[:,0],z[:,1]).amin((1,2))<2 if C>1 else t.zeros_like(I))
        L=lrms(z,frame['v'],frame['perms'])
        assert t.isfinite(L).all() and t.isfinite(R).all()
        add(L=L,rna_min=R,intra=I,cross=X,hard=(R<2)|I|X,bin=(L>=2).int()+(L>=4).int())
    return {k:t.cat(v) for k,v in out.items()}
def fname(name,domain):
    return f'data/{name}_{domain}.npz'
def stats(p,mask):
    a=p['bin'][mask];h=p['hard'][mask]
    return dict(n=len(a),hard=int(h.sum()),near=int(((a==0)&~h).sum()),mid=int(((a==1)&~h).sum()),far=int(((a==2)&~h).sum()),raw_near=int((a==0).sum()),raw_mid=int((a==1).sum()),raw_far=int((a==2).sum()))
def prepare(row):
    guard()
    r,domain=row;name=r['name']
    frame=inputs75.load(name,domain)
    v=frame['v'];k=Kinematics(frame['mol'],frame['anchor'][0])
    header=dict(name=name,domain=domain,split=r['split'],block=r['block'],joint=int(r['joint']),wrong=int(r['wrong']))
    keys=[];strata=[];col=collections.defaultdict(list);anchors=[]
    for i,kind in enumerate(['rigid']+(['flex'] if k.nrot else [])):
        z,q=perturb(name,domain,kind,k,v)
        j=t.arange(N);ids=j//64+1 if i else j*0
        batch=dict(x=z,q=q,kind=t.full_like(j,i),index=j,stratum=ids,**classify(z,frame,k))
        for key,val in batch.items():col[key].append(val)
        keys.append(dict(**header,kind=kind,nrot=k.nrot,copies=len(v),atoms=v.shape[1],perms=len(frame['perms']),seed=number('D2-P0-v1',name,domain,kind),
                         tape=digest(q),pose=digest(z),receptor=digest(t.cat([c[2] for c in frame['chains']])),**stats(batch,j>=0)))
        for group in range(1,65) if i else [0]:
            sub=stats(batch,ids==group)
            strata.append(dict(**header,kind=kind,stratum=group,**sub,pairs=sub['near']*sub['mid']))
    data={key:t.cat(vs) for key,vs in col.items()}
    assert len(data['L'])==N*(1+int(k.nrot>0))
    for rank in ([0,1,2,3] if r['split']=='w0' and domain=='pred' else [0,1] if r['split']=='w0' else [0]):
        frm=frame if rank<=1 else inputs75.load(name,domain,rank)
        x=frm['v'] if rank==0 else frm['anchor']
        z=classify(x[None],frm,k)
        anchors.append(dict(**header,rank=rank,ligand=digest(x),receptor=digest(t.cat([c[2] for c in frm['chains']])),L=z['L'].item(),hard=int(z['hard'].item())))
    fp=fname(name,domain);save(fp,**data)
    s=stats(data,data['bin']>=0);pairs=sum(q['pairs'] for q in strata)
    out=dict(**header,**s,matched_strata=sum(q['pairs']>0 for q in strata),pairs=pairs,
             eligible=int(s['near']>=16 and s['mid']>=16 and pairs>0),file=fp,sha256=sha(fp))
    return out,keys,strata,anchors
def gate(coverage):
    gates={}
    for key,s,d in [('dev','dev','ref'),('w0_ref','w0','ref'),('w0_pred','w0','pred')]:
        rr=[r for r in coverage if r['split']==s and r['domain']==d]
        n=sum(r['eligible'] for r in rr);f=len({r['block'] for r in rr if r['eligible']})
        w=sum(r['wrong'] and r['near']>0 for r in rr)
        if s=='dev':
            assert len(rr)==6;ok=(4*n>=3*len(rr) and f==len({r['block'] for r in rr})>=3)
        else:
            assert len(rr)==8;ok=n>=6 and w>=2
        gates[key]=dict(n=len(rr),covered=n,covered_blocks=f,wrong_near=w,passed=ok)
    can=gates['dev']['passed'] and gates['w0_ref']['passed']
    gates['mode']='STOP' if not can else 'both' if gates['w0_pred']['passed'] else 'reference_only'
    return gates
def run(phase):
    guard();verify('pool.lock')
    ix=inputs75.index()
    assert len(ix)==41
    if phase=='train':
        verify('coverage.lock')
        assert json.loads((D/'coverage_gates.json').read_text())['mode']!='STOP'
        jobs=[(r,'ref') for r in ix if r['split']=='train']
        assert len(jobs)==27
    else:
        assert phase=='coverage'
        jobs=[(r,d) for s in ('dev','w0') for r in ix if r['split']==s for d in (['ref','pred'] if s=='w0' else ['ref'])]
        assert len(jobs)==22
    start=time.monotonic()
    inputs75._graphs()  # warm the fixed graph-only dictionary before forking
    with ProcessPoolExecutor(max_workers=6) as pool:
        out=list(pool.map(prepare,jobs,chunksize=1))
    guard()
    coverage=[q[0] for q in out]
    dump(phase+'_v1.tsv',coverage)
    for i,tag in enumerate(('tape','strata','anchors'),1):dump(phase+'_'+tag+'.tsv',itertools.chain.from_iterable(q[i] for q in out))
    if phase=='coverage':
        decision=gate(coverage)
        jsave('coverage_gates.json',decision)
        print(decision)
    print('seconds',time.monotonic()-start,'targets/domains',len(out),'proposals',sum(q['n'] for q in coverage))
if __name__=='__main__':run(sys.argv[1])

