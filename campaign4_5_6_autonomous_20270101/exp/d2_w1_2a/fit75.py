"""Conditional Pre-Train-only fit."""
from base75 import *
import inputs75
from neural75 import Net, Context, ARMS
from torch.nn.functional import softplus
SEEDS=(7501,7502,7503)
EPOCHS=20
SCALE=4.
def create(seed):
    t.manual_seed(seed)
    m=Net()
    assert sum(p.numel() for p in m.parameters())==1657
    return m
def draw(name,p):
    g=gen('D2-train-pair-v1',name)
    def choose(z):return z[int(t.randint(len(z),(1,),generator=g))]
    for raw in (False,True):
        valid=t.ones_like(p['hard']) if raw else ~p['hard']
        a=[]
        for j in sorted(set(p['stratum'].tolist())):
            ids=(p['stratum']==j)&valid
            left,right=[t.where(ids&(p['bin']==b))[0] for b in range(2)]
            if len(left) and len(right):a.append((j,left.tolist(),right.tolist()))
        if a:break
    assert a
    for e in range(EPOCHS):
        j,l,r=choose(a)
        i0,i1=choose(l),choose(r)
        yield dict(name=name,epoch=e,stratum=j,near=i0,mid=i1,raw_fallback=int(raw),hard_near=int(p['hard'][i0]),hard_mid=int(p['hard'][i1]))
def loadcases():
    meta={r['name']:r for r in inputs75.index() if r['split']=='train'}
    assert len(meta)==27
    cases=[]
    for row in rows('train_v1.tsv'):
        name=row['name']
        assert row['split']=='train' and name in meta and row['file']==f'data/{name}_ref.npz'
        assert sha(row['file'])==row['sha256']
        p=fetch(row['file'])
        f=inputs75.load(name)
        ctx=Context(f['chains'],f['mol'])
        sel=list(draw(name,p))
        x=p['x'][[r[k] for r in sel for k in ('near','mid')]]
        a=meta[name].copy()
        a.update(seq=','.join(sorted(s for s,_,_ in f['chains'])),ctx=ctx,sel=sel,x=x)
        cases.append(a)
    assert len({a['name'] for a in cases})==len(cases)==27
    return cases
def weights(cases):
    family=collections.defaultdict(lambda:collections.Counter())
    for r in cases:family[r['block']][r['seq']]+=1
    def one(r):
        c=family[r['block']]
        return 1./(len(family)*len(c)*c[r['seq']])
    w=t.tensor([one(a) for a in cases])
    assert abs(w.sum().item()-1)<2e-6
    return w
def pack(cases,geoms,arm):
    values=[];owners=[];n=0
    for j,(r,geom) in enumerate(zip(cases,geoms)):
        e,q,a,b,f,w=r['ctx'].transform(geom,arm)
        values.append((e.flatten().view(-1,1),q+n,a,b,f,w))
        n+=e.numel();owners.extend([2*j+i for i in range(2) for _ in range(e.shape[1])])
    return tuple(t.cat(x) for x in zip(*values)),t.tensor(owners)
def fit(cases,root,layer):
    sub=[r for r in cases if layer=='main' or r['joint']]
    weights_t=weights(sub)
    assert len(sub)==(27 if layer=='main' else 6)
    dump(root/(layer+'_weight.tsv'),[dict(name=r['name'],block=r['block'],composition_sha=hashlib.sha256(r['seq'].encode()).hexdigest(),weight=v.item()) for r,v in zip(sub,weights_t)])
    nets={(arm,s):create(s) for arm in ARMS for s in SEEDS}
    starts={k:digest(t.nn.utils.parameters_to_vector(m.parameters())) for k,m in nets.items()}
    assert len(set(starts.values()))==len(SEEDS)
    opts={k:t.optim.Adam(m.parameters(),lr=.012,weight_decay=1.e-4,foreach=False,fused=False) for k,m in nets.items()}
    history=[]
    for e in range(EPOCHS):
        guard()
        geom=[r['ctx'].geometry(r['x'][2*e:2*e+2]) for r in sub]
        for arm in ARMS:
            feat,index=pack(sub,geom,arm)
            for seed in SEEDS:
                key=arm,seed
                model=nets[key];opt=opts[key]
                opt.zero_grad(set_to_none=True)
                en=t.zeros(2*len(sub)).index_add(0,index,model(feat)).view(-1,2)
                loss=(weights_t*softplus(SCALE*(en[:,0]-en[:,1]))).sum()
                loss.backward()
                assert t.isfinite(loss) and all(p.grad is not None and t.isfinite(p.grad).all() for p in model.parameters())
                opt.step()
                history.append(dict(epoch=e,arm=arm,seed=seed,loss=loss.item(),start=starts[key],sha=digest(t.nn.utils.parameters_to_vector(model.parameters()))))
    dump(root/(layer+'_epochs.tsv'),history)
    for (arm,s),m in nets.items():
        save(root/f'{layer}_{arm}_{s}.npz',**m.state_dict())
def train(run):
    assert run in ('fit1','fit2')
    guard();verify('fit.lock');verify('train_pool.lock')
    assert json.loads((D/'coverage_gates.json').read_text())['mode']=='reference_only'
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    cpuinfo()
    root=D/run;root.mkdir()
    start=time.monotonic()
    cases=loadcases()
    dump(root/'pairs.tsv',itertools.chain.from_iterable(r['sel'] for r in cases))
    for key in ('main','joint'):
        fit(cases,root,key)
        print(run,key,'seconds',time.monotonic()-start)
if __name__=='__main__':train(sys.argv[1])

