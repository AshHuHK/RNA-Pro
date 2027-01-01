"""Only frozen train cases. Replay 480 updates without reading Dev or W0 scores."""
from score76 import *
def train_cases():
    bank={}
    pairs=defaultdict(list)
    for r in read(A/'fit1/pairs.tsv'):pairs[r['name']].append(r)
    assert set(pairs)=={n for n,z in groups.items() if z['split']=='train'}
    for n in sorted(pairs):
        r=groups[n];af=frame(n);assert r['split']=='train'
        a=read_tensors(check(A/f'data/{n}_ref.npz',rows[n,'ref']['sha256']))
        candidates=defaultdict(lambda:defaultdict(list))
        rng=tape_rng('D2-train-pair-v1',n)
        for fallback in (0,1):
            candidates.clear()
            for idx,(s,b,h) in enumerate(zip(a['stratum'].tolist(),a['bin'].tolist(),a['hard'].tolist(),strict=True)):
                if b<=1 and (fallback or not h):candidates[s][b].append(idx)
            good=sorted(k for k,d in candidates.items() if len(d)==2)
            if good:break
        def choose(pool):return pool[t.randint(0,len(pool),size=(1,),generator=rng).item()]
        allidx=[]
        assert len(pairs[n])==20
        for e,expected in enumerate(pairs[n]):
            group=choose(good);i,j=[choose(candidates[group][b]) for b in (0,1)]
            actual=dict(name=n,epoch=e,stratum=group,near=i,mid=j,raw_fallback=fallback,hard_near=int(a['hard'][i]),hard_mid=int(a['hard'][j]))
            assert {k:str(v) for k,v in actual.items()}==expected
            allidx.extend([i,j])
        seq=','.join(sorted(q[0] for q in af['chains']))
        bank[n]=dict(fam=r['block'],seq=hashlib.sha256(seq.encode()).hexdigest(),ctx=nn.Context(af['chains'],af['mol']),x=a['x'][allidx],
                     fallback=fallback,n_hard=int(a['hard'][allidx].sum()),distinct_near=len(set(allidx[::2])),distinct_mid=len(set(allidx[1::2])))
    return bank
def compose(inputs,arm):
    offset=0;owners=[];stack=[]
    for j,(ctx,features0) in enumerate(inputs):
        empty,ids,a,b,u,w=features(ctx,features0,arm)
        stack.append((empty.reshape(-1,1),ids+offset,a,b,u,w))
        offset+=empty.numel()
        owners.extend([j*2]*empty.size(1)+[j*2+1]*empty.size(1))
    return tuple(t.cat(tensors) for tensors in zip(*stack)),t.tensor(owners)
def repeat(layer,data):
    samples={n:z for n,z in data.items() if layer=='main' or groups[n]['joint']=='True'}
    freq=Counter((s['fam'],s['seq']) for s in samples.values());fams=Counter(k[0] for k in freq)
    w=t.tensor([1/(len(fams)*fams[s['fam']]*freq[s['fam'],s['seq']]) for s in samples.values()])
    stats=[]
    for (n,z),r,ww in zip(samples.items(),read(A/'fit1'/(layer+'_weight.tsv')),w,strict=True):
        assert n==r['name'] and z['seq']==r['composition_sha'] and float(r['weight'])==float(ww) and r['block']==z['fam']
        stats.append(dict(layer=layer,name=n,target=groups[n]['key'],family=r['block'],weight=float(ww),
          fallback=z['fallback'],hard=z['n_hard'],distinct_near=z['distinct_near'],distinct_mid=z['distinct_mid']))
    nets={};starts={};opt={}
    for key in itertools.product(ARMS,SEEDS):
        t.manual_seed(key[1]);net=nn.Net()
        nets[key]=dict(net.named_parameters())
        starts[key]=digest(t.cat([v.detach().flatten() for v in nets[key].values()]))
        opt[key]=t.optim.Adam(net.parameters(),lr=0.012,weight_decay=0.0001,foreach=False,fused=False)
    history=iter(read(A/'fit1'/(layer+'_epochs.tsv')))
    seen=[];trained=layer_weights(layer)
    for e in range(20):
        stop()
        frames=[(v['ctx'],v['ctx'].geometry(v['x'][2*e:2*e+2])) for v in samples.values()]
        for arm in ARMS:
            z,index=compose(frames,arm)
            for s in SEEDS:
                key=arm,s;state=nets[key];o=opt[key];o.zero_grad(set_to_none=True)
                scores=t.zeros(2*len(samples)).index_add(0,index,forward(state,z)).reshape(-1,2)
                cost=t.sum(w*fn.softplus(4.*(scores[:,0]-scores[:,1])))
                cost.backward();o.step()
                h=next(history);assert (h['arm'],int(h['seed']),int(h['epoch']))==(arm,s,e)
                final=digest(t.cat([p.detach().flatten() for p in state.values()]))
                assert h['start']==starts[key] and float(h['loss'])==cost.item() and h['sha']==final,(layer,arm,s,e,h['loss'],cost.item())
                if e==19:
                    assert set(state)==set(trained[key]) and all(digest(state[k])==digest(trained[key][k]) for k in state)
                    seen.append(dict(layer=layer,arm=arm,seed=s,n_epochs=e+1,n_params=sum(q.numel() for q in state.values()),
                        start=starts[key],last=final,loss=cost.item(),errors=0))
    assert next(history,None) is None
    return stats,seen
if __name__=='__main__':
    invariant_inputs()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    for f in (A/'fit1').glob('*'):check(A/'fit2'/f.name,sha(f))
    z=train_cases();summary=[];models=[]
    for layer in ['main','joint']:
        rows0,co=repeat(layer,z)
        print('verified',layer,len(rows0),len(co),'hard',sum(q['hard'] for q in rows0),flush=True)
        summary.extend(rows0);models.extend(co)
    table(D/'fit_replay.tsv',models);table(D/'train_pairs.tsv',summary)
