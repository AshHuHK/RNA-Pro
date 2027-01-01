"""Read-only reproducibility checks. No resampling, updates or selection."""
from base75 import *
import score75 as s
import inputs75
from statistics import mean
def training():
    verify('train_pool.lock')
    q=sorted((D/'fit1').iterdir());assert len(q)==29
    assert all(sha(fp)==sha(D/'fit2'/fp.name) for fp in q)
    for layer in ('main','joint'):
        weights=rows('fit1/'+layer+'_weight.tsv')
        blocks={r['block'] for r in weights}
        for k in blocks:
            assert abs(sum(float(r['weight']) for r in weights if r['block']==k)-1/len(blocks))<1e-6
        log=rows('fit1/'+layer+'_epochs.tsv')
        assert len(log)==240
        nets=s.models(layer)
        for (a,seed),m in nets.items():
            v=t.nn.utils.parameters_to_vector(m.parameters())
            y=[r for r in log if r['arm']==a and r['seed']==str(seed)]
            assert [int(r['epoch']) for r in y]==list(range(20))
            assert digest(v)==y[-1]['sha'] and digest(v)!=y[0]['start']
        print('weights',layer,len(weights),len(blocks),len(nets),'epochs',len(log))
    pairs=rows('fit1/pairs.tsv')
    print('paired observations',len(pairs),'raw fallback',collections.Counter(r['name'] for r in pairs if r['raw_fallback']=='1'))
    for r in rows('train_v1.tsv'):
        q=[v for v in pairs if v['name']==r['name']];assert len(q)==20
        a=fetch(r['file'])
        for v in q:
            u,b=int(v['near']),int(v['mid'])
            assert int(a['bin'][u])==0 and int(a['bin'][b])==1
            assert a['stratum'][u].item()==a['stratum'][b].item()==int(v['stratum'])
            if v['raw_fallback']=='0':
                assert not (a['hard'][u] or a['hard'][b])
            else:assert int(r['pairs'])==0
def check(r):
    name=r['name'];layer=r['layer']
    a=fetch('data/'+name+'_ref.npz')
    pred=fetch(r['file'])
    assert r['file']==f'scores/{layer}_{name}.npz' and sha(r['file'])==r['sha256']
    frame=inputs75.load(name,'ref')
    p=s.Physics(frame['chains'],frame['mol'],frame['anchor'])
    ctx=s.Context(frame['chains'],frame['mol'])
    assert all(int(r[k])==v for k,v in ctx.control_stats().items())
    noise=t.randn(a['x'].shape,generator=gen('D2-step-v1',name,'ref'))
    n=0;values=0;parts=0
    assert t.equal(pred['hard'],a['hard']) and t.equal(pred['moved_mask'],a['bin']==1)
    assert (pred['step_full']<=.100001).all()
    for flex,mask in [(None,a['bin']!=1),(False,(a['bin']==1)&(a['kind']==0)),(True,(a['bin']==1)&(a['kind']==1))]:
        ix=t.where(mask)[0][:s.BL]
        if not len(ix):continue
        q,z=s.evalpiece(layer,p,ctx,frame,a,ix,flex,noise)
        for k,v in {**q,**z}.items():
            assert v.dtype==pred[k].dtype
            assert digest(v)==digest(pred[k][ix]),(layer,name,k)
            values+=v.numel()
        n+=len(ix)
        parts+=1
    return n,values,parts
def main():
    s.verify_eval()
    verify('scores.lock')
    training()
    assert not any('pred' in x.name for x in (D/'scores').iterdir())
    r=rows('scored.tsv');assert len(r)==16
    cases=[check(q) for q in r]
    print('exact batch replay','cases',len(cases),'samples fields batches',[sum(z) for z in zip(*cases)])
    for layer,k in [('main','d'),('main','w'),('joint','d')]:
        group=[q for q in r if q['layer']==layer and q['name'].startswith(k)]
        print(layer,k,'n',sum(int(q['n']) for q in group),'mid',sum(int(q['nmid']) for q in group))
    print('all checks PASS')
if __name__=='__main__':main()

