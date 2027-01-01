"""One locked reference-domain oracle evaluation. Nothing here is a blind delivery."""
from base75 import *
from pool75 import lrms
from fit75 import SEEDS,SCALE,create
from neural75 import Context, ARMS
from physics75 import Physics
from concurrent.futures import ProcessPoolExecutor
import inputs75
from functools import lru_cache
BL=32
@lru_cache(None)
def models(layer):
    nets={}
    for arm in ARMS:
        for s in SEEDS:
            m=create(s)
            m.load_state_dict(fetch(f'fit1/{layer}_{arm}_{s}.npz'),strict=True)
            m.eval().requires_grad_(False)
            nets[arm,s]=m
    return nets
def score_batch(layer,p,ctx,x,grad):
    energy,forces,aux=p.scores(x,grad=grad)
    ref=energy['RepulsionOnly']
    bank=models(layer)
    with t.set_grad_enabled(grad):
        z=x.detach().requires_grad_(grad)
        geom=ctx.geometry(z)
        tr={a:ctx.transform(geom,a) for a in ARMS}
        for arm in [*ARMS,'infer_type','infer_geo']:
            a=arm.removeprefix('infer_')
            net='full' if arm.startswith('infer_') else a
            scaled=[SCALE*bank[net,s](tr[a]) for s in SEEDS]
            mean=t.stack(scaled).mean(0)
            energy[arm]=ref+mean.detach()
            if arm in ARMS:
                for s,v in zip(SEEDS,scaled):
                    energy[f'{arm}_{s}']=ref+v.detach()
            if grad:
                def force(q):
                    f=t.autograd.grad(q.sum(),z,retain_graph=True)[0]
                    return forces['RepulsionOnly']-f
                forces[arm]=force(mean)
                if arm=='full':
                    for s,v in zip(SEEDS,scaled):
                        forces[f'{arm}_{s}']=force(v)
    assert all(t.isfinite(v).all() for v in itertools.chain(energy.values(),forces.values()))
    out={'E_'+a:v for a,v in energy.items()}
    out.update({'E0_'+a:v-aux['I'] for a,v in energy.items()})
    out.update(aux)
    return out,forces
def movement(p,x,F,flex,noise,v,perms,L):
    F={**F,'Reverse':-F['full'],'Random':noise}
    y=p.project(x,F,flex)
    def mag(a):return rms(a.flatten(1,2))
    def norm(a):return t.linalg.vector_norm(a,dim=-1).amax((1,2))
    u=y['full'];rep=y['RepulsionOnly']
    actual={};specific=u-rep
    for k,z in y.items():
        step=mag(z-x)
        assert step.max()<=.100001
        ell=lrms(z,v,perms)
        assert t.isfinite(ell).all()
        for tag,q in [('delta',ell-L),('step',step),('att',mag(z-rep)),('gap',mag(z-u)),('maximum',norm(z-x)),('force_rms',mag(F[k]))]:
            actual[tag+'_'+k]=q
    return actual
def evalpiece(layer,p,ctx,frame,a,indices,flex,noise):
    idx=t.as_tensor(indices,dtype=t.long)
    x=a['x'][idx]
    q,forces=score_batch(layer,p,ctx,x,flex is not None)
    assert t.equal(q['hard'],a['hard'][idx])
    z={}
    if flex is not None:
        z=movement(p,x,forces,flex,noise[idx],frame['v'],frame['perms'],a['L'][idx])
    return q,z
def start(row):
    guard()
    layer,r=row
    name=r['name'];assert r['domain']=='ref' and r['split'] in ('dev','w0')
    assert layer=='main' or (r['joint']=='1' and r['split']=='dev')
    a=fetch(r['file'])
    frame=inputs75.load(name,'ref')
    p=Physics(frame['chains'],frame['mol'],frame['anchor'])
    ctx=Context(frame['chains'],frame['mol'])
    assert sha(r['file'])==r['sha256']
    assert r['file']==f'data/{name}_ref.npz'
    checks=ctx.control_stats()
    assert checks['geo_moved'] and checks['type_pair_changed'] and checks['geo_pair_changed']
    N=len(a['x'])
    noise=t.randn(a['x'].shape,generator=gen('D2-step-v1',name,'ref'))
    output={}
    seen=t.zeros(N,dtype=t.long)
    move=t.zeros_like(seen)
    tic=time.monotonic()
    for flex,mask in [(None,a['bin']!=1),(False,(a['bin']==1)&(a['kind']==0)),(True,(a['bin']==1)&(a['kind']==1))]:
        eligible=t.where(mask)[0]
        for sl in chunks(len(eligible),BL):
            guard()
            idx=eligible[sl]
            q,z=evalpiece(layer,p,ctx,frame,a,idx,flex,noise)
            for key,val in itertools.chain(q.items(),z.items()):
                if key not in output:output[key]=t.zeros(N,dtype=val.dtype)
                output[key][idx]=val
            seen[idx]+=1
            if z:move[idx]+=1
    assert (seen==1).all() and t.equal(move.bool(),a['bin']==1)
    assert all(t.isfinite(v).all() for v in output.values())
    output['moved_mask']=move.bool()
    fp=f'scores/{layer}_{name}.npz'
    save(fp,**output)
    print('sealed',layer,name,N,int(move.sum()),'seconds',round(time.monotonic()-tic,2),flush=True)
    return dict(layer=layer,name=name,n=N,nmid=int(move.sum()),**checks,file=fp,sha256=sha(fp))
def verify_eval():
    for q in ('pool.lock','coverage.lock','fit.lock','weights.lock','eval.lock'):verify(q)
    assert json.loads((D/'coverage_gates.json').read_text())['mode']=='reference_only'
def main():
    guard();verify_eval()
    out=D/'scores';out.mkdir()
    tasks=[(layer,r) for r in rows('coverage_v1.tsv') if r['domain']=='ref' for layer in (('main','joint') if r['joint']=='1' else ('main',))]
    assert len(tasks)==16
    inputs75._graphs()
    tic=time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pl:
        z=list(pl.map(start,tasks,chunksize=1))
    dump('scored.tsv',z)
    print('seconds',round(time.monotonic()-tic,2))
if __name__=='__main__':main()

