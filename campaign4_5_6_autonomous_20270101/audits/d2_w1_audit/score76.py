"""Independent FP32 model and force replay. No calls to A75 fitting, scoring, projection wrapper or gate code."""
from coverage76 import *
import torch.nn.functional as fn
import time
sys.path.append(str(A))
check(A/'neural75.py','e1fe9cd43f3e610b11eb6c6a9c4e8311f2b3f37af22ba1fc777e0d1d56ee686c')
check(A/'physics75.py','6d62e64964517e40f294683d6522f455c902add334268e1f70c9526391bd018f')
import neural75 as nn
import physics75 as phys
assert Path(nn.__file__).parent==Path(phys.__file__).parent==A
SEEDS=(7501,7502,7503)
ARMS=('full','type','geo','dist')
WORK=D/'runtime'/'recomputed'
def read_tensors(f):
    with np.load(f,allow_pickle=False) as z:return {k:t.from_numpy(z[k]) for k in z.files}
def invariant_inputs():
    for nam,h in [('fit.lock','c14070fe03019877fd84d16511546641c28ae85cc08c188372bccb923a16b12c'),
                  ('weights.lock','b1279ba82fd5805ac9d8630b8ed3746db9da2d5b63e7ff267178b562ad9bb269')]:locks(A/nam,h)
    assert load(D/'decision.json')['mode']=='reference_only'
def layer_weights(layer):
    store={}
    for arm in ARMS:
        for s in SEEDS:
            fname=f'{layer}_{arm}_{s}.npz'
            f=A/'fit1'/fname
            check(A/'fit2'/fname,sha(f))
            obj=read_tensors(f)
            assert sum(v.numel() for v in obj.values())==1657
            assert all(v.dtype==t.float32 and t.isfinite(v).all() for v in obj.values())
            store[arm,s]=obj
    return store
def features(ctx,geom,arm):
    # Use the frozen atom geometry. Recreate all feature combinations without Context.transform.
    empty,idx,edge,rad,ang,w=geom
    if arm=='geo':edge=ctx.geo_perm[edge]
    i=edge//ctx.n;j=edge%ctx.n
    if arm=='type':i=ctx.rna_perm[i];j=ctx.lig_perm[j]
    a,b=ctx.rna[i],ctx.lig[j]
    if arm=='dist':a,b,ang=t.zeros_like(a),t.zeros_like(b),t.zeros_like(ang)
    return empty,idx,a,b,t.cat([rad,ang],1),w
def forward(state,z):
    empty,idx,a,b,feat,w=z
    emb=fn.embedding(a,state['left.weight'])*fn.embedding(b,state['right.weight'])
    v=t.cat([emb,feat],1)
    for i in ('0','2','4'):
        v=fn.linear(v,state['mix.'+i+'.weight'],state['mix.'+i+'.bias'])
        if i!='4':v=fn.silu(v)
    denom=empty.flatten().index_add(0,idx,w)+1.
    num=empty.flatten().index_add(0,idx,w*v.squeeze(-1))
    return (num/denom).view_as(empty).sum(-1)
def pull(e,x):return t.autograd.grad(e.sum(),x,retain_graph=True)[0]
def reference_part(p,x,moving):
    z=x.detach().requires_grad_(moving)
    raw=[obj.terms(z[:,i]) for i,obj in enumerate(p._sites)]
    arms=[prior.energies(c) for c in raw]
    common=arms[0];aux=raw[0]
    if len(raw)>1:
        dx=cd(z[:,0],z[:,1])
        penalty=((p._limit-dx).relu()/.35).square().sum((1,2))
        common={k:val+arms[1][k]+penalty for k,val in common.items()}
        aux={key:val+raw[1][key] for key,val in raw[0].items() if key in ('I','contacts','H','J','P','S','O','B','C')}
        aux['hard']=(dx.amin((1,2))<2)|raw[0]['hard']|raw[1]['hard']
    force={}
    if moving:
        rep=-pull(common['RepulsionOnly'],z)
        grads={k:pull(aux[k],z) for k in 'HJPSOBC'}
        for k,h,p0 in zip(prior.en.ARMS[:4],'HJHH','PPSO'):
            force[k]=rep+.25*grads['B']+grads[h]+grads[p0]
        force['NonSpec_Compress']=rep+4*grads['C'];force['RepulsionOnly']=rep
    return {k:v.detach() for k,v in common.items()},force,{k:aux[k].detach() for k in ['I','contacts','hard']}
def physical(p,x,moving):
    parts=list(zip(*(reference_part(p,sub,moving) for sub in x.split(p._batch))))
    return [{k:t.cat([r[k] for r in piece]) for k in piece[0]} for piece in parts]
def pieces(fr,p,ctx,states,x,moving):
    with t.set_grad_enabled(moving):
        en,F,aux=physical(p,x,moving)
        v=x.detach().requires_grad_(moving)
        geo=ctx.geometry(v)
        for arm in (*ARMS,'infer_type','infer_geo'):
            trial='full' if arm.startswith('infer_') else arm
            data=features(ctx,geo,arm.split('_')[-1])
            z=[4.*forward(states[trial,s],data) for s in SEEDS]
            avg=t.stack(z).mean(0)
            base='RepulsionOnly'
            en[arm]=en[base]+avg.detach()
            if moving:F[arm]=F[base]-pull(avg,v)
            if trial==arm:
                for value,s in zip(z,SEEDS):
                    k=f'{arm}_{s}';en[k]=en[base]+value.detach()
                    if moving and arm=='full':F[k]=F[base]-pull(value,v)
    for key,value in en.items():
        aux['E_'+key]=value;aux['E0_'+key]=value-aux['I']
    return aux,F
def step(fr,p,x,F,flex,noise,L):
    F.update(Reverse=-F['full'],Random=noise)
    flat=x.flatten(0,1);fields={k:q.flatten(0,1) for k,q in F.items()}
    assert all(t.isfinite(v).all() for v in fields.values())
    pos=prior.pr.project(p.kin,flat,fields,flex)[0]
    y={k:z.view_as(x) for k,z in pos.items()}
    out={}
    mag=lambda z:reference_rms(z.flatten(1,2))
    for arm,z in y.items():
        u=z-x
        vals=dict(delta=loss(fr,z)-L,step=mag(u),att=mag(z-y['RepulsionOnly']),gap=mag(z-y['full']),
                  maximum=u.norm(dim=-1).flatten(1).amax(1),force_rms=mag(F[arm]))
        assert float(vals['step'].max())<=.100001
        out.update({k+'_'+arm:v for k,v in vals.items()})
    return out
def jobs():
    return [(layer,name) for name,h in sorted(groups.items()) if h['split']!='train' for layer in (('main','joint') if h['joint']=='True' else ('main',))]
def replay(job):
    layer,name=job;stop();assert job in jobs()
    path0=WORK/f'{layer}_{name}.npz'
    assert not path0.exists() and not (D/'SHA256SUMS').exists()
    start=time.monotonic()
    fr=frame(name)
    p=phys.Physics(fr['chains'],fr['mol'],fr['anchor'])
    ctx=nn.Context(fr['chains'],fr['mol']);states=layer_weights(layer)
    row=rows[name,'ref']
    a=read_tensors(check(A/row['file'],row['sha256']))
    x=a['x'];rng=tape_rng('D2-step-v1',name,'ref')
    noise=t.randn(x.shape,generator=rng)
    mid=a['bin']==1;out={'moved_mask':mid}
    included=t.zeros(len(x),dtype=t.long)
    for mode in (-1,0,1):
        ids=t.where((~mid) if mode<0 else mid&(a['kind']==mode))[0]
        for idx in ids.split(32):
            if not len(idx):continue
            stop()
            z=x[idx]
            obj,F=pieces(fr,p,ctx,states,z,mode>=0)
            if mode>=0:obj.update(step(fr,p,z,F,mode==1,noise[idx],a['L'][idx]))
            for k,v in obj.items():
                if k not in out:out[k]=t.zeros(len(x),dtype=v.dtype)
                out[k][idx]=v
            included[idx]+=1
    assert (included==1).all() and t.equal(out['hard'],a['hard']) and all(t.isfinite(v).all() for v in out.values())
    with path0.open('xb') as h:np.savez(h,**{k:v.numpy() for k,v in out.items()})
    print('finished',layer,name,len(x),int(mid.sum()),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    invariant_inputs()
    assert (A/'eval.lock').exists()
    locks(A/'eval.lock')
    graphdb();todo=jobs();assert len(todo)==16
    WORK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:list(pool.map(replay,todo))
