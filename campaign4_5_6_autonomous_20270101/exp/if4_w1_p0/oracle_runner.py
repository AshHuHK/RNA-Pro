"""Only an offline diagnostic process. No outputs in this directory may feed a blind search."""
from common import *
import numpy as np,csv,json,io
from energy_iface import Interface,ARMS
from projection import steps,dose,motions,EXTRA,unit,ids
check()
verify('frozen.sha256')
sys.path.insert(0,str(D.parent/'if4_a65'))
import io_w0 as io0
assert io0.ROOT==D.parent/'if4_a65'
N=512
def lrms(x,v,perms):
    return magnitude(x[:,perms]-v).amin(-1)
def perturb(handle,dom,kind,model,v):
    gen=sampling('IF4-P0-v1',handle,dom,kind)
    def unif(*shape):return t.rand(shape,generator=gen)
    def direction():return unit(t.randn(N,3,generator=gen))
    q=t.zeros(N,6+model.kin.nrot)
    # Alternate two radial ranges. No rejection sampling to obtain a particular outcome.
    radius=unif(N,1)
    far=t.arange(N)%2==1
    radius[~far]*=.90
    radius[far]=1.7+1.8*radius[far]
    q[:,:3]=radius*direction();q[:,3:6]=direction()*unif(N,1)*.42
    if kind=='flex':
        angles=(2*unif(8,model.kin.nrot)-1)*.44
        q[:,6:]=angles.repeat_interleave(64,0)
    x=model.kin.apply(v.expand(N,-1,-1),q)
    # Keep each internal conformer exactly matched within its stratum.
    return x,q
def write_row(out,r):
    if not out.tell():out.write('\t'.join(r)+'\n')
    out.write('\t'.join(str(a) for a in r.values())+'\n')
def h(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def frame(ident,rank,domain):
    k=sorted(io0.W)[int(ident[1:])-1]
    record=next(r for r in io0.rows(io0.D/'seeds.tsv') if r['target']==k and r['base']=='v2' and r['arm']=='L0' and r['rank']==str(rank))
    fp=io0.V/k/record['seed']/'L0/raw.npz'
    assert io0.register(fp)==record['raw_sha']
    io0.register(io0.C/(k+'.cif'))
    ref,v=io0.reference(k)
    pred,u,_=io0.pred(fp,k,0)
    seq,ccd=io0.Q[k]['seq'],io0.Q[k]['ccd']
    a=sorted(i for i in pred.keys()&ref.keys() if i[1]=="C1'")
    x,y=[io0.pts([z[i] for i in a]) for z in (pred,ref)]
    near=io0.ds(y,v).min(1)<=10
    if domain=='ref':
        r=ref
        u=io0.align(x[near],y[near])(u)
    else:
        r=pred
        v=io0.align(y[near],x[near])(v)
    # No evaluation symmetry permutation or receptor mask is sent to the score.
    keys=sorted(r)
    receptor=t.from_numpy(io0.pts([r[i] for i in keys]))
    start=t.from_numpy(u.copy())
    model=Interface(seq,keys,receptor,io0.graph(ccd),start.clone())
    perms=ids(io0.G[ccd]['perms'])
    v=t.from_numpy(v.copy())
    assert abs(float(lrms(start[None],v,perms)[0])-float(record['lrms']))<1.e-4
    return model,start,v,perms,dict(id=ident,domain=domain,rank=rank,key=k,seed=record['seed'],raw_sha=record['raw_sha'],
                    nrot=model.kin.nrot,permuted_channels=model.nperm,receptor=h(receptor),input_sha=h(start),
                    radius_of_gyration=float(magnitude(receptor-receptor.mean(0))))
def records(stage,ident):
    for dom in (['ref','pred'] if stage=='a' else ['pred']):
        for rank in ([1] if stage=='a' else [1,2,3]):
            obj,u,v,perms,m=frame(ident,rank,dom)
            for kind in (['real']+(['crystal'] if stage=='a' else [])+
                         ((['rigid']+(['flex'] if obj.kin.nrot else [])) if rank==1 else [])):
                if kind in ['rigid','flex']:
                    z,q=perturb(ident,dom,kind,obj,v)
                    ix=t.arange(len(z))
                    meta=dict(**m,kind=kind,seed64=seed64('IF4-P0-v1',ident,dom,kind),tape=h(q),n=len(z))
                else:
                    z=(u if kind=='real' else v)[None]
                    ix=t.tensor([rank if kind=='real' else 0])
                    meta=dict(**m,kind=kind,n=1)
                L=lrms(z,v,perms)
                if stage=='b' and kind!='real':
                    ok=(L>=2)&(L<4)
                    z,ix,L=z[ok],ix[ok],L[ok]
                meta.update(eligible=len(z),pose_fingerprint=h(z))
                yield obj,meta,ix,z,L,v,perms
def snapshot(tensors):
    return {k:(x.int() if x.dtype==t.bool else x.detach()).tolist() for k,x in tensors.items()}
def at(stats,j):
    return {k:v[j] for k,v in stats.items()}
def branch(arm,model,X,Y,params,raw,Et,ref,perms,L):
    y=Y[arm]
    d=dose(Y,X,arm)
    es,stats=model.score(y)
    q=params[arm]
    direction='TrueForce' if arm in EXTRA else arm
    afterL=lrms(y,ref,perms)
    d.update(motions(model.kin,X,q))
    d.update(accepted=(d['D']>1.e-7),dl=afterL-L,hard_after=stats['hard'],after_lrms=afterL,
             E_after=es[direction],I_after=stats['I'],contacts_after=stats['contacts'],density_after=stats['density'],
             minimum_after=stats['minimum'],true_E_after=es['TrueForce'])
    assert d['D'].max()<=.10
    return snapshot(d)
@t.no_grad()
def main(stage,ident,root):
    assert stage in ('a','b') and ident in [f'w{k:02d}' for k in range(1,9)]
    root=D/root
    assert root.resolve().parent==D and not (root/(stage+ident+'.tsv')).exists()
    with (root/(stage+ident+'.tsv')).open('x') as out,(root/(stage+ident+'.jsonl')).open('x') as manifest:
        for obj,meta,ix,X,L,v,perms in records(stage,ident):
            print(stage,ident,meta['domain'],meta['rank'],meta['kind'],len(X),flush=True)
            gen=sampling('IF4-P0-random',ident,meta['kind'],str(meta['rank']))
            noise=t.randn(X.shape,generator=gen)
            if stage=='b':meta['random_sha']=h(noise)
            manifest.write(json.dumps(meta,sort_keys=True)+'\n')
            for start in range(0,len(X),32):
                check()
                x=X[start:start+32];l=L[start:start+32]
                if stage=='a':
                    es,f=obj.score(x);other={};armnames=ARMS
                else:
                    es,f,Y,params,amp=steps(obj,x,meta['kind']!='rigid',noise[start:start+32])
                    armnames=ARMS+EXTRA
                    other={a:branch(a,obj,x,Y,params,f,es,v,perms,l) for a in armnames}
                info=snapshot(f);initial=snapshot(es)
                for j in range(len(x)):
                    i=int(ix[start+j]);kind=meta['kind']
                    rr=dict(id=ident,domain=meta['domain'],kind=kind,idx=i,strain=i//64 if kind=='flex' else 0,
                        lrms=float(l[j]),**at(info,j))
                    for m,a in enumerate(armnames):
                        r=dict(**rr,arm=a,E=initial['TrueForce' if a in EXTRA else a][j])
                        if stage=='b':
                            r.update(**at(other[a],j),rna_move=0,projected_force=float(amp[m,j]))
                        write_row(out,r)
    (root/(stage+ident+'.sources')).write_text(''.join(s+'  '+p+'\n' for p,s in sorted(io0.seen.items())))
    verify('frozen.sha256')
if __name__=='__main__':main(*sys.argv[1:])
