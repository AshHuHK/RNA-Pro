"""Synthetic-only numerical checks. No files, real records, optimization or training."""
import os
import sys
from pathlib import Path
tmp=Path(__file__).resolve().parent/'runtime/neural75'
tmp.mkdir(parents=True, exist_ok=True)
for key in ('HOME','TMPDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR','MPLCONFIGDIR','TORCH_HOME'):
    os.environ[key]=str(tmp)
assert sys.dont_write_bytecode and __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
import torch
from rdkit import Chem
import neural75 as mod
from neural75 import Net, Context, ARMS

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.manual_seed(7500)


def chain(seq):
    labels=[(i,n) for i,t in enumerate(seq,1) for n in (mod.BACK[:3]+mod.BASE[t].split())]
    return seq,labels,torch.randn(len(labels),3)*2.6


def run():
    model=Net()
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count==1657
    chains=[chain("ACGU"),chain("UG")]
    graph=Chem.MolFromSmiles("CC(C)OC(=O)NCCN")
    ctx=Context(chains,graph)
    n=graph.GetNumHeavyAtoms()
    x=(torch.randn(3,2,n,3)*1.5).requires_grad_()
    geom=ctx.geometry(x)
    all_ids=torch.arange(len(ctx.rna)*n)
    assert torch.equal(ctx.geo_perm.sort().values,all_ids) and (all_ids!=ctx.geo_perm).all()
    assert torch.equal(ctx.lig.sort().values,ctx.lig[ctx.lig_perm].sort().values)
    assert (ctx.lig!=ctx.lig[ctx.lig_perm]).any()
    start=0
    for _,keys,_ in chains:
        stop=start+len(keys)
        orig,shuf=ctx.rna[start:stop],ctx.rna[ctx.rna_perm[start:stop]]
        assert (orig!=shuf).any() and torch.equal(orig.sort().values,shuf.sort().values)
        start=stop
    print("trainable",count,"full pairs",len(all_ids),"permuted pairs",int((ctx.geo_perm!=all_ids).sum()))
    print("controls",ctx.control_stats())
    assert all(ctx.control_stats().values())
    net_input=ctx.transform(geom,'full')
    assert torch.equal(net_input[4],ctx.transform(geom,"geo")[4])
    assert torch.equal(net_input[5],ctx.transform(geom,"geo")[5])
    g=ctx.features(x,"dist")
    assert all(torch.count_nonzero(v)==0 for v in (g[2],g[3],g[4][:,12:]))
    # All physical edges are found; a new block size cannot change enumeration.
    want=torch.cdist(ctx.xyz,x.detach().reshape(-1,3),compute_mode='donot_use_mm_for_euclid_dist')
    assert int((want<mod.CUT).sum())==len(geom[1])
    orig_block=mod.BLOCK
    try:
        mod.BLOCK=7
        assert all(torch.equal(a,b) for a,b in zip(geom,ctx.geometry(x)))
    finally:mod.BLOCK=orig_block
    rot,_=torch.linalg.qr(torch.randn(3,3))
    rot[:,0]*=torch.linalg.det(rot).sign()
    off=torch.tensor([1.,-2.,.5])
    rotated=Context([(s,k,r@rot+off) for s,k,r in chains],graph)
    xr=(x.detach()@rot+off).requires_grad_()
    perm=torch.randperm(n)
    order=[]
    for s,keys,pos in reversed(chains):
        ids=torch.randperm(len(keys))
        order.append((s,[keys[j] for j in ids],pos[ids]))
    other=Context(order,Chem.RenumberAtoms(graph,perm.tolist()))
    xp=x.detach()[:,:,perm].requires_grad_()
    direction=torch.randn_like(x)
    v=direction/direction.norm()
    before=torch.random.get_rng_state()
    past=[]
    for arm in ARMS:
        ft=ctx.transform(geom,arm)
        assert all(torch.equal(u,w) for u,w in zip(ft,ctx.features(x,arm)))
        z=model(ft)
        assert z.shape==(len(x),) and z.dtype==torch.float32 and torch.isfinite(z).all()
        assert all(not torch.equal(z,q) for q in past)
        past.append(z.detach())
        grad,=torch.autograd.grad(z.sum(),x,retain_graph=True)
        assert torch.isfinite(grad).all() and grad.norm()>0
        zr=model(rotated.features(xr,arm))
        gr,=torch.autograd.grad(zr.sum(),xr)
        zp=model(other.features(xp,arm))
        gp,=torch.autograd.grad(zp.sum(),xp)
        errors=[float((u-w).detach().abs().max()) for u,w in ((z,zr),(z,zp),(grad@rot,gr),(grad[:,:,perm],gp))]
        assert max(errors)<3.e-6,errors
        single=sum(model(ctx.features(x[:,i:i+1],arm)) for i in range(2))
        assert torch.allclose(z,single,atol=1.e-6,rtol=0)
        assert torch.allclose(z,model(ctx.features(x.flip(1),arm)),atol=1.e-6,rtol=0)
        step=.02
        with torch.no_grad():
            plus,minus=[model(ctx.features(x+a*v,arm)) for a in (step,-step)]
        finite=(plus-minus).sum()/(2*step)
        exact=(grad*v).sum()
        err=float(abs(finite-exact))
        assert err<2.e-5,(finite,exact)
        print(arm,"rot/reorder scalar+gradient max",errors,"directional",float(exact),"FD",float(finite),"err",err)
        model.zero_grad(set_to_none=True)
        z.sum().backward(retain_graph=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.equal(before,torch.random.get_rng_state())
    # Saturated far field, exact coincidence and cutoff with a one-site graph.
    point=Chem.MolFromSmiles("C")
    small=Context([("A",[(1,"C2")],torch.zeros(1,3))],point)
    y=torch.tensor([[0.,0.,0.],[6.499,0.,0.],[6.5,0.,0.],[99.,0.,0.]]).view(4,1,1,3).requires_grad_()
    out=model(small.features(y,'full'))
    d,=torch.autograd.grad(out.sum(),y)
    assert torch.isfinite(d).all() and torch.equal(out[2:],torch.zeros(2))
    assert abs(out[1])<1.e-8 and abs(d[1]).max()<1.e-6
    z=model(small.features(y[3:],'full'))
    dz,=torch.autograd.grad(z.sum(),y)
    assert torch.count_nonzero(dz)==0
    print("outside, empty, overlap and support boundary",out.detach().tolist())
    assert not torch.cuda.is_initialized()
    print("PASS CPU",torch.__version__,"synthetic tensors and conformer-free graph only")


if __name__=='__main__':run()
