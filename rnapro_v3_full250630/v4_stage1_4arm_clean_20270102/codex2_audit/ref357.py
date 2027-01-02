"""Signed V4 objectives. All geometric arithmetic is FP32 outside autocast."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from contracts import require, ARMS

TILE = 256


def distances(x, y):
    return torch.linalg.vector_norm(x.unsqueeze(-2) - y.unsqueeze(-3), dim=-1)


@torch.no_grad()
def interface_mask(y, r, p, chunk=TILE):
    ans=torch.zeros_like(r)
    ir=r.nonzero().flatten()
    ip=p.nonzero().flatten()
    for i in range(0,ir.numel(),chunk):
        left=ir[i:i+chunk]
        for j in range(0,ip.numel(),chunk):
            right=ip[j:j+chunk]
            hits=distances(y[left],y[right])<8.
            ans[left] |= hits.any(1)
            ans[right] |= hits.any(0)
    return ans


def weights(arm, y, valid, rna, protein, dna, ligand, onehop=False):
    require(arm in ARMS and valid.ndim==1 and len(y)==len(valid),"weight shape/arm")
    valid=valid.bool()
    r,p,d,g=(valid & m.bool() for m in (rna,protein,dna,ligand))
    n=valid.sum().float()
    require(bool(n>0),"no supervised atoms")
    require(not bool((r&p).any()),"ambiguous RP")
    if onehop:
        require(not bool(rna.bool().any()) and bool(p.any()),"onehop")
    if arm=="NATIVE":
        w=valid.float()*(1+5*r.float()+5*d.float()+10*g.float())
        return w,w/(3*(n+1e-6))
    i=interface_mask(y,r,p) if not onehop else torch.zeros_like(r)
    u=r.float()/r.sum().clamp_min(1)+p.float()/p.sum().clamp_min(1)+i.float()/(i.sum()+32.)
    require(bool(u.sum()>0),"empty balanced weights")
    b=u/u.sum()
    return n*b,b/3.


def aligned_mse(x,y,sigma,fit,score):
    """Fit GT to each prediction without reflection, preserving centre gradients."""
    x,y,sigma=x.float(),y.float(),sigma.float()
    require(x.ndim==3 and y.shape==x.shape[1:] and x.shape[-1]==3 and
            sigma.shape==(x.size(0),) and fit.shape==score.shape==y.shape[:1],"MSE shapes")
    require(bool(torch.isfinite(x).all() & torch.isfinite(y).all() &
                 torch.isfinite(sigma).all() & (sigma>0).all()),"invalid coordinates/noise")
    fit=fit.float()
    score=score.float()
    require(bool(torch.isfinite(fit).all() & torch.isfinite(score).all() &
                 (fit>=0).all() & (score>=0).all() & (fit.sum()>0) & (score.sum()>0)),
            "nonpositive/nonfinite weights")
    require(torch.equal(fit>0,score>0) and
            torch.allclose(fit/fit.sum(),score/score.sum(),rtol=2e-6,atol=1e-12),
            "fit and score must be proportional")
    anchor=(fit>0).to(torch.int32).argmax().item()
    x0=x-x[:,anchor:anchor+1]
    xc=x0-(x0*fit[:,None]).sum(-2,keepdim=True)/fit.sum()
    with torch.no_grad():
        y0=y-y[anchor]
        yc=y0-(y0*fit[:,None]).sum(-2,keepdim=True)/fit.sum()
        cov=(yc*fit[:,None]).T @ xc.detach()
        require(bool(torch.isfinite(cov).all()),"nonfinite covariance")
        u,s,vh=torch.linalg.svd(cov,full_matrices=False)
        sign=torch.linalg.det(u@vh).sign()
        require(bool(torch.isfinite(s).all() & torch.isfinite(u).all() &
                     torch.isfinite(vh).all() & (sign.abs()==1).all()),"invalid Kabsch SVD")
        rot=u @ torch.diag_embed(torch.stack([torch.ones_like(sign),torch.ones_like(sign),sign],-1)) @ vh
        aligned=yc @ rot
    result=(((xc-aligned).square().sum(-1)*score).sum(-1)*(sigma.reciprocal().square()+1./256)).mean()
    require(bool(torch.isfinite(result)),"nonfinite MSE")
    return result


def _tile(xl,xr,y,flags,i,j,arm):
    """All quadratic intermediates are local to this recomputation boundary."""
    l=slice(i,i+xl.size(1))
    r=slice(j,j+xr.size(1))
    valid,rna,protein,nuc,ids=flags
    d=distances(y[l],y[r])
    edge=valid[l,None]&valid[None,r]&(ids[l,None]!=ids[None,r])
    err=(distances(xl,xr)-d).abs()
    q=sum(torch.sigmoid(t-err) for t in (.5,1.,2.,4.))*.25
    if arm=="NATIVE":
        mask=edge & (d<torch.where(nuc[l,None],30.,15.))
        return (q*mask).sum((1,2)),mask.sum()
    rr=rna[l,None]&rna[None,r]
    pp=protein[l,None]&protein[None,r]
    rp=(rna[l,None]&protein[None,r])|(protein[l,None]&rna[None,r])
    m=torch.stack((rr&(d<30.),pp&(d<15.),rp&(d<15.))) & edge
    # Avoid an [S,3,256,256] intermediate.
    return torch.stack([(q*domain).sum(-1) for domain in m],1),m.sum(-1)


def smooth_lddt(arm,x,y,valid,rna,protein,dna,chunk=TILE):
    require(arm in ARMS and 0<chunk<=TILE and x.ndim==3 and x.shape[1:]==y.shape,"SL shape or arm")
    x=x.float()
    y=y.detach().float()
    n=len(y)
    flags=(valid.bool(),rna.bool(),protein.bool(),rna.bool()|dna.bool(),torch.arange(n,device=y.device))
    require(n>1 and not bool((flags[1]&flags[2]).any()),"empty or mixed SL domain")
    total=count=0
    for i in range(0,n,chunk):
        sums=counts=0
        for j in range(0,n,chunk):
            args=(x[:,i:i+chunk],x[:,j:j+chunk],y,flags,i,j,arm)
            if x.requires_grad and torch.is_grad_enabled():
                v,c=checkpoint(_tile,*args,use_reentrant=False,preserve_rng_state=False)
            else:
                v,c=_tile(*args)
            sums=sums+v
            counts=counts+c
        if arm=="NATIVE":
            total=total+sums
            count=count+counts
        else:
            total=total+(sums/counts.clamp_min(1)).sum(-1)
            count=count+(counts>0).sum(-1)
    require(bool((count>0).any()),"empty SL graph")
    if arm=="NATIVE":
        return 1.-(total/(count.float()+1.e-6)).mean()
    return 1.-((total/count.clamp_min(1)).sum(-1)/(count>0).sum()).mean()


def losses(arm,x,gt,sigma,mask,ifd,ce,onehop=False):
    with torch.autocast(device_type=x.device.type,enabled=False):
        valid=mask.bool()
        r,p,d,g=[ifd["is_"+t].bool() for t in ("rna","protein","dna","ligand")]
        fit,score=weights(arm,gt.float(),valid,r,p,d,g,onehop)
        mse=aligned_mse(x,gt,sigma,fit,score)
        sl=smooth_lddt(arm,x,gt,valid,r,p,d)
        total=4.*(mse+sl)+.03*ce.float()
        require(bool(torch.isfinite(total)),"nonfinite objective")
        return total,(mse,sl,ce)

