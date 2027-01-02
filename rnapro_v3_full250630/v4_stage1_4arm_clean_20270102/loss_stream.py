"""Signed V4 objectives. All geometric arithmetic is FP32 outside autocast."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from contracts import require, ARMS, BASE_ARMS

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
    if arm!="BALANCED":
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
    require(arm in BASE_ARMS and 0<chunk<=TILE and x.ndim==3 and x.shape[1:]==y.shape,"SL shape or arm")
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


def ce3_terms(counts,support):
    """Return shrunk domain additions and final mass including the native remainder."""
    n=counts.double()
    k=support.double()
    require(n.shape==k.shape==(4,) and bool(n.sum()>0),"CE3 empty")
    pi=n.new_tensor([.4,.35,.2,.05])*(n>0)
    pi=pi/pi.sum()
    p=n/n.sum()
    a=torch.minimum(pi*n/(n+256)*k/(k+8),torch.minimum(p.sqrt(),16*p))
    return a,a+(1-a.sum())*p


def distance_loss(arm,disto,logits,gt,mask,rep,ifd):
    """Use the same differentiable, diagonal-inclusive CE as the original head."""
    require(arm in ARMS,"arm")
    if arm!="FRONTIER_TOPO":
        native=disto(logits=logits,true_coordinate=gt,coordinate_mask=mask,rep_atom_mask=rep)
        return native,native,None
    from protenix.model.loss import softmax_cross_entropy
    with torch.no_grad():
        valid=mask[rep].bool()
        r=ifd["is_rna"][rep].bool() & valid
        p=ifd["is_protein"][rep].bool() & valid
        require(bool(valid.any()) and not bool((r&p).any()),"CE3 representatives")
        targets,pairs=disto.calculate_label(gt,mask,rep)
        rr=r[:,None]&r
        pp=p[:,None]&p
        rp=(r[:,None]&p)|(p[:,None]&r)
        domains=torch.stack([rr,rp,pp,pairs.bool()&~(rr|rp|pp)])
        counts=domains.sum((1,2))
        k=torch.stack([r.sum(),torch.minimum(r.sum(),p.sum()),p.sum(),(valid&~(r|p)).sum()])
        alpha,mass=ce3_terms(counts,k)
    errors=softmax_cross_entropy(logits=logits,labels=targets)
    ce1=(errors*pairs).sum()/(pairs.sum()+disto.eps)
    if int((counts>0).sum())==1:
        return ce1,ce1,mass
    mean=torch.stack([(errors*m).sum() for m in domains])/counts.clamp_min(1)
    ce3=(alpha.float()*mean).sum()+(1-alpha.sum()).float()*ce1
    return ce3,ce1,mass


def _extra_tile(xl,xr,y,flags,i,j,mode):
    left=slice(i,i+xl.size(1))
    right=slice(j,j+xr.size(1))
    valid,rna,protein,nuc,ids,chain,seq=flags
    d=distances(y[left],y[right])
    err=(distances(xl,xr)-d).abs()
    if mode=="coarse":
        err=err*.25
    q=sum(torch.sigmoid(t-err) for t in (.5,1.,2.,4.))*.25
    if mode!="SIGMA_MULTISCALE":
        cross=chain[left,None]!=chain[None,right]
        far=cross|((seq[left,None]-seq[None,right]).abs()>=12)
    if mode=="coarse":
        eligible=far&(d<60.)
        return (q*eligible).sum(-1),eligible.sum(-1)
    edge=valid[left,None]&valid[None,right]&(ids[left,None]!=ids[None,right])
    edge=edge & (d<torch.where(nuc[left,None],30.,15.))
    rr=edge&rna[left,None]&rna[None,right]
    if mode=="SIGMA_MULTISCALE":
        return (q*edge).sum((1,2)),edge.sum(),(q*rr).sum((1,2)),rr.sum()
    w=edge.to(q.dtype)+2*(rr&far).float()
    rp=(rna[left,None]&protein[None,right])|(protein[left,None]&rna[None,right])
    jmask=edge&rp&cross&(d<15.)
    return (q*w).sum((1,2)),w.sum(),(q*jmask).sum(-1),jmask.sum(-1)


def _reduce_extra(x,y,flags,mode,chunk):
    """Complete every row across all neighbour blocks before a centre reduction."""
    total=count=other=units=r_centres=p_centres=0
    for i in range(0,len(y),chunk):
        row=None
        for j in range(0,len(y),chunk):
            args=(x[:,i:i+chunk],x[:,j:j+chunk],y,flags,i,j,mode)
            if x.requires_grad and torch.is_grad_enabled():
                tile=checkpoint(_extra_tile,*args,use_reentrant=False,preserve_rng_state=False)
            else:
                tile=_extra_tile(*args)
            row=tile if row is None else tuple(a+b for a,b in zip(row,tile))
        if mode=="coarse":
            sums,nums=row
        else:
            primary,n,sums,nums=row
            total=total+primary
            count=count+n
        if mode=="SIGMA_MULTISCALE":
            other=other+sums
            units=units+nums
        else:
            used=nums>0
            other=other+(sums/nums.clamp_min(1)).sum(-1)
            units=units+used.sum()
            if mode=="FRONTIER_TOPO":
                r_centres=r_centres+(used & flags[1][i:i+chunk]).sum()
                p_centres=p_centres+(used & flags[2][i:i+chunk]).sum()
    return total,count,other,units,r_centres,p_centres


def advanced_sl(arm,x,y,sigma,valid,rna,protein,dna,physical,chunk=TILE):
    require(arm in ARMS[2:] and 0<chunk<=TILE and physical is not None,"advanced SL mode")
    chain,pos,c1=[physical[k] for k in ("asym_id","orig_res_id","c1_mask")]
    valid=valid.bool()
    r,p=rna.bool()&valid,protein.bool()&valid
    require(chain.dtype==pos.dtype==torch.long and c1.dtype==torch.bool and
            chain.shape==pos.shape==c1.shape==valid.shape==y.shape[:1] and
            not bool((c1&~r).any()|(r&p).any()),"physical mask")
    x,y=x.float(),y.detach().float()
    flags=(valid,r,p,r|dna.bool(),torch.arange(len(y),device=y.device),chain,pos)
    total,count,other,units,nr,np_=_reduce_extra(x,y,flags,arm,chunk)
    require(bool(count>0),"empty advanced graph")
    base=1.-(total/(count.float()+1.e-6)).mean()
    if arm=="FRONTIER_TOPO":
        m=4.*nr.float()*np_.float()/units.clamp_min(1)
        f=(m/(m+32.))*(1.-other/units.clamp_min(1))
        return base,f.mean(),dict(r=nr,p=np_,m=m)
    ids=c1.nonzero().flatten()
    require(len(ids)<=640,"C1 capacity")
    if len(ids)<2:
        centers=count.new_zeros(())
        qc=x.new_zeros(len(x))
    else:
        cflags=tuple(v[ids] for v in flags)
        _,_,qsum,centers,_,_=_reduce_extra(x[:,ids],y[ids],cflags,"coarse",chunk)
        qc=qsum/centers.clamp_min(1)
    s2=sigma.float().square()
    h=s2/(s2+144.)
    shift=units/(count.float()+1.e-6)*h*centers/(centers+32.)
    corrected=base+(shift*(other/units.clamp_min(1)-qc)).mean()
    return corrected,None,dict(C=centers,B=units,E=count,h=h.mean(),transfer=shift.mean())


def losses(arm,x,gt,sigma,mask,ifd,ce,onehop=False,physical=None,details=None):
    with torch.autocast(device_type=x.device.type,enabled=False):
        valid=mask.bool()
        r,p,d,g=[ifd["is_"+t].bool() for t in ("rna","protein","dna","ligand")]
        fit,score=weights(arm,gt.float(),valid,r,p,d,g,onehop)
        mse=aligned_mse(x,gt,sigma,fit,score)
        if arm in BASE_ARMS:
            sl=smooth_lddt(arm,x,gt,valid,r,p,d)
            total=4.*(mse+sl)+.03*ce.float()
        else:
            sl,f,metrics=advanced_sl(arm,x,gt,sigma,valid,r,p,d,physical)
            total=4.*(mse+sl)
            if f is not None:
                total=total+.5*f
            total=total+.03*ce.float()
            if details is not None:
                details.update(metrics)
                if f is not None:
                    details["interface"]=f
        require(bool(torch.isfinite(total)),"nonfinite objective")
        return total,(mse,sl,ce)

