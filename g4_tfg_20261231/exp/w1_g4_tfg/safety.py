"""RNA single-chain topology. No labels or structures are read."""
import torch
import numpy as np
import v3_tfg_core as core

def topology(kw,atoms,sequence):
    device=kw['s_inputs'].device
    token=kw['input_feature_dict']['atom_to_token_idx'].long()
    ids=token.cpu().tolist()
    names=list(atoms.atom_name)
    assert len(ids)==len(names) and len(set(atoms.chain_id))==1
    assert all(sequence[i]==base for i,base in zip(ids,atoms.res_name))
    idx={(i,n):j for j,(i,n) in enumerate(zip(ids,names))}
    assert len(idx)==len(ids)
    L=len(sequence)
    def slots(arr):return torch.tensor(arr,device=device,dtype=torch.long)
    links=slots([(idx[i,"O3'"],idx[i+1,'P']) for i in range(L-1)]).reshape(-1,2)
    assert len(links.unique())==links.numel()
    centers=slots([idx[i,"C1'"] for i in range(L)])
    t=core.AtomTopology(token,slots([0]*L),links,centers,names,torch.ones_like(token,dtype=torch.bool))
    t.chiral=slots([[idx[i,n] for n in ("C1'","O4'","C2'",'N9' if b in 'AG' else 'N1')] for i,b in enumerate(sequence)])
    return t

def sign(x,a):
    q=x[:,a.chiral]
    v=q[:,:,1:]-q[:,:,:1]
    return (torch.linalg.cross(v[:,:,0],v[:,:,1])*v[:,:,2]).sum(-1)

def shake(x,a):
    # All single-chain O3'-P links are disjoint. Move the two endpoints equally.
    i,j=a.links.T
    diff=x[:,j]-x[:,i]
    d=diff.norm(dim=-1,keepdim=True)
    if bool((d<=1.e-7).any()):raise ArithmeticError("coincident link endpoints")
    target=torch.where(d<1.50,1.52,torch.where(d>1.72,1.69,d))
    adj=.5*(target-d)*diff/d
    out=x.clone()
    out[:,i]-=adj
    out[:,j]+=adj
    assert torch.isfinite(out).all()
    return out

def safety(x,a):
    assert x.shape[0]==1 and torch.isfinite(x).all()
    i,j=a.links.T
    d=(x[:,i]-x[:,j]).norm(dim=-1)
    idx=torch.arange(x.shape[1],device=x.device)
    ok=(idx[:,None]<idx)&(a.token[:,None]!=a.token)
    ok[i,j]=False
    ok[j,i]=False
    r=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')[0][ok]
    metrics=dict(clash_lt15=int((r<1.5).sum()),clash_lt20=int((r<2).sum()),o3p_gt2=int((d>2).sum()),
                 o3p_lt13=int((d<1.3).sum()),o3p_missing=len(a.c1)-1-len(i),
                 c1_chirality_nonpos=int((sign(x,a)<=0).sum()))
    return dict(metrics,safety_ok=not any(metrics.values()),o3p_out_152_170=int(((d<1.52)|(d>1.70)).sum()))

def polish(x,a):
    candidate,log=core.hpolish_step(x,a,h_aware=True)
    before=sign(x,a)>0
    bad=(before & (sign(candidate,a)<=0)).any(-1)
    # Guard local C1' contact preservation as well as the upstream long-range test.
    c=a.c1
    d0=torch.cdist(x[:,c],x[:,c],compute_mode='donot_use_mm_for_euclid_dist')
    d1=torch.cdist(candidate[:,c],candidate[:,c],compute_mode='donot_use_mm_for_euclid_dist')
    local=((d0-d1).abs()*(d0<12.)).amax((1,2))
    # Two atoms and two inner iterations, 0.025 Å cap each.
    bad=bad | (local>.1001)
    log.update(rejected=bad.tolist(),max_local_delta=local.tolist())
    return torch.where(bad[:,None,None],x,candidate),log
