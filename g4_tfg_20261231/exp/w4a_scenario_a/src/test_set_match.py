"""Independent exhaustive FP32 CPU tests. All inputs are synthetic."""
from itertools import combinations,permutations
import os
import json
import numpy as np
import torch
from set_match import Solver


def check(cost,loss,stats):
    flat=cost.ravel()
    vals=np.partition(flat,1)[:2]
    diff=abs(float(vals[0])-float(loss.detach()))
    assert diff==0. and stats["loss"]==float(vals[0]), (diff,stats)
    assert stats["ties"]==int(np.sum(flat==vals[0]))
    assert stats["gap"]==float(vals[1]-vals[0])
    assert stats["candidates"]==len(flat)
    json.dumps(stats,allow_nan=False)
    return diff


def coord_oracle(n):
    # Enumerate K0 and K1 by the four residues each is missing, not by shared Gs.
    if n==8:
        return np.arange(16).reshape(2,1,8)
    missing=np.array(list(combinations(range(12),4)))
    present=np.ones((len(missing),12),bool)
    present[np.arange(len(missing))[:,None],missing]=False
    mask=~present
    a,b=np.where(~(mask[:,None,:] & mask[None,:,:]).any(-1))
    sites=np.where(present)[1].reshape(-1,8)
    assert len(a)==34650
    return np.stack([sites[a],12+sites[b]],axis=1)


def hog_oracle(n):
    # Independent direct enumeration of directed cycles from unused residues.
    ids=set(range(n))
    first=[]
    for p in permutations(range(1,n),3):
        first.append((0,)+p)
    # Enumerate all valid unordered partitions in the reference, then materialize
    # ring directions by cross products of their independent six costs.
    partitions=[]
    for p in first:
        if p!=tuple(sorted(p)):
            continue
        rest=sorted(ids-set(p))
        if n==8:
            partitions.append((p,tuple(rest)))
            continue
        for triple in combinations(rest[1:],3):
            r=(rest[0],)+triple
            partitions.append((p,r,tuple(sorted(set(rest)-set(r)))))
    return np.array([[[ (s[0],)+v for v in permutations(s[1:]) ] for s in part] for part in partitions])


def well(x,l,h):
    return np.square(x-np.clip(x,np.float32(l),np.float32(h)))*np.float32(.5)


def four(x):
    a,b,c,d=np.moveaxis(x,-1,0)
    return (a+b)+(c+d)


def checks(n):
    solver=Solver(n,"cpu")
    contacts=coord_oracle(n)
    covers=hog_oracle(n)
    print("n",n,"coord candidates",len(contacts),"rings",solver.rings.shape[0]*6,
          "partitions",len(covers),"oriented covers",len(covers)*6**(n//4))
    dc,dh=0.,0.
    for i in range(8):
        d=(torch.rand(2,n)*9 if i else torch.full((2,n),2.)).requires_grad_()
        kk=torch.tensor(5.5 if i%2 else 3.4,requires_grad=True)
        C=(torch.rand(n,n)*6 if i else torch.ones(n,n))
        C.fill_diagonal_(float("inf"))
        C.requires_grad_()
        loss,st=solver.coord(d,kk)
        v=well(d.detach().numpy().ravel()[contacts],2.5,3.2)
        sums=four(v[...,:4])+four(v[...,4:])
        exact=sums[:,0]/8 if n==8 else ((sums[:,0]+sums[:,1])+well(kk.detach().numpy(),3.,4.))/17
        dc=max(dc,check(exact,loss,st))
        if n==12:
            flat=sorted(j for g in st["groups"] for j in g)
            assert flat==list(range(12)) and all(len(g)==4 for g in st["groups"])
            s,a,b=map(set,st["groups"])
            assert st["indices"]==[sorted(s|a),sorted(s|b)]
        else:
            assert not st["groups"] and st["indices"]==[list(range(8))]
        mask=torch.zeros_like(d)
        for j,ids in enumerate(st["indices"]):
            mask[st["ion"] if n==8 else j,ids]=1.
        loss.backward()
        pred=(d.detach()-d.detach().clamp(2.5,3.2))*mask/(8 if n==8 else 17)
        torch.testing.assert_close(d.grad,pred,rtol=1.e-6,atol=1.e-8)
        if n==12:
            torch.testing.assert_close(kk.grad,(kk.detach()-kk.detach().clamp(3.,4.))/17)
        else:
            assert kk.grad is None

        f,h=solver.hog(C)
        e=four(C.detach().numpy()[covers,np.roll(covers,-1,axis=-1)])
        exact=e[:,0,:,None]+e[:,1,None,:]
        if n==12:
            exact=exact[...,None]+e[:,2,None,None,:]
        dh=max(dh,check(exact/n,f,h))
        assert h["best_idx"]==int(exact.argmin())
        assert sorted(x for ring in h["rings"] for x in ring)==list(range(n))
        assert all(r[0]==min(r) for r in h["rings"])
        f.backward()
        expected=torch.zeros_like(C)
        for r in h["rings"]:
            for a,b in zip(r,r[1:]+r[:1]):
                expected[a,b]=1./n
        assert torch.equal(C.grad,expected)
        if not i:
            assert st["best_idx"]==h["best_idx"]==0
            print("exact ties",st["ties"],h["ties"],"groups",st["groups"],"rings",h["rings"])
    print("8 fixtures max_diff coord",dc,"hog",dh,"selected gradient PASS")


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.manual_seed(44)
    checks(8)
    checks(12)
    print("PASS FP32 CPU synthetic",torch.__version__)
