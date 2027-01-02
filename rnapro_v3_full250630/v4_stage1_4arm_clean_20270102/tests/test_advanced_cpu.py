"""Independent dense oracles and strict original-site selection, CPU only."""
from pathlib import Path
import sys
import json
import os
import math

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch as t
from contracts import ARMS, DATA, ROOT, require, save, sources, setup
from loss_stream import (advanced_sl, aligned_mse, ce3_terms, distance_loss,
                         losses, smooth_lddt, weights)
from prefetch_v4 import physical_sites
from preflight import verify_357
from test_v4_cpu import dense, reject, negative


def physical():
    from crop_safe import load_bio,select
    view=json.loads((DATA/"crop_replay.jsonl").read_bytes().splitlines()[18709])
    source=sources()[view["pdb_id"]]
    bio=load_bio(source)
    tok,a=select(bio,view["indices"])
    c=a[tok.get_annotation("centre_atom_index")]
    ifd=dict(asym_id=t.tensor(c.asym_id_int.astype("i8")),residue_index=t.tensor(c.res_id.astype("i8")),
             atom_to_token_idx=t.repeat_interleave(t.arange(len(tok)),t.tensor([len(u.atom_indices) for u in tok])))
    site,rec=physical_sites(bio,view,a,ifd)
    ix=np.flatnonzero(a.is_rna.astype(bool)&a.is_resolved.astype(bool))
    expected=[i for i in ix if a.atom_name[i]=="C1'"]
    require(view["domain"]=="MIXED" and rec["c1"]==6 and expected==site["c1_mask"].nonzero().flatten().tolist(),
            "physical C1 MIXED")
    rec.update(slot_idx=18709,pae=int(a.centre_atom_mask[ix].sum()))
    require(rec["pae"]>rec["c1"],"PAE negative control")
    reject("compressed residue ids",lambda:physical_sites(bio,view,a,dict(ifd,residue_index=ifd["residue_index"]+1)))
    # One additional resolved atom of the same residue given a duplicate name must suppress the site.
    j=expected[0]
    dup=next(i for i in ix if i!=j and a.asym_id_int[i]==a.asym_id_int[j] and a.res_id[i]==a.res_id[j])
    orig=[k for i in view["indices"] for k in bio["token_array"][i].atom_indices]
    a.atom_name[dup]="C1'"
    bio["atom_array"].atom_name[orig[dup]]="C1'"
    changed,counts=physical_sites(bio,view,a,ifd)
    require(not changed["c1_mask"][j] and counts["c1"]==5 and counts["c1_ambiguous"]>=1,"duplicate C1")
    return rec


def reference(arm,x,y,sig,v,r,p,d,site):
    if arm in ARMS[:2]:
        return dense(arm,x,y,v,r,p,d),None,{}
    d0=t.linalg.vector_norm(y[:,None]-y[None,:],dim=-1)
    de=(t.linalg.vector_norm(x[:,:,None]-x[:,None,:],dim=-1)-d0).abs()
    def quality(scale):
        return t.stack([(threshold-de/scale).sigmoid() for threshold in (.5,1.,2.,4.)],0).mean(0)
    q=quality(1)
    same=site["asym_id"][:,None]==site["asym_id"][None,:]
    pos=site["orig_res_id"]
    long=~same|((pos[:,None]-pos).abs()>11)
    both=v[:,None]&v[None,:]&~t.eye(len(v),dtype=t.bool)
    e=both&(d0<t.where(r|d,30.,15.)[:,None])
    rr=e&r[:,None]&r[None,:]
    def centres(mask,val):
        byrow=[val[:,i,a].mean(-1) for i,a in enumerate(mask) if a.any()]
        return t.stack(byrow).mean(0) if byrow else t.zeros(len(x))
    if arm=="FRONTIER_TOPO":
        w=e.float()
        w[long&rr]=3
        topo=1.-(q*w).sum((-1,-2))/(w.sum()+1.e-6)
        j=both&~same&(d0<15.)&((r[:,None]&p[None,:])|(p[:,None]&r[None,:]))
        nr,nprot=[int((j.any(1)&a).sum()) for a in (r,p)]
        mass=4*nr*nprot/max(1,nr+nprot)
        f=(1.-centres(j,q))*mass/(mass+32)
        return topo.mean(),f.mean(),dict(m=mass)
    c=site["c1_mask"]
    co=both&long&c[:,None]&c[None,:]&(d0<60.)
    nc=int(co.any(1).sum())
    fraction=sig.square()/(sig.square()+144)*nc/(nc+32)
    # Direct replacement inside the RR numerator, without a ratio of means.
    revised=q[:,e].sum(-1)-fraction*q[:,rr].sum(-1)+fraction*rr.sum()*centres(co,quality(4))
    return 1.-(revised/(e.sum()+1.e-6)).mean(),None,dict(C=nc)


def fixture(n):
    ids=t.arange(n)
    r=ids<int(n*.51)
    p=(~r)&(ids<int(n*.9))
    d=ids==n-1
    g=~(r|p|d)
    v=ids%29!=7
    site=dict(asym_id=(ids//max(n//4,1)).long(),orig_res_id=ids*3+7,c1_mask=r&v&(ids%3==0))
    return v,r,p,d,g,site


def geometry():
    t.random.default_generator.manual_seed(361)
    results={}
    for arm in ARMS:
        losses_delta=[]
        grads=[]
        drift=[]
        finite=[]
        for n,width in [(43,11),(263,256)]:
            v,r,p,d,g,site=fixture(n)
            y=t.randn(n,3)*6
            x=(y+200.+.11*t.randn(3,n,3)).requires_grad_()
            sig=t.tensor([.5,3.5,22.])
            def obj(coords):
                data=dict(is_rna=r,is_protein=p,is_dna=d,is_ligand=g)
                return losses(arm,coords,y,sig,v,data,t.tensor(.63),physical=site)[0]
            fit,score=weights(arm,y,v,r,p,d,g)
            mse=aligned_mse(x,y,sig,fit,score)
            if arm in ARMS[:2]:
                sl=smooth_lddt(arm,x,y,v,r,p,d,width)
                f=None
            else:
                sl,f,details=advanced_sl(arm,x,y,sig,v,r,p,d,site,width)
            ref,fr,expected=reference(arm,x,y,sig,v,r,p,d,site)
            for k,value in expected.items():
                require(abs(float(details[k])-value)<3.e-5,"physical support")
            a=sl+(.125*f if f is not None else 0.)
            b=ref+(.125*fr if fr is not None else 0.)
            losses_delta.append(float((a-b).abs().detach()))
            ga,=t.autograd.grad(a,x)
            gb,=t.autograd.grad(b,x)
            grads.append(float((ga-gb).abs().max()))
            grad,=t.autograd.grad(obj(x),x)
            drift.append(max(float(grad.sum((0,1)).norm()),float(grad.sum(1).norm(dim=-1).max())))
            if n==43:
                z=(x.detach()-200.).requires_grad_()
                delta=t.randn_like(z)
                delta=delta/delta.norm()
                h=.004
                grad,=t.autograd.grad(obj(z),z)
                fd=(obj(z+h*delta)-obj(z-h*delta))/(2*h)
                finite.append(float((fd.detach()-(grad*delta).sum()).abs()))
                rot=t.tensor([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
                require(abs(float((obj(z@rot)-obj(z)).detach()))<2.e-5,"rotation")
        require(max(losses_delta)<4.e-7 and max(grads)<1.e-7 and max(drift)<1.e-6 and
                max(finite)<1.e-3,(arm,losses_delta,grads,drift,finite))
        results[arm]=dict(max_loss=max(losses_delta),max_grad=max(grads),max_translation=max(drift),
                          finite_diff=max(finite))
    return results

def edges():
    t.random.default_generator.manual_seed(359)
    ss=t.tensor([.5,12.,29.])
    ids=t.arange(12)
    r=ids<9
    p=~r
    v=ids!=8
    y=t.zeros((12,3))
    y[:,0]=t.tensor([0.,4.,9.,15.,29.999,30.,59.999,60.,25.,14.999,15.,24.])
    site=dict(asym_id=t.tensor([0]*7+[1,1]+[2]*3),orig_res_id=t.tensor([1,12,13,14,21,25,50,1,7,1,2,3]),
              c1_mask=r&v)
    x=(y+t.randn(3,len(y),3)*2).requires_grad_()
    for arm in ARMS[2:]:
        a,f,m=advanced_sl(arm,x,y,ss,v,r,p,p&False,site,4)
        b,g,u=reference(arm,x,y,ss,v,r,p,p&False,site)
        require(t.allclose(a,b,atol=3.e-7,rtol=0) and
                (f is None or t.allclose(f,g,atol=2.e-7,rtol=0)),"edge boundaries")
        for key,val in u.items():
            require(abs(float(m[key])-val)<2.e-6,"edge support")
    base=smooth_lddt("NATIVE",x,y,v,r,p,p&False,4)
    for e in (11,12):
        for radius in (59.999,60.):
            y1=y.clone()
            y1[2,0]=radius
            s=dict(site,c1_mask=(ids==0)|(ids==2),orig_res_id=ids.clone())
            s["orig_res_id"][2]=e
            a,_,m=advanced_sl(ARMS[3],x,y1,ss,v,r,p,p&False,s,4)
            require(int(m["C"])==(2 if e>=12 and radius<60 else 0),"11/12 and <60")
            if not m["C"]:
                require(t.equal(a,smooth_lddt("NATIVE",x,y1,v,r,p,p&False,4)),"empty coarse fallback")
    b,_,m=advanced_sl(ARMS[3],x,y,ss,v,r,p,p&False,dict(site,c1_mask=ids<0),4)
    require(t.equal(base,b) and m["transfer"]==0,"no C1")
    reject("non-RNA C1",lambda:advanced_sl(ARMS[3],x,y,ss,v,r,p,p&False,dict(site,c1_mask=p)))
    # One RNA centre, 127 protein endpoints. The 128th endpoint is exactly 15 A away.
    ids=t.arange(129)
    y=t.zeros(129,3)
    y[1:,0]=1.
    y[-1,0]=15.
    x=(y+t.randn(3,129,3)).requires_grad_()
    s=dict(asym_id=(ids>0).long(),orig_res_id=ids,c1_mask=ids==0)
    _,f,m=advanced_sl(ARMS[2],x,y,ss,ids>=0,ids==0,ids>0,ids<0,s,64)
    require(m["r"]==1 and m["p"]==127 and m["m"]==4*127/128,"harmonic interface")
    require(0<float(f.detach())<.12,"star weight")
    _,empty,stat=advanced_sl(ARMS[2],x,y,ss,ids>=0,ids>=0,ids<0,ids<0,s,64)
    require(stat["m"]==0 and empty==0,"J empty")
    return dict(star_m=float(m["m"]),star_F=float(f.detach()))


def ce_test():
    from protenix.model.loss import DistogramLoss
    n=t.tensor([16**2,2*16*624,624**2,0])
    a,b=ce3_terms(n,t.tensor([16,16,624,0]))
    factor=b[:3]/(n[:3].double()/n.sum())
    require(abs(float(b.sum())-1.)<1.e-12 and 16.5<float(factor.max())<16.6
            and .248<float(b[1])<.249 and b[-1]==0,"CE shrink")
    ce=DistogramLoss()
    t.random.default_generator.manual_seed(421)
    v,r,p,_,_,_=fixture(25)
    y=t.randn(25,3)*8
    rep=t.ones_like(v)
    logits=t.randn(25,25,64,requires_grad=True)
    val,native,mass=distance_loss(ARMS[2],ce,logits,y,v.float(),rep,dict(is_rna=r,is_protein=p))
    require(t.equal(native,ce(logits,y,v.float(),rep)),"changed native CE")
    target,pairs=ce.calculate_label(y,v.float(),rep)
    error=-(logits.log_softmax(-1)*target).sum(-1)
    means=[]
    pi=[.4,.35,.2,.05]
    selected=[]
    n_r,n_p,n_o=[int(z.sum()) for z in [r&v,p&v,(~(p|r))&v]]
    support=[n_r,min(n_r,n_p),n_p,n_o]
    for ix in range(4):
        values=[]
        for i in range(len(y)):
            for j in range(len(y)):
                if not (v[i] and v[j]):
                    continue
                d=(0 if r[i] and r[j] else 2 if p[i] and p[j] else
                   1 if (p[i] and r[j]) or (r[i] and p[j]) else 3)
                if d==ix:
                    values.append(error[i,j])
        cnt=len(values)
        k=support[ix]
        prior=cnt/float(pairs.sum())
        selected.append(min(pi[ix]*cnt/(cnt+256)*k/(k+8),math.sqrt(prior),16*prior))
        means.append(t.stack(values).mean())
    ref=sum(q*w for q,w in zip(means,selected))+(1-sum(selected))*native
    ga,=t.autograd.grad(val,logits,retain_graph=True)
    gb,=t.autograd.grad(ref,logits)
    require(t.allclose(val,ref,atol=1.e-6,rtol=0) and (ga-gb).abs().max()<1.e-8,"CE dense")
    one,orig,_=distance_loss(ARMS[2],ce,logits,y,v.float(),rep,dict(is_rna=rep,is_protein=~rep))
    require(t.equal(one,orig),"single CE domain")
    return dict(pair_max=float(factor.max()),rp=float(b[1]),grad_delta=float((ga-gb).abs().max()))


def run():
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU only")
    t.set_num_threads(1)
    setup()
    report=dict(verified_base=len(verify_357()))
    for fn in (physical,geometry,edges,ce_test):
        report[fn.__name__]=fn()
        print(fn.__name__,report[fn.__name__],flush=True)
    report["rejected"]=negative
    save(ROOT/"reports"/f"advanced_{sys.flags.optimize}.json",report)
    print("PASS advanced")


if __name__=="__main__":
    run()
