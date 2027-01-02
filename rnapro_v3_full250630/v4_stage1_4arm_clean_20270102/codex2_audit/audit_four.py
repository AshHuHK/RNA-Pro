"""Independent full-matrix tests of signed four-arm design, including rare-domain failures."""
import math
import torch
from audit_common import need, key, reject
from audit_baseline import FOUR
from audit_math import View, dense, masks

def example(name,n):
    k=torch.arange(n)
    rng=torch.Generator().manual_seed(31337+n)
    rand=lambda *s:torch.randn(*s,generator=rng)
    r=k<n//3
    p=(k>=n//3)&(k<n-2)
    y=rand(n,3)*8.
    valid=k%13!=10
    a=torch.where(r,1+(k%2),4).long()
    res=k*3+5
    if name=="star":
        y*=.125
        r=k==0
        p=~r
        valid[:]=True
    elif name=="pair":
        r=k==0
        p=~r
        y[p,0]+=150.
        y[1]=y[0]+torch.tensor([8.,0.,0.])
    elif name=="empty":
        y[p,0]+=90.
    elif name=="protein":
        r[:]=False
        p[:]=True
    elif name=="rna":
        r[:]=True
        p[:]=False
    elif name=="edge":
        y=torch.zeros_like(y)
        y[:,0]=torch.tensor([0.,11.,12.,15.,29.999,30.,59.999,60.,60.001,14.999,15.,15.001,12.])
        a[:]=3
        a[9:12]=10
        res=torch.tensor([2,13,14,4,17,18,19,20,21,18,19,20,2])
        a[12]=4
        r=(k<=8)|(k==12)
        p=~r
        valid[:]=True
    elif name=="sparse":
        a[:]=0
        res=k
    if name in ('star','pair'):
        a[p]=4
    dna=~(r|p)&(k%2==0)
    lig=~(r|p|dna)
    sig=torch.tensor([.5,1.,2.,6.,12.,14.,16.,64.])
    x=y[None]+rand(8,n,3)*.51
    if name=="shift":
        sig[:]=.5
        x=x[:,:,[1,2,0]]+200.
    if name in ("mixed","rna"):
        x[4:,k<n//5,1]+=9.
    s=View(x.requires_grad_(),y,sig,valid,r,p,dna,lig)
    c1=valid&r
    if name=="mixed":
        c1=c1&(k%4!=1)
    if name=="sparse":
        c1=c1&(k<2)
    return s,dict(c1_mask=c1.clone(),asym_id=a,orig_res_id=res)


def avg(q,region):
    # Canonical row-then-center mean. Empty graphs return exact zero.
    idx=region.any(1)
    if not idx.any():
        return q.new_zeros(q.size(0))
    return ((q*region).sum(-1)[:,idx]/region.sum(-1)[idx]).mean(-1)


def oracle(z,ph):
    d,_,e,_=masks(z)
    a,b,c=(ph[k] for k in ("asym_id","orig_res_id","c1_mask"))
    need((~c|(z.valid&z.r)).all(),"invalid C1 mask")
    far=(a[:,None]!=a[None,:])|((b[:,None]-b[None,:]).abs()>=12)
    valid=z.valid[:,None]&z.valid[None,:]
    rr=z.r[:,None]&z.r[None,:]
    cross=z.r[:,None]&z.p[None,:]
    interface=(cross|cross.T)&valid&(d<15.)&(a[:,None]!=a[None,:])
    pred=z.x.double()
    err=(torch.cdist(pred,pred,compute_mode="donot_use_mm_for_euclid_dist")-d).abs()
    def q(div):
        return sum(torch.sigmoid(t-err/div) for t in (.5,1.,2.,4.))/4
    sim=q(1.)
    weighted=e.double()+2.*(e&rr&far)
    t=1.-((sim*weighted).sum((1,2))/(weighted.sum()+1.e-6)).mean()
    j=interface.any(1)
    nr=int((j&z.r).sum())
    np=int((j&z.p).sum())
    m=4*nr*np/max(nr+np,1)
    f=m/(m+32.)*(1.-avg(sim,interface).mean())
    coarse=c[:,None]&c[None,:]&far&(d<60.)
    count=int(coarse.any(1).sum())
    # Directly replace the RR sum. Nothing else is rescaled.
    rr_e=rr&e
    lam=z.sigma.double().square()/(144.+z.sigma.double().square())*(count/(count+32.))
    keep=(sim*(e&~rr)).sum((1,2))
    fine=(sim*rr_e).sum((1,2))
    alt=avg(q(4.),coarse)*int(rr_e.sum())
    s4=1.-((keep+(1.-lam)*fine+lam*alt)/(int(e.sum())+1.e-6)).mean()
    prior=dense(z,"NATIVE")
    return dict(mse=prior[0],native=prior[1],t=t,f=f,s4=s4,m=m,nr=nr,np=np,
                count=count,rr=int(rr_e.sum()),far=int((far&rr_e).sum()),coarse=int(coarse.sum()))


def make_ce(R,P,O):
    n=R+P+O
    r=torch.arange(n)<R
    p=~r&(torch.arange(n)<R+P)
    return r,p


def ce_oracle(r,p,valid):
    """Compute per-domain corrections from scalar counts in double precision."""
    rr=r[:,None]&r[None,:]
    cross=(r[:,None]&p[None,:])|(p[:,None]&r[None,:])
    pp=p[:,None]&p[None,:]
    mask=valid[:,None]&valid[None,:]
    groups=[g&mask for g in (rr,cross,pp,~(rr|pp|cross))]
    n=[int(g.sum()) for g in groups]
    R=int((r&valid).sum())
    P=int((p&valid).sum())
    support=R,min(R,P),P,int(valid.sum())-R-P
    base=(.4,.35,.2,.05)
    div=sum(m for m,x in zip(base,n) if x)
    need(div>0 and sum(n)==int(valid.sum())**2,"domain coverage")
    share=[b/sum(n) for b in n]
    alpha=[min(pi/div*b/(b+256)*k/(k+8),math.sqrt(p0),16*p0) if b else 0.
           for b,k,p0,pi in zip(n,support,share,base)]
    out=torch.zeros_like(mask,dtype=torch.float64)
    for i,g in enumerate(groups):
        if n[i]:
            out[g]=1.-sum(alpha)+alpha[i]/share[i]
    need(out.max()<=17 and abs(out.sum()-sum(n))<1.e-7 and
         out.square().sum()<=5*sum(n),"domain cap")
    return out


def reference():
    ext={}
    for name,n in TESTS:
        z,ph=example(name,n)
        ref=oracle(z,ph)
        if name=="edge":
            a,b,c=(ph[k] for k in ("asym_id","orig_res_id","c1_mask"))
            hits=0
            for i in range(n):
                for j in range(n):
                    hits+=int(c[i] and c[j] and abs(z.y[i,0]-z.y[j,0])<60. and
                              (a[i]!=a[j] or abs(b[i]-b[j])>=12))
            need(ref["coarse"]==hits,"coarse boundary")
        if name=="star":
            need(math.isclose(ref["m"],4*(n-1)/n) and ref["nr"]==1,"star shrinkage")
        if name=="pair":
            need(ref["m"]==2.,"two endpoint prior")
        if name in ("empty","protein","rna"):
            need(ref["f"]==0.,"empty interface")
        if name in ("sparse","star","pair","protein"):
            need(torch.allclose(ref["s4"],ref["native"],rtol=0.,atol=1.e-12),"empty coarse fallback")
        ext[name]=[ref[k] for k in ("nr","np","m","count","rr","far","coarse")]
    mx=ce_oracle(*make_ce(16,624,0),torch.ones(640,dtype=torch.bool)).max().item()
    need(abs(mx-16.56148112386459)<1.e-10,"small R cap")
    return dict(examples=ext,small_pair=mx)

TESTS=(("edge",13),("star",193),("pair",45),("sparse",37),("empty",47),("protein",21),
       ("rna",91),("mixed",41),("partial",259),("shift",77))

def close(a,b,msg,atol=2.e-6,rtol=2.e-5):
    need(torch.isfinite(a).all() and torch.isfinite(b).all() and
         torch.allclose(a.double(),b.double(),atol=atol,rtol=rtol),
         f"{msg} error {float((a.detach().double()-b.detach().double()).abs().max())}")
    return float((a.detach().double()-b.detach().double()).abs().max())


def check_ce(mod):
    from protenix.model.loss import DistogramLoss
    import torch.nn.functional as F
    ce=DistogramLoss()
    rec=[]
    for k,(R,P,O) in enumerate(((16,624,0),(19,23,5),(1,9,0),(0,9,0),(4,0,3),(12,0,0),(0,0,1))):
        n=R+P+O
        r,p=make_ce(R,P,O)
        valid=torch.ones(n,dtype=torch.bool)
        if k==1:
            valid[::11]=False
        # Place all targets strictly between bin boundaries. Distractors are not representatives.
        idx=torch.arange(2*n)
        rep=idx%2==0
        keep=torch.ones(2*n,dtype=torch.bool)
        keep[rep]=valid
        y=torch.zeros(2*n,3)
        y[:,0]=idx/2
        features=dict(is_rna=r.repeat_interleave(2),is_protein=p.repeat_interleave(2))
        labels=torch.bucketize((idx[rep,None]-idx[rep][None]).abs().float()/2,torch.linspace(2.3125,21.6875,63))
        logits=torch.randn(n,n,64,generator=torch.Generator().manual_seed(419+k),requires_grad=True)
        weights=ce_oracle(r,p,valid)
        loss,base,mass=mod.distance_loss(FOUR[2],ce,logits,y,keep.float(),rep,features)
        native=ce(logits,y,keep.float(),rep)
        need(torch.equal(base,native),"native CE drift")
        err=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction="none").reshape(n,n)
        expect=(weights*err.double()).sum()/(int(valid.sum())**2+1.e-6)
        a=close(loss,expect,"CE value")
        g=torch.autograd.grad(loss,logits)[0]
        g0=torch.autograd.grad(expect,logits)[0]
        b=close(g,g0,"CE derivative",atol=1.e-7)
        need(g[~valid].count_nonzero()==0 and g[:,~valid].count_nonzero()==0,"invalid CE gradient")
        if k==0:
            one=torch.tensor([R**2,2*R*P,P**2,0])
            _,m=mod.ce3_terms(one,torch.tensor([R,min(R,P),P,0]))
            need(abs(float(m[0])*640**2/16**2-16.56148112386459)<1.e-8,"CE cap not implemented")
        need(abs(float(mass.sum())-1.)<1.e-7 and (mass>=0).all(),"mass normalization")
        rec.append([R,P,O,a,b])
    reject(lambda:mod.distance_loss(FOUR[2],ce,logits,y,keep.float()*0,rep,features),"empty CE")
    return rec


def check(mod,name,n):
    import ref357
    z,ph=example(name,n)
    info=oracle(z,ph)
    f=dict(is_rna=z.r,is_protein=z.p,is_dna=z.dna,is_ligand=z.lig)
    ce=torch.tensor(2.75,requires_grad=True)
    args=(z.x,z.y,z.sigma,z.valid,f,ce,name=="protein")
    out={}
    for arm in FOUR[:2]:
        old,base=ref357.losses(arm,*args)
        got,new=mod.losses(arm,*args)
        need(torch.equal(got,old) and all(torch.equal(a,b) for a,b in zip(new,base)),"§357 value "+arm)
        need(torch.equal(torch.autograd.grad(got,z.x)[0],torch.autograd.grad(old,z.x)[0]),"§357 derivative")
    for arm in FOUR[2:]:
        is3=arm==FOUR[2]
        label=name+arm
        extra={}
        got,(m,s,_)=mod.losses(arm,*args,physical=ph,details=extra)
        sl=info["t" if is3 else "s4"]
        want=4.*(info["mse"]+sl)+.03*ce.double()
        if is3:
            want=want+.5*info["f"]
            need(int(extra["r"])==info["nr"] and int(extra["p"])==info["np"] and
                 abs(extra["m"].item()-info["m"])<1.e-5 and abs(float(extra["interface"].detach()-info["f"].detach()))<1.e-6,
                 "interface support "+label)
        else:
            need(int(extra["C"])==info["count"] and int(extra["B"])==info["rr"],"coarse counts "+label)
            h=(z.sigma.double().square()/(z.sigma.double().square()+144.)).mean()
            close(extra["h"],h,"noise gate")
        close(s,sl,"SL "+label)
        close(m,info["mse"],"A1 MSE "+label)
        ve=close(got,want,"objective "+label,atol=6.e-6)
        g,dc=torch.autograd.grad(got,(z.x,ce),retain_graph=True)
        g0=torch.autograd.grad(want,z.x,retain_graph=True)[0]
        ge=close(g,g0,"gradient "+label,atol=2.e-6,rtol=2.e-4)
        need(abs(float(dc)-.03)<1.e-8 and g[:,~z.valid].count_nonzero()==0,"loss path")
        def partial(x,block):
            val,xtra,_=mod.advanced_sl(arm,x,z.y,z.sigma,z.valid,z.r,z.p,z.dna,ph,chunk=block)
            return val+.125*xtra if is3 else val
        small=partial(z.x,17)
        big=s+.125*extra["interface"] if is3 else s
        close(small,big,"row accumulation "+label)
        pg=torch.autograd.grad(small,z.x)[0]
        pe=close(pg,torch.autograd.grad(big,z.x)[0],"partition gradient "+label,atol=2.e-7)
        force=max(float(g.sum(1).norm(dim=-1).max()),float(g.sum((0,1)).norm()))
        if name=="shift":
            need(force<1.e-6,"translation gradient "+label)
        rec=dict(value=ve,grad=ge,block=pe,force=force)
        if name in ("mixed","rna"):
            direct=pg/pg.norm()
            with torch.no_grad():
                slope=(partial(z.x+.004*direct,17)-partial(z.x-.004*direct,17))/.008
                fd=abs(float(slope-(pg*direct).sum()))
                need(fd<5.e-5,"advanced FD "+label)
                rec["fd"]=fd
                close(partial(z.x[:,:,[1,2,0]]+5.,17),small,"rigid invariance")
        out[arm]=rec
    return out


def exercise():
    import loss_stream as mod
    from contracts import ARMS
    need(tuple(ARMS)==FOUR,"four-arm roster")
    gold=reference()
    cases={name:check(mod,name,n) for name,n in TESTS}
    z,ph=example("mixed",41)
    for arm in FOUR[2:]:
        for bad in (None,dict(ph,orig_res_id=ph["orig_res_id"].float()),
                    dict(ph,c1_mask=~ph["c1_mask"])):
            reject(lambda:mod.advanced_sl(arm,z.x,z.y,z.sigma,z.valid,z.r,z.p,z.dna,bad),"bad geometry")
    return dict(oracle=gold,cases=cases,ce=check_ce(mod),old_arm_bitwise=2*len(cases),negatives=7)

