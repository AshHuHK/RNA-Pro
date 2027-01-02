"""CPU oracles, negative controls and end-to-end tape checks. Also run real_cpu.py and gloo_cpu.py."""
from collections import Counter
from datetime import date
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from contracts import BASE_ARMS as ARMS, DATA, ROOT, canon, require, save, sha
from host import MSA_FIELDS, sample_query
from loss_stream import aligned_mse, interface_mask, smooth_lddt, weights
from prefetch_v4 import check_template,enforce_query
from preflight import scan, verify_views, check_view, compare, verified
from state import decay, lr, streak_at
from train_ddp import Noise, sequence

negative=[]


def reject(name,fn):
    try:
        fn()
    except ValueError:
        negative.append(name)
        return
    raise ValueError("accepted "+name)


def geometry():
    torch.random.default_generator.manual_seed(413)
    out={}
    rotation=torch.tensor([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    require(torch.linalg.det(rotation)==1,"test fixture")
    for arm in ARMS:
        worst=rigid=0.
        for case in range(9):
            n=47
            y=torch.randn(n,3)*5
            if case==5:
                y[20:]+=50.
            if case==6:
                y[20:]+=torch.tensor([18.,0.,0.])
            i=torch.arange(n)
            valid=i%9!=4
            r=i<([47,0,10,1,45,20,20,18,0][case])
            p=~r
            d=g=torch.zeros_like(r)
            if case in (2,7):
                d,g=i>=37,(i>=25)&(i<37)
                p=p&~d&~g
            fit,score=weights(arm,y,valid,r,p,d,g,case==8)
            if arm=="BALANCED":
                close=((y[:,None]-y[None,:]).norm(dim=-1)<8.) & (r&valid)[:,None] & (p&valid)[None,:]
                I=close.any(1)|close.any(0)
                u=(r&valid)/max(1,int((r&valid).sum()))+(p&valid)/max(1,int((p&valid).sum()))+I/(I.sum()+32.)
                target=u/u.sum()
                require(torch.allclose(score*3,target) and torch.allclose(fit,valid.sum()*target),"D mass")
            else:
                ref=valid.float()*(1+5*r.float()+5*d.float()+10*g.float())
                require(torch.equal(fit,ref) and torch.allclose(score*3*(valid.sum()+1.e-6),ref),"A mass")
            for amp in (0.,.2):
                x=(y@rotation+200.+amp*torch.randn(8,n,3)).requires_grad_()
                sig=torch.full((8,),.5)
                value=aligned_mse(x,y,sig,fit,score)
                grad,=torch.autograd.grad(4.*value,x)
                residual=max(float(grad.sum(1).norm(dim=-1).max()),float(grad.sum((0,1)).norm()))
                worst=max(worst,residual)
                if amp==0:
                    require(value<2.e-8,"rotation fit")
                    rigid=max(rigid,residual)
                elif case==0:
                    out[arm+"_rna_grad"]=float(grad.norm())
                if amp and case==2:
                    d0=torch.randn_like(x)
                    d0=d0/d0.norm()
                    xx=x.detach()-200.
                    delta=.02
                    g0,=torch.autograd.grad(aligned_mse(xx.requires_grad_(),y,sig,fit,score),xx)
                    fd=(aligned_mse(xx+delta*d0,y,sig,fit,score)-
                        aligned_mse(xx-delta*d0,y,sig,fit,score))/(2.*delta)
                    diff=float((fd.detach()-(g0*d0).sum()).abs())
                    require(diff<5.e-4,"finite difference")
                    out[arm+"_finite_diff"]=diff
                    wrong=score.clone()
                    wrong[0]*=2
                    reject(arm+" wrong fit",lambda:aligned_mse(x,y,sig,fit,wrong))
                    reject(arm+" sigma",lambda:aligned_mse(x,y,sig*0,fit,score))
                    reject(arm+" nan",lambda:aligned_mse(x,y*float("nan"),sig,fit,score))
                    mirror=y.clone()
                    mirror[:,0]*=-1
                    require(aligned_mse(mirror[None],y,sig[:1],fit,score)>1.e-4,"reflection accepted")
        require(worst<1.e-6,"translation drift "+str(worst))
        out[arm+"_max_grad_sum"]=worst
        out[arm+"_rigid_grad_sum"]=rigid
        torch.random.default_generator.manual_seed(413)
    require(abs(out["NATIVE_rna_grad"]/out["BALANCED_rna_grad"]-6)<1.e-4,"pure RNA factor")
    empty=torch.zeros(3,dtype=torch.bool)
    reject("zero mass",lambda:weights("BALANCED",y[:3],~empty,empty,empty,~empty,empty))
    return out


def dense(arm,x,y,v,r,p,d):
    # Independent dense masks. No streaming or production pair helpers.
    yy=torch.linalg.vector_norm(y[:,None]-y[None,:],dim=-1)
    xx=torch.linalg.vector_norm(x[:,:,None]-x[:,None,:],dim=-1)
    q=torch.sigmoid(x.new_tensor([.5,1.,2.,4.])-(xx-yy).abs()[...,None]).mean(-1)
    m=v[:,None]&v[None,:]&~torch.eye(len(v),dtype=torch.bool)
    if arm=="NATIVE":
        keep=m&(yy<torch.where(r|d,30.,15.)[:,None])
        return 1.-(q[:,keep].sum(-1)/(keep.sum()+1.e-6)).mean()
    vals=[]
    for a in ((r[:,None]&r[None,:]&(yy<30.)),
              (p[:,None]&p[None,:]&(yy<15.)),
              (((r[:,None]&p[None,:])|(p[:,None]&r[None,:]))&(yy<15.))):
        rows=[q[:,i,row].mean(-1) for i,row in enumerate(a&m) if row.any()]
        if rows:
            vals.append(torch.stack(rows).mean(0))
    return 1.-torch.stack(vals).mean()


def lddt():
    torch.random.default_generator.manual_seed(357)
    losses=[]
    grads=[]
    for n,ofr,ofp,chunk in ((273,132,253,256),(19,8,14,6),(30,30,30,11),(41,0,41,16),(11,3,9,4)):
        t=torch.arange(n)
        r=t<ofr
        p=(~r)&(t<ofp)
        d=t==ofp
        v=t%17!=12
        y=torch.randn(n,3)*6
        if n==11:
            y.zero_()
            y[:,0]=torch.tensor([0.,30.,29.999,8.,7.999,15.,14.999,23.,37.,60.,70.])
        for arm in ARMS:
            x=(y+torch.randn(3,n,3)*.7).requires_grad_()
            a=smooth_lddt(arm,x,y,v,r,p,d,chunk)
            b=dense(arm,x,y,v,r,p,d)
            ga,=torch.autograd.grad(a,x)
            gb,=torch.autograd.grad(b,x)
            losses.append(float((a-b).detach().abs()))
            grads.append(float((ga-gb).abs().max()))
    y=torch.tensor([[0.,0.,0.],[8.,0.,0.],[0.,7.999,0.],[1.,7.,0.]])
    r=torch.tensor([True,False,False,False])
    require(interface_mask(y,r,~r,2).tolist()==[True,False,True,True],"8A endpoints")
    require(max(losses)<4.e-7 and max(grads)<1.e-7,"SL oracle")
    for arm in ARMS:
        r=torch.ones(2,dtype=torch.bool)
        for radius,p in [(30.,~r),(15.,r)]:
            y=torch.tensor([[0.,0.,0.],[radius,0.,0.]])
            reject(arm+" empty "+str(radius),lambda:smooth_lddt(arm,y[None],y,r,~p,p,~r))
    return dict(cases=len(losses),max_loss=max(losses),max_grad=max(grads))


def msa():
    q=torch.tensor([21,4,23,7,16,18])
    r=q>=21
    m=torch.arange(1,13)[:,None].repeat(1,len(q))
    f=dict(msa=m,has_deletion=m+20,deletion_value=m+40,profile=torch.rand(6,32),deletion_mean=torch.ones(6))
    f["msa"][7]=q
    for k in MSA_FIELDS[1:]:
        f[k][7].zero_()
    require(enforce_query(f,q,r,True)==7 and torch.equal(f["msa"][0],q),"relocate")
    dims={k:-2 for k in MSA_FIELDS}
    lengths=set()
    for seed in range(64):
        torch.random.default_generator.manual_seed(seed)
        expected=min(int(torch.randint(1,13,(1,))),9)
        torch.random.default_generator.manual_seed(seed)
        b=sample_query(f,dims,cutoff=9)
        rows=b["msa"][1:]
        require(len(rows)+1==expected and torch.equal(b["msa"][0],q) and
                len(rows[:,0].unique())==len(rows) and (b["has_deletion"][1:]==rows+20).all() and
                (b["deletion_value"][1:]==rows+40).all(),"row sampling")
        lengths.add(expected)
    require(len(lengths)==9,"k support")
    old={k:v.clone() for k,v in f.items()}
    enforce_query(f,q,r,False)
    for k in MSA_FIELDS:
        require(torch.equal(f[k][:,~r],old[k][:,~r]),"protein touched")
    require((f["msa"][:,r]==q[r]).all() and not f["has_deletion"][:,r].any()
            and not f["deletion_value"][:,r].any() and not f["deletion_mean"][r].any()
            and torch.equal(f["profile"][r],torch.nn.functional.one_hot(q[r],32).float())
            and torch.equal(f["profile"][~r],old["profile"][~r]),"RNA leak")
    f["msa"][0,0]=0
    reject("false query",lambda:sample_query(f,dims))
    require(enforce_query(f,q,r,True)==-1 and torch.equal(f["msa"][0],q),"query repair")
    s=dict(pdb_id="fake",release_date="2025-06-30")
    def audit(k,rd):
        a=[{"selected_templates":[{"pdb":k,"release_date":rd}]}]
        return check_template(a,s,{k:date.fromisoformat(rd)})
    require(audit("good","2025-05-01")==1,"Q-60")
    reject("Q-59",lambda:audit("bad","2025-05-02"))
    reject("self template",lambda:audit("fake","2020-01-01"))
    return sorted(lengths)


def schedule():
    tape,views=verify_views()
    main=tape["slots"]
    for rank in (0,1):
        seq=sequence(tape,rank)
        require(len(seq)==2502 and sum(len(g)==5 for g in seq)==937,"rank aux")
        require(abs(sum(g[-1]["loss_multiplier"] for g in seq if len(g)==5)/2500-.05)<1.e-12,"5%")
    bad=next(v for v in views if v["orig_i8"])
    idx=bad["slot_idx"]
    reject("empty original I8",lambda:check_view(main[idx],dict(bad,i8=0,i8_r=0,i8_p=0),idx))
    reject("changed indices",lambda:check_view(main[idx],dict(bad,selection_sha256=""),idx))
    reject("reference lost",lambda:check_view(main[idx],dict(bad,reference_present=False,fallback_reason=""),idx))
    require(lr(1)==2.e-5/100 and lr(100)==2.e-5 and abs(lr(2500)-2.e-6)<1.e-16
            and decay(1)==2/11 and decay(2500)==.995,"schedule")
    require(streak_at(9,50,10.01)==10 and streak_at(9,50,10.)==0 and streak_at(9,51,11.)==0,"pause")
    reject("nan preclip",lambda:streak_at(0,4,float("nan")))
    require(torch.equal(Noise(2027)((8,),torch.device("cpu")),Noise(2027)((8,),torch.device("cpu"))),"seed")
    return dict(main_slots=len(main),unique=[len({s["pdb_id"] for s in main[:i]}) for i in range(4000,20001,4000)],
                drop=sum(not s["msa_on"] for s in main),cycles=dict(Counter(s["n_cycle"] for s in main)),
                missing_reference=[v["slot_idx"] for v in views if not v["reference_present"]],
                legacy=395,protected=sum(bool(v["orig_i8"]) for v in views[:20000]))


def gates():
    # Schema fixtures only. No synthetic values are persisted as GPU observations.
    import tempfile
    from contracts import file_sha,write_bytes
    from state import CHECK_FILES
    reject("bundle pin",lambda:verified(""))
    with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as base:
        bundle="0"*64
        def setup_fixtures(node,arm):
            root=Path(base)/node
            contract=dict(arm=arm,world=2,bundle=bundle,frozen="f",initial="i")
            prior=None
            for name,n in [("smoke",3),("replay",3),("stress",1)]:
                d=root/name
                save(d/"run.json",dict(phase=name,stop_step=n,node=node,contract=contract,
                     resume_sha256=prior if name=="replay" else None))
                rows=[]
                for t in range(3 if name=="replay" else 1,n+1):
                    m=dict(slot_sha256="s",input_sha256="in",common_sha256="same",ce=1,
                           sigma=[0.5],stress=name=="stress",n_cycle=4,n_tokens=640,
                           msa_rows=16384,sampled_depths=[16384]*4)
                    records=[[m]*(2 if name=="stress" else 4)]*2
                    row=dict(records=records,step=t,peak_bytes=[1,2],paused=False,head="a",head_ema="b",
                             norms={"distogram_head":{"pre":1.}})
                    rows.append(row)
                    if t>=2:
                        folder=d/f"ckpt_step_{t:04d}"
                        for k in CHECK_FILES:
                            save(folder/k,dict(**contract,step=t,records=records,paused=False))
                        write_bytes(folder/"SHA256SUMS","".join(file_sha(folder/k)+"  "+k+"\n"
                                    for k in CHECK_FILES).encode())
                        if t==2:
                            prior=file_sha(folder/"SHA256SUMS")
                write_bytes(d/"steps.jsonl",b"".join(canon(r)+b"\n" for r in rows))
            return root
        a=setup_fixtures("a","NATIVE")
        d=setup_fixtures("d","BALANCED")
        require(compare(a,d,bundle)["status"]=="both_pass","fixture comparison")
        tr=d/"smoke/steps.jsonl"
        good=tr.read_bytes()
        write_bytes(tr,good.replace(b'"same"',b'"drift"',1))
        reject("first-forward drift",lambda:compare(a,d,bundle))
        write_bytes(tr,good)
        stress=d/"stress/steps.jsonl"
        good=stress.read_bytes()
        write_bytes(stress,good.replace(b'"peak_bytes":[1,2]',b'"peak_bytes":[1,80000000000]'))
        reject("over memory",lambda:compare(a,d,bundle))
        write_bytes(stress,good)
        ticket=d/"replay/run.json"
        save(ticket,dict(**json.loads(ticket.read_bytes()),changed_env=True))
        reject("node settings",lambda:compare(a,d,bundle))
    return "schema fixture passed"


def four_gates():
    import tempfile
    from contracts import ARMS as all_arms, file_sha, write_bytes
    from preflight import compare_four
    from state import CHECK_FILES
    with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as tmp:
        parent=Path(tmp)
        bundle="0"*64
        for index,arm in enumerate(all_arms):
            root=parent/arm
            contract=dict(arm=arm,world=1,bundle=bundle,frozen="f",initial="i")
            prior=None
            for phase,n in [("smoke",3),("replay",3),("stress",1)]:
                d=root/phase
                save(d/"run.json",dict(phase=phase,stop_step=n,node="AD"[index//2],rank_count=1,
                     cpu_range=("0-31","32-63")[index%2],gpu_id=index%2,contract=contract,
                     resume_sha256=prior if phase=="replay" else None))
                trace=[]
                for t in range(3 if phase=="replay" else 1,n+1):
                    stress=phase=="stress"
                    order=[4562,2]*2 if stress else list(range((t-1)*8,t*8))+([20000,20001] if t==3 else [])
                    records=[]
                    for r in range(2):
                        slots=[4562,2] if stress else order[r*4:r*4+4]+order[8+r:9+r]
                        a=125/937 if t==3 else 0
                        records.append([dict(slot_sha256="s",input_sha256="i",common_sha256="f",
                            ce=2 if index==2 else 1,native_ce=1,sigma=[.5],sites={"c1":1},owner=r,
                            slot_idx=j,stress=stress,n_cycle=4,n_tokens=640,msa_rows=16384,
                            weight=.5 if stress else a if j>=20000 else (1-a)/4,
                            sampled_depths=[16384]*4) for j in slots])
                    resident=8*(353658801+8256)
                    row=dict(records=records,order=order,step=t,peak_bytes=[1],paused=False,
                             norms={"distogram_head":{"pre":1.}},head="live",head_ema="ema",
                             residency={"moment_bytes":resident,"gradient_bytes":resident} if stress else None)
                    trace.append(row)
                    if t>=2:
                        folder=d/f"ckpt_step_{t:04d}"
                        for k in CHECK_FILES:
                            save(folder/k,dict(**contract,step=t,next_step=t+1,rng=["a","b"],
                                next_slots=[[16,17,18,19,20000],[20,21,22,23,20001]] if t==2
                                else [[24,25,26,27],[28,29,30,31]],records=records,paused=False))
                        write_bytes(folder/"SHA256SUMS","".join(file_sha(folder/k)+"  "+k+"\n"
                                    for k in CHECK_FILES).encode())
                        if t==2:
                            prior=file_sha(folder/"SHA256SUMS")
                write_bytes(d/"steps.jsonl",b"".join(canon(row)+b"\n" for row in trace))
        require(compare_four(parent,bundle)["status"]=="four_pass","four schema fixture")
        def tamper(name,path,src,dst):
            original=path.read_bytes()
            require(src in original,"negative fixture")
            write_bytes(path,original.replace(src,dst,1))
            reject(name,lambda:compare_four(parent,bundle))
            write_bytes(path,original)
        target=parent/all_arms[2]
        tamper("virtual order",target/"smoke/steps.jsonl",b'"order":[0,1',b'"order":[1,0')
        tamper("common forward",target/"smoke/steps.jsonl",b'"native_ce":1',b'"native_ce":2')
        tamper("65 GiB",target/"stress/steps.jsonl",b'"peak_bytes":[1]',b'"peak_bytes":[70000000000]')
        tamper("stress optimizer",target/"stress/steps.jsonl",b'"moment_bytes":',b'"not_resident":')
        for phase in ("smoke","replay","stress"):
            ticket=target/phase/"run.json"
            data=json.loads(ticket.read_bytes())
            data["cpu_range"]="31-32"
            save(ticket,data)
        reject("overlapping CPU",lambda:compare_four(parent,bundle))
    return "four-arm schema fixture passed"


def trunk_autocast():
    """Guard the autocast context enclosing the actual recycling call, even on CPU."""
    import ast
    import inspect
    import host

    def check(tree):
        contexts=[(block,item.context_expr) for block in ast.walk(tree) if isinstance(block,ast.With)
                  for item in block.items if isinstance(item.context_expr,ast.Call)
                  and ast.unparse(item.context_expr.func)=="torch.autocast"]
        require(len(contexts)==1,"trunk autocast context")
        block,call=contexts[0]
        require(any(isinstance(n,ast.Call) and ast.unparse(n.func)=="host.get_pairformer_output"
                    for n in ast.walk(block)),"unprotected trunk recycle")
        values=[kw.value for kw in call.keywords if kw.arg=="cache_enabled"]
        require(len(values)==1 and isinstance(values[0],ast.Constant) and values[0].value is False,
                "trunk must disable the autocast weight cache explicitly")
        return call

    tree=ast.parse(inspect.getsource(host.trunk))
    call=check(tree)
    flag=next(kw for kw in call.keywords if kw.arg=="cache_enabled")
    flag.value=ast.Constant(value=True)
    reject("trunk cache enabled",lambda:check(tree))
    call.keywords.remove(flag)
    reject("trunk cache omitted",lambda:check(tree))
    return dict(cache_enabled=False,negative_controls=2)


def _probe_thp():
    if sys.platform.startswith("linux"):
        import ctypes
        require(ctypes.CDLL(None).prctl(42,0,0,0,0)==1,"THP still enabled")
    require(os.environ.get("NUMPY_MADVISE_HUGEPAGE")=="0","NumPy huge pages")


def _probe_start(scratch):
    # The child checks inheritance before invoking any explicit worker setup.
    _probe_thp()


def _probe_batch(slot,view):
    import io
    import time
    idx=slot["slot_idx"]
    if idx:
        (Path(view)/str(os.getpid())).touch()
        time.sleep(30)
    buf=io.BytesIO()
    torch.save({"meta":{"slot_idx":idx}},buf)
    return buf.getvalue()


def process_guards():
    import multiprocessing as mp
    import tempfile
    import time
    from unittest.mock import patch
    import prefetch_v4
    from contracts import setup
    setup()
    _probe_thp()
    require("export NUMPY_MADVISE_HUGEPAGE=0" in (ROOT/"launch_v4.sh").read_text().splitlines(),
            "launcher THP setting")
    with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as path, \
         patch.object(prefetch_v4,"pool_start",_probe_start), \
         patch.object(prefetch_v4,"_packed",_probe_batch):
        slots=[dict(slot_idx=i) for i in range(3)]
        batches=prefetch_v4.samples(slots,[path]*3,path,workers=2)
        try:
            slot,_=next(batches)
            require(slot==slots[0],"probe batch")
            deadline=time.monotonic()+45.
            while len(list(Path(path).iterdir()))<2 and time.monotonic()<deadline:
                time.sleep(.02)
            pids={int(p.name) for p in Path(path).iterdir()}
            workers=[p for p in mp.active_children() if p.pid in pids]
            require(len(workers)==2 and all(p.is_alive() for p in workers),"probe workers not busy")
        finally:
            start=time.monotonic()
            batches.close()
            elapsed=time.monotonic()-start
        print("prefetch close seconds",round(elapsed,4),flush=True)
        require(elapsed<5 and all(not p.is_alive() and p.exitcode is not None for p in workers),
                "unfinished prefetch teardown")
        for pid in pids:
            try:
                os.waitpid(pid,os.WNOHANG)
            except ChildProcessError:
                continue
            raise ValueError("unreaped prefetch worker")
    return dict(thp_disabled=True,spawn_inherited=True,closed_under_5s=True,reaped=2)


def run():
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU only")
    torch.set_num_threads(1)
    result=scan()
    for fn in (process_guards,trunk_autocast,geometry,lddt,msa,schedule,gates,four_gates):
        result[fn.__name__]=fn()
        print(fn.__name__,result[fn.__name__],flush=True)
    result["rejected"]=negative
    save(ROOT/"reports"/f"unit_{sys.flags.optimize}.json",result)
    print("PASS unit",flush=True)


if __name__=="__main__":
    run()
