"""Run the candidate's own update/checkpoint code on tiny two-rank CPU controls."""
import datetime
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import distributed as dist

from audit_common import key, need, output, read, reject, sha


def tiny():
    torch.random.default_generator.manual_seed(772)
    m = torch.nn.Module()
    m.msa_module = torch.nn.Linear(3,2)
    m.pairformer_stack = torch.nn.Linear(3,4)
    m.diffusion_module = torch.nn.Linear(3,3)
    m.distogram_head = torch.nn.Linear(128,64)
    m.confidence_head = torch.nn.Linear(6,3).requires_grad_(False)
    return m


def take(run, rank, t, huge=False):
    noise = (np.random.random(),random.random(),torch.rand(()).item())
    live = run.host
    base = live.pairformer_stack.weight
    scale = 50. if huge else .1
    loss = scale*base.sum() + (sum(noise)+1.)*live.diffusion_module.bias.sum()*.01
    if rank==0:
        loss = loss+scale*live.msa_module.weight.sum()
    loss = loss + .03*live.distogram_head(torch.randn(3,128)).square().mean()
    loss.backward()
    before = {k:v.clone() for k,v in run.ema.items()}
    stats = run.update(t)
    if not huge:
        for name, v in run.ema.items():
            ref = torch.lerp(before[name],run.params[name].detach(),1.-min(.995,(1+t)/(10+t)))
            need(torch.equal(v,ref),"EMA update "+name)
        need(not torch.equal(run.ema["distogram_head.weight"],before["distogram_head.weight"]),
             "EMA did not follow the head")
    return dict(noise=noise,objective=loss.item(),stats=stats,state=run.hashes())


def rank_job(rank, base):
    import state
    os.environ["GLOO_SOCKET_IFNAME"]="lo"
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(base/"init").as_uri(),world_size=2,rank=rank,
                            timeout=datetime.timedelta(seconds=75))
    try:
        result = {}
        for arm in ("NATIVE","BALANCED"):
            def make():
                return state.Run(tiny(),arm,key("fixture"),world=2)
            root = base/arm
            r = make()
            state.seed_all(413+rank,torch.device("cpu"))
            for g in r.optim.param_groups:
                need((g["betas"],g["weight_decay"],g["eps"])==((.9,.999),1.e-4,1.e-8),"AdamW")
            frozen_unused = r.host.pairformer_stack.bias.detach().clone()
            take(r,rank,1)
            m = r.optim.state[r.host.msa_module.weight]["exp_avg"]
            need(torch.allclose(m,torch.full_like(m,.005),rtol=1.e-5,atol=1.e-8),"local-only gradient mean")
            need(torch.equal(r.host.pairformer_stack.bias,frozen_unused) and
                 r.host.pairformer_stack.bias not in r.optim.state,"global missing drift")
            take(r,rank,2)
            cursor = [16+rank*4,17+rank*4]
            r.checkpoint(root,cursor,[{"fixture":True},{"fixture":True}])
            pin = sha(root/"SHA256SUMS")
            from audit_runs import checkpoint
            meta,heads = checkpoint(root,r.contract,2)
            need(meta["step"]==2 and set(heads)=={"live","ema"}, "logical checkpoint readback")
            at2 = r.hashes()
            at3 = take(r,rank,3)
            expected_rng = state.digest_tree(state.rng_state(r.device))
            other = make()
            reject(lambda:other.resume(root,rank,cursor,expected="0"*64),"bad checkpoint pin")
            reject(lambda:other.resume(root,rank,[999999],expected=pin),"bad cursor")
            other.resume(root,rank,cursor,expected=pin)
            need(at2==other.hashes(),"restored state")
            got = take(other,rank,3)
            need(key(got)==key(at3) and expected_rng==state.digest_tree(state.rng_state(other.device)),
                 "2 to 3 bit replay")
            result[arm] = dict(restored=at2, step3=got["state"],rank_replay=key(got),rng=expected_rng)
        r = make()
        for t in range(1,11):
            x = take(r,rank,t,huge=True)
            need(r.streak==t and r.paused==(t==10),"10-step pause")
            need(abs(x["stats"]["norms"]["host"]["scale"]-
                     1/(x["stats"]["norms"]["host"]["pre"]+1.e-6))<1.e-8,"clipping")
        reject(lambda:r.update(11),"continued after pause")
        output(base/f"rank{rank}.json",result)
    finally:
        dist.destroy_process_group()


def exercise():
    import state
    for t in range(1,2501):
        target = t/100. if t<=100 else .55+.45*math.cos(math.pi*(t-100)/2400)
        need(abs(state.lr(t)-2.e-5*target)<1.e-16 and state.decay(t)==min(.995,(t+1)/(t+10)),"step curve")
    for i in (0,-1,2501,True):
        reject(lambda:state.lr(i),"invalid learning-rate step")
    need(state.streak_at(9,50,10.)==0 and state.streak_at(9,50,10.1)==10 and
         state.streak_at(9,51,10.1)==0,"streak boundary")
    reject(lambda:state.streak_at(0,1,math.nan),"nonfinite gradient")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        torch.multiprocessing.start_processes(rank_job,args=(base,),nprocs=2,start_method="fork")
        rows = [read(base/f"rank{r}.json") for r in (0,1)]
        for arm in ("NATIVE","BALANCED"):
            a,b = [v[arm] for v in rows]
            need(a["step3"]==b["step3"] and a["rng"]!=b["rng"],"two-rank replay parity")
        return dict(steps=2500, backend="cpu_gloo",world=2, pause_at=10, replays=rows)

