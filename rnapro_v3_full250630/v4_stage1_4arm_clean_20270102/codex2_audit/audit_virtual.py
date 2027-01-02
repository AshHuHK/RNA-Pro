"""Exercise the production virtual buffers, optimizer and on-disk resume without CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import copy
import numpy as np
import torch

from audit_baseline import FOUR
from audit_state import tiny
from audit_common import need, reject, key, sha
from audit_runs import tree, checkpoint, td

CPU=torch.device("cpu")


def make(arm):
    import state
    state.seed_all(419,CPU)
    h=tiny()
    r=state.Run(h,arm,key("419-control"),world=1)
    need(r.virtual is not None and r.contract["world"]==1 and not torch.distributed.is_initialized(),"virtual route")
    return r


def act(h,rank,multiplier,arm=None):
    # Disjoint gradients on one side, silent on both, and a shared head.
    x=torch.randn(3,128)
    draw=[random.random(),float(np.random.random()),float(torch.rand(()))]
    loss=(h.pairformer_stack.weight.square().mean()+h.distogram_head(x).square().mean()*.03)
    term=h.msa_module.weight if rank==0 else h.diffusion_module.bias
    if arm is not None:
        from loss_stream import losses,distance_loss
        from protenix.model.loss import DistogramLoss
        from audit_four import example
        z,ph=example("mixed",41)
        fdict=dict(is_rna=z.r,is_protein=z.p,is_dna=z.dna,is_ligand=z.lig)
        rep=torch.ones(len(z.y),dtype=torch.bool)
        # Use the actual production decoder losses and a small affine trunk.
        pair=torch.randn(len(z.y),len(z.y),128)
        raw=h.distogram_head(pair)
        logits=raw+raw.transpose(0,1)
        ce=distance_loss(arm,DistogramLoss(),logits,z.y,z.valid.float(),rep,fdict)[0]
        pred=z.x.detach()+.1*torch.nn.functional.linear(z.x.detach(),h.pairformer_stack.weight)[:,:,:3]
        loss=losses(arm,pred,z.y,z.sigma,z.valid,fdict,ce,physical=ph)[0]
    f=multiplier*(loss+term.square().mean()*sum(draw))
    f.backward()
    return [draw,f.item()]


def independent():
    import state
    bank=[]
    seeds=[]
    for j in range(2):
        h=tiny()
        state.seed_all(419+j,CPU)
        seeds.append(state.rng_state(CPU))
        for mult in [203./937]*4+[125./937]:
            act(h,j,mult)
        bank.append(({k:p.grad for k,p in h.named_parameters() if p.requires_grad},tree(state.rng_state(CPU))))
    r=make(FOUR[0])
    v=r.virtual
    v.restore(copy.deepcopy(seeds))
    reject(lambda:v.enter(2),"third logical rank")
    reject(lambda:v.reduce(),"empty mean")
    for j in [0]*4+[1]*4+[0,1]:
        v.enter(j)
        reject(lambda:v.enter(j),"double entry")
        reject(lambda:v.leave(1-j),"wrong rank exits")
        act(r.host,j,(203. if v.visits[j]<4 else 125.)/937)
        v.leave(j)
    for j in (0,1):
        need(tree(v.snaps[j])==bank[j][1],"virtual RNG sequence")
        for k,g in zip(r.params,v.buffers[j]):
            target=bank[j][0][k]
            need(g is target is None or (target is not None and g is not None and torch.equal(g,target)),
                 "local sum mismatch "+k)
    v.reduce()
    merged={}
    kinds=set()
    for k,p in r.params.items():
        a,b=[pool[0][k] for pool in bank]
        kinds.add((a is not None,b is not None))
        if a is None and b is None:
            need(p.grad is None,"unused gradient materialized")
        else:
            want=((0 if a is None else a)+(0 if b is None else b))*.5
            need(torch.equal(p.grad,want),"virtual average "+k)
            merged[k]=p.grad
    need(len(kinds)==4 and v.visits==[0,0] and all(x is None for b in v.buffers for x in b),"participation")
    reject(lambda:v.reduce(),"double averaging")
    v.enter(0)
    v.leave(0)
    reject(lambda:v.reduce(),"unequal participation")
    reject(lambda:v.restore(seeds),"restore mid-step")
    return dict(gradient=td(merged),rng=[b[1] for b in bank],patterns=len(kinds))


def step(r,t,plan):
    v=r.virtual
    log=[[],[]]
    before={k:p.clone() for k,p in r.ema.items()}
    for s in plan[t]:
        j=s["rank_owner"]
        v.enter(j)
        score=act(r.host,j,s["loss_multiplier"],r.contract["arm"])
        log[j].append([s["slot_idx"],score])
        v.leave(j)
    stats=r.update(t)
    need(v.visits==[0,0] and not stats["paused"] and stats["lr"]==2.e-5*(t/100.),"step count")
    need(all(p.grad is None for p in r.params.values()),"stale owner gradient")
    for k,x in r.ema.items():
        need(torch.equal(x,torch.lerp(before[k],r.params[k].detach(),1.-(1+t)/(10+t))),"EMA drift")
    need(r.host.pairformer_stack.bias not in r.optim.state,"global absence updated")
    return dict(records=log,state=r.hashes(),rng=[tree(x) for x in v.snaps],stats=stats)


def exercise(slots):
    import state
    out=dict(reference=independent(),replays={})
    plan={t:[s for s in slots if s["step"]==t] for t in range(1,5)}
    def cursor(t):
        return [[s["slot_idx"] for s in plan[t] if s["rank_owner"]==j] for j in (0,1)]
    need([len(plan[t]) for t in (1,2,3)]==[8,8,10],"step plan")
    with TemporaryDirectory() as w:
        for arm in FOUR:
            r=make(arm)
            # Start from distinct streams so swapping either RNG cannot pass.
            snaps=[]
            for j in (0,1):
                state.seed_all(9419+j,CPU)
                snaps.append(state.rng_state(CPU))
            r.virtual.restore(snaps)
            step(r,1,plan)
            two=step(r,2,plan)
            root=Path(w)/arm
            p=root/"two"
            r.checkpoint(p,cursor(3),two["records"])
            pin=sha(p/"SHA256SUMS")
            meta,heads=checkpoint(p,r.contract,2)
            need(len(set(meta["rng"]))==2 and meta["rng"]==two["rng"] and
                 meta["next_slots"]==cursor(3),"rank-local checkpoint")
            for invalid in (cursor(3)[::-1],cursor(3)[:1]):
                reject(lambda:make(arm).resume(p,0,invalid,pin),"invalid virtual cursor")
            reject(lambda:make(arm).resume(p,0,cursor(3),"0"*64),"wrong pin")
            reject(lambda:make(FOUR[(FOUR.index(arm)+1)%4]).resume(p,0,cursor(3),pin),"wrong arm")
            three=step(r,3,plan)
            r.checkpoint(root/"three",cursor(4),three["records"])
            direct=checkpoint(root/"three",r.contract,3)
            restored=make(arm)
            restored.resume(p,0,cursor(3),pin)
            need(restored.hashes()==two["state"] and [tree(x) for x in restored.virtual.snaps]==two["rng"],
                 "restore missing state")
            repeat=step(restored,3,plan)
            restored.checkpoint(root/"again",cursor(4),repeat["records"])
            need(three==repeat and direct==checkpoint(root/"again",r.contract,3),"virtual 2 to 3 bit replay")
            need(heads["live"]!=direct[1]["live"] and heads["ema"]!=direct[1]["ema"],"stale head")
            out["replays"][arm]=dict(step2=key(two),step3=key(three),checkpoint=key(direct))
        need(len({v["step3"] for v in out["replays"].values()})==4,"arm-specific update path")
        r=make(FOUR[3])
        proof=state.stress_residency(r)
        n=sum(p.numel() for p in r.params.values())
        need(proof==dict(moment_bytes=n*8,gradient_bytes=n*8) and
             len(r.optim.state)==len(r.params) and all(torch.is_tensor(x) for b in r.virtual.buffers for x in b),
             "incomplete stress residency")
        reject(lambda:state.stress_residency(r),"stress reused optimizer")
    out["world"]=1
    out["logical"]=2
    return out
