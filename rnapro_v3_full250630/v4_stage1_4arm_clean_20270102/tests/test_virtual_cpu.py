"""Real tape seeds/weights and losses with a small CPU host, separate ranks vs virtual ranks."""
from pathlib import Path
import os
import sys
import copy
import json
import random
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.distributed as dist
from contracts import ARMS, DATA, ROOT, require, save, setup, file_sha
from host import trainable
from loss_stream import distance_loss,losses
from state import Run,VirtualRanks,seed_all,digest_tree,rng_state,stress_residency
from train_ddp import sequence,virtual_sequence,virtual_cursor
from test_v4_cpu import reject,negative

DEV=torch.device("cpu")


def fresh(arm):
    from protenix.model.modules.head import DistogramHead
    seed_all(361,DEV)
    model=torch.nn.Module()
    model.msa_module=torch.nn.Linear(3,128)
    model.pairformer_stack=torch.nn.ModuleList([torch.nn.Linear(3,128,bias=False) for _ in range(3)])
    model.diffusion_module=torch.nn.Linear(3,3)
    model.distogram_head=DistogramHead()
    with torch.no_grad():
        model.distogram_head.linear.weight.normal_(0.,.015)
    model.register_buffer("fixed",torch.rand(3))
    return Run(model,arm,"a"*64,world=1)


def toy(h,ce,arm,slot):
    rank=slot["rank_owner"]
    seed_all(slot["trunk_seed"],DEV)
    i=torch.arange(18)
    aux=slot["stream"]=="onehop"
    r=(i<10)&(not aux)
    p=(~r)&(i!=17)
    y=torch.randn(18,3)*3
    rep=i>=0
    mask=(i!=13).float()
    site=dict(asym_id=(i//6).long(),orig_res_id=i*4,c1_mask=r)
    ifd=dict(is_rna=r,is_protein=p,is_dna=i<0,is_ligand=i==17)
    features=torch.randn(18,18,3)+random.random()+float(np.random.random())
    z=h.msa_module(features)+h.pairformer_stack[rank](features)
    logits=h.distogram_head(z)
    d,_,_=distance_loss(arm,ce,logits,y,mask,rep,ifd)
    seed_all(slot["diff_seed"],DEV)
    shift=(random.random()-float(np.random.random()))*.25
    coords=y+.1*h.diffusion_module(torch.randn(2,18,3)+shift)
    loss,_=losses(arm,coords,y,torch.tensor([.5,18.]),mask,ifd,d,aux,site)
    (loss*slot["loss_multiplier"]).backward()
    return dict(slot=slot["slot_idx"],loss=float(loss.detach()),input=digest_tree(features))


def separate(run,ce,row):
    grads=[]
    rec=[]
    snaps=[]
    for owner in (0,1):
        h=copy.deepcopy(run.host)
        h.zero_grad(set_to_none=True)
        rec.append([toy(h,ce,run.contract["arm"],s) for s in row if s["rank_owner"]==owner])
        grads.append([p.grad for p in trainable(h).values()])
        snaps.append(rng_state(DEV))
    return rec,grads,snaps


def virtual_step(run,ce,t,plan,folder):
    row=plan[t]
    baseline,independent,snaps=separate(run,ce,row)
    records=[[],[]]
    for slot in row:
        r=slot["rank_owner"]
        run.virtual.enter(r)
        records[r].append(toy(run.host,ce,run.contract["arm"],slot))
        run.virtual.leave(r)
    require(baseline==records and digest_tree(run.virtual.buffers)==digest_tree(independent) and
            digest_tree(run.virtual.snaps)==digest_tree(snaps),"independent vs virtual")
    check=VirtualRanks([torch.nn.Parameter(torch.zeros_like(p)) for p in run.params.values()],DEV)
    check.buffers=copy.deepcopy(run.virtual.buffers)
    check.visits=list(run.virtual.visits)
    check.reduce()
    missing=one_sided=0
    for p,x,y in zip(check.params,*independent):
        if x is None and y is None:
            missing+=1
            require(p.grad is None,"double missing should remain None")
        else:
            one_sided+=int(x is None or y is None)
            target=((0. if x is None else x)+(0. if y is None else y))*.5
            require(torch.equal(p.grad,target),"mean gradient comparison")
    require(missing==1 and one_sided==2,"participation fixture")
    before=run.host.pairformer_stack[2].weight.detach().clone()
    stats=run.update(t)
    require(torch.equal(before,run.host.pairformer_stack[2].weight),"unused weight decay")
    meta=run.checkpoint(folder,virtual_cursor(plan[t+1]),records)
    return dict(meta=meta,stats=stats,mean=digest_tree([p.grad for p in check.params]))


def run():
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="" and not dist.is_initialized(),"single CPU")
    torch.set_num_threads(1)
    setup()
    from protenix.model.loss import DistogramLoss
    tape=json.loads((DATA/"schedule.json").read_bytes())
    plan=virtual_sequence(tape)
    for r in (0,1):
        independent=sequence(tape,r)
        require(all([s for s in step if s["rank_owner"]==r]==expected
                    for step,expected in zip(plan,independent)),"full virtual order")
    require([s["slot_idx"] for s in plan[3]]==list(range(16,24))+[20000,20001],"1-Hop timing")
    ce=DistogramLoss()
    summary={}
    for arm in ARMS:
        with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as temp:
            path=Path(temp)
            direct=fresh(arm)
            for t in (1,2,3):
                out=virtual_step(direct,ce,t,plan,path/str(t))
            resumed=fresh(arm)
            seed_all(777,DEV)
            source=path/"2"
            pin=file_sha(source/"SHA256SUMS")
            cursor=virtual_cursor(plan[3])
            reject(arm+" cursor swapped",lambda:resumed.resume(source,0,cursor[::-1],pin))
            meta=resumed.resume(source,0,cursor,pin)
            require([digest_tree(s) for s in resumed.virtual.snaps]==meta["rng"] and
                    meta["rng"][0]!=meta["rng"][1],"virtual restore")
            replay=virtual_step(resumed,ce,3,plan,path/"replay")
            require(out==replay,"virtual 2 to 3")
            summary[arm]=dict(step3=digest_tree(out),mean=out["mean"],rng=out["meta"]["rng"],
                              independent_equal=True,replay_equal=True)
            print(arm,summary[arm]["step3"],flush=True)
    stress=fresh(ARMS[0])
    res=stress_residency(stress)
    require(len(stress.optim.state)==len(stress.params)
            and all(v is not None for b in stress.virtual.buffers for v in b)
            and res["moment_bytes"]==res["gradient_bytes"],"stress resident")
    reject("uneven capture",lambda:stress.virtual.reduce())
    require(not dist.is_initialized(),"no communication")
    save(ROOT/"reports"/f"virtual_{sys.flags.optimize}.json",
         dict(steps=2500,arms=summary,rejected=negative,residency_test=res))
    print("PASS virtual")


if __name__=="__main__":
    run()
