"""Two-rank mean, separate clipping, continuous AdamW/EMA and atomic resume."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from contracts import ARMS, RAW_SHA, canon, file_sha, require, save, sha, write_bytes
from host import digest_tensors, frozen_digest, groups, trainable

SCHEMA="v4_s1_2500.1"
CHECK_FILES=("state.pt","ema_eval.pt","metadata.json")


def lr(step):
    require(type(step) is int and 1<=step<=2500,"step range")
    return 2.e-5*(step/100 if step<=100 else .55+.45*math.cos(math.pi*(step-100)/2400))


def decay(step):
    return min(.995,(1+step)/(10+step))


def streak_at(old,step,norm):
    require(math.isfinite(norm),"nonfinite norm")
    return old+1 if step<=50 and norm>10. else 0


def seed_all(n,device):
    random.seed(n)
    np.random.seed(n)
    torch.random.default_generator.manual_seed(n)
    if device.type=="cuda":
        torch.cuda.manual_seed(n)


def rng_state(device):
    alg,v,i,g,c=np.random.get_state()
    return dict(python=random.getstate(),numpy=(alg,v.tolist(),i,g,c),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)


def restore_rng(snapshot,device):
    random.setstate(snapshot["python"])
    a,v,i,g,c=snapshot["numpy"]
    np.random.set_state((a,np.array(v,dtype=np.uint32),i,g,c))
    torch.set_rng_state(snapshot["cpu"])
    require((snapshot["cuda"] is None)==(device.type=="cpu"),"RNG device")
    if device.type=="cuda":
        torch.cuda.set_rng_state(snapshot["cuda"],device)


def digest_tree(obj):
    h=hashlib.sha256()
    def record(x):
        if torch.is_tensor(x):
            h.update(b"T"+digest_tensors({"":x}).encode())
        elif isinstance(x,dict):
            h.update(b"{")
            for k in sorted(x):
                record(k)
                record(x[k])
            h.update(b"}")
        elif isinstance(x,(tuple,list)):
            h.update(b"[" if isinstance(x,list) else b"(")
            for elem in x:
                record(elem)
            h.update(b"]")
        else:
            h.update(canon(x)+b"\n")
    record(obj)
    return h.hexdigest()


def gather(x):
    if not dist.is_initialized():
        return [x]
    out=[None]*dist.get_world_size()
    dist.all_gather_object(out,x)
    return out


def sync_clip(group):
    """Zero contribution for a missing local gradient. Skip globally unused params."""
    params=group["params"]
    device=params[0].device
    participation=torch.tensor([p.grad is not None for p in params],dtype=torch.int32,device=device)
    world=dist.get_world_size() if dist.is_initialized() else 1
    if world>1:
        dist.all_reduce(participation)
    active=[p for p,n in zip(params,participation.tolist()) if n]
    require(active,"empty gradient group "+group["name"])
    bucket=[]
    def flush():
        merged=torch.cat([p.grad.reshape(-1) for p in bucket])
        dist.all_reduce(merged)
        merged.div_(world)
        idx=0
        for p in bucket:
            p.grad.copy_(merged[idx:idx+p.numel()].view_as(p))
            idx+=p.numel()
        bucket.clear()
    if world>1:
        size=0
        for p in active:
            if p.grad is None:
                p.grad=torch.zeros_like(p)
            bucket.append(p)
            size+=p.numel()
            if size>=8*1024**2:
                flush()
                size=0
        if bucket:
            flush()
    pre=float(torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True,foreach=False))
    require(math.isfinite(pre) and (group["name"]!="distogram_head" or pre>0.),"zero distance or invalid norm")
    return dict(pre=pre,scale=min(1.,1./(pre+1.e-6)),active=len(active),total=len(params))


def validate_manifest(folder,expected=None):
    folder=Path(folder)
    file=folder/"SHA256SUMS"
    require(not file.is_symlink() and not folder.is_symlink(),"checkpoint link")
    if expected is not None:
        require(file_sha(file)==expected,"checkpoint root digest")
    entries=file.read_text().splitlines()
    require(len(entries)==len(CHECK_FILES) and
            {p.name for p in folder.iterdir()}==set(CHECK_FILES)|{"SHA256SUMS"},"checkpoint coverage")
    for name,line in zip(CHECK_FILES,entries):
        path=folder/name
        require(path.is_file() and not path.is_symlink() and line==file_sha(path)+"  "+name,
                "checkpoint digest "+name)
    return json.loads((folder/"metadata.json").read_bytes())


def finite(tensors):
    # Aggregate on device, synchronizing just once.
    ts=list(tensors)
    require(ts and all(t.dtype==torch.float32 for t in ts),"FP32 state required")
    n=torch.stack(torch._foreach_norm(ts))
    require(bool(torch.isfinite(n).all()),"nonfinite state")


class VirtualRanks:
    """Two independent autograd accumulators in one process. The mean is taken once."""
    def __init__(self,params,device):
        self.params=list(params)
        self.device=device
        require(self.params and all(p.dtype==torch.float32 for p in self.params),"virtual FP32")
        self.snaps=[rng_state(device) for _ in range(2)]
        self.buffers=[[None]*len(self.params) for _ in range(2)]
        self.active=None
        self.visits=[0,0]

    def enter(self,rank):
        require(rank in (0,1) and self.active is None,"virtual enter")
        self.active=rank
        restore_rng(self.snaps[rank],self.device)
        for p,v in zip(self.params,self.buffers[rank]):
            p.grad=v

    def leave(self,rank):
        require(rank in (0,1) and self.active==rank,"virtual leave")
        self.snaps[rank]=rng_state(self.device)
        self.buffers[rank]=[p.grad for p in self.params]
        self.visits[rank]+=1
        self.active=None

    @torch.no_grad()
    def reduce(self):
        require(self.active is None and self.visits[0]==self.visits[1]>0,"virtual participation")
        both=[]
        right=[]
        active=[]
        for p,x,y in zip(self.params,*self.buffers):
            p.grad=y if x is None else x
            if x is not None and y is not None:
                both.append(x)
                right.append(y)
            if p.grad is not None:
                active.append(p.grad)
        if both:
            torch._foreach_add_(both,right)
        require(active,"empty virtual reduction")
        torch._foreach_mul_(active,.5)
        self.buffers=[[None]*len(self.params) for _ in range(2)]
        self.visits=[0,0]

    def restore(self,snaps):
        require(len(snaps)==2 and self.active is None and self.visits==[0,0],"virtual RNG count")
        self.snaps=snaps
        for s in snaps:
            restore_rng(s,self.device)
            require(digest_tree(rng_state(self.device))==digest_tree(s),"virtual RNG restore")


def stress_residency(run):
    """Probe-only full residency, including AdamW moments, before the first large micro."""
    require(run.step==0 and not run.optim.state,"stress requires fresh optimizer")
    for p in run.params.values():
        run.optim.state[p]=dict(step=torch.zeros((),dtype=torch.float32,device="cpu"),
                                exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
    if run.virtual:
        run.virtual.buffers=[[torch.zeros_like(p) for p in run.virtual.params] for _ in range(2)]
    else:
        for p in run.params.values():
            p.grad=torch.zeros_like(p)
    n=sum(v.numel() for v in run.params.values())
    return dict(moment_bytes=n*8,gradient_bytes=n*(8 if run.virtual else 4))


class Run:
    def __init__(self,host,arm,bundle,world=2):
        require(arm in ARMS and world in (1,2) and len(bundle)==64,"run contract")
        self.host=host
        self.params=trainable(host)
        self.device=next(iter(self.params.values())).device
        self.optim=torch.optim.AdamW(groups(host),lr=lr(1),betas=(.9,.999),eps=1.e-8,
                                     weight_decay=1.e-4,foreach=False,fused=False)
        self.ema={k:p.detach().clone() for k,p in self.params.items()}
        self.contract=dict(schema=SCHEMA,raw=RAW_SHA,bundle=bundle,arm=arm,world=world,
                           frozen=frozen_digest(host),initial=digest_tensors(self.params))
        require(len(gather(self.contract))==world,"world size")
        self.virtual=VirtualRanks(self.params.values(),self.device) if world==1 else None
        if self.virtual:
            require(not dist.is_initialized(),"virtual process group forbidden")
            self.contract["schema"]=SCHEMA+".virtual2"
        self.step=0
        self.streak=0
        self.paused=False
        self.verify_ranks(self.contract)

    def verify_ranks(self,val):
        records=gather(val)
        require(len(records)==self.contract["world"] and all(r==val for r in records),"rank state drift")

    @torch.no_grad()
    def update(self,t):
        require(not self.paused and t==self.step+1,"step cursor or pause")
        if self.virtual:
            self.virtual.reduce()
        stats={}
        for g in self.optim.param_groups:
            g["lr"]=lr(t)
            stats[g["name"]]=sync_clip(g)
        self.streak=streak_at(self.streak,t,stats["host"]["pre"])
        self.paused=self.streak>=10
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        d=decay(t)
        torch._foreach_lerp_(list(self.ema.values()),list(self.params.values()),1.-d)
        finite(self.params.values())
        finite(self.ema.values())
        self.step=t
        return dict(step=t,lr=lr(t),ema_decay=d,norms=stats,streak=self.streak,paused=self.paused)

    def hashes(self):
        require(frozen_digest(self.host)==self.contract["frozen"],"frozen drift")
        values=dict(live=digest_tensors(self.params),ema=digest_tensors(self.ema),
                    optimizer=digest_tree(self.optim.state_dict()))
        self.verify_ranks(values)
        return values

    def checkpoint(self,folder,next_slots,records):
        folder=Path(folder)
        require(self.step>=1 and not folder.exists(),"checkpoint exists or invalid step")
        fingerprints=self.hashes()
        if self.virtual:
            require(self.virtual.active is None and self.virtual.visits==[0,0],"unfinished virtual step")
            snaps=self.virtual.snaps
            cursor=next_slots
        else:
            snaps=gather(rng_state(self.device))
            cursor=gather(next_slots)
        require(len(snaps)==len(cursor)==2,"logical checkpoint")
        meta=dict(**self.contract,**fingerprints,step=self.step,next_step=self.step+1,
                  next_slots=cursor,last_lr=lr(self.step),decay=decay(self.step),
                  streak=self.streak,paused=self.paused,rng=[digest_tree(s) for s in snaps],
                  records=records)
        self.verify_ranks(digest_tree(meta))
        if not dist.is_initialized() or dist.get_rank()==0:
            folder.parent.mkdir(parents=True,exist_ok=True)
            tmp=Path(tempfile.mkdtemp(dir=folder.parent,prefix=".staging_"))
            state=dict(live={k:p.detach() for k,p in self.params.items()},ema=self.ema,
                       optimizer=self.optim.state_dict(),rng=snaps,metadata=meta)
            for name,obj in (("state.pt",state),("ema_eval.pt",dict(ema=self.ema,metadata=meta))):
                with open(tmp/name,"xb") as f:
                    torch.save(obj,f)
                    f.flush()
                    os.fsync(f.fileno())
            save(tmp/"metadata.json",meta)
            sums="".join(file_sha(tmp/k)+"  "+k+"\n" for k in CHECK_FILES)
            write_bytes(tmp/"SHA256SUMS",sums.encode())
            os.rename(tmp,folder)
        if dist.is_initialized():
            dist.barrier()
        return meta

    def resume(self,folder,rank,next_slots,expected=None):
        folder=Path(folder)
        meta=validate_manifest(folder,expected)
        t=meta["step"]
        require(all(meta.get(k)==v for k,v in self.contract.items()) and not meta["paused"]
                and 0<=meta["streak"]<10 and meta["next_step"]==t+1 and meta["last_lr"]==lr(t)
                and meta["decay"]==decay(t) and meta["next_slots"]==(next_slots if self.virtual else gather(next_slots)),"resume contract")
        data=torch.load(folder/"state.pt",map_location="cpu",weights_only=True)
        require(data["metadata"]==meta and [digest_tree(s) for s in data["rng"]]==meta["rng"],
                "metadata or RNG drift")
        for key,dest in (("live",self.params),("ema",self.ema)):
            src=data[key]
            require(src.keys()==dest.keys() and digest_tensors(src)==meta[key],key+" digest")
            finite(src.values())
            with torch.no_grad():
                for name,v in src.items():
                    require(v.shape==dest[name].shape,key+" shape")
                    dest[name].copy_(v)
        opt=data["optimizer"]
        require(digest_tree(opt)==meta["optimizer"],"optimizer digest")
        want=self.optim.state_dict()["param_groups"]
        for g in want:
            g["lr"]=lr(t)
        require(opt["param_groups"]==want,"optimizer parameters")
        for st in opt["state"].values():
            require(set(st)=={"exp_avg","exp_avg_sq","step"} and 0<float(st["step"])<=t,"optimizer state")
        finite(v for st in opt["state"].values() for k,v in st.items() if k!="step")
        self.optim.load_state_dict(opt)
        self.step=t
        self.streak=meta["streak"]
        require(all(meta[k]==v for k,v in self.hashes().items()),"reload drift")
        require(len(data["rng"])==2 and len(meta["next_slots"])==2,"logical states")
        if self.virtual:
            require(rank==0,"physical virtual rank")
            self.virtual.restore(data["rng"])
            return meta
        restore_rng(data["rng"][rank],self.device)
        require(digest_tree(rng_state(self.device))==meta["rng"][rank],"rng restore")
        return meta

