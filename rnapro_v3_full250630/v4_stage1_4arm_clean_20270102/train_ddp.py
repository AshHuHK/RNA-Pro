"""V4 Stage 1 dual rank entry. No implicit resume, skip or hardware release."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.spatial.transform import Rotation
import torch
import torch.distributed as dist

from contracts import (ARMS, ROOT, SEED, canon, file_sha, require, save, setup, sha)
from host import build, digest_tensors, frozen_digest, trunk
from loss_stream import losses,distance_loss
from prefetch_v4 import samples
from state import Run, gather, seed_all, stress_residency

MAX_RESERVED=65*1024**3


class Noise:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed^0xa5a5a5a5)

    def __call__(self,size,device):
        n=math.prod(size)
        require(n==8,"diffusion count")
        u=(np.arange(n)+self.rng.uniform(1.e-6,1.-1.e-6,size=n))/n
        self.rng.shuffle(u)
        return torch.from_numpy((16.*np.exp(-1.2+1.5*ndtri(u))).astype("f4")).reshape(size).to(device)


def move(x,device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x,dict):
        return {k:move(v,device) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return type(x)(move(v,device) for v in x)
    return x


def diffuse(host,ifd,inp,s,z,gt,mask,seed):
    import protenix.model.utils as utils
    from protenix.model.generator import sample_diffusion_training
    module=host.diffusion_module
    pair=module.diffusion_conditioning.prepare_cache(ifd["relp"],z,False)
    names=("ref_pos","ref_charge","ref_mask","ref_element","ref_atom_name_chars","atom_to_token_idx",
           "d_lm","v_lm","pad_info")
    p_lm,c_l=module.atom_attention_encoder.prepare_cache(
        **{key:ifd[key] for key in names},r_l=True,z=pair,inplace_safe=False)
    seed_all(seed,gt.device)
    rng=np.random.default_rng(seed^0x5a5a5a5a)
    def rotation(N_sample=1):
        return torch.from_numpy(Rotation.random(num=N_sample,random_state=rng).as_matrix()).float()
    old=utils.uniform_random_rotation
    utils.uniform_random_rotation=rotation
    try:
        return sample_diffusion_training(noise_sampler=Noise(seed),denoise_net=module,
            label_dict={"coordinate":gt,"coordinate_mask":mask},input_feature_dict=ifd,
            s_inputs=inp,s_trunk=s,z_trunk=None,pair_z=pair,p_lm=p_lm,c_l=c_l,
            N_sample=8,diffusion_chunk_size=2,use_conditioning=True,enable_efficient_fusion=False)
    finally:
        utils.uniform_random_rotation=old


def component_norm(loss,inputs):
    grad=torch.autograd.grad(loss,inputs,retain_graph=True)
    norm=float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grad])))
    require(math.isfinite(norm),"invalid component gradient")
    return norm


def micro(host,disto,device,arm,slot,sample,detail):
    gt,mask=sample["gt"].to(device),sample["mask"].to(device)
    seed_all(slot["trunk_seed"],device)
    ifd,inp,s,z=trunk(host,move(sample["ifd"],device),slot["n_cycle"])
    rep=ifd["distogram_rep_atom_mask"].bool()
    require(int(rep.sum())==len(z) and bool(mask[rep].any()),"missing representatives")
    with torch.autocast(device_type=device.type,enabled=False):
        logits=host.distogram_head(z.float())
        ce,ce1,mass=distance_loss(arm,disto,logits,gt,mask,rep,ifd)
        require(ce.requires_grad and torch.isfinite(ce),"invalid CE")
        aug,x,sigma=diffuse(host,ifd,inp,s,z,gt,mask,slot["diff_seed"])
        stats={}
        physical=move(sample["physical"],device) if arm in ARMS[2:] else None
        total,(mse,sl,ce)=losses(arm,x,gt,sigma,mask,ifd,ce,slot["stream"]=="onehop",physical,stats)
    w=slot["loss_multiplier"]
    rec=dict(**sample["meta"],sampled_depths=list(ifd["_v4_depths"]),n_cycle=slot["n_cycle"],slot_sha256=slot["slot_sha256"],
             sigma=sigma.detach().cpu().tolist(),ce=float(ce.detach()),mse=float(mse.detach()),
             sl=float(sl.detach()),total=float(total.detach()),weight=w)
    if stats:
        rec["advanced"]={k:float(v.detach()) for k,v in stats.items()}
        rec["native_ce"]=float(ce1.detach())
        if mass is not None:
            rec["advanced"]["ce_mass"]=mass.cpu().tolist()
    if detail:
        rec["common_sha256"]=digest_tensors(dict(aug=aug,x=x,sigma=sigma,logits=logits,z=z,s=s))
        rec["grad_norm"]=dict(mse_x=component_norm(w*4*mse,(x,)),sl_x=component_norm(w*4*sl,(x,)),
                              ce_head=component_norm(w*.03*ce,tuple(host.distogram_head.parameters())),
                              ce_z=component_norm(w*.03*ce,(z,)))
        if "interface" in stats:
            rec["grad_norm"]["interface_x"]=component_norm(w*.5*stats["interface"],(x,))
    (w*total).backward()
    return rec


def sequence(tape,rank):
    out=[[] for _ in range(2502)]
    for slot in tape["slots"]+tape["onehop_slots"]:
        if slot["rank_owner"]==rank:
            out[slot["step"]].append(slot)
    for group in out[1:-1]:
        require([s["local_mi"] for s in group]==list(range(len(group))) and
                len(group) in (4,5) and abs(sum(s["loss_multiplier"] for s in group)-1.)<1.e-12,
                "local order/weight")
    return out


def virtual_sequence(tape):
    a,b=sequence(tape,0),sequence(tape,1)
    result=[x[:4]+y[:4]+x[4:]+y[4:] for x,y in zip(a,b)]
    for row in result[1:-1]:
        owners=[s["rank_owner"] for s in row]
        require(owners in ([0]*4+[1]*4,[0]*4+[1]*4+[0,1]),"virtual slot order")
        require(len({m["slot_idx"] for m in row})==len(row),"slot reuse")
    return result


def virtual_cursor(row):
    return [[s["slot_idx"] for s in row if s["rank_owner"]==r] for r in (0,1)]


def head_hash(named):
    return digest_tensors({k:v for k,v in named.items() if k.startswith("distogram_head.")})



def stress_micro(host,ce,device,arm,slot,sample):
    """Hardware probe only. Never write these views into a training checkpoint."""
    from protenix.model.modules import pairformer as pf
    f=sample["ifd"]
    n=len(f["msa"])
    require(sample["meta"]["n_tokens"]==640 and n==16384,"stress shape")
    orig=pf.sample_msa_feature_dict_random_without_replacement
    lengths=[]
    def full(**kwargs):
        kwargs["lower_bound"]=16384
        result=orig(**kwargs)
        lengths.append(len(result["msa"]))
        return result
    pf.sample_msa_feature_dict_random_without_replacement=full
    try:
        rec=micro(host,ce,device,arm,dict(slot,n_cycle=4,loss_multiplier=.5),sample,True)
    finally:
        pf.sample_msa_feature_dict_random_without_replacement=orig
    require(lengths==[16384]*4,"max-depth enforcement")
    return dict(rec,stress=True,msa_rows=16384,source_rows=n,sampled_depths=lengths)


def config(args):
    require(1<=args.stop_step<=2500,"stop_step outside the 2500 schedule")
    if args.world_size==1:
        require(args.gpu_id in (0,1) and args.cpu_range and
                os.getenv("CUDA_VISIBLE_DEVICES")==str(args.gpu_id) and
                not any(k in os.environ for k in ("RANK","LOCAL_RANK","WORLD_SIZE","LOCAL_WORLD_SIZE")),
                "one isolated process required")
        lo,hi=map(int,args.cpu_range.split("-"))
        require(0<=lo<=hi and set(os.sched_getaffinity(0))==set(range(lo,hi+1)),"CPU affinity")
    else:
        require(os.getenv("CUDA_VISIBLE_DEVICES")=="0,1" and os.getenv("WORLD_SIZE")=="2" and
                os.getenv("LOCAL_WORLD_SIZE")=="2" and args.gpu_id is None and args.cpu_range is None
                and args.arm in ARMS[:2],"two local ranks only")
    require(os.getenv("PYTHONHASHSEED")=="0" and os.getenv("CUBLAS_WORKSPACE_CONFIG")==":4096:8",
            "use launch_v4.sh")
    phase="stress" if args.stress else ("smoke" if args.stop_step<=3 else "train")
    if phase=="stress":
        require(args.stop_step==1 and args.resume is None,"stress never resumes")
    if phase=="smoke" and args.resume:
        require(args.stop_step==3,"replay stops at 3")
        phase="replay"
    if phase=="train":
        require(args.stop_step in (500,1000,2500),"formal gate")
    release="TRAIN" if phase=="train" else "SMOKE"
    require(os.getenv("V4_HUB_RELEASE")==release,"no Hub release for this phase")
    bundle=os.environ["V4_SHA256"]
    require(len(bundle)==64 and file_sha(ROOT/"SHA256SUMS")==bundle,"bundle pin")
    parent=ROOT/"runtime"/bundle
    if args.world_size==1:
        parent=parent/"single"
    root=parent/args.arm
    require(parent.resolve()==parent and root.resolve()==root,"output path")
    out=root/(phase if phase!="train" else f"train_to_{args.stop_step:04d}")
    if phase=="train" and args.resume and out.exists():
        out=out.with_name(out.name+"_from_"+sha(str(args.resume.absolute()).encode())[:12])
    require(not out.exists(),"choose a fresh output; never overwrite")
    if args.resume:
        require(args.resume.resolve().is_relative_to(root) and
                args.resume.resolve()==args.resume.absolute(),"resume outside arm")
        require(args.resume.name.startswith("ckpt_step_"),"checkpoint name")
        if phase=="replay":
            require(args.resume.resolve()==root/"smoke"/"ckpt_step_0002","smoke replay source")
        elif phase=="train":
            require(args.resume.parent.name.startswith("train_to_"),"cannot promote smoke")
    elif phase=="train":
        require(args.stop_step==500,"start formal run at gate 500 from RAW")
    require(not (parent/"PAUSE.json").exists(),"shared pause")
    return phase,bundle,parent,out


def current_ticket(args):
    import socket
    return dict(node=socket.gethostname(),device_type=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                nccl=list(torch.cuda.nccl.version()) if args.world_size==2 else None,
                gpu_id=args.gpu_id,cpu_range=args.cpu_range,python=sys.version.split()[0],
                torch=str(torch.__version__),rank_count=args.world_size,noise=8,diffusion_chunk=2,
                cycles=[1,2,3,4],seed=SEED,deterministic_algorithms=True)


def main():
    from preflight import common_ticket, compare, compare_four, verified
    p=argparse.ArgumentParser()
    p.add_argument("--world_size",type=int,choices=(1,2),default=2)
    p.add_argument("--gpu_id",type=int,choices=(0,1))
    p.add_argument("--cpu_range")
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--stop_step",type=int,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--stress",action="store_true")
    args=p.parse_args()
    phase,bundle,parent,out=config(args)
    setup()
    tape,views,proof=verified(bundle)
    single=args.world_size==1
    if phase=="train":
        if single:
            compare_four(parent,bundle)
        else:
            compare(parent/"NATIVE",parent/"BALANCED",bundle)
    rank=0 if single else int(os.environ["LOCAL_RANK"])
    require(single or (rank in (0,1) and int(os.environ["RANK"])==rank),"local ranks")
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True)
    device=torch.device("cuda",rank)
    if not single:
        dist.init_process_group("nccl",timeout=timedelta(minutes=60))
    pause=parent/"PAUSE.json"
    batches=None
    try:
        seed_all(SEED,device)
        h,ce=build(device)
        run=Run(h,args.arm,bundle,args.world_size)
        require(run.contract["frozen"]==proof["frozen"] and run.contract["initial"]==proof["initial"],
                "RAW tensors changed")
        plan=virtual_sequence(tape) if single else sequence(tape,rank)
        def cursor(t):
            if single:
                return virtual_cursor(plan[t])
            return [s["slot_idx"] for s in plan[t]]
        ck=None
        if args.resume:
            ck=file_sha(args.resume/"SHA256SUMS")
            t=int(args.resume.name.removeprefix("ckpt_step_"))
            require(1<=t<args.stop_step,"resume boundary")
            sidecar=args.resume.parent/(args.resume.name+".json")
            require(json.loads(sidecar.read_bytes())==dict(root=ck,step=t),"checkpoint receipt mismatch")
            if phase=="train":
                require((args.stop_step==500 and t<500) or (args.stop_step==1000 and 500<=t<1000)
                        or (args.stop_step==2500 and 1000<=t<2500),"missed formal gate")
            require(run.resume(args.resume,rank,cursor(t+1),ck)["step"]==t,"step mismatch")
        ticket=current_ticket(args)
        run.verify_ranks(ticket)
        if phase=="train":
            prior=json.loads((parent/args.arm/"smoke"/"run.json").read_bytes())
            require(all(prior[k]==ticket[k] for k in ("node","gpu_id","cpu_range")) and
                    common_ticket(prior)==common_ticket(dict(**ticket,contract=run.contract)),
                    "formal environment changed")
        if rank==0:
            out.mkdir(parents=True,exist_ok=False)
            save(out/"run.json",dict(**ticket,contract=run.contract,phase=phase,stop_step=args.stop_step,
                                     resume_sha256=ck))
        if not single:
            dist.barrier()
        residency=None
        if phase=="stress":
            residency=stress_residency(run)
            largest=max(views[:20000],key=lambda v:v["n_atoms"])
            require(largest["n_tokens"]==640 and views[2]["n_tokens"]==640,"stress indices")
            require(largest["slot_idx"]==4562,"stress slot")
            plan[1]=[tape["slots"][i] for _ in range(2 if single else 1) for i in (4562,2)]
        queue=(slot for row in plan[run.step+1:args.stop_step+1] for slot in row)
        batches=samples(queue,views,out/"workers"/str(rank),workers=3)
        for t in range(run.step+1,args.stop_step+1):
            require(not pause.exists(),"shared pause requested")
            started=time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            local=[[],[]] if single else []
            old_live=head_hash(run.params)
            old_ema=head_hash(run.ema)
            for mi,want in enumerate(plan[t]):
                slot,sample=next(batches)
                require(want==slot,"rank queue order")
                if t<=3:
                    require(sample["meta"]==proof["queue"][slot["slot_idx"]],"CPU prefetch drift")
                    require(dict(slot_idx=slot["slot_idx"],**sample["site_audit"])==
                            proof["sites"][slot["slot_idx"]],"physical audit drift")
                owner=(mi//2 if phase=="stress" else slot["rank_owner"]) if single else rank
                if single:
                    run.virtual.enter(owner)
                if phase=="stress":
                    rec=stress_micro(h,ce,device,args.arm,slot,sample)
                else:
                    rec=micro(h,ce,device,args.arm,slot,sample,t<=3)
                rec["owner"]=owner
                rec["sites"]=sample["site_audit"]
                if single:
                    run.virtual.leave(owner)
                    local[owner].append(rec)
                else:
                    local.append(rec)
                del sample
            records=local if single else gather(local)
            require(not pause.exists(),"other arm paused")
            stats=run.update(t)
            if run.paused and rank==0:
                save(pause,dict(arm=args.arm,reason="10 consecutive host norms >10",step=t))
            new_live=head_hash(run.params)
            new_ema=head_hash(run.ema)
            require(old_live!=new_live and old_ema!=new_ema,"distance head did not update")
            run.verify_ranks([new_live,new_ema,stats])
            if t<=3:
                require(frozen_digest(h)==run.contract["frozen"],"early frozen drift")
            peaks=gather(torch.cuda.max_memory_reserved(device))
            require(max(peaks)<=MAX_RESERVED,"reserved >65 GiB")
            summary={k:sum(m["weight"]*m[k] for row in records for m in row)/2
                     for k in ("mse","sl","ce","total")}
            if rank==0:
                row=dict(**stats,head=new_live,head_ema=new_ema,peak_bytes=peaks,
                         means=summary,records=records,residency=residency,
                         wall_seconds=time.monotonic()-started,
                         order=[s["slot_idx"] for s in plan[t]])
                with open(out/"steps.jsonl","ab") as f:
                    f.write(canon(row)+b"\n")
                    f.flush()
                    os.fsync(f.fileno())
                print(t,summary,stats["norms"],peaks,flush=True)
            if phase!="stress" and (t%250==0 or t==args.stop_step or run.paused or
                                    (phase=="smoke" and t==2)):
                folder=out/f"ckpt_step_{t:04d}"
                run.checkpoint(folder,cursor(t+1),records)
                if rank==0:
                    root_sha=file_sha(folder/"SHA256SUMS")
                    save(out/(folder.name+".json"),dict(root=root_sha,step=t))
                    print("checkpoint",folder.name,root_sha,flush=True)
            if run.paused:
                raise RuntimeError("both arms paused for review")
        require(next(batches,None) is None,"extra slot")
        if not single:
            dist.barrier()
    except BaseException as err:
        if phase=="train" and not pause.exists():
            save(pause,dict(arm=args.arm,rank=rank,reason=type(err).__name__))
        raise
    finally:
        try:
            if batches is not None:
                batches.close()
        finally:
            if not single:
                dist.destroy_process_group()


if __name__=="__main__":
    main()
