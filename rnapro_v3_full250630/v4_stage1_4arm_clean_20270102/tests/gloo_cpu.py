"""Two-rank CPU integration test using the RAW Protenix head and real CE."""
import json
import os
import random
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from contracts import ROOT, RAW, RAW_SHA, file_sha, require, save, setup, sha
from host import digest_tensors
from state import Run, gather, seed_all, validate_manifest
from train_ddp import head_hash


def worker(rank,path):
    setup()
    from protenix.model.modules.head import DistogramHead
    from protenix.model.loss import DistogramLoss
    torch.set_num_threads(1)
    dist.init_process_group("gloo",rank=rank,world_size=2,init_method=(path/"init").as_uri())
    dev=torch.device("cpu")
    try:
        def fresh():
            seed_all(413,dev)
            model=torch.nn.Module()
            model.msa_module=torch.nn.Linear(3,128,bias=True)
            model.pairformer_stack=torch.nn.Linear(3,128,bias=False)
            model.register_buffer("test_frozen",torch.randn(5))
            model.distogram_head=DistogramHead()
            model.distogram_head.load_state_dict(torch.load(path/"raw_head.pt",weights_only=True),strict=True)
            return Run(model,"NATIVE","0"*64)
        run=fresh()
        initial=head_hash(run.params)
        ce=DistogramLoss()
        seed_all(357+rank,dev)
        def step(run,t,name):
            mask=torch.ones(5)
            mask[-1]=0
            y=torch.randn(5,3)*4
            inp=torch.randn(5,5,3)+float(np.random.random())+random.random()
            z=run.host.msa_module(inp)
            if rank==0:
                z=z+run.host.pairformer_stack(inp)
            rep=torch.ones(5,dtype=torch.bool)
            logits=run.host.distogram_head(z)
            loss=ce(logits=logits,true_coordinate=y,coordinate_mask=mask,rep_atom_mask=rep)
            bins,pair=ce.calculate_label(y,mask,rep)
            require(pair.sum()==16 and pair.diag().sum()==4,"CE diagonal")
            oracle=-(bins*logits.log_softmax(-1)).sum(-1)
            require(torch.allclose(loss,(oracle*pair).sum()/(16+ce.eps)),"CE reference")
            loss.backward()
            g0=head_hash(run.ema)
            g1=head_hash(run.params)
            rec=run.update(t)
            require(rec["norms"]["distogram_head"]["pre"]>0 and head_hash(run.params)!=g1,
                    "no head gradient or update")
            require(head_hash(run.ema)!=g0 and head_hash(run.params)!=head_hash(run.ema),"head EMA unchanged")
            rec.update(ce=float(loss.detach()),input=digest_tensors({"inp":inp,"gt":y}),rank=rank,
                       head=head_hash(run.params),head_ema=head_hash(run.ema))
            recs=gather(rec)
            require(recs[0]["input"]!=recs[1]["input"] and recs[0]["head"]==recs[1]["head"]
                    and recs[0]["head_ema"]==recs[1]["head_ema"],"head sync")
            return run.checkpoint(path/name,[t+1,rank],recs)
        for t in (1,2,3):
            direct=step(run,t,str(t))
        replay=fresh()
        seed_all(719,dev)
        root=file_sha(path/"2/SHA256SUMS")
        replay.resume(path/"2",rank,[3,rank],root)
        recovered=step(replay,3,"resumed")
        require(recovered==direct,"2->3 replay mismatch")
        if rank==0:
            ema=torch.load(path/"resumed/ema_eval.pt",map_location="cpu",weights_only=True)
            require(digest_tensors(ema["ema"])==direct["ema"] and ema["metadata"]==direct,
                    "eval export")
            with open(path/"2/metadata.json","ab") as f:
                f.write(b" ")
            try:
                validate_manifest(path/"2",root)
            except ValueError:
                pass
            else:
                raise ValueError("accepted changed checkpoint")
            save(ROOT/"reports"/f"gloo_{sys.flags.optimize}.json",
                 dict(initial_head=initial,step3=direct,replay_equal=True,tamper_rejected=True))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run():
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU required")
    import io
    buf=RAW.read_bytes()
    require(sha(buf)==RAW_SHA,"RAW digest")
    saved=torch.load(io.BytesIO(buf),map_location="cpu",weights_only=False)["model"]
    head={k.split("distogram_head.",1)[1]:v.clone() for k,v in saved.items()
          if k.removeprefix("module.").startswith("distogram_head.")}
    del saved,buf
    require(sum(v.numel() for v in head.values())==8256,"RAW distance head")
    with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as folder:
        path=Path(folder)
        torch.save(head,path/"raw_head.pt")
        mp.spawn(worker,args=(path,),nprocs=2,join=True)
    print("PASS gloo",flush=True)


if __name__=="__main__":
    run()
