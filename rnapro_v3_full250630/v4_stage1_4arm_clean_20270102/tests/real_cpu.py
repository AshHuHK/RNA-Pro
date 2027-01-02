"""Exercise RAW host and actual positive-roster features without CUDA."""
import gc
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from contracts import ARMS, DATA, ROOT, SEED, require, save
from host import build, digest_tensors, frozen_digest, groups, trainable
from prefetch_v4 import build_sample,start_worker
from state import seed_all
from train_ddp import micro


def run():
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="","only CPU")
    device=torch.device("cpu")
    seed_all(SEED,device)
    torch.set_num_threads(2)
    host,ce=build(device)
    freeze=frozen_digest(host)
    out=dict(frozen=freeze,initial=digest_tensors(trainable(host)),
             groups={g["name"]:sum(p.numel() for p in g["params"]) for g in groups(host)},
             msa=host.msa_module.msa_configs,probe=[],micro={})
    print("host",out,flush=True)
    tape=json.loads((DATA/"schedule.json").read_bytes())
    slots=tape["slots"]+tape["onehop_slots"]
    views=(DATA/"crop_replay.jsonl").read_bytes().splitlines()
    start_worker(ROOT/"runtime"/f"feature{sys.flags.optimize}")
    for idx in (10534,5,2,82,20000):
        slot=slots[idx]
        sample=build_sample(slot,json.loads(views[idx]))
        f=sample["ifd"]
        meta=sample["meta"]
        print("feature",meta,flush=True)
        require(torch.equal(f["msa"][0],f["v4_true_query"]),"real query")
        if not slot["msa_on"] and slot["stream"]=="main":
            nr=len(f["token_index"])
            r=torch.zeros(nr,dtype=torch.bool)
            r[f["atom_to_token_idx"][f["is_rna"].bool()].long()]=True
            require(bool(r.any()) and (f["msa"][:,r]==f["v4_true_query"][r]).all()
                and f["has_deletion"][:,r].sum()==0 and f["deletion_value"][:,r].sum()==0
                and f["deletion_mean"][r].sum()==0 and
                torch.equal(f["profile"][r],torch.nn.functional.one_hot(f["v4_true_query"][r].long(),32).float()),
                "real RNA dropout")
        out["probe"].append(meta)
        if idx==10534:
            torch.set_num_threads(2)
            for arm in ARMS:
                host.zero_grad(set_to_none=True)
                rec=micro(host,ce,device,arm,slot,sample,True)
                rec["head_grad"]=float(torch.linalg.vector_norm(torch.stack([
                    p.grad.norm() for p in host.distogram_head.parameters()])))
                require(rec["head_grad"]>0 and rec["grad_norm"]["ce_z"]>0 and
                        all(p.grad is None for p in host.parameters() if not p.requires_grad),"real backward")
                out["micro"][arm]=rec
                print(arm,rec,flush=True)
                host.zero_grad(set_to_none=True)
                gc.collect()
            require(out["micro"]["NATIVE"]["common_sha256"]==out["micro"]["BALANCED"]["common_sha256"],
                    "different first forward")
    require(frozen_digest(host)==freeze,"frozen drift")
    require(out["probe"][2]["templates"]>0 and out["probe"][2]["msa_rows"]==16384,"MSA/template probe")
    base=json.loads((ROOT/"reports"/f"real_{sys.flags.optimize}.json").read_bytes())
    filtered=dict(out,micro={arm:out["micro"][arm] for arm in ARMS[:2]})
    require(filtered==base,"§357 real forward/backward changed")
    require(len({m["common_sha256"] for m in out["micro"].values()})==1,"common forward")
    save(ROOT/"reports"/f"four_real_{sys.flags.optimize}.json",out)
    print("PASS real")


if __name__=="__main__":
    run()
