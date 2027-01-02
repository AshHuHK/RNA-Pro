"""Build or independently reproduce the crop receipts from pinned CPU inputs."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import traceback

import numpy as np
import torch
from build_schedule import verify
from contracts import DATA, F, ROOT, canon, pinned, require, rows, save, sha, sources, write_bytes
from crop_safe import Sampler, digest, interface, load_bio

def legacy_check(assembly,sampler,old):
    import v2_dataset
    z=[]
    if not sampler.orig:
        return z
    for s in old:
        tag=s["slot_seed_tag"]
        n=int(sha((tag+"|cpu_crop").encode())[:8],16)
        torch.random.default_generator.manual_seed(n)
        np.random.seed(n)
        random.seed(n)
        view=v2_dataset.crop_bioassembly_v2(assembly,domain="MIXED",crop_size=512,full_max_tokens=512,
                                            crop_seed_tag=tag+"|crop",training=True,rnp_interface_safe_crop=True)
        require(digest(view["selected_token_indices"])==OLD_HASH[s["slot_idx"]],"legacy index")
        if len(interface(view["atom_array"])[0]):
            continue
        ref=s["reference"]
        if not int(ref["has_rna"]):
            ref=GROUP[s["pdb_id"]][0]["reference"]
        sl=dict(s,stream="main",crop_size=512,full_max_tokens=512,crop_seed=n,reference=ref)
        fixed=sampler.draw(sl)
        require(fixed["i8"]>0,"legacy i8")
        z.append([sl["slot_idx"], fixed["selection_sha256"],fixed["i8"]])
    return z


def one(k):
    try:
        assembly=load_bio(SRC[k])
        sampler=Sampler(assembly)
        res=[sampler.draw(s) for s in GROUP[k]]
        old=legacy_check(assembly,sampler,OLD[k]) if k in OLD else []
        return k,res,old,None
    except Exception:
        return k,[],[],traceback.format_exc()[-1000:]


def run(args):
    global SRC,GROUP,OLD,OLD_HASH
    require(not os.getenv("CUDA_VISIBLE_DEVICES") and 1<=args.workers<=64,"CPU only")
    torch.set_num_threads(1)
    SRC=sources()
    tape,_=verify()
    GROUP=defaultdict(list)
    for s in tape["slots"]+tape["onehop_slots"]:
        GROUP[s["pdb_id"]].append(s)
    OLD=defaultdict(list)
    for s in json.loads(pinned(F/"schedule.json"))["slots"]:
        if s["domain"]=="MIXED" and s["n_tokens"]>512:
            OLD[s["pdb_id"]].append(s)
    OLD_HASH={v["slot_idx"]:v["selection_sha256"] for v in rows(F/"crop_replay.jsonl") if v["domain"]=="MIXED"}
    import v2_dataset  # regression fixture for old 512 only, never builds prior features
    keys=list(GROUP)
    random.Random(357).shuffle(keys)
    pool=mp.get_context("fork").Pool(args.workers)
    views=[]; legacy=[]; errors={}
    for j,(k,res,old,err) in enumerate(pool.imap_unordered(one,keys,chunksize=1),1):
        if err:
            errors[k]=err
            if len(errors)<12:
                print(k,err,flush=True)
        views.extend(res)
        legacy.extend(old)
        if j%250==0:
            print(datetime.now().isoformat(),j,len(views),len(legacy),len(errors),flush=True)
    pool.close()
    pool.join()
    if errors:
        save(ROOT/"reports"/("replay_fail_"+str(sys.flags.optimize)+".json"),errors)
        raise ValueError(f"{len(errors)} replay errors")
    views.sort(key=lambda v:v["slot_idx"])
    legacy.sort()
    require([v["slot_idx"] for v in views]==list(range(21874)), "coverage")
    require(len(legacy)==len({x[0] for x in legacy})==395 and min(x[2] for x in legacy)>0, "legacy MIXED")
    packed=b"".join(canon(v)+b"\n" for v in views)
    data={"slots":len(views),"new_view_hash":sha(packed),"legacy_395":len(legacy),
          "legacy_hash":sha(canon(legacy)),"legacy_min_repaired_i8":min(x[2] for x in legacy),
          "methods":dict(Counter(v["method"] for v in views)), "domains":{}}
    for d in ("RNA","RNP","MIXED","ONEHOP_RBP"):
        rows_d=[v for v in views if v["domain"]==d]
        data["domains"][d]=dict(slots=len(rows_d),with_i8=sum(v["orig_i8"]>0 for v in rows_d),
                interface_lost=sum(v["orig_i8"]>0 and v["i8"]==0 for v in rows_d),
                refs_missing=sum(not v["reference_present"] for v in rows_d),
                fallback=dict(Counter(v["fallback_reason"] for v in rows_d if v["fallback_reason"])),
                max_atoms=max(v["n_atoms"] for v in rows_d),max_tokens=max(v["n_tokens"] for v in rows_d))
        if d in ("RNP","MIXED"):
            require(data["domains"][d]["interface_lost"]==0, "lost i8")
    if args.check:
        require((DATA/"crop_replay.jsonl").read_bytes()==packed,"CPU crop divergence")
        require((DATA/"legacy395.json").read_bytes()==canon(legacy)+b"\n","legacy divergence")
    else:
        write_bytes(DATA/"crop_replay.jsonl",packed)
        save(DATA/"legacy395.json",legacy)
    save(ROOT/"reports"/("crops_"+str(sys.flags.optimize)+".json"),data)
    print(data,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=36)
    p.add_argument("--check",action="store_true")
    run(p.parse_args())

