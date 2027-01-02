"""Directory-reader integration test. Toy states and synthetic metrics, confined to a temporary directory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from audit_common import need,key,read,ROOT,lines,sha,reject
from audit_baseline import FOUR
from audit_virtual import make,act
from audit_runs import audit_run, timed, td
from audit_packet import plan,placement,timings,BYTES


def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False))


def exercise(slots,views):
    import state
    bundle=key("test-only")
    data=ROOT/"reports"
    proof=dict(slots=slots,plan=plan(slots))
    for k,name in (("queue","prefetch"),("sites","sites")):
        proof[k]={v["slot_idx"]:v for v in read(data/f"{name}_0.json")}
    by={(r,t):[slots[j] for j in proof["plan"][t]["order"] if slots[j]["rank_owner"]==r]
        for t in range(1,5) for r in (0,1)}
    example=read(data/"four_real_0.json")["micro"]
    routes={}
    duration={}
    with TemporaryDirectory(prefix="synthetic-fixtures-") as root:
        for idx,arm in enumerate(FOUR):
            base=Path(root)/arm
            run=make(arm)
            bundle=run.contract["bundle"]
            proof.update({k:run.contract[k] for k in ("initial","frozen")})
            snaps=[]
            for j in range(2):
                state.seed_all(100+j,run.device)
                snaps.append(state.rng_state(run.device))
            run.virtual.restore(snaps)
            def cursor(t):
                return proof["plan"][t]["next_slots"]
            def record(j,rank,stress):
                s=slots[j]
                row=deepcopy(example[arm])
                if j in proof["queue"]:
                    row.update(proof["queue"][j])
                    row["sites"]={k:v for k,v in proof["sites"][j].items() if k!="slot_idx"}
                else:
                    for k in ("slot_idx","pdb_id","msa_on"):
                        row[k]=s[k]
                    for k in ("n_tokens","n_atoms","i8","selection_sha256"):
                        row[k]=views[j][k]
                    row.update(sites=dict(c1=0,site_sha256=key(j)),input_sha256=key(["sample",j]))
                row.update(slot_sha256=s["slot_sha256"],owner=rank,n_cycle=s["n_cycle"],
                           sampled_depths=[1]*s["n_cycle"],weight=s["loss_multiplier"])
                if stress:
                    row.update(n_cycle=4,sampled_depths=[16384]*4,stress=True,weight=.5)
                return row
            def head(d):
                return td({k:v.detach() for k,v in d.items() if k.startswith("distogram_head.")})
            def step(model,t,stress=False):
                order=[4562,2,4562,2] if stress else proof["plan"][t]["order"]
                rec=[[],[]]
                for q,j in enumerate(order):
                    rank=q//2 if stress else slots[j]["rank_owner"]
                    rec[rank].append(record(j,rank,stress))
                    model.virtual.enter(rank)
                    act(model.host,rank,rec[rank][-1]["weight"])
                    model.virtual.leave(rank)
                stats=model.update(t)
                means={k:sum(z["weight"]*z[k] for row in rec for z in row)/2
                       for k in ("mse","sl","ce","total")}
                return dict(**stats,means=means,order=order,records=rec,wall_seconds=10.+idx*.1,
                            peak_bytes=[1024],head=head(model.params),head_ema=head(model.ema),
                            residency=dict(moment_bytes=BYTES,gradient_bytes=BYTES) if stress else None)
            def folder(name,phase,t,ck=None):
                d=base/name
                d.mkdir(parents=True)
                data=dict(contract=run.contract,phase=phase,node=f"test{idx//2}",stop_step=t,
                          resume_sha256=ck,gpu_id=idx%2,cpu_range=("0-31","32-63")[idx%2],
                          rank_count=1,nccl=None,noise=8,diffusion_chunk=2,cycles=[1,2,3,4],
                          seed=20270102,deterministic_algorithms=True)
                write(d/"run.json",data)
                return d
            def save(d,model,row):
                t=row["step"]
                dest=d/f"ckpt_step_{t:04d}"
                model.checkpoint(dest,cursor(t+1),row["records"])
                write(dest.with_suffix(".json"),dict(root=sha(dest/"SHA256SUMS"),step=t))
            def log(d,rows):
                (d/"steps.jsonl").write_text("".join(json.dumps(u,allow_nan=False)+"\n" for u in rows))
            d=folder("smoke","smoke",3)
            rows=[]
            for t in (1,2,3):
                rows.append(step(run,t))
                if t>1:
                    save(d,run,rows[-1])
            log(d,rows)
            src=d/"ckpt_step_0002"
            ck=sha(src/"SHA256SUMS")
            b=make(arm)
            b.resume(src,0,cursor(3),ck)
            replay=folder("replay","replay",3,ck)
            again=step(b,3)
            again["wall_seconds"]+=1.
            save(replay,b,again)
            log(replay,[again])
            log(folder("stress","stress",1),[step(make(arm),1,True)])
            train=folder("train_to_0500","train",500)
            rows.extend(step(run,t) for t in range(4,24))
            log(train,rows)
            routes[arm]=audit_run(base,arm,bundle,by,views,proof,1)
            duration[arm]=timed(base,arm,proof,views)
            bad=deepcopy(rows)
            bad[6]["records"][0][0]["weight"]*=.5
            log(train,bad)
            reject(lambda:timed(base,arm,proof,views),"changed timing weight")
            again["head_ema"]=key("replay tamper")
            log(replay,[again])
            reject(lambda:audit_run(base,arm,bundle,by,views,proof,1),"replay head mismatch")
    placement(routes)
    ratios=timings(duration,proof["plan"])["ratios"]
    need(all(abs(ratios[k]-(1+.01*j))<1e-12 for j,k in enumerate(FOUR)),"paired test window")
    need(len({x["first_forward"] for x in routes.values()})==1,"first forward")
    return dict(synthetic=True,arms=len(routes),checks=8,paired_steps=20)


if __name__=="__main__":
    import sys
    from audit_common import lock_cpu
    lock_cpu()
    sys.path.insert(0,str(ROOT))
    import contracts
    contracts.setup()
    import torch
    torch.set_num_threads(1)
    src=ROOT/"data_v4_2500"
    t=read(src/"schedule.json")
    print(exercise(t["slots"]+t["onehop_slots"],{q["slot_idx"]:q for q in lines(src/"crop_replay.jsonl")}))

