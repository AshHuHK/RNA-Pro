"""Check existing two-node smoke/stress/resume directories on CPU. Never starts a run."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from audit_common import (ARMS, HERE, RAW, ROOT, checked, digest, finite, key, lines,
                          lock_cpu, manifests, need, output, read, sha)


def td(named):
    import torch
    h = hashlib.sha256()
    for k,t in sorted(named.items()):
        need(torch.is_tensor(t) and t.device.type=="cpu","expected CPU checkpoint tensor")
        h.update(repr((k,str(t.dtype),tuple(t.shape))).encode())
        h.update(memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def tree(obj):
    import torch
    h = hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):
            h.update(b"T"+td({"":x}).encode())
        elif isinstance(x,dict):
            h.update(b"{")
            for name in sorted(x):
                add(name)
                add(x[name])
            h.update(b"}")
        elif isinstance(x,(list,tuple)):
            h.update(b"[" if isinstance(x,list) else b"(")
            for v in x:
                add(v)
            # v4_s1_2500.1 uses distinct opening bytes but ends both containers with ].
            h.update(b"]")
        else:
            h.update(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n")
    add(obj)
    return h.hexdigest()


def checkpoint(path, contract, t):
    import torch
    names = {"metadata.json","state.pt","ema_eval.pt"}
    need(not path.is_symlink() and set(manifests(path))==names and
         {p.name for p in path.iterdir()}==names|{"SHA256SUMS"},"checkpoint inventory")
    m = read(path/"metadata.json")
    need(all(m[k]==x for k,x in contract.items()) and m["step"]==t and m["next_step"]==t+1
         and m["paused"] is False and m["last_lr"]==2.e-5*(t/100.) and m["decay"]==(1+t)/(10+t),
         "checkpoint contract")
    state = torch.load(path/"state.pt",map_location="cpu",weights_only=True,mmap=True)
    eva = torch.load(path/"ema_eval.pt",map_location="cpu",weights_only=True,mmap=True)
    need(state["metadata"]==m==eva["metadata"],"embedded metadata")
    need(td(state["live"])==m["live"] and td(state["ema"])==td(eva["ema"])==m["ema"],
         "parameter bytes")
    need(tree(state["optimizer"])==m["optimizer"] and len(m["rng"])==2 and
         [tree(r) for r in state["rng"]]==m["rng"],"optimizer or RNG bytes")
    need(len(m["next_slots"])==2 and len(m["records"])==2,"rank count")
    if contract["initial"]==read(HERE/"REAL357.json")["initial"]:
        for k in ("live","ema"):
            params=state[k]
            need(sum(t.numel() for t in params.values())==353658801+8256 and
                 all(t.dtype==torch.float32 for t in params.values()),"real model shape")
        need(all(t["cuda"] is not None for t in state["rng"]),"GPU RNG absent")
    heads = {}
    for k in ("live","ema"):
        disto = {n:v for n,v in state[k].items() if n.startswith("distogram_head.")}
        need(sum(v.numel() for v in disto.values())==8256,"distance head absent")
        heads[k] = td(disto)
    groups = state["optimizer"]["param_groups"]
    need([g["name"] for g in groups]==["host","distogram_head"], "missing optimizer group")
    for g in groups:
        need(g["lr"]==m["last_lr"] and tuple(g["betas"])==(.9,.999) and g["eps"]==1.e-8
             and g["weight_decay"]==1.e-4,"optimizer config")
    for index in groups[1]["params"]:
        v = state["optimizer"]["state"][index]
        need(v["step"].item()==t and all(torch.isfinite(v[k]).all() for k in ("exp_avg","exp_avg_sq")),
             "distance head moments")
    return m,heads


from audit_baseline import FOUR, BUNDLE
import audit_packet as packet


def advanced(s,arm):
    stats=s.get("advanced")
    if arm not in FOUR[2:]:
        need(stats is None,"unexpected extra objective")
        return 0.
    need(isinstance(stats,dict) and finite(s["native_ce"]),"missing native CE")
    if arm==FOUR[2]:
        r,p=stats["r"],stats["p"]
        need(all(finite(x) and x>=0 and int(x)==x for x in (r,p)) and bool(p)==bool(r),"interface sizes")
        m=4.*r*p/max(1.,r+p)
        f=stats["interface"]
        need(math.isclose(stats["m"],m,rel_tol=1e-6,abs_tol=1e-7) and finite(f) and
             -.000001<=f<=m/(m+32.)+1e-6 and (m or f==0.),"interface gate")
        mass=stats["ce_mass"]
        need(len(mass)==4 and all(finite(a) and 0<=a<=1 for a in mass)
             and abs(sum(mass)-1.)<1.e-6,"CE mass")
        if "grad_norm" in s:
            g=s["grad_norm"]["interface_x"]
            need(finite(g) and g>=0 and (m or g==0.),"interface gradient")
        return .5*f
    E,B,C=(stats[k] for k in ("E","B","C"))
    need(all(finite(x) and x>=0 and int(x)==x for x in (E,B,C)) and E>0 and B<=E and
         C<=s["sites"]["c1"] and s["native_ce"]==s["ce"],"RR domain counters")
    h=sum(x*x/(x*x+144.) for x in s["sigma"])/8.
    want=h*(B/(E+1.e-6))*(C/(C+32.))
    need(abs(stats["h"]-h)<1.e-6 and abs(stats["transfer"]-want)<1.e-6,"coarse transfer")
    return 0.


def row_check(r,t,arm=None):
    need(set(r["norms"])=={"host","distogram_head"} and r["lr"]==2.e-5*(t/100.) and
         r["ema_decay"]==(1+t)/(10+t) and 0<=r["streak"]<=min(t,9) and
         digest(r["head"]) and digest(r["head_ema"]),"invalid group or schedule")
    for g in r["norms"].values():
        need(finite(g["pre"]) and g["pre"]>0 and 0<g["active"]<=g["total"] and
             g["scale"]==min(1.,1./(g["pre"]+1.e-6)),"gradient clip receipt")
    for k in ("mse","sl","ce","total"):
        avg = sum(m["weight"]*m[k] for row in r["records"] for m in row)/2
        need(finite(avg) and math.isclose(avg,r["means"][k],abs_tol=1.e-12,rel_tol=1.e-12),
             "reported loss mean")
    for group in r["records"]:
        for s in group:
            need(digest(s["input_sha256"]) and (t>3 or digest(s["common_sha256"])) and
                 len(s["sigma"])==8 and all(finite(x) and x>0 for x in s["sigma"]),"forward data")
            need(all(finite(s[k]) for k in ("mse","sl","ce","total")) and
                 math.isclose(s["total"],4.*(s["mse"]+s["sl"])+.03*s["ce"]+advanced(s,arm),rel_tol=2e-6,abs_tol=2e-6),
                 "step loss")
            need(len(s["sampled_depths"])==s["n_cycle"] and
                 all(1<=v<=s["msa_rows"] for v in s["sampled_depths"]),"per-cycle depth")
            need(t>3 or all(finite(s["grad_norm"][k]) and s["grad_norm"][k]>0
                     for k in ("mse_x","sl_x","ce_head","ce_z")), "missing component gradients")


def row_test():
    from copy import deepcopy
    from audit_common import reject
    # Measured CPU fixture for component loss. All rank and timing claims below are synthetic.
    m = dict(read(ROOT/"reports/real_0.json")["micro"]["NATIVE"])
    m.update(weight=1.,sampled_depths=[1]*m["n_cycle"])
    g = dict(pre=.8,scale=1.,active=2,total=2)
    r = dict(norms={"host":g,"distogram_head":dict(g)},lr=2.e-5*(1/100.),ema_decay=2./11.,
             streak=0,head=key(0),head_ema=key(1),records=[[m],[m.copy()]],
             means={k:m[k] for k in ("mse","sl","ce","total")})
    row_check(r,1)
    for path,wrong in [
        (["lr"],1.),(["records",1,0,"sampled_depths"],[]),(["records",0,0,"grad_norm","ce_z"],0.),
        (["norms","distogram_head","scale"],.2),(["means","mse"],-1.),(["records",1,0,"sigma"],[1.])]:
        z = deepcopy(r)
        dest = z
        for s in path[:-1]:
            dest = dest[s]
        dest[path[-1]] = wrong
        reject(lambda:row_check(z,1),str(path))
    return dict(negative_cases=6,source="cpu_micro_with_synthetic_rank_fields")


def audit_run(base,node,bundle,by_rank,views,proof,world=2):
    single=world==1
    arm=node if single else ARMS[node]
    largest = max((v for i,v in views.items() if i<20000),key=lambda v:v["n_atoms"])
    def ticket(obj):
        return {k:v for k,v in obj.items() if k not in ("node","contract","phase","stop_step","resume_sha256")}
    need(base.is_dir() and not base.is_symlink(),"run root")
    info,rows = {},{}
    for name,steps in (("smoke",[1,2,3]),("replay",[3]),("stress",[1])):
        d = base/name
        obj = info[name] = read(d/"run.json")
        contract = obj["contract"]
        if single:
            need(obj["nccl"] is None and contract["schema"].endswith(".virtual2"),"virtual environment")
        need(contract["bundle"]==bundle and contract["raw"]==RAW and contract["world"]==world and
             contract["arm"]==arm and digest(contract["initial"]) and digest(contract["frozen"]),
             "init or arm mismatch")
        need(obj["phase"]==name and obj["stop_step"]==steps[-1] and
             obj["rank_count"]==world and obj["noise"]==8 and obj["diffusion_chunk"]==2 and
             obj["cycles"]==[1,2,3,4] and obj["seed"]==20270102 and obj["deterministic_algorithms"] is True
             and ticket(obj)==ticket(info["smoke"]), "runtime ticket")
        need(all(contract[k]==proof[k] for k in ("frozen","initial")), "state differs from CPU RAW")
        need(contract==info["smoke"]["contract"] and obj["node"]==info["smoke"]["node"],"route drift")
        resume = sha(base/"smoke/ckpt_step_0002/SHA256SUMS") if name=="replay" else None
        need(obj["resume_sha256"]==resume,"unexpected initialization")
        a = rows[name] = list(lines(d/"steps.jsonl"))
        need([r["step"] for r in a]==steps,"step sequence")
        for r in a:
            t = r["step"]
            need(len(r["peak_bytes"])==world and all(0<x<=(65 if single else 68)*1024**3 for x in r["peak_bytes"]) and
                 len(r["records"])==2 and r["paused"] is False,"peak, rank count or pause")
            row_check(r,t,arm)
            if single:
                packet.peak(r["peak_bytes"][0])
                need(finite(r["wall_seconds"]) and r["wall_seconds"]>0,"elapsed time")
                if name=="stress":
                    need(r["order"]==[4562,2,4562,2] and
                         r["residency"]==dict(gradient_bytes=packet.BYTES,moment_bytes=packet.BYTES),
                         "stress missing moments or buffers")
                else:
                    need(r["order"]==proof["plan"][t]["order"] and r["residency"] is None,"step order")
            for rank,group in enumerate(r["records"]):
                for s in group:
                    j=s["slot_idx"]
                    need(all(s[k]==v for k,v in proof["queue"][j].items()), "CPU prefetch mismatch")
                    if single:
                        need(s["owner"]==rank and dict(slot_idx=j,**s["sites"])==proof["sites"][j] and
                             s["slot_sha256"]==proof["slots"][j]["slot_sha256"],"physical sites or rank")
                if name=="stress":
                    need([s["slot_idx"] for s in group]==[largest["slot_idx"],2] and
                         all(s["n_cycle"]==4 and s["n_tokens"]==640 and s["weight"]==.5 and
                         s["n_atoms"]==views[s["slot_idx"]]["n_atoms"] and
                         s["selection_sha256"]==views[s["slot_idx"]]["selection_sha256"] and
                         s["sampled_depths"]==[16384]*4 and s["msa_rows"]==16384 and
                         s["stress"] is True for s in group),"stress coverage")
                    continue
                expected = by_rank[rank,t]
                need([s["slot_sha256"] for s in group]==[s["slot_sha256"] for s in expected],"wrong slots")
                for slot,s in zip(expected,group):
                    view = views[slot["slot_idx"]]
                    need(s["slot_idx"]==slot["slot_idx"] and s["n_atoms"]==view["n_atoms"] and
                         s["n_tokens"]==view["n_tokens"] and s["i8"]==view["i8"],"shape mismatch")
                    need(s["selection_sha256"]==view["selection_sha256"] and s["pdb_id"]==slot["pdb_id"]
                         and s["n_cycle"]==slot["n_cycle"] and s["msa_on"]==slot["msa_on"]
                         and s["weight"]==slot["loss_multiplier"],"micro mismatch")

    contract = info["smoke"]["contract"]
    direct = {}
    for t in (2,3):
        folder = base/"smoke"/f"ckpt_step_{t:04d}"
        need(read(folder.with_suffix(".json"))==dict(root=sha(folder/"SHA256SUMS"),step=t), "sidecar")
        m,h = direct[t] = checkpoint(folder,contract,t)
        if single:
            need(len(set(m["rng"]))==2,"missing distinct rank RNG")
        row = rows["smoke"][t-1]
        need(m["records"]==row["records"] and row["head"]==h["live"] and row["head_ema"]==h["ema"]
             and m["streak"]==row["streak"],"checkpoint log mismatch")
        need(m["next_slots"]==[[s["slot_idx"] for s in by_rank[r,t+1]] for r in (0,1)], "wrong resume cursor")
    folder = base/"replay/ckpt_step_0003"
    need(read(folder.with_suffix(".json"))==dict(root=sha(folder/"SHA256SUMS"),step=3), "replay sidecar")
    again = checkpoint(folder,contract,3)
    need(again==direct[3] and rows["replay"][0]["records"]==again[0]["records"],"replay drift")
    need(all(rows["replay"][0][k]==v for k,v in rows["smoke"][2].items() if k not in ("peak_bytes","wall_seconds")),
         "step 3 detailed replay")
    need(all(len({r[k] for r in rows["smoke"]})==3 for k in ("head","head_ema")), "stale heads")
    need(all(direct[2][1][k]!=direct[3][1][k] for k in ("live","ema")),"head did not update")
    inputs = [[s["input_sha256"] for r in row["records"] for s in r] for row in rows["smoke"]]
    common = [[s["common_sha256"],s.get("native_ce",s["ce"]),s["sigma"],s["sampled_depths"],s.get("sites")]
              for r in rows["smoke"][0]["records"] for s in r]
    ticket0=ticket(info["smoke"])
    route={"node":info["smoke"]["node"]}
    if single:
        for k in ("cpu_range","gpu_id"):
            route[k]=ticket0.pop(k)
    return dict(**route,runtime=key(ticket0),first_forward=key(common),inputs=key(inputs),
                common_contract=key({k:v for k,v in contract.items() if k!="arm"}),
                step3=key(direct[3]),peaks={k:max(max(y["peak_bytes"]) for y in v) for k,v in rows.items()})


def timed(base,arm,proof,views):
    from itertools import islice
    smoke=read(base/"smoke/run.json")
    folder=base/"train_to_0500"
    obj=read(folder/"run.json")
    need(obj==dict(smoke,phase="train",stop_step=500,resume_sha256=None),"timing launch differs from smoke")
    rows=list(islice(lines(folder/"steps.jsonl"),23))
    need([r["step"] for r in rows]==list(range(1,24)),"missing warmup or measured steps")
    trial=list(lines(base/"smoke/steps.jsonl"))
    out=[]
    for r in rows:
        t=r["step"]
        q=proof["plan"][t]
        need(r["order"]==q["order"] and len(r["peak_bytes"])==1 and len(r["records"])==2
             and r["residency"] is None and r["paused"] is False,"timed records")
        packet.peak(r["peak_bytes"][0])
        row_check(r,t,arm)
        stable=[]
        for rank,items in enumerate(r["records"]):
            wanted=[j for j in q["order"] if proof["slots"][j]["rank_owner"]==rank]
            need([x["slot_idx"] for x in items]==wanted,"timing owner order")
            for x in items:
                j=x["slot_idx"]
                v=views[j]
                s=proof["slots"][j]
                need(x["owner"]==rank and x["selection_sha256"]==v["selection_sha256"] and
                     x["weight"]==s["loss_multiplier"] and x["slot_sha256"]==s["slot_sha256"]
                     and x["n_cycle"]==s["n_cycle"] and x["msa_on"]==s["msa_on"]
                     and x["pdb_id"]==s["pdb_id"] and x["n_atoms"]==v["n_atoms"] and
                     x["n_tokens"]==v["n_tokens"] and digest(x["sites"]["site_sha256"]),"timed slot")
                stable.append([x[k] for k in ("slot_sha256","input_sha256","sites","sigma","sampled_depths")])
        if t<=3:
            need(all(r[k]==v for k,v in trial[t-1].items() if k not in ("wall_seconds","peak_bytes")),
                 "warmup differs from RAW smoke")
            continue
        out.append(dict(step=t,input=key(stable),tape=q["tape"],wall_seconds=r["wall_seconds"],
                        peak_bytes=r["peak_bytes"][0]))
    return out


def run(roots,bundle,world=2,smoke_only=False):
    from audit_baseline import verify
    lock_cpu()
    checked(ROOT/"SHA256SUMS",bundle)
    manifests(ROOT)
    manifests(HERE)
    pins=verify(legacy=world==2)
    tape=read(ROOT/"data_v4_2500/schedule.json")
    slots=tape["slots"]+tape["onehop_slots"]
    by_rank={(r,t):[q for q in slots if q["rank_owner"]==r and q["step"]==t]
             for r in (0,1) for t in range(1,5)}
    views={v["slot_idx"]:v for v in lines(ROOT/"data_v4_2500/crop_replay.jsonl")}
    proof=read(ROOT/"reports/real_0.json")
    proof["queue"]={m["slot_idx"]:m for m in read(ROOT/"reports/prefetch_0.json")}
    need(len(proof["queue"])==27,"prefetch proof coverage")
    single=world==1
    arms=FOUR if single else ("A","D")
    need(set(roots)==set(arms) and len({p.resolve() for p in roots.values()})==len(arms),"duplicate runs")
    if single:
        need(bundle!=BUNDLE,"four-arm bundle required")
        proof["sites"]={m["slot_idx"]:m for m in read(ROOT/"reports/sites_0.json")}
        need(proof["sites"].keys()==proof["queue"].keys(),"missing site receipts")
        proof["slots"]=slots
        proof["plan"]=packet.plan(slots)
        need(max((v for i,v in views.items() if i<20000),key=lambda v:v["n_atoms"])["slot_idx"]==4562,
             "maximum stress slot")
    else:
        need(bundle==BUNDLE,"old two-rank receipts require §357")
    out={k:audit_run(roots[k],k,bundle,by_rank,views,proof,world) for k in arms}
    need(all(len({x[k] for x in out.values()})==1 for k in
             ("first_forward","inputs","common_contract","runtime")),"cross-arm mismatch")
    timing=None
    if single:
        packet.placement(out)
        if not smoke_only:
            observations={arm:timed(roots[arm],arm,proof,views) for arm in arms}
            timing=packet.timings(observations,proof["plan"])
    else:
        need(out["A"]["node"]!=out["D"]["node"],"identical node")
    status="SMOKE_TIMING_PASS" if timing else ("SMOKE_PASS_TIMING_PENDING" if single else "SMOKE_RECEIPTS_PASS")
    return dict(nodes=out,bundle=bundle,status=status,world_size=world,paired=timing,
                data=pins["identity"],launch_authorized=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package-sha256",required=True)
    p.add_argument("--world_size","--world-size",type=int,choices=(1,2),default=1)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--smoke-only",action="store_true",help="Do not pass timing without 20 post-warmup steps")
    a=p.parse_args()
    labels=FOUR if a.world_size==1 else ("A","D")
    need(len(a.runs)==len(labels),"supply run directories in signed numeric arm order")
    output(None,run(dict(zip(labels,a.runs)),a.package_sha256,a.world_size,a.smoke_only))

