"""Offline verification and post-smoke comparison. Execute before allocating GPUs."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from importlib import metadata
import json
import os
import platform
from pathlib import Path
import sys

from contracts import (ALLOC_SHA, ARMS, DATA, ROOT, P3, RAW, RAW_SHA, PINS, V1, canon,
                       file_sha, require, save, sha, write_bytes)


def owned():
    def walk(folder):
        for p in sorted(folder.iterdir()):
            if p.parent==ROOT and p.name in {"codex2_audit","runtime","SHA256SUMS",".git"}:
                continue
            require(not p.is_symlink(),"unexpected link")
            if p.is_dir():
                yield from walk(p)
            elif p.is_file():
                yield p
    return list(walk(ROOT))


def scan():
    names=sorted(p for p in owned() if p.suffix==".py")
    require(len(names)>6,"source count")
    for p in names:
        tree=ast.parse(p.read_text(),str(p))
        require(not any(isinstance(n,ast.Assert) for n in ast.walk(tree)),"assert "+p.name)
        for level in (0,1):
            compile(tree,str(p),"exec",optimize=level)
    return dict(owned_python=len(names),ast_assert=0)


def manifest():
    return "".join(file_sha(p)+"  "+p.relative_to(ROOT).as_posix()+"\n" for p in owned()).encode()


def lock():
    from prefetch_v4 import FILES
    packages=("numpy","scipy","torch","biotite","biopython","einops","ml-collections",
              "pandas","dm-tree","tqdm")
    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None
    source={}
    for directory in ("protenix","configs"):
        for p in sorted((P3/directory).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            source[p.relative_to(P3).as_posix()]=file_sha(p)
    require(len(source)>50,"missing host dependencies")
    require(all(file_sha(p)==h for p,h in {**FILES,**PINS}.items()),"feature/roster hashes")
    return dict(python=platform.python_version(),packages={k:version(k) for k in packages},
                deps=source,legacy_512=file_sha(V1/"v2_clean/core/v2_dataset.py"),
                raw=RAW_SHA,allocation=ALLOC_SHA)


def check_view(s,v,idx):
    import numpy as np
    require(s["slot_idx"]==idx and all(s[k]==v[k] for k in ("slot_idx","slot_sha256","domain","pdb_id")),
            "tape join")
    require(v["uid_complete"] is True and 1<=v["attempts"]<=9+(v["method"]=="i8_anchor")
            and (v["reference_present"] or v["fallback_reason"]),"UID/reference receipt")
    ids=v["indices"]
    require(0<v["n_tokens"]==len(ids)<=s["crop_size"] and ids[0]>=0 and ids[-1]<s["n_tokens"]
            and all(i<j for i,j in zip(ids,ids[1:])),"selection bounds")
    require(v["selection_sha256"]==sha(np.asarray(ids,dtype="<i4").tobytes()),"selection digest")
    require(v["i8"]==v["i8_r"]+v["i8_p"] and (v["i8_p"]==0)==(v["i8_r"]==0),"interface count")
    if s["domain"] in ("RNP","MIXED"):
        require(not v["orig_i8"] or v["i8"]>0,"lost original contact")
    if s["stream"]=="main":
        require(v["n_rna"] and s["crop_size"]==640 and int(s["reference"]["has_rna"]),"RNA ref")
    else:
        require(s["crop_size"]==512 and not v["n_rna"] and v["n_prot"]>=20,"1hop")


def verify_views():
    from build_schedule import verify
    tape,steps=verify()
    slots=tape["slots"]+tape["onehop_slots"]
    views=[json.loads(x) for x in (DATA/"crop_replay.jsonl").read_bytes().splitlines()]
    require(len(slots)==len(views)==21874,"view count")
    for i,(s,v) in enumerate(zip(slots,views)):
        check_view(s,v,i)
    old=json.loads((DATA/"legacy395.json").read_bytes())
    require(len(old)==len({v[0] for v in old})==395 and min(v[2] for v in old)>0,"MIXED 395")
    require(sum(step["aux_per_rank"] for step in steps)==937 and
            len({x["pdb_id"] for x in tape["onehop_slots"]})==1873,"aux coverage")
    main=tape["slots"]
    for i in range(0,2500,500):
        sl=main[i*8:(i+500)*8]
        require(Counter(s["domain"] for s in sl)==dict(RNA=1520,RNP=2080,MIXED=400)
                and Counter(v["n_cycle"] for v in steps[i:i+500])=={k:125 for k in range(1,5)},"500 balance")
    return tape,views


def verify_357():
    reference=ROOT/"reports"/"original_357.sha256"
    require(file_sha(reference)=="22cd8290c9b350cfdb1509eeec7829daa0c9eb15ef888e4b0dfbdf9be75e1d47",
            "original bundle pin")
    hashes={name:sha256 for sha256,name in (line.split("  ") for line in reference.read_text().splitlines())}
    stable={k:h for k,h in hashes.items() if k.startswith(("data_v4_2500/","reports/crops_",
                "reports/prefetch_","reports/real_","reports/gloo_")) or
                k in ("build_schedule.py","host.py","crop_safe.py","replay_crops.py","environment.json")}
    require(len(stable)==18 and all(file_sha(ROOT/k)==h for k,h in stable.items()),"base evidence drift")
    return stable


def evidence():
    verify_357()
    out={}
    for stem in ("crops","real","gloo","unit","prefetch","sites","four_real","advanced","virtual"):
        a,b=[ROOT/"reports"/f"{stem}_{t}.json" for t in (0,1)]
        require(a.read_bytes()==b.read_bytes(),"normal vs optimized drift "+stem)
        out[stem]=json.loads(a.read_bytes())
    require(out["crops"]["new_view_hash"]==file_sha(DATA/"crop_replay.jsonl") and
            out["gloo"]["replay_equal"] and out["unit"]["ast_assert"]==0,"CPU receipts")
    require(len(out["prefetch"])==27 and len({m["slot_idx"] for m in out["prefetch"]})==27,
            "prefetch proof")
    require(set(out["four_real"]["micro"])==set(ARMS)==set(out["virtual"]["arms"]) and
            len(out["sites"])==27 and out["advanced"]["physical"]["c1"]==6,"new evidence")
    require(out["unit"]["owned_python"]==scan()["owned_python"],"source coverage stale")
    return out


def verified(expected):
    require(len(expected)==64 and not (ROOT/"SHA256SUMS").is_symlink(),"manifest pin")
    raw=(ROOT/"SHA256SUMS").read_bytes()
    require(sha(raw)==expected and raw==manifest(),"unapproved package or manifest coverage")
    scan()
    require((ROOT/"environment.json").read_bytes()==canon(lock())+b"\n","environment drift")
    require(file_sha(RAW)==RAW_SHA,"wrong host")
    proof=evidence()
    tape,views=verify_views()
    return tape,views,dict(**proof["real"],queue={m["slot_idx"]:m for m in proof["prefetch"]},
                           sites={m["slot_idx"]:m for m in proof["sites"]})


def common_ticket(ticket):
    # All differences besides the node and arm must be explained by the phase itself.
    out={k:v for k,v in ticket.items() if k not in ("node","gpu_id","cpu_range","phase","stop_step","resume_sha256","contract")}
    out["contract"]={k:v for k,v in ticket["contract"].items() if k!="arm"}
    return out


def smoke(d,arm,bundle,world=2):
    from state import validate_manifest
    d=Path(d)
    direct=[validate_manifest(d/"smoke"/f"ckpt_step_{step:04d}") for step in (2,3)]
    redo=validate_manifest(d/"replay"/"ckpt_step_0003")
    require(direct[1]==redo and not redo["paused"] and redo["step"]==3 and direct[0]["step"]==2,
            "2 to 3 mismatch")
    info={k:json.loads((d/k/"run.json").read_bytes()) for k in ("smoke","replay","stress")}
    require(all(m["contract"]["arm"]==arm and m["contract"]["bundle"]==bundle
                and m["contract"]["world"]==world for m in info.values()),"smoke contract")
    require(info["replay"]["resume_sha256"]==file_sha(d/"smoke"/"ckpt_step_0002"/"SHA256SUMS") and
            info["smoke"]["resume_sha256"] is None and info["stress"]["resume_sha256"] is None,"start")
    for name,m in info.items():
        require(m["phase"]==name and all(m.get(k)==info["smoke"].get(k) for k in ("node","gpu_id","cpu_range")) and
                m["stop_step"]==(1 if name=="stress" else 3) and
                common_ticket(m)==common_ticket(info["smoke"]),"per-phase environment")
    for met in direct:
        require(all(met[k]==v for k,v in info["smoke"]["contract"].items()),"checkpoint contract")
    raws={}
    for name in info:
        rows=[json.loads(v) for v in (d/name/"steps.jsonl").read_bytes().splitlines()]
        require([r["step"] for r in rows]=={"stress":[1],"smoke":[1,2,3],"replay":[3]}[name],"step coverage")
        require(all(len(r["peak_bytes"])==world and 0<min(r["peak_bytes"]) and
                    max(r["peak_bytes"])<=65*1024**3 and not r["paused"] for r in rows),"peak")
        raws[name]=rows
    require(raws["smoke"][2]["records"]==redo["records"]==raws["replay"][0]["records"],"step3 receipt")
    for rank_rows in raws["stress"][0]["records"]:
        require(len(rank_rows)==2 and all(m["n_cycle"]==4 and m["n_tokens"]==640 and
                m["msa_rows"]==16384 and m["sampled_depths"]==[16384]*4 and m["stress"] for m in rank_rows),"incomplete stress")
    if world==1:
        n=353658801+8256
        require(raws["stress"][0]["residency"]==dict(gradient_bytes=8*n,moment_bytes=8*n) and
                raws["stress"][0]["order"]==[4562,2,4562,2],"resident stress")
        require(len(raws["stress"][0]["records"])==2 and
                all([m["slot_idx"] for m in row]==[4562,2] for row in raws["stress"][0]["records"]),
                "stress coverage")
        for m in direct:
            nxt=[[16,17,18,19,20000],[20,21,22,23,20001]] if m["step"]==2 else [[24,25,26,27],[28,29,30,31]]
            require(len(m["rng"])==2 and m["next_slots"]==nxt and
                    m["next_step"]==m["step"]+1,"virtual state")
        for row in raws["smoke"]+raws["replay"]:
            t=row["step"]
            order=list(range((t-1)*8,t*8))+([20000,20001] if t==3 else [])
            require(row["order"]==order and len(row["records"])==2,"virtual order")
            for r,items in enumerate(row["records"]):
                expected=order[4*r:4*r+4]+order[8+r:9+r]
                aux=125/937 if t==3 else 0
                weights=[(1-aux)/4]*4+([aux] if aux else [])
                require([m["weight"] for m in items]==weights and
                        [m["slot_idx"] for m in items]==expected and all(m["owner"]==r for m in items) and
                        abs(sum(m["weight"] for m in items)-1)<1.e-12,"logical rank order/weights")
        require(raws["smoke"][2]["norms"]==raws["replay"][0]["norms"],"gradient replay")
    for i in range(2):
        require(raws["smoke"][i+1]["records"]==direct[i]["records"],"smoke trace")
    for row in raws["smoke"]+raws["replay"]+raws["stress"]:
        require(row["norms"]["distogram_head"]["pre"]>0 and row["head"]!=row["head_ema"],"head proof")
    first=raws["smoke"][0]
    require(len(first["records"])==2 and all(len(v)==4 for v in first["records"]),"first step")
    common=common_ticket(info["smoke"])
    def initial(m):
        keys=("slot_sha256","input_sha256","sampled_depths","sigma","common_sha256")
        if world==1:
            keys+=("sites",)
        return dict({k:m[k] for k in keys},ce=m.get("native_ce",m["ce"]))
    common["common_forward"]=[[initial(m) for m in rank] for rank in first["records"]]
    return common,info["smoke"]["node"]


def compare(a,d,bundle):
    ca,na=smoke(a,"NATIVE",bundle)
    cd,nd=smoke(d,"BALANCED",bundle)
    require(ca==cd and na!=nd,"node identity or cross-arm initial forward drift")
    return dict(bundle=bundle,common=sha(canon(ca)),nodes=[na,nd],status="both_pass")


def compare_four(parent,bundle):
    parent=Path(parent)
    results=[smoke(parent/arm,arm,bundle,1) for arm in ARMS]
    require(all(r[0]==results[0][0] for r in results),"four-way initial environment or forward drift")
    nodes=[r[1] for r in results]
    require(nodes[0]==nodes[1]!=nodes[2]==nodes[3],"expected two machines")
    assigned={}
    for i,arm in enumerate(ARMS):
        info=json.loads((parent/arm/"smoke"/"run.json").read_bytes())
        require(info["gpu_id"]==i%2 and info["rank_count"]==1,"GPU assignment")
        lo,hi=map(int,info["cpu_range"].split("-"))
        taken=assigned.setdefault(nodes[i],set())
        require(0<=lo<=hi and not taken.intersection(range(lo,hi+1)),"CPU overlap")
        taken.update(range(lo,hi+1))
    return dict(bundle=bundle,common=sha(canon(results[0][0])),nodes=nodes,status="four_pass")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lock",action="store_true")
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--expect")
    parser.add_argument("--compare_four",type=Path)
    parser.add_argument("--compare",nargs=2,metavar=("A_ROOT","D_ROOT"))
    args=parser.parse_args()
    require(sum(map(bool,(args.lock,args.seal,args.expect)))==1,"one verification mode required")
    if args.lock:
        save(ROOT/"environment.json",lock())
    elif args.seal:
        require((ROOT/"REPORT_V4_S1_IMPL.md").is_file(),"missing report")
        scan()
        evidence()
        verify_views()
        write_bytes(ROOT/"SHA256SUMS",manifest())
        print(file_sha(ROOT/"SHA256SUMS"))
    else:
        verified(args.expect)
        if args.compare_four:
            print(json.dumps(compare_four(args.compare_four,args.expect),sort_keys=True))
        elif args.compare:
            result=compare(*args.compare,args.expect)
            print(json.dumps(result,sort_keys=True))
        else:
            print("PASS "+args.expect)


if __name__=="__main__":
    main()
