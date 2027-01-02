"""Four-arm smoke and timing gate. Empty templates and mock evidence cannot authorize launch."""
from copy import deepcopy
from decimal import Decimal
import re
from audit_common import digest, finite, key, need, reject, RAW
from audit_baseline import FOUR

LIMIT=65*(1024**3)
BYTES=8*(353658801+8256)
WINDOW=tuple(range(4,24))
HASHES=("live","ema","optimizer","scheduler","head","head_ema","frozen","losses","gradients")
RANKED=("rng","cursor","input","forward")


def plan(slots):
    rows={t:[] for t in range(1,25)}
    for s in slots:
        if s["step"] in rows:
            rows[s["step"]].append(s)
    return {t:dict(order=[s["slot_idx"] for s in z],tape=key([s["slot_sha256"] for s in z]),
                   next_slots=[[s["slot_idx"] for s in z if s["rank_owner"]==j] for j in (0,1)])
            for t,z in rows.items()}


def placement(routes):
    need(set(routes)==set(FOUR),"four routes required")
    nodes=[routes[arm]["node"] for arm in FOUR]
    need(all(type(s) is str and s.strip() for s in nodes) and
         nodes[0]==nodes[1]!=nodes[2]==nodes[3],"wrong machine pairing")
    assigned={}
    for i,arm in enumerate(FOUR):
        value=routes[arm]
        need(type(value["gpu_id"]) is int and value["gpu_id"]==i%2,"GPU identity")
        s=value["cpu_range"]
        need(isinstance(s,str) and re.fullmatch("[0-9]+-[0-9]+",s),"CPU range format")
        low,high=map(int,s.split("-"))
        need(0<=low<=high<=65535,"CPU range")
        prev=assigned.get(nodes[i])
        need(prev is None or prev[1]<low or high<prev[0],"CPU overlap")
        assigned[nodes[i]]=(low,high)


def peak(x):
    need(type(x) is int and 0<x<=LIMIT,"reserved bytes over limit or absent")


def timings(data,expected):
    need(set(data)==set(FOUR),"timing routes")
    elapsed={}
    identities=[]
    for arm in FOUR:
        w=data[arm]
        need([r["step"] for r in w]==list(WINDOW),"need post-warmup paired steps 4..23")
        elapsed[arm]=Decimal(0)
        for r in w:
            t=r["step"]
            need(r["tape"]==expected[t]["tape"] and digest(r["input"]),"timing slot drift")
            need(finite(r["wall_seconds"]) and r["wall_seconds"]>0,"duration")
            peak(r["peak_bytes"])
            elapsed[arm]+=Decimal(str(r["wall_seconds"]))
        identities.append(key([r["input"] for r in w]))
    need(len(set(identities))==1,"different timed inputs")
    base=elapsed[FOUR[0]]
    ratios={k:float(t/base) for k,t in elapsed.items()}
    need(all(10*t<11*base for t in elapsed.values()),"paired overhead >=10% "+str(ratios))
    return dict(steps=[4,23],seconds={k:float(v) for k,v in elapsed.items()},ratios=ratios,input=identities[0])


def template(slots):
    want=plan(slots)
    def row(t):
        return dict(step=t,peak_bytes=None,rank_digests={k:[None,None] for k in RANKED},
                    hashes=dict.fromkeys(HASHES),next_slots=want[t+1]["next_slots"],tape=want[t]["tape"])
    def item(i):
        return dict(arm=FOUR[i],node=None,cpu_range=None,gpu_id=i%2,world_size=1,logical_ranks=2,raw=RAW,
                    environment=None,initial=None,frozen=None,head0=None,package=None,data=None,
                    smoke=[row(t) for t in range(1,4)],restored=row(2),replay=row(3),
                    stress=dict(order=[4562,2,4562,2],gradient_bytes=BYTES,moment_bytes=BYTES,
                                n_tokens=640,depths=[16384]*4,max_atoms=13821,peak_bytes=None),
                    timing=[dict(step=t,tape=want[t]["tape"],input=None,wall_seconds=None,peak_bytes=None)
                            for t in WINDOW])
    return {arm:item(i) for i,arm in enumerate(FOUR)}


def validate(packet,bundle,slots,data):
    need(digest(bundle) and digest(data),"binding hashes")
    want=plan(slots)
    placement(packet)
    roots=[]
    common=[]
    for arm in FOUR:
        v=packet[arm]
        need(v["arm"]==arm and v["package"]==bundle and v["raw"]==RAW and v["data"]==data and
             v["world_size"]==1 and v["logical_ranks"]==2,"wrong run contract")
        roots.append([v[k] for k in ("environment","initial","frozen","head0")])
        need(all(digest(x) for x in roots[-1]),"missing initial receipt")
        stress=v["stress"]
        peak(stress["peak_bytes"])
        need(stress==dict(order=[4562,2,4562,2],gradient_bytes=BYTES,moment_bytes=BYTES,
                          n_tokens=640,depths=[16384]*4,max_atoms=13821,peak_bytes=stress["peak_bytes"]),
             "stress provenance")
        live=v["smoke"]
        need([r["step"] for r in live]==[1,2,3],"smoke step coverage")
        for r in live:
            t=r["step"]
            peak(r["peak_bytes"])
            h,b=r["hashes"],r["rank_digests"]
            need(r["tape"]==want[t]["tape"] and r["next_slots"]==want[t+1]["next_slots"],"rank cursors")
            need(set(h)==set(HASHES) and all(digest(x) for x in h.values()) and h["frozen"]==v["frozen"],
                 "unbound model, losses or gradient")
            need(set(b)==set(RANKED) and all(type(x) is list and len(x)==2 and all(digest(a) for a in x)
                                              for x in b.values()),"rank state digests")
            need(len(set(b["rng"]))==2 and b["cursor"]==[key(q) for q in r["next_slots"]],"logical RNG or cursor")
        for k in ("live","ema","optimizer","head","head_ema"):
            need(len({r["hashes"][k] for r in live})==3,"stale "+k)
        need(all(live[0]["hashes"][k]!=v["head0"] for k in ("head","head_ema")),"no head update")
        for name,j in (("restored",1),("replay",2)):
            copy=v[name]
            peak(copy["peak_bytes"])
            need(dict(copy,peak_bytes=live[j]["peak_bytes"])==live[j],"bitwise replay "+name)
        common.append(key([[r["rank_digests"]["input"] for r in live],live[0]["rank_digests"]["forward"]]))
    need(len({key(r) for r in roots})==len(set(common))==1,"cross-arm RAW or forward mismatch")
    summary=timings({k:v["timing"] for k,v in packet.items()},want)
    return dict(packet=key(packet),timing=summary,smoke_steps=12,launch_authorized=False)


def self_test():
    slots=[dict(step=t,slot_idx=t*2+j,rank_owner=j,slot_sha256=key([t,j])) for t in range(1,25) for j in (0,1)]
    pack=template(slots)
    def check():
        return validate(pack,key("pkg"),slots,key("data"))
    reject(check,"empty template")
    for i,k in enumerate(FOUR):
        v=pack[k]
        v.update(node=str(i//2),cpu_range=("0-31","32-63")[i%2],environment=key("env"),initial=key("start"),
                 frozen=key("frozen"),head0=key("base"),package=key("pkg"),data=key("data"))
        for r in v["smoke"]:
            t=r["step"]
            r.update(peak_bytes=LIMIT,hashes={m:key([k,m,t]) for m in HASHES},
                     rank_digests={m:[key([m,t,j]) for j in (0,1)] for m in RANKED})
            r["rank_digests"]["cursor"]=[key(a) for a in r["next_slots"]]
            r["hashes"]["frozen"]=v["frozen"]
        v["restored"],v["replay"]=deepcopy(v["smoke"][1:])
        v["stress"]["peak_bytes"]=LIMIT
        for row in v["timing"]:
            row.update(input=key(row["step"]),wall_seconds=100,peak_bytes=LIMIT)
    check()
    target=pack[FOUR[1]]
    count=1
    def fault(obj,name,bad):
        nonlocal count
        saved=obj[name]
        obj[name]=bad
        reject(check,str(name))
        obj[name]=saved
        count+=1
    for k in HASHES:
        fault(target["replay"]["hashes"],k,key("wrong"))
    for k in RANKED:
        fault(target["restored"]["rank_digests"],k,[key("drift"),key("two")])
    for k,b in (("node","alien"),("cpu_range","0-8"),("gpu_id",0),("world_size",2),("data",key(8)),
                ("package",key(2)),("timing",target["timing"][:-1])):
        fault(target,k,b)
    for k,b in (("peak_bytes",LIMIT+1),("moment_bytes",0),("gradient_bytes",BYTES//2),
                ("order",[4562,2]),("depths",[1]*4)):
        fault(target["stress"],k,b)
    for k,b in (("input",key(-9)),("wall_seconds",300),("step",8),("wall_seconds",float("nan"))):
        fault(target["timing"][0],k,b)
    fault(target["smoke"][0]["rank_digests"],"forward",[key("x"),key("y")])
    check()
    return dict(negative_cases=count,window=[4,23],threshold="strictly below 1.10")

