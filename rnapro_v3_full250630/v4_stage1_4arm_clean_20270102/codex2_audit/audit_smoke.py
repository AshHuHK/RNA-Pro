"""Normalized smoke receipts. Compare content, never elapsed time or torch archive filenames."""
import math
import copy
from audit_common import ARMS, RAW, digest, finite, key, need, reject

SAME_RANK = ("live", "ema", "optimizer", "scheduler", "head", "head_ema", "frozen")
LOCAL = ("rng", "cursor", "input", "slots", "forward", "loss", "grad")
FIXED = dict(total_steps=2500, world_size=2, warmup=100, host_lr=2.e-5, disto_lr=2.e-5,
             optimizer="AdamW", betas=[.9,.999], eps=1.e-8, wd=1.e-4, clip=1., ema=.995,
             crop=640, aux_crop=512, diff_bs=8, diff_chunk=2, seed=20270102,
             msa_drop=.25, alpha_diffusion=4., alpha_distogram=.03, clash=0., bond=0., rg=0.,
             optional_modalities=[], distogram_params=8256, sigma_data=16.)
GROUPS = ("host", "distogram_head")
PARTS = ("mse", "sl", "ce")


def template():
    """Empty placeholders deliberately fail validation."""
    fields = {k:None for k in SAME_RANK + LOCAL}
    row = dict(rank=None, step=None, digests=fields, pre_norm=dict.fromkeys(GROUPS),
               clip_factor=dict.fromkeys(GROUPS), grad_norm=dict.fromkeys(PARTS),
               losses=dict.fromkeys(PARTS), peak_gib=None, lr=None, ema_decay=None)
    item = dict(config=FIXED, arm=None, node=None, raw=RAW, out=None, environment_sha256=None,
                package_sha256=None, schedule_sha256=None, views_sha256=None,
                distogram_init_sha256=None, initial_live_sha256=None, frozen_init_sha256=None,
                live=[dict(row,step=t,rank=r) for t in (1,2,3) for r in (0,1)],
                restored_2=[dict(row,step=2,rank=r) for r in (0,1)],
                replay_3=[dict(row,step=3,rank=r) for r in (0,1)],
                stress=dict(peak_gib=[None,None],max_atoms=None,max_msa=None,cycle=4,slot=None))
    return {k:copy.deepcopy(dict(item,arm=v,node=k)) for k,v in ARMS.items()}


def rowcheck(v, t, r, frozen, slot_hash, initial_head):
    need(v["rank"] == r and v["step"] == t, "rank or step mismatch")
    h = v["digests"]
    need(set(h) == set(SAME_RANK+LOCAL) and all(digest(x) for x in h.values()), "state digests")
    need(h["frozen"] == frozen and h["slots"] == slot_hash, "frozen drift or wrong rank input")
    need(h["head"] != initial_head and h["head_ema"] != initial_head, "head not updated")
    need(finite(v["peak_gib"]) and 0 < v["peak_gib"] <= 68, "memory")
    for group, keys in (("pre_norm", GROUPS), ("clip_factor", GROUPS),
                        ("grad_norm", PARTS), ("losses", PARTS)):
        u = v[group]
        need(u.keys()==set(keys) and all(finite(k) and k>=0 for k in u.values()), group)
    for group, norm in v["pre_norm"].items():
        need(norm>0 and abs(v["clip_factor"][group]-min(1.,1./(norm+1.e-6))) <= 2.e-6, "group clip")
    need(all(g>0 for g in v["grad_norm"].values()), "zero component gradient")
    need(finite(v["lr"]) and abs(v["lr"]-2.e-5*t/100)<1.e-14, "LR")
    need(finite(v["ema_decay"]) and abs(v["ema_decay"]-(1+t)/(10+t))<1.e-12, "EMA")
    return h


def validate(packet, package, schedule, views, slots, max_atoms):
    need(set(packet) == set(ARMS), "both nodes required")
    need(all(digest(h) for h in (package, schedule, views)), "manifest pins")
    common = None
    initial = None
    peaks = {}
    rank_inputs = {(t,r):key([s["slot_sha256"] for s in slots
                               if s["step"]==t and s["rank_owner"]==r]) for t in range(1,4) for r in (0,1)}
    for node, label in ARMS.items():
        rec = packet[node]
        need(rec["node"] == node and rec["arm"] == label and rec["out"], "node routing")
        need(rec["raw"] == RAW and rec["config"] == FIXED and rec["package_sha256"]==package and
             rec["schedule_sha256"]==schedule and rec["views_sha256"]==views, "contract binding")
        need(set(rec)==set(template()[node]), "receipt field list")
        pin = [rec[k] for k in ("environment_sha256","distogram_init_sha256","initial_live_sha256","frozen_init_sha256")]
        need(all(digest(h) for h in pin), "missing environment or initial state")
        if common is None:
            common = pin
        need(common == pin, "initial state or environment differs")
        stress = rec["stress"]
        peaks[node] = stress["peak_gib"]
        need(len(peaks[node])==2 and all(finite(x) and 0 < x <= 68 for x in peaks[node]),
             "stress not within 68 GiB")
        need(stress["cycle"]==4 and stress["max_msa"]==16384 and stress["max_atoms"]==max_atoms
             and stress["slot"] in range(20000), "missing max-shape stress")
        def index(name, steps):
            block = rec[name]
            want = {(t,r) for t in steps for r in (0,1)}
            got = {(v["step"],v["rank"]):v for v in block}
            need(len(block)==len(want) and set(got)==want, "missing or duplicate smoke rows")
            for (t,r), v in got.items():
                rowcheck(v,t,r,pin[-1],rank_inputs[t,r],pin[1])
            return got
        live = index("live", [1,2,3])
        restart = {**index("restored_2", [2]), **index("replay_3", [3])}
        for pair, u in restart.items():
            need(key({k:v for k,v in u.items() if k!="peak_gib"})==
                 key({k:v for k,v in live[pair].items() if k!="peak_gib"}), f"restored {pair} differs")
        for t in (1,2,3):
            for k in SAME_RANK:
                need(live[t,0]["digests"][k]==live[t,1]["digests"][k], "rank state diverged "+k)
        for r in (0,1):
            for k in ("head","head_ema","optimizer","live","ema","cursor"):
                need(len({live[t,r]["digests"][k] for t in (1,2,3)})==3, "stale state "+k)
        anchors = [live[t,r]["digests"][k] for t in (1,2,3) for r in (0,1) for k in ("input","slots")]
        anchors += [live[1,r]["digests"]["forward"] for r in (0,1)]
        if initial is None:
            initial = anchors
        need(initial == anchors, "input or pre-update forward mismatch")
    need(packet["A"]["out"] != packet["D"]["out"], "shared output path")
    return dict(rank_steps=12,replayed_ranks=4,peaks=peaks,packet=key(packet))


def self_test():
    packet = template()
    slots = [dict(step=t,rank_owner=r,slot_sha256=key([t,r])) for t in (1,2,3) for r in (0,1)]
    pkg, tape, views = (key(i) for i in range(3))
    def test():
        return validate(packet,pkg,tape,views,slots,12200)
    reject(test,"unfilled template")
    for node,rec in packet.items():
        rec.update(out=node, package_sha256=pkg, schedule_sha256=tape, views_sha256=views,
                   environment_sha256=key("env"),initial_live_sha256=key("init"),
                   distogram_init_sha256=key("head"),frozen_init_sha256=key("frozen"))
        rec["stress"].update(peak_gib=[50,62],max_atoms=12200,max_msa=16384,slot=1)
        for v in rec["live"] + rec["restored_2"] + rec["replay_3"]:
            t,r = v["step"],v["rank"]
            d = {k:key([k,t]) for k in SAME_RANK}
            d.update({k:key([k,t,r]) for k in LOCAL})
            d.update(frozen=key("frozen"),slots=key([key([t,r])]))
            v.update(digests=d,lr=2.e-5*t/100,ema_decay=(1+t)/(10+t),peak_gib=40.,
                     pre_norm=dict.fromkeys(GROUPS,.8),clip_factor=dict.fromkeys(GROUPS,1.),
                     grad_norm=dict.fromkeys(PARTS,.1),losses=dict.fromkeys(PARTS,.2))
    test()
    for field in SAME_RANK + LOCAL:
        h = packet["D"]["replay_3"][1]["digests"]
        h[field], saved = key("drift"), h[field]
        reject(test,field)
        h[field]=saved
    packet["A"]["stress"]["peak_gib"][1]=68.01
    reject(test,"peak overflow")
    return 2+len(SAME_RANK+LOCAL)

