"""Deterministic normalized receipts for tests. No target IDs or real results."""
import copy
import numpy as np
from audit_common import RAW, key, need, reject
from gate413 import panel


def gate_fixture():
    roster = [[f"demo{i:03d}", "RNP" if i < 56 else "RNA"] for i in range(108)]

    def obj(arm, x):
        return dict(arm=arm,step=0 if arm=="RAW" else 1000,ema=arm!="RAW",
                    model_sha256=RAW if arm=="RAW" else key(arm),
                    frontend_sha256=key("frontend"), seed_tape_sha256=key("tape"),
                    scorer_sha256=key("scorer"),
                    targets=[dict(id=k,domain=d,winner=2,R=[.4+x]*5,
                                  I=[.3+x]*5 if d=="RNP" else None) for k,d in roster])

    raw = obj("RAW",0.)
    a = obj("NATIVE",0.)
    b = obj("BALANCED",.01)
    b["targets"].reverse()
    return (dict(step=1000,protocol=dict(precision="FP32",cycles=10,samples=5,steps=200),
                 raw=raw,arms={"A":a,"D":b}), key(roster))


def run():
    packet, h = gate_fixture()
    ref = panel(packet,h)
    need(ref["verdict"]=="LEAD_D" and not ref["deployment_authorized"], "shuffled target IDs")
    changes = [("frontend_sha256",key("wrong")), ("seed_tape_sha256",key("drift")),
               ("scorer_sha256",key(0)),("step",500),("ema",False),("model_sha256",RAW)]
    for field, value in changes:
        p = copy.deepcopy(packet)
        p["arms"]["D"][field]=value
        reject(lambda:panel(p,h),field)
    for field, value in (("id","demo003"),("winner",8),("R",[-1.]*5),("I",None)):
        p = copy.deepcopy(packet)
        p["arms"]["A"]["targets"][0][field]=value
        reject(lambda:panel(p,h),field)
    reject(lambda:panel(packet,key("wrong roster")), "roster")
    return dict(negatives=11,synthetic_verdict=ref["verdict"])

