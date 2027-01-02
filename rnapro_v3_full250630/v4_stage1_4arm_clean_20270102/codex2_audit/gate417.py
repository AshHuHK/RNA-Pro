"""§417 four-arm CPU evaluation of precomputed, paired development metrics."""
import argparse
import numpy as np
from audit_common import checked, digest, finite, key, need, output, read, reject, lock_cpu

ARMS={"1":"NATIVE","2":"BALANCED","3":"FRONTIER_TOPO","4":"SIGMA_MULTISCALE"}

def ci(x):
    n = len(x)
    rng = np.random.default_rng(413)
    means = np.mean(x[rng.integers(n,size=(10000,n))],axis=1)
    lo,hi = np.quantile(means,[.025,.975])
    return dict(mean=float(np.mean(x)),lo=float(lo),hi=float(hi),tail=int(np.sum(x<=-.1+1.e-12)))



def contrasts(arms):
    # One common resample for every pair per metric. Include RAW (zero in paired delta space).
    names=sorted(arms)
    out={k:{} for k in names}
    for m,n in (("R",108),("I",56)):
        data=np.column_stack([np.zeros(n)]+[arms[k][m] for k in names])
        gen=np.random.default_rng(413)
        gaps=data.mean(axis=0)
        draws=np.vstack([data[gen.integers(n,size=(250,n))].mean(axis=1) for _ in range(40)])
        # Max pairwise centered deviation = range of the column-wise errors.
        radius=float(np.quantile(np.ptp(draws-gaps,axis=1),.9875,method="higher"))
        for i,k in enumerate(names,1):
            for j,b in enumerate(["RAW",*names]):
                if k==b:
                    continue
                d=float(gaps[i]-gaps[j])
                lo,hi=np.quantile(draws[:,i]-draws[:,j],[.025,.975])
                out[k].setdefault(b,{})[m]=dict(mean=d,lo=float(lo),hi=float(hi),sim_lo=d-radius,sim_hi=d+radius)
    return out


def decide(t,arms):
    need(type(t) is int and t in (500,1000,2500) and set(arms) and set(arms)<=set(ARMS),"step or arm")
    need(t!=500 or set(arms)==set(ARMS),"complete four-arm first gate")
    need(t!=2500 or len(arms)<=2,"too many finalists")
    stats,cut,ok={},{},[]
    for k,f in sorted(arms.items()):
        need(set(f)=={"R","I"},"metrics")
        for m,n in (("R",108),("I",56)):
            a=f[m]
            need(a.shape==(n,) and np.isfinite(a).all() and np.max(np.abs(a))<=1,"bad delta")
        stats[k]={m:ci(f[m]) for m in ("R","I")}
        stop=[m for m,u in stats[k].items() if u["mean"]<=-.02+1.e-12 and u["hi"]<0.]
        if stop:
            cut[k]=stop
        elif all(u["mean"]>=-.005-1.e-12 for u in stats[k].values()):
            ok.append(k)
    def rank(k):
        return (k not in ok,-round(stats[k]["R"]["mean"],12),-round(stats[k]["I"]["mean"],12),int(k))
    live=sorted(set(arms)-set(cut),key=rank)
    pair=contrasts(arms) if t>500 else {}
    lead=[]
    if t>500 and len(live)>1:
        lead=[k for k in live if k in ok and all(
            pair[k][b]["R"]["sim_lo"]>1.e-12 and pair[k][b]["I"]["mean"]>=-.005-1.e-12
            for b in live if b!=k)]
    need(len(lead)<=1,"conflicting winners")
    if not live or (t==2500 and not ok):
        decision,selected="HOLD",[]
    elif t==500:
        decision,selected="CONTINUE",sorted(live)
    elif lead:
        decision,selected=("SOLE" if t==1000 else "NOMINATE_LEAD"),lead
    elif t==1000:
        decision,selected="BUDGET",live[:2]
    else:
        decision,selected="NOMINATE",live[:1]
    return dict(step=t,verdict=decision,selected=selected,cut=cut,qualified=ok,vsraw=stats,
                paired=pair,rank=live,deployment_authorized=False,launch_authorized=False)


def panel(packet, roster_digest, expected):
    """Validate aligned public development-panel metrics before calling decide."""
    step = packet["step"]
    arms = packet["arms"]
    need(type(step) is int and set(arms)==set(expected)<=set(ARMS) and
         len(expected)==len(arms)>0,"invalid or missing contender")
    need(packet["protocol"] == {"precision": "FP32", "cycles": 10, "samples": 5, "steps": 200},
         "panel protocol")
    meta = {}
    scores = {}
    for label, obj in {"RAW": packet["raw"], **arms}.items():
        need(obj["arm"] == ARMS.get(label, "RAW"), "wrong arm")
        need(obj["step"] == (0 if label == "RAW" else step), "wrong checkpoint")
        need(obj["ema"] is (label != "RAW") and digest(obj["model_sha256"]), "EMA or model digest")
        sig = [obj[k] for k in ("frontend_sha256", "seed_tape_sha256", "scorer_sha256")]
        need(all(digest(v) for v in sig), "missing evaluation digests")
        if label == "RAW":
            from audit_common import RAW
            need(obj["model_sha256"] == RAW, "RAW identity")
            pinned = sig
        need(sig == pinned, "unpaired front end, seeds or scorer")
        records = obj["targets"]
        need(len(records) == 108, "incomplete development panel")
        idx = {r["id"]: r for r in records}
        need(len(idx) == 108 and all(type(k) is str and k.strip() for k in idx), "duplicate or invalid target ID")
        roster = sorted([[k, r["domain"]] for k, r in idx.items()])
        need(key(roster) == roster_digest, "roster not anchored")
        metrics = {k: [] for k in ("R", "I", "RT", "IT")}
        ids = {"R": [], "I": []}
        for k, domain in roster:
            r = idx[k]
            j = r["winner"]
            need(domain in ("RNA", "RNP") and type(j) is int and 0 <= j < 5, "domain or winner")
            for m in ("R", "I"):
                v = r[m]
                if m == "I" and domain == "RNA":
                    need(v is None, "unexpected RNA interface score")
                    continue
                need(type(v) is list and len(v) == 5 and all(finite(x) and 0 <= x <= 1 for x in v),
                     "five finite scores required per valid metric")
                ids[m].append(k)
                metrics[m].append(sum(v) / 5)
                metrics[m + "T"].append(v[j])
        need(len(ids["I"]) == 56, "wrong interface count")
        scores[label] = {m: np.asarray(v) for m, v in metrics.items()}
        meta[label] = obj["model_sha256"]
    need(len(set(meta.values())) == len(meta), "duplicate model identity")
    delta = {k: {m: scores[k][m]-scores["RAW"][m] for m in ("R", "I")} for k in arms}
    res = decide(step, delta)
    res.update(models=meta, roster=roster_digest, step=step, top1={}, tail_review={})
    for k in arms:
        res["top1"][k] = {m: ci(scores[k][m+"T"]-scores["RAW"][m+"T"]) for m in ("R", "I")}
        res["tail_review"][k] = {m: [i for i, x in zip(ids[m], delta[k][m]) if x <= -.1 + 1e-12]
                               for m in ("R", "I")}
    res["deployment_authorized"] = False
    return res



def demo():
    def delta(r,i):
        return dict(R=np.full(108,r,dtype=float),I=np.full(56,i,dtype=float))
    z=delta(0.,0.)
    good=delta(.02,.01)
    bad=delta(.03,-.02)
    mixed=delta(.04,-.009)
    arms=[z,z,z,z]
    results=[]
    for step,test,verdict,pick in [
        (500,[good,bad,z,z],"CONTINUE","134"),(500,[bad]*4,"HOLD",""),
        (500,[good]*4,"CONTINUE","1234"),(1000,[good,z,z,z],"SOLE","1"),
        (1000,arms,"BUDGET","12"),(1000,[mixed,z,good,good],"BUDGET","34"),
        (1000,[bad,good,bad],"BUDGET","2"),(2500,[bad,mixed],"HOLD",""),
        (2500,[good,good],"NOMINATE","1"),(2500,[z,good],"NOMINATE_LEAD","2")]:
        d=decide(step,{str(i+1):v for i,v in enumerate(test)})
        need((d["verdict"],"".join(d["selected"]))==(verdict,pick),"branch mismatch")
        results.append([step,verdict,pick])
    reject(lambda:decide(500,{"1":z}),"no silent withdrawal")
    reject(lambda:decide(2500,{"1":z,"2":good,"4":z}),"too many")
    reject(lambda:decide(1000,{"2":delta(float("nan"),0.)}),"nonfinite")
    from receipt_tests import gate_fixture
    from copy import deepcopy
    fixture,roster=gate_fixture()
    entries=fixture.pop("arms")
    fixture["arms"]={k:dict(deepcopy(entries["D" if k=="4" else "A"]),arm=v,model_sha256=key(k))
                     for k,v in ARMS.items()}
    ans=panel(fixture,roster,"1234")
    need(ans["verdict"]=="SOLE" and ans["selected"]==["4"],"target order")
    reject(lambda:panel(fixture,roster,"124"),"arm ledger")
    reject(lambda:panel(fixture,key("wrong"),"1234"),"roster")
    fixture["arms"]["2"]["ema"]=False
    reject(lambda:panel(fixture,roster,"1234"),"eval state")
    return dict(branches=results,negatives=6,synthetic=True)


if __name__=="__main__":
    lock_cpu()
    p=argparse.ArgumentParser()
    p.add_argument("packet",nargs="?")
    p.add_argument("--roster-sha256")
    p.add_argument("--packet-sha256")
    p.add_argument("--expected",help="digit string of previously signed active IDs, e.g. 1234 or 34")
    a=p.parse_args()
    if a.packet:
        need(a.expected and a.packet_sha256 and a.roster_sha256,"need pins and active arm list")
        output(None,panel(read(checked(a.packet,a.packet_sha256)),a.roster_sha256,a.expected))
    else:
        output(None,demo())

