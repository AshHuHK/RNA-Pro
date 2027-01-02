"""Score paired development-panel deltas against RAW. Do not fit on this panel."""
import argparse
import numpy as np
from audit_common import ARMS, checked, digest, finite, key, need, output, read, reject


def ci(x):
    n = len(x)
    rng = np.random.default_rng(413)
    means = np.mean(x[rng.integers(n,size=(10000,n))],axis=1)
    lo,hi = np.quantile(means,[.025,.975])
    return dict(mean=float(np.mean(x)),lo=float(lo),hi=float(hi),tail=int(np.sum(x<=-.1+1.e-12)))


def decide(t, arms):
    """Arrays contain paired, target-ordered Mean-5 deltas relative to RAW."""
    need(t in (500,1000,2500) and set(arms) in ({"A","D"},{"A"},{"D"}), "step or arm")
    stats, cut, ok = {}, [], []
    for arm, fields in arms.items():
        need(set(fields)=={"R","I"}, "panel metrics")
        stats[arm] = {}
        for m,n in (("R",108),("I",56)):
            x = fields[m]
            need(x.shape==(n,) and np.isfinite(x).all() and np.max(np.abs(x))<=1, "invalid delta")
            stats[arm][m] = ci(x)
        if any(u["mean"]<=-.02+1.e-12 and u["hi"]<0 for u in stats[arm].values()):
            cut.append(arm)
        elif all(u["mean"]>=-.005-1.e-12 for u in stats[arm].values()):
            ok.append(arm)
    keep = sorted(set(arms)-set(cut))
    verdict = "HOLD" if not keep else "CONTINUE_"+"".join(keep)
    diff = {}
    if t>=1000 and len(keep)==2:
        for k,j in (("A","D"),("D","A")):
            d = {m:ci(arms[k][m]-arms[j][m]) for m in ("R","I")}
            diff[k] = d
            if k in ok and d["R"]["lo"]>0 and d["I"]["mean"]>=-.005-1.e-12:
                verdict = "LEAD_"+k
    if t==2500 and not verdict.startswith("LEAD"):
        def order(k):
            return stats[k]["R"]["mean"],stats[k]["I"]["mean"],k=="A"
        verdict = "HOLD" if not ok else "NOMINATE_"+max(ok,key=order)
    return dict(verdict=verdict,cut=sorted(cut),paired=diff,vsraw=stats)


def panel(packet, roster_digest):
    """Validate aligned public development-panel metrics before calling decide."""
    step = packet["step"]
    arms = packet["arms"]
    need(type(step) is int and set(arms) in ({"A", "D"}, {"A"}, {"D"}), "invalid panel")
    need(set(arms) == {"A", "D"} or step != 500, "need both arms at 500")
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


def self_test():
    def test(r, i):
        return dict(R=np.full(108, r), I=np.full(56, i))
    a, b = test(0., 0.), test(.01, .001)
    f, e = test(.04, -.03), test(.02, -.009)
    trials = [(500, f, a, "CONTINUE_D"), (500, f, f, "HOLD"), (500, b, a, "CONTINUE_AD"),
              (1000, a, b, "LEAD_D"), (1000, a, e, "CONTINUE_AD"), (1000, a, a, "CONTINUE_AD"),
              (2500, e, e, "HOLD"), (2500, a, e, "NOMINATE_A")]
    for t, x, y, u in trials:
        need(decide(t, {"A": x, "D": y})["verdict"] == u, "decision branch")
    for v in (np.zeros(55), np.full(56, np.nan)):
        reject(lambda: decide(500, {"A": dict(R=a["R"], I=v)}), "invalid panel")
    return len(trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packet")
    p.add_argument("--roster-sha256", required=True)
    p.add_argument("--packet-sha256", required=True)
    a = p.parse_args()
    output(None, panel(read(checked(a.packet, a.packet_sha256)), a.roster_sha256))
