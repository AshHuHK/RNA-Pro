#!/usr/bin/env python3
"""CPU-only Wave 1B log checks and offline endpoint geometry. No model imports."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
WAVE = HERE.parent
TEAM = WAVE.parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES="", HOME=str(HERE), TMPDIR=str(HERE),
                  XDG_CACHE_HOME=str(HERE), OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import itertools
import json
import math
import tempfile

import numpy as np

F = np.float32
np.seterr(invalid="raise", divide="raise", over="raise")
QPATH = TEAM / "audits/b03_panel_audit/oracle_decoys.json"
QSHA = "287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20"
SRCSHA = "532805a9c00c5ff923f001c2f5773f773d6128c9884175674ce8264e598066bd"
TARGETS = {"7SXP", "7Q48"}
C1, HOG, STAGE, ANTI = "Arm1_C1UndirV2", "Arm2_HogOnly", "Arm2_TwoStage", "Arm_AntiTrapV2"
COORD, BOTH, NO, REPAIR = "ExplicitCoord", "CoordHog", "NoForceV2", "RepairOnlyV2"
AMPS = {C1:(.12,), HOG:(.12,.16), STAGE:(.12,.16), ANTI:(.16,), COORD:(.12,),
        BOTH:(.12,), NO:(0.,), REPAIR:(0.,)}
TERMS = ("hog","pair","cww","plan","pore_minr","anti","coord")


def require(ok, diagnostic):
    if not ok:
        raise ValueError(diagnostic)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    def bad(v):
        raise ValueError(f"Nonfinite JSON {v} in {path}")
    return json.loads(path.read_text(), parse_constant=bad)


def manifest(folder):
    # Upstream writes the manifest last, in place. Avoid reading incomplete sets.
    src = folder/"SHA256SUMS"
    text = src.read_text()
    if not text or not text.endswith("\n"):
        return None
    rows = [line.split("  ",1) for line in text.splitlines()]
    files = {p.name for p in folder.iterdir() if p.is_file() and p.name != src.name}
    if len(rows) != len(files):
        return None
    require({p for _,p in rows} == files, f"manifest file set: {folder}")
    for digest,key in rows:
        require(not (folder/key).is_symlink() and sha(folder/key)==digest, f"digest: {folder/key}")
    require(text==src.read_text(), f"manifest changed: {src}")
    return hashlib.sha256(text.encode()).hexdigest()


def norm(d):
    return np.sqrt((d*d).sum(axis=-1, dtype=F))


def well(d, low, high):
    residual = d-np.clip(d,F(low),F(high))
    return F(.5)*(residual*residual).mean(dtype=F)


def match(octets, ions):
    """Return the injective ion assignment minimizing mean O6 flat-bottom cost."""
    assignments = list(itertools.permutations(range(len(ions)),len(octets)))
    require(1 <= len(octets) <= len(ions) == 2, "invalid number of gaps/ions")
    dist = [norm(octets-ions[list(m),None,:]) for m in assignments]
    costs = [well(d,2.5,3.2) for d in dist]
    best = int(np.argmin(costs))
    d = dist[best]
    return dict(coord=float(costs[best]), ion_assignment=list(assignments[best]),
                assignment_ties=costs.count(costs[best]), assignment_costs=list(map(float,costs)),
                **o6_count(d))


def o6_count(d):
    require(d.ndim==2 and d.shape[1]==8 and np.isfinite(d).all(), "malformed ion distances")
    hits = ((d>=F(2.5)) & (d<=F(3.2))).sum(axis=1)
    return dict(o6_in=int(hits.sum()),o6_total=int(d.size),o6_by_gap=hits.tolist())


def endpoint(folder, label, q, pairs=None):
    with np.load(folder/(label+".npz"),allow_pickle=False) as r:
        x = r["xyz"][0]
        lookup = {(int(i),str(a)):j for j,(i,a) in enumerate(zip(r["token"],r["atom_name"]))}
    require(x.shape==(len(lookup),3) and x.dtype==F and np.isfinite(x).all(), "bad RNA array")
    def pt(i,a):
        return x[lookup[i,a]]
    edges = [(i,j) for layer in q for i,j in zip(layer,layer[1:]+layer[:1])]
    hh = norm(np.array([[pt(i,"N1")-pt(j,"O6"),pt(i,"N2")-pt(j,"N7")] for i,j in edges]))
    c1 = norm(np.array([pt(i,"C1'")-pt(j,"C1'") for i,j in edges]))
    out = dict(hog=float(well(hh,2.5,3.3)),pair=float(well(c1,8.8,11.8)),
               hog_contacts_in=int(((hh>=F(2.5)) & (hh<=F(3.3))).sum()),hog_contacts_total=int(hh.size))
    if pairs is not None:
        d = norm(np.array([pt(i,"C1'")-pt(j,"C1'") for i,j in pairs],dtype=F).reshape(-1,3))
        out.update(anti=float(well(d,14.,np.inf)) if len(d) else 0.,
                   active_pairs=int((d<F(14)).sum()),anti_c1_d=list(map(float,d)))
    ionfile = folder/(label+"_ions.npz")
    if ionfile.exists():
        with np.load(ionfile,allow_pickle=False) as arr:
            ions = arr["xyz"][0]
        require(ions.dtype==F and ions.shape==(2,3) and np.isfinite(ions).all(), "bad ion array")
        o = [[pt(i,"O6") for i in sorted(row)] for row in q]
        out.update(match(np.array([u+v for u,v in zip(o,o[1:])]),ions))
    return out


def envelope(t):
    # Reproduce the host's scalar math for log verification; geometry is FP32.
    if t>60:
        return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:
        return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.


def expected_weights(arm, late, stems):
    weights = {C1:{"pair":1.}, HOG:{"hog":1.}, STAGE:{"hog":1.},
               COORD:{"coord":1.}, BOTH:{"coord":1.,"hog":1.}, ANTI:{"anti":1.}}[arm]
    if arm==STAGE:
        weights.update(plan=.2 if late else 0.,pore_minr=.15 if late else 0.)
    if arm in (C1,HOG,STAGE) and stems:
        weights["cww"] = .5
    return weights


def check_gain(step, amp):
    t, vjp, actual = (step[k] for k in ("t","vjp_rms","actual_rms"))
    require(1.2<=t<=140 and 0<=vjp<math.inf and 0<=actual<math.inf, f"invalid step {step}")
    env = envelope(t)
    requested = amp*env*t
    require(step["eff_amp"]==amp and math.isclose(step["env"],env,rel_tol=1e-12)
            and math.isclose(step["requested_rms"],requested,rel_tol=1e-12), f"gain mismatch {step}")
    uncapped = requested*min(1.,vjp/.01)
    # No per-atom norms were written by v2_loop. Detect aggregate reductions only.
    tol = 5e-6*uncapped + 1.e-8
    require(actual <= uncapped + tol and actual <= 2.8*t+tol, f"RMS bound violated {step}")
    require(actual>0 or uncapped<=tol, f"missing update {step}")
    return dict(**step, expected_before_cap=uncapped, actual_over_t=actual/t,
                actual_over_request=actual/requested, floor=int(vjp<.01),
                cap_inferred=int(uncapped-actual>tol), atom_cap=2.8*t)


def check_steps(folder, m, q):
    amp,arm = m["eff_amp"],m["arm"]
    steps, logs = load(folder/"step_stats.json"),load(folder/"forces.json")
    require(len(steps)==len(logs)==m["vjps"]==66, "expected 66 VJPs")
    require(all(b["i"]==a["i"]+1 and b["t"]<a["t"] for a,b in zip(steps,steps[1:])),
            "nonconsecutive stride or time")
    require((steps[0]["i"],steps[-1]["i"])==(94,159) and steps[42]["t"]>12>=steps[43]["t"],
            "expected guided indices 94..159 and stage boundary 137")
    require(m["max_force_grad_dx"][2] <= 2.8*steps[0]["t"]+1.e-4,"global atom cap")
    pairs = logs[0].get("pairs")
    rows = []
    for s,f in zip(steps,logs):
        row = check_gain(s,amp)
        t = s["t"]
        require(t==f["t"] and f["arm"]==arm,"log misalignment")
        want = expected_weights(arm,t<=12,f.get("stems",0))
        require(f["weights"]==want and set(f["terms"])=={k for k,w in want.items() if w},
                f"term weight mismatch {s['i']}")
        row.update(stage="late" if t<=12 else "early",weights=want,
                   safe_norm=f["safe_norm"][0], phys_norm=f["phys_norm"][0])
        for term, record in f["terms"].items():
            loss=record["info"]["loss"]
            require(0<=loss<math.inf, "invalid loss")
            row[term] = loss
            row[term+"_rms"] = record["raw_rms"][0]
        if "coord" in row:
            d = np.array(f["ion_o6_distances"],dtype=F)
            costs = f["assignment_costs"]
            assign = list(itertools.permutations(range(2),len(q)-1))
            require(d.shape==(len(q)-1,8) and f["ion_assignment"]==list(assign[int(np.argmin(costs))])
                    and row["coord"]==min(costs) and np.isclose(well(d,2.5,3.2),row["coord"],rtol=5e-6,atol=1e-7),
                    "coordination assignment mismatch")
            row.update(ion_assignment=f["ion_assignment"], assignment_ties=f["assignment_ties"],
                       assignment_costs=costs,**o6_count(d))
        if arm==ANTI:
            require(f["pairs"]==pairs and 0<=f["active_pairs"]<=len(pairs),"changed AntiTrap selection")
            row["active_pairs"] = f["active_pairs"]
        if "plan" in row:
            row.update(plane_masked=f["plane_masked"],planes=f["planes"])
        rows.append(row)
    return rows,pairs


def summarize(rows,pairs):
    def vals(key):
        return [r[key] for r in rows if key in r]

    late = [r for r in rows if r["stage"]=="late"]
    out = dict(first_i=rows[0]["i"],last_i=rows[-1]["i"],early=len(rows)-len(late),late=len(late),
               late_i=late[0]["i"],late_t=late[0]["t"],floor_steps=sum(vals("floor")),
               cap_steps_inferred=sum(vals("cap_inferred")),first_weights=rows[0]["weights"],
               last_weights=rows[-1]["weights"],gain_weights_stride_checked=True)
    for key in ("actual_over_t","actual_over_request","vjp_rms"):
        values = vals(key)
        out.update({key+"_min":min(values),key+"_mean":float(np.asarray(values,dtype=F).mean()),
                    key+"_max":max(values)})
    if pairs is not None:
        out.update(frozen_pairs=pairs,n_pairs=len(pairs),
                   active_pairs_at_anti_min=min(rows,key=lambda r:r["anti"])["active_pairs"])
    for key in TERMS + ("active_pairs","o6_in"):
        values = vals(key)
        if values:
            low = min((r for r in rows if key in r),key=lambda r:r[key])
            out.update({key+"_first":values[0],key+"_min":low[key],key+"_min_i":low["i"],
                        key+"_min_t":low["t"],key+"_last":values[-1]})
    if vals("coord"):
        ions = vals("ion_assignment")
        best = min(rows,key=lambda r:r["coord"])
        out.update(ion_first=ions[0],ion_last=ions[-1],ion_at_coord_min=best["ion_assignment"],
                   o6_in_at_coord_min=best["o6_in"],o6_in_max=max(vals("o6_in")),
                   ion_assignment_switches=sum(x!=y for x,y in zip(ions,ions[1:])),
                   assignment_tie_steps=sum(n>1 for n in vals("assignment_ties")))
    if vals("planes"):
        out.update(planes=sum(vals("planes")),plane_masked=sum(vals("plane_masked")))
    return out


def inspect(folder, digest, hints):
    m = load(folder/"meta.json")
    name, seed, entity, arm, amp = (m[k] for k in ("name","seed","entity","arm","eff_amp"))
    require(folder.parts[-3:]==(name,str(seed),f"{entity}_{arm}_a{round(amp*100):02d}"),
            "folder mismatch")
    require(m["src_sha"]==SRCSHA and amp in AMPS[arm] and m["tail_slots"]==40, "unexpected run metadata")
    guided = bool(amp)
    selected = guided or arm==NO and name in TARGETS
    ident = dict(name=name,seed=seed,entity=entity,arm=arm,eff_amp=amp)
    out = dict(ident,manifest_sha=digest,tape_sha=m["tape_sha"],n_steps=m["vjps"],readout=selected)
    if not guided:
        require(not m["oracle"] and "rings" not in m and "stems" not in m,"unexpected control graph")
        require(m["vjps"]==0 and load(folder/"step_stats.json")==[] and not (folder/"forces.json").exists(),
                "control has force steps")
        if not selected:
            return out, []
    q = hints[name]["Q"]
    rows,pairs = [],None
    if guided:
        if arm==ANTI:
            require(not m["oracle"] and "rings" not in m and "stems" not in m, "unexpected AntiTrap graph")
        else:
            graph = [sorted(r) for r in q] if arm==COORD else q
            require(m["hint_sha"]==QSHA and m["rings"]==graph, "guide and offline Q disagree")
        rows,pairs = check_steps(folder,m,q)
        out.update(summarize(rows,pairs))
    for label in ("raw","polished"):
        obs = endpoint(folder,label,q,pairs)
        require(("coord" in obs)==(entity in ("K2","LI2")),"ion file mismatch")
        out.update({k+"_"+label:v for k,v in obs.items()})
    return out,[dict(ident,**row) for row in rows]


def write_tsv(name, rows):
    keys = ["name","seed","entity","arm","eff_amp"]
    keys.extend(sorted({key for row in rows for key in row}-set(keys)))
    def fmt(x):
        if isinstance(x,(list,dict)):
            return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False)
        if isinstance(x,float):
            require(math.isfinite(x),"nonfinite TSV field")
            return format(x,".9g")
        return x
    with tempfile.NamedTemporaryFile("w",dir=HERE,encoding="utf-8",newline="",delete=False) as f:
        writer=csv.DictWriter(f,keys,delimiter="\t",lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:fmt(v) for k,v in row.items()})
    os.chmod(f.name,0o644)
    os.replace(f.name,HERE/name)


def self_test(hints):
    for entity in ("K2","LI2"):
        folder=TEAM/"exp/w1_ion_multi/7SXP/20261231"/entity
        require(manifest(folder),"missing historical control")
        for label in ("raw","polished"):
            stats=endpoint(folder,label,hints["7SXP"]["Q"])
            print("historical test only",entity,label,json.dumps(stats))
    step=dict(i=0,t=10.,env=1.,eff_amp=.12,requested_rms=1.2,vjp_rms=.005,actual_rms=.6)
    require(check_gain(step,.12)["floor"]==1 and not check_gain(step,.12)["cap_inferred"],"floor")
    require(check_gain(dict(step,actual_rms=.45),.12)["cap_inferred"],"cap")
    try:
        check_gain(dict(step,actual_rms=1.2),.12)
    except ValueError:
        pass
    else:
        raise ValueError("over-budget step accepted")
    d=np.zeros((1,8,3),dtype=F)
    c=match(d,np.array([[7.,0.,0.],[3.,0.,0.]],dtype=F))
    require(c["ion_assignment"]==[1] and c["o6_in"]==8 and c["coord"]==0.,"one gap")
    print("PASS synthetic gain, floor, cap and matching")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict",action="store_true",help="Require all 92 completed runs")
    parser.add_argument("--self-test",action="store_true",help="Read historical 7SXP solely for offline formula checks")
    args=parser.parse_args()
    require(sha(QPATH)==QSHA and sha(WAVE/"src/SHA256SUMS")==SRCSHA,"source or Q digest changed")
    hints=load(QPATH)
    if args.self_test:
        self_test(hints)
        return
    results,steps=[],[]
    tapes={}
    for path in sorted((WAVE/"results").glob("*/*/*/SHA256SUMS")):
        folder=path.parent
        digest=manifest(folder)
        if not digest:
            print("Skipping incomplete manifest",folder,file=sys.stderr)
            continue
        try:
            row, detail=inspect(folder,digest,hints)
        except Exception as e:
            raise RuntimeError(f"{folder}: {e}") from e
        tape_key=(row["name"],row["seed"],"RNA" if row["entity"]=="RNA" else "ions")
        require(tapes.setdefault(tape_key,row["tape_sha"])==row["tape_sha"],f"tape mismatch {tape_key}")
        results.append(row)
        steps.extend(detail)
    counts=(len(results),sum(bool(r["eff_amp"]) for r in results),
            sum(r["readout"] and not r["eff_amp"] for r in results),len(steps))
    print("verified, guided, no-force ion readouts, steps:",*counts)
    if args.strict:
        require(counts==(92,44,12,44*66),"incomplete snapshot")
    write_tsv("runs.tsv",results)
    write_tsv("steps.tsv",steps)


if __name__=="__main__":
    main()
