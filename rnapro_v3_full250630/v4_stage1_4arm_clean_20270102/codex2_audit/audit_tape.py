"""Independent, read-only audit of the materialized tape. No schedule generator imports."""
import csv
from collections import Counter, defaultdict
from datetime import date
from fractions import Fraction
from pathlib import Path
import numpy as np
from audit_common import ALLOC, CAPS, LIMITS, QUOTA, checked, key, lines, need, read, reject, sha

PINS = {
    "catalog.jsonl": "5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a",
    "onehop_final.jsonl": "ba6365b84893b77ab89bceb6e7e00a887ba9a1c62d866a18da1d91aad15a4812",
    "folds.jsonl": "e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438",
    "index.tsv": "53d80612212edfc3f13756057f51f2fc53eb7dec694474bc3341d644fcef85ef",
}
TAG_SHA = "4fea41983e8fc86f8f5c4e72ba112f0cb28b04e250b77299e7e9e8a19c3f6887"
MSA_SHA = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
FILES = ("schedule.json", "steps.jsonl", "allocation.json")


def seed(*args):
    return int(key([20270102, *args])[:8], 16)


def sources(freeze, tags):
    for f, h in PINS.items():
        checked(freeze/f, h)
    keywords = {r["k"]: r["ribKW"] for r in lines(checked(tags, TAG_SHA))}
    components = {r["pdb_id"]: r["component"] for r in lines(freeze/"folds.jsonl")}
    main = {r["pdb_id"]: r for r in lines(freeze/"catalog.jsonl")}
    aux = {r["pdb_id"]: r for r in lines(freeze/"onehop_final.jsonl")}
    need(len(main) == 8516 and keywords.keys() == main.keys() == components.keys() and
         len(aux) == 1873 and not main.keys() & aux.keys(), "pool identity")
    need(all(date.fromisoformat(r["release_date"]) <= date(2025, 6, 30) for r in (*main.values(), *aux.values())),
         "release window")
    return main, aux, components, keywords


def refs(freeze, main):
    physical = {k: {c["chain_id"] for c in v["rna_chains"]} for k, v in main.items()}
    rows = defaultdict(list)
    with (freeze/"index.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = r["pdb_id"]
            if {r["chain_1_id"], r["chain_2_id"]} & physical[k]:
                rows[k].append(r)
    need(rows.keys() == main.keys(), "missing RNA reference")
    for k, block in rows.items():
        np.random.default_rng(seed("ref", k)).shuffle(block)
    return rows


def check_slot(s, pos, rank, local, step, cycle, src, aux, weight):
    pid = s["pdb_id"]
    tag = f"v4s1|20270102|{pos}|{pid}"
    size = 512 if aux else 640
    expected = {k: src[pid][k] for k in ("domain", "release_date", "pkl_sha256", "n_tokens")}
    expected.update(slot_idx=pos, rank_owner=rank, local_mi=local, step=step, n_cycle=cycle,
                    stream="onehop" if aux else "main", crop_size=size, full_max_tokens=size,
                    slot_seed_tag=tag, loss_multiplier=float(weight),
                    msa_on=not aux and seed("msa", tag) >= 2**30)
    expected.update({k+"_seed": seed(k, tag) for k in ("trunk", "crop", "msa", "diff")})
    for k, v in expected.items():
        need(type(s[k]) is type(v) and s[k] == v, f"slot {pos} incorrect {k}")
    need(s["slot_sha256"] == key({k:v for k,v in s.items() if k != "slot_sha256"}), f"slot digest {pos}")


def check_step(block, row, t):
    pids = [s["pdb_id"] for s in block]
    need(len(pids) == len(set(pids)), f"duplicate PDB at step {t}")
    a = Fraction(125, 937) if (t*937)//2500 > ((t-1)*937)//2500 else Fraction(0)
    each = (1-a)/4
    need(row["step"] == t and row["main_per_rank"] == 4 and row["aux_per_rank"] == int(a > 0)
         and row["aux_micro_loss_multiplier"] == float(a) and row["main_micro_loss_multiplier"] == float(each)
         and len(block) == 8+2*int(a>0), f"step {t} weight")
    for rank in (0, 1):
        r = [s for s in block if s["rank_owner"] == rank]
        need(sorted(s["local_mi"] for s in r) == list(range(4+int(a>0))) and
             abs(sum(s["loss_multiplier"] for s in r)-1) < 1e-12, f"step {t} rank {rank}")
    return each, a


def audit(data, freeze, tags):
    main, aux, comps, rib = sources(freeze, tags)
    before = {k:sha(data/k) for k in FILES}
    tape, steps = read(data/FILES[0]), list(lines(data/FILES[1]))
    count = read(data/FILES[2])
    need(tape["seed"] == 20270102 and len(steps) == 2500, "seed or steps")
    x, y = tape["slots"], tape["onehop_slots"]
    c = Counter(v["pdb_id"] for v in x)
    d = Counter(v["pdb_id"] for v in y)
    need(len(x) == 20000 and c == count and key(c) == ALLOC and c.keys() == main.keys(), "main allocation")
    need(len(y) == 1874 and d.keys() == aux.keys() and sorted(d.values()) == [1]*1872+[2], "aux pool")
    need(all(1 <= n <= LIMITS[main[k]["domain"]] for k,n in c.items()), "per-PDB cap")
    caps = tuple(sum(n for k,n in c.items() if fn(k)) for fn in
                 (lambda k: rib[k], lambda k: main[k]["rna_layout_len"]>1500, lambda k: comps[k]=="1a34"))
    need(caps == CAPS, "overlapping caps")
    ref = refs(freeze, main)
    counts = Counter()
    order = list(aux)
    np.random.default_rng(seed("aux")).shuffle(order)
    need([u["pdb_id"] for u in y] == order+[order[0]], "fixed auxiliary tape")
    paired = 0
    total = Fraction(0)
    windows = []
    cycles = []
    for j in range(5):
        u = Counter(s["domain"] for s in x[j*4000:(j+1)*4000])
        need(u == {k:v//5 for k,v in QUOTA.items()}, f"domain mix {j}")
        cycle = [1,2,3,4]*125
        np.random.default_rng(seed("cycle", j)).shuffle(cycle)
        cycles.extend(cycle)
        windows.append(dict(u))
    for i, row in enumerate(steps):
        t = i + 1
        need(row["n_cycle"] == cycles[i], f"recycling seed at {t}")
        group = x[8*i:8*i+8]
        n_aux = int(t*937//2500 != i*937//2500)
        extra = y[2*paired:2*(paired+n_aux)]
        each, a = check_step(group+extra, row, t)
        total += a
        for z, s in enumerate(group):
            check_slot(s, i*8+z, z//4, z%4, t, cycles[i], main, False, each)
            k = s["pdb_id"]
            need(s["comp_id"] == comps[k] and s["reference"] == ref[k][counts[k] % len(ref[k])],
                 f"unanchored reference {s['slot_idx']}")
            counts[k] += 1
        for rank, s in enumerate(extra):
            check_slot(s, 20000+2*paired+rank, rank, 4, t, cycles[i], aux, True, a)
            need(s["target_entities"] == aux[s["pdb_id"]]["target_entities"], "aux reference")
        paired += n_aux
    need(paired == 937 and total/2500 == Fraction(1,20) and counts == c, "onehop integral")
    wrong = dict(x[0], msa_on=not x[0]["msa_on"])
    wrong["slot_sha256"] = key({k:v for k,v in wrong.items() if k!="slot_sha256"})
    reject(lambda: check_slot(wrong,0,0,0,1,cycles[0],main,False,Fraction(1,4)), "rehashed MSA flip")
    reject(lambda: check_step([x[0], x[0]] + x[2:8], steps[0], 1), "repeated step target")
    reject(lambda: check_step(x[:8], dict(steps[0],main_micro_loss_multiplier=.125),1), "wrong weight")
    need(before == {k:sha(data/k) for k in FILES}, "data changed during audit")
    return dict(files=before, slots=len(x), quota=windows, caps=caps, pdb=len(c), paired=paired,
                aux_weight=str(total/2500), drop_count=sum(not r["msa_on"] for r in x),
                alloc=key(c), cycle=dict(Counter(cycles)), negatives=3), x, y, {**main, **aux}

