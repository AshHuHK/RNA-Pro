"""Generate the same immutable 2500-step tape for both arms. No legacy schedule prefix."""
import csv
import heapq
from collections import Counter, defaultdict
from fractions import Fraction
import numpy as np

from contracts import (ALLOC_SHA, DATA, F, TAGS, SEED, canon, pinned, require,
                       rows, save, seed, sha, sources, write_bytes)

QUOTA = {"RNA":7600, "RNP":10400, "MIXED":2000}
CAPS = (4000, 4000, 2400)
MAIN = 20000
TOTAL = 2500
AUX = 1874


def allocate(src):
    exp = {x["pdb_id"]: x["expected"] for x in rows(F/"exposure.jsonl")}
    labels = {x["k"]: x["ribKW"] for x in rows(TAGS)}
    component = {x["pdb_id"]: x["component"] for x in rows(F/"folds.jsonl")}
    count = {k:1 for k,v in src.items() if v["domain"] in QUOTA}
    require(len(count)==8516 and count.keys()==labels.keys()==exp.keys()==component.keys(), "pool mismatch")
    tags = {k: [j for j,m in enumerate((labels[k],src[k]["rna_layout_len"]>1500,
                                        component[k]=="1a34")) if m] for k in count}
    totals = Counter(j for v in tags.values() for j in v)
    queues = {d:[] for d in QUOTA}
    r = np.random.default_rng(411)

    def push(k):
        d = src[k]["domain"]
        weight = max(exp[k]-1,0)+.5
        if count[k] < (18 if d=="RNA" else 14):
            heapq.heappush(queues[d], ((count[k]-1+float(r.uniform(.3,.7)))/weight,k))
    for k in count:
        push(k)
    order = [d for d,n in QUOTA.items() for _ in range(n-sum(src[k]["domain"]==d for k in count))]
    r.shuffle(order)
    for d in order:
        while queues[d]:
            _, k = heapq.heappop(queues[d])
            if any(totals[j]>=CAPS[j] for j in tags[k]):
                continue
            totals.update(tags[k])
            count[k] += 1
            push(k)
            break
        else:
            raise ValueError("unsatisfiable quota")
    require(sha(canon(count))==ALLOC_SHA and tuple(totals[i] for i in range(3))==CAPS, "allocation")
    return count, component


def references(src):
    refs = defaultdict(list)
    for v in csv.DictReader(pinned(F/"index.tsv").decode().splitlines(),delimiter="\t"):
        k = v["pdb_id"]
        if k in src and src[k]["domain"] in QUOTA:
            chains = [a["chain_id"] for a in src[k]["rna_chains"]]
            n = sum(v[t] in chains for t in ("chain_1_id","chain_2_id"))
            if n:
                refs[k].append(v)
    return refs


def draw(src, count):
    blocks = [[] for _ in range(5)]
    for domain,quota in QUOTA.items():
        pool = [k for k,n in count.items() if src[k]["domain"]==domain for _ in range(n)]
        require(len(pool)==quota, "quota")
        np.random.default_rng(seed(domain,"pool")).shuffle(pool)
        for i,block in enumerate(blocks):
            block.extend(pool[i::5])
    out = []
    for j,block in enumerate(blocks):
        rng = np.random.default_rng(seed(j,"block"))
        rng.shuffle(block)
        # Swap only inside this 500-step block. No change in any count.
        for i in range(len(block)):
            if block[i] in block[i//8*8:i]:
                for other in rng.permutation(len(block)):
                    t = int(other)
                    if (block[t] not in block[i//8*8:i//8*8+8] and
                            block[i] not in block[t//8*8:t//8*8+8]):
                        block[i],block[t] = block[t],block[i]
                        break
                else:
                    raise ValueError("duplicate repair failed")
        out.extend(block)
    require(all(len(set(out[i:i+8]))==8 for i in range(0,len(out),8)), "duplicate PDB per step")
    return out


def make():
    src = sources()
    count, component = allocate(src)
    refs = references(src)
    require(all(refs[k] for k in count), "no reference with physical RNA chain")
    for k in refs:
        np.random.default_rng(seed("ref",k)).shuffle(refs[k])
    main = draw(src,count)
    aux = [k for k,v in src.items() if v["domain"]=="ONEHOP_RBP"]
    np.random.default_rng(seed("aux")).shuffle(aux)
    aux.append(aux[0])
    cycles = []
    for j in range(5):
        block = [1,2,3,4]*125
        np.random.default_rng(seed("cycle",j)).shuffle(block)
        cycles.extend(block)
    slots,onehop,steps = [],[],[]
    seen = Counter()
    for step,ncycle in enumerate(cycles,1):
        has_aux = step*937//TOTAL != (step-1)*937//TOTAL
        a = Fraction(125,937) if has_aux else Fraction(0)
        each = (1-a)/4
        sm = dict(step=step,n_cycle=ncycle,main_per_rank=4,aux_per_rank=int(has_aux),
                  main_micro_loss_multiplier=float(each),aux_micro_loss_multiplier=float(a))
        steps.append(sm)
        for mi in range(8+2*int(has_aux)):
            is_aux = mi>=8
            idx = MAIN+len(onehop) if is_aux else len(slots)
            k = aux[idx-MAIN] if is_aux else main[idx]
            v = src[k]
            tag = f"v4s1|{SEED}|{idx}|{k}"
            s = dict(slot_idx=idx, step=step, pdb_id=k, domain=v["domain"], n_cycle=ncycle,
                     stream="onehop" if is_aux else "main", rank_owner=mi-8 if is_aux else mi//4,
                     local_mi=4 if is_aux else mi%4, slot_seed_tag=tag, trunk_seed=seed("trunk",tag),
                     diff_seed=seed("diff",tag), crop_seed=seed("crop",tag), msa_seed=seed("msa",tag),
                     msa_on=not is_aux and seed("msa",tag)>=2**30,
                     crop_size=512 if is_aux else 640, full_max_tokens=512 if is_aux else 640,
                     n_tokens=v["n_tokens"], pkl_sha256=v["pkl_sha256"], release_date=v["release_date"],
                     loss_multiplier=float(a if is_aux else each))
            if is_aux:
                s["target_entities"]=v["target_entities"]
            else:
                s["reference"]=refs[k][seen[k]%len(refs[k])]
                s["comp_id"]=component[k]
            seen[k]+=1
            s["slot_sha256"]=sha(canon(s))
            (onehop if is_aux else slots).append(s)
    require(len(slots)==MAIN and len(onehop)==AUX and len(seen)==10389, "coverage")
    return dict(seed=SEED,slots=slots,onehop_slots=onehop), steps, count


def encoded_steps(steps):
    return b"".join(canon(s)+b"\n" for s in steps)


def verify():
    tape, steps, count = make()
    for filename,b in (("schedule.json",canon(tape)+b"\n"),("allocation.json",canon(count)+b"\n"),
                       ("steps.jsonl",encoded_steps(steps))):
        require((DATA/filename).read_bytes()==b, "not the signed V4 tape: "+filename)
    return tape,steps


if __name__=="__main__":
    tape, steps, count = make()
    save(DATA/"allocation.json",count)
    write_bytes(DATA/"steps.jsonl",encoded_steps(steps))
    save(DATA/"schedule.json",tape)
    verify()
    print("PASS", len(tape["slots"]), len(tape["onehop_slots"]), ALLOC_SHA)

