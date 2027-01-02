"""Receipt coverage and independent selected-atom reconstruction."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import pickle

import numpy as np
from scipy.spatial import KDTree
from audit_common import checked, digest, key, lines, need, read, reject, sha


def i8(a):
    v = a.is_resolved.astype(bool)
    r = np.array(a.coord[v & a.is_rna.astype(bool)], dtype=np.float64)
    p = np.array(a.coord[v & a.is_protein.astype(bool)], dtype=np.float64)
    if not len(r) or not len(p):
        return 0, 0
    def count(x, y):
        # Count each endpoint once, including many-to-one contacts.
        return int(np.count_nonzero(KDTree(y).query(x, k=1, distance_upper_bound=8.01)[0] < 8.))
    return count(r, p), count(p, r)


def references(s):
    r = s.get("reference", {})
    return {v for v in (r.get("chain_1_id"), r.get("chain_2_id")) if v}


def check_receipt(s, v):
    j = s["slot_idx"]
    need(all(s[k] == v[k] for k in ("slot_idx","pdb_id","domain","slot_sha256")), f"stale view {j}")
    ids = v["indices"]
    need(type(ids) is list and 0 < len(ids) == v["n_tokens"] <= s["crop_size"]
         and all(type(i) is int for i in ids) and 0 <= ids[0] <= ids[-1] < s["n_tokens"]
         and all(x < y for x,y in zip(ids,ids[1:])), f"indices {j}")
    need(hashlib.sha256(np.asarray(ids,dtype="<i4").tobytes()).hexdigest() == v["selection_sha256"],
         f"selection identity {j}")
    need(v["uid_complete"] is True and v["n_atoms"] >= len(ids), f"UID receipt {j}")
    for k in ("orig_i8","i8","i8_r","i8_p","n_rna","n_prot","n_atoms","attempts"):
        need(type(v[k]) is int and v[k] >= 0, f"negative count {j}")
    need(v["i8"] == v["i8_r"] + v["i8_p"] <= min(v["n_atoms"],v["orig_i8"]) and
         bool(v["i8_r"]) == bool(v["i8_p"]), f"endpoints {j}")
    if s["domain"] in ("MIXED","RNP"):
        need(not v["orig_i8"] or v["i8"] > 0, f"lost all I8 {j}")
    else:
        need(v["orig_i8"] == 0, f"unexpected RP interface {j}")
    if s["stream"] == "main":
        need(v["n_rna"] > 0, f"no RNA center {j}")
    else:
        need(v["n_rna"] == 0 and v["n_prot"] >= 20, f"1-hop {j}")
    kept = references(s) <= set(v["visible_chains"])
    reason = v["fallback_reason"]
    need(v["reference_present"] is kept and type(reason) is str and (kept or reason.strip()),
         f"silent reference failure {j}")
    need(reason in ("", "reference_not_in_assembly", "no_reference_contact", "no_resolved_reference_rna",
                    "missing_partner_after_crop", "reference_candidate_failed_i8"), f"unknown fallback {j}")
    if s["n_tokens"] <= s["full_max_tokens"]:
        need(v["method"] == "full" and v["centre"] == -1 and len(ids)==s["n_tokens"]
             and v["orig_i8"]==v["i8"], f"unexpected short crop {j}")
    else:
        need(v["method"] in ("rna_centre","reference_contact","i8_anchor","onehop_target") and
             v["centre"] in ids and 1 <= v["attempts"] <= 9+int(v["method"]=="i8_anchor"),
             f"candidate or fallback {j}")


def load(row):
    p = Path(row["bioassembly_pkl"])
    need(p.name == row["pdb_id"]+".pkl.gz" and row["release_date"] <= "2025-06-30", "assembly name")
    raw = p.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==row["pkl_sha256"], "assembly bytes")
    obj = pickle.loads(gzip.decompress(raw))
    need(obj["pdb_id"].lower()==row["pdb_id"] and len(obj["token_array"])==row["n_tokens"], "assembly identity")
    return obj


def physical(obj, s, v, parent):
    """Use the original tokens, not the candidate's cropped atoms or its UID routine."""
    a, tokens = obj["atom_array"], obj["token_array"]
    ids = v["indices"]
    indices = np.concatenate([np.asarray(tokens[j].atom_indices, dtype=np.int64) for j in ids])
    keep = np.zeros(len(a),dtype=bool)
    keep[indices] = True
    need(len(indices)==keep.sum()==v["n_atoms"], "duplicate or missing atoms")
    need(not np.intersect1d(a.ref_space_uid[keep],a.ref_space_uid[~keep]).size, "partial UID")
    center = np.asarray(tokens.get_annotation("centre_atom_index"))[ids]
    need(keep[center].all(), "center outside view")
    c = a[center]
    valid = c.is_resolved.astype(bool)
    r = valid & c.is_rna.astype(bool)
    p = valid & c.is_protein.astype(bool)
    need((int(r.sum()),int(p.sum())) == (v["n_rna"],v["n_prot"]), "center count")
    if s["stream"]=="onehop":
        need(not a.is_rna.any() and (p & np.isin(c.label_entity_id,s["target_entities"])).sum() >= 5,
             "1-hop anchor")
    seen = sorted(set(map(str,c.chain_id)))
    need(seen == v["visible_chains"] and (references(s) <= set(seen)) == v["reference_present"],
         "physical chains")
    if v["centre"] >= 0:
        idx = ids.index(v["centre"])
        need((r if s["stream"]=="main" else p)[idx], "unresolved selected center")
        if v["method"] == "reference_contact":
            mates = references(s)-{str(c.chain_id[idx])}
            allcenters = a[tokens.get_annotation("centre_atom_index")]
            have = np.isin(allcenters.chain_id, list(mates)) & allcenters.is_resolved.astype(bool)
            dist = np.linalg.norm(allcenters.coord[have].astype(np.float64)-c.coord[idx], axis=1)
            need(len(mates)==1 and np.any(dist<15.), "invalid reference contact")
    counts = i8(a[keep])
    need(counts==(v["i8_r"],v["i8_p"]) and sum(parent)==v["orig_i8"], "I8 differs on source atoms")


def pick(slots, views, number):
    if number == "full":
        return list(range(len(slots)))
    need(type(number) is int and number>=8, "need >=8 physical slots")
    strata = defaultdict(list)
    for j,s in enumerate(slots):
        cat = (s["domain"], s["n_tokens"]>s["crop_size"])
        if views:
            cat += (views[j]["method"], bool(views[j]["fallback_reason"]))
        strata[cat].append(j)
    for group in strata.values():
        group.sort(key=lambda j:key(["415",j]), reverse=True)
    ids = []
    while len(ids)<min(len(slots),number):
        for group in strata.values():
            if group and len(ids)<number:
                ids.append(group.pop())
    # Always include fallbacks and the highest atom load, in addition to the stratified sample.
    if views:
        ids.extend(j for j,v in enumerate(views) if v["fallback_reason"])
        ids.append(max(range(len(views)),key=lambda j:views[j]["n_atoms"]))
    return sorted(set(ids))


def check_physical(slots, src, views, number, replay):
    by = defaultdict(list)
    for j in pick(slots,views,number):
        by[slots[j]["pdb_id"]].append(j)
    compact = []
    for pid, jobs in sorted(by.items()):
        obj = load(src[pid])
        parent = i8(obj["atom_array"])
        sampler = replay(obj) if replay else None
        for j in jobs:
            s = slots[j]
            v = views[j] if views else sampler.draw(s)
            check_receipt(s,v)
            physical(obj,s,v,parent)
            if views and sampler:
                need(sampler.draw(s)==v, f"actual crop not reproducible {j}")
            compact.append([j,v["selection_sha256"],v["orig_i8"],v["i8"]])
    return dict(n=len(compact), assemblies=len(by), measured_sha256=key(compact),
                orig_positive=sum(z[2]>0 for z in compact), lost=sum(z[2]>0 and not z[3] for z in compact))


def audit(data, slots, src, number, replay, prev):
    path = data/"crop_replay.jsonl"
    views = list(lines(path))
    need(len(views)==len(slots)==21874, "view coverage")
    orig, totals, missed = {}, Counter(), Counter()
    for s,v in zip(slots,views):
        check_receipt(s,v)
        k = s["pdb_id"]
        need(orig.setdefault(k,v["orig_i8"])==v["orig_i8"], "inconsistent parent")
        totals[s["domain"]] += int(v["orig_i8"]>0)
        missed[s["domain"]] += int(not v["reference_present"])
    pos = next(v for v in views if v["i8"]>0 and v["domain"]=="MIXED")
    neg = dict(pos, i8=0, i8_r=0, i8_p=0)
    reject(lambda: check_receipt(slots[pos["slot_idx"]], neg), "lost I8")
    for kw in (dict(uid_complete=False),dict(selection_sha256="0"*64),
               dict(visible_chains=[],reference_present=False,fallback_reason="")):
        reject(lambda: check_receipt(slots[pos["slot_idx"]],dict(pos,**kw)), "view tamper")
    fixture = read(data/"legacy395.json")
    old = set()
    for v in lines(checked(prev, "6ad2f8ffb7fd0314753b9cf0db6d096e6ca59191f94196c5268a5ba39f157f17")):
        if v["i8"]>0:
            need(orig[v["k"]]>0,"known positive contact erased in parent")
        if v["cutoff"]==512 and v["dom"]=="MIXED" and v["crop"] and v["fullprot"] and not v["i8"]:
            old.add(v["j"])
    need(len(fixture)==len(old)==395 and {x[0] for x in fixture}==old and
         all(digest(h) and n>0 for _,h,n in fixture), "legacy 395 receipts")
    return dict(rows=len(views),positive=dict(totals),missing_ref=dict(missed),lost=0,legacy=len(old),
                view_sha256=sha(path),negative_cases=4,
                physical=check_physical(slots,src,views,number,replay))

