"""Synthetic query displacement, modality dropout and positive training examples."""
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.nn.functional as F

from audit_common import need, reject, checked, read
from audit_crop import load


def fixtures():
    import prefetch_v4 as pf
    q = torch.tensor([1,7,15,23,11,9])
    r = torch.tensor([True,True,False,True,False,False])
    for on in (True, False):
        for loc in (-1,0,2):
            x = {"msa":torch.stack([q+1,q+2,q+3]), "has_deletion":torch.ones(3,6),
                 "deletion_value":torch.ones(3,6)*.3, "deletion_mean":torch.ones(6)*.7,
                 "profile":torch.full((6,32),1/32)}
            if loc >= 0:
                x["msa"][loc] = q
                for name in ("has_deletion","deletion_value"):
                    x[name][loc] = 0.
            old = {k:v.clone() for k,v in x.items()}
            got = pf.enforce_query(x,q,r,on)
            need(got==loc and torch.equal(x["v4_true_query"],q), "query provenance")
            for name in ("msa","has_deletion","deletion_value"):
                row = q if name=="msa" else torch.zeros_like(q)
                y = old[name].clone()
                if loc<0:
                    y = torch.cat([row[None],y[:-1]],0)
                elif loc:
                    y[0], y[loc] = old[name][loc], old[name][0]
                if not on:
                    y[:,r] = row[r].to(y.dtype)
                need(torch.equal(y,x[name]), "row movement "+name)
            if not on:
                old["profile"][r] = F.one_hot(q[r],32).float()
                old["deletion_mean"][r] = 0.
            for k in ("deletion_mean","profile"):
                need(torch.equal(x[k],old[k]), "profile dirty or protein changed")
    reject(lambda:pf.enforce_query(x,q+32,r,False), "invalid query alphabet")
    def tpl(k, rd, ref):
        return pf.check_template([dict(selected_templates=[dict(pdb=k,release_date=rd)])],
                                 dict(pdb_id="aaaa",release_date="2024-06-30"),ref)
    bound = date(2024,6,30)-timedelta(days=60)
    dates = {"zzzz":bound,"aaaa":bound}
    need(tpl("zzzz",bound.isoformat(),dates)==1, "Q-60 inclusive")
    reject(lambda:tpl("aaaa",bound.isoformat(),dates), "self hit")
    late = bound + timedelta(days=1)
    reject(lambda:tpl("zzzz",late.isoformat(),{"zzzz":late}), "Q-59")
    reject(lambda:tpl("zzzz",bound.isoformat(),{}), "missing source date")
    return dict(query_paths=6,negative_cases=4)


def actual(slots, src, scratch):
    import host
    import prefetch_v4 as pf
    import crop_safe as crop
    # Use two legal slots of the same RNA, identical crop and different MSA switches.
    mapping = read(pf.MSA)
    seen = {}
    for s in slots:
        k = s["pdb_id"]
        if s["domain"]!="RNA" or not 16<=s["n_tokens"]<=160 or len(src[k]["rna_chains"])!=1:
            continue
        seq = src[k]["rna_chains"][0]["sequence"]
        if seq in mapping and set(seq)<=set("ACGU"):
            seen.setdefault(k,{})[s["msa_on"]] = s
    pairs = sorted(k for k,g in seen.items() if len(g)==2)
    need(pairs, "no real paired controls")
    pf.start_worker(scratch)
    need(pf._CTX["tpl"].global_cutoff_date_only==date(2025,6,30),"global cutoff drift")
    from protenix.data.msa.msa_utils import MSACore
    from protenix.data.constants import RNA_CHAIN
    for k in pairs[:12]:
        bio = load(src[k])
        draw = crop.Sampler(bio)
        centres = bio["atom_array"][bio["token_array"].get_annotation("centre_atom_index")]
        r = torch.from_numpy(centres.is_rna.astype(bool))
        seq = src[k]["rna_chains"][0]["sequence"]
        ids = torch.from_numpy(centres.res_id[r.numpy()].astype("int64"))-1
        q = torch.tensor(MSACore.sequences_to_array([seq],RNA_CHAIN)[0][0])[ids]
        rows = []
        for on in (False,True):
            s = seen[k][on]
            view = draw.draw(s)
            d = pf.build_sample(s,view)
            f = d["ifd"]
            need(torch.equal(f["v4_true_query"][r],q) and torch.equal(f["msa"][0,r],q),"real query")
            for _ in range(4):
                part = host.sample_query(f,dict.fromkeys(host.MSA_FIELDS,-2))
                need(torch.equal(part["msa"][0,r],q),"query dropped at recycle")
            if not on:
                need((f["msa"][:,r]==q).all() and not f["deletion_mean"][r].any() and
                     torch.equal(f["profile"][r],F.one_hot(q.long(),32)), "off profile reconstruction")
            rows.append(dict(slot=s["slot_idx"],n=len(f["msa"]),active=on,
                             real_hits=int((f["msa"][:,r]!=q).any(-1).sum()),view=view["selection_sha256"]))
        if rows[1]["real_hits"]:
            need(rows[0]["view"]==rows[1]["view"] and rows[0]["real_hits"]==0, "unpaired examples")
            return rows
    raise ValueError("no non-query row in paired trial")

