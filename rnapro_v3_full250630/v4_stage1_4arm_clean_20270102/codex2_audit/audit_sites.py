"""Adversarial test of physical C1' selection using original atoms."""
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
from audit_common import key,need,reject
from audit_crop import load
from audit_runs import td


def check(bio,view,selected,features):
    import prefetch_v4
    truth=bio["atom_array"]
    mask=truth.is_resolved.astype(bool)&truth.is_rna.astype(bool)&(truth.atom_name=="C1'")
    def tags(a):
        return list(zip(a.asym_id_int.tolist(),a.res_id.tolist()))
    full=Counter(k for k,b in zip(tags(truth),mask) if b)
    here=tags(selected)
    rows={s for s,rna in zip(here,selected.is_rna) if rna}
    pick=[name=="C1'" and bool(rna) and bool(v) and full[k]==1
          for k,name,v,rna in zip(here,selected.atom_name,selected.is_resolved,selected.is_rna)]
    arrays,meta=prefetch_v4.physical_sites(bio,view,selected,features)
    need(arrays["c1_mask"].dtype==torch.bool and arrays["c1_mask"].tolist()==pick,"physical C1' identity")
    need(arrays["orig_res_id"].tolist()==selected.res_id.tolist() and
         arrays["asym_id"].tolist()==selected.asym_id_int.tolist(),"physical identity")
    ambiguous=sum(full[k]>1 for k in rows)
    need(meta==dict(site_sha256=td(arrays),c1=sum(pick),c1_missing=len(rows)-sum(pick)-ambiguous,
                    c1_ambiguous=ambiguous,rna_sites=len(rows)),"C1' audit counters")
    return meta


def mock():
    import prefetch_v4
    # Duplicate in the source, only one copy in-view. Include a missing site, an unresolved
    # atom, equal residue numbers across distinct chains, a protein and one true joint site.
    cols=dict(asym_id_int=[3,3,7,3,3,3,3,3,3],res_id=[4,4,4,17,17,29,41,56,77],
              atom_name=["C1'","C1'","C1'","P","C1'","C1'","C1'","C4'","C1'"],
              is_resolved=[1,1,1,1,1,0,1,1,1],is_rna=[1,1,1,1,1,1,0,1,1],
              is_protein=[0,0,0,0,0,0,1,0,0],ref_space_uid=[0,1,2,3,3,4,5,6,7])
    class A(SimpleNamespace):
        def __len__(self):
            return len(self.res_id)
    full=A(**{k:np.array(v) for k,v in cols.items()})
    ids=[0,2,3,4,5,6,7,8]
    selected=A(**{k:v[ids] for k,v in vars(full).items()})
    view=dict(indices=ids,n_tokens=len(ids))
    bio=dict(atom_array=full,token_array=[SimpleNamespace(atom_indices=[i]) for i in range(len(full))])
    f=dict(atom_to_token_idx=torch.arange(len(ids)),asym_id=torch.tensor(selected.asym_id_int),
           residue_index=torch.tensor(selected.res_id),pae_rep_atom_mask=torch.ones(len(ids)))
    meta=check(bio,view,selected,f)
    need((meta["c1"],meta["c1_missing"],meta["c1_ambiguous"])==(3,2,1),"adversarial sites")
    for field in ("asym_id","residue_index"):
        modified=dict(f)
        modified[field]=torch.arange(len(ids))
        reject(lambda:prefetch_v4.physical_sites(bio,view,selected,modified),"compacted "+field)
    altered=A(**vars(selected))
    altered.atom_name=altered.atom_name.copy()
    altered.atom_name[0]="P"
    reject(lambda:prefetch_v4.physical_sites(bio,view,altered,f),"tampered source")
    return meta


def exercise(slots,views,src):
    from crop_safe import select
    rows={}
    for j in (18709,7852,21104,2,4562):
        v=views[j]
        s=slots[j]
        obj=load(src[s["pdb_id"]])
        tokens,a=select(obj,np.asarray(v["indices"],dtype=np.int64))
        c=a[tokens.get_annotation("centre_atom_index")]
        f=dict(atom_to_token_idx=torch.repeat_interleave(torch.arange(len(c)),
               torch.tensor([len(t.atom_indices) for t in tokens])),
               asym_id=torch.from_numpy(c.asym_id_int.astype('int64')),
               residue_index=torch.from_numpy(c.res_id.astype('int64')))
        m=check(obj,v,a,f)
        if j==18709:
            need(m["c1"]==6 and v["n_rna"]==37,"mixed centers no longer distinguish PAE from C1'")
        rows[j]=m
    return dict(real=rows,mock=mock(),negative=3)
