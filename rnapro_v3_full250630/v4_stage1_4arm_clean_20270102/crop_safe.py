"""Reference-aware complete-UID crops. Only positive, pinned assembly inputs."""
from __future__ import annotations

import gzip
import pickle
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch
from contracts import require, setup, sha, seed

setup()
from protenix.utils.cropping import CropData


def load_bio(row):
    data = Path(row["bioassembly_pkl"]).read_bytes()
    require(sha(data)==row["pkl_sha256"], "assembly digest")
    bio = pickle.loads(gzip.decompress(data))
    require(str(bio["pdb_id"]).lower()==row["pdb_id"], "assembly id")
    require(len(bio["token_array"])==row["n_tokens"], "token count")
    return bio


def interface(a):
    """Unique endpoints and one nearest opposite atom for every RNA endpoint."""
    good = a.is_resolved.astype(bool)
    r = np.flatnonzero(good & a.is_rna.astype(bool))
    p = np.flatnonzero(good & a.is_protein.astype(bool))
    empty = np.empty(0,dtype=np.int64)
    if not len(p) or not len(r):
        return empty,empty,empty
    d, j = cKDTree(a.coord[p]).query(a.coord[r],distance_upper_bound=8.)
    r, j = r[d<8.], j[d<8.]
    if not len(r):
        return empty,empty,empty
    dp = cKDTree(a.coord[r]).query(a.coord[p],distance_upper_bound=8.)[0]
    return r,p[dp<8.],p[j]


def select(bio, ids):
    t,a = bio["token_array"],bio["atom_array"]
    if len(ids)==len(t):
        require(np.array_equal(ids,np.arange(len(t))),"not full selection")
        return t,a
    return CropData.select_by_token_indices(t,a,torch.as_tensor(ids,dtype=torch.long))


def digest(ids):
    return sha(np.asarray(ids,dtype="<i4").tobytes())


def validate_view(bio, slot, ids, orig_i8, receipt=None):
    """Recheck atom closure on the actual returned view, also on the training path."""
    ids = np.asarray(ids)
    n = len(bio["token_array"])
    require(ids.ndim==1 and np.issubdtype(ids.dtype,np.integer) and
            0<len(ids)<=slot["crop_size"] and ids[0]>=0 and ids[-1]<n and
            (np.diff(ids)>0).all(), "indices")
    t,a = select(bio,ids)
    full = bio["atom_array"]
    require(len(t)==len(ids) and len(a)>0, "crop shape")
    c = a[t.get_annotation("centre_atom_index")]
    if len(ids)<n:
        unique, counts = np.unique(a.ref_space_uid,return_counts=True)
        u, f = np.unique(full.ref_space_uid,return_counts=True)
        require(np.array_equal(counts,f[np.searchsorted(u,unique)]), "partial ref_space_uid")
    rm = c.is_rna.astype(bool)&c.is_resolved.astype(bool)
    pm = c.is_protein.astype(bool)&c.is_resolved.astype(bool)
    if slot["stream"]=="onehop":
        require(not a.is_rna.any() and pm.sum()>=20 and
                (pm & np.isin(c.label_entity_id,slot["target_entities"])).sum()>=5,"onehop target")
    else:
        require(rm.any(), "no resolved RNA centre")
    r,p,_ = interface(a)
    i8 = len(r)+len(p)
    if slot["domain"] in ("MIXED","RNP") and orig_i8>0:
        require(i8>0,"lost 8A interface")
    ref = slot.get("reference",{})
    targets = {ref.get(k,"") for k in ("chain_1_id","chain_2_id")} - {""}
    present = set(map(str,np.unique(c.chain_id)))
    result = dict(slot_idx=slot["slot_idx"],pdb_id=slot["pdb_id"],domain=slot["domain"],
                  slot_sha256=slot["slot_sha256"],indices=ids.tolist(),selection_sha256=digest(ids),
                  n_tokens=len(ids),n_atoms=len(a),n_rna=int(rm.sum()),n_prot=int(pm.sum()),
                  orig_i8=orig_i8,i8=i8,i8_r=len(r),i8_p=len(p),reference_present=targets<=present,
                  visible_chains=sorted(present),uid_complete=True)
    if receipt is not None:
        require(all(receipt.get(k)==v for k,v in result.items()),"view differs from receipt")
        require(result["reference_present"] or bool(receipt["fallback_reason"]), "silent reference loss")
    return t,a,result


class Sampler:
    def __init__(self,bio):
        self.bio=bio
        self.t,self.a=bio["token_array"],bio["atom_array"]
        self.c=self.a[self.t.get_annotation("centre_atom_index")]
        self.valid=self.c.is_resolved.astype(bool)
        self.rna=np.flatnonzero(self.valid&self.c.is_rna.astype(bool))
        r,p,mate=interface(self.a)
        self.orig=len(r)+len(p)
        self.ar,self.mate=r,mate
        # Group by centre UID, then validate all selected atoms against the full assembly.
        self.uids,self.groups=np.unique(self.c.ref_space_uid,return_inverse=True)
        self.groups=self.groups.reshape(-1)
        if len(self.c)>512:
            # Fast path verified for every selected atom again in validate_view.
            self.uid_to_pos={int(uid):i for i,uid in enumerate(self.uids)}
        self.contact_cache={}

    def nearby(self, point, limit, required):
        d = np.sum((self.c.coord.astype(np.float64)-point)**2,axis=1)
        d[~self.valid]=np.inf
        score=np.full(len(self.uids),np.inf)
        np.minimum.at(score,self.groups,d)
        if required:
            score[[self.uid_to_pos[u] for u in required]]=-1.
        order=np.argsort(score,kind="stable")
        counts=np.bincount(self.groups)
        keep=order[np.cumsum(counts[order])<=limit]
        return np.flatnonzero(np.isin(self.groups,keep))

    def targets(self, refs):
        """Target a resolved RNA centre near its reference partner, if possible."""
        if refs in self.contact_cache:
            return self.contact_cache[refs]
        idx=self.rna[np.isin(self.c.chain_id[self.rna],refs)]
        hits=[]
        if len(refs)==2 and len(idx):
            for key in refs:
                here=idx[self.c.chain_id[idx]==key]
                other=np.flatnonzero(self.valid&(self.c.chain_id==(refs[1] if refs[0]==key else refs[0])))
                if len(here) and len(other):
                    d=cKDTree(self.c.coord[other]).query(self.c.coord[here],distance_upper_bound=15.)[0]
                    hits.extend(here[d<15.].tolist())
        self.contact_cache[refs]=(np.asarray(hits,dtype=int),idx)
        return self.contact_cache[refs]

    def choices(self,slot):
        rng=np.random.default_rng(slot["crop_seed"])
        if slot["stream"]=="onehop":
            target=np.flatnonzero(self.valid & self.c.is_protein.astype(bool) &
                                np.isin(self.c.label_entity_id,slot["target_entities"]))
            for k in rng.permutation(target)[:9]:
                yield int(k),"onehop_target","",[]
            return
        v=slot["reference"]
        refs=tuple(x for x in (v["chain_1_id"],v["chain_2_id"]) if x)
        hits,idx=self.targets(refs)
        if len(hits):
            source,reason=hits,""
        elif len(idx):
            source,reason=idx,"no_reference_contact" if len(refs)>1 else ""
        else:
            source,reason=self.rna,"no_resolved_reference_rna"
        require(len(source)>0,"missing resolved RNA")
        for k in rng.permutation(source)[:9]:
            yield int(k),"reference_contact" if len(hits) else "rna_centre",reason,[]

    def draw(self,slot):
        limit=slot["crop_size"]
        if len(self.t)<=limit:
            ids=np.arange(len(self.t))
            _,_,record=validate_view(self.bio,slot,ids,self.orig)
            return dict(record,method="full",centre=-1,attempts=1,
                        fallback_reason="" if record["reference_present"] else "reference_not_in_assembly")
        best=None
        tries=0
        for k,method,why,required in self.choices(slot):
            tries+=1
            ids=self.nearby(self.c.coord[k],limit,required)
            if not len(ids) or k not in ids:
                continue
            if slot["stream"]=="onehop":
                pm=self.valid[ids]&self.c.is_protein[ids].astype(bool)
                if pm.sum()<20 or (pm & np.isin(self.c.label_entity_id[ids],slot["target_entities"])).sum()<5:
                    continue
            if self.orig and slot["domain"] in ("RNP","MIXED"):
                _,a=select(self.bio,ids)
                if not len(interface(a)[0]):
                    continue
            _,_,val=validate_view(self.bio,slot,ids,self.orig)
            if not val["reference_present"]:
                why="missing_partner_after_crop"
            rec=dict(val,method=method,centre=k,attempts=tries,fallback_reason=why)
            if val["reference_present"]:
                return rec
            if best is None or val["i8"]>best["i8"]:
                best=rec
        if best is not None:
            return dict(best,attempts=tries)
        require(self.orig and slot["stream"]=="main","no legal crop")
        # Force both physical endpoints of an actual contact and a resolved RNA centre.
        r=int(self.ar[seed(slot["crop_seed"],"fallback")%len(self.ar)])
        p=int(self.mate[np.searchsorted(self.ar,r)])
        k=int(self.rna[np.argmin(np.linalg.norm(self.c.coord[self.rna]-self.a.coord[r],axis=1))])
        group=[int(self.a.ref_space_uid[r]),int(self.a.ref_space_uid[p]),int(self.c.ref_space_uid[k])]
        ids=self.nearby(self.a.coord[r],limit,group)
        _,_,rec=validate_view(self.bio,slot,ids,self.orig)
        return dict(rec,method="i8_anchor",centre=k,attempts=tries+1,
                    fallback_reason="reference_candidate_failed_i8")

