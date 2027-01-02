"""CPU workers for A1. Select one approved view, rebuild MSA, then Q−60 protein templates."""
from __future__ import annotations

import io
import os
import random
import tempfile
import time
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import date,timedelta
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from contracts import (HUB, MSA, RT, ROOT, P2, file_sha, pinned, require, seed,
                       setup, sources)
from host import MSA_FIELDS, digest_tensors

FILES = {
    RT/"common/seq_to_pdb_index.json":"c5ec011e2087f8e642d53552763c6d632430d1c677776bc0222a51e834829aa4",
    RT/"common/obsolete_to_successor.json":"2bc08348d0efba438c109bb27be6fa25b611d371c60b8a8da3de387a4a0698ad",
    RT/"common/release_date_cache.json":"8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142",
    HUB/"shared_code/fast_msa_v3.py":"c458d444fef05bcca264836b141f46c417a9d35ee83a254fde562ce71a99d177",
    P2/"p2_assembly_dataset.py":"79520da5b4e3d9eb04a9ccb6f884729d211df9bf0978759d201c602ceaddce04",
}
_CTX = {}


def verify_files():
    pinned(MSA)
    for path,h in FILES.items():
        require(file_sha(path)==h,"feature source digest "+path.name)


def start_worker(scratch):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for k in ("LOCAL_RANK","RANK","WORLD_SIZE","MASTER_ADDR","MASTER_PORT","LOCAL_WORLD_SIZE"):
        os.environ.pop(k,None)
    path=Path(scratch)/f"cpu_{os.getpid()}"
    path.mkdir(exist_ok=True,parents=True)
    for k in ("HOME","TMPDIR","TEMP","TMP","XDG_CACHE_HOME","MPLCONFIGDIR","TORCH_HOME","NUMBA_CACHE_DIR"):
        os.environ[k]=str(path)
    tempfile.tempdir=str(path)
    setup()
    torch.set_num_threads(1)
    verify_files()
    import fast_msa_v3
    fast_msa_v3.install()
    from p2_assembly_dataset import StrictCutoffTemplateFeaturizer, MSAFeaturizer
    index=str(RT/"common/seq_to_pdb_index.json")
    pdb_dir=str(RT/"mmcif_msa_template")
    common=dict(dataset_name="t001_highcap",prot_seq_or_filename_to_msadir_jsons=[index],
                prot_msadir_raw_paths=[pdb_dir],prot_pairing_dbs=["pairing"],
                prot_non_pairing_dbs=["pairing-non_pairing"],prot_indexing_methods=["sequence"],
                enable_prot_msa=True)
    for flag in (False,True):
        _CTX[flag]=MSAFeaturizer(**common,
            rna_seq_or_filename_to_msadir_jsons=[str(MSA)] if flag else [],
            rna_msadir_raw_paths=[str(RT/"rna_msa/msas")] if flag else [],
            rna_indexing_methods=["sequence"] if flag else [],enable_rna_msa=flag)
    _CTX["tpl"]=StrictCutoffTemplateFeaturizer(global_cutoff_date="2025-06-30",stage="train",
                                             enable_prot_template=True)
    _CTX["src"]=sources()


def query_row(c,bio):
    """Generate the actual query from polymer identities, separately from alignment hits."""
    from protenix.data.msa.msa_utils import MSACore
    from protenix.data.constants import PROTEIN_CHAIN,RNA_CHAIN,DNA_CHAIN
    poly={"polypeptide(L)":PROTEIN_CHAIN,"polyribonucleotide":RNA_CHAIN,
          "polydeoxyribonucleotide":DNA_CHAIN}
    q=np.empty(len(c),dtype=np.int64)
    for eid in np.unique(c.label_entity_id):
        pos=np.flatnonzero(c.label_entity_id==eid)
        seq=bio["sequences"].get(str(eid)) or "X"
        typ=poly.get(bio["entity_poly_type"].get(str(eid)),PROTEIN_CHAIN)
        encoded,_=MSACore.sequences_to_array([seq],typ)
        rr=np.asarray(c.res_id[pos],dtype=int)-1
        # Same fixed first-position fallback as map_to_standard for nonstandard positions.
        q[pos]=encoded[0,np.where((rr>=0)&(rr<encoded.shape[1]),rr,0)]
    require(bool(((q>=0)&(q<32)).all()),"bad query alphabet")
    return torch.from_numpy(q)


def enforce_query(ifd,q,rna,msa_on):
    m=ifd["msa"]
    require(m.ndim==2 and q.shape==(m.shape[1],) and m.size(0)>0 and
            all(ifd[k].shape==m.shape for k in MSA_FIELDS),"MSA tensor shapes")
    require(not q.is_floating_point() and bool(((q>=0)&(q<32)).all()),"query IDs")
    q=q.to(m.dtype)
    matches=((m==q).all(-1)&(ifd["has_deletion"]==0).all(-1)&
             (ifd["deletion_value"]==0).all(-1)).nonzero().flatten()
    old=int(matches[0]) if len(matches) else -1
    if old<0:
        # Missing joint row after heterogeneous chain pairing. Insert a genuine zero-deletion
        # query and retain the old depth (including the global 16k limit).
        for k in MSA_FIELDS:
            z=ifd[k]
            row=q if k=="msa" else torch.zeros_like(z[0])
            ifd[k]=torch.cat((row.unsqueeze(0),z[:-1]),0)
    elif old:
        order=torch.arange(len(m))
        order[0],order[old]=old,0
        for k in MSA_FIELDS:
            ifd[k]=ifd[k].index_select(0,order)
    require(torch.equal(ifd["msa"][0],q),"query verification")
    if not msa_on and bool(rna.any()):
        # Reconstruct from approved primary sequence even if an upstream cache retained rows.
        ifd["msa"][:,rna]=q[rna]
        ifd["has_deletion"][:,rna]=0
        ifd["deletion_value"][:,rna]=0
        prof=ifd["profile"]
        prof[rna]=torch.nn.functional.one_hot(q[rna].long(),32).to(prof.dtype)
        ifd["deletion_mean"][rna]=0
    ifd["v4_true_query"]=q.clone()
    return old


def check_template(audit,slot,dates):
    q=slot["pdb_id"]
    limit=min(date(2025,6,30),date.fromisoformat(slot["release_date"])-timedelta(days=60))
    count=0
    for chain in audit:
        for r in chain["selected_templates"]:
            pid=r["pdb"].lower()
            rd=date.fromisoformat(r["release_date"])
            require(pid!=q and dates.get(pid)==rd and rd<=limit,"template date/identity")
            count+=1
    return count


def physical_sites(bio,view,a,ifd):
    """Use original atom indices, never a token centre or a compacted residue index."""
    from collections import Counter
    src=bio["atom_array"]
    tokens=bio["token_array"]
    if len(view["indices"])==len(tokens):
        ids=np.arange(len(src))
    else:
        ids=np.array([j for i in view["indices"] for j in tokens[i].atom_indices],dtype=np.int64)
    require(len(ids)==len(a) and len(np.unique(ids))==len(ids) and
            ids.min()>=0 and ids.max()<len(src),"atom provenance")
    for k in ("asym_id_int","res_id","atom_name","is_resolved","is_rna","is_protein","ref_space_uid"):
        require(np.array_equal(getattr(src,k)[ids],getattr(a,k)),"changed original atom "+k)
    asym=torch.from_numpy(src.asym_id_int[ids].astype(np.int64))
    resid=torch.from_numpy(src.res_id[ids].astype(np.int64))
    to=ifd["atom_to_token_idx"].long()
    require(torch.equal(asym,ifd["asym_id"][to]) and
            torch.equal(resid,ifd["residue_index"][to]),"compacted position")
    rna=src.is_rna.astype(bool)
    candidates=rna & src.is_resolved.astype(bool) & (src.atom_name=="C1'")
    def site(j):
        return int(src.asym_id_int[j]),int(src.res_id[j])
    occurrences=Counter(site(i) for i in np.flatnonzero(candidates))
    present={site(i) for i in ids[rna[ids]]}
    sel=np.flatnonzero(candidates[ids])
    mask=torch.zeros(len(ids),dtype=torch.bool)
    for i in sel:
        if occurrences[site(ids[i])]==1:
            mask[i]=True
    ambiguous=sum(occurrences[k]>1 for k in present)
    missing=len(present)-ambiguous-int(mask.sum())
    require(missing>=0 and int(mask.sum())<=view["n_tokens"],"C1 site count")
    arrays=dict(asym_id=asym,orig_res_id=resid,c1_mask=mask)
    audit=dict(site_sha256=digest_tensors(arrays),c1=int(mask.sum()),c1_missing=missing,
               c1_ambiguous=ambiguous,rna_sites=len(present))
    return arrays,audit


def build_sample(slot,view):
    from crop_safe import load_bio,validate_view,interface
    from p2_assembly_dataset import (DataPipeline,Featurizer,data_type_transform,
                                    dict_to_tensor,make_dummy_feature)
    record=_CTX["src"][slot["pdb_id"]]
    require(all(record[k]==slot[k] for k in ("domain","pkl_sha256","release_date")),"roster join")
    bio=load_bio(record)
    r,p,_=interface(bio["atom_array"])
    t,a,_=validate_view(bio,slot,view["indices"],len(r)+len(p),view)
    c=a[t.get_annotation("centre_atom_index")]
    sel=np.array(view["indices"],dtype=np.int64) if len(t)<record["n_tokens"] else None
    seed0=slot["msa_seed"]
    np.random.seed(seed0)
    random.seed(seed0)
    torch.random.default_generator.manual_seed(seed0)
    on=slot["msa_on"]
    require(on==(slot["stream"]=="main" and seed0>=2**30),"MSA drop tape")
    msa=DataPipeline.get_msa_raw_features(bioassembly_dict=bio,selected_indices=sel,msa_featurizer=_CTX[on])
    tpl=_CTX["tpl"]
    tpl._last_strict_audit.clear()
    tseed=seed("tpl",slot["slot_seed_tag"])
    np.random.seed(tseed)
    random.seed(tseed)
    torch.random.default_generator.manual_seed(tseed)
    raw_tpl=DataPipeline.get_template_raw_features(bioassembly_dict=bio,selected_indices=sel,
                                                   template_featurizer=tpl)
    nt=check_template(tpl._last_strict_audit,slot,tpl._release_dates_parsed)
    feat=Featurizer(cropped_token_array=t,cropped_atom_array=a,ref_pos_augment=False,lig_atom_rename=False)
    ifd=feat.get_all_input_features()
    labels=data_type_transform(feat_or_label_dict=feat.get_labels())
    rng=np.random.default_rng(seed("augment",slot["slot_seed_tag"]))
    rp=ifd["ref_pos"].numpy().astype(np.float64,copy=True)
    for uid in np.unique(a.ref_space_uid):
        m=a.ref_space_uid==uid
        pts=rp[m]
        rp[m]=(pts-pts.mean(0,keepdims=True)+rng.uniform(-1,1,size=3)) @ Rotation.random(random_state=rng).as_matrix().T
    ifd["ref_pos"]=torch.from_numpy(rp.astype(np.float32))
    missing=[]
    for key,raw in (("msa",msa),("template",raw_tpl)):
        if raw:
            ifd.update(dict_to_tensor(raw))
        else:
            missing.append(key)
    ifd=make_dummy_feature(features_dict=ifd,dummy_feats=missing)
    ifd=data_type_transform(feat_or_label_dict=ifd)
    q=query_row(c,bio)
    old=enforce_query(ifd,q,torch.from_numpy(c.is_rna.astype(bool)),on)
    gt=labels["coordinate"].float()
    mask=labels["coordinate_mask"].float()
    require(len(gt)==view["n_atoms"] and torch.isfinite(gt).all() and mask.sum()>0,"supervised atoms")
    require(torch.equal(mask.bool(),torch.from_numpy(a.is_resolved.astype(bool))),"label mask")
    tensors={k:v for k,v in ifd.items() if torch.is_tensor(v)}
    inp=digest_tensors(dict(tensors,gt=gt,mask=mask))
    meta=dict(slot_idx=slot["slot_idx"],pdb_id=slot["pdb_id"],selection_sha256=view["selection_sha256"],
              input_sha256=inp,query_from=old,msa_on=on,msa_rows=len(ifd["msa"]),templates=nt,
              n_atoms=len(gt),n_tokens=len(t),i8=view["i8"],n_supervised=int(mask.sum()))
    physical,audit=physical_sites(bio,view,a,ifd)
    return dict(ifd=ifd,gt=gt,mask=mask,meta=meta,physical=physical,site_audit=audit)


def pool_start(scratch):
    """Keep spawned featurizers local, without legacy side inputs or external writes."""
    def audit(event,args):
        if event!="open" or not isinstance(args[0],(bytes,str,os.PathLike)):
            return
        name=os.fsdecode(args[0])
        low=name.casefold()
        if any(tag in low for tag in ("banned_template_", "sealed71", "lockbox", "mc-blind",
                "rfam15.1","rfam_15.1","sharc","tb-seq","2025-09-15","d_2025h2",
                "prediff","rnet2","rna_tbm","rfmcofold")):
            raise PermissionError("out of scope feature input")
        if args[2] & (os.O_RDWR|os.O_CREAT|os.O_WRONLY|os.O_TRUNC|os.O_APPEND):
            if name==os.devnull or name.startswith("/dev/shm/"):
                return
            if not Path(name).resolve().is_relative_to(Path(scratch).resolve()):
                raise PermissionError("worker write outside scratch")
    sys.addaudithook(audit)
    start_worker(scratch)


def _packed(slot,view):
    data=build_sample(slot,view)
    fp=io.BytesIO()
    torch.save(data,fp)
    return fp.getvalue()


def samples(seq,views,scratch,workers=3):
    """Bound outstanding batches and never expose parent GPU devices to worker imports."""
    require(1<=workers<=4,"worker limit")
    it=iter(seq)
    pending=deque()
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                             initializer=pool_start,initargs=(scratch,))
    completed=False
    try:
        def push():
            s=next(it,None)
            if s is not None:
                pending.append((s,pool.submit(_packed,s,views[s["slot_idx"]])))
        for _ in range(workers):
            push()
        while pending:
            s,job=pending.popleft()
            raw=job.result()
            push()
            sample=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=False)
            require(s["slot_idx"]==sample["meta"]["slot_idx"],"prefetch cursor")
            yield s,sample
        completed=True
    finally:
        if completed:
            pool.shutdown(wait=True)
        else:
            # CPython 3.12 clears both references inside shutdown. Limit cleanup
            # strictly to the workers belonging to this prefetch generator.
            children=tuple((pool._processes or {}).values())
            manager=pool._executor_manager_thread
            pool.shutdown(wait=False,cancel_futures=True)
            for child in children:
                if child.is_alive():
                    child.terminate()
            deadline=time.monotonic()+5.
            for child in children:
                child.join(timeout=max(0.,deadline-time.monotonic()))
            for child in children:
                if child.is_alive():
                    child.kill()
                    child.join(timeout=5)
            if manager is not None:
                manager.join(timeout=5)

