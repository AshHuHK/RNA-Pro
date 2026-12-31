"""RNA single-chain topology. No labels or structures are read."""
import torch
import hashlib, json
from pathlib import Path
from types import SimpleNamespace
import v3_tfg_core as core

def _topology(kw,atoms,sequence):
    device=kw['s_inputs'].device
    token=kw['input_feature_dict']['atom_to_token_idx'].long()
    ids=token.cpu().tolist()
    names=list(atoms.atom_name)
    assert len(ids)==len(names) and len(set(atoms.chain_id))==1
    assert all(sequence[i]==base for i,base in zip(ids,atoms.res_name))
    idx={(i,n):j for j,(i,n) in enumerate(zip(ids,names))}
    assert len(idx)==len(ids)
    L=len(sequence)
    def slots(arr):return torch.tensor(arr,device=device,dtype=torch.long)
    links=slots([(idx[i,"O3'"],idx[i+1,'P']) for i in range(L-1)]).reshape(-1,2)
    assert len(links.unique())==links.numel()
    centers=slots([idx[i,"C1'"] for i in range(L)])
    t=core.AtomTopology(token,slots([0]*L),links,centers,names,torch.ones_like(token,dtype=torch.bool))
    t.chiral=slots([[idx[i,n] for n in ("C1'","O4'","C2'",'N9' if b in 'AG' else 'N1')] for i,b in enumerate(sequence)])
    return t

def sign(x,a):
    q=x[:,a.chiral]
    v=q[:,:,1:]-q[:,:,:1]
    return (torch.linalg.cross(v[:,:,0],v[:,:,1])*v[:,:,2]).sum(-1)


def _safety(x,a):
    assert x.shape[0]==1 and torch.isfinite(x).all()
    i,j=a.links.T
    d=(x[:,i]-x[:,j]).norm(dim=-1)
    idx=torch.arange(x.shape[1],device=x.device)
    ok=(idx[:,None]<idx)&(a.token[:,None]!=a.token)
    ok[i,j]=False
    ok[j,i]=False
    r=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')[0][ok]
    metrics=dict(clash_lt15=int((r<1.5).sum()),clash_lt20=int((r<2).sum()),o3p_gt2=int((d>2).sum()),
                 o3p_lt13=int((d<1.3).sum()),o3p_missing=len(a.c1)-1-len(i),
                 c1_chirality_nonpos=int((sign(x,a)<=0).sum()))
    return dict(metrics,safety_ok=not any(metrics.values()),o3p_out_152_170=int(((d<1.52)|(d>1.70)).sum()))

def _polish(x,a):
    candidate,log=core.hpolish_step(x,a,h_aware=True)
    before=sign(x,a)>0
    bad=(before & (sign(candidate,a)<=0)).any(-1)
    # Guard local C1' contact preservation as well as the upstream long-range test.
    c=a.c1
    d0=torch.cdist(x[:,c],x[:,c],compute_mode='donot_use_mm_for_euclid_dist')
    d1=torch.cdist(candidate[:,c],candidate[:,c],compute_mode='donot_use_mm_for_euclid_dist')
    local=((d0-d1).abs()*(d0<12.)).amax((1,2))
    # Two atoms and two inner iterations, 0.025 Å cap each.
    bad=bad | (local>.1001)
    log.update(rejected=bad.tolist(),max_local_delta=local.tolist())
    return torch.where(bad[:,None,None],x,candidate),log

CCD_PATH=Path(__file__).resolve().parents[3]/'audits/b06_p0_and_kernel_audit/ccd.json'
_blob=CCD_PATH.read_bytes()
if hashlib.sha256(_blob).hexdigest()!='1810e4997fddf8e68e41b67e05cc256e6b01905b6cc99101c55f58efa2096cab':
    raise RuntimeError("CCD bond table changed")
CCD=json.loads(_blob)['atoms']

def topology(kw,atoms,sequence):
    """Keep all indices for Hpolish on the RNA prefix only. Fail closed on malformed inputs."""
    ids=kw['input_feature_dict']['atom_to_token_idx']
    L=len(sequence)
    n=int((ids<L).sum())
    nion=len(ids)-n
    assert len(ids)==len(atoms.atom_name) and nion in (0,1,2)
    assert ids[n:].tolist()==list(range(L,L+nion))
    assert all(str(v).upper() in ('K','LI') for v in atoms.res_name[n:])
    assert set(ids[:n].tolist())==set(range(L))
    rna=SimpleNamespace(**{k:getattr(atoms,k)[:n] for k in ('atom_name','chain_id','res_name')})
    a=_topology(dict(input_feature_dict=dict(atom_to_token_idx=ids[:n]),s_inputs=kw['s_inputs']),rna,sequence)
    a.n_rna=n
    a.n_ions=nion
    idx={(i,u):k for k,(i,u) in enumerate(zip(ids[:n].tolist(),rna.atom_name))}
    edges=[]
    for i,b in enumerate(sequence):
        for u,v in CCD[b]:
            if (i,u) in idx and (i,v) in idx:
                edges.append((idx[i,u],idx[i,v]))
            elif 'OP3' not in (u,v):
                raise ValueError(f"incomplete CCD graph {i} {b} {u}-{v}")
    a.ccd_edges=torch.tensor(edges,device=ids.device,dtype=torch.long)
    return a

def polish(x,a):
    """No link projection. Ions bypass Hpolish and remain bit-identical."""
    assert x.shape[1:]==(a.n_rna+a.n_ions,3) and x.dtype==torch.float32
    y,log=_polish(x[:,:a.n_rna],a)
    if a.n_ions:
        y=torch.cat((y,x[:,a.n_rna:]),dim=1)
    return y,log

def safety(x,a):
    """Seven RNA gates plus separately reported all-entity collision checks."""
    assert x.shape==(1,a.n_rna+a.n_ions,3) and x.dtype==torch.float32 and torch.isfinite(x).all()
    n=a.n_rna
    s=_safety(x[:,:n],a)
    i,j=a.ccd_edges.T
    d=(x[0,i]-x[0,j]).norm(dim=-1)
    out=int(((d<1.)|(d>2.)).sum())
    s.update(ccd_bond_outliers=out,ccd_bonds=len(i),ccd_min=float(d.min()),ccd_max=float(d.max()),
             safety_ok=s['safety_ok'] and out==0)
    # Each ion paired once against RNA and earlier ions.
    c15=c20=0
    for k in range(n,x.shape[1]):
        r=(x[0,:k]-x[0,k]).norm(dim=-1)
        c15+=int((r<1.5).sum())
        c20+=int((r<2.).sum())
    s.update(ion_clash_lt15=c15,ion_clash_lt20=c20,
             all_clash_lt15=s['clash_lt15']+c15,all_clash_lt20=s['clash_lt20']+c20,
             all_safety_ok=s['safety_ok'] and c20==0)
    return s
