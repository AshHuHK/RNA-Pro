"""Single-chain RNA HpolishV2. Distances in angstroms. No projection or target structures."""
from pathlib import Path
import hashlib, json
import torch
import safe7
from safe7 import safety, sign

blob=Path(__file__).with_name('ccd_targets.json').read_bytes()
if hashlib.sha256(blob).hexdigest()!='7db903550dfc610f02baf9f70ac241d10fa9e2f2da5df40a6a1ec19c4a2aa6a8':
    raise RuntimeError('CCD geometry hash mismatch')
GEOM=json.loads(blob)['distances']
N_MICRO=4
CAP=.025

def topology(kw,atoms,sequence):
    a=safe7.topology(kw,atoms,sequence)
    n=a.n_rna
    dev=a.token.device
    tok=a.token.tolist()
    index={(i,k):j for j,(i,k) in enumerate(zip(tok,a.names))}
    # Distance restraints on CCD bonds and opposite sides of CCD bond angles.
    pairs=[]
    for i,b in enumerate(sequence):
        for u,v,h,d in GEOM[b]:
            if (i,u) not in index or (i,v) not in index:
                assert 'OP3' in (u,v)
                continue
            pairs.append((index[i,u],index[i,v],d,1. if h==1 else .35))
    assert sum(e[-1]==1. for e in pairs)==len(a.ccd_edges)
    # Cross-link 1-3 pairs actually joined by two bonds. C3'-OP1/2/O5' are 1-4.
    exclude=[]
    for i in range(len(sequence)-1):
        exclude.append((index[i,"C3'"],index[i+1,'P']))
        for v in ('OP1','OP2',"O5'"):
            exclude.append((index[i,"O3'"],index[i+1,v]))
    def ids(data):
        return torch.tensor(data,device=dev,dtype=torch.long)
    a.v2_bond=ids([(u,v) for u,v,d,w in pairs])
    a.v2_goal=torch.tensor([d for u,v,d,w in pairs],device=dev,dtype=torch.float32)
    a.v2_k=torch.tensor([w for u,v,d,w in pairs],device=dev,dtype=torch.float32)
    a.v2_angle=ids(exclude).reshape(-1,2)
    # Loose 1-3 interval consistent with tetrahedral phosphate and C-O-P linkages.
    a.v2_pairs=torch.cat((a.v2_bond,a.links,a.v2_angle))
    t=torch.cat((a.token,torch.arange(a.n_ions,device=dev)+len(sequence)))
    a.v2_ok=torch.triu(t[:,None]!=t[None,:],diagonal=1)
    i,j=torch.cat((a.links,a.v2_angle)).T
    a.v2_ok[i,j]=False
    a.v2_ok[j,i]=False
    # Soft, H-aware contact surrogate. Allow N/O polar contacts and keep
    # more clearance around carbons bearing hydrogens. Hard-clash term below.
    rad={'C':1.80,'N':1.42,'O':1.38,'P':1.8}
    a.v2_radius=torch.tensor([rad[k[0]] for k in a.names]+[0.]*a.n_ions,device=dev,dtype=torch.float32)
    return a

def _bad(x,a):
    def outside(edges,lo,hi):
        i,j=edges.T
        d=(x[i]-x[j]).norm(dim=-1)
        return (d<lo)|(d>hi)
    return torch.cat([outside(a.ccd_edges,1.,2.), outside(a.links,1.3,2.),
                      sign(x[None],a)[0]<=0])

def _move(x,a,near,cut,ion):
    pairs=torch.cat((a.v2_pairs,near))
    i,j=pairs.T
    delta=x[i]-x[j]
    d=delta.norm(dim=-1)
    bond,link,angle,r=d.split([len(a.v2_goal),len(a.links),len(a.v2_angle),len(near)])
    # Equal and opposite, local Hookean forces. The shorter-range barrier
    # resists severe overlaps more strongly than the soft H-aware envelope.
    rep=(cut-r).relu()*torch.where(ion,.8,.27) + (2.20-r).relu()*1.25
    w=torch.cat(((a.v2_goal-bond)*a.v2_k,
                 (link.clamp(1.56,1.64)-link)*1.35,
                 (angle.clamp(2.40,2.75)-angle)*.45,rep))
    vec=delta*(w/d.clamp_min(1.e-6))[:,None]
    f=torch.zeros_like(x)
    f.scatter_add_(0,i[:,None].expand_as(vec),vec)
    f.scatter_add_(0,j[:,None].expand_as(vec),-vec)
    return f*(CAP/f.norm(dim=-1,keepdim=True).clamp_min(CAP/.19))

@torch.no_grad()
def polish(x,a):
    """Four bounded microsteps. Each trial is checked for newly invalid constraints."""
    assert x.shape==(1,a.n_rna+a.n_ions,3) and x.dtype==torch.float32
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
    y=x[0]
    # Skin 2*4*CAP guarantees coverage for the whole inner loop.
    dist=torch.cdist(y,y,compute_mode='donot_use_mm_for_euclid_dist')
    near=torch.nonzero(a.v2_ok & (dist<3.81))
    i,j=near.T
    ion=j>=a.n_rna
    cut=torch.where(ion,2.2,a.v2_radius[i]+a.v2_radius[j])
    bad=_bad(y,a)
    logs=[]
    for _ in range(N_MICRO):
        dx=_move(y,a,near,cut,ion)
        for retry in range(5):
            trial=y+dx*(.5**retry)
            check=_bad(trial,a)
            if bool(torch.isfinite(trial).all() & ~(check & ~bad).any()):
                y,bad=trial,check
                break
        else:
            retry=5
        logs.append(retry)
    return y[None],dict(microsteps=N_MICRO,rollbacks=sum(logs),backtracks=logs,
                        rejected=logs.count(5),bad_end=int(bad.sum()),
                        max_atom_move=float((y-x[0]).norm(dim=-1).max()))
