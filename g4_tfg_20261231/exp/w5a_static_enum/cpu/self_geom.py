"""Wave 5A FP32 geometric readout. No I/O, force or reference dependencies."""
from itertools import combinations, permutations
from operator import index

import numpy as np
from scipy.linalg.lapack import sgesdd


F = np.float32
BASE = "N9 C8 N7 C5 C6 O6 N1 C2 N3 C4".split()
HB = (("N1","O6"), ("N2","N7"))


def _points(x, residues, names):
    a = np.stack([x[i,name] for i in residues for name in names])
    if a.dtype != F or a.shape != (len(residues)*len(names),3) or not np.isfinite(a).all():
        raise ValueError("Expected finite FP32 positions")
    return a


def _norm(v):
    return np.sqrt(np.sum(v*v,axis=-1,dtype=F))


def _edges(x, ids):
    valid = ~np.eye(len(ids),dtype=bool)
    for u,v in HB:
        d = _norm(_points(x,ids,[u])[:,None,:]-_points(x,ids,[v])[None,:,:])
        valid &= (d>=F(2.4)) & (d<=F(3.6))
    return {i:{j for j,ok in zip(ids,row) if ok} for i,row in zip(ids,valid)}


def _plane(x,q):
    points = _points(x,q,BASE)
    a = points-points.mean(axis=0,dtype=F)
    # Call single precision LAPACK directly. NumPy linalg may upcast internally.
    _,s,vt,info = sgesdd(np.asfortranarray(a),compute_uv=1,full_matrices=0)
    if info or not np.isfinite(s).all() or not np.isfinite(vt).all():
        raise ArithmeticError("FP32 plane SVD failed")
    if s[1]<=F(1.e-6) or s[-1]/np.sqrt(F(40))>F(.65):
        return None
    return _points(x,q,["O6"]).mean(axis=0,dtype=F),vt[-1]


def _stack(a,b):
    p,u = a
    q,v = b
    r = p-q
    for n in (u,v):
        h = r@n
        if not F(2.7)<=abs(h)<=F(4.1) or _norm(r-h*n)>F(2.5):
            return False
    return bool(np.rad2deg(np.arccos(np.clip(abs(u@v),F(0),F(1))))<=F(30))


def _far(a,b):
    return bool(_norm(a[0]-b[0])>=F(5))


def _contacts(x,ions,Q):
    if ions.dtype!=F or ions.shape!=(2,3) or not np.isfinite(ions).all():
        raise ValueError("Expected exactly two finite FP32 ions")
    octets = np.stack([_points(x,a+b,["O6"]) for a,b in zip(Q,Q[1:])])
    d = _norm(octets[:,None,:,:]-ions[None,:,None,:])
    hits = ((d>=F(2.5)) & (d<=F(3.2))).sum(axis=-1)
    return max(sum(int(hits[j,k]) for j,k in enumerate(match))
               for match in permutations(range(2),len(octets)))


def self_cmd(x,ions,Q):
    """Command order is fixed, and the ion contact score is an injective maximum."""
    Q = [tuple(map(index,q)) for q in Q]
    ids = [i for q in Q for i in q]
    if (len(Q) not in (2,3) or any(len(q)!=4 for q in Q) or
            min(ids)<0 or len(set(ids))!=len(ids)):
        raise ValueError("Expected two or three disjoint, directed four-member rings")
    adj = _edges(x,ids)
    counts = [sum(j in adj[i] for i,j in zip(q,q[1:]+q[:1])) for q in Q]
    planes = [_plane(x,q) if n==4 else None for n,q in zip(counts,Q)]
    nr = sum(p is not None for p in planes)
    path = (nr==len(Q) and all(_stack(a,b) for a,b in zip(planes,planes[1:]))
            and (nr==2 or _far(planes[0],planes[2])))
    return dict(self_path=int(path),self_rings=nr,self_edges=sum(counts),
                coord_contacts=_contacts(x,ions,Q))


def _packing(valid,m):
    """Exact capped set packing and path existence, independent of enumeration order."""
    if not valid:
        return 0,0
    n = len(valid)
    free = [set() for _ in valid]
    stack = [set() for _ in valid]
    for i,j in combinations(range(n),2):
        if valid[i][0].isdisjoint(valid[j][0]):
            free[i].add(j)
            free[j].add(i)
            if _stack(valid[i][1],valid[j][1]):
                stack[i].add(j)
                stack[j].add(i)
    if m==2:
        return int(any(stack)), 2 if any(free) else 1
    # A path uses three mutually exclusive rings. Either end can be first.
    for neighbors in stack:
        for i,j in combinations(neighbors,2):
            if j in free[i] and _far(valid[i][1],valid[j][1]):
                return 1,3
    if not any(free):
        return 0,1
    triple = any(free[i] & free[j] for i in range(n) for j in free[i] if j>i)
    return 0,3 if triple else 2


def unmasked(x,seq,m):
    """Search all Gs. No command, core set, template mask or labels accepted."""
    if m not in (2,3):
        raise ValueError("m must be 2 or 3")
    ids = [i for i,b in enumerate(seq) if b=="G"]
    if len(ids)<4:
        return dict(unmasked_path=0,unmasked_rings=0)
    adj = _edges(x,ids)
    valid = []
    for i in ids:
        for j in sorted(adj[i]):
            for k in sorted(adj[j]-{i}):
                for l in sorted(adj[k]-{i,j}):
                    q = (i,j,k,l)
                    if i not in adj[l] or i!=min(q,key=str):
                        continue
                    p = _plane(x,q)
                    if p is not None:
                        valid.append((frozenset(q),p))
    path,count = _packing(valid,m)
    return dict(unmasked_path=path,unmasked_rings=count)
