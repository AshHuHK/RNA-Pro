"""FP32 global minima for an unordered set of 8 or 12 Gs.

The caller supplies distances/costs indexed by increasing local residue rank.
All match tables are generated from n alone. Hard choices are detached; only
the selected contacts and directed edges are gathered into the gradient.
"""
from functools import lru_cache
from itertools import combinations, permutations
import math

import torch


def _rest(indices, taken):
    return tuple(i for i in indices if i not in taken)


def _partitions(indices):
    # Smallest unclaimed rank anchors each next (unordered) quartet.
    if not indices:
        yield ()
        return
    for others in combinations(indices[1:], 3):
        q = (indices[0],) + others
        for tail in _partitions(_rest(indices, q)):
            yield (q,) + tail


@lru_cache(maxsize=2)
def _tables(n):
    ids = tuple(range(n))
    quads = list(combinations(ids, 4))
    qid = {q:i for i,q in enumerate(quads)}
    # Six cyclic orders per quartet, anchoring only the minimum residue.
    rings = [[(q[0],)+p for p in permutations(q[1:])] for q in quads]
    parts = [[qid[q] for q in partition] for partition in _partitions(ids)]
    groups, contacts = [], []
    if n == 8:
        contacts = [[ids], [tuple(i+n for i in ids)]]
    else:
        for shared in quads:
            rest = _rest(ids, shared)
            for k0 in combinations(rest, 4):
                k1 = _rest(rest,k0)
                groups.append((shared,k0,k1))
                contacts.append((sorted(shared+k0), [i+n for i in sorted(shared+k1)]))
    expected = (420,35,2) if n==8 else (2970,5775,34650)
    assert (len(rings)*6,len(parts),len(contacts)) == expected
    return tuple(torch.tensor(tab,dtype=torch.long,device="cpu")
                 for tab in (rings,parts,groups,contacts))


def _well(d, low, high):
    return .5*(d-d.clamp(low,high)).square()


def _four(x):
    # Fixed FP32 addition order for exhaustive decisions and single-branch replay.
    return (x[...,0]+x[...,1]) + (x[...,2]+x[...,3])


def _coord_cost(w, penalty):
    octet = _four(w[...,:4]) + _four(w[...,4:])
    if penalty is None:
        return octet[...,0]/8.
    return ((octet[...,0]+octet[...,1])+penalty)/17.


def _cover_cost(v,n):
    s = v[...,0]+v[...,1]
    if n==12:
        s = s+v[...,2]
    return s/n


def _minimum(costs):
    """Canonical flat order. Second means runner-up including ties."""
    flat = costs.reshape(-1)
    idx = flat.argmin()
    best = flat.index_select(0,idx.view(1)).squeeze(0)
    tied = flat == best
    count = tied.sum()
    second = flat.masked_fill(tied,torch.inf).amin()
    gap = torch.where(count>1,torch.zeros_like(best),second-best)
    # All integer diagnostics here fit exactly into a 24-bit FP32 significand.
    i, ties, delta, value, largest = torch.stack((idx.float(),count.float(),gap,best,flat.amax())).tolist()
    if not all(map(math.isfinite,(delta,value,largest))):
        raise FloatingPointError("Nonfinite candidate assignment cost")
    return dict(best_idx=int(i),ties=int(ties),gap=delta,loss=value,candidates=flat.numel())


class Solver:
    def __init__(self, n, device):
        if n not in (8,12):
            raise ValueError("Set size must be 8 or 12")
        self.n = n
        self.rings,self.parts,self.groups,self.contacts = (x.to(device) for x in _tables(n))
        self.edge_ids = self.rings*n+self.rings.roll(-1,dims=-1)
        self.device = self.rings.device

    def _check(self, x, shape):
        if (x.dtype!=torch.float32 or x.device!=self.device or x.shape!=shape
                or torch.is_autocast_enabled(x.device.type)):
            raise ValueError(f"Expected FP32 {shape} on {self.device} without autocast")

    def coord(self, d, kk):
        """d[k,a] measures K_k to O6_a. Contacts indexed in ion-major order."""
        self._check(d,(2,self.n))
        if not torch.is_tensor(kk):
            kk = d.new_tensor(kk)
        self._check(kk,())
        if not torch.isfinite(kk):
            raise FloatingPointError("Nonfinite ion separation")
        with torch.no_grad():
            w = _well(d,2.5,3.2).reshape(-1)[self.contacts]
            penalty = None if self.n==8 else _well(kk,3.,4.)
            log = _minimum(_coord_cost(w,penalty))
        i = log["best_idx"]
        selected = self.contacts[i]
        dist = d.reshape(-1).index_select(0,selected.reshape(-1)).reshape_as(selected)
        penalty = None if self.n==8 else _well(kk,3.,4.)
        loss = _coord_cost(_well(dist,2.5,3.2),penalty)
        actual = dist.detach()
        hits = ((actual>=2.5)&(actual<=3.2)).sum(-1).tolist()
        if self.n==8:
            hits = [hits[0],0] if i==0 else [0,hits[0]]
        log.update(ion=i if self.n==8 else None,
                   groups=[] if self.n==8 else self.groups[i].tolist(),
                   kk=float(kk.detach()), contacts=actual.tolist(), indices=(selected%self.n).tolist(),
                   in_window=sum(hits), total=actual.numel(), by_ion=hits)
        return loss,log

    def hog(self, C):
        """C[i,j] is the supplied directed cost. The diagonal is never gathered."""
        n = self.n
        self._check(C,(n,n))
        with torch.no_grad():
            # Compute 420 or 2970 ring costs once. Broadcast over 6^m directions
            # for each partition to count true global ties and the exact runner-up.
            r = _four(C.reshape(-1)[self.edge_ids])
            a = r[self.parts]
            totals = a[:,0,:,None]+a[:,1,None,:]
            if n==12:
                totals = totals[...,None]+a[:,2,None,None,:]
            log = _minimum(totals/n)
        rank = log["best_idx"]
        m = n//4
        pid, orientations = divmod(rank,6**m)
        digits = [(orientations//(6**k))%6 for k in reversed(range(m))]
        rings = torch.stack([self.rings[self.parts[pid,k],j] for k,j in enumerate(digits)])
        edges = torch.stack((rings,rings.roll(-1,dims=-1)),dim=-1).reshape(-1,2)
        values = C.reshape(-1).index_select(0,edges[:,0]*n+edges[:,1]).view(m,4)
        loss = _cover_cost(_four(values),n)
        log.update(rings=rings.tolist(), edges=edges.tolist(), selected_costs=values.detach().flatten().tolist(),
                   partition_idx=pid, orientations=digits)
        return loss,log
