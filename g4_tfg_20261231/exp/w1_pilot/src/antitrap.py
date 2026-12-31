"""Native-only cWW trap selection. No reference mask, quartet or target graph."""
from itertools import combinations
import math

import torch
import v3_tfg_core as core

CW = {'AU': [('N6','O4'),('N1','N3')],
      'GC': [('O6','N4'),('N1','N3'),('N2','O2')],
      'GU': [('O6','N3'),('N1','O2')]}


def select_pairs(topo, sequence, native):
    if native.dtype != torch.float32 or native.shape != (1, len(topo.names), 3):
        raise ValueError("Expected Native FP32 [1,N,3] in topology atom order")
    xyz = native.detach()[0].cpu()
    if not torch.isfinite(xyz).all():
        raise FloatingPointError("Non-finite Native coordinates")
    atom = {(i,str(a)): j for j,(i,a) in enumerate(zip(topo.token.tolist(),topo.names))}
    if len(atom) != len(topo.names):
        raise ValueError("Duplicate atom keys")
    c1 = [atom[i,"C1'"] for i in range(len(sequence))]
    if c1 != topo.c1.tolist():
        raise ValueError("C1' ordering mismatch")
    pairs = []
    for i,j in combinations(range(len(sequence)),2):
        if j-i < 4:
            continue
        a,b = (i,j) if sequence[i]+sequence[j] in CW else (j,i)
        terms = CW.get(sequence[a]+sequence[b])
        if not terms or not 8.5 <= (xyz[c1[i]]-xyz[c1[j]]).norm() <= 12.:
            continue
        if sum(2.4 <= float((xyz[atom[a,u]]-xyz[atom[b,v]]).norm()) <= 3.6
               for u,v in terms) >= 2:
            pairs.append([i,j])
    return pairs


class NativeAntiTrap:
    def __init__(self, topo, sequence, native, budget):
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("Invalid budget")
        self.pairs = select_pairs(topo, sequence, native)
        self.logs = []
        ids = torch.tensor(self.pairs, dtype=torch.long, device=topo.c1.device).reshape(-1,2)
        self.ij = topo.c1[ids]
        self.guide = core.MultiModalGuide(
            topo, [core.ModalityTerm("anti", self.repulsion)], budget=float(budget))

    def repulsion(self, x, t):
        # Negative gradient of mean 1/2 relu(14 Å - d)^2. Pair set fixed at Native.
        i,j = self.ij.T
        unit,d = core.pair_vec_dist(x,i,j)
        delta = (14. - d).relu()
        m = max(1,len(self.pairs))
        force = core.scatter_pair_force(x,i,j,unit*delta.unsqueeze(-1)/m)
        return force, dict(loss=float(.5*delta.square().sum()/m), active=int((delta>0).sum()))

    @torch.no_grad()
    def __call__(self, y, t):
        if y.dtype != torch.float32 or torch.is_autocast_enabled():
            raise TypeError("Expected FP32 coordinates")
        if not torch.isfinite(y).all():
            raise FloatingPointError("Non-finite AntiTrap input")
        f,log = self.guide(y.detach(),float(t),"guided")
        if not torch.isfinite(f).all():
            raise FloatingPointError("Non-finite AntiTrap force")
        self.logs.append(dict(arm="Arm_AntiTrap", t=float(t), pairs=self.pairs, **log))
        self.budget_vec = self.guide.budget_vec
        return f


def build_anti(topo, sequence, native, budget):
    return NativeAntiTrap(topo,sequence,native,budget)
