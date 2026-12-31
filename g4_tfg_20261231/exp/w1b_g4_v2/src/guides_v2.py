"""Wave 1B geometric VJP cotangents for one FP32 replica.

The caller handles the VJP, envelope, effective step size and tail. No reference
coordinates, observed-residue masks or implicit ring-direction canonicalization.
"""
from itertools import permutations
import math
from operator import index

import torch

import antitrap
import kernels
import v3_tfg_core as core


T_MIN, SWITCH, T_MAX = 1.2, 12., 140.
C1 = "Arm1_C1UndirV2"
HOG = "Arm2_HogOnly"
STAGED = "Arm2_TwoStage"
ANTI = "Arm_AntiTrapV2"
COORD = "ExplicitCoord"
BOTH = "CoordHog"


class PrefixGuide(core.MultiModalGuide):
    """Zero physical force on ions leaves the ion cotangent untouched by PCGrad."""
    def _phys_force(self, x, t):
        n = self.a.n_rna
        p, counts, minimum = super()._phys_force(x[:, :n], t)
        if self.a.n_ions:
            p = torch.cat((p, torch.zeros_like(x[:, n:])), 1)
        return p, counts, minimum


def _late(x, idx):
    bases = x[:, idx]
    centered, n, valid = kernels.plane(bases.flatten(2, 3))
    plane = kernels.masked((centered * n.unsqueeze(-2)).sum(-1).square(), valid[..., None])
    o = bases[..., kernels.RING.index("O6"), :]
    oc = o - o.mean(-2, keepdim=True)
    # Same in-plane radius as v1, without variance, opposite pairs or stacking.
    # Degenerate plane falls back to unprojected radius.
    def project(v):
        return torch.where(valid[..., None, None], kernels.planar(v, n.unsqueeze(-2)), v)
    radial = project(oc)
    r = radial.norm(dim=-1)
    # At zero radius use the base direction to choose a subgradient when defined.
    fallback = project((bases[..., 0, :] - o).detach())
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    r = torch.where(r == 0, (radial * fallback).sum(-1), r)
    pore = .5 * (2. - r).relu().square().mean()
    return dict(plan=plane, pore_minr=pore), dict(plane_masked=int((~valid).sum()),
                                                   planes=valid.numel(), o6_zero_radius=int((r == 0).sum()))


def _coord(x, n_rna, octets, assignments):
    """Hard minimum of the eight-contact flat-bottom cost over injective matchings.

    Indices in logs are zero-based within the appended ion array. Exact ties use
    the first lexicographic assignment, reported separately.
    """
    o = x[0, octets]                  # [gaps,8,3]
    ion = x[0, n_rna:][assignments]   # [matchings,gaps,3]
    d = (o.unsqueeze(0) - ion.unsqueeze(-2)).norm(dim=-1)
    costs = kernels.well(d, 2.5, 3.2).mean((-1, -2))
    if not torch.isfinite(costs).all():
        raise FloatingPointError("Nonfinite candidate coordination energy")
    best = int(costs.detach().argmin())
    return costs[best], dict(ion_assignment=assignments[best].tolist(),
                             assignment_costs=costs.detach().tolist(),
                             assignment_ties=int((costs == costs[best]).sum()),
                             ion_o6_distances=d[best].detach().tolist())


class GuideV2:
    def __init__(self, a, seq, rings, stems, arm, native):
        self.arm = arm
        self.logs = []
        self.pairs = []
        self.n_rna = a.n_rna
        self.n_atoms = a.n_rna + a.n_ions
        self.dev = a.token.device
        if len(a.names) != self.n_rna or a.n_ions not in (0, 1, 2):
            raise ValueError("Expected RNA-only topology and up to two appended ions")
        if arm not in (C1, HOG, STAGED, ANTI, COORD, BOTH):
            raise ValueError(arm)
        self.meta = dict(arm=arm)
        self.weights = {}
        self.potentials = {}
        self.current = {}
        if arm == ANTI:
            if native is None or (rings is not None and len(rings)) or (stems is not None and len(stems)):
                raise ValueError("AntiTrap requires Native only")
            self.pairs = antitrap.select_pairs(a, seq, native[:, :self.n_rna])
            self.meta["pairs"] = self.pairs
            self.weights["anti"] = 1.
            self.anti_ij = a.c1[self.ids(self.pairs).reshape(-1, 2)]
        else:
            self._setup(a, seq, rings, stems)
        terms = [core.ModalityTerm(name, self._channel(name), weight=w, t_min=T_MIN, t_max=T_MAX)
                 for name, w in self.weights.items()]
        # MultiModalGuide computes a budget diagnostic. No bound() or second scaling here.
        self.guide = PrefixGuide(a, terms, t_min=T_MIN, t_max=T_MAX, budget=1., phys_budget=1.)

    def ids(self, data):
        return torch.tensor(data, device=self.dev, dtype=torch.long)

    def _channel(self, name):
        def force(x, t):
            return self.current[name]
        return force

    def _setup(self, a, seq, rings, stems):
        q = [tuple(map(index, layer)) for layer in rings]
        members = {i for row in q for i in row}
        if (not q or any(len(row) != 4 for row in q) or len(members) != 4 * len(q)
                or any(i < 0 or i >= len(seq) or seq[i] != "G" for i in members)):
            raise ValueError("Expected disjoint four-G layers")
        atom = {(i, str(n)): j for j, (i, n) in enumerate(zip(a.token.tolist(), a.names))}
        if len(atom) != self.n_rna:
            raise ValueError("Non-unique atom map")
        if self.arm in (COORD, BOTH):
            if not 1 <= len(q)-1 <= a.n_ions:
                raise ValueError("Each inter-layer gap requires a distinct ion")
            # Sort each O6 set to make summation independent of cycle orientation.
            o = [[atom[i, "O6"] for i in sorted(row)] for row in q]
            self.octets = self.ids([u+v for u,v in zip(o, o[1:])])
            self.assignments = self.ids(list(permutations(range(a.n_ions), len(q)-1)))
            self.weights["coord"] = 1.
            if self.arm == COORD:
                return
        edges = [(i,j) for row in q for i,j in zip(row, row[1:]+row[:1])]
        self.meta["edges"] = len(edges)
        if self.arm == C1:
            self.potentials["pair"] = (self.ids(sorted((atom[min(i,j),"C1'"],atom[max(i,j),"C1'"])
                                                       for i,j in edges)), 8.8, 11.8)
            self.weights["pair"] = 1.
        else:
            self.potentials["hog"] = (self.ids([(atom[i,u],atom[j,v]) for i,j in edges
                                                 for u,v in (("N1","O6"),("N2","N7"))]), 2.5, 3.3)
            self.weights["hog"] = 1.
        if self.arm == BOTH:
            return
        if self.arm == STAGED:
            self.plan_idx = self.ids([[[atom[i,n] for n in kernels.RING] for i in row] for row in q])
            self.weights.update(plan=.20, pore_minr=.15)
        accepted, dropped = [], []
        for u,v in ([] if stems is None else stems):
            i,j = index(u), index(v)
            if not (0 <= i < len(seq) and 0 <= j < len(seq) and i != j):
                raise ValueError("Invalid stem indices")
            if seq[i]+seq[j] not in kernels.STEMS:
                i,j = j,i
            names = kernels.STEMS.get(seq[i]+seq[j])
            if not names or i in members or j in members:
                dropped.append([i,j])
                continue
            accepted.append([(atom[i,"C1'"],atom[j,"C1'"])] + [(atom[i,l],atom[j,r]) for l,r in names])
        self.meta.update(stems=len(accepted), dropped_stems=dropped)
        if accepted:
            self.weights["cww"] = .5
            self.stem_c1 = self.ids([r[0] for r in accepted])
            self.stem_h = self.ids([p for r in accepted for p in r[1:]])

    def energies(self, x, t):
        log, values = dict(self.meta), {}

        def cost(ij, low, high):
            d = (x[:,ij[:,0]] - x[:,ij[:,1]]).norm(dim=-1)
            return kernels.well(d, low, high).mean()

        for name, args in self.potentials.items():
            values[name] = cost(*args)
        if "cww" in self.weights:
            # Normalize a single joint stem gradient, never the two parts separately.
            values["cww"] = .5 * (cost(self.stem_c1, 9.8, 11.2) + cost(self.stem_h, 2.5, 3.3))
        if self.arm == STAGED and t <= SWITCH:
            late, stats = _late(x, self.plan_idx)
            values.update(late)
            log.update(stats)
        if "coord" in self.weights:
            values["coord"], stats = _coord(x, self.n_rna, self.octets, self.assignments)
            log.update(stats)
        if self.arm == ANTI:
            i,j = self.anti_ij.T
            delta = (14. - (x[:,i] - x[:,j]).norm(dim=-1)).relu()
            values["anti"] = .5 * delta.square().sum() / max(1, len(self.pairs))
            log["active_pairs"] = int((delta>0).sum())
        return values, log

    @torch.no_grad()
    def __call__(self, y, t):
        t = float(t)
        if (y.dtype != torch.float32 or torch.is_autocast_enabled(y.device.type)
                or y.shape != (1,self.n_atoms,3) or y.device != self.dev):
            raise ValueError("Expected one FP32 replica on the topology device")
        if not math.isfinite(t) or not torch.isfinite(y).all():
            raise FloatingPointError("Nonfinite input")
        if not T_MIN <= t <= T_MAX:
            self.logs.append(dict(self.meta, t=t, weights={}, terms={}, skipped=True))
            return torch.zeros_like(y)
        with torch.enable_grad():
            x = y.detach().requires_grad_(True)
            values, stats = self.energies(x, t)
            for i,(name,cost) in enumerate(values.items()):
                grad, = torch.autograd.grad(cost, x, retain_graph=i+1 < len(values))
                if not torch.isfinite(cost) or not torch.isfinite(grad).all():
                    raise FloatingPointError("Nonfinite " + name)
                self.current[name] = (-grad, dict(loss=float(cost.detach())))
        # The exact switch belongs to the late stage. Zero-weight terms are bypassed.
        for term in self.guide.terms:
            term.weight = self.weights[term.name] if term.name in values else 0.
        f, report = self.guide(y.detach(), t, "guided")
        self.current.clear()
        if not torch.isfinite(f).all():
            raise FloatingPointError("Nonfinite V2 force")
        report.pop("budget")
        stats.update(t=t, weights={term.name:term.weight for term in self.guide.terms}, **report)
        self.logs.append(stats)
        return f


def build_v2(a, seq, rings, stems, arm, native=None):
    return GuideV2(a, seq, rings, stems, arm, native)
