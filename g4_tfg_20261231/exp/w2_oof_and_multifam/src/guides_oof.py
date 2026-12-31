"""OOF guide with two explicit ions. All layer assignments come from the caller."""
from itertools import permutations
from operator import index

import torch

import guides_c
import guides_v2 as v2
import kernels


GAPS_BY_ION = tuple(permutations(range(3), 2))


class FourLayerGuide(v2.GuideV2):
    """Keep the Wave 1C stages and constrain two distinct gaps among three."""

    def __init__(self, a, seq, rings):
        if a.n_ions != 2 or len(rings) != 4:
            raise ValueError("Four-layer coordination requires exactly two ions")
        # STAGED builds the directed edges and all plane indices for four layers.
        # The original CoordHog constructor would require a third ion.
        super().__init__(a, seq, rings, (), v2.STAGED, None)
        self.arm = self.meta["arm"] = guides_c.COORD_STAGE

    def _setup(self, a, seq, rings, stems):
        self.weights["coord"] = 1.
        super()._setup(a, seq, rings, stems)
        # Within each layer, remove direction only from the coordination term.
        oxygen = {tok: j for j,(tok,name) in enumerate(zip(a.token.tolist(),a.names))
                  if str(name) == "O6"}
        layers = [[oxygen[i] for i in sorted(r)] for r in rings]
        self.octets = self.ids([u+v for u,v in zip(layers,layers[1:])])
        self.assignments = self.ids(GAPS_BY_ION)

    def _coord(self, x):
        rings = x[0,self.octets]                         # [3 gaps,8 O6,3]
        ions = x[0,self.n_rna:]                          # [2 ions,3]
        d = (rings[self.assignments] - ions[None,:,None,:]).norm(dim=-1)
        # Reduce over eight contacts first, then over two ions, so changing
        # ion order leaves each corresponding scalar cost unchanged in FP32.
        costs = kernels.well(d,2.5,3.2).mean(-1).mean(-1)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite coordination candidate")
        # Same hard selection convention as V2. First lexicographic exact tie.
        best = int(costs.detach().argmin())
        gaps = GAPS_BY_ION[best]
        order = sorted(range(2), key=gaps.__getitem__)
        pairs = [[gaps[i],i] for i in order]
        return costs[best], dict(
            gap_ion_pairs=pairs, ion_assignment=order,
            gap_by_ion=list(gaps), omitted_gap=3-sum(gaps),
            assignment_costs=costs.detach().tolist(),
            assignment_ties=int((costs == costs[best]).sum()),
            ion_o6_distances=d[best,order].detach().tolist())

    def energies(self, x, t):
        ij, low, high = self.potentials["hog"]
        d = (x[:,ij[:,0]] - x[:,ij[:,1]]).norm(dim=-1)
        costs = {"hog": kernels.well(d,low,high).mean()}
        costs["coord"], stats = self._coord(x)
        if t < v2.SWITCH:
            late, log = v2._late(x,self.plan_idx)
            costs.update(late)
            stats.update(log)
        return costs, dict(self.meta, **stats)


def build_oof(a, seq, rings):
    """Keep two- and three-layer guides byte-for-byte on the Wave 1C code path."""
    q = tuple(tuple(map(index,row)) for row in rings)
    if len(q) in (2,3):
        return guides_c.build_c(a,seq,q,(),guides_c.COORD_STAGE)
    if len(q) == 4:
        return FourLayerGuide(a,seq,q)
    raise ValueError("Expected two, three, or four G layers")
