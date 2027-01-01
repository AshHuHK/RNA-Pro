"""CPU point-pair scalar. No file access, candidate generation or model fitting."""
from itertools import combinations

import torch
from torch import nn
from rdkit import Chem

CUT = 6.5
BLOCK = 512
MAX_DISTANCES = 1 << 20
ARMS = ("full", "type", "geo", "dist")
BACK = "P OP1 OP2 OP3 O5' C5' C4' O4' C3' O3' C2' O2' C1'".split()
BASE = {"A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
        "C": "N1 C2 O2 N3 C4 N4 C5 C6",
        "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
        "U": "N1 C2 O2 N3 C4 O4 C5 C6"}
RNA = {n: j for j, n in enumerate(BACK + [k+"."+n for k, s in BASE.items() for n in s.split()], 1)}
ALIAS = {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3"}


def _lig_type(a):
    charge = a.GetFormalCharge()
    if charge:
        return 1 if charge > 0 else 2
    z = a.GetAtomicNum()
    h = a.GetTotalNumHs() > 0
    ar = a.GetIsAromatic()
    if z == 6:
        return 3 if ar else {"SP": 4, "SP2": 5, "SP3": 6}.get(str(a.GetHybridization()), 7)
    if z == 7:
        if ar:
            return 8 if h else 9
        amide = any(nb.GetAtomicNum() == 6 and any(
            b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(nb).GetAtomicNum() in (8, 16)
            for b in nb.GetBonds()) for nb in a.GetNeighbors())
        if amide:
            return 10 if h else 11
        return 12 if h else 13
    if z == 8:
        return 14 if h else 15 if ar else 16 if a.GetDegree() == 1 else 17
    if z == 16:
        return 18 if h else 19 if ar else 20
    return {15: 21, 9: 22, 17: 23, 35: 24, 53: 25, 5: 26, 14: 27, 34: 28}.get(z, 0)


def _check(x):
    if x.dtype != torch.float32 or x.device.type != "cpu" or not torch.isfinite(x).all():
        raise ValueError("expected finite CPU float32 coordinates")


def _unit(v):
    return v / (v.square().sum(-1, keepdim=True) + 1.e-8).sqrt()


def _perm(n, seed):
    # A single random cycle, all positions moved for n > 1. Local RNG only.
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    dst = torch.empty_like(order)
    dst[order] = order.roll(1)
    return dst


def _chain(seq, keys, x):
    _check(x)
    if not seq or set(seq)-set("ACGU") or x.shape != (len(keys), 3) or not len(keys):
        raise ValueError("invalid chain")
    norm = [(int(i), str(n).strip().replace("*", "'")) for i, n in keys]
    norm = [(i, ALIAS.get(n, n)) for i, n in norm]
    if len(set(norm)) != len(keys) or any(not 1 <= i <= len(seq) for i, _ in norm):
        raise ValueError("duplicate or out-of-range key")
    order = sorted(range(len(keys)), key=norm.__getitem__)
    labels = [norm[i] for i in order]
    coords = x[order]
    index = {key: j for j, key in enumerate(labels)}
    types = torch.tensor([RNA.get(n, RNA.get(seq[i-1]+"."+n, 0)) for i, n in labels])
    anchors = [[index.get((i, n), -1) for n in ("N1", "C2", "C4")] for i in range(1, len(seq)+1)]
    anchors = torch.tensor(anchors)
    a, b, c = coords[anchors.clamp_min(0)].unbind(1)
    axes = _unit(torch.linalg.cross(b-a, c-a)) * (anchors >= 0).all(1, keepdim=True)
    axes = axes[[i-1 for i, _ in labels]]
    return (seq, tuple(labels)), coords, axes, types


class Context:
    """Fixed receptor plus one heavy molecular graph, repeated once or twice."""

    def __init__(self, chains, mol):
        if not chains or mol.GetNumConformers() or mol.GetNumAtoms() != mol.GetNumHeavyAtoms() or not mol.GetNumAtoms():
            raise ValueError("expected receptor and a nonempty conformer-free heavy graph")
        parsed = sorted((_chain(*chain) for chain in chains), key=lambda row: row[0])
        self.xyz = torch.cat([r[1] for r in parsed])
        self.axis = torch.cat([r[2] for r in parsed])
        self.rna = torch.cat([r[3] for r in parsed])
        self.lig = torch.tensor([_lig_type(a) for a in mol.GetAtoms()])
        self.n = len(self.lig)
        # Tied graph orbits are indistinguishable. Treat them as equal-mass units.
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True, includeAtomMaps=False))
        classes = {}
        for rank in sorted(set(ranks)):
            ids = [i for i, r in enumerate(ranks) if r == rank]
            if len(set(self.lig[ids].tolist())) != 1:
                raise ValueError("mixed atom roles in graph orbit")
            classes.setdefault(len(ids), []).append(ids)
        self.lig_perm = torch.arange(self.n)
        self.rna_perm = torch.empty_like(self.rna)
        self.geo_perm = torch.empty(len(self.rna), self.n, dtype=torch.long)
        for mult, members in classes.items():
            cols = torch.tensor(members)
            self.lig_perm[cols] = cols[_perm(len(cols), 75101+mult)]
        start = 0
        previous = None
        for key, _, _, rt in parsed:
            if previous != key:
                salt = start
            previous = key
            count = len(rt)
            self.rna_perm[start:start+count] = start + _perm(count, 75201+salt)
            for mult, members in classes.items():
                cols = torch.tensor(members)
                # Each row is one receptor atom times one ligand symmetry orbit.
                ids = (torch.arange(start, start+count)[:, None, None]*self.n + cols).reshape(-1, mult)
                reorder = _perm(len(ids), 75301+mult+salt)
                self.geo_perm.view(-1)[ids] = ids[reorder]
            start += count
        self.geo_perm = self.geo_perm.flatten()
        self.left = self.rna[:, None].expand(-1, self.n).reshape(-1)
        self.right = self.lig.repeat(len(self.rna))
        self.shuf_left = self.rna[self.rna_perm].repeat_interleave(self.n)
        self.shuf_right = self.lig[self.lig_perm].repeat(len(self.rna))
        self.centers = torch.linspace(0., 6., 12, dtype=torch.float32)
        # Average unoriented plane projectors over all unordered neighbor pairs.
        triples = []
        for a in mol.GetAtoms():
            i = a.GetIdx()
            neighbors = [v.GetIdx() for v in a.GetNeighbors()]
            triples.extend((i, j, k) for j, k in combinations(neighbors, 2))
            if len(neighbors) == 1:
                triples.append((i, neighbors[0], neighbors[0]))
        self.triples = torch.tensor(triples, dtype=torch.long).reshape(-1, 3)

    def control_stats(self):
        """Report permutation degeneracies without rejecting or relabeling a sample."""
        r, l = self.rna, self.lig
        a, b = self.left, self.right
        g = self.geo_perm
        return dict(rna_total=len(r), ligand_total=len(l), edges=len(g),
                    rna_changed=int((r != r[self.rna_perm]).sum()),
                    ligand_changed=int((l != l[self.lig_perm]).sum()),
                    type_pair_changed=int(((a != self.shuf_left) | (b != self.shuf_right)).sum()),
                    geo_moved=int((g != torch.arange(len(g))).sum()),
                    geo_pair_changed=int(((a != a[g]) | (b != b[g])).sum()))

    def _projectors(self, y):
        i, j, k = self.triples.T
        u, v = y[:, j]-y[:, i], y[:, k]-y[:, i]
        normal = torch.where((j == k)[None, :, None], u, torch.linalg.cross(u, v))
        normal = _unit(normal)
        dyad = normal[..., :, None] * normal[..., None, :]
        out = y.new_zeros(len(y), self.n, 3, 3).index_add(1, i, dyad)
        return out / torch.bincount(i, minlength=self.n).clamp_min(1)[None, :, None, None]

    def geometry(self, x):
        _check(x)
        if x.ndim != 4 or x.size(1) not in (1, 2) or x.shape[2:] != (self.n, 3) or not len(x):
            raise ValueError("expected nonempty [B,C,A,3], C=1 or 2")
        y = x.flatten(0, 1)
        # Discrete broad phase only. No reference-dependent crop or fixed neighbors.
        chunks = []
        step = max(1, MAX_DISTANCES//(len(y)*self.n))
        with torch.no_grad():
            for lo in range(0, len(self.xyz), min(step, BLOCK)):
                rec = self.xyz[lo:lo+min(step, BLOCK)]
                d = torch.cdist(rec, y.reshape(-1, 3), compute_mode="donot_use_mm_for_euclid_dist")
                r, flat = torch.where(d < CUT)
                chunks.append(torch.stack((r+lo, flat)))
        r, flat = torch.cat(chunks, 1)
        group, a = flat//self.n, flat%self.n
        edge = r*self.n+a
        delta = y[group, a]-self.xyz[r]
        d = (delta.square().sum(-1, keepdim=True)+1.e-6).sqrt()
        unit = delta/d
        u = self.axis[r]
        proj = self._projectors(y)[group, a]
        def cosine2(v):
            return (v*(proj@v.unsqueeze(-1)).squeeze(-1)).sum(-1, keepdim=True)
        angle = torch.cat(((unit*u).sum(-1, keepdim=True).square(), cosine2(unit), cosine2(u)), -1)
        radial = torch.exp(-2*(d-self.centers).square())
        # Quintic smoothstep written in factored form to avoid cancellation.
        t = (d/CUT).clamp(max=1.)
        w = (1-t).pow(3)*(1+3*t+6*t.square())/(1+(d/4.).pow(6))
        empty = x[..., 0].sum(-1)*0.
        return empty, group, edge, radial, angle, w.flatten()

    def transform(self, geom, arm):
        empty, group, edge, radial, angle, w = geom
        if arm == "geo":
            edge = self.geo_perm[edge]
        if arm == "type":
            left, right = self.shuf_left[edge], self.shuf_right[edge]
        elif arm in ("full", "geo"):
            left, right = self.left[edge], self.right[edge]
        elif arm == "dist":
            left, right, angle = torch.zeros_like(edge), torch.zeros_like(edge), torch.zeros_like(angle)
        else:
            raise ValueError(arm)
        return empty, group, left, right, torch.cat((radial, angle), -1), w

    def features(self, x, arm):
        return self.transform(self.geometry(x), arm)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Embedding(64, 8)
        self.right = nn.Embedding(32, 8)
        self.mix = nn.Sequential(nn.Linear(23, 24), nn.SiLU(), nn.Linear(24, 12),
                                 nn.SiLU(), nn.Linear(12, 1))

    def forward(self, features):
        empty, group, left, right, geom, w = features
        channels = self.left(left)*self.right(right)
        values = self.mix(torch.cat((channels, geom), -1)).flatten()
        zeros = empty.flatten()
        numerator = zeros.index_add(0, group, w*values)
        mass = zeros.index_add(0, group, w)
        # A finite denominator preserves smooth decay even for a single crossing.
        return (numerator/(1.0+mass)).reshape_as(empty).sum(-1)
