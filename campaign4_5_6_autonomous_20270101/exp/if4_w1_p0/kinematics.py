"""CPU FP32 rigid/torsional motions and starting-conformer internal restraints.

RDKit supplies graph information only at construction. No fitting, reference
lookup, force-field calls or data loading. Coordinates use Å, angles radians.
"""
from itertools import combinations, product
import math
import torch
from rdkit import Chem

F = torch.float32
EPS = 1.e-6


def _check(t, shape):
    if (not isinstance(t, torch.Tensor) or t.device.type != 'cpu' or t.dtype != F
            or t.shape != shape or not torch.isfinite(t).all()):
        raise ValueError(f'expected finite CPU float32 tensor with shape {shape}')


def _index(items, width):
    return torch.tensor(items, dtype=torch.long).reshape(-1, width)


def _norm(v):
    return torch.linalg.vector_norm(v, dim=-1)


def _unit(v):
    return v / _norm(v).clamp_min(EPS)[..., None]


def _dot(a, b):
    return (a * b).sum(-1)


def _cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def _frame(x, indices):
    # For a-b-c-d use the two normalized projections orthogonal to b->c.
    i, j, k, l = indices.T
    u = _unit(x[:, k] - x[:, j])
    a, b = x[:, i] - x[:, j], x[:, l] - x[:, k]
    a = _unit(a - u * _dot(a, u)[..., None])
    b = _unit(b - u * _dot(b, u)[..., None])
    return torch.stack((_dot(a, b), _dot(u, _cross(a, b))), -1)


def _triple(x, indices):
    i, j, k, l = indices.T
    y = x[:, i]
    a, b, c = (_unit(x[:, s] - y) for s in (j, k, l))
    return _dot(a, _cross(b, c))


def _component(adj, start, skip):
    seen = set()
    pending = [start]
    while pending:
        a = pending.pop()
        if a in seen:
            continue
        seen.add(a)
        pending.extend(v for v in adj[a] if v != skip and v not in seen)
    return sorted(seen)


def _amide(mol, adj, i, j):
    for n, c in ((i, j), (j, i)):
        if mol.GetAtomWithIdx(n).GetAtomicNum() != 7 or mol.GetAtomWithIdx(c).GetAtomicNum() != 6:
            continue
        if any(mol.GetAtomWithIdx(k).GetAtomicNum() == 8
               and mol.GetBondBetweenAtoms(c, k).GetBondType() == Chem.BondType.DOUBLE
               for k in adj[c]):
            return True
    return False


class Kinematics:
    """One fixed CCD heavy-atom graph and a detached starting conformer."""

    def __init__(self, mol, anchor):
        n = mol.GetNumAtoms()
        if n == 0 or mol.GetNumConformers() or any(a.GetAtomicNum() <= 1 for a in mol.GetAtoms()):
            raise ValueError('supply a nonempty heavy-atom graph without conformers')
        _check(anchor, (n, 3))
        self.n = n
        self.anchor = anchor.detach().clone()
        adj = [sorted(b.GetIdx() for b in a.GetNeighbors()) for a in mol.GetAtoms()]
        bonds = [(i, j) for i in range(n) for j in adj[i] if i < j]
        self.bonds = _index(bonds, 2)
        self.angles = _index([(i, j, k) for j in range(n) for i, k in combinations(adj[j], 2)], 3)
        flat, stereo = [], []
        for atom in mol.GetAtoms():
            i = atom.GetIdx()
            items = [(i, *t) for t in combinations(adj[i], 3)]
            if atom.GetHybridization() == Chem.HybridizationType.SP2:
                flat.extend(items)
            if (atom.GetHybridization() == Chem.HybridizationType.SP3
                    or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED):
                stereo.extend(items)
        self.flat, self.stereo = _index(flat, 4), _index(stereo, 4)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True))
        self.axes = []
        moving, planar, torsion, weights = [], [], [], []
        for i, j in bonds:
            if min(len(adj[i]), len(adj[j])) < 2:
                continue
            if any(mol.GetAtomWithIdx(k).GetHybridization() == Chem.HybridizationType.SP for k in (i, j)):
                continue
            bond = mol.GetBondBetweenAtoms(i, j)
            ends = list(product([a for a in adj[i] if a != j], [b for b in adj[j] if b != i]))
            quads = [(a, i, j, b) for a, b in ends if a != b]
            if (bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC)
                    or _amide(mol, adj, i, j)):
                planar.extend(quads)
                continue
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            left, right = _component(adj, i, j), _component(adj, j, i)
            # Move the smaller component. Resolve equal sizes by symmetry class,
            # then by the specified CCD index. The two axis atoms never move.
            if (len(left), ranks[i], i) < (len(right), ranks[j], j):
                i, j, right = j, i, left
            self.axes.append((i, j))
            moving.append([k in right and k != j for k in range(n)])
            torsion.extend(quads)
            weights.extend([1. / len(quads)] * len(quads))
        self.nrot = len(self.axes)
        self._axis = _index(self.axes, 2)
        self.moving = torch.tensor(moving, dtype=torch.bool).reshape(self.nrot, n)
        self.planar, self.torsion = _index(planar, 4), _index(torsion, 4)
        self.weights = torch.tensor(weights, dtype=F)
        # Graph-only nonbonds. Distinct components contribute all cross-pairs.
        pairs = [(i, j) for i, j in combinations(range(n), 2)
                 if j not in adj[i] and not any(j in adj[t] for t in adj[i])]
        self.remote = _index(pairs, 2)
        pt = Chem.GetPeriodicTable()
        radii = torch.tensor([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()], dtype=F)
        self.limit = .75 * radii[self.remote].sum(1)
        self._origin = self._features(self.anchor[None])
        if (self._origin[0] < EPS).any():
            raise ValueError('zero-length starting bond')

    def _validate(self, x):
        _check(x, (len(x), self.n, 3))

    def apply(self, x, q):
        """Apply moving-side torsions, rotation about the resulting centroid, then translation."""
        self._validate(x)
        _check(q, (len(x), 6 + self.nrot))
        y = x
        for k, (i, j) in enumerate(self.axes):
            u = _unit(y[:, j] - y[:, i])[:, None, :]
            lever = y - y[:, i:i + 1]
            v = _cross(u, lever)
            angle = q[:, 6 + k, None, None]
            d = torch.sin(angle) * v + 2 * torch.sin(.5 * angle).square() * _cross(u, v)
            y = y + d * self.moving[k, :, None]
        rot = q[:, None, 3:6]
        theta = _norm(rot)[..., None]
        v = _cross(rot, y - y.mean(1, keepdim=True))
        # sinc is normalized by pi in torch. Both terms are regular at zero.
        d = torch.sinc(theta / math.pi) * v + .5 * torch.sinc(theta / (2 * math.pi)).square() * _cross(rot, v)
        return y + d + q[:, None, :3]

    def jac(self, x):
        """Analytic d(apply)/dq at zero, shape [B,N,3,6+nrot]."""
        self._validate(x)
        eye = torch.eye(3, dtype=F).expand(len(x), self.n, 3, 3)
        rot = _cross(eye, (x - x.mean(1, keepdim=True))[:, :, None]).transpose(-1, -2)
        if not self.nrot:
            return torch.cat((eye, rot), -1)
        i, j = self._axis.T
        origin = x[:, i]
        u = _unit(x[:, j] - origin)
        tors = _cross(u[:, :, None], x[:, None] - origin[:, :, None]) * self.moving[None, :, :, None]
        return torch.cat((eye, rot, tors.permute(0, 2, 3, 1)), -1)

    def _features(self, x):
        i, j = self.bonds.T
        bonds = _norm(x[:, i] - x[:, j])
        i, j, k = self.angles.T
        angle = _dot(_unit(x[:, i] - x[:, j]), _unit(x[:, k] - x[:, j]))
        return (bonds, angle, _triple(x, self.flat), _triple(x, self.stereo),
                _frame(x, self.planar), _frame(x, self.torsion))

    def _remote_dist(self, x):
        i, j = self.remote.T
        return _norm(x[:, i] - x[:, j])

    def hard(self, x):
        """True means a heavy-atom overlap <2 Å at graph distance >2."""
        self._validate(x)
        return (self._remote_dist(x) < 2.).any(-1)

    def components(self, x):
        """Dimensionless restraints. All shape targets come from the fixed anchor."""
        self._validate(x)
        b, a, p, s, d, t = self._features(x)
        b0, a0, p0, s0, d0, t0 = self._origin
        def penalty(delta, width):
            return .5 * (delta / width).square().sum(-1)
        return dict(
            bond=penalty(b - b0, .05),
            angle=penalty(a - a0, .08),
            planar=penalty(p - p0, .1) + penalty((d - d0).flatten(1), .15),
            stereo=penalty(s - s0, .1) + penalty((-s * s0.sign()).relu(), .05),
            torsion=.125 * ((t - t0).square().sum(-1) * self.weights).sum(-1),
            nonbond=penalty((self.limit - self._remote_dist(x)).relu(), .35),
        )

    def internal(self, x):
        """Sum of all internal terms, one FP32 value per independent input."""
        return sum(self.components(x).values())
