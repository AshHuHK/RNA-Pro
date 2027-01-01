"""FP32, single-complex oracle diagnostic losses for the W0 RNA-first layout.

Call build once per arm. The returned module maps coordinates [1, N, 3] in Å
to an energy scalar. Apply the negative gradient when injecting a force.
"""
import hashlib
from operator import index

import numpy as np
import torch
from torch import nn

_BACK = "P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1' ".split()
_BASE = {
    'A': 'N9 C8 N7 C5 C6 N6 N1 C2 N3 C4'.split(),
    'G': 'N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4'.split(),
    'C': 'N1 C2 O2 N3 C4 N4 C5 C6'.split(),
    'U': 'N1 C2 O2 N3 C4 O4 C5 C6'.split(),
}
# Polar edge sites. +/- denote donor/acceptor, * the ribose hydroxyl.
_SITES = {
    'A': {'W': ('N6+', 'N1-'), 'H': ('N6+', 'N7-'), 'S': ('N3-', "O2'*")},
    'G': {'W': ('O6-', 'N1+', 'N2+'), 'H': ('N7-', 'O6-'), 'S': ('N2+', 'N3-', "O2'*")},
    'C': {'W': ('N4+', 'N3-', 'O2-'), 'H': ('N4+',), 'S': ('O2-', "O2'*")},
    'U': {'W': ('O4-', 'N3+', 'O2-'), 'H': ('O4-',), 'S': ('O2-', "O2'*")},
}
_CWW = {
    'AU': [('N6', 'O4'), ('N1', 'N3')],
    'GC': [('O6', 'N4'), ('N1', 'N3'), ('N2', 'O2')],
    'GU': [('O6', 'N3'), ('N1', 'O2')],
}


def _residue(x, length):
    if isinstance(x, (bool, np.bool_)):
        raise TypeError('boolean residue index')
    i = index(x)
    if not 0 <= i < length:
        raise ValueError('out-of-range residue index')
    return i


def _indices(meta, seq):
    """Require standard single-chain W0 heavy atoms, with 5′ OP3."""
    if not seq or not set(seq).issubset(_BASE) or len(seq) != meta['nucleotide_count']:
        raise ValueError('RNA sequence or token count')
    if hashlib.sha256(seq.encode()).hexdigest() != meta['seq_sha']:
        raise ValueError('sequence hash')
    residues, tokens, names = [], [], []
    for i, b in enumerate(seq):
        row = (['OP3'] if i == 0 else []) + _BACK + _BASE[b]
        residues.append({a: len(names) + j for j, a in enumerate(row)})
        names.extend(row)
        tokens.extend([i] * len(row))
    r, n = index(meta['n_rna']), index(meta['atoms'])
    if len(names) != r or n != r + meta['n_lig'] + meta['n_mg']:
        raise ValueError('W0 atom count')
    # Token layout includes one additional token per non-RNA atom in W0.
    tokens = np.asarray(tokens + list(range(len(seq), len(seq) + n - r)), dtype=np.int64)
    if hashlib.sha256(tokens.tobytes()).hexdigest() != meta['atoms_sha']['token']:
        raise ValueError('W0 token hash')
    if 'atom_name' in meta:
        if list(meta['atom_name'][:r]) != names:
            raise ValueError('RNA atom names or order')
    if 'token' in meta and not np.array_equal(meta['token'][:r], tokens[:r]):
        raise ValueError('RNA atom-to-token mapping')
    return residues


def _contacts(a, b, category):
    """Return required cWW contacts or a set of alternative edge contacts."""
    if category == 'cWW':
        if a + b in _CWW:
            return _CWW[a + b], True, 2.95
        if b + a in _CWW:
            return [(j, i) for i, j in _CWW[b + a]], True, 2.95
    left, right = _SITES[a][category[1]], _SITES[b][category[2]]
    hits = [(i[:-1], j[:-1]) for i in left for j in right
            if i[-1] != j[-1] or i[-1] == '*']
    if hits:
        return hits, False, 3.0
    # No polar complement in the simple site map. Use only an edge proximity.
    return [(i[:-1], j[:-1]) for i in left for j in right], False, 3.7


def _distance(v):
    return ((v * v).sum(dim=-1) + 1.e-4).sqrt()


def _robust(u):
    # Pseudo-Huber, transition length 1 Å and slope bounded by 1.
    return (1. + u.square()).sqrt() - 1.


class _Guide(nn.Module):
    def __init__(self, meta, seq, edges, pocket, mode, device):
        super().__init__()
        if mode not in ('edge', 'foot', 'combo', 'compress'):
            raise ValueError('unknown guide mode')
        self.mode = mode
        maps = _indices(meta, seq)
        self.shape = (1, int(meta['atoms']), 3)

        def buf(key, values, dtype=torch.long):
            self.register_buffer(key, torch.tensor(values, device=device, dtype=dtype))

        if mode == 'compress':
            buf('c1', [r["C1'"] for r in maps])
        if mode in ('edge', 'combo'):
            pairs, aux = [], []
            for i, j, cat in edges:
                i, j = _residue(i, len(seq)), _residue(j, len(seq))
                if i >= j or not isinstance(cat, str) or len(cat) != 3 or cat[0] not in 'ct' or not set(cat[1:]) <= set('WHS'):
                    raise ValueError('expected ordered i<j and a directed LW class')
                pairs.append((i, j, cat))
            if not pairs or len(set(pairs)) != len(pairs):
                raise ValueError('empty or duplicated edge list')
            for i, j, cat in sorted(pairs):
                a, b = seq[i], seq[j]
                sites, all_required, reference = _contacts(a, b, cat)
                anchors = [maps[k]["C1'"] for k in (i, j)] + [
                    maps[k]['N9' if seq[k] in 'AG' else 'N1'] for k in (i, j)]
                polar = [(maps[i][p], maps[j][q]) for p, q in sites]
                # Generic broad bands. Each purine extends this C1′ ruler by 1 Å.
                center = 9.5 + int(a in 'AG') + int(b in 'AG') - 1.5 * cat.count('S') - .4 * cat.count('H')
                halfwidth = .85 if all_required else 2.15
                aux.append((anchors, polar, all_required, reference, center, halfwidth,
                            1.0 if cat[0] == 'c' else -1.0))
            self.n_edges = len(aux)
            self.width = max(len(x[1]) for x in aux)
            gather, valid = [], []
            for anchors, polar, *_ in aux:
                gather.extend(anchors)
                valid.append([True] * len(polar) + [False] * (self.width - len(polar)))
                for ab in polar + [polar[0]] * (self.width - len(polar)):
                    gather.extend(ab)
            buf('gather', gather)
            buf('good', valid, torch.bool)
            buf('required', [x[2] for x in aux], torch.bool)
            buf('count', [len(x[1]) for x in aux], torch.float32)
            buf('ref', [[x[3]] for x in aux], torch.float32)
            buf('center', [x[4] for x in aux], torch.float32)
            buf('band_halfwidth', [x[5] for x in aux], torch.float32)
            buf('sense', [x[6] for x in aux], torch.float32)
        if mode in ('foot', 'combo'):
            ids = sorted(_residue(i, len(seq)) for i in pocket)
            if not ids or len(set(ids)) != len(ids):
                raise ValueError('expected a nonempty set of unique pocket residues')
            self.n_pocket = len(ids)
            groups = [list(maps[i].values()) for i in ids]
            w = max(map(len, groups))
            buf('site_atoms', [a for g in groups for a in g + [g[0]] * (w - len(g))])
            buf('site_ok', [[[True]] * len(g) + [[False]] * (w - len(g)) for g in groups], torch.bool)
            self.lig_start = int(meta['n_rna'])
            self.lig_end = self.lig_start + int(meta['n_lig'])
            if not self.lig_start < self.lig_end <= self.shape[1]:
                raise ValueError('missing ligand heavy atoms')

    def _edge(self, x):
        # A single gather builds all distances for a fixed graph. No non-RNA rows.
        q = x.index_select(0, self.gather).reshape(self.n_edges, -1, 3)
        c_i, c_j, n_i, n_j = q[:, :4].unbind(1)
        c1 = (_distance(c_j - c_i) - self.center).abs()
        length = _robust((c1 - self.band_halfwidth).relu())
        ab = q[:, 4:].reshape(self.n_edges, self.width, 2, 3)
        d = _distance(ab[:, :, 0] - ab[:, :, 1])
        cost = _robust((d - self.ref).abs().sub(.25).relu())
        mean = cost.masked_fill(~self.good, 0.).sum(1) / self.count
        soft = .35 * (self.count.log() - torch.logsumexp((-cost / .35).masked_fill(~self.good, -torch.inf), dim=1))
        hb = torch.where(self.required, mean, soft)
        # Cis/trans via glycosidic bond projections about the N···N axis.
        axis = n_j - n_i
        axis = axis / (axis.square().sum(-1, keepdim=True) + .25).sqrt()
        a = torch.linalg.cross(c_i - n_i, axis, dim=-1)
        b = torch.linalg.cross(c_j - n_j, axis, dim=-1)
        ab_cos = (a * b).sum(-1) / ((a.square().sum(-1) + .16) * (b.square().sum(-1) + .16)).sqrt()
        orient = (.25 - self.sense * ab_cos).relu().square()
        return (.65 * length + hb + .25 * orient).mean()

    def _foot(self, x):
        r = x.index_select(0, self.site_atoms).reshape(self.n_pocket, -1, 1, 3)
        ligand = x[self.lig_start:self.lig_end]
        distances = _distance(r - ligand)
        # One soft minimum per residue. Argmin selection would be discontinuous.
        z = (-distances / .25).masked_fill(~self.site_ok, -torch.inf)
        near = -.25 * torch.logsumexp(z.flatten(1), dim=1)
        pull = .5 * torch.nn.functional.softplus((near - 4.1) * 2.)
        return _robust(pull).mean()

    def forward(self, xyz):
        if xyz.shape != self.shape or xyz.dtype != torch.float32:
            raise ValueError('expected a W0 FP32 [1,N,3] prediction')
        if torch.is_autocast_enabled(xyz.device.type):
            raise RuntimeError('disable autocast')
        x = xyz[0]
        if self.mode == 'edge':
            return self._edge(x)
        if self.mode == 'foot':
            return self._foot(x)
        if self.mode == 'combo':
            return .5 * (self._edge(x) + self._foot(x))
        c = x.index_select(0, self.c1)
        return (1. + (c - c.mean(0)).square().sum(-1).mean()).sqrt()


def build(meta, seq, edges, pocket, mode, device):
    """Return a stateless FP32 loss. All residues use zero-based sequence indices."""
    return _Guide(meta, seq, edges, pocket, mode, device)
