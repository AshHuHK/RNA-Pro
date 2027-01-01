"""Map one or more physical RNA strands to the strand-aware gap8 pair field."""
from dataclasses import dataclass
import torch

GAP = 8
EDGES = [*range(11), 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
BASES = "ACGU"
PAIR_TYPES = ("AU", "UA", "GC", "CG", "GU", "UG")
IUPAC = set("ACGURYSWKMBDHVN")


@dataclass
class Layout:
    chains: dict
    coordinates: list
    slots: dict
    tokens: torch.Tensor
    valid: torch.Tensor
    chain: torch.Tensor
    relpos: torch.Tensor
    pair_type: torch.Tensor
    domain: torch.Tensor

    def index(self, chain, pos):
        if type(pos) is not int or (chain, pos) not in self.slots:
            raise ValueError(f"Unknown physical residue {chain!r}, {pos!r}")
        return self.slots[chain, pos]

    def edges(self, edges):
        output = []
        for a, i, b, j in edges:
            x, y = sorted((self.index(a, i), self.index(b, j)))
            if x == y:
                raise ValueError("Self pair")
            output.append((x, y))
        return output

    def physical_edges(self, edges):
        return [[*self.coordinates[i], *self.coordinates[j]] for i, j in sorted(edges)]


def make_layout(strands, device="cpu"):
    if not isinstance(strands, list) or not strands:
        raise ValueError("chains must be a nonempty list of physical strands")
    seqs, coordinates, fields = {}, [], []
    for index, strand in enumerate(strands):
        label, seq = strand["id"], strand["sequence"].upper().replace("T", "U")
        if not isinstance(label, str) or not label or label in seqs or not seq or set(seq)-IUPAC:
            raise ValueError(f"Invalid or repeated chain {label!r}, or non-IUPAC sequence")
        if index:
            coordinates.extend([None] * GAP)
            fields.extend([(4, -1, -1, -1)] * GAP)
        seq_group = list(seqs.values()).index(seq) if seq in seqs.values() else index
        seqs[label] = seq
        for pos, nt in enumerate(seq, 1):
            coordinates.append((label, pos))
            fields.append((BASES.index(nt) if nt in BASES else 4, index, pos, seq_group))
    nt, chain, pos, group = torch.tensor(fields, device=device).T
    valid = chain >= 0
    real = valid[:, None] & valid[None, :]
    same = chain[:, None] == chain[None, :]
    local = pos[None, :] - pos[:, None]
    bins = torch.bucketize(local.abs(), torch.tensor(EDGES, device=device), right=True)
    cross = 45 + (chain[None, :] < chain[:, None]).long() + 2 * (group[None, :] == group[:, None]).long()
    relpos = torch.where(same, 22 + local.sign() * bins, cross).masked_fill(~real, 22)
    pair_type = torch.zeros_like(relpos)
    for index, (a, b) in enumerate(PAIR_TYPES, 1):
        pair_type[(nt[:, None] == BASES.index(a)) & (nt[None, :] == BASES.index(b))] = index
    domain = real & (pair_type > 0) & (~same | (local.abs() > 3))
    return Layout(seqs, coordinates, {k: i for i, k in enumerate(coordinates) if k}, nt, valid,
                  chain, relpos, pair_type, domain)
