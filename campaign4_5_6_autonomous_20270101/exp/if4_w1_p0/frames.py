"""Standard RNA receptor topology and FP32 local riding-hydrogen frames.

Only the caller's RNA atoms enter this calculation. Local construction follows
the released V4 geometry, with missing-atom guards and explicit heavy topology.
No score, coordinates, library or model is read at runtime.
"""
import math
import operator

import torch

# Each successive pair, including the closing pair, is bonded.
_SIX = ("N1", "C2", "N3", "C4", "C5", "C6")
_FIVE = ("N9", "C8", "N7", "C5", "C4")
_SUGAR = ("C1'", "C2'", "C3'", "C4'", "O4'")
_SIDE = {"A": (("C6", "N6"),), "G": (("C6", "O6"), ("C2", "N2")),
         "C": (("C2", "O2"), ("C4", "N4")), "U": (("C2", "O2"), ("C4", "O4"))}
_BACK = (("OP3", "P"), ("OP1", "P"), ("OP2", "P"), ("P", "O5'"),
         ("O5'", "C5'"), ("C5'", "C4'"), ("C3'", "O3'"), ("C2'", "O2'"))
_ACCEPT_N = {"A": ("N1", "N3", "N7"), "G": ("N3", "N7"), "C": ("N3",), "U": ()}
_RING_H = {
    "A": (("C2", "N1", "N3"), ("C8", "N7", "N9")),
    "G": (("N1", "C2", "C6"), ("C8", "N7", "N9")),
    "C": (("C5", "C4", "C6"), ("C6", "C5", "N1")),
    "U": (("C5", "C4", "C6"), ("C6", "C5", "N1"), ("N3", "C2", "C4")),
}
_AMINO = {"A": ("N6", "C6", "N1"), "C": ("N4", "C4", "N3"), "G": ("N2", "C2", "N3")}
_ALIASES = {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3"}
_EPS = 1.e-6


def _unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(_EPS)


def _valid(*vectors):
    return torch.stack([torch.linalg.vector_norm(v, dim=-1) > _EPS for v in vectors]).all(0)


def _frame(x, triplets):
    p, a, b = x[triplets].unbind(1)
    axis = _unit(p-a)
    side = b-a
    side = side - axis*(axis*side).sum(-1, keepdim=True)
    return p, axis, _unit(side), _valid(p-a, side)


def _hydroxyl(x, ids, rot):
    p, axis, side, good = _frame(x, ids)
    plane = side*rot[:, :1] + torch.linalg.cross(axis, side)*rot[:, 1:2]
    return p + .84*(axis/3 + math.sqrt(8/9)*plane), good


@torch.no_grad()
def _rotamers(x, ids, adjacency, acceptor):
    """Select a receptor-only O-H orientation once. Ties use the first angle."""
    angle = torch.arange(12, dtype=x.dtype, device=x.device)*(math.pi/6)
    rot = torch.stack([angle.cos(), angle.sin()], dim=1)
    selected = []
    for part in ids.split(64):
        blocked = torch.zeros((len(part), len(x)), dtype=torch.bool, device=x.device)
        for i, parent in enumerate(part[:, 0].tolist()):
            one = adjacency[parent] | {parent}
            two = one.union(*(adjacency[j] for j in one))
            blocked[i, sorted(two)] = True
        scores = []
        for choice in rot:
            h, _ = _hydroxyl(x, part, choice.expand(len(part), -1))
            d = torch.cdist(h, x, compute_mode="donot_use_mm_for_euclid_dist").masked_fill(blocked, 20.)
            gap = (torch.where(acceptor, 1.65, 2.45) - d).relu().square()
            polar = torch.exp(-((d-1.9)/.4).square())*acceptor
            scores.append(gap.sum(1) - .04*polar.amax(1))
        selected.append(rot[torch.stack(scores).argmin(0)])
    return torch.cat(selected)


def prepare(seq, keys, x):
    """Return H coordinates, parent indices, polar flags, acceptors, neighbors and rings.

    seq describes one RNA chain. keys are (one-based residue, atom name).
    Atom indices address the original zero-based rows of x; missing atoms are
    never synthesized. This function is deterministic and CPU FP32 only.
    """
    if not isinstance(seq, str) or not seq or set(seq)-set("ACGU"):
        raise ValueError("expected a nonempty uppercase standard RNA sequence")
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.device.type != "cpu":
        raise TypeError("expected a CPU float32 tensor")
    if x.shape != (len(keys), 3) or not torch.isfinite(x).all():
        raise ValueError("coordinates must be finite [len(keys), 3]")
    labels = []
    for resid, name in keys:
        resid = operator.index(resid)
        name = str(name).strip().replace("*", "'")
        if not 1 <= resid <= len(seq) or not name or name.startswith(("H", "D")):
            raise ValueError("invalid one-based RNA heavy-atom key")
        labels.append((resid, _ALIASES.get(name, name)))
    index = {key: i for i, key in enumerate(labels)}
    if len(index) != len(labels):
        raise ValueError("repeated RNA atom key after normalization")
    acceptor = torch.tensor([n.startswith("O") or n in _ACCEPT_N[seq[i-1]] for i, n in labels],
                            dtype=torch.bool, device=x.device)
    adjacency = [set() for _ in labels]
    rings, sugar, ch2, base_h, amino, oh = [], [], [], [], [], []

    def bond(a, b):
        if a in index and b in index:
            j, k = index[a], index[b]
            adjacency[j].add(k)
            adjacency[k].add(j)

    for i, base in enumerate(seq, 1):
        def complete(names):
            ids = tuple(index.get((i, n)) for n in names)
            return None if None in ids else ids

        def add(target, *names):
            item = complete(names)
            if item is not None:
                target.append(item)

        gly = "N9" if base in "AG" else "N1"
        cycles = (_SIX, _FIVE) if base in "AG" else (_SIX,)
        for cycle in (*cycles, _SUGAR):
            for a, b in zip(cycle, cycle[1:]+cycle[:1]):
                bond((i, a), (i, b))
            ring = complete(cycle)
            if cycle != _SUGAR and ring is not None:
                rings.append((i, list(ring)))
        for a, b in (*_BACK, *_SIDE[base], ("C1'", gly)):
            bond((i, a), (i, b))
        # OP3 identifies a terminal phosphate, so it cannot take a fifth bond.
        if i > 1 and (i, "OP3") not in index:
            bond((i-1, "O3'"), (i, "P"))
        add(sugar, "C1'", "O4'", "C2'", gly)
        add(sugar, "C2'", "C1'", "C3'", "O2'")
        add(sugar, "C3'", "C2'", "C4'", "O3'")
        add(sugar, "C4'", "C3'", "C5'", "O4'")
        add(ch2, "C5'", "C4'", "O5'")
        for frame in _RING_H[base]:
            add(base_h, *frame)
        if base in _AMINO:
            add(amino, *_AMINO[base])
        add(oh, "O2'", "C2'", "C1'")
        if i == len(seq):
            add(oh, "O3'", "C3'", "C4'")

    neighbors = torch.tensor([sorted(row) + [-1]*(4-len(row)) for row in adjacency],
                             dtype=torch.long, device=x.device).reshape(-1, 4)
    heavy_polar = torch.tensor([n.startswith(("N", "O")) for _, n in labels],
                               dtype=torch.bool, device=x.device)
    hydrogen, parents = [], []

    def table(items):
        return torch.tensor(items, dtype=torch.long, device=x.device)

    def put(ids, coords, good):
        parents.append(ids[good, 0])
        hydrogen.append(coords[good])

    if sugar:
        ids = table(sugar)
        p, a, b, c = x[ids].unbind(1)
        axis = _unit(p-a) + _unit(p-b) + _unit(p-c)
        put(ids, p + .98*_unit(axis), _valid(p-a, p-b, p-c, axis))
    if ch2:
        ids = table(ch2)
        p, a, b = x[ids].unbind(1)
        mid = _unit(p-a) + _unit(p-b)
        normal = torch.linalg.cross(a-p, b-p)
        good = _valid(mid, normal)
        for sign in (1, -1):
            v = math.sqrt(1/3)*_unit(mid) + sign*math.sqrt(2/3)*_unit(normal)
            put(ids, p + .98*v, good)
    if base_h:
        ids = table(base_h)
        p, a, b = x[ids].unbind(1)
        axis = _unit(p-a) + _unit(p-b)
        length = torch.where(heavy_polar[ids[:, 0]], .86, .93)[:, None]
        put(ids, p + length*_unit(axis), _valid(p-a, p-b, axis))
    if amino:
        ids = table(amino)
        p, axis, side, good = _frame(x, ids)
        for sign in (1, -1):
            put(ids, p + .86*(.5*axis + sign*math.sqrt(.75)*side), good)
    if oh:
        ids = table(oh)
        coords, good = _hydroxyl(x, ids, _rotamers(x, ids, adjacency, acceptor))
        put(ids, coords, good)

    parent = torch.cat(parents) if parents else table([])
    return {"hydrogen": torch.cat(hydrogen) if hydrogen else x[:0],
            "parent": parent, "polar": heavy_polar[parent], "acceptor": acceptor,
            "neighbors": neighbors, "rings": rings}
