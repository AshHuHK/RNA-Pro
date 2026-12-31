"""Wave 1 RNA-only geometry. Direction and layer order supplied by caller.
No structure files or target-specific constants. Coordinates in Å, costs in Å².
"""
from operator import index

import torch
import v3_tfg_core as core


RING = "N9 C8 N7 C5 C6 O6 N1 C2 N3 C4".split()
STEMS = {
    "AU": (("N6", "O4"), ("N1", "N3")),
    "GC": (("O6", "N4"), ("N1", "N3"), ("N2", "O2")),
    "GU": (("O6", "N3"), ("N1", "O2")),
}
DIRECTED = {"Arm2_G4Dir", "Jrev", "Jswap"}
PAIRWISE = {"Arm1", "Arm1_legacy"}


def well(d, low, high):
    return 0.5 * (d - d.clamp(low, high)).square()


def masked(cost, valid):
    """Mean active observations per replica, summed over independent replicas."""
    v = valid.expand_as(cost).flatten(1)
    return ((cost.flatten(1) * v).sum(1) / v.sum(1).clamp_min(1)).sum()


def planar(delta, unit):
    return delta - (delta * unit).sum(-1, keepdim=True) * unit


def plane(points):
    centered = points - points.mean(-2, keepdim=True)
    with torch.no_grad():
        cov = centered.transpose(-2, -1) @ centered / 40
        # Tiny detached 3x3 problems. Avoid dependence on GPU eigensolver support.
        eig, vec = torch.linalg.eigh(cov.cpu())
        valid = (eig[..., 1] - eig[..., 0]) > 1e-5 * eig[..., 2].clamp_min(1.)
        unit = vec[..., 0].to(points.device)
        valid = valid.to(points.device)
    return centered, unit, valid


def layers(x, idx, outside, no_stack_dist, virtual_k):
    # [B,L,4,10,3], last dimensions enumerate atom names then Cartesian axes.
    bases = x[:, idx]
    o6 = bases[..., RING.index("O6"), :]
    center = o6.mean(-2)
    centered, n, valid = plane(bases.flatten(2, 3))
    loss = {"plan": masked((centered * n.unsqueeze(-2)).sum(-1).square(), valid[..., None])}

    # Differentiable sign-independent orientation tensors. Avoid SVD backprop.
    a = bases[..., 1, :] - bases[..., 0, :]  # N9 -> C8
    b = bases[..., -1, :] - bases[..., 0, :]  # N9 -> C4
    cross = torch.linalg.cross(a, b)
    norm = cross.norm(dim=-1)
    regular = norm > 1.e-4
    u = cross / norm.clamp_min(1.e-4)[..., None]
    orient = (u[..., :, None] * u[..., None, :]).mean(-3)
    stats = dict(planes=valid.numel(), plane_masked=int((~valid).sum()),
                 bases=regular.numel(), base_masked=int((~regular).sum()))
    stats["plane_mask_rate"] = stats["plane_masked"] / stats["planes"]

    oc = o6 - center.unsqueeze(-2)
    radial = torch.where(valid[..., None, None], planar(oc, n.unsqueeze(-2)), oc)
    radius = radial.norm(dim=-1)
    # At zero radius pick an equivariant outward subgradient from the base itself.
    fallback = (bases[..., 0, :] - o6).detach()
    fallback = torch.where(valid[..., None, None], planar(fallback, n.unsqueeze(-2)), fallback)
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    radius = torch.where(radius == 0, (radial * fallback).sum(-1), radius)
    sides = (o6 - o6.roll(1, dims=2)).norm(dim=-1)
    pore = 0.5 * ((2. - radius).relu().square().mean((1, 2)) +
                  (2. * 2.**0.5 - sides).relu().square().mean((1, 2)) +
                  radius.var(-1, unbiased=False).mean(1) +
                  (oc + oc.roll(2, dims=2)).square().sum(-1).mean((1, 2)))
    loss["pore"] = pore.sum()
    stats["o6_zero_radius"] = int((radius == 0).sum())
    if center.size(1) == 1:
        return loss, stats

    delta = center[:, 1:] - center[:, :-1]
    both = valid[:, 1:] & valid[:, :-1]
    axes = torch.stack((n[:, :-1], n[:, 1:]), 2)
    height = (delta.unsqueeze(2) * axes).sum(-1).abs()
    shift2 = planar(delta.unsqueeze(2), axes).square().sum(-1)
    good = regular.all(-1)
    oriented = both & good[:, 1:] & good[:, :-1]
    alignment = (orient[:, :-1] * orient[:, 1:]).sum((-1, -2))
    stack = (masked(0.5 * shift2, both[..., None]) +
             3.4**2 * masked((1. - alignment).relu(), oriented))
    if not no_stack_dist:
        stack = stack + masked(well(height, 2.7, 4.1), both[..., None])
    loss["stack"] = stack
    stats.update(adjacent=both.numel(), axis_masked=int((~both).sum()),
                 orientation_masked=int((~oriented).sum()))
    mid = (center[:, 1:] + center[:, :-1]) * 0.5
    if virtual_k:
        # Equal-distance geometry only. No assumption of occupancy or affinity.
        octet = torch.cat((o6[:, 1:], o6[:, :-1]), dim=2)
        loss["virtual_k"] = (octet - mid.unsqueeze(2)).norm(dim=-1).var(
            dim=-1, unbiased=False).mean(1).sum()
    if outside.numel():
        length = delta.norm(dim=-1, keepdim=True)
        axis = delta / length.clamp_min(1e-6)
        offset = x[:, None, outside] - mid.unsqueeze(2)
        height_margin = length * .5 - (offset * axis.unsqueeze(2)).sum(-1).abs()
        r = radius.mean(-1).detach()
        cutoff = torch.minimum(r[:, 1:], r[:, :-1]).clamp(max=2.)[..., None]
        inside = cutoff - planar(offset, axis.unsqueeze(2)).norm(dim=-1)
        depth = torch.minimum(height_margin, inside).relu()
        loss["pore"] = loss["pore"] + masked(.5 * depth.square(), both[..., None])
    return loss, stats


class Guide:
    def __init__(self, topo, sequence, rings, stems, arm, no_stack_dist, virtual_k):
        if arm not in DIRECTED | PAIRWISE | {"Arm_cWW_Only", "Arm_AntiTrap"}:
            raise ValueError(arm)
        self.arm = arm
        self.no_stack_dist = no_stack_dist
        self.virtual_k = virtual_k
        self.logs = []
        dev = topo.token.device

        def ids(seq):
            return torch.tensor(seq, dtype=torch.long, device=dev)

        rings = [tuple(map(index, q)) for q in rings]
        members = [i for q in rings for i in q]
        core_g = set(members)
        if (not rings or any(len(q) != 4 for q in rings) or len(core_g) != len(members)
                or any(i < 0 or i >= len(sequence) or sequence[i] != "G" for i in members)):
            raise ValueError("Expected disjoint, ordered, zero-based G quartets")
        atoms = {(tok, str(n)): i for i, (tok, n) in enumerate(zip(topo.token.tolist(), topo.names))}
        if len(atoms) != len(topo.names):
            raise ValueError("Non-unique token/atom map")
        self.outside = ids([v for (tok, _), v in atoms.items() if tok not in core_g])
        self.idx = ids([[[atoms[i, a] for a in RING] for i in q] for q in rings])
        edges = [(i, j) for q in rings for i, j in zip(q, q[1:] + q[:1])]
        if arm == "Arm1_legacy":
            edges = [(i, j) for i, j in edges if abs(i-j) >= 4][:12]
        self.meta = dict(arm=arm, edges=len(edges), no_stack_dist=no_stack_dist, virtual_k=virtual_k)
        self.dist = {}
        if arm in DIRECTED:
            self.dist["hog"] = (ids([(atoms[i, a], atoms[j, b]) for i, j in edges
                                      for a, b in [("N1", "O6"), ("N2", "N7")]]), 2.5, 3.3)
        elif arm in PAIRWISE and edges:
            self.dist["pair"] = (ids([(atoms[i, "C1'"], atoms[j, "C1'"]) for i, j in edges]), 8.8, 11.8)

        accepted, dropped, hb = [], [], []
        for i, j in stems:
            i, j = index(i), index(j)
            if not (0 <= i < len(sequence) and 0 <= j < len(sequence) and i != j):
                raise ValueError("Invalid cWW indices")
            if sequence[i] + sequence[j] not in STEMS:
                i, j = j, i
            names = STEMS.get(sequence[i] + sequence[j])
            if i in core_g or j in core_g or not names:
                dropped.append([i, j])
                continue
            accepted.append((atoms[i, "C1'"], atoms[j, "C1'"]))
            hb.extend([(atoms[i, a], atoms[j, b]) for a, b in names])
        self.meta.update(stems=len(accepted), dropped_stems=dropped)
        if arm != "Arm_AntiTrap" and accepted:
            self.dist["stem_c1"] = (ids(accepted), 9.8, 11.2)
            self.dist["stem_h"] = (ids(hb), 2.5, 3.3)
        self.traps = []
        if arm == "Arm_AntiTrap":
            for base in "CU":
                pairs = [[(atoms[i, a], atoms[j, b]) for a, b in STEMS["G" + base]]
                         for i in members for j, c in enumerate(sequence) if c == base and abs(i-j) >= 4]
                if pairs:
                    self.traps.append(ids(pairs))

        self.current = {}

        def channel(name):
            def force(x, t):
                return self.current[name]
            return core.ModalityTerm(name, force)

        terms = list(self.dist)
        if arm in DIRECTED:
            terms += ["plan", "pore"]
            if len(rings) > 1:
                terms += ["stack"] + (["virtual_k"] if virtual_k else [])
        if self.traps:
            terms.append("anti")
        self.guide = core.MultiModalGuide(topo, [channel(key) for key in terms])

    def energies(self, x):
        costs, stats = {}, dict(self.meta)
        for name, (pairs, low, high) in self.dist.items():
            d = (x[:, pairs[:, 0]] - x[:, pairs[:, 1]]).norm(dim=-1)
            costs[name] = well(d, low, high).mean(1).sum()
        if self.arm in DIRECTED:
            extra, record = layers(x, self.idx, self.outside, self.no_stack_dist, self.virtual_k)
            costs.update(extra)
            stats.update(record)
        if self.traps:
            # Repel only fully formed, mutually exclusive canonical pairs of core Gs.
            anti, count = 0., 0
            for p in self.traps:
                d = (x[:, p[..., 0]] - x[:, p[..., 1]]).norm(dim=-1)
                active = ((d >= 2.4) & (d <= 3.6)).all(-1)
                anti = anti + masked(.5 * (3.6 - d).relu().square(), active[..., None])
                count += int(active.sum())
            costs["anti"] = anti
            stats["traps"] = count
        return costs, stats

    @torch.no_grad()
    def __call__(self, y, t):
        if y.dtype != torch.float32 or torch.is_autocast_enabled():
            raise TypeError("Strict FP32 required")
        if not torch.isfinite(y).all():
            raise FloatingPointError("Nonfinite input coordinates")
        with torch.enable_grad():
            x = y.detach().requires_grad_(True)
            costs, stats = self.energies(x)
            for j, (name, value) in enumerate(costs.items()):
                grad, = torch.autograd.grad(value, x, retain_graph=j+1 < len(costs))
                if not torch.isfinite(value) or not torch.isfinite(grad).all():
                    raise FloatingPointError(f"Nonfinite {name} energy/gradient")
                self.current[name] = (-grad, {"loss": float(value)})
        f, log = self.guide(y.detach(), float(t), "guided")
        self.current.clear()
        if not torch.isfinite(f).all():
            raise FloatingPointError("Nonfinite projected force")
        self.budget_vec = self.guide.budget_vec
        self.logs.append(dict(stats, t=float(t), **log))
        return f


def build_guide(topo, sequence, rings, stems, arm, *, no_stack_dist=False, virtual_k=False):
    return Guide(topo, sequence, rings, stems, arm, no_stack_dist, virtual_k)
