"""CPU-only geometry checks. Synthetic coordinates, no target inputs, no scoring."""
import os
from collections import Counter
import torch
from frames import prepare

BACKBONE = "P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1'".split()
BASE = {
    "A": "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
    "C": "N1 C2 O2 N3 C4 N4 C5 C6",
    "G": "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
    "U": "N1 C2 O2 N3 C4 O4 C5 C6",
}


def sample(seq="ACGU"):
    keys = [(1, "OP3")]
    for i, base in enumerate(seq, 1):
        keys.extend((i, name) for name in BACKBONE + BASE[base].split())
    g = torch.Generator(device="cpu").manual_seed(6801)
    x = 1.75*torch.randn((len(keys), 3), generator=g, dtype=torch.float32)
    x[:, 0] += torch.tensor([4.0*i for i, _ in keys])
    return keys, x


def check_full():
    keys, x = sample()
    out = prepare("ACGU", keys, x)
    assert set(out) == {"hydrogen", "parent", "polar", "acceptor", "neighbors", "rings"}
    h, p, pol = out["hydrogen"], out["parent"], out["polar"]
    assert h.shape == (44, 3) and h.dtype == torch.float32 and torch.isfinite(h).all()
    assert p.shape == pol.shape == (44,) and p.dtype == torch.long and pol.dtype == torch.bool
    assert out["neighbors"].shape == (len(keys), 4) and out["neighbors"].dtype == torch.long
    assert out["acceptor"].shape == (len(keys),) and out["acceptor"].dtype == torch.bool
    assert int(pol.sum()) == 13 and int(out["acceptor"].sum()) == 35
    assert [keys[i][1].startswith(("N", "O")) for i in p] == pol.tolist()
    assert Counter(keys[i][0] for i in p) == {j: 11 for j in range(1, 5)}
    assert [i for i, ids in out["rings"]] == [1, 1, 2, 3, 3, 4]
    assert [len(ids) for i, ids in out["rings"]] == [6, 5, 6, 6, 5, 6]
    neigh = [{i for i in row if i >= 0} for row in out["neighbors"].tolist()]
    for j, row in enumerate(neigh):
        assert j not in row and all(j in neigh[v] for v in row)
    for i, ids in out["rings"]:
        assert all(keys[j][0] == i for j in ids)
        assert all(k in neigh[j] for j, k in zip(ids, ids[1:]+ids[:1]))
    for i in range(1, 4):
        assert keys.index((i, "O3'")) in neigh[keys.index((i+1, "P"))]
    for i in range(1, 5):
        assert len(neigh[keys.index((i, "P"))]) == 4
    lens = []
    for row in p:
        parent = keys[row][1]
        lens.append(.86 if parent.startswith("N") else .84 if parent.startswith("O")
                    else .98 if "'" in parent else .93)
    err = (torch.linalg.vector_norm(h-x[p], dim=1) - torch.tensor(lens)).abs().max().item()
    assert err < 3e-6
    assert all(torch.equal(v, prepare("ACGU", keys, x)[k]) for k, v in out.items() if k != "rings")
    print("full", len(keys), "heavy", len(h), "H", int(pol.sum()), "polar",
          int(out["acceptor"].sum()), "acceptors", len(out["rings"]), "rings max_H_length_error", err)


def check_derivatives():
    keys, x = sample()
    x.requires_grad_(True)
    ref = prepare("ACGU", keys, x)
    h = ref["hydrogen"]
    rot = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shift = torch.tensor([.75, 1.25, -.125])
    moved = prepare("ACGU", keys, x@rot + shift)
    err = (h@rot + shift - moved["hydrogen"]).abs().max().item()
    assert err < 5e-6
    grad, = torch.autograd.grad(h.sum(), x, retain_graph=True)
    assert torch.allclose(grad.sum(0), torch.full((3,), float(len(h))), atol=2e-5, rtol=0)
    g = torch.Generator(device="cpu").manual_seed(6802)
    direction = torch.randn(x.shape, generator=g)
    direction = direction / direction.norm()
    basis = torch.randn(h.shape, generator=g)
    dot = (torch.autograd.grad((h*basis).sum(), x)[0]*direction).sum()
    assert torch.isfinite(dot)
    delta = .003
    pos, neg = [prepare("ACGU", keys, x.detach()+s*direction)["hydrogen"] for s in (delta, -delta)]
    fd = ((pos-neg)*basis).sum()/(2*delta)
    assert abs(float(fd-dot)) < .008
    perm = torch.randperm(len(keys), generator=g)
    alt = prepare("ACGU", [keys[j] for j in perm], x.detach()[perm])
    assert torch.equal(perm[alt["parent"]], ref["parent"])
    assert torch.allclose(alt["hydrogen"], h.detach(), atol=3e-6, rtol=0)
    print("equivariance_max_error", err, "directional_autograd", float(dot),
          "central_difference", float(fd), "abs_error", abs(float(fd-dot)))


def check_missing():
    keys, x = sample()
    removed = {(1, "N7"), (2, "O2'"), (2, "C6"), (4, "P")}
    keep = [i for i, key in enumerate(keys) if key not in removed and key[0] != 3]
    labels = [keys[i] for i in keep]
    out = prepare("ACGU", labels, x[keep])
    assert [(i, len(r)) for i, r in out["rings"]] == [(1, 6), (4, 6)]
    parents = [labels[j] for j in out["parent"]]
    assert (1, "C8") not in parents and (2, "C2'") not in parents
    assert (2, "O3'") not in parents and (4, "O3'") in parents
    assert all(labels[j][0] == 2 for j in out["neighbors"][labels.index((2, "O3'"))] if j >= 0)
    blank = prepare("A", [], torch.empty(0, 3))
    assert blank["neighbors"].shape == (0, 4) and blank["hydrogen"].shape == (0, 3)
    flat = prepare("ACGU", keys, torch.zeros_like(x))
    assert flat["hydrogen"].shape == (0, 3)
    for bad in [[(1, "O1P"), (1, "OP1")], [(0, "C4")], [(5, "N3")]]:
        try:
            prepare("ACGU", bad, torch.zeros(len(bad), 3))
        except ValueError:
            continue
        raise AssertionError("invalid key accepted")
    print("missing", len(labels), "heavy", len(parents), "H", len(out["rings"]),
          "rings; no false terminal H, duplicates and invalid residues rejected")


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("torch", torch.__version__, "CPU", torch.get_default_dtype(), "threads", torch.get_num_threads())
    check_full()
    check_derivatives()
    check_missing()
    assert not torch.cuda.is_initialized()
    print("PASS")
