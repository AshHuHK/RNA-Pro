"""CPU FP32 synthetic controls only. Never reads coordinates, topology or labels."""
import json
import os

import torch
import v3_tfg_core as core
import kernels
import guides_v2 as v


assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
core.lock_fp32_deterministic()
torch.manual_seed(3)
seq = "GGGGGGGGGGGGAUGC"
rings = [[0,1,2,3], [4,5,6,7], [8,9,10,11]]
stems = [(13,12),(14,15),(1,13)]
names = kernels.RING + ["C1'","O3'","P","N2","N6","N4","O4","O2"]
n = len(names)
L = len(seq)


def atom(i, name):
    return i*n + names.index(name)


def topology(ions):
    tok = torch.arange(L).repeat_interleave(n)
    links = torch.tensor([[atom(i, "O3'"),atom(i+1,"P")] for i in range(L-1)])
    c1 = torch.tensor([atom(i,"C1'") for i in range(L)])
    a = core.AtomTopology(tok, torch.zeros(L,dtype=torch.long), links, c1, names*L)
    a.n_rna = len(tok)
    a.n_ions = ions
    return a


a = topology(0)
ai = topology(2)
x = torch.randn(1,a.n_rna,3)*5
y = torch.cat((x,torch.randn(1,2,3)),1)
hg = v.build_v2(a,seq,rings,stems,v.HOG)
st = v.build_v2(a,seq,rings,stems,v.STAGED)
for t in [141.,140.,12.01,12.,1.2,1.19,100.]:
    with torch.no_grad():
        f = hg(x,t)
        fs = st(x,t)
    h = hg.logs[-1]
    s = st.logs[-1]
    if 1.2 <= t <= 140.:
        assert h["weights"] == {"hog":1.,"cww":.5} and h["stems"] == 2
        assert s["weights"]["plan"] == (.2 if t<=12. else 0.)
        assert s["weights"]["pore_minr"] == (.15 if t<=12. else 0.)
        assert set(s["terms"]) == ({"hog","cww","plan","pore_minr"} if t<=12. else {"hog","cww"})
        if t>12.:
            assert torch.equal(f,fs)
        assert torch.isfinite(f).all() and f.abs().max()>0.
    else:
        assert not fs.any() and not f.any()
    print("window", t, s["weights"])
json.dumps(st.logs,allow_nan=False)
for g in [st,hg]:
    assert (g.guide.t_min,g.guide.t_max) == (1.2,140.)
    assert all((r.t_min,r.t_max) == (1.2,140.) for r in g.guide.terms)

rev = [q[::-1] for q in rings]
for arm in [v.C1,v.HOG]:
    orig = v.build_v2(a,seq,rings,[],arm)
    flip = v.build_v2(a,seq,rev,[],arm)
    same = torch.equal(orig(x,30.), flip(x,30.))
    assert same == (arm==v.C1)
    print(arm, "reverse equality",same)

# Synthetic O6 sites. One far ion and one near ion for a two-layer query.
z = y.clone()
card = torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]])
for m,row in enumerate(rings):
    z[0,[atom(i,"O6") for i in row]] = card*2. + torch.tensor([0.,0.,3.4*m])
z[0,-2:] = torch.tensor([[0.,0.,8.7],[0.,0.,-.8]])
for q, match in [(rings[:2],[1]), (rings,[1,0])]:
    g = v.build_v2(ai,seq,q,stems,v.COORD)
    f = g(z,20.)
    log = g.logs[-1]
    assert log['ion_assignment'] == match and log["weights"] == {"coord":1.}
    assert torch.isfinite(f).all() and f[0,-1].norm() > 0
    assert bool(f[0,-2].norm() > 0) == (len(q)==3)
    assert torch.equal(f,g(z,20.))
    inv = z.clone()
    inv[:,-2:] = inv[:,-2:].flip(1)
    back = g(inv,20.)
    back[:,-2:] = back[:,-2:].flip(1)
    torch.testing.assert_close(back,f,rtol=1e-5,atol=1e-5)
    assert torch.equal(f,v.build_v2(ai,seq,[u[::-1] for u in q],[],v.COORD)(z,20.))
    print('layers',len(q),'match',match,'assignment costs',log['assignment_costs'],
          'ion force norms',f[:,-2:].norm(dim=-1).tolist())
    json.dumps(g.logs,allow_nan=False)
    gh = v.build_v2(ai,seq,q,stems,v.BOTH)
    fh = gh(z,20.)
    assert gh.logs[-1]["weights"] == {"coord":1.,"hog":1.}
    assert torch.equal(fh[:,-2:],f[:,-2:])
    assert not torch.equal(fh[:,:-2],f[:,:-2])
in_well = z.clone()
in_well[0,-2:] = torch.tensor([[0.,0.,5.1],[0.,0.,1.7]])
coord = v.build_v2(ai,seq,rings,[],v.COORD)
assert not coord(in_well,10.)[:,-2:].any()
assert coord.logs[-1]['terms']['coord']['info']['loss']==0
print('coord 8 contacts per gap in well, zero ion force')

# Validate no variance/centering/stack penalties in the late pore term.
flat = z[:,:-2].clone()
flat[...,2] = 0.
for row in rings:
    flat[0,[atom(i,"O6") for i in row]] = card*torch.tensor([[3.],[5.],[3.],[5.]])
st(flat,10.)
assert st.logs[-1]['terms']['pore_minr']['info']['loss']==0.
assert torch.isfinite(st(torch.zeros_like(x),10.)).all()
assert st.logs[-1]["plane_masked"] == 3
print('nonuniform radii >= 2 cost zero, degenerate planes masked',st.logs[-1]['plane_masked'])

# One synthetic Native AU pair, detected without supplying any layers.
native = torch.zeros_like(x)
native[0,atom(12,"C1'"),0] = 10.
native[0,atom(12,"N6"),0] = 3.
native[0,atom(12,"N1"),0] = 3.
native[0,atom(13,"C1'"),0] = 10.
# Use 0G--13U as the only geometrically valid trap.
native[0,atom(0,"O6"),0] = 3.
native[0,atom(0,"N1"),0] = 3.
anti = v.build_v2(a,seq,None,None,v.ANTI,native)
assert anti.pairs == [[0,13]]
anti(native,1.2)
assert anti.logs[-1]["terms"]["anti"]["info"]["loss"]==8.
print('frozen native-only pairs',anti.pairs)
empty = v.build_v2(a,seq,None,None,v.ANTI,torch.zeros_like(x))
assert torch.isfinite(empty(x,10.)).all() and not empty.pairs
for value in [float("nan"),float("inf")]:
    try:
        hg(torch.full_like(x,value),15.)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("non-finite accepted")
print("PASS synthetic CPU FP32", torch.__version__)
