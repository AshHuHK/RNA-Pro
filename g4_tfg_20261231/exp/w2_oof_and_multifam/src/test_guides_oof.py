"""Synthetic CPU FP32 tests only. No external files, reference structures or labels."""
from itertools import permutations
import json
import os

import torch
import guides_c
import guides_oof as oof
import kernels
import v3_tfg_core as core


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    core.lock_fp32_deterministic()
    torch.manual_seed(42)
    seq = "G"*16
    q = [list(range(i,i+4)) for i in range(0,16,4)]
    names = kernels.RING + ["C1'", "O3'", "P", "N2"]
    n = len(names)
    tok = torch.arange(16).repeat_interleave(n)
    c1 = torch.arange(16)*n + names.index("C1'")
    links = torch.tensor([[i*n+names.index("O3'"), (i+1)*n+names.index("P")] for i in range(15)])
    a = core.AtomTopology(tok,torch.zeros(16,dtype=torch.long),links,c1,names*16)
    a.n_rna,a.n_ions = len(tok),2
    y = torch.randn(1,a.n_rna+2,3)*3.
    times = (140.,12.,11.99,1.2,18.)
    for size in [2,3]:
        old = guides_c.build_c(a,seq,q[:size],[],guides_c.COORD_STAGE)
        new = oof.build_oof(a,seq,q[:size])
        peaks = []
        for t in times:
            f = new(y,t)
            ref = old(y,t)
            assert torch.equal(f,ref) and new.logs[-1]["terms"] == old.logs[-1]["terms"]
            peaks.append(float((f-ref).abs().max()))
        print("layers",size,"Wave 1C max_diff",max(peaks))

    g = oof.build_oof(a,seq,q)
    assert g.plan_idx.shape == (4,4,10)
    assert g.potentials["hog"][0].shape == (32,2)
    assert oof.GAPS_BY_ION == tuple(permutations(range(3),2))
    for t in times:
        force = g(y,t)
        log = g.logs[-1]
        assert torch.isfinite(force).all()
        assert log["edges"]==16
        assert log["weights"]==dict(hog=1.,coord=1.,plan=.20 if t<12 else 0.,
                                     pore_minr=.15 if t<12 else 0.)
        if t<12:
            assert log["planes"]==4 and "pore_minr" in log["terms"]
        else:
            assert "plan" not in log["terms"] and "pore_minr" not in log["terms"]
    print("four layers, 32 directed distances, strict t<12 crossing both ways PASS")

    # Small square O6 radii keep the selected coordination forces nonzero.
    x = y.clone()
    o6 = torch.arange(16)*n + names.index("O6")
    square = torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]])
    for j,layer in enumerate(q):
        x[0,o6[layer]] = square + torch.tensor([0.,0.,j*3.5])
    largest_diff = 0.
    for gaps in permutations(range(3),2):
        x[0,-2:] = torch.tensor([[.2,0.,(j+.5)*3.5] for j in gaps])
        f = g(x,7.)
        log = g.logs[-1]
        assert log["gap_by_ion"]==list(gaps)
        assert log["gap_ion_pairs"]==sorted([[j,i] for i,j in enumerate(gaps)])
        assert log["omitted_gap"] not in gaps
        assert len(log["assignment_costs"])==6 and log["assignment_ties"]==1
        assert log["terms"]["coord"]["info"]["loss"] == min(log["assignment_costs"])
        assert (f[0,-2:].norm(dim=-1)>0).all()
        for group,(gap,ion) in enumerate(log["gap_ion_pairs"]):
            d = (x[0,o6[q[gap]+q[gap+1]]] - x[0,a.n_rna+ion]).norm(dim=-1)
            assert log["ion_o6_distances"][group] == d.tolist()
        rev = x.clone()
        rev[:,-2:] = x[:,-2:].flip(1)
        back = g(rev,7.)
        back[:,-2:] = back[:,-2:].flip(1)
        assert g.logs[-1]["gap_by_ion"]==list(reversed(gaps))
        torch.testing.assert_close(f,back,rtol=2e-6,atol=2e-6)
        largest_diff = max(largest_diff,float((f-back).abs().max()))
    print("all six optima and unique-minimum ion exchange max_diff",largest_diff)
    # All gaps have identical O6 octets. All six nonzero costs tie exactly.
    x[0,o6] = square.repeat(4,1)
    assert torch.isfinite(g(x,8.)).all()
    tied = g.logs[-1]
    assert tied["assignment_ties"]==6 and tied["gap_by_ion"]==[0,1]
    assert len(set(tied["assignment_costs"]))==1 and min(tied["assignment_costs"])>0.
    print("exact positive-cost ties",tied["assignment_ties"],"selected",tied["gap_ion_pairs"])
    json.dumps(g.logs,allow_nan=False)
    a.n_ions=1
    try:
        oof.build_oof(a,seq,q)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted one ion for four layers")
    core.check_fp32_deterministic()
    print("PASS synthetic FP32 CPU",torch.__version__)


if __name__=="__main__":
    main()
