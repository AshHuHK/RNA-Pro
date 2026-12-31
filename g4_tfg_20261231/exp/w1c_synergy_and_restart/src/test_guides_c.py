"""CPU FP32 tests using synthetic atom arrays only."""
import json
import os

import torch
import kernels
import guides_v2 as v2
import v3_tfg_core as core
from guides_c import build_c, COORD_STAGE


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    core.lock_fp32_deterministic()
    torch.manual_seed(35)
    seq = "GGGGGGGGGGGGAU"
    names = kernels.RING + ["C1'", "O3'", "P", "N2", "N6", "O4"]
    n = len(names)
    token = torch.arange(len(seq)).repeat_interleave(n)
    c1 = torch.arange(len(seq))*n + names.index("C1'")
    links = torch.tensor([[i*n+names.index("O3'"), (i+1)*n+names.index("P")]
                          for i in range(len(seq)-1)])
    def topo(ions):
        a = core.AtomTopology(token, torch.zeros(len(seq),dtype=torch.long), links, c1, names*len(seq))
        a.n_rna, a.n_ions = len(token), ions
        return a

    q = [(0,1,2,3), (4,5,6,7), (8,9,10,11)]
    stems = [(12,13)]
    x = torch.randn(1,len(token)+2,3)*3.
    for layer in q:
        for i,site in zip(layer,((1.,0.,0.),(0.,1.,0.),(-1.,0.,0.),(0.,-1.,0.))):
            x[0,i*n+names.index("O6")] = torch.tensor(site)
    for ions in (0,2):
        a = topo(ions)
        y = x[:,:a.n_rna+ions].contiguous()
        arms = [("HogOnly",v2.HOG),("TwoStage",v2.STAGED)]
        if ions:
            arms += [("ExplicitCoord",v2.COORD),("CoordHog",v2.BOTH)]
        for name,old in arms:
            g = build_c(a,seq,q,stems,name)
            ref = v2.build_v2(a,seq,q,stems,old)
            for t in (140.,12.,8.,1.2):
                f = g(y,t)
                assert torch.equal(f,ref(y,t))
                assert g.logs[-1]["terms"] == ref.logs[-1]["terms"]
                if ions and name=="HogOnly":
                    assert not f[:,a.n_rna:].any()
            print("V2 equality",name,"ions",ions,"max_abs_diff=0")

    a = topo(2)
    for layers in (q[:2],q):
        g = build_c(a,seq,layers,stems,COORD_STAGE)
        ref = v2.build_v2(a,seq,layers,stems,v2.BOTH)
        weights = {"hog":1., "coord":1.}
        for t in (140.,12.,11.99,7.9,24.,12.,7.9,1.2):
            f = g(x,t)
            base = ref(x,t)
            record = g.logs[-1]
            assert record["arm"] == COORD_STAGE
            assert record["weights"] == dict(weights, plan=.2 if t<12 else 0.,pore_minr=.15 if t<12 else 0.)
            assert "cww" not in record["terms"]
            assert record["ion_assignment"] == ref.logs[-1]["ion_assignment"]
            assert all(record["terms"][k] == ref.logs[-1]["terms"][k] for k in weights)
            assert torch.equal(f[:,a.n_rna:],base[:,a.n_rna:])
            assert torch.isfinite(f).all()
            if t>=12:
                assert record["terms"] == ref.logs[-1]["terms"] and torch.equal(f,base)
            else:
                assert all(record["terms"][k]["raw_rms"][0]>0 for k in ("plan","pore_minr"))
                assert not torch.equal(f,base)
        assert g.logs[3]["terms"]==g.logs[6]["terms"]
        json.dumps(g.logs,allow_nan=False)
        print("layers",len(layers),"strict t<12, two crossings, earlier equality, intact ion gradient PASS")

    # Distinct heights give the swapped seats distinct O6 positions as well.
    z = x.clone()
    z[:,4*n:8*n,2] += 3.4
    z[:,8*n:12*n,2] += 6.8
    z[:,a.n_rna:] = torch.tensor([[[0.,0.,1.7],[0.,0.,5.1]]])
    true = build_c(a,seq,q,stems,COORD_STAGE)
    rev = build_c(a,seq,[r[::-1] for r in q],stems,COORD_STAGE)
    swap = build_c(a,seq,[(4,1,2,3),(0,5,6,7),q[2]],stems,COORD_STAGE)
    for t in (24.,7.):
        f,r,s = (g(z,t) for g in (true,rev,swap))
        assert not torch.equal(f,r) and not torch.equal(f,s)
        records = [g.logs[-1]["terms"] for g in (true,rev,swap)]
        assert records[0]["coord"]==records[1]["coord"] and records[0]["coord"]!=records[2]["coord"]
        hog = [row["hog"]["info"]["loss"] for row in records]
        assert len(set(hog))==3
        print("synthetic t",t,"hog true/reversed/swapped",hog)
    core.check_fp32_deterministic()
    print("PASS CPU synthetic FP32",torch.__version__)


if __name__=="__main__":
    main()
