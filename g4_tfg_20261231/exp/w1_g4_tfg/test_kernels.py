"""CPU FP32 synthetic tests. No reference structures or observed topology."""
import json
import os

import torch
import v3_tfg_core as core
import kernels as k


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    core.lock_fp32_deterministic()
    torch.manual_seed(0)
    seq = 'GGGGGGGGAUCG'
    rings = [[0,1,2,3], [4,5,6,7]]
    stems = [[9,8],[10,11],[0,10],[10,8]]
    names = k.RING + ["C1'", "O3'", "P", "N2", "N6", "N4", "O4", "O2"]
    n = len(names)
    token = torch.arange(len(seq)).repeat_interleave(n)
    c1 = torch.arange(len(seq)) * n + names.index("C1'")
    links = torch.tensor([[i*n+names.index("O3'"),(i+1)*n+names.index("P")] for i in range(len(seq)-1)])
    topo = core.AtomTopology(token, torch.zeros(len(seq), dtype=torch.long),
                             links, c1, names*len(seq))
    def guide(arm="Arm2_G4Dir", q=rings, **kw):
        return k.build_guide(topo, seq, q, stems, arm, **kw)

    def atom(i, name):
        return n*i + names.index(name)

    x = torch.randn(2,len(token),3)*4.
    for arm in sorted(k.PAIRWISE | k.DIRECTED | {'Arm_cWW_Only','Arm_AntiTrap'}):
        g = guide(arm)
        with torch.no_grad():
            f = g(x, 15.)
        assert torch.isfinite(f).all() and f.dtype == torch.float32 and f.shape == x.shape
        assert g.budget_vec.shape == (2,) and g.logs[-1]['stems'] == 2
        assert len(g.logs[-1]['dropped_stems']) == 2
        assert torch.equal(f, g(x, 15.))
        json.dumps(g.logs, allow_nan=False)
        print(arm, 'B=2 finite replay max_abs_force', float(f.abs().max()))
    assert guide('Arm1').meta['edges'] == 8 and guide('Arm1_legacy').meta['edges'] == 0
    noisy = x[:1].clone()
    g = guide(virtual_k=True)
    noisy.requires_grad_(True)
    terms, stats = g.energies(noisy)
    assert stats['plane_masked']==0 and stats['base_masked']==0
    for name, c in terms.items():
        grad, = torch.autograd.grad(c, noisy, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().max() > 0, name
        assert grad.sum(1).abs().max() < 5e-5, name
    print('nondegenerate finite nonzero gradients', list(terms))
    rot = torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    moved = g.energies(noisy @ rot + 2.)[0]
    for name, c in terms.items():
        torch.testing.assert_close(c,moved[name],atol=5e-5,rtol=1e-5)
    print('proper rotation + translation invariant')

    # Two synthetic squares, exact directed windows by construction.
    y = torch.full_like(x[:1], 50.)
    card = torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]])
    for level, ring in enumerate(rings):
        z = torch.tensor([0.,0.,float(level)*3.4])
        for i, u in zip(ring,card):
            t = torch.tensor([-u[1],u[0],0.])
            y[:,i*n:(i+1)*n] = 4*u + z
            for name, p in [('N9',5*u),('C8',5*u+t),('C4',4*u),('O6',2*u),
                            ('N7',3*u),('N1',2*t+3*u),('N2',3*t+3*u),("C1'",7*u)]:
                y[:,atom(i,name)] = p+z
    e,s = g.energies(y)
    assert all(e[key].abs()<1e-6 for key in ['hog','stack','plan','pore','virtual_k'])
    assert s['plane_masked']==0 and s['orientation_masked']==0
    rev = [r[::-1] for r in rings]
    jrev = guide("Jrev", rev).energies(y)[0]['hog']
    jswap = guide("Jswap", [[4,1,2,3],[0,5,6,7]]).energies(y)[0]['hog']
    assert jrev > 0 and jswap > 0
    assert guide("Arm1",rev).energies(y)[0]['pair'] == guide("Arm1").energies(y)[0]['pair']
    print('hog costs directed/reversed/swapped',float(e['hog']),float(jrev),float(jswap))
    for h in [1.,2.7,3.4,4.1,5.]:
        high = y.clone()
        high[:,4*n:8*n,2]=h
        stack = g.energies(high)[0]['stack']
        expected = .5*(h-min(max(h,2.7),4.1))**2
        assert abs(float(stack) - expected) < 1.e-6
        assert guide(no_stack_dist=True).energies(high)[0]['stack'] < 1.e-6
        print('height',h,'stack cost',float(stack),'disabled=0')
    collapsed = y.clone()
    collapsed[:,[atom(i,'O6') for i in range(8)],:2]=0
    collapsed.requires_grad_(True)
    pore = g.energies(collapsed)[0]['pore']
    gp, = torch.autograd.grad(pore, collapsed)
    assert pore > 0 and torch.isfinite(gp).all() and gp.abs().max()>0
    print('O6 collapse cost',float(pore.detach()),'max_abs_grad',float(gp.abs().max()))
    f = g(torch.zeros_like(x),20.)
    assert torch.isfinite(f).all() and g.logs[-1]['plane_masked']==4
    assert g.logs[-1]['orientation_masked']==2 and g.logs[-1]['base_masked']==16
    print('all points collapsed, plane_mask_rate',g.logs[-1]['plane_mask_rate'])
    g = guide(q=rings[:1],virtual_k=True)
    assert 'stack' not in g.energies(y)[0] and torch.isfinite(g(y,5.)).all()
    try:
        guide(q=[[0,1,2,3],[0,4,5,6]])
    except ValueError:
        pass
    else:
        raise AssertionError('overlapping rings accepted')
    try:
        g(torch.full_like(y,float('nan')),10.)
    except FloatingPointError:
        pass
    else:
        raise AssertionError('NaN accepted')
    print('PASS CPU synthetic only',torch.__version__)


if __name__ == '__main__':
    main()
