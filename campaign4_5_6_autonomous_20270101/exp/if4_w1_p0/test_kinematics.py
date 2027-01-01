"""Synthetic, CPU FP32 checks only. No pose input or reference structures."""
import os
import math
import torch
from rdkit import Chem
from kinematics import Kinematics

F = torch.float32
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert torch.get_default_dtype() == F and not torch.cuda.is_initialized()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cuda.enable_cudnn_sdp(False)


def f(x):
    return torch.tensor(x, dtype=F)


def graph(smiles):
    return Chem.MolFromSmiles(smiles)


def close(x, y, name):
    assert x.dtype == y.dtype == F and x.shape == y.shape
    diff = (x - y).abs()
    scale = torch.maximum(x.abs(), y.abs())
    ok = (diff <= 1.e-5) | (diff <= 1.e-3 * scale)
    print(name, 'max_abs', float(diff.detach().max()), 'failed', int((~ok).sum()), '/', x.numel())
    assert ok.all(), (name, diff[~ok], x[~ok], y[~ok])


def fd(fn, q, h):
    eye = torch.eye(len(q), dtype=F)
    return torch.stack([
        (8 * (fn(q + h*v) - fn(q - h*v)) - (fn(q + 2*h*v) - fn(q - 2*h*v))) / (12*h)
        for v in eye
    ], dim=-1)


def test_motion():
    x0 = f([[-3., -1., 0.], [-2., .25, 0.], [-.5, 0., .5], [.5, 1., 0.], [2., .5, -.25], [3., 1.5, .5]])
    k = Kinematics(graph('CCCCCC'), x0)
    k2 = Kinematics(graph('CCCCCC'), x0)
    assert k.nrot == 3 and k.axes == k2.axes and torch.equal(k.moving, k2.moving)
    x = torch.stack((x0, x0 + f([.3, .8, -.7])))
    q = torch.zeros((2, 6 + k.nrot), dtype=F)
    assert torch.equal(k.apply(x, q), x)
    jac = k.jac(x)
    assert jac.shape == (2, 6, 3, 9) and jac.dtype == F
    auto = torch.autograd.functional.jacobian(lambda w:k.apply(x, w), q)
    close(jac, torch.stack([auto[i, :, :, i] for i in range(2)]), 'Jacobian analytic/autograd')
    assert not auto[0, :, :, 1].count_nonzero() and not auto[1, :, :, 0].count_nonzero()
    def move(w):
        return k.apply(x[:1], w[None])[0]
    close(jac[0], fd(move, q[0], 1./32), 'Jacobian analytic/5-point central FP32')
    v = f([.25, -.2, .125, -.21, .2, .31, .43, -.37, .52])
    force = torch.sin(torch.arange(x0.numel(), dtype=F)).reshape_as(x0)
    def linear(w):
        return (force * move(w)).sum()
    def local(w):
        return k.internal(move(w)[None])[0]
    for name, fn in [('projected force', linear), ('internal', local)]:
        ag = torch.autograd.functional.jacobian(fn, v)
        close(ag, fd(fn, v, 1./32), name + ' derivative FP32')
    y = k.apply(x, torch.stack((v, -v)))
    assert torch.equal(y, k.apply(x, torch.stack((v, -v))))
    assert torch.equal(y[0], move(v))
    assert torch.equal(y[1], k.apply(x[1:], -v[None])[0])
    parts = k.components(y)
    assert all(val.shape == (2,) and val.dtype == F for val in parts.values())
    close(parts['torsion'], (.25 * (1-torch.cos(v[6:])).sum()).expand(2), 'independent torsion sum')
    assert (parts['bond'] < 1.e-7).all() and (parts['angle'] < 1.e-7).all()
    q[:, 3:6] = f([0., 0., math.pi / 2])
    q[:, :3] = f([1., 2., 3.])
    a, b, c = (x - x.mean(1, keepdim=True)).unbind(-1)
    expected = torch.stack((-b, a, c), -1) + x.mean(1, keepdim=True) + q[:, None, :3]
    close(k.apply(x, q), expected, 'centroid rigid quarter turn')
    p = q.clone()
    p[:, 6] = 2 * math.pi
    close(k.apply(x, p), expected, 'full torsion period')
    assert torch.isfinite(k.jac(y)).all()
    print('axes', k.axes, 'moving counts', k.moving.sum(1).tolist())


def test_safety():
    x = f([[0., 0., 0.], [.8, .3, 0.], [1.3, 0., .2], [2., 0., 0.]])
    k = Kinematics(graph('CCCC'), x)
    assert k.remote.tolist() == [[0, 3]]
    z = x.repeat(3, 1, 1)
    z[1, 3, 0] = 1.9999
    z[2, 3] = 0.
    assert k.hard(z).tolist() == [False, True, True]
    assert torch.all(k.components(z)['nonbond'].diff() > 0)
    z.requires_grad_()
    assert torch.isfinite(torch.autograd.grad(k.internal(z).sum(), z)[0]).all()
    two = Kinematics(graph('CC.CC'), x)
    assert two.nrot == 0 and two.remote.shape == (4, 2) and two.hard(x[None]).item()
    assert two.jac(x[None]).shape == (1, 4, 3, 6)
    single = Kinematics(graph('C'), x[:1])
    assert single.internal(x[None, :1]).item() == 0 and not single.hard(x[None, :1]).item()
    for smi in ('C1CCCCC1', 'CC(=O)NC', 'C/C=C/C', 'CC#CC', 'c1ccccc1'):
        m = graph(smi)
        t = torch.arange(m.GetNumAtoms(), dtype=F)
        line = torch.stack((t, t*0, t*0), 1)
        g = Kinematics(m, line)
        assert g.nrot == 0
        q = torch.zeros((1, 6), dtype=F, requires_grad=True)
        e = g.internal(g.apply(line[None], q))
        assert torch.isfinite(e).all() and torch.isfinite(torch.autograd.grad(e.sum(), q)[0]).all()
    xflat = f([[-1., 1., 0.], [0., 0., 0.], [1., 0., 0.], [2., -1., 0.]])
    unsat = Kinematics(graph('C/C=C/C'), xflat)
    bent = xflat.clone()
    bent[-1, 2] += .7
    assert unsat.components(bent[None])['planar'].item() > 0
    xch = f([[1., 1., 1.], [0., 0., 0.], [-1., -1., 1.], [1., -1., -1.], [-1., 1., -1.]])
    ch = Kinematics(graph('F[C@](Cl)(Br)I'), xch)
    pair = torch.stack((xch, -xch))
    a, b = ch.components(pair)['stereo']
    assert a == 0 and b > 0
    print('strict hard boundary, zero distance, disconnected graph, degenerate planes, stereo passed')


def test_covariance():
    m = graph('CC(C)CCC')
    x = f([[-2., 1., .5], [-1., 0., 0.], [-1., -.5, -1.5], [0., .6, 1.], [1.3, 0., .5], [2., 1., .1]])
    k = Kinematics(m, x)
    assert k.nrot == 2
    y = x.clone()
    y[0, 2] += .07
    y[-1, 0] -= .125
    def value(g, xyz):
        p = xyz.detach().clone().requires_grad_()
        e = g.internal(p[None])
        return e.detach(), torch.autograd.grad(e, p)[0]
    e, grad = value(k, y)
    order = [3, 2, 0, 5, 4, 1]
    kr = Kinematics(Chem.RenumberAtoms(m, order), x[order])
    er, gr = value(kr, y[order])
    close(er, e, 'renumbered energy')
    close(gr, grad[order], 'renumbered gradient')
    R = f([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    shift = f([.5, 0., 1.])
    et, gt = value(k, y @ R + shift)
    close(et, e, 'rigid invariance')
    close(gt, grad @ R, 'rigid gradient covariance')
    bad = x.clone()
    bad[0, 0] = torch.nan
    for argument in (bad, x[:-1], x.to(torch.int32)):
        try:
            k.internal(argument[None])
        except ValueError:
            pass
        else:
            raise AssertionError('invalid coordinates accepted')


if __name__ == '__main__':
    test_motion()
    test_safety()
    test_covariance()
    assert not torch.cuda.is_initialized()
    print('All synthetic CPU FP32 checks passed.')
