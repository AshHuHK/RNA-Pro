"""Double precision dense oracle for V4-S1. Does not call production loss helpers."""
from dataclasses import dataclass
from unittest.mock import patch
import torch
from audit_common import need, reject


@dataclass
class View:
    x: torch.Tensor
    y: torch.Tensor
    sigma: torch.Tensor
    valid: torch.Tensor
    r: torch.Tensor
    p: torch.Tensor
    dna: torch.Tensor
    lig: torch.Tensor


def sample(n, kind):
    g = torch.Generator().manual_seed(7413 + n)
    y = torch.randn(n, 3, generator=g) * 6.
    ids = torch.arange(n)
    v = ids % 11 != 10
    r, p = (ids % 5 < 2), ((ids % 5 == 2) | (ids % 5 == 3))
    if kind in ("RNA", "P"):
        r, p = ids < (n if kind == "RNA" else 0), ids >= (n if kind == "RNA" else 0)
    elif kind == "gap":
        y[p] += 150.
    elif kind == "edge":
        y = torch.zeros_like(y)
        # Across 8 and 15, RR across 30 and PP across 15, all axis-aligned.
        y[:, 0] = torch.tensor([0., 8., 7.999, 8.001, 15., 14.999, 15.001,
                                 30., 29.999, 30.001, 7., 23., 22.999, 23.001])
        r = (ids == 0) | ((ids >= 7) & (ids <= 9))
        p = ~r
    elif kind == "shift":
        r, p = ids < 56, ids >= 56
        v[:] = True
        y[p, 0] += 5
    elif kind == "none":
        y[:, 0] = 100. * ids
    dna = ~(r | p) & (ids % 2 == 0)
    lig = ~(r | p | dna)
    sig = torch.tensor([2., 16., 80.])
    x = y[None] + torch.randn(3, n, 3, generator=g) * .56
    if kind == "shift":
        sig = torch.full((8,), .5)
        x = y[:, [1, 2, 0]][None].repeat(8, 1, 1) + torch.tensor([202., 199., 203.])
        x[4:, p, 0] += 1.5
    return View(x.requires_grad_(), y, sig, v, r, p, dna, lig)


def masks(z):
    d = torch.linalg.vector_norm(z.y.double()[:, None] - z.y.double()[None, :], dim=-1)
    ok = z.valid[:, None] & z.valid[None, :]
    ok.fill_diagonal_(False)
    cross = z.r[:, None] & z.p[None, :]
    iface = (ok & (cross | cross.T) & (d < 8)).any(1)
    rr = z.r[:, None] & z.r[None, :]
    pp = z.p[:, None] & z.p[None, :]
    native = ok & (d < torch.where(z.r | z.dna, 30., 15.)[:, None])
    balanced = (ok & rr & (d < 30), ok & pp & (d < 15), ok & (cross | cross.T) & (d < 15))
    return d, iface, native, balanced


def weights(z, arm, iface):
    n = z.valid.sum().item()
    need(n > 0, "zero valid atoms")
    if arm == "NATIVE":
        w = (1. + 5*z.r.double() + 5*z.dna.double() + 10*z.lig.double()) * z.valid
        return w, w / (n + 1.e-6)
    need(arm == "BALANCED", "unknown arm")
    u = torch.zeros_like(z.valid, dtype=torch.float64)
    for subset, shrink in ((z.r, 0), (z.p, 0), (iface, 32)):
        m = subset & z.valid
        if m.any():
            u[m] += 1. / (int(m.sum()) + shrink)
    need(u.sum() > 0., "zero balanced mass")
    b = u / u.sum()
    return n*b, b


def same_measure(fit, score):
    need(fit.shape == score.shape, "weight shape")
    for m in (fit, score):
        need(torch.isfinite(m).all() and (m >= 0).all() and m.sum() > 0, "weight validity")
    need(torch.equal(fit > 0, score > 0) and
         torch.allclose(fit.double()/fit.double().sum(), score.double()/score.double().sum(),
                        atol=1.e-10, rtol=2.e-6), "different alignment and scoring weights")


def dense(z, arm, block=None):
    d, iface, native, balanced = masks(z)
    fit, score = weights(z, arm, iface)
    same_measure(fit, score)
    x, y = z.x.double(), z.y.double()
    w = fit / fit.sum()
    x0 = x - torch.einsum("snc,n->sc", x, w)[:, None]
    y0 = y - w @ y
    with torch.no_grad():
        cov = (y0.T * w) @ x0
        u, _, vh = torch.linalg.svd(cov)
        u[:, :, 2] *= torch.sign(torch.linalg.det(u @ vh))[:, None]
        rot = u @ vh
        need((torch.linalg.det(rot) > .99999).all(), "rotation orientation")
        target = y0 @ rot
    residual = (x0 - target).square().sum(-1)
    mse = ((residual @ score) * (1 / z.sigma.double().square() + 1 / 256) / 3).mean()
    # At |d_pred-d_true|=0 the sign is precision-dependent. Only for the
    # rigid translation fixture, use the FP32 distance kernel as a second
    # derivative oracle and keep the FP64 reference for the forward value.
    if block == "fp32_sign":
        x = z.x
        d = torch.linalg.vector_norm(z.y[:,None] - z.y[None,:],dim=-1)
    err = (torch.linalg.vector_norm(x[:, :, None] - x[:, None, :], dim=-1) - d).abs()
    q = sum((t-err).sigmoid() for t in (.5, 1., 2., 4.)) / 4
    if arm == "NATIVE":
        need(native.any(), "no directed edge")
        sim = (q[:, native].sum(1) / (int(native.sum()) + 1.e-6)).mean()
    else:
        domains = []
        for region in balanced:
            counts = region.sum(1)
            use = counts > 0
            if use.any():
                means = (q * region).sum(2)[:, use] / counts[use]
                domains.append(means.mean())
        need(domains, "no valid domain")
        sim = torch.stack(domains).mean()
    return mse, 1.-sim, iface


def evaluate(subject):
    """subject(view, arm, block) returns unweighted MSE, smooth loss, interface endpoints."""
    tests = {}
    for n, kind, block in ((14, "edge", 5), (37, "mixed", 11), (45, "gap", 9),
                           (23, "RNA", 7), (31, "P", 6), (259, "mixed", 256), (210, "shift", 64)):
        z = sample(n, kind)
        for arm in ("NATIVE", "BALANCED"):
            ref = dense(z, arm)
            actual = subject(z, arm, block)
            need(torch.equal(actual[2].bool(), ref[2]), "wrong strict 8 A interface")
            metrics = {}
            for name, f, expect in zip(("mse", "sl"), actual, ref):
                need(f.ndim == 0 and torch.isfinite(f) and f.requires_grad, "scalar autograd " + name)
                g = torch.autograd.grad(f, z.x, retain_graph=True)[0]
                g0 = torch.autograd.grad(expect, z.x, retain_graph=True)[0]
                if kind == "shift" and name == "sl":
                    fp = dense(z, arm, "fp32_sign")[1]
                    g32 = torch.autograd.grad(fp, z.x)[0]
                    metrics["max_fp64_sign_difference"] = (g0-g32).abs().max().item()
                    g0 = g32
                loss_err = abs(f.item() - expect.item())
                grad_err = (g - g0).abs().max().item()
                need(torch.allclose(f.double(), expect, atol=2.e-6, rtol=1.e-5) and
                     torch.allclose(g, g0, atol=2.e-6, rtol=2.e-4),
                     f"{n} {kind} {arm} {name} value={loss_err:g} grad={grad_err:g}")
                need(torch.count_nonzero(g[:, ~z.valid]) == 0, "masked gradient")
                metrics[name] = [loss_err, grad_err]
                if kind == "shift" and name == "mse":
                    grad4 = 4*g
                    force = max(grad4.sum(1).norm(dim=-1).max().item(), grad4.sum((0, 1)).norm().item())
                    need(force < 1.e-6, f"{arm} nonzero translation {force:g}")
                    metrics["force"] = force
                if n == 37:
                    direction = g0 / g0.norm()
                    vals = []
                    for sign in (1., -1.):
                        dz = View(**{**vars(z), "x": z.x.detach() + direction * (.005*sign)})
                        vals.append(subject(dz, arm, block)[int(name == "sl")].item())
                    fd = (vals[0] - vals[1]) / .01
                    dot = (g * direction).sum().item()
                    need(abs(fd-dot) < 5.e-5 + 5.e-3*abs(dot), f"finite difference {arm}/{name}: {fd} {dot}")
                    metrics[name+"_fd"] = [dot, fd]
            tests[arm + "_" + kind + str(n)] = metrics
    neg = sample(37, "mixed")
    iface = masks(neg)[1]
    reject(lambda: same_measure(weights(neg, "NATIVE", iface)[0],
                                weights(neg, "BALANCED", iface)[1]), "weight mismatch")
    neg.valid[:] = False
    for arm in ("NATIVE", "BALANCED"):
        reject(lambda: subject(neg, arm, 5), "zero valid mass " + arm)
    reject(lambda: subject(sample(9, "none"), "BALANCED", 4), "empty SL")
    with patch.object(torch.linalg, "svd", side_effect=RuntimeError("SVD fault")):
        reject(lambda: subject(sample(20, "mixed"), "BALANCED", 9), "SVD fallback")
    return tests

def run_candidate():
    import loss_stream as loss

    def call(z, arm, block):
        fit, score = loss.weights(arm,z.y,z.valid,z.r,z.p,z.dna,z.lig)
        same_measure(fit,score)
        iface = loss.interface_mask(z.y,z.valid & z.r,z.valid & z.p,chunk=block)
        a,b = weights(z,arm,masks(z)[1])
        need(torch.allclose(fit.double(),a,atol=1e-8,rtol=3e-6) and
             torch.allclose(score.double(),b/3,atol=1e-9,rtol=3e-6), "wrong fit or score")
        mse = loss.aligned_mse(z.x,z.y,z.sigma,fit,score)
        sl = loss.smooth_lddt(arm,z.x,z.y,z.valid,z.r,z.p,z.dna,chunk=block)
        return mse, sl, iface

    result = evaluate(call)
    t = sample(41, "mixed")
    u = (t.y,t.valid,t.r,t.p,t.dna,t.lig)
    w,_ = loss.weights("NATIVE",*u)
    _,b = loss.weights("BALANCED",*u)
    reject(lambda:loss.aligned_mse(t.x,t.y,t.sigma,w,b), "actual mismatched support")
    reject(lambda:loss.aligned_mse(t.x,t.y,t.sigma,w,w.square()), "same support but different mass")
    reject(lambda:loss.aligned_mse(t.x,t.y,t.sigma*0,w,w), "sigma zero")
    def nonfinite(*args,**kwargs):
        return (torch.full((3,3), torch.nan),torch.ones(3),torch.eye(3))
    with patch.object(torch.linalg,"svd",side_effect=nonfinite):
        reject(lambda:loss.aligned_mse(t.x,t.y,t.sigma,w,w), "nonfinite SVD")
    for arm in ("NATIVE","BALANCED"):
        for z in (t,sample(33,"P")):
            ce = torch.tensor(2.3,requires_grad=True)
            f = dict(is_rna=z.r,is_protein=z.p,is_dna=z.dna,is_ligand=z.lig)
            total,(m,l,d) = loss.losses(arm,z.x,z.y,z.sigma,z.valid,f,ce,not bool(z.r.any()))
            expected = dense(z,arm)
            need(abs(total.item()-4*(expected[0]+expected[1]).item()-.03*ce.item())<1.e-5,
                 "total objective")
            need(abs(torch.autograd.grad(total,ce)[0].item()-.03)<1.e-8, "cut CE path")
    return result
