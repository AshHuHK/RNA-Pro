"""Full precision B=1 replay with a single sigma-normalized gain."""
import torch, math
from host05 import identical
import v3_tfg_core as core
from protenix.model.utils import rot_vec_mul

def envelope(t):
    if not 1.2<=t<=140:return .5
    if t>60:return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.

@torch.no_grad()
def replay(kw, tape, *, force=None, zero_vjp=False, trace=None, after=None, eff_amp=.12):
    core.check_fp32_deterministic()
    assert not (force is not None and zero_vjp)
    sched = tape['schedule']
    assert identical(sched,kw['noise_schedule'])
    batch = kw['N_sample']
    x = tape['eps0'] * sched[0]
    args = {k:v for k,v in kw.items() if k not in ['denoise_net','N_sample','noise_schedule']}
    net = kw['denoise_net']
    levels = sched.tolist()
    count, tail = 0, 0
    grads = []
    steps = []
    for i,(prev,nxt) in enumerate(zip(sched[:-1],sched[1:])):
        r = tape['rotation'][i][:,None].expand(-1,x.shape[1],-1,-1)
        x = rot_vec_mul(r=r,t=x-x.mean(-2,keepdim=True)) + tape['translation'][i]
        th = prev * (1.8 if levels[i+1] > 1.0 else 1.)
        x = x + 1.003 * (th**2 - prev**2).sqrt() * tape['eps'][i]
        level = th.expand(batch)
        t = float(th)
        if trace is not None: trace.append(x.clone())
        def predict(z):
            y = net(x_noisy=z,t_hat_noise_level=level,chunk_size=None,**args)
            assert y.dtype == z.dtype == torch.float32 and y.shape==z.shape
            return y
        if zero_vjp or (force is not None and 1.2<=t<=140):
            with torch.enable_grad():
                z = x.detach().clone().requires_grad_(True)
                y = predict(z)
                with torch.no_grad():
                    f = torch.zeros_like(y) if zero_vjp else force(y.detach(),t)
                g, = torch.autograd.grad(y,z,grad_outputs=f.detach())
            rms = core.batch_rms(g)
            rate = eff_amp * envelope(t)
            dx = core.cap_atom_norm(g * ((rate*t)/rms.clamp_min(.01))[:,None,None],2.8*t)
            grads.append(torch.stack([f.abs().max(),g.abs().max(),dx.abs().max(),y.abs().max()]))
            steps.append(dict(i=i,t=t,env=envelope(t),eff_amp=eff_amp,
                              requested_rms=rate*t,vjp_rms=float(rms.item()),
                              actual_rms=float(core.batch_rms(dx).item())))
            x = x + dx
            count += 1
        x = core.stock_step(x,predict(x),th,nxt)
        if t<1.2:
            tail += 1
            if after is not None: x = after(x,i)
    maxima = torch.stack(grads).amax(0) if grads else torch.zeros(4)
    assert torch.isfinite(maxima).all() and torch.isfinite(x).all()
    if zero_vjp:
        assert count==200 and torch.count_nonzero(maxima[:3])==0
    core.check_fp32_deterministic()
    return x,dict(steps=steps,vjps=count, tail_slots=tail, max_force_grad_dx=maxima[:3].tolist())

