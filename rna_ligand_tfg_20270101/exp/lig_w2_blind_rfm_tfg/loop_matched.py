"""Full precision B=1 replay with a single sigma-normalized gain."""
import torch, math
from trajectory_host import identical
import v3_tfg_core as core
from protenix.model.utils import rot_vec_mul

def envelope(t):
    if not 1.2<=t<=140:return .5
    if t>60:return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.

@torch.no_grad()
def replay(kw, tape, *, restart=None, force=None, zero_vjp=False, trace=None, after=None, eff_amp=.12):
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
    phases=[(0,200,False)] if restart is None else [(0,143,False),(126,143,True),(143,200,False)]
    order=[(i,second) for a,b,second in phases for i in range(a,b)]
    if restart is not None:
        assert identical(sched,restart['schedule'])
        assert tape['eps0'].shape==restart['eps_restart'].shape
    for i,second in order:
        current=restart if second else tape
        prev,nxt=sched[i:i+2]
        if second and i==126:
            # Step 142 was completed, hence x is on sigma[143]. Restore
            # sigma[126] before native churn. Never add churn twice.
            x=x+(prev**2-sched[143]**2).sqrt()*restart['eps_restart']
        r = current['rotation'][i][:,None].expand(-1,x.shape[1],-1,-1)
        x = rot_vec_mul(r=r,t=x-x.mean(-2,keepdim=True)) + current['translation'][i]
        th = prev * (1.8 if levels[i+1] > 1.0 else 1.)
        x = x + 1.003 * (th**2 - prev**2).sqrt() * current['eps'][i]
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
            dx = core.cap_atom_norm(g * ((rate*t)/rms.clamp_min(1.e-18))[:,None,None],2.8*t)
            grads.append(torch.stack([f.abs().max(),g.abs().max(),dx.abs().max(),y.abs().max()]))
            steps.append(dict(i=i,pass2=second,t=t,env=envelope(t),eff_amp=eff_amp,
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
        assert count==len(order) and torch.count_nonzero(maxima[:3])==0
    core.check_fp32_deterministic()
    return x,dict(steps=steps,vjps=count,updates=len(order), tail_slots=tail, max_force_grad_dx=maxima[:3].tolist())


@torch.no_grad()
def build_restart(tape,seed):
    s=tape['schedule']
    b,n,_=tape['eps0'].shape
    t=s[:-1]*torch.where(s[1:]>1.,1.8,1.)
    assert int(torch.nonzero(t<8.)[0])==142 and int((t-24.).abs().argmin())==126
    assert int(((1.2<=t)&(t<=140)).sum())==66
    r={k:v.to(s.device) for k,v in core.build_diffusion_tape(s,n,b,seed+200000).items()}
    gen=torch.Generator(device=s.device).manual_seed(seed+300000)
    r['eps_restart']=torch.randn((b,n,3),dtype=torch.float32,generator=gen,device=s.device)
    assert not identical(r['eps'][126:143],tape['eps'][126:143])
    return r
