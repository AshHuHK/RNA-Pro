"""One real 25-token dry forward/backward. CPU only, never call AdamW.step()."""
from contract import *
def run():
    import time
    import cpu_worker as w
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    tape=plan()
    sl=tape['training'][18]
    check(sl['domain']=='RNA' and sl['crop512']==25,'fixed CPU case')
    w.boot(512)
    raw=w.fetch_slot(sl)
    import engine as e
    import torch
    torch.set_num_threads(3)
    dev=torch.device('cpu')
    model,head,cfg,base=e.build(dev)
    print('frozen',base,flush=True)
    inputs,gt,audit,_=e.unpack(raw,sl,dev)
    state,rl=e.trunk(model,inputs,sl['uid'])
    print('C10',len(rl),flush=True)
    t=time.monotonic()
    x,meta=e.rollout(model.host,state,sl['uid'])
    print('S4/20',time.monotonic()-t,meta,flush=True)
    objectives=e.Losses(cfg,dev)
    log=objectives.backward(head,state,gt,x,sl['weight'],sl['uid'])
    grads={k:p.grad for k,p in head.named_parameters() if p.grad is not None}
    absent=[k for k,p in head.named_parameters() if p.grad is None]
    check(set(absent)=={'lower_bins','upper_bins'} and sum(q.numel()for q in grads.values())==12901888,'gradient scope')
    opt=torch.optim.AdamW(head.parameters(),lr=lr(1),betas=(.9,.999),eps=1e-8,weight_decay=1.e-4)
    check(sum(q.numel()for q in opt.param_groups[0]['params'])==12901966,'optimizer scope')
    check(all(torch.isfinite(v).all() for v in grads.values()),'nonfinite gradient')
    check(all(p.grad is None for p in model.parameters()),'generator gradients')
    check(e.frozen_digest(model)==base['frozen_model'] and e.statehash(head.state_dict())==base['native_head'],'drift')
    check(not torch.cuda.is_initialized(),'GPU initialization')
    z=dict(scope='actual CPU frozen C10 S4 20 and sidecar backward, no optimizer step',model=base,slot=audit,rollout=meta,
           optimizer_registered_elements=12901966,optimizer_registered_tensors=len(opt.param_groups[0]['params']),
           optimizer_steps=0,no_gradient_elements=78,objective=log,gradient_tensors=len(grads),gradient_elements=sum(v.numel()for v in grads.values()),
           no_gradient=absent,grad_norm=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)),
           generator_unchanged=True,head_unchanged=True,torch=str(torch.__version__))
    print('CPU OK',z['no_gradient'],z['grad_norm'])
    emit(Z/'cpu_model.json',z)
if __name__=='__main__':run()
