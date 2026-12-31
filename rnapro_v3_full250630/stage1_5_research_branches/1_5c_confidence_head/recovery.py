"""C1 atomic head sidecar and strict optimizer restart at complete global step boundaries."""
from contract import *
import subprocess

def runtime_sources():
    return {n:sha(Z/n) for n in ('cpu_worker.py','make_worker.py','contract.py','engine.py','train_stage15c_confidence_c1.py','recovery.py','bridge.py') if (Z/n).is_file()}

def config():
    return dict(lr_peak=2e-5,weight_decay=1e-4,warmup=20,cosine_floor=.10,indclip=1.,
                adam_betas=[.9,.999],eps=1e-8,ema_decay=.985,cycles=10,draws=4,steps=20,
                loss='PAE + PDE + pLDDT + .10*resolved',stop_gradient=True,rank_term=False,
                rollout_seed='sha256(C1|20261230|t|rank|micro|pdb|suffix)[:8]')

def seal(out):
    files=sorted(p for p in out.iterdir()if p.is_file() and p.name!='SHA256SUMS')
    check(files and not any(p.is_symlink() for p in files),'seal scope')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
    subprocess.run(['sha256sum','--strict','--quiet','-c','SHA256SUMS'],cwd=out,check=True)

def validate(e,test,base,tape_hash,t):
    import torch
    check(test['version']=='C1-sidecar-v2' and test['step']==t and test['next_step']==t+1,'checkpoint cursor')
    check(test['generator']==base and test['tape_sha256']==tape_hash and test['config']==config(),'checkpoint identity')
    check(test['sources']==runtime_sources() and test['torch_version']==str(torch.__version__),'checkpoint implementation')
    check(test['head_sha']==e.statehash(test['ema']) and test['live_sha']==e.statehash(test['live']) and
          test['opt_sha']==e.statehash(test['optimizer']),'checkpoint content')
    check(len(test['reports'])==t and [r['step']for r in test['reports']]==list(range(1,t+1)),'report history')
    check(test['reports'][-1]['ema_sha']==test['head_sha'] and test['reports'][-1]['live_sha']==test['live_sha'],'head history')
    check(len(test['optimizer']['param_groups'])==1,'AdamW group')
    g=test['optimizer']['param_groups'][0]
    check(g['lr']==lr(t) and g['betas']==(.9,.999) and g['eps']==1.e-8 and g['weight_decay']==1.e-4,'optimizer parameters')
    check(all(int(v['step'])==t for v in test['optimizer']['state'].values()),'optimizer cursor')

def snapshot(e,head,params,opt,ema,base,t,tape_hash,out,reports,role):
    import torch
    check(t==len(reports) and list(params)==list(head.state_dict()),'checkpoint registry')
    artifact=dict(version='C1-sidecar-v2',step=t,next_step=t+1,generator=base,tape_sha256=tape_hash,
             live=head.state_dict(),ema=ema,optimizer=opt.state_dict(),head_sha=e.statehash(ema),
             live_sha=e.statehash(head.state_dict()),opt_sha=e.statehash(opt.state_dict()),reports=reports,
             config=config(),torch_version=str(torch.__version__),sources=runtime_sources(),role=role)
    f=out/f'head_{t:04d}.pt'
    with (out/'.partial').open('xb')as h:
        torch.save(artifact,h);h.flush();os.fsync(h.fileno())
    test=torch.load(out/'.partial',map_location='cpu',weights_only=True)
    validate(e,test,base,tape_hash,t)
    check(signature(test['reports'])==signature(reports),'report replay')
    (out/'.partial').replace(f)
    receipt=dict(file=f.name,sha256=sha(f),head_sha=artifact['head_sha'],live_sha=artifact['live_sha'],
                 optimizer_sha=artifact['opt_sha'],step=t,role=role)
    emit(out/f'head_{t:04d}.json',receipt)
    return receipt

def resume(e,head,params,opt,ema,base,tape_hash,path,pin,endpoint):
    import torch
    path=Path(path).resolve()
    check(path.is_relative_to(Z) and path.is_file() and pin and sha(path)==pin,'resume file SHA')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    t=ck['step']
    check(type(t)==int and 0<t<endpoint and ck['role']=='restart-only','ineligible resume')
    validate(e,ck,base,tape_hash,t)
    check(list(ck['live'])==list(ck['ema'])==list(params),'optimizer order')
    for k,p in params.items():
        for q in [ck['live'][k],ck['ema'][k]]:
            check(q.shape==p.shape and q.dtype==p.dtype and bool(torch.isfinite(q).all()),'head state')
    head.load_state_dict(ck['live'],strict=True)
    opt.load_state_dict(ck['optimizer'])
    with torch.no_grad():
        for k in ema:ema[k].copy_(ck['ema'][k])
    check(e.statehash(opt.state_dict())==ck['opt_sha'] and e.statehash(ema)==ck['head_sha']
          and e.statehash(head.state_dict())==ck['live_sha'],'optimizer restore')
    return ck['reports'],dict(input_sha256=pin,step=t,next_step=t+1,optimizer_sha=ck['opt_sha'],head_sha=ck['head_sha'],
                              live_sha=ck['live_sha'],history_sha256=signature(ck['reports']),rng='all operations re-seeded by immutable slot identity')
