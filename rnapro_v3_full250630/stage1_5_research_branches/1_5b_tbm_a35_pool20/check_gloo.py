"""Replay the signed active roster against a centralized CPU reference with synthetic gradients."""
import ctypes
ctypes.CDLL(None).prctl(41,1,0,0,0)
from schedule15b import *
from update15b import *
import tempfile
import torch.multiprocessing as tmp

def rank_work(rank,rdzv):
    cpu_only()
    torch.set_num_threads(1)
    sys.path.insert(1,str(ROOT/'shared_code'))
    # Keep the CPU check independent of GPU modules and data loaders.
    import ast
    import typing
    src=check(PROD/'train_rnapro_v3_full250630_ddp.py',TRAIN_PIN).read_text()
    node,=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='sync_grads_and_indclip_multi']
    globs=dict(vars(typing),torch=torch,dist=dist)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<sync>', 'exec'),globs)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method='file://'+rdzv)
    try:
        slots=list(rows(TAPE/'slots.jsonl'))
        steps=list(rows(TAPE/'steps.jsonl'))
        total=read(TAPE/'summary.json')['signed_updates']
        p=torch.nn.Parameter(torch.zeros(15301))
        unit=torch.nn.ParameterList([p])
        opt=Updater(unit,total,globs['sync_grads_and_indclip_multi'])
        ref=torch.nn.Parameter(torch.zeros_like(p))
        refema=ref.detach().clone()
        adam=torch.optim.AdamW([ref],lr=1e-4,weight_decay=1e-4)
        max_grad=max_live=max_ema=0.
        checks=Counter()
        for j,step in enumerate(steps):
            group=slots[8*j:8*j+8]
            scale=opt.start(group,step)
            active=[s for s in group if s['active']]
            n=len(active)
            dx=torch.zeros_like(p)
            cancel=n==2 and checks['cancel']==0
            if cancel:
                checks['cancel']+=1
            for l,s in enumerate(active):
                g=torch.zeros_like(p)
                if cancel:
                    g[0]=(-1.)**l
                else:
                    g[:16]=.25
                    g[16+s['slot_idx']]=1.5 if s['slot_idx']%3 else .2
                dx.add_(g/n)
                if rank==s['rank_owner']:
                    ((p*g).sum()*scale).backward()
                    opt.record(s)
            result=opt.finish()
            if n:
                checks['updates']+=1
                checks['single_rank']+=int(0 in step['ranks'])
                require(abs(result['preclip']-float(dx.norm()))<2e-6,'preclip error')
                require(abs(sum(x['inner'] for x in result['per_assembly'])-result['preclip']**2)<1e-6,'inner sum')
                ref.grad=dx
                torch.nn.utils.clip_grad_norm_([ref],1.)
                max_grad=max(max_grad,float((ref.grad-p.grad).abs().max()))
                u=checks['updates']
                adam.param_groups[0]['lr']=1e-4*(u/25 if u<=25 else .1+.45*(1+math.cos(math.pi*(u-26)/(total-25))))
                adam.step()
                refema.mul_(.99).add_(ref.detach(),alpha=.01)
            else:
                checks['empty']+=1
                require(result['skipped'] and p.grad is None,'empty update')
            max_live=max(max_live,float((ref.detach()-p.detach()).abs().max()))
            max_ema=max(max_ema,float((refema-opt.ema['0']).abs().max()))
        ids=[None,None]
        dist.all_gather_object(ids,opt.digest())
        require(ids[0]==ids[1] and checks['updates']==total and checks['empty']==500-total and checks['cancel']==1,'rank parity')
        require(max_grad<1e-6 and max_live<2e-6 and max_ema<2e-6,'centralized mismatch')
        if rank==0:
            report=dict(status='PASS',scope='synthetic CPU Gloo, real signed active slots, forced cancellation once',
                ranks=2,params=15301,clock=checks,steps=len(steps),max_grad=max_grad,max_ema=max_ema,max_live=max_live,
                state=ids[0],source=digest(TAPE/'SHA256SUMS'),sync=TRAIN_PIN)
            print(report)
            emit(HERE/'cpu_checks/gloo.json',report)
    finally:
        dist.destroy_process_group()

if __name__=='__main__':
    cpu_only()
    with tempfile.TemporaryDirectory(dir=HERE/'.runtime') as d:
        tmp.spawn(rank_work,args=(d+'/gloo',),nprocs=2)
