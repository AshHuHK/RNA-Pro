"""CPU-only tests of 250 real Gloo all-reduces on small synthetic gradients and ranking controls."""
from contract import *
import tempfile
from train_stage15c_confidence_c1 import step_head,bench_250

def rank_check(rank,root):
    import torch,torch.distributed as dist
    import ddp_resume_state as state
    from types import SimpleNamespace
    e=SimpleNamespace(statehash=state.state_sha256)
    torch.set_num_threads(1)
    check(not torch.cuda.is_initialized() and not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    dist.init_process_group('gloo',init_method='file://'+root+'/shared',rank=rank,world_size=2,timeout=dt.timedelta(minutes=5))
    initial=torch.arange(3.25,52.,1.25)
    params=dict(a=torch.nn.Parameter(torch.tensor([1.,-3.])),b=torch.nn.Parameter(torch.tensor([2.])),
                lower_bins=torch.nn.Parameter(initial.clone()),upper_bins=torch.nn.Parameter(initial.clone()+1.25))
    ema={k:v.detach().clone()for k,v in params.items()}
    opt=torch.optim.AdamW(params.values(),lr=lr(1),betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    val=[]
    for t in range(1,251):
        opt.zero_grad(set_to_none=True)
        params['a'].grad=torch.tensor([float(rank*2+1),float(rank*4)])
        if rank==0:params['b'].grad=torch.tensor([2.])
        before=ema['a'].double().clone()
        z=step_head(e,params,opt,ema,t)
        check(abs(z['gradient_norm']-3.)<1e-6 and z['grad_norm_after']<=1.000001,'norm')
        check(z['active_on_one_rank']==1 and z['n_gradient']==3 and len(opt.state)==2,'inactive tensors')
        ref=before*.985+params['a'].detach().double()*.015
        err=float((ema['a'].double()-ref).abs().max())
        check(err<2e-7 and torch.equal(ema['lower_bins'],initial) and torch.equal(ema['upper_bins'],initial+1.25),'fixed EMA')
        val.append([z['live_sha'],z['ema_sha'],z['lr_applied'],err])
    check(not torch.cuda.is_initialized(),'CUDA')
    emit(Path(root)/f'{rank}.json',val)
    dist.destroy_process_group()

def run():
    import torch
    import scoring
    import numpy as np
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    with tempfile.TemporaryDirectory(dir=Z) as f:
        torch.multiprocessing.spawn(rank_check,args=(f,),nprocs=2,join=True)
        r=[json.loads((Path(f)/f'{i}.json').read_text())for i in (0,1)]
    check(r[0]==r[1] and len(r[0])==250,'ranks')
    check(abs(lr(1)-1.e-6)<1e-16 and lr(20)==2.e-5 and abs(lr(250)-2.e-6)<1e-16,'LR')
    check(all(lr(i+1)>lr(i)for i in range(1,20))and all(lr(i)>lr(i+1)for i in range(20,250)),'cosine')
    timing=bench_250([dict(aux=False,step_wall_s=5),dict(aux=False,step_wall_s=1),dict(aux=True,step_wall_s=2)])
    check(abs(timing['estimate_hours']*3600-348)<1e-12,'ETA')
    ranks={}
    for d in ['RNA','RNP','MIXED']:
        scores={}
        for k in ['C','F']:
            scores[k]=dict(pred_iface_pae_present=d!='RNA',ranking_scores=[1.,1.,1.,1.,1.],
                    plddt=[80.]*5,rna_mean_plddt=[65.,69.,70.,85.,93.],iptm=[.1]*5,ptm=[.3]*5,gpde=[3.]*5,
                    pred_iface_mean_pae=[3.]*5,pred_iface_p25_pae=[1.]*5,rna_prot_mean_pae=[6.]*5)
        geom=[dict(nb_clash_20=0)for _ in range(5)]
        for n in (4,5):
            z=scoring.rank(scores,geom,d,n)
            check(z['C']==z['F'] and z['CP']==z['FP'] and z['F']['selected']==0 and z['FP']['selected']==n-1,'tie or P1b')
            ranks[f'{d}-{n}']={k:q['selected']for k,q in z.items()}
        scores['C']['ranking_scores'][1]=float('nan')
        try:scoring.rank(scores,geom,d,5)
        except ValueError:pass
        else:raise RuntimeError('NaN accepted')
    emit(Z/'cpu_gloo.json',dict(scope='synthetic optimizer, ranker and Gloo CPU controls only',
         ranks_identical=True,n_steps=250,rank_digest=signature(r[0]),lr=[r[0][t-1][2]for t in (1,20,250)],
         ema_reference_max_abs=max(z[-1] for z in r[0]),native_bins_unchanged=True,one_rank_and_empty_gradients=True,
         nans_rejected=True,selections=ranks,torch=str(torch.__version__)))
    print('CPU Gloo, optimizer, rank controls PASS',flush=True)
if __name__=='__main__':run()
