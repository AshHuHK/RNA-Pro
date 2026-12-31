"""CPU-only tests of 250 real Gloo all-reduces on small synthetic gradients and ranking controls."""
from contract import *
import tempfile
from train_stage15c_confidence_c1 import step_head,bench_250
from recovery import snapshot,resume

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
    val=[];events=[]
    # Both ranks train 'a'. Only rank 0 has 'b'. None on rank 1 contributes exactly zero,
    # not a per-tensor change of denominator. Both native bin tensors have no gradient.
    expected=torch.tensor([2.,2.,1.])
    expected_clip=expected*min(1.,1./(float(expected.norm())+1.e-6))
    head=torch.nn.ParameterDict()
    for name,p in params.items():head[name]=p
    initial_live={k:p.detach().clone() for k,p in params.items()}
    base=dict(mode='synthetic-CPU-test',seed=SEED)
    folder=Path(root)/f'rank{rank}'
    folder.mkdir()
    tape_hash=signature(dict(seed=SEED,t=250))
    maxerr=0.
    prefix=[]
    for t in range(1,251):
        opt.zero_grad(set_to_none=True)
        params['a'].grad=torch.tensor([float(rank*2+1),float(rank*4)])
        if rank==0:params['b'].grad=torch.tensor([2.])
        before=ema['a'].double().clone()
        z=step_head(e,params,opt,ema,t)
        check(z['preclip_sha']==e.statehash(expected),'global weight including missing rank')
        actual=torch.cat([params[k].grad for k in ('a','b')])
        maxerr=max(maxerr,float((actual-expected_clip).abs().max()))
        check(maxerr<2e-7,'active-only rank gradient rescaling')
        check(abs(z['gradient_norm']-3.)<1e-6 and z['grad_norm_after']<=1.000001,'norm')
        check(z['active_on_one_rank']==1 and z['n_gradient']==3 and len(opt.state)==2,'inactive tensors')
        ref=before*.985+params['a'].detach().double()*.015
        err=float((ema['a'].double()-ref).abs().max())
        check(err<2e-7 and torch.equal(ema['lower_bins'],initial) and torch.equal(ema['upper_bins'],initial+1.25),'fixed EMA')
        val.append([z['live_sha'],z['ema_sha'],z['lr_applied'],err])
        prefix.append(dict(step=t,**z))
        if t==125:
            rec=snapshot(e,head,params,opt,ema,base,t,tape_hash,folder,prefix,'restart-only')
            # Only rank 1 is reset. Subsequent full-history equality compares against uninterrupted rank 0.
            if rank==1:
                opt=torch.optim.AdamW(params.values(),lr=lr(1),betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
                with torch.no_grad():
                    for k,p in params.items():p.copy_(initial_live[k]);ema[k].copy_(initial_live[k])
                for key,bad in [('pin','0'*64),('tape','0'*64)]:
                    try:resume(e,head,params,opt,ema,base,bad if key=='tape' else tape_hash,folder/rec['file'],bad if key=='pin' else rec['sha256'],250)
                    except ValueError as x:events.append(str(x))
                    else:raise ValueError('invalid resume accepted')
                previous,restored=resume(e,head,params,opt,ema,base,tape_hash,folder/rec['file'],rec['sha256'],250)
                check(previous==prefix and restored['next_step']==126,'tape cursor')
                emit(folder/'negative.json',events)
    emit(folder/'one_rank_weight.json',dict(local_gradient=[[1.,0.,2.],[3.,4.,None]],global_denominator=2,
         one_rank_parameter='b',unclipped=expected.tolist(),one_rank_contribution=1.,global_norm=3.,
         clipped=expected_clip.tolist(),postclip_last=actual.tolist(),max_abs_error=maxerr,steps=250,
         preclip_sha=e.statehash(expected),inactive_both=['lower_bins','upper_bins']))
    # Case with one entire rank empty. Nonempty rank has four main examples plus one
    # auxiliary example. All four candidates receive one quarter of the example weight.
    one=torch.nn.Parameter(torch.tensor([0.]))
    aux=25/188
    zopt=torch.optim.AdamW([one],lr=lr(1),betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    if rank==0:
        for i,w in enumerate([(1-aux)/4]*4+[aux]):
            for j in range(4):
                (one*(i+1)/10*(w/4)).sum().backward()
    local=None if one.grad is None else float(one.grad)
    stats=step_head(e,{'p':one},zopt,{'p':torch.tensor([0.])},1)
    expected_g=((1-aux)*.25+aux*.5)/2
    check(abs(float(one.grad)-expected_g)<2e-7 and stats['active_on_one_rank']==1 and stats['gradient_norm']<1.,'whole empty rank weight')
    emit(folder/'whole_rank.json',dict(local=local,expected_mean=expected_g,reduced=float(one.grad),
        global_denominator=2,main_weight_per_rank=(1-aux)/4,aux_weight_per_rank=aux,draws_per_example=4,live_sha=stats['live_sha']))
    zopt.zero_grad(set_to_none=True)
    try:step_head(e,{'p':one},zopt,{'p':torch.tensor([0.])},2)
    except ValueError as ex:check('globally empty' in str(ex),'empty rejection')
    else:raise ValueError('globally empty gradient accepted')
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
        proof=[json.loads((Path(f)/f'rank{i}/one_rank_weight.json').read_text()) for i in (0,1)]
        empty=[json.loads((Path(f)/f'rank{i}/whole_rank.json').read_text()) for i in (0,1)]
        neg=json.loads((Path(f)/'rank1/negative.json').read_text())
    check(proof[0]==proof[1] and len(neg)==2,'rank evidence')
    check(empty[1]['local'] is None and empty[0]['reduced']==empty[1]['reduced']==empty[0]['local']/2 and empty[0]['live_sha']==empty[1]['live_sha'],'whole empty rank')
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
         missing_on_one_rank=proof[0],whole_rank_empty=empty,both_empty_rejected=True,
         resume=dict(step=125,rank0='continuous',rank1='reset optimizer and weights, restore sidecar',bitwise_same_through_step=250,negative_cases=neg),
         nans_rejected=True,selections=ranks,torch=str(torch.__version__)))
    print('CPU Gloo, optimizer, rank controls PASS',flush=True)
if __name__=='__main__':run()
