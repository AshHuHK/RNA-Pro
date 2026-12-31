"""Ephemeral FP32 two-rank unit test with one fixed real input, no exported weights."""
from check_inputs import SCHEDULE_SHA
from train_stage15b_tbm_3arms import *
import tempfile
import torch.multiprocessing as workers

OUT=HERE/'final_013'
RESULT=OUT/'cpu_activation.json'

def snapshot(u):
    import ddp_resume_state as hashing
    w=u.bridge.W0.weight.detach()
    steps=sorted({int(v['step']) for v in u.optimizer.state.values()})
    return dict(live=state_hash(u.bridge),ema=hashing.state_sha256(u.ema),
                optimizer=hashing.state_sha256(u.optimizer.state_dict()),clock=u.u,
                adam_steps=steps,group_lr=u.optimizer.param_groups[0]['lr'],digest=u.digest(),
                w0_nonzero=int(w.count_nonzero()),w0_norm=float(w.double().norm()))

def exercise(rank,rdzv):
    cpu_only()
    torch.set_num_threads(2)
    tr=runtime()
    slots,steps,total=read_schedule(SCHEDULE_SHA)
    slot=slots[16]
    prior=read(HERE/'extra_cpu/single.json')
    require(slot['active'] and prior['pdb']==slot['pdb_id']=='8z8q','control')
    if rank==0:
        sample,cond,info=from_cache(slot,cache_receipts(slots)[16])
        require(info['length']==90,'input')
    device=torch.device('cpu')
    model,cfg,bridges=host_setup(tr,device)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method='file://'+rdzv)
    try:
        off=model.tbm_bridge
        off_sha=agree(state_hash(off),'off')
        frozen=agree(frozen_digest(model),'host')
        opt={a:Updater(b,total,tr.sync_grads_and_indclip_multi) for a,b in bridges.items()}
        init=agree({a:snapshot(o) for a,o in opt.items()},'init')
        require(all(t['live']==off_sha and t['w0_nonzero']==0 and t['clock']==0 for t in init.values()),'initial bridge')
        if rank==0:
            fn=micro_loss(tr)
            dummy=types.SimpleNamespace(get_rng_state=lambda:None,set_rng_state=lambda x:None,manual_seed=lambda seed:None)
            fn.__globals__['torch']=types.SimpleNamespace(**{**vars(torch),'cuda':dummy})
            forward=model.forward_trunk
            def fp32_trunk(*args,**kw):
                kw['use_bf16_trunk']=False
                return forward(*args,**kw)
            model.forward_trunk=fp32_trunk
            losses=dict(disto_loss_fn=tr.DistogramLoss(**cfg.loss.distogram),mse_loss_fn=tr.MSELoss(**cfg.loss.diffusion.mse),
                        sigma_data=float(cfg.model.diffusion_module.sigma_data))
            packed=tr._pack_sdev(sample,cond,slot,model.host,device)
        history=[]
        previous=init
        for j,n in enumerate([1,0,1],1):
            # Only these counters are synthetic. Forward receives the unmodified signed slot 16.
            clock=dict(step=j,n=n,ranks=[n,0],update=1+int(j==3))
            group=[dict(slot_idx=16+k,step=j,rank_owner=k%2,active=bool(n and k==0),
                        root=slot['root'] if not k else None,pdb_id=slot['pdb_id'] if not k else None) for k in range(8)]
            scale={a:o.start(group,clock) for a,o in opt.items()}
            loss={}
            if rank==0 and n:
                for a in ARMS:
                    b=off if a=='off' else bridges[a]
                    loss[a]=run_micro(fn,model,b,a,slot,packed,losses,scale.get(a,0.))['loss']
                    if a!='off':
                        opt[a].record(group[0])
                model.tbm_bridge=off
                require(loss['off']==prior['loss']['off'],'fixed off loss')
                require(len(set(loss.values()))==(1 if j==1 else 3),'loss separation')
            result={a:o.finish() for a,o in opt.items()}
            current=agree({a:snapshot(o) for a,o in opt.items()},'ranks and state')
            require(agree(frozen_digest(model),'host')==frozen and state_hash(off)==off_sha,'frozen or off drift')
            for a,r in result.items():
                before,after=previous[a],current[a]
                require(after['clock']==r['update']==clock['update'] and after['adam_steps']==[clock['update']],'counter')
                if n:
                    require(not r['skipped'] and after['w0_nonzero']>0 and r['preclip']>0,'inactive')
                    require(all(before[x]!=after[x] for x in ('live','ema','optimizer','digest')),'unchanged on update')
                    require(math.isclose(r['lr'],clock['update']*4e-6,rel_tol=1.e-12),'warmup')
                    if j==1:
                        require(math.isclose(r['preclip'],prior['gradient'][a],rel_tol=1.e-5),'reference gradient')
                else:
                    require(r['skipped'] and r['lr'] is None and before==after and all(p.grad is None for p in opt[a].params),'empty drift')
            require(len({o['live'] for o in current.values()})==2,'same live weights')
            if rank==0:
                print('CPU',j,loss,{a:round(s['w0_norm'],9) for a,s in current.items()})
                history.append(dict(clock=clock,loss=loss,states=current,applied_lr={a:r['lr'] for a,r in result.items()},
                                    preclip={a:r.get('preclip') for a,r in result.items()}))
            previous=current
        require(not torch.cuda.is_initialized(),'CUDA')
        if rank==0:
            emit(RESULT,dict(status='PASS',scope='CPU FP32 two-rank Gloo controlled repeat of one signed input. Synthetic counters only. No GPU replay or exported weights.',
             rank_parity=True,cuda_initialized=False,reference=digest(HERE/'extra_cpu/single.json'),code=digest(Path(__file__)),
             slot=16,pdb=slot['pdb_id'],slot_sha=slot['slot_sha256'],input_sha=info['input_sha'],seed=[slot['trunk_seed'],slot['diff_seed']],
             frozen_sha=frozen,frozen_drift=0,off_sha=off_sha,off_drift=0,states_initial=init,steps=history))
        dist.barrier()
    finally:
        dist.destroy_process_group()

if __name__=='__main__':
    cpu_only()
    require(not RESULT.exists() and not (OUT/'SHA256SUMS').exists(),'no overwrite')
    with tempfile.TemporaryDirectory(dir=HERE/'.runtime') as d:
        workers.spawn(exercise,args=(d+'/rendezvous',),nprocs=2)
