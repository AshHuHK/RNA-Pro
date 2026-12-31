"""Stage 1.5C. Native dry runs are strictly separate from a pinned fixed-parent study."""
from contract import *
from recovery import snapshot,resume,seal,runtime_sources
import bridge
import argparse, multiprocessing as mp, time, re, contextlib
from concurrent.futures import ProcessPoolExecutor

def args_for_run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,help='new directory name below this task')
    p.add_argument('--mode',required=True,choices=['native-dryrun','ema-study'])
    p.add_argument('--steps',type=int,required=True,choices=[3,4,5,250])
    p.add_argument('--workers',type=int,default=2,choices=range(1,5))
    p.add_argument('--resume',type=Path)
    p.add_argument('--resume-sha')
    p.add_argument('--parent-ema',type=Path)
    p.add_argument('--parent-sha')
    p.add_argument('--main-window',type=int,choices=[512,640],default=512)
    p.add_argument('--accepted-640',action='store_true',help='only for separately accepted 1.5A-640 EMA')
    bridge.args(p)
    a=p.parse_args()
    bridge.validate(a)
    check(re.fullmatch('[a-zA-Z0-9][A-Za-z0-9_.-]{0,64}',a.out),'out name')
    check(bool(a.resume)==bool(a.resume_sha),'pair restart path with SHA')
    if a.mode=='native-dryrun':
        check(a.steps in (3,4,5) and a.parent_ema is None and a.parent_sha is None and a.main_window==512,'native is only a dry run')
    else:
        check(a.steps==250 and a.parent_ema and a.parent_sha,'paired EMA and authorization required')
    check((a.main_window==640)==a.accepted_640,'640 parent decision')
    return a

def bench_250(logs):
    # Treat one-off model and prefetch startup separately. Weight aux and main by
    # their actual occurrence counts. Report cold-inclusive and recent means.
    cold=logs[0]['step_wall_s']
    normal=[x['step_wall_s'] for x in logs[1:] if not x['aux']]
    aux=[x['step_wall_s']for x in logs[1:] if x['aux']]
    check(normal and aux,'missing timing strata')
    return dict(first_step_s=cold,hot_main_seconds=normal,hot_aux_seconds=aux,
                estimate_hours=(cold+155*sum(normal)/len(normal)+94*sum(aux)/len(aux))/3600,
                naive_cold_inclusive_hours=250*sum(l['step_wall_s']for l in logs)/len(logs)/3600,
                caveat='Measured native dry-run mix only. Excludes model initialization and final checkpoint I/O. Cost may vary by target and filesystem.')

@contextlib.contextmanager
def feeding(slots,workers,size,active_bridge=False):
    # Spawn isolates CPU featurization. Worker output order is keyed by immutable slot index.
    import cpu_worker
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                             initializer=cpu_worker.boot,initargs=(size,active_bridge)) as ex:
        it=iter(slots)
        pending={}
        def submit():
            s=next(it,None)
            if s is not None:pending[s['slot_idx']]=ex.submit(cpu_worker.fetch_slot,s)
        for _ in range(workers+1):submit()
        def fetch(slot):
            task=pending.pop(slot['slot_idx'])
            raw=task.result()
            submit()
            return raw
        yield fetch
        check(not pending,'unconsumed slots')

def step_head(e,params,optimizer,ema,t):
    import torch,torch.distributed as dist
    # Accumulated local gradients already carry exact micro weights. Reduce
    # once, preserving None on tensors unused by both ranks (notably bins).
    learn=list(params.items());dev=learn[0][1].device
    active=torch.tensor([int(p.grad is not None)for k,p in learn],device=dev,dtype=torch.int32)
    dist.all_reduce(active)
    acts=active.tolist()
    check(any(acts),'globally empty supervised gradient')
    buf=torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
                   for n,(_,p) in zip(acts,learn) if n])
    check(buf.dtype==torch.float32,'synchronization dtype')
    dist.all_reduce(buf);buf.mul_(.5)
    pos=0
    for a,(k,p) in zip(acts,learn):
        if a:
            p.grad=buf[pos:pos+p.numel()].view_as(p);pos+=p.numel()
        else:check(p.grad is None,'empty gradient')
    check(pos==buf.numel() and bool(torch.isfinite(buf).all()),'gradient')
    preclip_sha=e.statehash(buf)
    norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
    check(norm>0,'zero head gradient')
    used=lr(t)
    optimizer.param_groups[0]['lr']=used
    optimizer.step()
    with torch.no_grad():
        for k,p in learn:ema[k].lerp_(p,.015)  # fixed .985, preserves identical tensors bitwise
    none=[k for a,(k,p) in zip(acts,learn)if not a]
    check(set(none).issubset({'lower_bins','upper_bins'}),'unexpected absent gradient '+str(none))
    check(all(int(o['step'])==t for o in optimizer.state.values()),'optimizer step count')
    finite=torch.stack([torch.isfinite(x).all()for x in list(params.values())+list(ema.values())])
    check(bool(finite.all()),'nonfinite live or EMA')
    return dict(lr_applied=used,gradient_norm=norm,clipped=norm>1.,grad_norm_after=float(buf.norm()),
                preclip_sha=preclip_sha,optimizer_registered=sum(p.numel() for k,p in learn),gradient_tensors=sum(n>0 for n in acts),
                optimizer_state_tensors=len(optimizer.state),n_gradient=pos,grad_absent=none,active_on_one_rank=acts.count(1),grad_sha=e.statehash(buf),
                live_sha=e.statehash(params),ema_sha=e.statehash(ema),ema_decay=.985)

def run(a):
    check(os.environ.get('WORLD_SIZE')=='2' and os.environ.get('LOCAL_WORLD_SIZE')=='2','one node, two ranks')
    rank=int(os.environ['LOCAL_RANK']);check(rank in (0,1) and rank==int(os.environ['RANK']),'rank')
    import torch,torch.distributed as dist
    import engine as e
    import make_worker
    check((Z/'cpu_worker.py').read_text()==make_worker.source(),'worker provenance')
    check(torch.cuda.is_available() and torch.cuda.device_count()==2,'two CUDA devices')
    dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
    check('H800' in torch.cuda.get_device_name(dev),'H800 required')
    torch.set_num_threads(1)
    dist.init_process_group('nccl',timeout=dt.timedelta(minutes=45),device_id=dev)
    def gather(x):
        vals=[None,None];dist.all_gather_object(vals,x);return vals
    def parity(x):
        vals=gather(x)
        check(vals[0]==vals[1],'rank divergence')
    out=Z/a.out
    if rank==0:out.mkdir(exist_ok=False)
    dist.barrier()
    pl=plan();check(pl==json.loads((Z/'schedule_c1.json').read_text()),'schedule changed')
    tape_hash=signature(pl)
    slots=[r for r in pl['training'] if r['rank']==rank and r['step']<=a.steps]
    print('loading',rank,a.mode,len(slots),flush=True)
    model,head,cfg,base=e.build(dev,a.parent_ema,a.parent_sha,a.main_window,a.bridge_ema,a.bridge_sha)
    parity((base,tape_hash))
    params=dict(head.named_parameters())
    opt=torch.optim.AdamW(params.values(),lr=lr(1),betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    check(sum(v.numel()for g in opt.param_groups for v in g['params'])==12901966,'scope')
    ema={k:p.detach().clone() for k,p in params.items()}
    check(e.statehash(ema)==base['native_head'],'head buffers outside EMA')
    initial={k:p.detach().clone()for k,p in params.items()}
    versions=[v._version for v in list(model.parameters())+list(model.buffers())]
    losses=e.Losses(cfg,dev)
    reports=[];snapshots=[];restore=None
    if a.resume:
        reports,restore=resume(e,head,params,opt,ema,base,tape_hash,a.resume,a.resume_sha,a.steps)
        parity(restore)
        if rank==0:
            emit(out/'restore.json',restore)
            for item in reports:emit(out/f"step_{item['step']:04d}.json",item)
        slots=[s for s in slots if s['step']>len(reports)]
    first=len(reports)+1
    if rank==0:emit(out/'run_config.json',dict(generator=base,mode=a.mode,steps=a.steps,scope=pl['scope'],
        tape_sha256=tape_hash,counts=pl['counts'],steps_aux=94,weight='25/188',inputs=pl['pins'],gpu=torch.cuda.get_device_name(dev),
        precision='fp32, tf32 disabled',versions=dict(torch=str(torch.__version__)),workers_per_rank=a.workers,
        sources=runtime_sources(),restored=restore))
    dist.barrier();torch.cuda.synchronize(dev)
    with feeding(slots,a.workers,a.main_window,a.accepted_bridge) as fetch:
        for t in range(first,a.steps+1):
            torch.cuda.synchronize(dev);dist.barrier()
            start=time.monotonic()
            torch.cuda.reset_peak_memory_stats(dev)
            opt.zero_grad(set_to_none=True)
            log=[];todo=[s for s in slots if s['step']==t]
            check(abs(sum(s['weight']for s in todo)-1)<1e-12,'rank weights')
            for sl in todo:
                before=time.monotonic()
                raw=fetch(sl)
                inputs,gt,receipt,_=e.unpack(raw,sl,dev);del raw
                wait=time.monotonic()-before
                marks=[torch.cuda.Event(enable_timing=True)for _ in range(4)]
                marks[0].record()
                state,rl=e.trunk(model,inputs,sl['uid']);marks[1].record()
                x,meta=e.rollout(model.host,state,sl['uid']);marks[2].record()
                rec=losses.backward(head,state,gt,x,sl['weight'],sl['uid'])
                marks[3].record();marks[3].synchronize()
                times=[marks[i].elapsed_time(marks[i+1])/1000 for i in range(3)]
                check(meta['rollout_sha']==e.statehash(x),'mutated rollout')
                log.append(dict(**receipt,**meta,**rec,rnet2_passes=len(rl),wait_seconds=wait,
                    trunk_gpu_s=times[0],rollout_gpu_s=times[1],objective_gpu_s=times[2],wall_s=time.monotonic()-before))
                print('micro',rank,t,sl['slot_idx'],sl['pdb_id'],receipt['L'],rec['means']['loss'],times,flush=True)
                del inputs,gt,state,x
            check(all(p.grad is None for p in model.parameters()),'generator gradients')
            check([v._version for v in list(model.parameters())+list(model.buffers())]==versions,'generator mutation')
            e.tf32_off(cfg)
            mark=time.monotonic()
            stats=step_head(e,params,opt,ema,t)
            parity(stats)
            torch.cuda.synchronize(dev)
            local=dict(rank=rank,seconds=time.monotonic()-start,step_optimizer_sync_s=time.monotonic()-mark,
                       allocated=torch.cuda.max_memory_allocated(dev),reserved=torch.cuda.max_memory_reserved(dev),
                       free=torch.cuda.mem_get_info(dev)[0],tf32=False,micros=log)
            ranks=gather(local)
            all_logs=[m for row in ranks for m in row['micros']]
            check(len(all_logs) in (8,10) and len({x['pdb']for x in all_logs})==len(all_logs),'global batch')
            report=dict(step=t,aux=len(all_logs)==10,step_wall_s=max(x['seconds']for x in ranks),
                global_loss=math.fsum(m['means']['loss']*m['weight'] for m in all_logs)/2,ranks=ranks,**stats)
            reports.append(report)
            if rank==0:
                emit(out/f'step_{t:04d}.json',report)
                print('step',t,stats['lr_applied'],report['global_loss'],report['step_wall_s'],flush=True)
            if t==a.steps or (a.mode=='native-dryrun' and t==2) or (a.mode=='ema-study' and t%25==0):
                check(e.frozen_digest(model)==base['frozen_model'],'generator drift')
                if rank==0:
                    role='restart-only' if t<a.steps else a.mode
                    ck=snapshot(e,head,params,opt,ema,base,t,tape_hash,out,reports,role)
                    snapshots.append(ck)
                    print('checkpoint',canon(ck),flush=True)
                dist.barrier()
    with torch.no_grad():
        changed_counts={k:int(torch.count_nonzero(p!=initial[k]))for k,p in params.items()}
        changed={k:float((p-initial[k]).abs().max()) for k,p in params.items()}
    check(max(changed.values())>0 and base['native_head']!=e.statehash(ema),'no update')
    parity([changed,changed_counts])
    if rank==0:
        n=sum(len(l['micros'])for r in reports for l in r['ranks'])
        check(n==8*a.steps+2*((94*a.steps)//250),'total slots')
        summary=dict(mode=a.mode,scope=pl['scope'],generator=base,slots=n,draws=n*4,steps=a.steps,
            denoised_draw_steps=n*80,head_registry=12901966,updated_tensors=sum(x>0 for x in changed.values()),
            restored=restore,recomputed_steps=a.steps-first+1,
            gradient_elements_by_step=[r['n_gradient']for r in reports],gradient_tensors_by_step=[r['gradient_tensors']for r in reports],
            exact_changed_elements=sum(changed_counts.values()),changed_counts=changed_counts,
            elements_in_changed_tensors=sum(params[k].numel()for k,v in changed.items()if v>0),
            unchanged_tensors=[k for k,v in changed.items()if not v],max_head_change=max(changed.values()),
            all_generator_tensors_and_buffers_bitwise_unchanged=True,ema_decay=.985,
            peak_by_rank=[{k:max(r['ranks'][i][k] for r in reports) for k in ('allocated','reserved')}for i in (0,1)],
            timing=bench_250(reports),snapshots=snapshots,final_live_sha=stats['live_sha'],final_ema_sha=stats['ema_sha'],
            production_head_authorized=False)
        emit(out/'report.json',summary)
        seal(out)
        print(canon(summary),flush=True)
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run(args_for_run())
