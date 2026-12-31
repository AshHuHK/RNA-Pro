"""Paired length-only restart. Native weights are permitted for marked engineering dry runs only."""
import os,sys,time
boot=time.perf_counter()
from runtime15a import *
import argparse,random,inspect,traceback,gc
clock=time.perf_counter

def instrument():
    # Record both sides of the exact production autograd boundary. Preserve raw scalar values.
    src=inspect.getsource(tr._step_micro)
    call='            (loss * float(loss_multiplier)).backward()'
    check(src.count(call)==1,'micro source')
    src=src.replace(call,'''            torch.cuda.synchronize()
            timing_start=time.perf_counter()
'''+call+'''
            torch.cuda.synchronize()
            backward_s=time.perf_counter()-timing_start''')
    src=src.replace('        "slot_idx":','        "loss_raw":float(loss.detach().item()), "backward_s":backward_s,\n        "slot_idx":')
    scope=vars(tr).copy()
    exec(compile(src,'<audited Stage-1 micro timing>','exec'),scope)
    return scope['_step_micro']

def initialize_parent(m,path,digest):
    check(path and digest and path.name=='ema_eval.pt' and path.parent.name=='ckpt_step_3500','need verified EMA@3500')
    b=path.read_bytes();check(sha(b)==digest,'external parent SHA')
    obj=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
    ct=obj['contract'];cf=ct['config'];mf=ct['manifest']
    check(obj['step']==3500 and obj['ema_only'] is True and obj['frozen_sha256']==ct['frozen_sha256']==str(m.frozen_sha256),'parent step/host')
    check(ct['world_size']==2 and ct['format']=='rnapro_v3.ddp.1' and cf['enable_tbm'] is False and cf['prebuild_tbm_bridge'] is True,'parent bridge')
    check(cf['total_steps']==3500 and cf['crop_size']==cf['full_max_tokens']==512 and cf['use_rfm'] and cf['use_rnet2'] and cf['enable_rna_msa'],'parent features')
    for name,p in [('tape_sha256',F/'schedule.json'),('folds_sha256',F/'folds.jsonl'),('rna_msa_index_sha256',MSA),('rfm_v4_bindings_sha256',OOF),('rnet2_delta_sha256',DELTA/'manifest.json'),('rnet2_old_sha256',OLD/'rnet2_cache_manifest.json')]:
        check(mf[name]==pins[p],name)
    target=m.trainable_state_dict()
    check(set(target)==set(obj['ema']),'parent keys')
    for k,t in obj['ema'].items():
        check(t.dtype==target[k].dtype and t.shape==target[k].shape and torch.isfinite(t).all().item(),k)
    m.load_trainable_state_dict(obj['ema'])
    check(dstate.state_sha256(target)==dstate.state_sha256(obj['ema']),'parent load')

def setup(args,rank,dev,out):
    tr.enforce_fp32_no_tf32();torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261230);torch.cuda.manual_seed(20261230);np.random.seed(20261230);random.seed(20261230)
    for p in pins:pinned(p)
    dates=metrics357.prefilter_from_public_dates(R)
    tape,probes=parse()
    if args.mode!='probes':probes={}
    prod=args.mode=='paired'
    config=dict(mode=args.mode,NON_PRODUCTION_DEBUG=not prod,crop_size=args.window,full_max_tokens=args.window,
        onehop_size=512,steps=500,ema=.99,lr_host=5e-6,lr_new=2.5e-5,lr_rnet2=1.25e-5,lr_tbm=1e-4,
        warmup=25,floor=.2,seed=20261230,indclip=1.,weight_decay=1e-4,enable_tbm=False,
        prebuild_tbm_bridge=True,diff_bs=8,diff_chunk=2,tf32=False,host=tr.EXPECTED_HOST_SHA,
        parent_ema_sha256=args.parent_sha if prod else None,origin='EMA3500' if prod else 'NATIVE_V1_0630_DRY_RUN')
    manifest=dict(tape_sha256=TAPE,inputs={str(k):v for k,v in pins.items()},
          code={k:tr.file_sha256(A/k) for k in ['guard_io.py','runtime15a.py','plan.py','paired_worker.py','train_stage15a_paired_500.py','metrics357.py']},
          dates_sha256=tr.file_sha256(R/'common/release_date_cache.json'),budget=tr.file_sha256(A/'budget.json'))
    print(tr.utc_now(),rank,'loading host',flush=True)
    host,cfg,h=tr.load_frozen_protenix_host('protenix_base_20250630_v1.0.0',dev)
    check(h==tr.EXPECTED_HOST_SHA,'host')
    cfg.enable_tf32=False;tr.enforce_fp32_no_tf32(cfg)
    check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'tf32')
    cfg.use_rna_msa=cfg.use_template=cfg.use_msa=True
    model=tr.UnifiedFlagshipV3J2Model(host,use_rfm_branch=True,use_rnet2_s_only=True,prebuild_tbm_bridge=True,
            prediff_blocks=2,init_seed=20261230,rnet2_max_rms_ratio=.25)
    if prod:initialize_parent(model,args.parent,args.parent_sha)
    init=tr.broadcast_model_and_verify(model,rank,2,dev)
    check(model.verify_frozen_intact(),'frozen');model.set_train_mode()
    groups=model.trainable_param_groups(**{k:config[k] for k in ('lr_host','lr_new','lr_rnet2','lr_tbm','weight_decay')})
    counts={g['name']:sum(t.numel() for t in g['params']) for g in groups}
    check(counts==dict(host=353658801,new_2d=623390,rnet2=444288,tbm=15301),counts)
    opt=torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr)
    ema={k:v.detach().clone() for k,v in model.trainable_state_dict().items()}
    if rank==0:tr.atomic_write_json(out/'setup.json',dict(config=config,manifest=manifest,parameters=counts,
        host=h,init=init,ema_initial_sha=dstate.state_sha256(ema),boot_s=clock()-boot,utc=tr.utc_now(),
        gpu=torch.cuda.get_device_name(dev),torch=str(torch.__version__),flags='trunk_bf16_diffusion_loss_fp32'))
    loss=dict(disto_loss_fn=tr.DistogramLoss(**cfg.loss.distogram).to(dev),mse_loss_fn=tr.MSELoss(**cfg.loss.diffusion.mse).to(dev),
              sigma_data=float(cfg.model.diffusion_module.sigma_data),diff_bs=8,diff_chunk=2,w_clash=5.,w_bond=.1,w_rg=.1,enable_tbm=False)
    shared=dict(model=model,optimizer=opt,scheduler=scheduler,ema=ema,device=dev,config=config,manifest=manifest)
    return shared,loss,dates,tape,probes

def gather(x):
    items=[None,None];dist.all_gather_object(items,x);return items

def run(args,out,rank,dev):
    ck,loss,dates,tape,probes=setup(args,rank,dev,out)
    m=ck['model'];opt=ck['optimizer'];scheduler=ck['scheduler'];ema=ck['ema']
    groups=[(g['name'],g['params'],1.) for g in opt.param_groups]
    micro=instrument()
    start=0
    if args.resume:
        rc=dstate.load_full_ddp_checkpoint(args.resume,expected_sha256sums=args.resume_sha,**ck)
        start=rc['step'];check(rc['cursor']['next']==start+1 and start<500,'resume step')
    if args.mode=='probes':
        seq=list(probes);warm=seq;before=len(seq)
    elif args.mode=='smoke':
        seq=[1,2,3];warm=[3];before=2
    else:
        seq=list(range(start+1,501));warm=[];before=0
    slots=myslots(tape,seq+warm*2 if args.mode=='probes' else seq+warm,rank)
    cpu=tr.SlotPrefetcher(slots,worker_config(out,rank,args.window),workers=3)
    print(tr.utc_now(),rank,'prefetch',len(slots),flush=True)
    def sync():torch.cuda.synchronize(dev);return clock()
    def step(j,phase,k):
        meta=tape[j];mine=myslots(tape,[j],rank)
        check(len(mine)==4+meta['aux_per_rank'],j)
        dist.barrier();sync()
        torch.cuda.reset_peak_memory_stats(dev);t0=clock()
        free0,total=torch.cuda.mem_get_info(dev);other0=total-free0-torch.cuda.memory_reserved(dev)
        opt.zero_grad(set_to_none=True)
        if args.mode=='probes':
            # Stress probes use the 1.5A peak rate, never a production prefix.
            for g,base in zip(opt.param_groups,scheduler.base_lrs):g['lr']=base
        lrs={g['name']:g['lr'] for g in opt.param_groups}
        micros=[];err=None;wait=0.;cpu_time=0.;transfer=0.;fw=0.;bw=0.
        try:
            for s in mine:
                t=clock()
                sample,tpl,rn,au,w,tcpu=cpu.pop_next(s['slot_idx'])
                wait+=clock()-t;cpu_time+=tcpu
                q=check_slot(s,sample,tpl,rn,au,dates,probes)
                weight=meta['aux_micro_loss_multiplier' if s['stream']=='onehop' else 'main_micro_loss_multiplier']
                t=clock()
                batch=tr._pack_sdev(sample,rn,s,m.host,dev)
                tf=sync();transfer+=tf-t
                row=micro(m,batch,n_cycle=s['n_cycle'],loss_multiplier=weight,trunk_seed=s['trunk_seed'],diff_seed=s['diff_seed'],**loss)
                t2=sync();b=row.pop('backward_s');bw+=b;fw+=t2-tf-b
                row.update(verified=q,rank=rank,rnet2_stats=au['rnet2_stats'],multiplier_raw=weight,
                       trunk_seed=s['trunk_seed'],diff_seed=s['diff_seed'],tag=s['slot_seed_tag'],draw=s.get('draw',s['slot_idx']))
                check(not row['tbm_used'] and row['supervised_count']>0 and math.isfinite(row['loss_raw']),'loss or TBM')
                micros.append(row)
                print(tr.utc_now(),phase,rank,j,s['slot_idx'],row['pdb'],row['L'],row['msa_rows'],row['loss_raw'],flush=True)
                del batch,sample,rn
        except Exception as e:
            err=traceback.format_exc();print(err,flush=True);opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        errors=gather(err)
        if any(errors):raise RuntimeError(errors)
        t1=sync()
        active=tr.rnet_s.synchronize_activity(m.rnet2_s_branch,any(r['rnet2_used'] for r in micros))
        for p in m.tbm_parameters():p.grad=None
        gs=tr.sync_grads_and_indclip_multi(groups,world_size=2,device=dev)
        t2=sync()
        opt.step();scheduler.step()
        t3=sync()
        with torch.no_grad():
            live=m.trainable_state_dict()
            for name,v in ema.items():
                if name.startswith('tbm_bridge.') or (name.startswith('rnet2_s_branch.') and not active):continue
                v.mul_(.99).add_(live[name],alpha=1.-.99)
        t4=sync()
        parity=tr.verify_cross_rank_parity(m,ema,rank,2)
        check(m.verify_frozen_intact() and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'frozen/tf32')
        free1,_=torch.cuda.mem_get_info(dev)
        alloc=torch.cuda.max_memory_allocated(dev);resv=torch.cuda.max_memory_reserved(dev)
        margin=min(free1,free0,total-resv-max(other0,total-free1-torch.cuda.memory_reserved(dev)))
        stat=dict(rank=rank,wait_s=wait,cpu_s=cpu_time,transfer_s=transfer,forward_s=fw,backward_s=bw,fb_s=fw+bw,
             sync_clip_s=t2-t1,adamw_s=t3-t2,ema_s=t4-t3,allocated=alloc,reserved=resv,total=total,free_start=free0,free_end=free1,
             estimated_min_free=margin,step_s=sync()-t0,utc=tr.utc_now())
        allrows=gather((micros,stat))
        ms=sorted((r for rows,_ in allrows for r in rows),key=lambda r:r['slot_idx'])
        verify=dict(step=j,phase_step=k,micros=ms,parity=parity,gradients=gs,applied_lr=lrs,rnet2_active=active,
          ema=.99,frozen=True,tf32=False,loss=math.fsum(v['loss_raw']*v['multiplier_raw'] for v in ms)/2)
        check(len(ms)==len(meta['slots']) and abs(math.fsum(v['multiplier_raw'] for v in ms)-2)<1e-12,'weights')
        ranks=[a[1] for a in allrows]
        rec=dict(phase=phase,check=verify,identity=key(verify),ranks=ranks,sec_max=max(r['step_s'] for r in ranks))
        if rank==0:
            tr.atomic_write_json(out/f'{phase}_{j:04d}.json',rec)
            print('COMPLETE',phase,j,rec['sec_max'],verify['loss'],[round(r['allocated']/2**30,2) for r in ranks],flush=True)
        return rec
    def save(k):
        dest=out/f'checkpoint_{k:04d}'
        t=clock()
        rc=dstate.save_full_ddp_checkpoint(dest,step=k,cursor={'next':k+1},write_ema_eval=args.mode=='paired',**ck)
        if rank==0:tr.atomic_write_json(out/f'save_{k:04d}.json',dict(receipt=rc,elapsed_s=clock()-t))
        return dest,rc
    try:
        check(all(a==0 for a in [len(opt.state)]) or args.resume,'optimizer reset')
        dist.barrier();first=clock();results={}
        for i,j in enumerate(seq,start+1):
            results[j]=step(j,'initial',i)
            if i==before or (args.mode=='paired' and i%125==0):dest,receipt=save(i)
        if args.mode=='probes':
            for i,j in enumerate(warm,before+1):results[j]=step(j,'warm',i)
        if warm:
            ref=dstate.state_sha256(dstate._shared_payload(m,ema,opt,scheduler))
            ts=clock()
            ack=dstate.load_full_ddp_checkpoint(dest,expected_sha256sums=receipt['sha256sums_sha256'],**ck)
            check(ack['step']==before and ack['cursor']==dict(next=before+1),'restore')
            load_sec=clock()-ts
            for i,j in enumerate(warm,before+1):
                replay=step(j,'restored',i)
                check(replay['identity']==results[j]['identity'],('non-identical replay',j))
            new=dstate.state_sha256(dstate._shared_payload(m,ema,opt,scheduler))
            check(all(x==ref for x in gather(new)),'state parity')
            if rank==0:tr.atomic_write_json(out/'resume.json',dict(replayed=warm,receipt=receipt,restored_s=load_sec,
                 live_ema_optimizer_scheduler_sha256=ref,replayed_sha256=new,exact=True))
        check(cpu.idx==len(slots),'prefetch cursor')
        if rank==0:tr.atomic_write_json(out/'done.json',dict(complete=True,NON_PRODUCTION_DEBUG=args.mode!='paired',
            measured_wall_s=clock()-first,total_s=clock()-boot,mode=args.mode,steps=seq,window=args.window,utc=tr.utc_now()))
        dist.barrier()
    finally:cpu.close()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',required=True,choices=['probes','smoke','paired'])
    ap.add_argument('--window',type=int,required=True,choices=[512,640])
    ap.add_argument('--name',required=True)
    ap.add_argument('--parent',type=Path);ap.add_argument('--parent-sha')
    ap.add_argument('--resume',type=Path);ap.add_argument('--resume-sha')
    args=ap.parse_args()
    check(args.name.isidentifier() and (args.mode!='probes' or args.window==640),'arguments')
    if args.mode=='paired':
        check(args.parent and args.parent_sha and bool(args.resume)==bool(args.resume_sha),'verified EMA and optional signed continuation required')
    else:check(not any((args.resume,args.resume_sha,args.parent,args.parent_sha)),'dry run only')
    check(os.environ['NVIDIA_TF32_OVERRIDE']=='0' and int(os.environ['WORLD_SIZE'])==2 and os.environ['PYTHONHASHSEED']=='0','environment')
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local);dev=torch.device('cuda',local)
    check('H800' in torch.cuda.get_device_name(dev),'H800')
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    try:
        out=A/'runs'/args.name
        if rank==0:out.mkdir(exist_ok=False)
        dist.barrier()
        run(args,out,rank,dev)
    finally:dist.destroy_process_group()
if __name__=='__main__':main()
