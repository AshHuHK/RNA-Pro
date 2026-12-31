#!/usr/bin/env python
"""Two-rank A35 three-arm worker. Explicit native 3-step smoke or a separately signed EMA@3500 branch."""
import argparse
from contextlib import contextmanager
import datetime
import re
from host15b import *
from dual_dates15b import DATE_SHA, date_index, init_dual
from report15b import paired_summary, sensitivity

CACHE=HERE/'inputs24'
CACHE_SHA='3561df804e3443d50c28955ffacc9d650ed01290dfd3d4cbb169e886eaf929f3'

PRIORITY_SHA='933dbf40e5ade65e79a8c4d47782894e447a37988df8f58852097a809e0ae055'

def verify_dates(slots,receipts):
    db=date_index()
    d=HERE/'dates_priority'
    check(d/'SHA256SUMS',PRIORITY_SHA)
    stats=read(check(d/'summary.json','532b6d3f7f8f3722af1dd3a4a775271241235c1b35b2ea4a64fa766abd138006'))
    require(stats['guard']==digest(HERE/'dual_dates15b.py') and stats['query_dates']==DATE_SHA,'date guard lineage')
    evidence=list(rows(check(d/'templates.jsonl','91aac3761d2062b9726f6834d7d368cd471bcda7ae8f1ac9f80d91778e389276')))
    require(len(evidence)==51 and len(receipts)==24,'date evidence')
    for i,r in enumerate(receipts):
        a=evidence[i]
        p=slots[i]['pdb_id']
        dates=db[p]
        require(a['pdb']==p and a['slot']==i and a['cutoff']==dates['cutoff'],'slot date')
        require(a['audit']==r['template']['audit'] and a['count']==r['template']['selected']==len(a['selected']),'template digest')
        require(all(t!=p and day<=dates['cutoff'] for t,day in a['selected']),'template leak')
        if r['template']['cutoff']!=dates['cutoff']:
            require(not dates['protein'] and not a['selected'] and not a['chains'],'stale cutoff on protein')
    return db

def read_schedule(pin):
    check(TAPE/'SHA256SUMS',pin)
    names={'steps.jsonl','slots.jsonl','summary.json'}
    for line in (TAPE/'SHA256SUMS').read_text().splitlines():
        h,name=line.split()
        names.remove(name)
        check(TAPE/name,h)
    require(not names,'missing signed schedule files')
    slots=list(rows(TAPE/'slots.jsonl'))
    steps=list(rows(TAPE/'steps.jsonl'))
    stats=read(TAPE/'summary.json')
    require(stats['pool']==POOL_SHA and stats['reader']==digest(HERE/'reader15b.py')
            and stats['schedule_code']==digest(HERE/'schedule15b.py') and stats['draw_source']==DRAW_PIN,'schedule lineage')
    require(len(steps)==500 and len(slots)==4000 and len({s['slot_seed_tag'] for s in slots})==4000,'tape')
    u=0
    for j,m in enumerate(steps):
        group=slots[8*j:8*j+8]
        n=sum(s['active'] for s in group)
        u+=int(n>0)
        require(m['n']==n and m['update']==u and m['step']==j+1 and 1<=m['n_cycle']<=4,'clock')
        require(sum(s['positive'] for s in group)==6 and len({s['pdb_id'] for s in group})==8,'quotas')
        for i,s in enumerate(group):
            require(s['step']==j+1 and s['slot_idx']==8*j+i and s['rank_owner']==i%2 and s['n_cycle']==m['n_cycle'],'order')
            require(s['active']==(s['plan']['status']=='active') and s['positive']==(s['plan']['status']!='natural_k0'),'roster')
            require(s['slot_sha256']==sha(canon({k:v for k,v in s.items() if k!='slot_sha256'}).encode()),'slot digest')
    require(u==stats['signed_updates'] and steps[1]['n']==0 and 0 in steps[2]['ranks'] and steps[2]['n']>0,'smoke coverage')
    return slots,steps,u

def cache_receipts(slots):
    check(CACHE/'SHA256SUMS',CACHE_SHA)
    pins={name:h for h,name in (x.split() for x in (CACHE/'SHA256SUMS').read_text().splitlines())}
    meta=read(check(CACHE/'provenance.json',pins['provenance.json']))
    require(meta['pool']==POOL_SHA and meta['reader']==digest(HERE/'reader15b.py') and meta['worker']==digest(HERE/'cpu15b.py')
            and meta['dates']==DATES_SHA and meta['msa']==MSA_SHA and meta['oof']==OOF_SHA and meta['folds']==FOLDS_SHA,'input sources')
    require([s['slot_sha256'] for s in slots[:24]]==meta['slot_digests'],'signed crop and cache disagree')
    receipts=list(rows(check(CACHE/'receipts.jsonl',pins['receipts.jsonl'])))
    require(len(receipts)==24,'smoke cache')
    for i,rec in enumerate(receipts):
        require(rec['slot']==i and rec['filename']==f'slot{i:02d}.pt' and rec['sha']==slots[i]['slot_sha256']
                and rec['byte_sha']==pins[rec['filename']],'input digest')
    return receipts

def decode_input(data,s):
    sample,cond,meta=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
    require(meta['slot']==s['slot_idx'] and meta['sha']==s['slot_sha256'] and meta['pdb']==s['pdb_id']==sample['pdb_id']
            and meta['status']==s['plan']['status'] and meta['input_sha']==sample['input_sha256'],'decoded input')
    require(sample['input_feature_dict']['rna_tpl_has']==s['active'],'decoded support')
    return sample,cond,meta

def from_cache(s,rec):
    data=(CACHE/rec['filename']).read_bytes()
    require(sha(data)==rec['byte_sha'] and len(data)==rec['byte_count'],'cache bytes')
    sample,cond,meta=decode_input(data,s)
    require(all(v==rec[k] for k,v in meta.items()),'cached audit')
    return sample,cond,meta

@contextmanager
def provider(smoke,slots,rank):
    if smoke:
        data=cache_receipts(slots)
        db=verify_dates(slots,data)
        def get_cached(s):
            sample,cond,meta=from_cache(s,data[s['slot_idx']])
            d=db[s['pdb_id']]
            return sample,cond,dict(meta,protein_date=dict(first=d['first'],pkl=d['pkl'],effective_cutoff=d['cutoff']))
        yield get_cached
        return
    # Launch CPU-only spawn children. No production runner or original worker initializer is entered.
    jobs={}
    my=slots[rank::2]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('spawn'),initializer=init_dual) as workers:
        def put(k):
            if k<len(my):
                jobs[k]=workers.submit(encoded,my[k])
        for k in range(4):
            put(k)
        def get(s):
            i=s['slot_idx']//2
            result=decode_input(jobs.pop(i).result(timeout=900),s)
            put(i+4)
            return result
        yield get

def gather(obj):
    result=[None,None]
    dist.all_gather_object(result,obj)
    return result

def agree(obj,name):
    require(all(other==obj for other in gather(obj)),f'rank disagreement {name}')
    return obj

def run(args,device,rank,dest):
    t0=perf_counter()
    tr=runtime()
    slots,steps,U=read_schedule(args.schedule_sha)
    smoke=args.smoke
    num_steps=3 if smoke else 500
    if rank==0:
        dest.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    model,cfg,bridges=host_setup(tr,device,args.parent,args.parent_sha)
    off=model.tbm_bridge
    frozen=agree(frozen_digest(model),'frozen parent')
    off_sha=agree(state_hash(off),'off bridge')
    opt={a:Updater(b,U,tr.sync_grads_and_indclip_multi) for a,b in bridges.items()}
    for a,o in opt.items():
        agree(o.digest(),a+' init')
    losses=dict(disto_loss_fn=tr.DistogramLoss(**cfg.loss.distogram).to(device),
                mse_loss_fn=tr.MSELoss(**cfg.loss.diffusion.mse).to(device),sigma_data=float(cfg.model.diffusion_module.sigma_data))
    step_fn=micro_loss(tr)
    config=dict(scope='NATIVE_V1_0630_SMOKE_ONLY' if smoke else 'STAGE15B_SIGNED_PARENT',parent_sha=args.parent_sha,
                schedule=args.schedule_sha,pool=POOL_SHA,host=HOST_SHA,inputs=CACHE_SHA if smoke else 'online',
                frozen=frozen,off=off_sha,updates_full=U,data_steps=num_steps,params_per_trainable_arm=15301,arms=ARMS,
                fixed_col107=True,mutual_consistency=False,one_writeback=True,cap=.015,
                diff_bs=8,diff_chunk=2,clip=1.,ema=.99,peak_lr=1e-4,warmup=25,floor=.1,tf32=False,
                crop=512,rfm=OOF_SHA,msa=MSA_SHA,public_dates=DATES_SHA,query_dates=DATE_SHA,priority=PRIORITY_SHA,torch=str(torch.__version__),
                code={p.name:digest(p) for p in sorted(HERE.glob('*.py'))})
    if rank==0:
        emit(dest/'config.json',config)
        print('READY',config['scope'],'steps',num_steps,'U',U,'init_s',round(perf_counter()-t0,3))
    receipts=[]
    logs={a:[] for a in opt}
    timing=[]
    with provider(smoke,slots,rank) as get:
        for j,step in enumerate(steps[:num_steps]):
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            group=slots[j*8:(j+1)*8]
            scales={a:o.start(group,step) for a,o in opt.items()}
            sample_log=[]
            wait=0.
            for s in group[rank::2]:
                tick=perf_counter()
                sample,cond,info=get(s)
                wait+=perf_counter()-tick
                packed=tr._pack_sdev(sample,cond,s,model.host,device)
                results={}
                for arm in ARMS:
                    result=run_micro(step_fn,model,off if arm=='off' else bridges[arm],arm,s,packed,losses,scales.get(arm,0.))
                    if arm!='off' and s['active']:
                        opt[arm].record(s)
                    results[arm]=result
                sample_log.append(dict(slot=s['slot_idx'],root=s['root'],active=s['active'],cpu=info,arms=results))
                del packed,sample,cond
                print('slot',rank,s['slot_idx'],s['pdb_id'],info['status'],{a:round(v['loss'],7) for a,v in results.items()})
            model.tbm_bridge=off
            torch.cuda.synchronize()
            sync_start=perf_counter()
            for arm,o in opt.items():
                r=o.finish()
                r.update(step=j+1,n=step['n'],cap_hits=o.bridge.cap_hits,block_calls=o.bridge.block_calls)
                if smoke or (j+1)%25==0 or j+1==num_steps:
                    r['after_sha']=agree(o.digest(),arm)
                logs[arm].append(r)
            torch.cuda.synchronize()
            elapsed=perf_counter()-start
            free,total=torch.cuda.mem_get_info()
            metrics=gather(dict(rank=rank,elapsed=elapsed,wait=wait,sync_opt_ema=perf_counter()-sync_start,
                                allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),free=free,total=total,
                                bridge_calls={a:o.bridge.calls for a,o in opt.items()},cap_hits={a:o.bridge.cap_hits for a,o in opt.items()}))
            timing.append(dict(step=j+1,ranks=metrics,slowest=max(m['elapsed'] for m in metrics)))
            both=[s for batch in gather(sample_log) for s in batch]
            receipts.extend(both)
            if smoke:
                paired_summary(receipts)
                require(agree(frozen_digest(model),'host')==frozen and state_hash(off)==off_sha,'step drift')
            if rank==0:
                print('step',step,'timing',timing[-1])
                emit(dest/f"step_{j+1:03d}.json",dict(clock=step,timing=timing[-1],slots=both,
                                                      gradients={a:logs[a][-1] for a in opt}))
    paired=paired_summary(receipts)
    require(agree(frozen_digest(model),'host')==frozen and state_hash(off)==off_sha,'host drift')
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'TF32 drift')
    summary={a:aggregate(log) for a,log in logs.items()}
    for a,o in opt.items():
        require(o.u==steps[num_steps-1]['update'] and any(t.get('preclip',0)>0 for t in logs[a]),'no gradients')
        require(state_hash(o.bridge)!=off_sha and torch.count_nonzero(o.bridge.W0.weight),'no learned bridge update')
    require(state_hash(bridges['zero_geom'])!=state_hash(bridges['true_geom']),'arms never diverged')
    if rank==0:
        dump(dest/'paired.jsonl',paired)
        emit(dest/'sensitivity.json',sensitivity(paired,[r['max_root'] for r in summary.values()]))
        if not smoke:
            for a,o in opt.items():
                torch.save(dict(ema=o.ema,config=config,arm=a,updates=o.u),dest/(a+'_ema.pt'))
        report=dict(status='PASS',scope=config['scope'],steps=num_steps,paired_slots=len(paired),
                    active=sum(t['active'] for t in paired),clock=steps[num_steps-1]['update'],frozen_zero_drift=True,
                    frozen_before=frozen,frozen_after=frozen_digest(model),off_unchanged=True,arm_audit=summary,
                    peak_allocated=max(m['allocated'] for t in timing for m in t['ranks']),
                    peak_reserved=max(m['reserved'] for t in timing for m in t['ranks']),timing=timing,wall=perf_counter()-t0)
        emit(dest/'report.json',report)
        print('PASS',config['scope'],seal(dest))
    dist.barrier()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    branch=parser.add_mutually_exclusive_group(required=True)
    branch.add_argument('--smoke',action='store_true')
    branch.add_argument('--parent',type=Path,help='Explicit signed EMA@3500 only for the later 500-step run')
    parser.add_argument('--parent-sha')
    parser.add_argument('--schedule-sha',required=True)
    parser.add_argument('--name',required=True)
    args=parser.parse_args()
    require(bool(args.parent)==bool(args.parent_sha) and re.fullmatch('[a-zA-Z0-9_]+',args.name),'branch or run name')
    require(not args.parent or args.parent.resolve().is_relative_to(ROOT),'parent location')
    require(os.environ.get('WORLD_SIZE')=='2' and os.environ.get('LOCAL_WORLD_SIZE')=='2' and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1' and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0' and
            os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8' and os.environ.get('PYTHONHASHSEED')=='0','two H800 environment')
    rank=int(os.environ['LOCAL_RANK'])
    require(rank==int(os.environ['RANK']) and rank in (0,1),'rank assignment')
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    require('H800' in torch.cuda.get_device_name(device),'hardware')
    dest=HERE/'runs'/args.name
    require(dest.resolve()==dest,'run escape')
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    try:
        run(args,device,rank,dest)
    finally:
        dist.destroy_process_group()

if __name__=='__main__':
    main()
