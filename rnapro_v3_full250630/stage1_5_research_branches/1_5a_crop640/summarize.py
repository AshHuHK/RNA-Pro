"""Audit fresh runs, compare inputs, recovery and the resource limits agreed before the job."""
from plan import *
import argparse,statistics,subprocess
GiB=2**30
def load(p):
    def reject(x):raise ValueError(x)
    return json.loads(p.read_bytes(),parse_constant=reject)
def read(name):return list(map(json.loads,(A/'data'/name).read_bytes().splitlines()))
def audit(name,mode,sz,partial=False):
    folder=A/'runs'/name
    setup=load(folder/'setup.json');cfg=setup['config']
    budget=load(A/'budget.json')
    check(setup['manifest']['budget']==sha((A/'budget.json').read_bytes())=='988235208802cdf013795a5afd1b15d1b9f83c2f5a669d4c1916c67d794604cc','budget')
    check(cfg['mode']==mode and cfg['crop_size']==cfg['full_max_tokens']==sz and cfg['onehop_size']==512,'mode')
    check(cfg['NON_PRODUCTION_DEBUG'] and not cfg['enable_tbm'] and cfg['diff_bs']==8 and cfg['diff_chunk']==2 and not cfg['tf32'] and cfg['prebuild_tbm_bridge'],'config')
    check(cfg['ema']==.99 and cfg['warmup']==25 and cfg['floor']==.2 and cfg['steps']==500,'clock')
    check(setup['manifest']['inputs']=={str(k):v for k,v in pins.items()},'external pins')
    check(setup['manifest']['tape_sha256']==sha((A/'data/steps.jsonl').read_bytes())=='6133ca376743c737c163ee1ba44c98bc2645f6c27dd7af60f107e7fc669db4d0','tape')
    check(setup['host']=='e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611','native')
    tape={record['step']:record for record in read('steps.jsonl')}
    cpu={(q['step'],q['slot']):q for q in load(A/'data/cpu_probes.json')}
    probes={r['step']:r for r in rows(K/'probes365.jsonl')}
    phases={'initial':list(probes),'warm':list(probes),'restored':list(probes)} if mode=='probes' else {'initial':[1,2,3],'restored':[3]}
    stats=[];seen={};warm_ref='warm' if mode=='probes' else 'initial'
    rates=dict(host=5e-6,new_2d=2.5e-5,rnet2=1.25e-5,tbm=1.e-4)
    for phase,steps in phases.items():
        for j in steps:
            file=folder/f'{phase}_{j:04d}.json'
            if partial and not file.is_file():continue
            doc=load(file);c=doc['check'];m=c['micros'];rr=doc['ranks']
            check(c['frozen'] and not c['tf32'] and c['step']==j and c['ema']==.99 and doc['phase']==phase,'step')
            check(doc['identity']==key(c) and len(rr)==2 and [x['rank'] for x in rr]==[0,1],'digest')
            check(len(m)==len(tape[j]['slots']) and len(m)==8+2*tape[j]['aux_per_rank'],'size')
            if phase=='restored':check(c==seen[(warm_ref,j)],'replay')
            seen[phase,j]=c
            for g,base in rates.items():check(c['applied_lr'][g]==base*(1 if mode=='probes' else lr(j-1)),'LR')
            for item,row in zip(m,tape[j]['slots']):
                q=item['verified']
                for k,r in [('step','step'),('slot','slot_idx'),('pdb','pdb_id'),('rank','rank_owner'),('cycles','n_cycle'),('rfm_route','rfm_route')]:check(q[k]==row[r],(j,k))
                for k,r in [('slot_idx','slot_idx'),('slot_sha256','slot_sha256'),('tag','slot_seed_tag'),('trunk_seed','trunk_seed'),('diff_seed','diff_seed'),('rank','rank_owner')]:check(item[k]==row[r],(j,k))
                check(not item['tbm_used'] and not q['tpl']['violations'] and item['supervised_count']>0 and math.isfinite(item['loss_raw']),'feature')
                check(item['multiplier_raw']==tape[j]['aux_micro_loss_multiplier' if row['stream']=='onehop' else 'main_micro_loss_multiplier'],'multiplier')
                check(item['L']==q['L'] and item['n_atoms']==q['atoms'] and item['msa_rows']==q['nmsa'],'shape')
                if mode=='probes':check(q==cpu[j,q['slot']],('CPU replay',j,q['slot'],[k for k in q if q[k]!=cpu[j,q['slot']][k]]))
                else:check(row['crop'+str(sz)]['ix']==q['ix'],'window')
            score=math.fsum(z['loss_raw']*z['multiplier_raw'] for z in m)/2
            check(score==c['loss'] and all(math.isfinite(v) for v in c['gradients'].values()),'nonfinite')
            v=dict(phase=phase,step=j,n=len(m),n_templates=sum(q['verified']['tpl']['selected_templates_verified'] for q in m),
               probe=probes[j]['pdb'] if mode=='probes' else None,rank_seconds=[t['step_s'] for t in rr],
               max_alloc_GiB=max(t['allocated'] for t in rr)/GiB,max_reserved_GiB=max(t['reserved'] for t in rr)/GiB,
               margin_estimate_GiB=min(t['estimated_min_free'] for t in rr)/GiB,loss=score,
               max_rank={k:max(r[k] for r in rr) for k in ('forward_s','backward_s','fb_s','transfer_s','wait_s','sync_clip_s','adamw_s','ema_s','step_s')})
            stats.append(v)
    if partial:return stats
    done=load(folder/'done.json');resume=load(folder/'resume.json')
    check(done['complete'] and done['NON_PRODUCTION_DEBUG'] and resume['exact'] and resume['replayed_sha256']==resume['live_ema_optimizer_scheduler_sha256'],'completion')
    cp=folder/('checkpoint_0004' if mode=='probes' else 'checkpoint_0002')
    check(sha((cp/'SHA256SUMS').read_bytes())==resume['receipt']['sha256sums_sha256'],'checkpoint')
    check((A/'logs'/f'{name}.exit').read_text().strip()=='0','exit')
    return dict(name=name,stats=stats,boot_s=setup['boot_s'],duration_s=done['total_s'],initial_ema_sha=setup['ema_initial_sha'],
        replay_sha=resume['replayed_sha256'],checkpoint=resume['receipt']['sha256sums_sha256'],restored_s=resume['restored_s'],
        cold_max_s=stats[0]['max_rank']['step_s'],hot_max_s=max(r['max_rank']['step_s'] for r in stats[1:]),
        max_alloc_GiB=max(r['max_alloc_GiB'] for r in stats),max_reserved_GiB=max(r['max_reserved_GiB'] for r in stats),
        margin_estimate_GiB=min(r['margin_estimate_GiB'] for r in stats)),seen
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--probes',default='probes_a');ap.add_argument('--small',default='smoke512_a');ap.add_argument('--large',default='smoke640_a')
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    if args.partial:
        print(audit(args.probes,'probes',640,True)[-1:]);sys_exit=0
    else:
        p,_=audit(args.probes,'probes',640)
        l,x=audit(args.small,'smoke',512);h,y=audit(args.large,'smoke',640)
        check(l['initial_ema_sha']==h['initial_ema_sha']==p['initial_ema_sha'],'same parent')
        for k in x:
            for a,b in zip(x[k]['micros'],y[k]['micros'],strict=True):
                check(all(a[n]==b[n] for n in ('slot_idx','tag','trunk_seed','diff_seed','n_cycle','multiplier_raw','pdb','rank','stream','req_rna_msa')),'arm mismatch')
                if a['stream']=='onehop' or a['verified']['ix']==b['verified']['ix']:
                    check(a['input_sha256']==b['input_sha256'],'paired same crop')
        budget=load(A/'budget.json')
        cases=[p,l,h]
        # Use paired steps 2 and 3 only. The two strata have weights 312/500 and 188/500.
        def eta(r):
            a,b=r['stats'][1:3]
            return (312*a['max_rank']['step_s']+188*b['max_rank']['step_s'])/3600
        etas=[eta(l),eta(h)]
        limits=dict(margin=all(r['margin_estimate_GiB']>=budget['min_available_GiB'] for r in cases),
            cold_latency=all(r['cold_max_s']<=budget['max_cold_sec_including_prefetch'] for r in cases),
            hot_latency=all(r['hot_max_s']<=budget['max_hot_sec_per_step'] for r in cases),
            paired_seconds=all(a['max_rank']['step_s']+b['max_rank']['step_s']<=budget['max_hot_pair_sec'] for a,b in zip(l['stats'][1:3],h['stats'][1:3])),
            slowdown=etas[1]<=budget['max_relative_hot_640_to_512_on_smoke']*etas[0],
            pair_hours=sum(etas)<=budget['max_projected_pair_hours'])
        out=dict(scope='Engineering only, V1-0630 native placeholders. No trained parent or quality claims.',production_authorized=False,
            verdict='640_ENGINEERING_FEASIBLE' if all(limits.values()) else 'KEEP_512',gates=limits,limits=budget,
            zero_oom_on_completed_runs=True,exact_resume=True,probe_runs=p,smoke512=l,smoke640=h,
            eta_hours=dict(arm512=etas[0],arm640=etas[1],both_sequential=sum(etas),stress_scenario_640=500*p['hot_max_s']/3600),
            eta_caveat='Rough projection only from two non-startup steps per arm weighted by the actual auxiliary schedule. Excludes initialization and checkpoint overhead. Stress scenario repeats the slowest non-initial pressure measurement. Neither estimate is a statistical bound.',
            memory_caveat='Free memory margin estimated from device free memory at boundaries and allocator peak reserve. Not continuous device telemetry.')
        text=json.dumps(out,allow_nan=False,indent=2,sort_keys=True)+'\n'
        path=A/'probes640_report.json'
        if path.exists():check(path.read_text()==text,'immutable report')
        else:path.write_text(text)
        print(out['verdict'],limits,out['eta_hours'])
