"""Independent post-run check of the signed three-step NATIVE smoke receipts."""
from common15b import *
from collections import Counter
import math
import re

def strict(path,manifest='SHA256SUMS'):
    names=[]
    for ln in (path/manifest).read_text().splitlines():
        h,name=ln.split('  ')
        require(re.fullmatch(r'[a-zA-Z0-9_./-]+',name) and (path/name).resolve().is_relative_to(path),'manifest path')
        check(path/name,h)
        names.append(name)
    require(len(names)==len(set(names))>0,'duplicate or empty manifest')
    return digest(path/manifest)

def audit(name):
    cpu_only()
    require(re.fullmatch(r'[a-zA-Z0-9_]+',name),'smoke name')
    root=HERE/'runs'/name
    log=HERE/'logs'
    output=HERE/'paired_audit'/name
    require(root.resolve()==root and not output.exists(),'isolated receipts')
    recorded=strict(root)
    logsha=strict(log,name+'.SHA256SUMS')
    require((log/(name+'.exit')).read_text().strip()=='0','worker exit')
    rep=read(root/'report.json')
    setup=read(root/'config.json')
    scope='NATIVE_V1_0630_SMOKE_ONLY'
    require(setup['scope']==rep['scope']==scope and rep['status']=='PASS' and setup['parent_sha'] is None,'scope')
    require(setup['host']=='e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611' and
            setup['params_per_trainable_arm']==15301 and setup['fixed_col107'] and not setup['mutual_consistency']
            and setup['one_writeback'] and setup['cap']==.015 and not setup['tf32'],'runtime')
    require(setup['ema']==.99 and setup['warmup']==25 and setup['peak_lr']==1e-4 and setup['clip']==1.
            and (setup['diff_bs'],setup['diff_chunk'],setup['crop'])==(8,2,512),'settings')
    require(rep['frozen_before']==rep['frozen_after']==setup['frozen'] and rep['off_unchanged'] and rep['frozen_zero_drift'],'frozen')
    require((rep['steps'],rep['paired_slots'],rep['active'],rep['clock'])==(3,24,5,2),'counters')
    for folder,label in [('pool','pool'),('inputs24','inputs'),('schedule','schedule'),('dates','query_dates'),('dates_priority','priority')]:
        check(HERE/folder/'SHA256SUMS',setup[label])
    for f,h in setup['code'].items():
        require(Path(f).name==f and f.endswith('.py'),'source path')
        check(HERE/f,h)
    slots=list(rows(HERE/'schedule/slots.jsonl'))[:24]
    events=list(rows(HERE/'inputs24/receipts.jsonl'))
    dates=list(rows(HERE/'dates/first24.jsonl'))
    clocks=list(rows(HERE/'schedule/steps.jsonl'))[:3]
    paired=list(rows(root/'paired.jsonl'))
    require(len(slots)==len(events)==len(dates)==len(paired)==24,'slots')
    arms=('off','zero_geom','true_geom')
    previous={}
    mass={a:Counter() for a in arms[1:]}
    dot={a:Counter() for a in arms[1:]}
    summary=[]
    loss_changes=[]
    for j,clock in enumerate(clocks):
        record=read(root/f'step_{j+1:03d}.json')
        require(record['clock']==clock and record['timing']==rep['timing'][j],'clock or timing')
        group=sorted(record['slots'],key=lambda x:x['slot'])
        require([s['slot'] for s in group]==list(range(8*j,8*j+8)),'roster')
        for sample in group:
            i=sample['slot']
            s=slots[i]
            cpu=sample['cpu']
            require(cpu['sha']==s['slot_sha256']==events[i]['sha'] and cpu['input_sha']==events[i]['input_sha'],'cache metadata')
            require(cpu['protein_date']['effective_cutoff']==dates[i]['cutoff'] and
                    cpu['template']['audit']==events[i]['template']['audit'],'template date')
            require(sample['active']==s['active'] and sample['root']==s['root'] and cpu['status']==s['plan']['status'],'route')
            losses={}
            for arm in arms:
                a=sample['arms'][arm]
                require(a['slot_idx']==i and a['n_cycle']==clock['n_cycle'] and a['slot_sha256']==cpu['sha']
                        and a['pdb']==s['pdb_id'] and a['input_sha256']==cpu['input_sha'] and a['msa_rows']==cpu['msa_rows']
                        and a['L']==cpu['length'] and a['prior']==cpu['prior'] and a['rnet2_used']==cpu['rnet'],'pair route')
                use=(arm!='off' and s['active'])
                require(a['tbm_used']==use and a['loss_multiplier']==(round(2/clock['n'],8) if use else 0.),'scale')
                require(all(math.isfinite(a[f]) for f in ('loss','mse','slddt','dist','rg','bond','clash')),'loss')
                losses[arm]=a['loss']
            require(paired[i]['slot']==i and losses==paired[i]['loss'],'paired loss audit')
            if j==0 or not s['active']:
                require(len(set(losses.values()))==1,'bypass or zero-start loss')
            elif len(set(losses.values()))>1:
                loss_changes.append(i)
        details={}
        for arm in arms[1:]:
            g=record['gradients'][arm]
            require(g['update']==clock['update'] and g['n']==clock['n'] and g['skipped']==(not clock['n']),'update')
            if g['skipped']:
                require(g['lr'] is None and g['digest']==g['after_sha']==previous[arm],'empty-step state drift')
            else:
                require(math.isclose(g['lr'],clock['update']*4e-6,rel_tol=1e-10) and g['after_sha']!=previous.get(arm),'LR/live')
                parts=g['per_assembly']
                require([x['slot'] for x in parts]==[s['slot'] for s in group if s['active']],'attribution roster')
                require(math.isclose(sum(x['inner'] for x in parts),g['preclip']**2,rel_tol=1e-6,abs_tol=1e-16),'signed inner product')
                require(math.isclose(sum(x['norm_share'] for x in parts),1.,abs_tol=1e-7),'norm shares')
                for x in parts:
                    require(x['root']==slots[x['slot']]['root'] and x['pdb']==slots[x['slot']]['pdb_id'],'root')
                    mass[arm][x['root']]+=x['norm']
                    dot[arm][x['root']]+=x['inner']
            previous[arm]=g['after_sha']
            details[arm]=dict(norm=g.get('preclip'),lr=g['lr'],grad_check=g.get('reconstruction_error'),state=g['after_sha'])
        require(len(set(previous.values()))==2,'arm states identical')
        summary.append(dict(step=j+1,rank_active=clock['ranks'],clock=clock['update'],slowest_s=record['timing']['slowest'],arms=details))
    for a in arms[1:]:
        totals=rep['arm_audit'][a]
        require(totals['updates']==2 and totals['skips']==1 and set(totals['roots'])==set(mass[a]),'root summary')
        for r,g in totals['roots'].items():
            require(math.isclose(g['inner'],dot[a][r],abs_tol=1e-16) and
                    math.isclose(g['share'],mass[a][r]/sum(mass[a].values()),abs_tol=1e-7),'root share')
    sens=read(root/'sensitivity.json')
    require(sens['decision']=='HOLD_CLOSED_PARENT' and {'1a34','4e8k',*sens['actual_max_gradient_roots']}<=sens['without_each_root'].keys(),'sensitivity')
    report=dict(status='PASS',scope=scope,run_sha=recorded,log_sha=logsha,steps=summary,real_slots=24,forward=72,backward=10,
                trainable_per_arm=15301,off_updates=0,updates_per_bridge=2,empty_no_drift=True,frozen=setup['frozen'],
                peak_allocated_gib=rep['peak_allocated']/2**30,peak_reserved_gib=rep['peak_reserved']/2**30,
                elapsed_s=rep['wall'],changed_losses_after_update=loss_changes,checker=digest(Path(__file__)))
    emit(output/'audit.json',report)
    print(canon(report))
    print('paired audit SHA256SUMS',seal(output))

if __name__=='__main__':
    audit(sys.argv[1])
