"""Replay a finished, signed three-step run on CPU using its two saved AdamW states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
from collections import defaultdict
import inspect,resource
import torch
from torch.optim.adam import _multi_tensor_adam
from ddp_resume_state import state_sha256
O=Z/'coverage'
DRY=Z/'dry01'
SEALED='f36213daeb4dea8730fdaf80cc25d4b508a9e320aa1fdef303e7d76265d0d583'
INIT='5516fb68c7769eda99a2034cf1a6e78399b461f028b503517f1d244e19af2a96'
HOST_FILE=PT/'checkpoint'/(HOST+'.pt')
SOURCE_HASH={
 H/'shared_code/ddp_resume_state.py':'d9546811da7fb63cd0cc6d182f269a36930560370eaf75ae5fcb5612451361af',
 P/'train_rnapro_v3_full250630_ddp.py':'ce4e9a28ab306634e3ff5a52a0dc33ff14597231d9b42d99f016ae0ae6dec66a',
 P/'unified_model_v3_j2.py':PINS[P/'unified_model_v3_j2.py']}
def pinned(d,sums):
    check(sha(d/'SHA256SUMS')==sums,'unauthenticated seal')
    return {name:pin for pin,name in (line.split('  ',1)for line in (d/'SHA256SUMS').read_text().splitlines())}
def raw(pt):
    return torch.load(pt,map_location='cpu',weights_only=True,mmap=True)
def read(p):return json.loads(p.read_text())
def count(x):return int(x.count_nonzero())
def bits(a,b):return a.view(torch.int32)!=b.view(torch.int32)
def maxabs(x):return float(x.abs().max())
def row_for(k,i,h,c2,c3):
    w0=h[k];w2=c2['live'][k];w3=c3['live'][k]
    e2=c2['ema'][k];e3=c3['ema'][k]
    s2=c2['optimizer']['state'].get(i);s3=c3['optimizer']['state'].get(i)
    active=s3 is not None
    check(active==(s2 is not None)==(k not in {'lower_bins','upper_bins'}),'activity')
    values=[w0,w2,w3,e2,e3]
    if active:
        m2,v2=s2['exp_avg'],s2['exp_avg_sq'];m3,v3=s3['exp_avg'],s3['exp_avg_sq']
        check(int(s2['step'])==2 and int(s3['step'])==3 and (v2>=0).all() and (v3>=0).all(),'moments')
        values.extend((m2,v2,m3,v3))
    else:
        m2=v2=m3=v3=torch.zeros_like(w3)
    for a in values:check(a.shape==w0.shape and a.dtype==torch.float32 and torch.isfinite(a).all(),'FP32')
    wd=c3['optimizer']['param_groups'][0]['weight_decay']
    beta1,beta2=c3['optimizer']['param_groups'][0]['betas']
    eps=c3['optimizer']['param_groups'][0]['eps']
    lr3=c3['optimizer']['param_groups'][0]['lr']
    step_size=-lr3/(1-beta1**3)
    # The 3rd-step update is determined by the 3rd-step moments and the preceding live state.
    decay=w2*(1-lr3*wd)
    # Explicit nearest FP32 root, bias division and element quotient. One final
    # rounding after the fused multiply-add. The CPU addcdiv shortcut can
    # multiply by tiny step_size first and underflow. See replay_order.py.
    correction=float(torch.tensor(math.sqrt(1-beta2**3),dtype=torch.float32))
    root=v3.double().sqrt().float()
    denom=(root.double()/correction).float()+eps
    quotient=(m3.double()/denom.double()).float()
    factor=float(torch.tensor(step_size,dtype=torch.float32))
    predicted=(decay.double()+quotient.double()*factor).float()
    step_ema=torch.lerp(e2,w3,.015)
    # No raw gradients are stored. Compare against the zero-gradient moment evolution
    # and reconstruct the last clipped gradient in high precision from the two moments.
    m_zero=torch.lerp(m2,torch.zeros_like(m2),1-beta1)
    v_zero=v2*beta2
    g3=(m3.double()-beta1*m2.double())/(1-beta1)
    nonzero=((m3!=m_zero)|(v3!=v_zero))
    g3[~nonzero]=0.
    g3strong=(m3!=0)&(m2==0)
    # A zero observed change with nonzero m3 is testable against the spacing
    # of the adjacent representable float in the actual direction of motion.
    nominal=step_size*m3.double()/(v3.double().sqrt()/math.sqrt(1-beta2**3)+eps)
    neighbor=torch.nextafter(w2,torch.where(nominal>0,torch.inf,-torch.inf))
    half_ulp=(neighbor.double()-w2.double()).abs()/2
    tiny=w0.abs()<1e-30
    delta=bits(w0,w3);d2=bits(w0,w2);d3=bits(w2,w3);emd=bits(w0,e3)
    m3nz=m3!=0;v3nz=v3!=0
    hist=(m2!=0)|(v2!=0)|m3nz|v3nz
    nohist=~hist
    evidence=hist|delta|d2|emd|bits(w0,e2)
    last_m_unmoved=m3nz & ~d3
    whole=list(k.split('.'))
    part=whole[3] if k.startswith('pairformer_stack.') else whole[0]
    unit='B'+whole[2]+'.'+part if k.startswith('pairformer_stack.') else part
    metrics=dict(n=w0.numel(),grad_registered=w0.numel() if active else 0,no_gradient=0 if active else w0.numel(),
       g3_zero_m2_zero_m3=count((m2==0)&(m3==0)) if active else 0,
       original_below_1e35_neg=count(w0.abs()<1e-35),original_below_1e36_neg=count(w0.abs()<1e-36),
       original_near_5e37_neg=count((w0.abs()>=4.e-37)&(w0.abs()<7.e-37)),
       original_exact_zero=count(w0==0),tiny_native=count(tiny),tiny_changed=count(tiny&delta),
       nontiny_changed=count(~tiny&delta),nontiny_unchanged=count(~tiny&~delta),
       changed02=count(d2),changed23=count(d3),changed03=count(delta),numeric_changed03=count(w3!=w0),ema_changed03=count(emd),
       live_changed_ema_not=count(delta&~emd),m2_nz=count(m2),v2_nz=count(v2),m3_nz=count(m3nz),v3_nz=count(v3nz),
       m3_nonzero_v3_zero=count(m3nz&~v3nz),m3_nonzero_v3_zero_changed=count(m3nz&~v3nz&delta),
       moment_ever_detected=count(hist),evidence_ever_detected=count(evidence),
       moment_seen_live_unchanged=count(hist&~delta),moment_seen_live_changed=count(hist&delta),
       no_moment_live_changed=count(nohist&delta),
       no_moment_live_changed_already_at_step2=count(nohist&delta&d2),
       no_moment_live_changed_tiny=count(nohist&delta&tiny),
       no_moment_live_changed_moved23=count(nohist&delta&d3),
       m3_nonzero_v3_zero_changed23=count(m3nz&~v3nz&d3),
       step3_signal_absent_est=count(~nonzero) if active else 0,
       step3_fresh_activity=count(nonzero&(m2==0)),
       step3_changed_without_fresh_signal=count(d3&~nonzero),
       zero_start_changed=count((w0==0)&delta),
       no_moment_live_unchanged_active=count(nohist&~delta) if active else 0,
       active_no_detectable_signal=count(~evidence) if active else 0,
       tiny_no_detectable_signal=count(~evidence&tiny) if active else 0,
       g3_nonzero_est=count(nonzero),g3_nonzero_m2_zero=count(g3strong),
       g3_m2_nonzero_no_new_signal=count((m2!=0)&~nonzero),step3_nonzero_m_no_live_change=count(last_m_unmoved),
       step3_nonzero_m_below_half_ulp_no_live_change=count(last_m_unmoved&(nominal.abs()<=half_ulp)),
       step3_zero_m_live_changed=count((m3==0)&d3),step3_nominal_below_half_ulp_changed=count(d3&(nominal.abs()<=half_ulp)),
       wd_only_changed23=count(bits(decay,w2)),adam_replay_bit_diff=count(bits(predicted,w3)),
       adam_replay_change_mask_diff=count(bits(w2,predicted)!=d3),ema_replay_bit_diff=count(bits(step_ema,e3)),
       estimated_g3_square_sum=float((g3*g3).sum()),m3_square_sum=float(m3.double().square().sum()),
       v3_sum=float(v3.double().sum()))
    ext=dict(native_abs_max=maxabs(w0),native_abs_min=float(w0.abs().min()),live_abs_max=maxabs(w3),
       native_to_live_abs_max=maxabs(w3-w0),step3_delta_abs_max=maxabs(w3-w2),
       m3_abs_max=maxabs(m3),v3_abs_max=maxabs(v3),estimated_g3_abs_max=maxabs(g3),
       adam_replay_abs_max=maxabs(predicted-w3),ema_replay_abs_max=maxabs(step_ema-e3))
    extra={}
    if part in ('linear_no_bias_s1','linear_no_bias_s2'):
        extra=dict(n_columns=w0.shape[1],all_rows_signal=count(evidence.all(dim=0)),no_rows_signal=count(~evidence.any(dim=0)),
            partially_active_columns=count(evidence.any(dim=0)&~evidence.all(dim=0)))
    return dict(name=k,index=i,shape=list(w0.shape),active=active,unit=unit,part=part,metrics=metrics,extrema=ext,extra=extra)
def combine(rr):
    m={k:sum(t['metrics'][k] for t in rr) for k in rr[0]['metrics']}
    m.update(n_tensors=len(rr),active_tensors=sum(r['active']for r in rr),
       tensors_changed=sum(r['metrics']['changed03']>0 for r in rr),
       tensors_m_nonzero=sum(r['metrics']['m3_nz']>0 for r in rr),
       tensors_v_nonzero=sum(r['metrics']['v3_nz']>0 for r in rr),
       tensors_detectable_g3=sum(r['metrics']['g3_nonzero_est']>0 for r in rr),
       tensors_active_silent=sum(r['active'] and r['metrics']['evidence_ever_detected']==0 for r in rr),
       tensors_entirely_tiny=sum(r['metrics']['tiny_native']==r['metrics']['n']for r in rr),
       estimated_g3_l2=math.sqrt(m['estimated_g3_square_sum']),m3_l2=math.sqrt(m['m3_square_sum']))
    for e in ['native_abs_max','native_to_live_abs_max','adam_replay_abs_max','ema_replay_abs_max']:
        m[e]=max(r['extrema'][e]for r in rr)
    return m
def group(rows,label):
    data=defaultdict(list)
    for r in rows:data[r[label]].append(r)
    return {k:combine(v)for k,v in data.items()}
def run():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized() and Path.cwd()==O,'CPU scope')
    torch.set_num_threads(1);os.nice(8)
    dry=pinned(DRY,SEALED);src=pinned(Z,INIT)
    for key,pin in dry.items():check((DRY/key).resolve().parent==DRY and sha(DRY/key)==pin,'changed evidence')
    for p,h in SOURCE_HASH.items():check(sha(p)==h,str(p))
    check(sha(HOST_FILE)==HOST_SHA,'native checkpoint')
    report=read(DRY/'report.json')
    c2=raw(DRY/'head_0002.pt');c3=raw(DRY/'head_0003.pt')
    check(c2['generator']==c3['generator']==report['generator'] and c3['generator']['host_sha']==HOST_SHA,'host identity')
    for ck,t in [(c2,2),(c3,3)]:
        for p,h in ck['sources'].items():check(src[p]==h==sha(Z/p),'runtime source')
        check(ck['torch_version']==str(torch.__version__) and ck['step']==t,'torch version and cursor')
        for src_name,tag in [('optimizer','opt_sha'),('live','live_sha'),('ema','head_sha')]:
            check(state_sha256(ck[src_name])==ck[tag],'payload digest')
        check(ck['reports']==[read(DRY/f'step_{i:04d}.json')for i in range(1,t+1)],'step evidence')
        g=ck['optimizer']['param_groups'][0]
        check(g['lr']==lr(t) and g['betas']==(.9,.999) and g['eps']==1e-8 and g['weight_decay']==1.e-4
            and g['decoupled_weight_decay'] and not g['amsgrad'] and not g['fused'] and not g['capturable'],'AdamW configuration')
        check(g['params']==list(range(248)) and len(ck['optimizer']['state'])==246,'optimizer extent')
    init=raw(HOST_FILE)['model']
    h={k.split('confidence_head.')[1]:v for k,v in init.items() if 'confidence_head.' in k}
    check(state_sha256(h)==c3['generator']['native_head'],'native head')
    check(list(h)==list(c2['live'])==list(c3['live'])==list(c2['ema'])==list(c3['ema']),'order')
    for t,item in enumerate(c3['reports'],1):
        check(item['n_gradient']==12901888 and item['grad_absent']==['lower_bins','upper_bins'] and not item['active_on_one_rank'],'activity history')
        check(item['lr_applied']==lr(t) and item['ema_decay']==.985,'lr and EMA')
    rows=[row_for(k,i,h,c2,c3) for i,k in enumerate(h)]
    check({r['name']:r['metrics']['numeric_changed03']for r in rows}==report['changed_counts'],'changed counts')
    total=combine(rows);by_part=group(rows,'part');by_unit=group(rows,'unit')
    check(total['adam_replay_bit_diff']==total['ema_replay_bit_diff']==total['adam_replay_change_mask_diff']==0,'final step replay')
    check(total['changed03']+total['moment_seen_live_unchanged']+total['active_no_detectable_signal']+total['no_gradient']==total['n'],'partition')
    check(total['changed23']==total['m3_nz']-total['step3_nonzero_m_below_half_ulp_no_live_change'],'last step rounding')
    check(total['changed03']==total['numeric_changed03']==report['exact_changed_elements'] and total['tensors_changed']==report['updated_tensors'],'bitwise proof')
    lrs=[z['lr_applied'] for z in c3['reports']]
    wd=[dict(t=t,lr=a,mathematical_multiplier=1-a*1.e-4,fp32_multiplier=float(torch.tensor(1-a*1.e-4,dtype=torch.float32))) for t,a in enumerate(lrs,1)]
    check(all(x['fp32_multiplier']==1 for x in wd) and total['wd_only_changed23']==0,'decay')
    check(not torch.cuda.is_initialized(),'unexpected CUDA')
    emit(O/'tensors.json',rows)
    emit(O/'layers.json',by_unit)
    acc=dict(dry01=SEALED,implementation=INIT,dry01_files=dry,native_checkpoint=str(HOST_FILE),native_sha256=HOST_SHA,
             native_head_sha256=state_sha256(h),optimizer_impl_sha=digest(inspect.getsource(_multi_tensor_adam).encode()),
             torch=str(torch.__version__),input_sources={str(k):v for k,v in SOURCE_HASH.items()},
             counts=total,groups=by_part,weight_decay=wd,observed_grad_norm_after=c3['reports'][-1]['grad_norm_after'],
             peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             contract_files={k:src[k]for k in ['contract.py','engine.py','train_stage15c_confidence_c1.py','recovery.py']},
             method=['For exact final-step CPU reconstruction, round FP32 after each sqrt and divide, emulate a final fused multiply-add using a double intermediate then round to FP32. See order.json for alternatives.',
             'Raw gradients were not saved. Estimate step 3 from moments after steps 2 and 3. Numerical detection compares both moments against a zero-gradient update.',
             'tiny_native means abs(original FP32 weight) < 1e-30. An audit threshold only, no weights modified.',
             'Active means a gradient tensor is present and AdamW state was materialized. Zero observed moments need not imply mathematically exact zero gradient.',
             'changed03 counts bit differences from native to step 3. changed23 counts bit differences from step 2 to 3. Absolute values use FP32 except inferred gradients and ULP comparisons.'])
    emit(O/'coverage.json',acc)
    print(canon(total))
    for key,r in by_part.items():
        print(key,*[r[k]for k in ['n','tiny_native','changed03','m3_nz','v3_nz','g3_nonzero_est','tensors_changed','n_tensors','tensors_active_silent']])
    print('RSS',acc['peak_RSS_KiB'])
if __name__=='__main__':run()
