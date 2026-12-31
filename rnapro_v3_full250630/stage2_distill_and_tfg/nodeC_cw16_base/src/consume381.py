"""W14c student and CPU worker admission, deterministic policy and input receipts."""
from __future__ import annotations
import os,sys,re,hashlib,math,json,datetime as dt
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent.parent
forbidden=re.compile(r'(?:d[_-]?2025h2|2025h2|[/_]e[=_-]?2026(?:[/_.-]|$)|sealed[_-]?71|lockbox|mc[_-]?blindtest|rfam[\s_/-]*15[._]1|sharc|tb[_-]?seq|banned|ban_future|banlist|ban_list|exclusion_ids|/rfm_v4_full_export/|/rfm_v4_runs/full/|/perchain_rna_tbm_v2/)',re.I)
def blocked(path):
    return forbidden.search(path) or forbidden.search(os.path.realpath(path))
def touch(path,write=False):
    if not isinstance(path,(bytes,str,os.PathLike)):return
    p=os.fsdecode(path)
    if blocked(p): raise PermissionError('out-of-scope input denied before read')
    if write:
        if p=='/dev/null' or p.startswith(('/dev/nvidia','/dev/shm/','/dev/pts/')):return
        real=Path(p).resolve()
        if not real.is_relative_to(ROOT):
            raise PermissionError('write outside debug area: '+str(real))
def guard(event,args):
    if event=='open':
        touch(args[0], bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
    elif event in ('os.remove','os.rmdir','os.mkdir','os.truncate','os.chmod','os.utime'): touch(args[0],True)
    elif event=='os.rename': touch(args[0],True); touch(args[1],True)
    elif event in ('os.listdir','os.scandir'): touch(args[0])
sys.addaudithook(guard)

import stage2_s2fix369_core as core
import w14c_authority as authz
import numpy as np
need=authz.require
checked=authz.verified
PRE=authz.PRE
HIST=authz.V/'sched_v3_cli_smoke'
DBG=core.DEBUG_MARKER
RT=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
CUTOFF=dt.date.fromisoformat(core.GLOBAL_CUTOFF_DATE)
DATE_SHA='8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142'
WEIGHTS=dict(real_pdb=1.,rfam15=.7,tier1_tfg=.8,onehop=.5)
DIST=('rfam15','tier1_tfg')
digest=core.canonical_json_sha256

def day(value):
    d=dt.date.fromisoformat(value)
    need(d.isoformat()==value and d<=CUTOFF,'public date')
    return d

def resolve_plan(sl,cfg):
    need(cfg.get('enable_rna_msa') is True,'global_off not authorized')
    sk=sl.get('source_kind')
    need(sk in WEIGHTS,'source_kind')
    force=sl.get('force_rna_msa')
    need(force is None or force is True,'unsigned force_rna_msa')
    if sk=='onehop':
        need(force is None,'onehop force_rna_msa')
        out=(False,'onehop_rna_off')
    elif sl.get('msa_off_approved') is True:
        need(sk=='tier1_tfg' and sl.get('msa_off_approval_sha256')==authz.OFF and force is None,'msa_off_approval_sha256')
        off=core.strict_json_loads(checked(authz.V/(PRE+'tfg_msa_off_approval.json'),authz.OFF))
        need(off['scope']==sk and off[DBG] is True and off['msa_off_authorized'] is True and sl['rna_msa_chains']==[],'OFF scope')
        out=(False,'signed_msa_off')
    else:
        need(sl.get('msa_off_approved',False) is False and sl.get('msa_off_approval_sha256') in ('',None),'unauthorized MSA policy')
        if sk in DIST:
            chains=sl.get('rna_msa_chains')
            need(isinstance(chains,list) and len(chains)==sl.get('n_rna_chains') and len(chains)>0,'missing signed rna_msa_chains')
            for i,ch in enumerate(chains):
                need(core.require_int(ch.get('chain_idx'),lo=0,name='chain_idx')==i,'MSA chain order')
                for k in ('seq_sha256','a3m_sha256'):
                    core.require_hex64(ch.get(k),name=k)
                p=Path(ch['a3m_path'])
                root=(core.W4_DIR/'rfam15_a3m' if sk=='rfam15' else authz.W15.parent/'a3m')
                need(p.parent==root and p.resolve()==p and p.suffix=='.a3m','unapproved chain path')
            out=(force,'distilled_signed_a3m')
        else:
            out=(force,'rna_msa_sequence357')
    need(sl['msa_source']==out[1],'msa_source')
    return out

def slot_checks(s,cfg):
    sk=s['source_kind']
    need(sk in WEIGHTS,'source_kind')
    aux=sk=='onehop'
    need(s['stream']==('onehop' if aux else 'main') and (s['domain']=='ONEHOP_RBP')==aux,'slot stream')
    for key in ('source_weight','conf_weight'):
        val=core.require_real(s[key],0.,1.,name=key)
        need(val.hex()==s[key+'_hex'] and (val>0 or key=='conf_weight'),key+' hex')
    need(float(s['source_weight']).hex()==WEIGHTS[sk].hex(),'source_weight by source_kind')
    need(sk in DIST or s['conf_weight']==1.,'real confidence')
    core.require_hex64(s['pkl_sha256'],name='pkl_sha256')
    day(s['release_date'])
    pid=s['pdb_id']
    key='tier1_'+s['source_hint_id'].lower() if sk=='tier1_tfg' else ('OFF' if aux else pid)
    need(s['rfm_key']==key,'rfm_key mismatch')
    route=s['rfm_route']
    if sk in DIST:
        need(s['domain']=='RNA' and pid.startswith('rfam15_' if sk=='rfam15' else 'tfg_'+s['source_hint_id'].lower()+'_'),'distilled identity')
        layout=core.require_int(s['layout_len'],lo=1,name='layout_len')
        need((route,s['rfm_view'],layout)==core.classify_rfm_route_and_view([layout]),'distilled layout')
    elif aux:
        need(route=='OFF' and s['rfm_view']=='OFF','onehop route')
    else:
        need(route=='OFF' or route=='fold'+str(s['fold']),'OOF route')
    resolve_plan(s,cfg)
    tag='rnapro_v3_stage2_s2fix369_2|STAGE2_DEBUG_SMOKE|'+('aux' if aux else 'slot')+str(s['slot_idx'])+'|'+pid
    need(s['slot_seed_tag']==tag,'slot_seed_tag')
    for k in ('trunk','diff'):
        need(s[k+'_seed']==int.from_bytes(hashlib.sha256((tag+'|'+k).encode()).digest()[:4],'little'),k+'_seed')

def verify_schedule(obj,src,steps,shas,authority):
    stats=obj['stats']
    main,aux=obj['slots'],obj['onehop_slots']
    all_slots=main+aux
    need(all(x.get(DBG) is True for x in (obj,src,stats)),'debug-only schedule')
    need(src['stage']=='STAGE2_DEBUG_SMOKE' and src['seed']==20261231 and src['global_cutoff_date']==core.GLOBAL_CUTOFF_DATE,'source policy')
    prov=src['real_pdb_provenance']
    for k in ('order','schedule','sorted','source','sha256sums'):
        need(prov['freeze_'+k+'_sha256']==getattr(core,'FREEZE02_'+k.upper()+'_SHA'),'freeze_'+k+'_sha256')
    need(prov['verified_pkl_bytes'] is True and prov['freeze_dir']==str(core.FREEZE02_DIR),'freeze02 policy')
    need(digest(src)==digest(stats['source']),'embedded source')
    need(stats['source_weights']==WEIGHTS and stats['source_weights_hex']=={k:v.hex() for k,v in WEIGHTS.items()},'source_weights')
    need(list(steps)==list(range(1,len(steps)+1)),'step_order')
    nm=stats['main_per_rank']
    nw=stats['world_size']
    need(nw==2 and len(main)==len(steps)*nm*nw,'main slot count')
    need((len(main),len(aux),len(all_slots))==(stats['n_main_slots'],stats['n_onehop_slots'],stats['n_total_slots']),'schedule cardinality')
    for row in steps.values():
        need(row['main_per_rank']==nm and row['n_cycle'] in (2,3,4),'step counts/n_cycle')
    for i,s in enumerate(all_slots):
        need(i==s['slot_idx'],'contiguous slot_idx')
        slot_checks(s,dict(enable_rna_msa=True))
        is_aux=i>=len(main)
        need(is_aux==(s['stream']=='onehop')==(s['local_mi']==nm),'main/onehop stream')
        mi=nw*nm+s['rank_owner'] if is_aux else s['rank_owner']*nm+s['local_mi']
        need(s['mi']==mi and (is_aux or i==(s['step']-1)*nw*nm+mi),'mi order')
        need(s['n_cycle']==steps[s['step']]['n_cycle'],'slot n_cycle')
    naux=0
    for st,row in steps.items():
        ss=[s for s in all_slots if s['step']==st]
        need(row['source_counts']==dict(Counter(x['source_kind'] for x in ss)),'step source_counts')
        for s in ss:
            if s['stream']=='onehop':
                need(s['slot_idx']==len(main)+naux,'aux order')
                naux+=1
        total=math.fsum(s['slot_loss_multiplier_raw'] for s in ss)
        need(float(row['slot_loss_multiplier_sum_raw']).hex()==total.hex()==row['slot_loss_multiplier_sum_hex'],'step multiplier sum')
    counts=Counter(s['source_kind'] for s in all_slots)
    need(stats['source_counts']==dict(counts) and stats['actual_ratios_display']=={k:round(v/len(all_slots),5) for k,v in counts.items()},'schedule source mix')
    need(stats['tfg_tier_counts']==dict(Counter(s['tfg_tier'] for s in main if s['source_kind']=='tier1_tfg')),'tier counts')
    if authority is None or authority.get('profile')=='legacy':
        need(authority is None or digest(authority)==digest(authz.legacy()),'historical profile')
        need(shas==authz.LEGACY,'historical three-file authority')
    else:
        need(digest(authority)==digest(authz.step2()) and src['authority_sha256']==authority['authority_sha256'],'student authority')
        check_envelope(obj)
        from build_stage2_mixed_schedule_v3 import replay_schedule
        proper=replay_schedule(authority,stats,src)
        need(digest([main,aux,list(steps.values())])==digest(list(proper)),'independent ordered schedule replay')
    return True

def check_envelope(obj):
    need(obj['contract_version']==core.CONTRACT_VERSION and obj['package_edition']==core.PACKAGE_EDITION
         and obj['schedule_version']=='rnapro_v3_stage2_mixed_s2fix369_2' and obj[DBG] is True,'schedule version')
    need(set(obj)=={'contract_version','package_edition','schedule_version',DBG,'stats','slots','onehop_slots'},'schedule schema')

def worker_binding(schedule_dir,verified,auth):
    shas=verified[4]
    return dict(schedule_dir=str(schedule_dir),authority_sha256=auth['authority_sha256'],
                schedule=shas['tape_sha256'],source=shas['source_sha256'],steps=shas['steps_sha256'])

def authorized_slots(cfg):
    binding=cfg.get('student_schedule')
    if binding is None:
        auth=authz.legacy()
        obj=core.strict_json_loads(checked(HIST/(PRE+'stage2_schedule.json'),authz.LEGACY['schedule']))
        for k,suffix in [('steps','stage2_steps.jsonl'),('source','source.json')]:
            checked(HIST/(PRE+suffix),authz.LEGACY[k])
    else:
        auth=authz.step2()
        need(binding['authority_sha256']==auth['authority_sha256'],'worker authority')
        from build_stage2_mixed_schedule_v3 import replay_schedule_for_worker
        root=Path(binding['schedule_dir'])
        authz.output_dir(root)
        obj=core.strict_json_loads(checked(root/(PRE+'stage2_schedule.json'),binding['schedule']))
        src=core.strict_json_loads(checked(root/(PRE+'source.json'),binding['source']))
        steps=[core.strict_json_loads(l) for l in checked(root/(PRE+'stage2_steps.jsonl'),binding['steps']).splitlines()]
        check_envelope(obj)
        need(obj['stats']['source_json_sha256']==binding['source'],'worker source document')
        expected=replay_schedule_for_worker(auth,obj['stats'],src)
        need(digest(list(expected))==digest([obj['slots'],obj['onehop_slots'],steps]),'worker independent replay')
    return auth,{x['slot_idx']:digest(x) for x in obj['slots']+obj['onehop_slots']},teacher_rows(obj,auth)

def check_cfg(cfg):
    for k in ('enable_rna_msa','use_rfm','use_rnet2','rnp_interface_safe_crop'):
        need(cfg.get(k) is True,'global_off '+k)
    need(not cfg.get('allow_custom_rna_msa_index') and not cfg.get('enable_tbm'),'unapproved worker options')
    for key in ('rna_msa_drop_prob','rfm_drop_prob','rfm_corrupt_prob','rnet2_drop_prob'):
        core.require_real(cfg[key],0.,1.,name=key)
    for k,p,sha in [('rna_msa_index_json',core.PHASE0/'stage0_shards/rna_msa_sequence357.json',core.EXPECTED_MSA357_SHA256),
                    ('rfm_oof_bindings',core.OOF6107_BINDINGS_PATH,core.EXPECTED_OOF6107_BINDINGS_SHA256),
                    ('folds_jsonl',core.FREEZE02_DIR/'folds.jsonl',core.FREEZE02_FOLDS_SHA),
                    ('rfm_stage2_full_bindings',core.DEFAULT_W12_BINDINGS_PATH,core.EXPECTED_W12_BINDINGS_SHA256)]:
        need(Path(cfg[k])==p,'unapproved path '+k)
        checked(p,sha)
    need(list(map(str,cfg['rnet2_search_dirs']))==list(core.PINNED_RNET2_DIR_ANCHORS),'RNet2 sources')
    need(cfg.get('expected_rfm_stage2_bindings_sha256',core.EXPECTED_W12_BINDINGS_SHA256)==core.EXPECTED_W12_BINDINGS_SHA256,'W12 digest')
class PublicDates:
    """Implements membership in the complement without enumerating anything outside the allowed set."""
    def __init__(self,tf=None):
        from p2_assembly_dataset import _parse_strict_iso_date
        table=json.loads(checked(RT/'common/release_date_cache.json',DATE_SHA))
        self.ok={}
        for k,v in table.items():
            rd=_parse_strict_iso_date(v.get('release_date','') if isinstance(v,dict) else v)
            if rd is not None and rd<=CUTOFF:self.ok[k.strip().lower()]=rd
        need(self.ok,'empty public allow-list')
        if tf is not None:
            need(tf.global_cutoff_date_only==CUTOFF,'template date change')
            need({k:v for k,v in tf._release_dates_parsed.items() if v<=CUTOFF}==self.ok,'template date cache mismatch')
    def __contains__(self,pid):return str(pid).lower() not in self.ok
def audit_templates(records,sl,gate,pkl_date):
    q=sl['pdb_id'].lower()
    rd=dt.date.fromisoformat(sl['release_date'])
    need(rd<=CUTOFF,'out of range query')
    # Signed replay and PKL dates may differ. Use the earlier date, never a later cutoff.
    query_date=min(gate.ok.get(q,rd),rd,day(pkl_date) if sl['source_kind'] not in DIST else rd)
    limit=min(min(rd,query_date)-dt.timedelta(days=60),CUTOFF)
    if sl['source_kind'] in ['rfam15','tier1_tfg']: need(not records,'unexpected protein template on distilled RNA')
    n=0
    for r in records:
        actual=dt.date.fromisoformat(r['query_release_date'])
        need(str(r['pdb_id']).lower()==q and actual==query_date and actual<=rd,'unapproved template query')
        need(r['cutoff']==limit.isoformat(),'template cutoff mismatch')
        need(r['n_selected']==len(r['selected_templates']),'template count mismatch')
        for t in r['selected_templates']:
            k=t['pdb'].lower()
            need(k!=q and k in gate.ok and gate.ok[k].isoformat()==t['release_date'] and gate.ok[k]<=limit,'unapproved template')
            n+=1
    return {'policy':'public_dates_Q-60d_no_self','pkl_release_date':pkl_date,'date_sha256':DATE_SHA,'checked_chains':len(records),
            'checked_templates':n,'query_date':query_date.isoformat(),'schedule_date':rd.isoformat(),'date_limit':limit.isoformat(),'violations':0}

def raw_grad_norms(fn,groups,world_size,device):
    """Record the existing clip call's native return, without changing its inputs or outputs."""
    import torch
    original=torch.nn.utils.clip_grad_norm_
    norms=[]
    def observed(*args,**kwargs):
        out=original(*args,**kwargs)
        norms.append(float(out.item()))
        return out
    try:
        torch.nn.utils.clip_grad_norm_=observed
        stats=fn(groups,world_size=world_size,device=device)
    finally:
        torch.nn.utils.clip_grad_norm_=original
    raw={}
    for key,parameters,_ in groups:
        value=norms.pop(0) if stats['n_'+key+'_part'] else 0.
        need(math.isfinite(value) and round(value,5)==stats['gn_'+key+'_pre'],'nonfinite or unmatched clip norm')
        raw[key]=value.hex()
    need(not norms,'unmapped norm')
    return stats,raw

def public_bio(bio,sl,gate):
    need(str(bio['pdb_id']).lower()==sl['pdb_id'].lower(),'PKL identity')
    scheduled=day(sl['release_date'])
    original=str(bio.get('release_date',''))[:10]
    actual=day(original) if sl['source_kind'] not in DIST else scheduled
    query=min(scheduled,actual,gate.ok.get(sl['pdb_id'].lower(),scheduled))
    return dict(bio,release_date=query.isoformat()),original

def rnet_capture(provider, *args, **kwargs):
    """Only record chains touched by this crop, including cache hits."""
    reads={}
    load=provider._load_chain
    def observe(seq):
        arr=load(seq)
        reads[seq]=arr
        return arr
    provider._load_chain=observe
    try:
        out=provider.build_rnet2_cond(*args,**kwargs)
    finally:
        provider._load_chain=load
    items=[]
    for seq,arr in reads.items():
        row=provider.get_chain_receipt(seq)
        need(core.sha256_bytes(np.ascontiguousarray(arr,dtype='<f2').tobytes())==row['fp16_tensor_sha256'],'RNet2 cached bytes')
        need(core.sha256_file(Path(row['npz_path']))==row['npz_sha256'],'RNet2 NPZ digest')
        items.append(row)
    return out,items

def tensor_sha(v):
    return core.sha256_bytes(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())

def receipts(sl,cfg,sample,rcond,items,manifest_sha,auth_sha):
    from t001_dataset import det_rng
    from rnet2_s_only_branch import slot_dropped
    import torch
    aux=sl['source_kind']=='onehop'
    tag=sl['slot_seed_tag']
    force,source=resolve_plan(sl,cfg)
    draw=float(det_rng(tag+'|rna_msa_drop').random())
    prob=float(cfg['rna_msa_drop_prob'])
    requested=draw>=prob if force is None else force
    need(bool(sample['req_rna_msa'])==requested,'MSA dropout truth')
    msa=dict(source=source,reason=('online_dropout' if force is None and not requested else source),force=force,
             requested=requested,tag=tag+'|rna_msa_drop',draw_hex=draw.hex(),prob_hex=prob.hex(),
             approval_sha256=sl.get('msa_off_approval_sha256') or (authz.ON if sl['source_kind']=='tier1_tfg' else None),
             source_chains_sha256=digest(sl.get('rna_msa_chains',[])),authority_sha256=auth_sha)
    c=sample['cond_2d']
    draw2=float(det_rng(tag+'|rfm_2d_drop').random())
    prob2=float(cfg['rfm_drop_prob'])
    available=bool(c['rna_2d_available'])
    used=bool(c['rfm_used'])
    dropped=not aux and sl['rfm_route']!='OFF' and draw2<prob2
    if dropped or sl['rfm_route']=='OFF':
        need(not (used or available),'RFM off mismatch')
    elif sl['source_kind'] in DIST:
        need(used and available,'missing active distilled prior')
    corrupt_draw=float(det_rng(tag+'|rfm_2d_corrupt').random())
    need(bool(c['corrupted'])==(used and corrupt_draw<float(cfg['rfm_corrupt_prob'])),'RFM corruption truth')
    prior=dict(corrupt_draw_hex=corrupt_draw.hex(),key=sl['rfm_key'],route=sl['rfm_route'],view=sl['rfm_view'],source=c['prior_source'],rfm_used=used,
               available=available,corrupted=bool(c['corrupted']),online_dropout=dropped,tag=tag+'|rfm_2d_drop',
               draw_hex=draw2.hex(),prob_hex=prob2.hex(),corrupt_tag=tag+'|rfm_2d_corrupt',
               corrupt_prob_hex=float(cfg['rfm_corrupt_prob']).hex(),pair_sha256=None,valid_sha256=None)
    if c.get('rfm_pair') is not None:
        prior.update(pair_sha256=tensor_sha(c['rfm_pair']),valid_sha256=tensor_sha(c['rfm_valid']))
    need(aux==(rcond is None),'RNet2 presence')
    rn=dict(manifest_sha256=manifest_sha,chain_receipts=items,n_valid_tokens=0,reason='onehop_off')
    if not aux:
        p=float(cfg['rnet2_drop_prob'])
        disabled=slot_dropped(tag,True,p)
        x,m=rcond['s_rnet'],rcond['s_mask']
        need('z_rnet' not in rcond and x.dtype==torch.float16 and m.dtype==torch.bool and
             tuple(x.shape)==(sample['cropped_n_tokens'],384) and tuple(m.shape)==(x.shape[0],),'RNet2 type')
        n=int(m.sum())
        need(bool(torch.isfinite(x).all()) and not bool(x[~m].any()),'RNet2 masked values')
        need(n==rcond['n_valid_tokens'] and bool(n)==rcond['has_rnet2']==bool(items),'RNet2 mask receipts')
        need(disabled==rcond['dropped_by_slot_p'] and not (disabled and n),'RNet2 dropout truth')
        if sl['source_kind'] in DIST and not disabled:
            need(n>0,'empty distilled RNet2')
        rn.update(reason='online_dropout' if disabled else ('active' if n else 'no_valid_tokens'),
                  tag=tag+'|rnet2_drop',prob_hex=p.hex(),n_valid_tokens=n,s_sha256=tensor_sha(x),mask_sha256=tensor_sha(m))
    return dict(msa_policy=msa,prior_receipt=prior,rnet2_receipt=rn)

def bound_digest(sl,meta):
    payload={k:meta[k] for k in ('raw_input_sha256','msa_policy','prior_receipt','rnet2_receipt','template_receipt',
        'msa_feature_sha256','rna_unpair_num_alignments_raw','msa_rows','rna_nonq_depth','depth_feat_hex',
        'req_rna_msa','msa_source_used','distilled_a3m_receipts','rna_msa_index_sha256')}
    return digest(dict(slot_sha256=sl['slot_sha256'],payload=payload))

def verify_delivery(sl,cfg,sample,tpl,rcond,meta,gate,authority_sha256):
    from stage2_prefetch_worker_v1_3 import _compute_full_input_sha256
    need(meta['source_kind']==sl['source_kind'] and sample['pdb_id']==sl['pdb_id'].lower(),'wrong delivered slot')
    need(_compute_full_input_sha256(sample,tpl,rcond)==meta['raw_input_sha256'],'worker tensor digest')
    need(meta['full_input_sha256']==bound_digest(sl,meta),'worker policy digest')
    need(meta['msa_feature_sha256']==tensor_sha(sample['input_feature_dict']['msa']),'MSA hash after transport')
    need(meta['msa_rows']==sample['input_feature_dict']['msa'].shape[0] and meta['req_rna_msa']==sample['req_rna_msa'],'MSA evidence')
    raw=core.extract_msa_raw_int_counters(sample['input_feature_dict']) if sample['req_rna_msa'] else {}
    need(meta['rna_unpair_num_alignments_raw']==int(raw.get('rna_unpair_num_alignments',0)),'MSA counters after transport')
    need(meta['rna_msa_index_sha256']==core.EXPECTED_MSA357_SHA256,'worker MSA index')
    need(meta['rna_nonq_depth']==sample['rna_nonq_depth'] and meta['depth_feat_hex']==float(sample['depth_feat']).hex(),'MSA depth after transport')
    rn=meta['rnet2_receipt']
    rec=receipts(sl,cfg,sample,rcond,rn['chain_receipts'],rn['manifest_sha256'],authority_sha256)
    need(all(meta[k]==v for k,v in rec.items()),'worker policy disagreement')
    need(meta['msa_source_used']==rec['msa_policy']['reason'],'MSA reason')
    dt_rec=audit_templates(tpl,sl,gate,meta['template_receipt']['pkl_release_date'])
    need(dt_rec==meta['template_receipt'] and sample['release_date']==dt_rec['query_date'],'delivered template dates')
    return dt_rec

def check_injection(rec,n_cycle,active):
    need(len(rec)==n_cycle,'RNet2 injection count')
    for c,a in enumerate(rec):
        need(a['cycle']==c and a['layer']=='L308' and a['active']==active,'RNet2 injection mask')
        need(all(math.isfinite(a[k]) for k in ('host_rms','residual_rms','ratio')) and 0<=a['ratio']<=.25,'RNet2 injection ratio')

def teacher_rows(obj,auth):
    """Load only the independently authorized rows selected by this verified tape."""
    wanted={s['pdb_id'] for s in obj['slots'] if s['source_kind'] in DIST}
    out={}
    paths={}
    if auth['profile']=='legacy':
        table=core.parse_sha256sums_bytes(checked(authz.V.parent/'SHA256SUMS',authz.OLDROOT))
        for key,folder in [('rfam','rfam_v3_accept_probe'),('tfg','tfg_v3_smoke_accept')]:
            p=authz.V/folder/(PRE+key+'_teacher_manifest_shard0.jsonl')
            paths[str(p)]=table[str(p.relative_to(authz.V.parent))]
    else:
        for sk in DIST:
            paths.update(obj['stats']['source'][sk+'_provenance']['manifest_sha256s'])
    for p,h in paths.items():
        for line in checked(Path(p),h).splitlines():
            row=core.strict_json_loads(line)
            if row.get('pdb_id') in wanted:
                need(row['pdb_id'] not in out and row['outcome']=='ACCEPT','ambiguous or rejected teacher')
                out[row['pdb_id']]=row
    need(set(out)==wanted,'missing accepted teachers')
    return out

def verify_teacher_input(row,sl,sample,baseline,meta,rnet_items):
    """Compare actual, uncorrupted teacher inputs before applying training dropout."""
    if sl['source_kind'] not in DIST:
        return
    need(sl['pkl_sha256']==row['bioassembly_pkl_sha256'] and row['bioassembly_pkl']==sl['bioassembly_pkl'],'teacher PKL')
    need((sl['msa_source']=='distilled_signed_a3m')==row['req_rna_msa'],'teacher MSA switch')
    prior=row['rfm_v4_prior']
    for k in ('rfm_key','rfm_route','rfm_view','layout_len'):
        need(prior[k]==sl[k],'teacher '+k)
    need(prior['bindings_sha256']==core.EXPECTED_W12_BINDINGS_SHA256,'teacher prior SHA')
    if not sample['is_cropped']:
        if baseline:
            need(baseline['msa_feature_sha256']==row['msa_feature_sha256'] and baseline['msa_rows']==row['msa_rows'] and
                 baseline['raw_count']==row['rna_unpair_num_alignments'],'teacher A3M features')
        if meta['req_rna_msa'] or not row['req_rna_msa']:
            need(meta['msa_feature_sha256']==row['msa_feature_sha256'] and
                 meta['rna_unpair_num_alignments_raw']==row['rna_unpair_num_alignments'] and
                 meta['rna_nonq_depth']==row['rna_nonq_depth'] and meta['depth_feat_hex']==row['depth_feat_hex'],'teacher consumed MSA')
        if meta['prior_receipt']['rfm_used']:
            n=int((sample['cond_2d']['rfm_valid']>.5).sum())
            need(prior['n_valid_pairs']==n and meta['prior_receipt']['source']==prior['prior_source'],'teacher prior view')
        if meta['rnet2_receipt']['n_valid_tokens']:
            fp=lambda rows:{x['seq_sha256']:x['fp16_tensor_sha256'] for x in rows}
            need(fp(row['rnet2_stats']['chain_receipts'])==fp(rnet_items) and
                 row['rnet2_stats']['n_valid_tokens']==meta['rnet2_receipt']['n_valid_tokens'],'teacher RNet2 tensor receipt')
    meta['teacher_receipt']=dict(row_sha256=digest(row),msa_before_dropout=baseline,
        prior_npz_sha256=prior['npz_file_sha256'],prior_bindings_sha256=prior['bindings_sha256'],
        whole_layout=not bool(sample['is_cropped']))
