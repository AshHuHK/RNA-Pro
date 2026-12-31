"""Shared CPU worker checks and fixed, paired optimizer configuration."""
from plan import *
import sys,time,io,os
sys.path.insert(0,os.environ['PT'])
sys.path.append(str(P))
for name in ('train_rnapro_v3_full250630_ddp.py','unified_model_v3_j2.py','rfm_v4_provider.py','guard351.py'):pinned(P/name)
pinned(H/'shared_code/ddp_resume_state.py')
import paired_worker
import train_rnapro_v3_full250630_ddp as tr
tr.pworker=paired_worker
import metrics357,torch,numpy as np
import ddp_resume_state as dstate
from torch import distributed as dist
check(Path(tr.__file__).resolve()==P/'train_rnapro_v3_full250630_ddp.py','trainer')
check(Path(dstate.__file__).resolve()==H/'shared_code/ddp_resume_state.py','resume')
TAPE='6133ca376743c737c163ee1ba44c98bc2645f6c27dd7af60f107e7fc669db4d0'
def parse():
    b=(A/'data/steps.jsonl').read_bytes()
    check(sha(b)==TAPE,'unapproved schedule')
    steps={s['step']:s for s in map(json.loads,b.splitlines())}
    return steps,{s['step']:s for s in rows(K/'probes365.jsonl')}
def worker_config(tmp,rank,size):
    return dict(scratch_dir=str(tmp/f'worker_{rank}'),seed=20261230+1000*rank,
        use_rfm=True,use_rnet2=True,enable_rna_msa=True,enable_tbm=False,
        rfm_v4_bindings=str(OOF),folds_jsonl=str(F/'folds.jsonl'),rna_msa_index_json=str(MSA),
        rnet2_old_dir=str(OLD),rnet2_delta_dir=str(DELTA),crop_size=size,full_max_tokens=size,
        rnp_interface_safe_crop=True,rna_msa_drop_prob=.5,rfm_drop_prob=.25,rfm_corrupt_prob=.20,
        rnet2_drop_prob=.25,tbm_drop_prob=.50)
def myslots(tape,steps,rank):
    return [s for i in steps for s in tape[i]['slots'] if s['rank_owner']==rank]
def check_slot(s,sample,tpl,rn,meta,dates,probes):
    p=s['pdb_id']
    check(meta['forbidden_rfm_reads']==meta['verification_failures']==0 and not meta['tbm_stats']['tbm_has'],p)
    check(sample['pdb_id']==p and sample['cropped_n_tokens']<=(512 if s['stream']=='onehop' else 640),p)
    audit=tr.audit_template_records(tpl,p,dates)
    check(not audit['violations'],'template date')
    cutoff=(datetime.date.fromisoformat(s['release_date'])-datetime.timedelta(days=60)).isoformat()
    for chain in tpl:
        for t in chain['selected_templates']:check(t['release_date']<=cutoff and t['pdb'].lower()!=p,'template not eligible')
    q=dict(slot=s['slot_idx'],pdb=p,rank=s['rank_owner'],step=s['step'],L=int(sample['cropped_n_tokens']),
           atoms=len(sample['gt_atom_mask']),cycles=s['n_cycle'],nmsa=len(sample['input_feature_dict']['msa']),
           depth=int(sample['rna_nonq_depth']),rn=int(rn['n_valid_tokens']) if rn is not None else 0,
           ix=sample['paired_ix'],input_sha256=sample['input_sha256'],rfm_route=s['rfm_route'],tpl=audit)
    if s['step'] in probes and s['slot_idx']==probes[s['step']]['i']:
        ref=probes[s['step']]
        for k in ('pdb','rank','step','L','atoms','cycles','nmsa','depth','rn'):check(q[k]==ref[k],(k,q,ref))
    return q
if __name__=='__main__':
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU')
    steps,probes=parse()
    dates=metrics357.prefilter_from_public_dates(R)
    slots=[s for j in probes for s in steps[j]['slots']]
    it=tr.SlotPrefetcher(slots,worker_config(A/'cpu_probes',0,640),workers=5)
    result=[]
    try:
        for s in slots:
            sample,tpl,rn,meta,wait,cpu=it.pop_next(s['slot_idx'])
            q=check_slot(s,sample,tpl,rn,meta,dates,probes)
            print(s['step'],s['slot_idx'],s['pdb_id'],q['L'],q['atoms'],q['rn'],q['nmsa'],q['tpl']['selected_templates_verified'],flush=True)
            result.append(q)
        emit('cpu_probes.json',encoded(result)+b'\n')
    finally:it.close()
