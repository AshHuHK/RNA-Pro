"""Read-only external audit. Requires independently recorded final tape and freeze hashes.
Check a single committed union of rank-merged slot receipts at a checkpoint boundary.
Run the final verify363.py --receipts ... after all steps. Does not write or repair logs.
"""
import hashlib,json,math,argparse
from pathlib import Path
def require(v,why):
    if not v:raise ValueError(why)
def dg(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(p.read_bytes())
def objhash(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def schedule(folder,tape):
    p=folder/'schedule.json'
    require(dg(p)==tape,'unapproved tape')
    data=rd(p);stats=data['stats'];source=rd(folder/'source.json')
    require(stats==rd(folder/'summary.json')and stats['source']==source,'summary/source')
    for n in ('steps.jsonl','folds.jsonl','catalog.jsonl','inputs.jsonl','onehop_in.jsonl','protein.jsonl','index.tsv','exposure.jsonl'):
        require(dg(folder/n)==stats['inputs_sha256'][n],'input '+n)
    require(stats['inputs_sha256']['folds.jsonl']=='e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438','keep8515')
    v=rd(folder/'validation.json')
    slots=data['slots']+data['onehop_slots']
    require(v['tape_sha256']==tape and v['steps']==3500 and v['zero_crossfold'] is True and v['slots_sha256']==objhash(slots),'verify347')
    require(stats.get('edition')=='freeze02_3500' and stats.get('tbm') is False and stats['total_steps']==3500,'wrong edition')
    require(len(data['slots'])==28000 and len(data['onehop_slots'])==2624 and stats['paired_steps']==1312,'slot budgets')
    for name in ('aux_exposure.jsonl','onehop_final.jsonl','onehop_final_attestation.json','freeze01.json'):
        require(dg(folder/name)==stats['inputs_sha256'][name],'input '+name)
    return slots,source
def approved(folder,source,freeze):
    require(source['stage']=='FROZEN_INPUT' and source['external_sha256']==freeze,'PREVIEW or missing external approval')
    require(source['onehop_through']=='2025-06-30' and source['fold_policy']=='keep8515','scope')
    require(dg(folder/'freeze01.json')==freeze and rd(folder/'freeze01.json')['approved'] is True,'freeze mismatch')
def check_prefix(slots,through,path,tape):
    require(type(through)is int and 0<=through<=3500,'step bounds')
    expected={s['slot_idx']:s for s in slots if s['step']<=through}
    seen=set()
    with Path(path).open('rb')as f:
        for line in f:
            require(line.endswith(b'\n'),'partial row')
            r=json.loads(line);i=r['slot_idx']
            require(type(i)is int and i in expected and i not in seen and r['tape_sha256']==tape,'unexpected, duplicate or stale slot')
            s=expected[i]
            require(r['pdb_id']==s['pdb_id'] and r['slot_sha256']==s['slot_sha256'] and r['rank']==s['rank_owner'] and r['step']==r['optimizer_step']==s['step'],'identity')
            require(r['step_success']is True and r['overflow']is False and r['gradient_finite']is True and type(r['supervised_count'])is int and r['supervised_count']>0 and type(r['loss'])in(int,float)and math.isfinite(r['loss']),'step data')
            seen.add(i)
    require(seen==set(expected),'missing prefix receipts')
    return len(seen)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze-dir',type=Path,required=True)
    ap.add_argument('--tape-sha256',required=True)
    ap.add_argument('--freeze-sha256',required=True)
    ap.add_argument('--through',type=int,default=0)
    ap.add_argument('--receipts',type=Path)
    a=ap.parse_args()
    slots,source=schedule(a.freeze_dir,a.tape_sha256)
    approved(a.freeze_dir,source,a.freeze_sha256)
    require(a.receipts is not None or a.through==0,'missing receipts path')
    n=check_prefix(slots,a.through,a.receipts,a.tape_sha256) if a.receipts is not None else 0
    print(json.dumps(dict(committed_prefix=a.through,receipt_rows=n,next_step=a.through+1,full_run_verifier='verify363.py')) )
