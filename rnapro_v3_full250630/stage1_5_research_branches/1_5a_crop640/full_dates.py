"""Check exact underlying date fields for each whitelisted packed object on the 500-step tape and 10 legacy slots."""
from runtime15a import *
import gzip,pickle
from concurrent.futures import ProcessPoolExecutor
def loaded(s):
    raw=Path(s['bioassembly_pkl']).read_bytes()
    check(sha(raw)==s['pkl_sha256'],s['slot_idx'])
    obj=pickle.loads(gzip.decompress(raw))
    check(obj['pdb_id'].lower()==s['pdb_id'],'pdb')
    d=str(obj['release_date'])
    check(datetime.date.fromisoformat(d)<=datetime.date(2025,6,30),'pack date')
    return s['pdb_id'],d
if __name__=='__main__':
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    steps,probes=parse()
    all_slots=[s for rec in steps.values() for s in rec['slots']]
    unique={s['pdb_id']:s for s in all_slots}
    for s in all_slots:
        orig=unique[s['pdb_id']]
        check(all(s[k]==orig[k] for k in ('release_date','pkl_sha256','bioassembly_pkl')),'repeated object')
    torch.set_num_threads(1)
    packed={}
    with ProcessPoolExecutor(3) as pool:
        for p,d in pool.map(loaded,unique.values(),chunksize=4):
            packed[p]=d
            if len(packed)%500==0:print(len(packed),flush=True)
    diff=[s for s in all_slots if packed[s['pdb_id']]!=s['release_date']]
    tab=[dict(pdb=s['pdb_id'],slot=s['slot_idx'],step=s['step'],stream=s['stream'],published=s['release_date'],
              packed=packed[s['pdb_id']],limit=(datetime.date.fromisoformat(min(packed[s['pdb_id']],s['release_date']))-datetime.timedelta(days=60)).isoformat())
        for s in diff]
    print('packed',len(packed),'slot discrepancies',len(tab),flush=True)
    (A/'logs/pack_dates.json').write_bytes(encoded(dict(unique=len(unique),slots=len(all_slots),tape=TAPE,differing_slots=tab)) + b'\n')
    dates=metrics357.prefilter_from_public_dates(R)
    out=[]
    for size in (512,640):
        sub=[s for s in diff if size==512 or s['stream']!='onehop']
        if not sub:continue
        it=tr.SlotPrefetcher(sub,worker_config(A/('cpu_dates'+str(size)),0,size),workers=2)
        try:
            for s in sub:
                sample,tpl,rn,meta,wait,cpu=it.pop_next(s['slot_idx'])
                q=check_slot(s,sample,tpl,rn,meta,dates,{})
                row=next(x for x in tab if x['slot']==q['slot'] and x['step']==q['step'])
                donor_dates=[t['release_date'] for chain in tpl for t in chain['selected_templates']]
                check(all(d<=row['limit'] for d in donor_dates),('dual date template cutoff',q['pdb']))
                out.append(dict(slot=row,window=size,verified=q,donor_dates=donor_dates))
        finally:it.close()
    print('verified',len(out),'donors',sum(len(i['donor_dates']) for i in out),flush=True)
    (A/'logs/pack_template_checks.json').write_bytes(encoded(dict(scope='differing dates only, both paired crops and shared auxiliary crops',records=out,tape=TAPE))+b'\n')
