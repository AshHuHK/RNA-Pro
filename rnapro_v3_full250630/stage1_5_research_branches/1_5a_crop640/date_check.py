"""Cross-check public release and input dates on all 1.5A identities, replay differing auxiliaries."""
from runtime15a import *
import gzip,pickle
if __name__=='__main__':
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    pins.update({F/'catalog.jsonl':'5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a',F/'onehop_final.jsonl':'ba6365b84893b77ab89bceb6e7e00a887ba9a1c62d866a18da1d91aad15a4812'})
    catalog=[{i['pdb_id']:i for i in rows(F/n)} for n in ('catalog.jsonl','onehop_final.jsonl')]
    steps,probes=parse()
    dates=metrics357.prefilter_from_public_dates(R)
    diff=[]; count=0; early={}
    for j in steps:
        for s in steps[j]['slots']:
            count+=1
            p=s['pdb_id'];i=catalog[s['stream']=='onehop'][p]
            for k in ('pdb_id','pkl_sha256','release_date','bioassembly_pkl'):check(s[k]==i[k],(p,k))
            rel=i['release_date'];inp=i.get('input_release_date',i.get('parser_release'))
            for d in (rel,inp):check(datetime.date.fromisoformat(d)<=datetime.date(2025,6,30),p)
            if inp!=rel:
                diff.append(s);early[p]=inp
                raw=Path(s['bioassembly_pkl']).read_bytes()
                check(sha(raw)==s['pkl_sha256'],'pkl')
                check(str(pickle.loads(gzip.decompress(raw))['release_date'])==inp,'input date')
    check(count==4386 and len(diff)==3,'counts')
    it=tr.SlotPrefetcher(diff,worker_config(A/'cpu_dates',0,640),workers=2)
    result=[]
    try:
        for s in diff:
            sample,tpl,rn,meta,wait,cpu=it.pop_next(s['slot_idx'])
            q=check_slot(s,sample,tpl,rn,meta,dates,probes)
            cutoff=(datetime.date.fromisoformat(min(s['release_date'],early[q['pdb']]))-datetime.timedelta(days=60)).isoformat()
            donor_dates=[t['release_date'] for chain in tpl for t in chain['selected_templates']]
            check(all(d<=cutoff for d in donor_dates),'dual date template cutoff')
            q.update(public=s['release_date'],input=early[q['pdb']],conservative_until=cutoff,selected_dates=donor_dates)
            result.append(q);print(q['pdb'],q['step'],len(donor_dates),cutoff,flush=True)
    finally:it.close()
    report=dict(scope='Signed dates and input metadata on all paired and historical slots. PKL and selected templates replayed only for differing dates.',slots_checked=count,paired=4376,historical=10,rows_retained=count,earlier_cutoff_checked=result,tape=TAPE)
    (A/'logs/date_check.json').write_bytes(encoded(report)+b'\n')
