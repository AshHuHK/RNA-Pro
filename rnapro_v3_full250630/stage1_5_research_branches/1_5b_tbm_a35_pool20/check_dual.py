"""Check both the sealed smoke route and the online worker without editing a signed cache."""
from train_stage15b_tbm_3arms import *
from check_inputs import SCHEDULE_SHA
import cpu15b as cpu

def main():
    cpu_only()
    slots,steps,u=read_schedule(SCHEDULE_SHA)
    db=verify_dates(slots,cache_receipts(slots))
    with provider(True,slots,1) as fetch:
        _,_,s=fetch(slots[7])
        require(s['protein_date']['effective_cutoff']=='2009-01-16' and s['template']['selected']==0,'empty route')
    evidence={r['slot']:r for r in rows(HERE/'dates_priority/templates.jsonl')}
    init_dual()
    matches=[j for j,r in evidence.items() if r['first']!=r['pkl'] and r['count']>0]
    require(matches,'need a mismatched case')
    i=min(matches,key=lambda k:cpu.reader.catalog[slots[k]['pdb_id']]['n_tokens'])
    results=[]
    for j in [7,i]:
        slot=slots[j]
        data=encoded(slot)
        _,_,r=decode_input(data,slot)
        a=evidence[j]
        require(a['audit']==r['template']['audit'] and a['cutoff']==r['template']['cutoff'] and
                a['count']==r['template']['selected'] and a['first']>a['pkl'],'online query audit')
        results.append(dict(slot=j,pdb=a['pdb'],effective_cutoff=a['cutoff'],selected=a['count'],max_selected=a['max_selected']))
    require(not torch.cuda.is_initialized(),'no GPU')
    report=dict(status='PASS',scope='First 24 cached audits plus 2 full online worker replays with differing dates',
                dates=DATE_SHA,priority=PRIORITY_SHA,online=results,cached_24_verified=True)
    emit(HERE/'date_runtime/check.json',report)
    print(report,seal(HERE/'date_runtime'))
if __name__=='__main__':
    main()
