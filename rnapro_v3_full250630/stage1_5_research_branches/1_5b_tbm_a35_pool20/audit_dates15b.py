"""Incremental physical PKL date census. The signed RNA pool and sampling clock are read-only."""
from schedule15b import *
from datetime import date, timedelta

DATES=HERE/'dates'
SCHEDULE_SHA='19fe7aafe7a98e5ff1c98ee445856557ad9052ad3d4c4420c8835751e02aa73d'

def one_date(p):
    from p2_assembly_dataset import _parse_strict_iso_date
    r=catalog[p]
    b=load_assembly(r)
    released=date.fromisoformat(r['release_date'])
    parsed=_parse_strict_iso_date(b.get('release_date'))
    require(type(parsed) is date and parsed<=date(2025,6,30),('bad physical date',p,parsed))
    protein=any(str(v)=='polypeptide(L)' for v in b.get('entity_poly_type',{}).values())
    query=min(released,parsed)
    return dict(pdb=p,first=released.isoformat(),pkl=parsed.isoformat(),query=query.isoformat(),
                cutoff=(query-timedelta(days=60)).isoformat(),protein=protein,pkl_sha256=r['pkl_sha256'],count=freq[p])

def main():
    global catalog,freq
    cpu_only()
    check(TAPE/'SHA256SUMS',SCHEDULE_SHA)
    slots=list(rows(check(TAPE/'slots.jsonl','f9eee257e0a4036bddf636b622ab909910b1bb8456b7e4d5c5d3c05e315a8054')))
    freq=Counter(s['pdb_id'] for s in slots)
    catalog={r['pdb_id']:r for r in rows(check(FZ/'catalog.jsonl',CAT_SHA))}
    check(Z/'catalog.jsonl',CAT_SHA)
    require(sum(freq.values())==4000 and len(freq)==1446,'schedule roster')
    tr=runtime()
    tr.torch.set_num_threads(1)
    out={}
    order=list(freq)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as workers:
        for i,r in enumerate(workers.map(one_date,order,chunksize=2),1):
            out[r['pdb']]=r
            if i==23:
                first=[dict(slot=s['slot_idx'],**out[s['pdb_id']]) for s in slots[:24]]
                dump(DATES/'first24.jsonl',first)
                print('first 24 actual dates',[(r['pdb'],r['first'],r['pkl']) for r in first if r['first']!=r['pkl']])
            if i%200==0: print('checked',i)
    diff=[r for r in out.values() if r['first']!=r['pkl']]
    print('mismatches',len(diff),sum(r['count'] for r in diff))
    dump(DATES/'pdb_dates.jsonl',sorted(out.values(),key=lambda r:r['pdb']))
    dump(DATES/'slot_dates.jsonl',[dict(slot=s['slot_idx'],**out[s['pdb_id']]) for s in slots])
    dump(DATES/'different.jsonl',sorted(diff,key=lambda r:r['pdb']))
    emit(DATES/'summary.json',dict(pdb=len(out),slots=len(slots),mismatch_pdb=len(diff),mismatch_slots=sum(r['count'] for r in diff),
        pkl_later=sum(r['count'] for r in diff if r['first']<r['pkl']),pkl_earlier=sum(r['count'] for r in diff if r['first']>r['pkl']),
        protein_mismatch_slots=sum(r['count'] for r in diff if r['protein']),protein_slots=sum(r['count'] for r in out.values() if r['protein']),
        catalog=CAT_SHA,schedule=SCHEDULE_SHA,scope='physical query dates only; selected templates checked separately'))
    print('date manifest',seal(DATES))
if __name__=='__main__':
    main()
