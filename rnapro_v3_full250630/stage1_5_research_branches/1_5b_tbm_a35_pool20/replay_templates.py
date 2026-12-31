"""Reexecute real protein template selection for the pinned crops, separately from the RNA bridge."""
from dual_dates15b import *
from functools import lru_cache

@lru_cache(maxsize=3)
def bio_for(p):
    return load_assembly(cpu.reader.catalog[p])

def verify_slot(slot):
    from t001_dataset import crop_bioassembly_v2, det_rng, DataPipeline
    p,tag,i=slot['pdb_id'],slot['slot_seed_tag'],slot['slot_idx']
    r=cpu.reader.catalog[p]
    b=bio_for(p)
    d=cpu.dates.db[p]
    require(b['release_date']==d['pkl'] and r['release_date']==d['first'],p)
    tf=cpu.feat.template_featurizer
    tf._last_strict_audit.clear()
    if d['protein']:
        seed=int(sha((tag+'|cpu_crop').encode())[:8],16)
        random.seed(seed)
        np.random.seed(seed)
        cpu.torch.random.default_generator.manual_seed(seed)
        c=crop_bioassembly_v2(b,domain=r['domain'],training=True,rnp_interface_safe_crop=True,
                             crop_size=512,full_max_tokens=512,crop_seed_tag=tag+'|crop')
        indices=c['selected_token_indices'] if c['is_cropped'] else None
        actual=indices if indices is not None else np.arange(len(c['token_array']))
        require(sha(np.asarray(actual,dtype='<i4').tobytes())==slot['plan']['crop'],'crop parity')
        rng_seed=int(det_rng(tag+'|prot_tpl').integers(0,2**31-1))
        random.seed(rng_seed)
        np.random.seed(rng_seed)
        DataPipeline.get_template_raw_features(bioassembly_dict=b,selected_indices=indices,template_featurizer=tf)
    else:
        require('polypeptide(L)' not in b['entity_poly_type'].values(),'protein not accounted')
    records=tf._last_strict_audit
    audit=cpu.dates.audit(records,r)
    evidence=actual_evidence(records,d,i)
    require(audit['selected']==evidence['count'],'audit count')
    return evidence

def main():
    cpu_only()
    require(len(sys.argv)==2 and sys.argv[1] in ('priority','full'),'priority or full')
    fast=sys.argv[1]=='priority'
    dest=HERE/('dates_priority' if fast else 'dates_all')
    require(not (dest/'SHA256SUMS').exists(),'already signed')
    db=date_index()
    slots=list(rows(check(TAPE/'slots.jsonl','f9eee257e0a4036bddf636b622ab909910b1bb8456b7e4d5c5d3c05e315a8054')))
    if fast:
        jobs=[s for s in slots if s['slot_idx']<24 or db[s['pdb_id']]['first']!=db[s['pdb_id']]['pkl']]
        already={}
    else:
        already={r['slot']:r for r in rows(HERE/'dates_priority/templates.jsonl')}
        require(len(already)==51,'priority coverage')
        jobs=sorted((s for s in slots if s['slot_idx'] not in already),key=lambda s:s['pdb_id'])
    start=perf_counter()
    result=dict(already)
    with ProcessPoolExecutor(3 if fast else 5,mp_context=mp.get_context('spawn'),initializer=init_dual) as pool:
        futures=[pool.submit(verify_slot,s) for s in jobs]
        try:
            for i,f in enumerate(as_completed(futures),1):
                rec=f.result()
                result[rec['slot']]=rec
                if i%100==0 or (fast and i%5==0):
                    print(i,len(jobs),round(perf_counter()-start,2))
        except Exception:
            for f in futures:
                f.cancel()
            raise
    require(len(result)==(51 if fast else 4000),'template rows')
    vals=[result[k] for k in sorted(result)]
    receipts=list(rows(HERE/'inputs24/receipts.jsonl'))
    for i in range(24):
        r=result[i]
        old=receipts[i]['template']
        require(old['audit']==r['audit'] and old['selected']==r['count'] and old['chains']==r['chains'],('24 cache',i))
        require(old['cutoff']==r['cutoff'] or (not r['chains'] and not db[r['pdb']]['protein']),('cutoff',i))
    dump(dest/'templates.jsonl',vals)
    delta=[r for r in vals if r['first']!=r['pkl']]
    stats=dict(status='PASS',slots=len(vals),protein_slots=sum(db[r['pdb']]['protein'] for r in vals),
               selected=sum(r['count'] for r in vals),date_mismatch=len(delta),mismatch_selected=sum(r['count'] for r in delta),
               first24_selected=sum(r['count'] for r in vals[:24]),first24_cache_audits_equal=24,late=0,self_hits=0,
               query_dates=DATE_SHA,scope='Actual selection replay with signed crop and isolated template seed. No model.',
               guard=digest(HERE/'dual_dates15b.py'),replay=digest(Path(__file__)))
    emit(dest/'summary.json',stats)
    print(stats,seal(dest))
if __name__=='__main__':
    main()
