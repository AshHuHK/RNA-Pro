from base import *
import pickle,io
manifest=rd(V/'retrieval.json')
guard(T/'ledger/candidates.jsonl',fhash['tbm/ledger/candidates.jsonl'])
guard(T/'ledger/queries.jsonl',fhash['tbm/ledger/queries.jsonl'])
oldq={r['key']:r for r in rows(T/'ledger/queries.jsonl')}
oldc=collections.defaultdict(list)
for r in rows(T/'ledger/candidates.jsonl'):oldc[r['key']].append(r)
groups=collections.defaultdict(dict)
for q in rows(V/'queries.jsonl'):
    if q['domain']=='RNA' and catalog[q['pdb']]['n_rna_chains']==1:
        groups[q['sha']][q['pdb']]=q
counts=collections.Counter()
diff=[]
for h,qs in groups.items():
    buf=(V/'staging'/(h+'.pkl')).read_bytes()
    assert sha(buf)==manifest['hits'][h]
    for q,info,hits,near in pickle.loads(buf):
        if q['pdb'] not in qs:continue
        assert q==qs[q['pdb']]
        k=q['pdb']+'_'+h[:16]
        a=oldq[k];refs=oldc[k]
        counts['queries']+=1
        counts['positives']+=int(a['K']>0)
        assert a['n_legal']==info['n_legal'] and a['legal_sha256']==info['legal_sha256']
        if a.get('order_sha256') and a['order_sha256']!=info['order_sha256']:diff.append([k,'pre_order'])
        if len(refs)!=len(hits):diff.append([k,'count']);continue
        for b,z in zip(refs,hits):
            counts['scored']+=1
            if b['pool_row']!=z['row_i']:diff.append([k,'pool_row']);continue
            if b['mapping_sha256']!=sha(z['m'].astype('<i4').tobytes()):diff.append([k,'mapping'])
            if b['t3_score']!=z['t3']:diff.append([k,'score',b['t3_score'],z['t3']])
            counts['accepted_slots']+=int(b['slot'] is not None)
print(counts,len(diff),diff[:4],flush=True)
emit(V/'parity_search.json',dict(counts=counts,differences=diff))
