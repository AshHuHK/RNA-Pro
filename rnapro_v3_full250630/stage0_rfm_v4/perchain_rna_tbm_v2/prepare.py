from base import *
alias=alias_table()
index=rd(T/'features.json');v4=rd(P/'rfm_v4_features_delta/feature_index_v4_nomsa.json')
q=[];tally=collections.Counter();features={};seen=set()
for row,(p,r) in enumerate(sorted(catalog.items())):
    for ch in r['rna_chains']:
        s=ch['sequence'];L=len(s);h=ch['seq_sha256'];aid=ch['asym_id_int']
        assert h==sha(s) and ret.norm(s)==s and L==ch['len'] and (p,aid) not in seen
        seen.add((p,aid))
        tier='short' if L<10 else 'eligible' if L<=1024 else '1025_1500' if L<=1500 else 'long'
        tally[tier]+=1
        if tier!='eligible':continue
        q.append(dict(pdb=p,key=f'{p}_a{aid}_{h[:16]}',date=r['release_date'],cut=cutoff(r['release_date']),sha=h,seq=s,L=L,row=row,block_g=h,aid=aid,entity_id=ch['entity_id'],alias=alias.get(p,p),domain=r['domain']))
        paths=index.get(h) or v4.get(h,[])
        for path in paths:
            pp=Path(path)
            assert pp.name==h+'.npz' and (pp.is_relative_to(R) or pp.is_relative_to(P)),pp
            assert all(x not in path.lower() for x in ('sealed','lockbox','test_post','blind','2025h2','rfam15.1','/e_2026/'))
        features[h]=paths
assert len(q)==len(set(x['key'] for x in q))==9572 and len(features)==3846
for i,r in enumerate(lib):
    p=r['pdb'];c=catalog[p];ch=next(x for x in c['rna_chains'] if x['asym_id_int']==r['asym_id_int'])
    assert r['row']==i and seqs[r['seq_uid']]==r['seq']==ch['sequence'] and ch['seq_sha256']==r['seq_sha256'] and r['alias']==alias.get(p,p)
    assert r['release_date']==c['release_date']<=r['last_local_revision'] and r['snapshot_sha256']==c['cif_sha256'] and r['pkl_sha256']==c['pkl_sha256']
    assert r['n_direct']==np.isfinite(obs[r['offset']:r['offset']+r['length'],2]).all(1).sum()
assert all(features.values())
emit(V/'feature_paths.json',features)
jl(V/'queries.jsonl',q)
summary=dict(total_pdb=len(catalog),classes=tally,domains=collections.Counter(x['domain'] for x in q),unique_sequences=len(features),query_pdb=len(set(x['pdb'] for x in q)),queries=len(q),donors=len(lib),donor_pdb=len(set(x['pdb'] for x in lib)),donor_sequences=len(seqs),late_revision=sum(x['last_local_revision']>'2025-06-30' for x in lib),feature_extra=len(set(features)-set(index)),alias_source_sha=dg(RT/'common/obsolete_to_successor.json'),queries_sha=dg(V/'queries.jsonl'),feature_paths_sha=dg(V/'feature_paths.json'))
emit(V/'inputs.json',summary)
print(summary)
