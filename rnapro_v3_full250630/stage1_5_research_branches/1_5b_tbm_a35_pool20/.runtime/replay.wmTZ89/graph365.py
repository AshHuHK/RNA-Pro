"""Independent graph and ordering oracle for the offline pack. No production data are written."""
from tools365 import *
pc=V('PC')/'frozen_rule_control';led=pc/'ledger/candidates.jsonl';idx=pc/'accepted/index.json';r=rd(O/'pool363.json')
assert dg(led)==r['source'] and dg(idx)==r['index'] and dg(O/'pools363.jsonl')==r['pools']
ix=rd(idx);ex={(z['pdb'],z['aid']):z for z in rows(O/'pools363.jsonl')}
Q={(p,c['asym_id_int']):c for p,v in catalog.items()for c in v['rna_chains']if inq(c)}
assert len(ix)==len(Q)==9572 and set(Q)=={(q['pdb'],q['aid'])for q in ix.values()}
graph=defaultdict(set);hits=defaultdict(list);db=set();snap=set();pdb=set()
def edge(a,b):
 graph[a].add(b);graph[b].add(a)
for p,v in fold.items():edge(p,v)
for z in rows(led):
 if not z['gate_pass']:continue
 p,q,t=z['query_pdb'],ix[z['key']],z['pdb'];k=p,z['aid'];b=lib[z['pool_row']]
 assert (q['pdb'],q['aid'])==k and k in ex and p!=t and z['source']=='seqonly'and z['frozen_reason']=='pass'
 assert q['L']==z['L']==Q[k]['len']and q['seq_sha256']==Q[k]['seq_sha256']!=z['seq_sha256']
 assert z['query_cutoff']==cut(q['query_date'])and z['release']<=z['revision']<=z['query_cutoff']
 assert (t,z['donor_aid'],z['seq_sha256'],z['revision'],z['release'])==(b['pdb'],b['asym_id_int'],b['seq_sha256'],b['last_local_revision'],b['release_date'])
 assert not z['missing_rinalmo'] and .35<=z['seq_id']<=.95 and z['pkl_sha256']==b['pkl_sha256'] and z['snapshot_sha256']==b['snapshot_sha256']
 edge(p,t);db.add(t);pdb.add(p);snap.add(z['snapshot_sha256'])
 hits[k].append([z['pool_row'],t,z['donor_aid'],z['seq_sha256'],z['mapping_sha256'],z['t3_score'],z['seq_id'],z['release'],z['revision'],z['snapshot_sha256']])
assert set(hits)==set(ex)and len(db)==906 and len(pdb)==1861 and len(hits)==2520
# Traverse both directions after the full graph has been ingested; name each component by the smallest fold label.
roots={}
for p in sorted(graph):
 if p in roots:continue
 todo=[p];seen={p}
 while todo:
  v=todo.pop()
  for t in graph[v]-seen:seen.add(t);todo.append(t)
 g=min(fold[t]for t in seen)
 for t in seen:roots[t]=g
assert set(roots)==set(catalog)
meta=[];counts=Counter()
for k,q in sorted(ix.items()):
 p=q['pdb'];a=q['aid'];tag=(p,a);c=Q[tag];b=hits.get(tag,[]);counts[len(b)]+=1
 assert [x[0]for x in b[:4]]==q['hit_pool_rows'] and len(b)<=20
 if b:
  assert [x[0]for x in b]==ex[tag]['donors']and roots[p]==ex[tag]['roots']['20']
  assert all(roots[x[1]]==roots[p]for x in b)
 meta.append(dict(key=k,pdb=p,aid=a,entity=c['entity_id'],L=c['len'],query_sha256=c['seq_sha256'],query_assembly_sha256=catalog[p]['pkl_sha256'],release=q['query_date'],cut=q['query_cutoff'],root=roots[p],pool_k=len(b),old_prefix_payload_sha256=q['payload_sha256'],ordered=b))
dump('poolref365.jsonl',meta)
dump('components365.jsonl',(dict(pdb=p,exact=fold[p],component=g,positive=p in pdb,donor=p in db)for p,g in sorted(roots.items())))
active=Counter(roots[p]for p in pdb);assert len(active)==68 and counts[0]==7052 and sum(k*v for k,v in counts.items())==24681
emit('graph365.json',dict(candidates=dg(led),old_index=dg(idx),folds=dg(N/'folds.jsonl'),full=dg('components365.jsonl'),ref=dg('poolref365.jsonl'),eligible_chains=len(meta),empty=counts[0],positive=len(hits),retained=sum(k*v for k,v in counts.items()),top4=sum(min(4,k)*v for k,v in counts.items()),suppliers=len(db),donor_snapshots=len(snap),positive_pdb=len(pdb),positive_roots=len(active),positive_root_sizes=active.most_common(4),all_roots=len(set(roots.values())),ordered_fields=['row','pdb','aid','seq_sha256','mapping_sha256','t3_score','identity','release','revision','snapshot_sha256'],scope='CPU expectation only. Existing ledger order after gate, no new coordinates or release.'))

