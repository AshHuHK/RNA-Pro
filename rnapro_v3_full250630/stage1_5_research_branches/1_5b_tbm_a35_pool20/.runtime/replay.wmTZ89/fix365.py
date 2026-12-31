"""Proposal-only deterministic transpositions of intact paired records. Never edit the source tape."""
from tools365 import *
z=list(rows(O/'long363.jsonl'));d=rd('rates365.json')
assert dg(O/'long363.jsonl')==d['study_slots']
m={j:[r['i']for r in z if r['step']==j]for j in range(1,501)}
order=list(range(len(z)));avoid={27,108,293,371,402}
def pool(j):return [z[order[i]]['p']for i in m[j]]
sw=[]
for j,(p,k) in d['duplicated_pdb_in_step']:
 assert k==2
 i=max(i for i in m[j]if z[i]['p']==p);a=z[i]
 for b in sorted(z[:4000],key=lambda b:(abs(b['step']-j),b['i'])):
  l=b['step'];t=b['i']
  if l in avoid or len(m[j])!=len(m[l])or p in pool(l)or b['p'] in pool(j):continue
  if any(a[k]!=b[k]for k in ('domain','cycles','rank'))or i%8!=t%8:continue
  assert order[t]==t;order[i],order[t]=t,i;avoid.add(l)
  sw.append([j,i,p,l,t,b['p']]);break
 else:raise AssertionError(i)
assert all(len(set(pool(j)))==len(m[j])for j in m)
assert sorted(order)==list(range(4376))and all(order[i]==i for i in [863,210,2340]+list(range(4000,4376)))
def emitrow(i):
 r=z[order[i]];b=z[i]
 assert [r[k]for k in ('domain','rank','cycles')]==[b[k]for k in ('domain','rank','cycles')] and len(m[r['step']])==len(m[b['step']])
 return dict(dest=i,step=b['step'],rank=b['rank'],draw=order[i],draw_sha256=key(r),tag=r['tag'],pdb=r['p'])
dump('order365.jsonl',(emitrow(i) for i in range(len(z))))
emit('order365.json',dict(proposal_only=True,source=dg(O/'long363.jsonl'),order=dg('order365.jsonl'),transpositions=sw,distinct_pdb_step_pass=500,unchanged_aux=376,original_draw_tags_unchanged=4376))

