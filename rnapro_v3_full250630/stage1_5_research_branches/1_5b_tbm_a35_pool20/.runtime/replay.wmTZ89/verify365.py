"""Recheck data-only postconditions. Optional independent comparison of a normalized producer export."""
from tools365 import *
def verify_pool(source):
 keys=set();hh=rd('graph365.json')
 assert dg('poolref365.jsonl')==hh['ref'] and dg('components365.jsonl')==hh['full']
 expected={(x['pdb'],x['aid']):x for x in rows('poolref365.jsonl')};positive=set()
 for q in source:
  tag=q['pdb'],q['aid'];assert tag not in keys and tag in expected,tag
  keys.add(tag);r=expected[tag]
  for k in ['entity','L','query_sha256','query_assembly_sha256','release','cut','root','pool_k']:
   assert key(r[k])==key(q[k]),(tag,k)
  assert len(q['ordered'])==r['pool_k']
  if r['pool_k']:positive.add(tag[0])
  for j,(a,b)in enumerate(zip(r['ordered'],q['ordered'])):
   assert key(a)==key(b),(tag,j)
 assert keys==set(expected) and len(positive)==1861
 return len(keys)
def bad(v):
 try:verify_pool(v)
 except (AssertionError,KeyError,TypeError,ValueError):return True
 raise AssertionError('unexpected PASS')
def test():
 assert dg('units365.jsonl')==rd('weight365.json')['units']==rd('gloo365.json')['slots']
 assert rd('gloo365.json')['worst_error']<1e-6
 assert dg('order365.jsonl')==rd('order365.json')['order']and dg('probes365.jsonl')==rd('rates365.json')['probes']
 assert len(list(rows('probes365.jsonl')))==4
 a=list(rows(O/'long363.jsonl'));b=list(rows('order365.jsonl'));by=defaultdict(list)
 assert len(a)==len(b)==4376 and sorted(w['draw']for w in b)==list(range(4376))
 for i,z in enumerate(b):
  d=a[z['draw']];assert z['dest']==i and z['step']==a[i]['step'] and z['draw_sha256']==key(d) and z['pdb']==d['p']and z['rank']==d['rank']==a[i]['rank']
  by[z['step']].append(z['pdb'])
 assert set(by)==set(range(1,501))and all(len(set(v))==len(v)for v in by.values())
 ref=list(rows('poolref365.jsonl'));ok=verify_pool(ref)
 first=next(x for x in ref if x['pool_k']==20)
 import copy
 trials={}
 for name in ['query_sha256','query_assembly_sha256','cut','root','entity','mapping','order','drop_tail','duplicate','omitted_K0']:
  y=copy.deepcopy(first);o=y['ordered'];t=[y]
  if name=='mapping':o[0][4]='0'*64
  elif name=='order':o[0],o[1]=o[1],o[0]
  elif name=='drop_tail':y['pool_k']=len(o)-1;o.pop()
  elif name=='duplicate':t+=[y]
  elif name=='omitted_K0':t=[x for x in ref if x['pool_k']>0]
  else:y[name]='bad'
  # Ensure a mutation cannot be rejected solely by an incomplete fixture.
  if name!='omitted_K0':t+=[x for x in ref if x is not first]
  trials[name]=bad(t)
 a=sum(x['L']**2*x['pool_k'] for x in ref)
 emit('qa365.json',dict(queries=ok,negative=trials,paired_steps=len(by),dense_full_111_fp32_GiB=a*444/2**30,dense_peak_111_fp32_GiB=max(x['L']**2*x['pool_k']for x in ref)*444/2**30,scope='Metadata comparison and consistency only. No producer pack or coordinates validated here.'))
if __name__=='__main__':
 if len(sys.argv)==1:test()
 elif len(sys.argv)==2:print('metadata only PASS',verify_pool(rows(sys.argv[1])))
 else:raise ValueError('optional normalized ledger JSONL only')

