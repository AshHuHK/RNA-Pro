"""Compare the actual one-based optimizer LR convention. No efficacy claim."""
from tools365 import *
import types
assert 'def lr_lambda' in frag(749,753)
def plan(n,w,f,peak):
 scope={'args':types.SimpleNamespace(total_steps=n,warmup_steps=w),'math':math}
 exec(frag(749,753).replace('0.1 + 0.9',repr(f)+' + '+repr(1-f)),scope)
 a=np.asarray([scope['lr_lambda'](i) for i in range(n)])*peak
 assert abs(a[0]-peak/w)<1e-13 and abs(a[w-1]-peak)<1e-13 and a[-1]>=peak*f and a[-1]<peak*(f+.0001)
 return a
s=plan(3500,100,.1,2e-5)
def info(m):
 a=plan(500,25,.20,m*1.e-6)
 # coefficient of the j-th displacement in the final EMA
 ema=1-.99**np.arange(500,0,-1)
 return dict(peak_micro=m,first=a[0],peak_step=25,last=a[-1],sum=a.sum(),rms=np.mean(a*a)**.5,above_s1_end=int((a>s[-1]).sum()),first_above=int(np.where(a>s[-1])[0][0]+1),pct_all=100*a.sum()/s.sum(),pct_tail500=100*a.sum()/s[-500:].sum(),pct_tail1000=100*a.sum()/s[-1000:].sum(),ema_same_dir=np.dot(a,ema),ema_uncorr=np.linalg.norm(a*ema),ema_parent=.99**500)
z=list(rows(O/'long363.jsonl'))
assert len(z)==4376 and dg(O/'long363.jsonl')==rd(O/'long363.json')['schedule']
table=defaultdict(list)
for x in z:table[x['step']].append(x)
assert len(table)==500 and sum(len(x)==10 for x in table.values())==188
duplicates=[];case=[]
for j,b in sorted(table.items()):
 assert len({x['cycles']for x in b})==1 and len(b)in {8,10}
 assert all(sum(x['rank']==r for x in b)==len(b)//2 for r in (0,1))
 if len(set(x['p']for x in b))!=len(b):duplicates.append([j,Counter(x['p']for x in b).most_common(1)[0]])
for v in [rd(O/'stress363.json')['cases'][3]]+rd(O/'dense363.json')['cases']:
 h={k:v[k]for k in ('pdb','source','step','i','rank','cycles','L','atoms','nmsa','depth','rn')}
 if v['source']=='historical':
  d=rd(F0/'schedule.json')['slots'][v['i']]
  assert d['pdb_id']==v['pdb']=='7u2h';h.update(tag=d['slot_seed_tag'],parent=d['slot_idx'],source_sha=dg(F0/'schedule.json'))
 else:
  d=z[v['i']];assert d['p']==v['pdb'] and d['step']==v['step']and d['alt']['atoms']==v['atoms']
  h.update(tag=d['tag'],parent=d['parent'],source_sha=TAPE,paired_base=d['base'],paired_alt=d['alt'],with_aux=len(table[v['step']])==10)
 case.append(h)
dump('probes365.jsonl',case)
buckets={}
for name,gate in [('RNA_all',lambda c:c['domain']=='RNA'),('RNA_all_chains_le512',lambda c:c['domain']=='RNA'and max(x['len']for x in c['rna_chains'])<=512),('assembly_le512',lambda c:c['n_tokens']<=512),('RNA_assembly_le512',lambda c:c['domain']=='RNA' and c['n_tokens']<=512),('all_chains_le512',lambda c:max(x['len']for x in c['rna_chains'])<=512),('RNP_all_chains_le512',lambda c:c['domain']=='RNP'and max(x['len']for x in c['rna_chains'])<=512)]:
 a=[x for x in z[:4000]if gate(catalog[x['p']])]
 b=[x for x in a if x['base']['ix']!=x['alt']['ix']]
 buckets[name]=dict(count=len(a),changed=len(b),pdb=len(set(x['p']for x in a)),changed_pdb=len(set(x['p']for x in b)))
assert buckets['assembly_le512']['changed']==0
emit('rates365.json',dict(host_end=s[-1],stage1_sum=s.sum(),s1last500=s[-500:].sum(),s1last1000=s[-1000:].sum(),branches=[info(5),info(3)],study_slots=dg(O/'long363.jsonl'),probes=dg(Z/'probes365.jsonl'),buckets=buckets,duplicated_pdb_in_step=duplicates,scope='schematic unit updates, pre-registered design only'))

