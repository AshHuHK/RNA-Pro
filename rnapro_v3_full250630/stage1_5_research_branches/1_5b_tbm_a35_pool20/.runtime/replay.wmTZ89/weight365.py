"""Exact loss coefficients before gradient clipping on the CPU feasibility schedule."""
from tools365 import *
ds=list(rows(O/'h2fixed363.jsonl'));obs=list(rows(O/'h2draw363.jsonl'))
assert dg(O/'h2draw363.jsonl')==rd(O/'h2use363.json')['draws'] and dg(O/'h2fixed363.jsonl')==rd(O/'h2fixed363.json')['sha']
assert len(obs)==len(set(x['i']for x in obs))==1424
steps=defaultdict(list)
for a in obs:
 d=ds[a['i']];assert not d['drop'] and d['positive']and a['pdb']==d['p']and a['owner']==d['owner'] and a['step']==d['step'] and a['drawn']
 steps[d['step']].append(dict(i=d['i'],root=d['g'],pdb=d['p'],owner=d['owner'],proxy=sum(z['m']**2 for z in a['drawn'])))
def report(c):
 m=sum(c.values());q={g:x/m for g,x in c.items()}
 return dict(roots=len(q),share4e8k=q.get('4e8k',0),share1a34=q.get('1a34',0),largest=Counter(q).most_common(6),ess=1/sum(x*x for x in q.values()))
stats={k:Counter()for k in ['support_square','per_assembly','global_mean','lr_scaled','ema_lr_scaled','rank_means','within_step_proxy']}
count=Counter();freq=Counter();solo=Counter();only=Counter();per=defaultdict(list);out=[]
U=len(steps);assert U==486
for u,(j,v) in enumerate(sorted(steps.items()),1):
 n=len(v);nr=Counter(z['owner']for z in v);tot=sum(z['proxy']for z in v)
 q=u/25 if u<=25 else .1+.45*(1+math.cos(math.pi*(u-26)/(U-25)))
 a=1-.99**(U-u+1)
 count[n]+=1;freq[len(nr)]+=1
 if n==1:solo[v[0]['root']]+=1
 if len(set(z['root']for z in v))==1:only[v[0]['root']]+=1
 for z in v:
  g=z['root'];per[g].append(z['pdb'])
  for k,x in zip(stats,[z['proxy'],1,1/n,q/n,q*a/n,1/(len(nr)*nr[z['owner']]),z['proxy']/tot]):stats[k][g]+=x
  out.append(dict(**z,step=j,update=u,n=n,local=nr[z['owner']],loss=1/n,ddp_mean_pre=2/n,lr_coeff=q))
assert abs(sum(stats['global_mean'].values())-486)<1e-9 and freq[1]==122
dump('units365.jsonl',out)
roots={g:dict(slots=len(p),pdb=len(set(p)),solo=solo[g],sole_root=only[g],**{k:c[g]/sum(c.values()) for k,c in stats.items()})for g,p in per.items()}
emit('rootunits365.json',roots)
# Sensitivity of sum of per-assembly L2 norms to a root-specific multiplier. Not measured gradients.
h=roots['4e8k']['global_mean']
emit('weight365.json',dict(source=dg(O/'h2draw363.jsonl'),units=dg('units365.jsonl'),rootunits=dg('rootunits365.json'),n_per_batch=count,ranks=freq,zero=500-U,summary={k:report(c)for k,c in stats.items()},excluding4e8k=report({g:t for g,t in stats['global_mean'].items() if g!='4e8k'}),diagnostic4e8k={r:r*h/(r*h+1-h) for r in [1,2,5,10,20,50]},scope='actual schedule coefficients, not gradient measurements, optimizer influence, or fold independence'))

