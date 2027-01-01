"""Model-free W0 attainability proof on the frozen §68 strata, before any D2 model."""
from base73 import *
from statistics import median
pool=check(B68/'diagnostic/p0a.tsv','67be068068830f56579158dc1c66df375907a54c436ed1e9748f8cebb12920e9')
old=read(check(B69/'a_targets.tsv','f53c4fb379ed0a3f92b4b98b44ace13a35a2ce25e78f8c0dd083cb972400fd9e'))
expected={(r['id'],r['domain']):r for r in old if r['arm']=='TrueForce' and r['split']=='clean'}
counts=collections.defaultdict(collections.Counter)
# Use a single arm key only to collapse exact duplicates. No score field is consulted.
with pool.open() as f:
    for row in csv.DictReader(f,delimiter='\t'):
        if row['arm']!='TrueForce' or row['kind'] not in ('flex','rigid') or int(row['hard']):continue
        k=row['id'],row['domain']
        counts[k][row['kind'],int(row['strain']),int(float(row['lrms'])//2)]+=1
rows=[];summary=[]
for key,v in sorted(expected.items()):
    c=counts[key]
    n0,n1=(sum(v for (_,_,m),v in c.items() if m==b) for b in (0,1))
    pairs=sum(n*c[q,j,1] for (q,j,i),n in c.items() if i==0)
    assert [n0,n1,pairs]==list(map(int,[v['near'],v['mid'],v['pairs']]))
    hit=n0>=16 and n1>=16 and pairs>0
    assert hit==bool(int(v['coverage']))
    rows.append(dict(id=key[0],target=v['k'],domain=key[1],near=n0,mid=n1,matched_pairs=pairs,
                     score_upper=1.0 if hit else .5,can_pass=hit))
for dom in ['ref','pred']:
    t=[r for r in rows if r['domain']==dom];assert len(t)==8
    ceiling=sum(r['can_pass'] for r in t)
    delta=median(r['score_upper'] for r in t)-median(float(r['A']) for r in expected.values() if r['domain']==dom)
    info=dict(domain=dom,max_pass=ceiling,targets_required=6,can_pass=ceiling>=6,median_margin_vs_hand_upper=delta)
    print(info);summary.append(info)
table(D/'W0_ceiling.tsv',rows);put(D/'W0_ceiling.json',summary)
