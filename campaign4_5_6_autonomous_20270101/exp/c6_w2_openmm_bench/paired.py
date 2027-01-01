"""RNP cross-check using the two independent evaluations after the V4.2 freeze."""
from pathlib import Path as P
import json,csv,hashlib
from statistics import median
import numpy as np
A=P('../c6_w2_v42_dev')
assert __debug__ and not any(P('../..',f).exists() for f in ('STOP','PAUSE'))
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def load(p):return list(csv.DictReader(P(p).open(),delimiter='\t'))
def ident(r):return (r['base'],r['target'],r['seed'])
def dump(f,rows):
    with open(f,'x') as fout:
        w=csv.DictWriter(fout,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def avg(a):return float(np.mean(a,dtype=np.float32))
for path in (A/'freeze.sha256',P('eval/artifacts.sha256')):
    for ln in path.read_text().splitlines():
        h,k=ln.split('  ',1)
        assert sha(path.parent/k)==h,k
a={(ident(r),r['mode']):r for r in load(A/'eval/main/poses.tsv') if r['panel']=='rnp'}
b={ident(r):r for r in load('eval/pairs.tsv') if r['panel']=='rnp'}
assert len(a)==120 and len(b)==30
tests=['safe','safe_plus_pp','rr20','rp20','pp20','probe_clashes','sugar1','sugar2','sugar3','sugar4','bond_bad']
metrics=['i15','fnat','r30','c1']
modes=('raw','OpenMM','v4_allh','v42_allh','v42_rnp')
def fkey(k):
    return {'r30':'lddt30','backbone_move':'frozen_max','sidechain_move':'side_max'}.get(k,k)
def atom(r,m,k):
    if m=='OpenMM':return float(r['out_'+k])
    return float(a[ident(r),m][fkey(k)])
rows=[];dif={k:0. for k in metrics}
for key,r in b.items():
    assert r['status']=='success' and a[key,'raw']['raw_sha']==r['input_sha']
    assert a[key,'raw']['rank']==r['rank']
    for k in tests:
        assert int(r['raw_'+k])==atom(r,'raw',k),(key,k)
    for k in metrics:
        dif[k]=max(dif[k],abs(float(r['raw_'+k])-atom(r,'raw',k)))
        assert dif[k]<(2.e-4 if k=='c1' else 2.e-6),(key,k,dif[k])
    for m in modes:
        v=dict(mode=m,base=key[0],target=key[1],seed=key[2],rank=r['rank'])
        v.update({k:int(atom(r,m,k)) for k in tests})
        v.update({k:atom(r,m,k) for k in metrics+['backbone_move','sidechain_move']})
        for k in metrics+['safe','safe_plus_pp','probe_clashes']:
            v['d_'+k]=v[k]-(float(r['raw_'+k]) if m=='OpenMM' else atom(r,'raw',k))
        rows.append(v)
print('Agreed input bytes, rank, safety and geometry counts. Raw maximum differences',dif)
out=[]
for scope in ('all','top1'):
    for base in ('pooled','v1def','v2'):
        for m in modes:
            group=[r for r in rows if (scope=='all' or r['rank']=='1') and (base=='pooled' or r['base']==base) and r['mode']==m]
            arow=dict(scope=scope,base=base,mode=m,n=len(group))
            arow.update({k:sum(r[k] for r in group) for k in tests})
            arow.update({k:avg([r[k] for r in group]) for k in metrics+['d_'+k for k in metrics]})
            arow.update({k:max(r[k] for r in group) for k in ['backbone_move','sidechain_move']})
            arow['probe_rises']=sum(r['d_probe_clashes']>0 for r in group)
            out.append(arow)
            if scope=='all' and base=='pooled':print(m,*(arow[k] for k in ['safe','safe_plus_pp','rp20','pp20','probe_clashes','probe_rises','d_i15','d_fnat','d_c1']))
dump('rnp_detail.tsv',rows)
dump('rnp_matched.tsv',out)
