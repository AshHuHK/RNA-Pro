"""Verify evidence after both de-novo annotation and thermodynamic generation."""
import hashlib,collections,json,sys,csv,os
from pathlib import Path
from offline import W,guard
guard([])
from network import LW,phys,lines,load,sha
P=W/'prep'
assert not (P/'SHA256SUMS').exists()
R=lines(P/'ids.jsonl');b={x['id']:x for x in lines(P/'bpp.jsonl')}
assert len(R)==len(b)==712 and len({r['id'] for r in R})==712
stats=[]
for r in R:
    k=r['id'];z=load(P/'labels'/(k+'.json'));m=phys(b[k]);n=sum(map(len,r['seq']))
    assert z['id']==k and z['sha']==r['sha_cif'] and len(m)==n
    names=sorted(z['valid']);assert all(''.join(r['seq'])[i] in 'ACGU' for i in names)
    assert len(names)==len(set(names))
    assert set(map(tuple,z['joint']))==set(map(tuple,z['fr']))&set(map(tuple,z['rna']))
    assert all(i in names and j in names and i<j and a in LW for i,j,a in z['fr']+z['rna'])
    assert all(all(i>=1 and h>=1 and h<=q['n_seq'] for i,h in q['map']) for q in z['positions'])
    nz=collections.Counter(a for i,j,a in z['joint'])
    stats.append(dict(id=k,split=r['split'],length=n,chains=len(r['seq']),valid=len(names),observed=sum(q['n_observed'] for q in z['positions']),
        standard=sum(q['n_exact'] for q in z['positions']),hybrid=sum(not q['canonical_polymer'] for q in z['positions']),
        realigned=sum(q['rule']!='observed' for q in z['positions']),unknown=''.join(r['seq']).count('N'),ref1=r['ordinal1'],n_cww=nz['cWW'],
        n_nc=len(z['joint'])-nz['cWW'],n_fr=len(z['fr']),n_rna=len(z['rna']),**{k:nz[k] for k in LW}))
for s in ('train','dev'):
    t=[r for r in stats if r['split']==s]
    print(s,len(t),max(r['ref1'] for r in t),{k:sum(z[k] for z in t) for k in ['length','chains','valid','standard','hybrid','realigned','unknown','n_cww','n_nc','n_fr','n_rna']})
    print('LW18', {k:sum(z[k] for z in t) for k in LW})
    print('no valid bases',[q['id'] for q in t if q['valid']<2],'zero consensus',sum(q['n_cww']+q['n_nc']==0 for q in t))
with (P/'counts.tsv').open('x') as f:
    w=csv.DictWriter(f,delimiter='\t',fieldnames=stats[0],lineterminator='\n');w.writeheader();w.writerows(stats)
