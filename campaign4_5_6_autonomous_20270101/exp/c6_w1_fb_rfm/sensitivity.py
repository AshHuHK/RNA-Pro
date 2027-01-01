from annotate79 import *
from statistics import mean
from collections import Counter
rs=load(F/'per_target.json');g=load(F/'geometry.json')
missing=[]
for i in load(F/'inventory.json'):
    if i['scope']=='exclude':continue
    k=i['pdb'];b=fold.public(k)[0]
    s=fold.polymer(b)[dict(fold.rows(b,'struct_asym','id entity_id'))['A']][1]
    x=fold.coords(b,{'A'})[0]['A']
    omitted=[]
    for j,c in enumerate(s,1):
        missing_atoms=reference.baseatoms[c]-{a for t,a in x if t==j}
        if missing_atoms:omitted.append([j,sorted(missing_atoms)])
    missing.append(dict(id=k,scope=i['scope'],n=len(s),missing_C1=i['missing'],n_incomplete_base=len(omitted),incomplete=omitted))
tab(F/'complete_bases.tsv',missing)
strict={r['id'] for r in missing if r['scope']=='standard' and not r['n_incomplete_base']}
assert len(strict)==5
summ=[]
for lab,sub in [('standard_C1',[u for u in rs if u['tier']=='declared_clean']),('all_bases',[u for u in rs if u['id'] in strict]),('title_and_declared',[u for u in rs if u['joint_primary']]),('RNA_only',[u for u in rs if u['tier']=='declared_clean' and not cinv[u['name']]['context']]),('terminal_GTP',[u for u in rs if u['tier']=='normalized'])]:
    q=dict(scope=lab,n=len(sub),members=[v['id'] for v in sub],independent_ID_count=len({v['declared'] for v in sub}),n_hits=sum(v['gt010'] for v in sub))
    for field in ('rfm_cww','v2_cww','v4_cww','bpp','mfe','gap','r30','c1','rfm_nc17','v2_nc17','v4_nc17','v4_r30','v4_c1'):
        q[field]=mean(v[field] for v in sub if v[field]!=None)
    print(lab,len(sub),*[round(q[k],5) for k in ('rfm_cww','v2_cww','bpp','gap','rfm_nc17','v2_nc17','c1')],q['n_hits'])
    summ.append(q)
tab(F/'sensitivity.tsv',summ)
ab=[]
for k in sorted(seqs):
    for s in range(20270301,20270304):
        x,y=[next(r for r in g if r['name']==k and r['mode']==m and r['seed']==s) for m in ('raw','v4')]
        ab.append(dict(id=x['id'],seed=s,rank=x['rank'],status=y['status'],dc1=y['c1']-x['c1'],dr30=y['r30']-x['r30'],dprobe=y['probe_clashes']-x['probe_clashes'],dclash=y['clashscore']-x['clashscore']))
tab(F/'v4_effects.tsv',ab)
print('Probe individual regressions',[(r['id'],r['seed'],r['dprobe']) for r in ab if r['dprobe']>0])
print('max absolute shift',max(abs(r['dc1']) for r in ab),max(abs(r['dr30']) for r in ab))
