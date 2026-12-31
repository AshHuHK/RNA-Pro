"""Offline signed contrasts and diagnostic confidence rankings, no selection for admission."""
import csv,sys,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).resolve().parent
def read(k):
    with (D.parent/'offline'/(k+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def emit(name,rows):
    with (D/(name+'.tsv')).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def val(x):
    if x in ('True','False'):return int(x=='True')
    return float(x)
def group(rows,keys):
    a=defaultdict(list)
    for r in rows:a[tuple(r[k] for k in keys)].append(r)
    return sorted(a.items())
def mean(x):return float(np.mean(np.asarray(x,dtype=np.float32)))
def ident(r):return r['entity']+'_'+r['arm']
M=('safe_valid','safe_path','hits','ext_safe_valid','ext_safe_path','ext_hits','core','clashscore')
rows=read('rows')
old=read('controls_w1b')
assert len(rows)==152 and len(old)==14
pairs=read('paired')
details=[]
for (n,c,s,l),g in group(rows+old,['id','cohort','seed','label']):
    m={ident(t):np.array([val(t[k]) for k in M],dtype=np.float32) for t in g}
    assert len(m)==len(g)==(11 if c=='new5' else 4)
    delta={r['term']:np.asarray([float(r[k]) for k in M],dtype=np.float32)
           for r in pairs if r['id']==n and r['seed']==s and r['label']==l}
    if c=='new5':
        delta['LI2_vs_RNA_no_force']=m['LI2_NoForceV2']-m['RNA_NoForceV2']
        delta['LI2_vs_RNA_x_Hog']=m['LI2_HogOnly']-m['RNA_HogOnly']-delta['LI2_vs_RNA_no_force']
        assert len(delta)==23
    else:assert len(delta)==5
    for name,x in delta.items():
        x[-2:]*=-1
        details.append(dict(id=n,cohort=c,seed=s,label=l,contrast=name,**dict(zip(M,x))))
emit('signed_delta',details)
effects=[]
for (n,c,l,h),g in group(details,['id','cohort','label','contrast']):
    order=sorted(g,key=lambda r:int(r['seed']))
    x={k:mean([r[k] for r in order]) for k in M}
    effects.append(dict(id=n,cohort=c,label=l,contrast=h,n=len(g),**x,
              path_delta=','.join(str(int(r['safe_path'])) for r in order),
              ring_delta=','.join(str(int(r['safe_valid'])) for r in order)))
    if l=='polished' and '_x' in h:print(n,c,h,'path rings edges -RMSD',*[round(x[k],3) for k in ('safe_path','safe_valid','hits','core')])
emit('signed_mean',effects)
selected=[]
for (e,a,l),g in group([r for r in rows if r['cohort']=='new5'],['entity','arm','label']):
    g=sorted(g,key=lambda r:int(r['seed']))
    assert len(g)==5
    scores=[]
    for r in g:
        p=D.parent/'results'/r['id']/r['seed']/(ident(r)+'_a'+('00' if float(r['eff_amp'])==0 else '12'))
        key=l+'_conf.json'
        manifest=dict(reversed(line.split('  ',1)) for line in (p/'SHA256SUMS').read_text().splitlines())
        assert hashlib.sha256((p/key).read_bytes()).hexdigest()==manifest[key]
        score=json.loads((p/key).read_text())['ranking_score']
        assert np.isfinite(score) and score==float(r['ranking_score'])
        scores.append(score)
    f=max(range(len(g)),key=lambda i:scores[i])
    item=dict(entity=e,arm=a,label=l,top_seed=g[f]['seed'],top_path=g[f]['safe_path'],top_rings=g[f]['safe_valid'],
              n_paths=sum(val(r['safe_path']) for r in g),n_safe_rings=sum(val(r['safe_valid']) for r in g),
              paths=','.join(str(val(r['safe_path'])) for r in g),rings=','.join(r['safe_valid'] for r in g),
              scores=','.join(map(str,scores)),cores=','.join(r['core'] for r in g))
    selected.append(item)
    if l=='polished':print(e,a,item['paths'],item['rings'],item['top_seed'],item['top_path'])
emit('same_arm_ranking',selected)
for (label,),g in group(rows,['label']):
    print(label,'N',len(g),'mean probe',mean([float(r['clashscore']) for r in g]))
    print({k:sum(val(r[k]) for r in g) for k in ('all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20','ccd_bond_outliers','o3p_gt2','o3p_lt13','o3p_missing','c1_chirality_nonpos','safe')})
diff=[]
for key,g in group(rows,['id','seed','entity','arm']):
    assert len(g)==2
    pair={r['label']:r for r in g}
    diff.append([float(pair['polished'][k])-float(pair['raw'][k]) for k in ('core','clashscore')])
print('polished minus raw core, probe',np.asarray(diff,dtype=np.float32).mean(0),'probe sign',Counter(np.sign(v).item() for u,v in diff))
