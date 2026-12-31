"""Index all unambiguous observations in the fixed, paired V2 design."""
from pathlib import Path
import csv,sys
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).resolve().parent
def rows(key):
    with (D.parent/key).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def avg(vals):return np.mean(np.asarray(list(vals),dtype=np.float32))
def summ(q,k):return sum(int(r[k]) for r in q)
def split(g,ks):
    a=defaultdict(list)
    for r in g:a[tuple(r[k] for k in ks)].append(r)
    return sorted(a.items())
force=rows('trace/steps.tsv')
assert len(force)==2904
print('steps',len(force),'planes/masked',sum(int(r['planes'] or 0) for r in force),sum(int(r['plane_masked'] or 0) for r in force))
print('arm eff_amp steps mid_steps mean_actual_over_t_mid floor cap_inferred zero')
for (k,a),g in split(force,('arm','eff_amp')):
    mid=[r for r in g if float(r['env'])==1.]
    print(k,a,len(g),len(mid),avg(float(r['actual_over_t']) for r in mid),summ(g,'floor'),summ(g,'cap_inferred'),
          sum(float(r['actual_rms'])==0 for r in g))
print('vjp_floor cap_inferred zero',summ(force,'floor'),summ(force,'cap_inferred'),sum(float(r['actual_rms'])==0 for r in force))
coord=rows('cpu/coord_gaps.tsv')
print('coord matches polished')
for key,g in split([r for r in coord if r['labels']=='primary' and r['label']=='polished'],('id','entity','arm')):
    print(*key,summ(g,'contacts'),8*len(g),avg(float(r['midpoint_d']) for r in g))
scores=rows('offline/rows.tsv')
assert len(scores)==184
for (label,),g in split(scores,('label',)):
    print(label,'safe',Counter(r['safe'] for r in g),'mean probe',avg(float(r['clashscore']) for r in g))
    print('sum',{k:summ(g,k) for k in ('all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20','ccd_bond_outliers','o3p_gt2','o3p_lt13','o3p_missing','c1_chirality_nonpos')})
    for r in g:
        if label=='polished' and r['safe']=='False':print('failed',r['id'],r['entity'],r['arm'])
pairs=rows('offline/repair.tsv')
print('per-pair probe sign',Counter(np.sign(float(r['delta_clashscore'])).item() for r in pairs))
print('mean gain and changes', {k:avg(float(r[k]) for r in pairs) for k in ('delta_core','delta_clashscore')})
print('probe increased',[(r['id'],r['seed'],r['entity'],r['arm'],r['delta_clashscore']) for r in pairs if float(r['delta_clashscore'])>0])
print('fixed seed, no topology. id, entity, core, hits, safe_valid, ext_safe_valid, safe_path, clashscore')
fixed=[]
for (name,),g in split([r for r in scores if r['seed']=='20261231' and r['label']=='polished' and float(r['eff_amp'])==0],('id',)):
    assert len(g)==3
    row=dict(id=name)
    for e in ('RNA','K2','LI2'):
        r,=[r for r in g if r['entity']==e]
        for k in ('core','hits','safe_valid','ext_safe_valid','safe_path','clashscore'):
            row[e+'_'+k]=r[k]
    print(name,*[f"{r['entity']} {float(r['core']):.3f} {r['hits']} {r['safe_valid']} {r['ext_safe_valid']} {int(r['safe_path']=='True')} {float(r['clashscore']):.2f}" for r in g])
    fixed.append(row)
assert len(fixed)==12
with (D/'panel_fixed.tsv').open('w') as f:
    w=csv.DictWriter(f,list(fixed[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(fixed)
