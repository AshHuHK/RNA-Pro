"""Offline-only comparison of two explicit ion positions against primary and extended gaps."""
from pathlib import Path
from itertools import permutations
import csv,sys,json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'offline'))
from score import Q,EXT,ROOT,SEQ,coord,ions,digest
with (D.parent/'offline/rows.tsv').open() as h:
    source=list(csv.DictReader(h,delimiter='\t'))
rows=[]
for r in source:
    key={k:r[k] for k in ['id','seed','entity','arm','eff_amp','label']}
    n=key['id']
    if key['entity']=='RNA' or n not in ('7Q48','7SXP'):continue
    folder='{entity}_{arm}_a'.format(**key)+f"{round(100*float(key['eff_amp'])):02d}"
    p=ROOT/n/key['seed']/folder
    f=p/(key['label']+'.npz')
    ion=p/(key['label']+'_ions.npz')
    assert digest(f)==r['sha'] and digest(ion)==r['ion_sha']
    x=coord(f,SEQ[n])
    z=ions(ion,key['entity'])
    meta=json.loads((p/'meta.json').read_text())
    if meta['oracle']:
        assert [sorted(q) for q in meta['rings']]==[sorted(q) for q in Q[n]]
    for name,q in [('primary',Q[n])]+([('extended',EXT[n])] if n in EXT else []):
        slots=[[x[j,'O6'] for j in sorted(a)+sorted(b)] for a,b in zip(q,q[1:])]
        pos=np.asarray(slots,dtype=np.float32)
        idx=np.asarray(list(permutations(range(2),len(slots))))
        d=np.linalg.norm(z[idx][:,:,None,:]-pos,axis=-1)
        score=np.mean((d-d.clip(2.5,3.2))**2,axis=(1,2))*np.float32(.5)
        best=int(score.argmin())
        for i,atom in enumerate(idx[best]):
            ds=d[best,i]
            layers=pos[i].reshape(2,4,3).mean(1)
            rows.append(dict(key,labels=name,rc=int(i<len(Q[n])-1 and meta['oracle']),gap=i,ion=int(atom),
               error=float(score[best]),midpoint_d=float(np.linalg.norm(z[atom]-layers.mean(0))),
               contacts=int(((2.5<=ds)&(ds<=3.2)).sum()),min_d=float(ds.min()),max_d=float(ds.max()),
               distances=json.dumps(ds.tolist())))
with (D/'coord_gaps.tsv').open('w') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
if '--final' in sys.argv:assert len(rows)==150
print('gaps',len(rows))
for r in rows:
    if r['labels']=='extended' and r['arm']=='CoordHog' and r['seed']=='20261231':
        print(r['label'],r['gap'],r['ion'],r['rc'],r['contacts'],r['midpoint_d'],r['min_d'],r['max_d'])
