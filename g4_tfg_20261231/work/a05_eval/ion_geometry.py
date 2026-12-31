"""Reference-free spatial diagnostics. No claim of chemical coordination."""
from pathlib import Path
import json,csv
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[1]/'exp/p0_ion_pilot'
rows=[]
for name in ('7Q48','7SXP'):
    for arm in ('K1','K2','LI2'):
        path=root/name/arm
        with np.load(path/'ions.npz') as q,np.load(path/'native.npz') as r:
            ions=q['xyz'][0]
            xyz=r['xyz'][0]
            names,tok=r['atom_name'],r['token']
            is_o6=names=='O6'
            distance=np.linalg.norm(xyz[None]-ions[:,None],axis=-1)
            for ix,ds in enumerate(distance):
                order=np.argsort(ds)
                idx=order[is_o6[order]][:8]
                rows.append(dict(id=name,arm=arm,ion=ix,nearest=str(tok[order[0]])+'_'+names[order[0]],
                             closest_A=float(ds.min()),RNA_lt15=int(sum(ds<1.5)),RNA_lt20=int(sum(ds<2)),
                             min_ion_ion_A='' if len(ions)==1 else float(np.linalg.norm(ions[0]-ions[1])),
                             O6_le_3p3=int(sum(ds[is_o6]<=3.3)),closest_O6_indices=tok[idx].tolist(),
                             closest_O6_A=ds[idx].tolist()))
with (out/'ion_geometry.tsv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
