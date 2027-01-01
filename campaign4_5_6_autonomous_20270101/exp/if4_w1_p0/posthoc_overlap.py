"""Offline discrepancy audit of full versus common observed receptor masks only."""
from common import *
import numpy as np
sys.path.insert(0,str(D.parent/'if4_a65'))
import io_w0 as o
check()
print('id\tseed\tcommon_min\tcomplete_min\tcommon20\tfull20\textra20\textra_resids\textra_atoms')
for k,r,key,seq,ref,pr in o.data():
    if r['rank']!='1':continue
    x,u,_=o.pred(o.V/k/r['seed']/'L0/raw.npz',k,0)
    y,v=ref
    ca=[q for q in y if q[1]=="C1'"]
    a,b=[o.pts([p[q] for q in ca]) for p in [x,y]]
    near=o.ds(b,v).min(1)<=10
    aligned=o.align(b[near],a[near])(v)
    allkeys=sorted(x)
    common=np.array([q in y for q in allkeys])
    dist=o.ds(o.pts([x[q] for q in allkeys]),aligned)
    extra=sorted(set(allkeys[i] for i,j in zip(*np.where((dist<2)&~common[:,None]))))
    count=lambda d:int((d<2).sum())
    print(k,r['seed'],dist[common].min(),dist.min(),count(dist[common]),count(dist),count(dist[~common]),
          ','.join(str(i) for i in sorted({i for i,a in extra})),','.join(str(i)+'.'+a for i,a in extra),sep='\t')
