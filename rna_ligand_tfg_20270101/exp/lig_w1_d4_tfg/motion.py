"""Reference-free displacement from W0, not a measure of accuracy."""
import numpy as np
from collections import defaultdict
from statistics import mean
from summarize import D,load,sha,out
def rms(a):
    return float(np.mean(np.sum(a*a,axis=-1),dtype=np.float32)**np.float32(.5))
def shift(x,y,c1,r):
    # Labeled-atom comparison, proper all-C1' rigid superposition only.
    m=x[c1].mean(0);n=y[c1].mean(0)
    u,_,vh=np.linalg.svd((x[c1]-m).T@(y[c1]-n))
    if np.linalg.det(u@vh)<0:u[:,-1]*=-1
    rot=u@vh
    assert np.linalg.det(rot)>.999 and rot.dtype==x.dtype==y.dtype==np.float32
    dx=((x-m)@rot+n)-y
    return dict(c1_motion=rms(dx[c1]),rna_motion=rms(dx[:r]),lig_motion=rms(dx[r:]),
        lig_center_motion=float(np.linalg.norm(dx[r:].mean(0))))
def main():
    groups=defaultdict(list);allrows=[]
    for p in sorted((D/'poses/v2').glob('*/*/Diag_*/meta.json')):
        t=load(p)
        r=t['n_rna']
        for state in ('raw','fixed_budget','with_rollback'):
            with np.load(p.parent/(state+'.npz')) as z:
                xyz=z['xyz'][0]
                c1=np.flatnonzero((z['atom_name']=="C1'") & (z['token']<t['nucleotide_count']))
            with np.load(p.parent.parent/'NoForce'/(state+'.npz')) as z:base=z['xyz'][0]
            assert len(c1)==t['nucleotide_count']
            a=shift(xyz,base,c1,r)
            allrows.append(dict(target=t['name'],seed=t['seed'],arm=t['arm'],state=state,**a))
            groups[state,t['arm']].append(a)
    assert len(allrows)==135
    rows=[dict(state=k,arm=arm,n=len(g),**{v:mean(x[v] for x in g) for v in g[0]}) for (k,arm),g in sorted(groups.items())]
    out(D/'motion.tsv',allrows)
    out(D/'motion_summary.tsv',rows)
    for q in rows:
        if q['state']=='raw':print(q['arm'],q['n'],*(round(q[v],4) for v in ('c1_motion','lig_motion','lig_center_motion')))
if __name__=='__main__':main()
