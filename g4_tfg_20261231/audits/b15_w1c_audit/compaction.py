"""Analytic upper bound on matching primary rings by isotropic scaling of a control.

No synthetic structure is scored. The bounds ignore *all* safety gates and therefore
favor uniform scaling. Translation and global rotation preserve every tested distance.
"""
from common15 import *
from stats15 import idx,K,VR,PA,IDS_COLS
from distortion import paired as bond_changes
def bound(row):
    # A common positive multiplier must satisfy every distance and plane bound in a ring.
    dist=np.asarray(row['dist'],float).reshape(row['n_ring'],8)
    assert np.all(np.isfinite(dist)) and dist.min()>0
    spans=[]
    for ds,plane in zip(dist,row['plane']):
        spans.append((float(2.4/ds.min()),min(float(3.6/ds.max()),.65/max(plane,1e-14))))
    def maximize(maximum):
        # Closed intervals. Any nonempty intersection includes the largest of the lower bounds.
        return max([sum(a<=x<=b for a,b in spans) for x,_ in spans if x<=maximum]+[0])
    assert sum(a<=1<=b for a,b in spans)==row['valid']
    return dict(scale_intervals=spans,compress_upper=maximize(1.),scale_upper=maximize(math.inf))
def compare(rows):
    g=idx(rows);results=[];bonds=[]
    for k,s in [(PRIMARY,s) for s in NEW]+list(extras()):
        for t in STAGES:
            for a in ((G,H,S) if s in NEW else (S,SR)):
                x=g(k,s,t,K+a)
                for c in ((R if a==SR else Z),js[0]+a,js[1]+a):
                    y=g(k,s,t,K+c);bd=bound(y)
                    assert x['tape']==y['tape'] and x['restart_sha']==y['restart_sha']
                    results.append(dict(id=k,family=x['family'],group=x['target_group'],seed=s,stage=t,arm=a,control=c,
                        guide_safe_rings=x[VR],guide_safe_path=x[PA],control_raw_count=y['valid'],control_safe_rings=y[VR],
                        ratio_global=x['rg']/y['rg'],ratio_core=x['rg_core']/y['rg_core'],
                        beyond_compression=x[VR]>bd['compress_upper'],beyond_isotropic=x[VR]>bd['scale_upper'],**bd))
    for a,b in zip(rows[::2],rows[1::2]):
        d=bond_changes(a,b)
        bonds.append(dict(queue=a['queue'],entity=a['entity'],**d))
    assert len(results)==174 and len(bonds)==146
    output('bond_changes',bonds);output('compaction',results)
if __name__=='__main__':compare(load(D/'endpoints.json'))
