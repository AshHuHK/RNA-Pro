"""Independent pairwise counts and trajectory summaries from fixed score rows."""
from base75 import *
from statistics import mean,median
def run():
    assert not (T/'STOP').exists() and not (T/'PAUSE').exists()
    verify('scores.lock')
    arms=['full','TrueForce','RepulsionOnly','type','geo','dist','J_perm_DA','J_shift_stack','NonSpec_Compress','J_ortho_stack','infer_type','infer_geo']
    rank={(r['name'],r['layer']):r for r in rows('rank/targets.tsv') if r['view']=='clean'}
    gs={(r['name'],r['layer'],r['arm'],r['mask']):r for r in rows('direction_target.tsv') if r['kind']=='both'}
    assert len(rank)==16
    error=[];checks=0;direction=0
    for (n,l),r in rank.items():
        with np.load(D/f'data/{n}_ref.npz') as a,np.load(D/f'scores/{l}_{n}.npz') as sc:
            hard=a['hard'];L=a['L'];stratum=a['stratum']
            assert np.array_equal(sc['moved_mask'],(L>=2)&(L<4)) and np.array_equal(hard,sc['hard'])
            for arm in arms:
                energy=sc['E_'+arm]
                groups=[[],[]];npair=0
                for st in np.unique(stratum):
                    eligible=(stratum==st)&~hard
                    near=energy[eligible&(L<2)];mid=energy[eligible&(L>=2)&(L<4)]
                    if not len(near)*len(mid):continue
                    win=int((near[:,None]<mid[None,:]).sum())
                    tie=int((near[:,None]==mid[None,:]).sum())
                    size=len(near)*len(mid)
                    groups[int(st>0)].append((win+tie*.5)/size);npair+=size
                assert npair==int(r['pairs'])
                ok=npair>0 and min(sum((L<2)&~hard),sum((L>=2)&(L<4)&~hard))>=16
                q=mean(mean(c) for c in groups if c) if ok else .5
                error.append(abs(q-float(r[arm])))
                assert int(ok)==int(r['eligible'])
                checks+=1
                for mask in ('clean','all'):
                    rec=gs[n,l,arm,mask]
                    idx=(L>=2)&(L<4)
                    if mask=='clean':idx &= ~hard
                    d=sc['delta_'+arm][idx]
                    step=sc['step_'+arm][idx]
                    assert len(d)==int(rec['n']) and step.max()<=.100001
                    assert int(((step>1.e-7)&(d<0)).sum())==int(rec['improved'])
                    assert abs(median(d.tolist())-float(rec['med_delta']))<1e-12
                    direction+=1
    assert max(error)<1.e-10
    print('clean rank entries',checks,'max absolute difference with 12 significant digits',max(error))
    print('direction entries',direction,'exact counts and median checks PASS')
if __name__=='__main__':run()

