"""Replay exhaustive FP32 assignments with an independent ordering on logged distances."""
import numpy as np
from pathlib import Path
import sys,os,json
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'src'))
from test_set_match import coord_oracle,well,four
F=np.float32

def octet(x):
    return four(x[...,:4])+four(x[...,4:])
def main():
    idx=coord_oracle(12)
    total=0
    maxdelta=0.
    direct_deltas=[]
    extra_ties=0
    issues=[]
    for item in json.loads((BASE/'unique_sets.json').read_text())['entries']:
        if len(item['S'])!=12:continue
        for arm in ('C','T'):
            d=BASE/'results'/item['id']/str(item['seed'])/item['uid']/arm
            if '--partial' in sys.argv and not (d/'SHA256SUMS').exists():continue
            rows=json.loads((d/'forces.json').read_text())+list(json.loads((d/'diagnostics.json').read_text()).values())
            assert len(rows)==68
            for i,row in enumerate(rows):
                c=row['coord']
                v=octet(well(np.array(c['all_d'],dtype=F).ravel(),2.5,3.2)[idx])
                penalty=well(F(c['kk']),3.,4.)
                raw=v[:,0]+v[:,1]+penalty
                # Compare both FP32 operations. CUDA scalar division here uses the rounded reciprocal.
                reciprocal=F(1.)/F(17.)
                scaled=raw*reciprocal
                selected=octet(well(np.array(c['contacts'],dtype=F),2.5,3.2))
                selected_raw=selected[0]+selected[1]+penalty
                actual=selected_raw*reciprocal
                direct_deltas.append(float(abs(selected_raw/F(17.)-F(c['loss']))))
                extra_ties+=int(selected_raw!=raw.min())
                assert scaled.dtype==F and actual==scaled.min()
                delta=float(abs(actual-F(c['loss'])))
                maxdelta=max(maxdelta,delta)
                if delta or c['ties']!=int((scaled==actual).sum()):
                    issues.append((item['uid'],arm,i,delta))
                total+=1
    print('Coord 12G exhaustive CPU replay',total,'max loss delta',maxdelta,'mismatch count',len(issues),issues[:4])
    print('Direct /17 vs CUDA logged loss',sum(t!=0 for t in direct_deltas),'nonzero, max',max(direct_deltas,default=0.))
    print('Nonminimal before FP32 scaling but tied after',extra_ties)
    assert not issues
if __name__=='__main__':main()
