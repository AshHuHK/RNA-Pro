"""Evaluate all 139 new runs plus seven archived baselines in fresh CPU subprocesses."""
from check15 import *
from stats15 import summary
from compare15 import compare
import time
def inventory():
    return {p.name:dict(n=len(checked(p)),sha=sha(p/'SHA256SUMS')) for p in [A14,E15,A11,B12]}
def audit():
    start=time.monotonic()
    assert not (D/'SHA256SUMS').exists()
    locks(True,True);before=inventory()
    gate(A14/'run1');gate(E15/'run1')
    rep=cross()
    print('CROSS',rep)
    control={(z['id'],z['seed'],z['stage']):z for z in load(B12/'endpoints.json') if z['entity']=='K2' and z['arm']==Z}
    results=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(j,pair) in enumerate(zip(JOBS,pool.map(score,JOBS)),1):
            q,k,s,e,a=j
            if q=='baseline':
                for v in pair:
                    base=control[k,s,v['stage']]
                    assert all(base[key]==v[key] for key in ('pred_sha','rms_core_AA','clashscore','hits','valid','safe_path_full','lt20','tape','full_lt15','full_lt20'))
            results.extend(pair)
            print('SCORED',i,*j,pair[1]['hits'],pair[1]['safe_valid_full'],pair[1]['safe_path_full'])
    assert len(results)==292
    for k,s in [(PRIMARY,s) for s in NEW]+list(extras()):
        f=[v for v in results if v['id']==k and v['seed']==s and v['stage']=='polished']
        assert len(f)==(18 if s in NEW else 8)
        assert len({v['tape'] for v in f if v['entity']!='RNA'})==1
        assert len({v['ref_tape'] for v in f})==1
        assert len({v['restart_sha'] for v in f if v['restart']})==int(s in OLD)
    locks(True,True);assert inventory()==before
    dump('manifests',before);dump('cross',rep)
    summary(results)
    import compaction
    compaction.compare(results)
    compare(results)
    print('PASS',len(results),time.monotonic()-start)
if __name__=='__main__':audit()
