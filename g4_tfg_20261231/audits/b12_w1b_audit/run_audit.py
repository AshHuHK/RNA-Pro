from summarize12 import *
import time
def scan():
    return {p.name:dict(n=len(checked(p)),sha=sha(p/'SHA256SUMS')) for p in [A11,E12]}
def run():
    start=time.monotonic();locks()
    assert not (D/'SHA256SUMS').exists()
    gate(A11/'run1');gate(E12/'run1')
    rep=cross()
    print('CROSS',rep)
    g=list(jobs())
    assert len(g)==len(set(g))==124 and len([j for j in g if j[3] in (J1,J2,CJ1,CJ2)])==32
    m=scan()
    rs=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,row in zip(g,pool.map(score,g)):
            rs.extend(row)
            print(len(rs),*j,row[1]['hits'],row[1]['safe_valid_full'],row[1]['safe_path_full'])
    assert len(rs)==248
    prev={(r['id'],r['seed']):r for r in load(B6/'native.json')}
    for z in rs:
        if z['stage']=='raw' and z['arm']==REPAIR:
            base=prev[z['id'],z['seed']]
            assert all(base[key]==z[key] for key in ('pred_sha','rms_core_AA','clashscore','hits','valid','lt20','tape'))
    locks();assert scan()==m
    dump('manifests',m);dump('cross',rep)
    summary(rs)
    print('PASS',len(rs),time.monotonic()-start)
if __name__=='__main__':run()
