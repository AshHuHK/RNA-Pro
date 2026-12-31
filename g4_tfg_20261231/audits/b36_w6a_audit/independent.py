"""Cross-precision count check plus exploratory C2'/C3'/C4' sugar stereochemistry."""
from tables import *
from grade import SAFETY_KEYS
sys.path[:0]=[str(A/'cpu'),str(B12)]
import checks,stereo
assert Path(checks.__file__).parent==A/'cpu' and Path(stereo.__file__).parent==B12
def process(j):
    v,k,s,e,stage=j
    p=arm(v,k,s,e);seq0=seq(k)
    x,ions=checks._load(p,stage,seq0,{'RNA':None,'K2':'K','LI2':'LI'}[e])
    a=checks.safety(x,ions,seq0)
    sub=defaultdict(dict)
    for (i,n),w in x.items():sub[i][n]=w
    ideal=load(B12/'ideal_signs.json')
    bad=Counter();ev=[]
    for i,r in sub.items():
        vals=stereo.values(r,seq0[i])
        assert len(vals)==4
        for center,z in vals.items():
            if ideal[seq0[i]][center]*z<=0:
                bad[center]+=1;ev.append([i+1,seq0[i],center,z])
    assert bad["C1'"]==a['c1_chirality_nonpos']
    return a,dict(length=len(seq0),bad1=bad["C1'"],bad2=bad["C2'"],bad3=bad["C3'"],bad4=bad["C4'"],sugar_events1=ev)
def compare(v):
    b=read_result([v]);rs=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j,(a,stereo1) in zip(b,pool.map(process,b)):
            r=b[j]
            diff={f:[a[f],r[key]] for f,key in SAFETY_KEYS.items() if f in a and a[f]!=r[key]}
            assert len(set(a)&set(SAFETY_KEYS))>=14
            assert not diff,(j,diff)
            rs.append(dict(version=v,id=j[1],seed=j[2],entity=j[3],stage=j[4],matched=len(set(a)&set(SAFETY_KEYS)),
                           safe7_full=r['safe7_full'],safe_path=r.get('safe_path_full'),**stereo1))
    print(v,len(rs),'CPU FP32 and FP64 counts identical',sum(r['matched'] for r in rs))
    for t in STAGES:
        sub=[r for r in rs if r['stage']==t]
        print(t,len(sub),[sum(r['bad'+str(i)] for r in sub) for i in range(1,5)])
    out(v+'_sugar_precision',rs)
if __name__=='__main__':
    check_process()
    for v in sys.argv[1:]:compare(v)
