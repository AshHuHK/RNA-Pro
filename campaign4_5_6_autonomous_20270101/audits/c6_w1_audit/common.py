import itertools,csv,datetime,hashlib,os,sys,json,time,math,collections,statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;T=D.parents[1];E=T/'exp';U=D.parent;A=E/'c6_w1_tts_v2';F=E/'c6_w1_fb_rfm';P=E/'hp3_w1_dev';W=E/'lig_w0_v2';C=U/'lig_w0_triage'
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']=='' and D.name=='c6_w1_audit'
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def stop():
    if any((T/n).exists() for n in ('STOP','PAUSE')):raise SystemExit(3)
stop()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    assert sha(p)==h,p
    return p
def verify(p,h=None):
    f=p/'SHA256SUMS';a=sha(f);seen=set()
    if h:assert a==h
    for row in f.read_text().splitlines():
        x,s=row.split(maxsplit=1);u=(p/s).resolve()
        assert u not in seen and u.is_relative_to(p) and not (p/s).is_symlink(),u
        check(u,x);seen.add(u)
    assert seen and sha(f)==a
    return dict(sha=a,n=len(seen))
def read(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def load(p):return json.loads(p.read_bytes())
def arr(p):
    with np.load(p,allow_pickle=False) as v:return dict(v)
def eq(x,y):return x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
def cv(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,set):return sorted(x)
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x))
def dump(z):return json.dumps(z,sort_keys=True,allow_nan=False,ensure_ascii=False,default=cv)
def init(p):
    stop()
    assert any(p.resolve().is_relative_to(r) and not (r/'SHA256SUMS').exists() for r in (D,F)),p
    p.parent.mkdir(parents=True,exist_ok=True)
def save(p,b):
    init(p)
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def put(p,z):save(p,(dump(z)+'\n').encode())
def tab(p,rs):
    init(p);assert rs
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rs:w.writerow({k:dump(v) if isinstance(v,(list,set,tuple,dict)) else v for k,v in r.items()})
KG='7EOI 7E9I 8D28 8U5J 8KHH 7TD7 8Q6N 9BZC'.split();GOOD=set(KG[-3:]);AA=['S0','S1','S2'];SD=range(20270101,20270106)
ALL=list(itertools.product(AA,KG,SD));MON=list(itertools.product(['F'],['fb%02d'%i for i in range(1,10)],range(20270301,20270304)))
def src(a,k,s):return (F/'results' if a=='F' else A/'raw'/a)/k/str(s)
def dest(a,k,s):return (F if a=='F' else D)/'v4'/a/k/str(s)
def seal(p):
    files=sorted(q for q in p.iterdir() if q.is_file() and q.name!='SHA256SUMS')
    save(p/'SHA256SUMS',''.join(sha(q)+'  '+q.name+'\n' for q in files).encode())
