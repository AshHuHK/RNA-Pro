"""Independent, CPU-only, no package or predictor imports."""
from pathlib import Path
import os,sys,itertools,hashlib,time,csv,json,datetime,collections,math,re,subprocess
from statistics import mean,median
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,gemmi
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;U=D.parent;T=U.parent;E=T/'exp';W=U/'hp3_w1_audit'
A=E/'hp3_w2_foldbench_v2';B=E/'hp3_w2_foldbench_v1def';DEV=E/'hp3_w1_dev'
ROOT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai')
PRED={'v2':A,'v1def':B}; MODES=('raw','v31','v4_allh');SEEDS=range(20270201,20270204)
WEIGHTS={'v2':'8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599','v1def':'2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04'}
WHEEL='6e8aae53d3ee8787b93d8ddc9401606a04fca550ab9d8c7e83db8a0d61a25536'
INPUT='5fe2525059e93836b010f9f6f0099ecc6df68c97ff3252740002ec19d4fe0102'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and D.name=='hp3_w2_audit'
def stop():
    if (T/'PAUSE').exists() or (T/'STOP').exists():raise SystemExit(3)
stop()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):
    assert sha(p)==h,(p,h)
    return p
def hb(buf):return hashlib.sha256(buf).hexdigest()
def hh(a):return hb(a.tobytes())
def eq(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def js(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    if isinstance(v,set):return sorted(v)
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v))
def dump(v):return json.dumps(v,ensure_ascii=False,default=js,sort_keys=True,allow_nan=False)
def load(p):return json.loads(p.read_bytes())
def read(p):return list(csv.DictReader(p.read_text().splitlines(),delimiter='\t'))
def guard(p):
    stop();assert p.resolve().is_relative_to(D) and not (D/'SHA256SUMS').exists()
    p.parent.mkdir(parents=True,exist_ok=True)
def put(p,v):
    buf=dump(v)+'\n'
    if p.exists():
        assert p.read_text()==buf,p
        return
    guard(p)
    with p.open('x') as f:f.write(buf)
def table(p,rs):
    assert rs;guard(p)
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for v in rs:w.writerow({q:dump(x) if isinstance(x,(list,tuple,set,dict)) else x for q,x in v.items()})
def verify(p,signature=None):
    file=p/'SHA256SUMS'
    if signature:check(file,signature)
    seen=set()
    for line in file.read_text().splitlines():
        h,s=line.split('  ',1);q=(p/s).resolve()
        assert q.is_relative_to(p) and q not in seen,q
        check(q,h);seen.add(q)
    assert seen
    return dict(n=len(seen),sha=sha(file))
def npz(q):
    with np.load(q,allow_pickle=False) as ds:return dict(ds)
def rows(b,t,keys):return [tuple(map(gemmi.cif.as_string,z)) for z in b.find('_'+t+'.',keys.split())]
check(W/'SHA256SUMS','95d5214d91273095cadf1642ac420c9d4068430784cbe2a0746c14936fb22ee3')
manifest=read(check(W/'foldbench_w2_manifest.tsv','e803c32549f9630f0866dccb4e6ab5c151dce67efb0f0828c6486f82739ec503'))
descs=load(check(W/'foldbench_inputs.json',INPUT))
cases={v['name']:r for r,v in zip(manifest,descs,strict=True)}
assert list(cases)==[f'fb{x:02}' for x in range(1,10)]
def info(k):
    r=cases[k];lab={'fb03':'related','fb09':'partial'}.get(k,r['panel'])
    return dict(code=k,target=r['id'],ordinal1=r['ordinal1'],stratum=r['stratum'],panel=lab)
def folder(base,k,s):return PRED[base]/'results'/k/str(s)
def cli(base,k,s,m,rep='first'):return PRED[base]/'cli/outputs'/k/str(s)/m/rep
def tag(base,k,s):return f'{base}_{k}_{s}'
def ready(base,k,s):
    return (folder(base,k,s)/'SHA256SUMS').is_file() and all((cli(base,k,s,m).parent/'pair.json').is_file() for m in MODES[1:])
