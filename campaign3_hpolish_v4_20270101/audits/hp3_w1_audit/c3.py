"""Offline, independent readout. Read-only ancestors, new files are local and exclusive."""
import sys,os,hashlib,csv,json,itertools,collections,math,ast,time,datetime,subprocess
from statistics import mean,median
from functools import lru_cache
from pathlib import Path
import numpy as np,gemmi
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
D=Path(__file__).resolve().parent;T=D.parents[1];E=T/'exp';U=D.parent
A=E/'hp3_w1_dev';PK=T/'pkg_hpolish_rna';M=PK/'hpolish_rna'
B39=U/'b39_w6b_audit';B46=U/'lig_w0_triage';B52=U/'lig_w2_audit';B55=U/'lig_w3_audit'
G4A=E/'w6b_v1def_confirm';G4B=E/'w6b_v1def_audit_runs'
C4={'v2':E/'lig_w2_confirm_v2','v1def':E/'lig_w2_confirm_v1def'}
W0={m:E/('lig_w0_'+m) for m in C4}
XR={m:E/('lig_w3_xray_'+m) for m in C4};I=E/'lig_w2_ion_d2'
BASE=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai')
FB=BASE/'GITHUB/FoldBench/targets';RNP=BASE/'Protenix_v1/data/foldbench/protein_rna/ground_truth_cif'
MM=BASE/'project/template_data/mmcif';CAL=BASE/'project/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and D.name=='hp3_w1_audit'
def stop():
    if any((T/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(3)
stop()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(q,h):
    assert sha(q)==h,(q,h)
    return q
def hashb(b):return hashlib.sha256(b).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def js(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    if isinstance(v,set):return sorted(v)
    raise ValueError(type(v))
def dump(v):return json.dumps(v,ensure_ascii=False,default=js,sort_keys=True,allow_nan=False)
def load(q):return json.loads(q.read_bytes())
def read(q,sep='\t'):
    with q.open() as h:return list(csv.DictReader(h,delimiter=sep))
def writable(q):
    assert q.resolve().is_relative_to(D) and not (D/'SHA256SUMS').exists()
    stop();q.parent.mkdir(parents=True,exist_ok=True)
def put(q,v):
    writable(q)
    with q.open('x') as f:f.write(dump(v)+'\n')
def table(q,v):
    writable(q);assert v
    with q.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for s in v for k in s)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in v:w.writerow({k:dump(x) if type(x) in (list,set,tuple,dict) else x for k,x in r.items()})
def verify(d,h=None,name='SHA256SUMS'):
    q=d/name
    if h:check(q,h)
    seen=set()
    for row in q.read_text().splitlines():
        dig,path=row.split('  ',1);file=(d/path).resolve()
        assert file.is_relative_to(d) and file not in seen,file
        check(file,dig);seen.add(file)
    assert seen
    return dict(sha=sha(q),n=len(seen),when=stamp())
def rows(b,t,keys):return [tuple(map(gemmi.cif.as_string,z)) for z in b.find('_'+t+'.',keys.split())]
@lru_cache(None)
def dates():
    check(CAL,'66b99fab2a2a38e5c262894a3b2dc386aeafd5832185c099d8d72face353c6f9')
    d=collections.defaultdict(list)
    for r in read(CAL,','):d[r['Entry ID']].append(r['Release Date'])
    return d
def allowed(k):
    day,=dates()[k]
    assert '2021-10-01'<=day<='2025-06-30' and k not in ('8VV2','9HRD','9HRF','9HRG'),(k,day)
    return day
def public(k):
    day=allowed(k);fp=MM/(k+'.cif');assert fp.resolve().parent==MM.resolve()
    block=gemmi.cif.read_file(str(fp)).sole_block()
    assert k==block.name and [v for i,v in rows(block,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[day]
    return block,day,sha(fp)
def npz(p):
    with np.load(p,allow_pickle=False) as v:return dict(v)
def eq(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
