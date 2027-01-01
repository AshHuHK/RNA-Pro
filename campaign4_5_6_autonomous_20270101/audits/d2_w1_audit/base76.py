from pathlib import Path
import os,sys,collections,re,hashlib,json,csv,math,io,itertools,datetime
from functools import lru_cache
import gemmi,numpy as np
D=Path(__file__).resolve().parent;T=D.parents[1];U=D.parent;E=T/'exp';A72=E/'d2_a72_audit';B73=U/'d2_b73_review';A=E/'d2_w1_2a'
assert D.name=='d2_w1_audit' and os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
def stop():
    if (T/'STOP').exists() or (T/'PAUSE').exists():raise SystemExit(3)
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def check(f,h):
    assert sha(f)==h,f
    return f
def load(f):return json.loads(f.read_bytes())
def read(f,sep='\t'):
    with f.open() as r:return list(csv.DictReader(r,delimiter=sep))
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def js(o):
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,Path):return str(o)
    if isinstance(o,set):return sorted(o)
    raise ValueError(type(o))
def dump(x):return json.dumps(x,default=js,allow_nan=False,sort_keys=True,ensure_ascii=False)
def writable(q):
    stop()
    assert q.resolve().is_relative_to(D) and q.resolve()==q and not (D/'SHA256SUMS').exists()
    q.parent.mkdir(exist_ok=True,parents=True)
def put(f,x):
    writable(f)
    with f.open('x') as h:h.write(dump(x)+'\n')
def table(f,rows,cols=None):
    writable(f)
    with f.open('x') as h:
        w=csv.DictWriter(h,fieldnames=cols or list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:dump(x) if type(x) in [list,tuple,set,dict] else x for k,x in r.items()})
def cat(b,tab,names):
    return [tuple(map(gemmi.cif.as_string,r)) for r in b.find('_'+tab+'.',names.split())]
R=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
C=R/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA'
RAW=R/'template_data/mmcif'
CAL=check(C/'pdb_release_dates_NA.csv','66b99fab2a2a38e5c262894a3b2dc386aeafd5832185c099d8d72face353c6f9')
days=collections.defaultdict(list)
for r in read(CAL,','):days[r['Entry ID']].append(r['Release Date'])
B69=U/'if4_w1_audit'
B68=E/'if4_w1_p0'
def path(k):
    day,=days[k]
    assert '1900-01-01'<=day<='2021-09-30' and re.fullmatch('[A-Z0-9]{4}',k)
    f=RAW/(k+'.cif')
    assert f.resolve().parent==RAW.resolve()
    return f
def cif(k):
    b=gemmi.cif.read_file(str(path(k))).sole_block()
    assert b.name.upper()==k and [d for n,d in cat(b,'pdbx_audit_revision_history','ordinal revision_date') if n=='1']==days[k],k
    return b
def kmers(s):return {s[i:i+20] for i in range(len(s)-19)}
stop()
