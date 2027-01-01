import itertools,csv,datetime,hashlib,os,sys,json,time,math,collections,statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;T=D.parents[1];E=T/'exp';U=D.parent;A=E/'c6_w2_v42_dev';F=E/'c6_w2_fb_rnp_new';P=E/'hp3_w1_dev';W=E/'lig_w0_v2';C=U/'lig_w0_triage'
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']=='' and D.name=='c6_w2_audit'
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
HP=P/'pkg_hpolish_rna';NEW=A/'pkg_hpolish_rna_v020';OM=E/'c6_w2_openmm_bench'
M=E/'c6_w1_fb_rfm';R=U/'hp3_w1_audit';B62=U/'hp3_w2_audit'
INPUT=D/'inputs';PRED=D/'pred'
def meta():
 return {r['name']:r for r in load(F/'panel.json')}
def new_path(b,k,s):return F/'results'/b/k/str(s)
def products():
    for b in ('v2','v1def'):
        for i in range(1,7):
            for s in range(20270401,20270404):
                name=f'rx{i:02d}'
                yield b,name,s,f'n{int(b=="v1def")}{i}{s-20270400}'
def index():
    labels={};paths={}
    assert sha(M/'SHA256SUMS')=='fd29b4301e39d5a4cd975ffa568427b4f9a9aaafe75ddff34b80a8fed401328a'
    assert sha(R/'SHA256SUMS')=='95d5214d91273095cadf1642ac420c9d4068430784cbe2a0746c14936fb22ee3'
    for v in load(check(R/'inventory.json','f50dd92a4723deddb05ad972023a9818d55cb255523fd8ac76289ce2fee60a9e')):
        k=v['slug'];p=check(R/'inputs'/(k+'.cif'),v['cif_sha']);paths[k]=p
        labels[k]=dict(panel=v['panel'],base=v['base'],target=v['target'],seed=v['seed'],rank=v['rank'],version='legacy',name=k)
    ids={v['name']:v['pdb'] for v in load(M/'inventory.json') if v['name']}
    for v in load(M/'native.json'):
        name=v['id'];s=v['seed'];k='m'+name[-1]+str(s-20270300);h=M/'results'/name/str(s)
        check(h/'SHA256SUMS',v['rawfolder']);paths[k]=check(h/'raw.cif',load(h/'meta.json')['cif_sha'])
        labels[k]=dict(panel='MON',base='v2',target=ids[name],seed=s,rank=v['rank'],version='mono',name=name)
    for b in ('v2','v1def'):
        for s in range(20270201,20270204):
            k='o'+str(int(b=='v1def'))+str(s-20270200)
            p=E/('hp3_w2_foldbench_'+b)/'results/fb01'/str(s)
            paths[k]=check(p/'raw.cif',load(p/'meta.json')['cif_sha'])
            labels[k]=dict(panel='old8UPT',base=b,target='8UPT',seed=s,rank=None,version='old8',name='fb01')
    assert len(labels)==167
    for b,name,s,k in products():
        paths[k]=new_path(b,name,s)/'raw.cif'
        labels[k]=dict(panel='RNP',base=b,target=meta()[name]['id'],seed=s,rank=None,version='new',name=name)
    assert len(labels)==203
    return labels,paths
def readin(k):return INPUT/(k+'.cif')
def dst(k,mode):return PRED/mode/k
def ready(k):return readin(k).is_file() and (INPUT/(k+'.sha')).is_file()
def pinned(k):
    h=(INPUT/(k+'.sha')).read_text().strip()
    return check(readin(k),h)
def lock(folder):
    paths=sorted(q for q in folder.rglob('*') if q.is_file() and q!=folder/'SHA256SUMS')
    save(folder/'SHA256SUMS',''.join(sha(q)+'  '+str(q.relative_to(folder))+'\n' for q in paths).encode())
