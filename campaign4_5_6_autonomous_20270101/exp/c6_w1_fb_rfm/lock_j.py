"""J uses only anonymized frozen prediction graphs. No access to reference or coordinate data."""
from pathlib import Path
import itertools,json,hashlib,os,sys,collections,bisect,math
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csc_matrix
D=Path.cwd();B=D/'blind';J=D/'J_2D_shuf'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (D/'SHA256SUMS').exists()
def audit(ev,a):
    if ev=='open' and isinstance(a[0],(str,bytes)):
        p=Path(os.path.abspath(os.fsdecode(a[0])))
        if p.suffix in ('.cif','.pdb','.mmcif','.parquet','.pt') or (p.is_relative_to(D.parents[1]) and not any(p.is_relative_to(q) for q in (B,J,D/'runtime',D/'lock_j.py'))):raise PermissionError(p)
sys.addaudithook(audit)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,z):
    with p.open('x') as f:json.dump(z,f,allow_nan=False,sort_keys=True)
def solve(name,real,mode):
    def span(i,j):return j-i if mode=='exact' else bisect.bisect_right([4,8,16,32,64,128],j-i)
    def profile(graph):return collections.Counter(t for i,j in graph for t in [('d',i),('d',j),('s',span(i,j))])
    counts=profile(real);idx={v:i for i,v in enumerate(counts)}
    comb=itertools.combinations(sorted({i for edge in real for i in edge}),2)
    edges=[(i,j) for i,j in comb if ('s',span(i,j)) in idx]
    q=len(edges);cols=[];rows=[]
    for ix,(i,j) in enumerate(edges):
        rows.extend(idx[u] for u in [('d',i),('d',j),('s',span(i,j))]);cols.extend([ix]*3)
    A=csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(idx),q))
    eq=np.array(list(counts.values()))
    same=np.array([float(e in real) for e in edges])
    # Fixed SHA tie-break cannot buy one more unchanged edge.
    delta=np.array([int(hashlib.sha256(('20270301_%s_%s_%d_%d'%(name,mode,i,j)).encode()).hexdigest()[:8],16)/2**32 for i,j in edges])/(len(real)+1)
    z=milp(c=same+delta,integrality=1,bounds=Bounds(0.,1.),constraints=LinearConstraint(A,eq,eq),options=dict(time_limit=60.,mip_rel_gap=0.))
    if z.x is None:return dict(status=int(z.status),usable=False,n_changed=0,edges=[],n=len(real),message=z.message)
    assert np.max(abs(z.x-z.x.round()))<1e-5
    result=sorted(e for e,x in zip(edges,z.x) if x>.5)
    assert len(result)==len(real) and counts==profile(result)
    decoy={}
    for key in sorted(set(span(*e) for e in real)):
        old=sorted((e for e in real if span(*e)==key),key=lambda t:(t not in result,t))
        new=sorted((e for e in result if span(*e)==key),key=lambda t:(t not in real,t))
        for a,b in zip(old,new,strict=True):decoy[b]=real[a]
    assert sorted((span(*e),v) for e,v in real.items())==sorted((span(*e),v) for e,v in decoy.items())
    nchange=len(set(real)-set(result));usable=2*nchange>=len(real) and z.status==0 and mode=='exact'
    return dict(status=int(z.status),optimal=z.status==0,usable=usable,n_changed=nchange,n=len(real),edges=[[i,j,'cWW',decoy[i,j]] for i,j in result],message=z.message)
J.mkdir()
for l in (B/'SHA256SUMS').read_text().splitlines():
    h,p=l.split('  ');assert sha(B/p)==h
index=[]
for f in sorted(B.glob('fb*_calls.json')):
    if any((D.parents[1]/q).exists() for q in ('STOP','PAUSE')):raise SystemExit(3)
    k=f.name[:4];r=json.loads(f.read_bytes())
    real={(i,j):p for i,j,t,p in r['rfm'] if t=='cWW'}
    obj=dict(name=k,call_sha=sha(f),model_sha='13293c21df1a75283af294d6418885ca1563ca6d30410aa51fbd1bcd97d38f2a',index_base=1,real=[[i,j,'cWW',v] for (i,j),v in sorted(real.items())])
    for m in ['exact','bucket']:
        obj[m]=solve(k,real,m)
        print(k,m,len(real),obj[m]['n_changed'],obj[m]['status'],obj[m]['usable'],flush=True)
    dest=J/(k+'.json');put(dest,obj)
    index.append(dict(name=k,sha=sha(dest),count=len(real),usable=obj['exact']['usable'],exact=obj['exact']['n_changed'],bucket=obj['bucket']['n_changed']))
put(J/'index.json',index)
