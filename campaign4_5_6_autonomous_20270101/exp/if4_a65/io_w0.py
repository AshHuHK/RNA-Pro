"""W0-only, offline diagnostic support. Exact archived functions without heavy runtime."""
import csv,json,ast,hashlib,os
from pathlib import Path
from functools import lru_cache
import numpy as np
import gemmi
from rdkit import Chem
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
ROOT=Path(__file__).resolve().parent
T=ROOT.parents[1]
D=T/'audits/lig_w0_triage';A=T/'exp/lig_a42_audit';B=T/'audits/lig_b43_review'
V=T/'exp/lig_w0_v2/results'
P=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
C=P/'template_data/mmcif'
F=np.float32
seen={}
def register(p):
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    assert h==seen.setdefault(str(p),h)
    return h
def rows(p):
    register(p)
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def readjson(p):register(p);return json.loads(p.read_bytes())
def save(p,z):
    with (ROOT/p).open('w') as f:
        w=csv.DictWriter(f,list(z[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(z)
def stamp():
    (ROOT/'contacts_inputs.sha256').write_text(''.join(h+'  '+p+'\n' for p,h in sorted(seen.items())))
assert register(B/'w0_inputs.tsv')=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
W=set('7E9I 7EOI 7TD7 8Q6N 8U5J 9BZC 8D28 8KHH'.split())
Q={r['id']:r for r in rows(B/'w0_inputs.tsv')}
Y={r['id']:r for r in rows(B/'w0_audit.tsv')}
assert set(Q)==set(Y)==W
G=readjson(D/'graphs.json')
path=D/'lig_eval_core.py'
register(path)
keep='sha read pts norm ds rms align sym_fit pred reference graph'.split()
nodes=[n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name in keep]
assert [n.name for n in nodes]==keep
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'))
register(A/'candidates.tsv')
dates=P/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
register(dates)
with dates.open() as f:day={a:b for a,b in csv.reader(f) if a in W}
assert day=={k:v['ordinal1'] for k,v in Y.items()},day
assert all('2021-09-30'<v<='2025-06-30' for v in day.values())
def data():
    rr=[r for r in rows(D/'seeds.tsv') if r['arm']=='L0' and r['base']=='v2']
    assert len(rr)==24 and {r['target'] for r in rr}==W
    for k in sorted(W):
        assert not any((T/z).exists() for z in ('STOP','PAUSE'))
        register(C/(k+'.cif'))
        y,v=reference(k)
        q=Q[k];key=q['ccd']
        records=sorted((r for r in rr if r['target']==k),key=lambda a:a['rank'])
        assert [a['rank'] for a in records]==['1','2','3']
        for r in records:
            p=V/k/r['seed']/'L0/raw.npz'
            assert register(p)==r['raw_sha']
            x,u,_=pred(p,k,0)
            keys=sorted(x.keys()&y.keys())
            ca=[i for i in keys if i[1]=="C1'"]
            cx,cy=[pts([t[i] for i in ca]) for t in (x,y)]
            m=ds(cy,v).min(1)<=10
            f=align(cx[m],cy[m])
            l,i=sym_fit(f(u),v,key)
            assert abs(l-float(r['lrms']))<1e-4 and i==int(r['perm'])
            u=u[G[key]['perms'][i]]
            yield k,r,key,q['seq'],({i:y[i] for i in keys},v),({i:x[i] for i in keys},u)
