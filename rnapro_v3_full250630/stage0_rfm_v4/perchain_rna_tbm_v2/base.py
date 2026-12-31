import permit
import os,hashlib,sys,datetime as dt,json,math,re,ast,collections,time
from pathlib import Path
import numpy as np
V,F,P,J,A,R=[Path(os.environ[k]) for k in ('V','F','P','J','A','ROOT')]
T=F/'tbm'
def dg(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(b):return hashlib.sha256(b.encode() if isinstance(b,str) else b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,allow_nan=False,separators=(',',':'))
def key(o):return sha(canon(o))
def rd(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.open() if s.strip()]
def write(p,data):
    tmp=p.with_name('.'+p.name+'.tmp')
    if isinstance(data,bytes):tmp.write_bytes(data)
    else:tmp.write_text(data)
    tmp.replace(p)
def emit(p,o):write(p,canon(o)+'\n')
def jl(p,it):write(p,''.join(canon(o)+'\n' for o in it))
def guard(p,h):assert dg(p)==h,str(p)
def check(ok,why):
    if not ok:raise ValueError(why)
assert __debug__ and os.environ['PYTHONHASHSEED']=='0' and not os.getenv('CUDA_VISIBLE_DEVICES')
guard(F/'SHA256SUMS','aa51f8339831f05657ed996eeb975071669dad54c56983cc84ad077da51f6bfb')
fhash={l[66:]:l[:64] for l in (F/'SHA256SUMS').read_text().splitlines()}
for p in ('catalog.jsonl','folds.jsonl','schedule.json','tbm/library.json','tbm/policy.json','tbm/observed.npy','tbm/features.json','tbm/sequences.json','tbm/library_stats.json','tbm/queries.jsonl','tbm/summary.json'):
    guard(F/p,fhash[p])
guard(P/'rfm_v4_features_delta/feature_index_v4_nomsa.json','f50f8ac7bbe403e8eb4dbdbdd88c7aaa54393405451da78e708fe1352828e29b')
guard(A/'retrieval.py','14bdf7f1282a7d052a3e9c7665d8362cf6298f37796c47ac8b91a2cb73009498')
guard(A/'adapter.py','375dd8bc18e4b6f63d331214043b521abfc05eaadb2cef1d511e597bb37f5ce7')
guard(J/'search347.py','84ef8561244bcfa6467578fc8f0555ddf4b4583db053de47cfacb23b95aa4c40')
guard(J/'pack347.py','00cd1601ebbf8f1bc18a156aae41ab4d3681a22dc069c5d5f2a467ba996db822')
guard(J/'rfam347.py','abe8587c7b647ba0c754b3a2bfe1c0d5ec81653a15254e93dc2a34c2e6e340ab')
import retrieval as ret,adapter as adp
assert Path(ret.__file__)==A/'retrieval.py' and Path(adp.__file__)==A/'adapter.py'
def methods(path,names):
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(nodes,type_ignores=[]),str(path),'exec'),globals())
methods(J/'rfam347.py',{'match'})
methods(J/'search347.py',{'legal'})
methods(J/'library347.py',{'alias_table'})
RT=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
def cutoff(t):return ret.cut(t)
lib=rd(T/'library.json')
seqs=rd(T/'sequences.json')
obs=np.load(T/'observed.npy',mmap_mode='r',allow_pickle=False)
policy=rd(T/'policy.json')
assert len(lib)==9557 and len(seqs)==3838 and policy['revision_asof']
catalog={r['pdb_id']:r for r in rows(F/'catalog.jsonl')}
assert len(catalog)==8516 and all(r['parser_release']==r['release_date']<='2025-06-30' for r in catalog.values())
