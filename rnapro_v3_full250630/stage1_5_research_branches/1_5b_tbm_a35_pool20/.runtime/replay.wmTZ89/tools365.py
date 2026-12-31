"""§365 CPU probes. Launch in phase0_364 with independent receipts."""
import hashlib,json,io,os,sys,math,random,statistics,textwrap
from collections import Counter,defaultdict
import numpy as np
from pathlib import Path
Z=Path(__file__).resolve().parent
V=lambda k:Path(os.environ[k])
S=V('PROD');sys.path.insert(0,str(S))
F=V('FZ');H=V('HUB');A=V('O353');Q=V('O351');P=V('PROD')
assert __debug__ and Path.cwd()==Z and not os.getenv('CUDA_VISIBLE_DEVICES')
def dg(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_bytes())
def rows(p):
 with Path(p).open() as f:
  for l in f:
   if l.strip():yield json.loads(l)
def emit(n,d):
 x=json.dumps(d,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n'
 (Z/n).write_text(x);print(x,flush=True)
def pin(m):assert Path(m.__file__).resolve().parent==S
def ck(b):return hashlib.sha256(b).hexdigest()
def key(x):return ck(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def reason(e):return type(e).__name__+': '+str(e)[:150]
from datetime import date,timedelta
import itertools,time
T=V('TB');D=Z/'.internal';E=V('O357');Y=V('O347')
assert dg(V('TS'))=='ce4e9a28ab306634e3ff5a52a0dc33ff14597231d9b42d99f016ae0ae6dec66a'
assert dg(F/'schedule.json')=='aad5281883ffc46abb5baa9258587fef302260eb7ffaf2aa30bf8daf904ece5b'
assert dg(F/'SHA256SUMS')=='aa51f8339831f05657ed996eeb975071669dad54c56983cc84ad077da51f6bfb'
assert dg(V('BR'))=='59178ab9411d9820bd9f83135b7c00941bf94b1460b8bcadbce4c99dad4e5226'
catalog={r['pdb_id']:r for r in rows(F/'catalog.jsonl')}
lib=rd(T/'library.json')
assert len(catalog)==8516 and len(lib)==9557 and len({v['pdb']for v in lib})==6160 and dg(T/'library.json')=='2104d539f7b520cb0e9d5d1ce929cedfc17d101cce6c09586323e24495cb9c37'
fold={r['pdb_id']:r['component']for r in rows(F/'folds.jsonl')}
def rng(x):return np.random.default_rng(int.from_bytes(hashlib.sha256(x.encode()).digest()[:16],'little'))
def dom(r):return ('mono' if r['n_rna_chains']==1 else 'multi') if r['domain']=='RNA'else r['domain']
def inq(c):return 10<=c['len']<=1024
def cut(iso):return min('2025-06-30',(date.fromisoformat(iso)-timedelta(days=60)).isoformat())
def dump(n,vs):
 with (Z/n).open('w')as f:
  for r in vs:f.write(json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')

N=V('N');TS=V('TS');F0=F;F=N
TAPE='ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda'
INDEX='ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb'
FREEZE='d424355511fbed4d8e4e2f4a6ed681c116300cfd772ce74103cbb7ed591bb8c4'
assert dg(N/'schedule.json')==TAPE and dg(N/'freeze01.json')==FREEZE
assert dg(N/'catalog.jsonl')==dg(F0/'catalog.jsonl')and dg(N/'folds.jsonl')==dg(F0/'folds.jsonl')
assert dg(S/'stage0_shards/rna_msa_sequence357.json')==INDEX
def frag(a,b):return textwrap.dedent('\n'.join(TS.read_text().splitlines()[a-1:b]))

O=V('O363')
assert dg(O/'SHA256SUMS')=='69bde490ea62522c776d4cdb3bea1050d8bb69b754b2df1da81c0f5600f08fb6'
assert dg(N/'SHA256SUMS')=='35949c1ddd79f50765cae8778728018abca08556e36b046a0d29a5a209603283'
assert dg(O/'candidate363/SHA256SUMS')=='40cf939d849add1a5c317e3e0c68b07596673239bad07397d178160a9dcee87f'
for ln in (O/'candidate363/SHA256SUMS').read_text().splitlines():
 h,n=ln.split();assert dg(S/n)==h

