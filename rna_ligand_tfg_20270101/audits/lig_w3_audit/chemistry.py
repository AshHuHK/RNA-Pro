"""Reference-free chemistry callbacks, using the exact PB implementation of §46 for single RNA."""
from pathlib import Path
import ast,json,hashlib,os,sys
from functools import lru_cache
import numpy as np
from rdkit import Chem
D=Path(__file__).resolve().parent
T=D.parents[1];E=T/'exp';U=T/'audits/lig_w0_triage'
sys.path.insert(0,str(U/'runtime/pb'))
import posebusters
from posebusters.tools.protein import get_atom_type_mask
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and posebusters.__version__=='0.7.1'
F=np.float32
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
src=U/'lig_eval_core.py'
assert sha(src)=='557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a'
G={}
for file,expected in [(U/'graphs.json','eae438ed490bf2ba8b74e4209f1dd267c2f594971cb208c136a509e9ebc1d3a1'),
        (E/'lig_w2_confirm_v1def/graphs.json','2ae8d23a1509de6c1a7dc2b4d61157752be32ca396f8e4d040c293e3bb8e847b'),
        (E/'lig_w3_xray_v1def/graphs.json','d9c24e04d1b2c235ad6fe992f8199e79b4d50fa7139f2e46d927bebcb1d00504')]:
    assert sha(file)==expected
    q=load(file)
    for k in G.keys()&q.keys():assert G[k]==q[k]
    G.update(q)
BOND=load(D.parent/'b06_p0_and_kernel_audit/ccd.json')['atoms']
IDEAL=load(D.parent/'b12_w1b_audit/ideal_signs.json')
names='pts norm ds graph ligand stereo receptor engine pose'.split()
units=[n for n in ast.parse(src.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name in names]
assert [n.name for n in units]==names
exec(compile(ast.Module(body=units,type_ignores=[]),str(src),'exec'))
