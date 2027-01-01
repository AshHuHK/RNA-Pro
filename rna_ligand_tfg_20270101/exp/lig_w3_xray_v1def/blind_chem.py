"""Use ONLY the chemistry subset of B's hash-pinned PB implementation.
The frozen module's top level would open a table with reference metadata,
so whitelist pure graph and PB functions by name without importing it.
"""
from pathlib import Path
import ast,sys,hashlib,json
from functools import lru_cache
import numpy as np
from rdkit import Chem

D=Path(__file__).resolve().parent
B=D.parents[1]/'audits/lig_w0_triage'
sys.path.insert(0,str(B/'runtime/pb'))
import posebusters
from posebusters.tools.protein import get_atom_type_mask
assert posebusters.__version__=='0.7.1'
F=np.float32
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
src=B/'lig_eval_core.py'
assert sha(src)=='557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a'
G=load(D/'graphs.json')
BOND=load(B.parent/'b06_p0_and_kernel_audit/ccd.json')['atoms']
IDEAL=load(B.parent/'b12_w1b_audit/ideal_signs.json')
names='pts norm ds graph ligand stereo receptor engine pose'.split()
units=[n for n in ast.parse(src.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name in names]
assert [n.name for n in units]==names
exec(compile(ast.Module(body=units,type_ignores=[]),str(src),'exec'))
