"""CPU readout for time-stratified Wave 6A, independent of inference."""
from pathlib import Path
import os,sys,json,hashlib,math,csv
from itertools import permutations,combinations,product
from collections import defaultdict,Counter
from functools import lru_cache
from statistics import mean,median
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent;B15=D.parent/'b15_w1c_audit';B12=D.parent/'b12_w1b_audit'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(B15))
from compaction import bound
from common12 import (T,B9,B6,B3,A11,IDX,IDS,EXT,STAGES,eqnp,mask_check,checked,sha,load,temps,env,
                      same,score9,frozen,allatom)
def rows(p):return list(csv.DictReader(p.read_text().splitlines(),delimiter='\t'))
def js(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v))
def dumps(v):return json.dumps(v,allow_nan=False,sort_keys=True,separators=(',',':'),default=js)
def save(name,v):
    assert not (D/'SHA256SUMS').exists()
    with (D/(name+'.json')).open('x') as f:f.write(dumps(v)+'\n')
def out(name,data,fields=None):
    assert not (D/'SHA256SUMS').exists()
    data=list(data)
    if fields is None:fields=list(dict.fromkeys(k for r in data for k in r))
    def fmt(x):return dumps(x) if isinstance(x,(tuple,dict,list)) else x
    with (D/(name+'.tsv')).open('x') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(fields)
        for r in data:w.writerow([fmt(r.get(k)) for k in fields])
from common12 import bonds
B18=D.parent/'b18_w2_w3_audit'; B32=D.parent/'b32_w5a_audit'
sys.path.insert(0,str(B18))
from negatives import scan,CACHE
from census import read_date
A31=T/'exp/w5a_static_enum'; E32=T/'exp/w5a_controls'; E18=T/'exp/w2_w3_controls'
A=T/'exp/w6a_protenix_v2_g4'; E=T/'exp/w6a_protenix_v1def_g4'
Y=20261231; Z=20261239
MODEL={'v2':('protenix-v2',256,464442431,'8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'),
       'v1':('protenix_base_default_v1.0.0',128,368484735,'2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04')}
EXP={'v2':A,'v1':E}; RUN={'v2':'v2run2','v1':'v1run1'}
NEG=('9L6X_B','8K30_A','6XJQ_A')
refs={k:v for k,v in load(B18/'references/index.json').items() if v['rep'] in NEG}
assert len(refs)==6 and all(r['panel']=='Post21' for r in refs.values())
def seq(k):return refs[k]['sequence'] if k in NEG else IDX[k]['seq']
def primary(k):return IDX[k]['rings0']
def extended(k):return EXT.get(k,primary(k))
def grid(v):
    for k in IDS:
        for s in [Y,Z]:
            for u in (['RNA','K2','LI2'] if s==Y else ['RNA','K2']):yield v,k,s,u
    if v!='v1':
        for k in NEG:
            for u in ['RNA','K2']:yield v,k,Y,u
def arm(v,k,s,u):
    if v=='v05':
        if k in NEG:return E18/'negative'/k/str(s)/(u+'_NoForceV2')
        if s==Y:return A11/'results'/k/str(s)/('RNA_RepairOnlyV2_a00' if u=='RNA' else u+'_NoForceV2_a00')
        return (A31 if u=='K2' else E32)/'results'/k/str(s)/('slot0' if u=='K2' else 'RNA')
    return EXP[v]/'results'/k/str(s)/(u+'_NoForceV2')
def tape(v,k,s,u):
    if v=='v05' and k in IDS and s==Y and u=='RNA':return score9.P0/('batchA' if k in score9.A else 'batchB')/k/str(s)/'tape.npz'
    return arm(v,k,s,u).parent/(u+'_tape.npz')
class RNA:
    def __init__(self,k,s):self.k=k;self.s=s
    def __truediv__(self,name):
        assert name=='tape.npz'
        return tape('v05',self.k,self.s,'RNA')
score9.SEEDS=(Y,Z);score9.p0=RNA;score9.G6=tuple(IDS)
allatom.D=D/'runtime'
def check_process():
    assert not any((T/k).exists() for k in ('STOP','PAUSE'))
    assert not (D/'SHA256SUMS').exists()
    assert load(T/'state.json')['turn']=='codex_b'
    checked(D,'prereg.sha256')
    assert (D/'archives.log').read_text().strip().endswith('DONE')
    assert sum(len(primary(k)) for k in IDS)==30 and sum(len(extended(k)) for k in IDS)==34
    assert len(IDS)==12 and sum(int(IDX[k]['clean18']) for k in IDS)==7 and sum(bool(IDX[k]['cww0']) for k in IDS)==5
    assert all(IDX[k]['panel']=='Post21' for k in IDS)
