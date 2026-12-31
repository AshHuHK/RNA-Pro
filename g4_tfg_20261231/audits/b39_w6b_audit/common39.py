"""CPU readout for Wave 6B, independent of inference."""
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
A=T/'exp/w6b_v1def_confirm'; E=T/'exp/w6b_v1def_audit_runs'
Y=20261231; Z=20261239
MODEL={'v2':('protenix-v2',256,464442431,'8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'),
       'v1':('protenix_base_default_v1.0.0',128,368484735,'2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04')}
B36=D.parent/'b36_w6a_audit';B36E=T/'exp/w6a_protenix_v1def_g4'
from negatives import ROSTER as NEG
refs=load(B18/'references/index.json')
assert len(refs)==19 and set(r['rep'] for r in refs.values())==set(NEG)
def seq(k):return refs[k]['sequence'] if k in NEG else IDX[k]['seq']
def primary(k):return IDX[k]['rings0']
def extended(k):return EXT.get(k,primary(k))
SEEDS=(20261240,20261241,20261242); V='v1'
TWO=('8EYU_A','8F0N_A'); ORA=('Q','Jrev','Jswap')
CROSS=(('7Q48',SEEDS[0],'K2'),('8K30_A',Y,'K2'))
def src(k,s):return (E if s==SEEDS[2] else A)/'results'/k/str(s)
def arm(v,k,s,u):
    if v=='sentinel':return E/'results'/k/str(s)/(u+'_NoForceV2')
    if v in ORA:
        assert k in TWO and s in SEEDS and u=='K2'
        return E/'oracle'/k/str(s)/v
    assert v=='v1'
    return src(k,s)/(u+'_NoForceV2')
def tape(v,k,s,u):
    return (E/'results'/k/str(s) if v=='sentinel' else src(k,s))/(u+'_tape.npz')
def grid(scope):
    if scope=='sentinel':return [('sentinel',*z) for z in CROSS]
    if scope=='oracle':return [(v,k,s,'K2') for k,s,v in product(TWO,SEEDS,ORA)]
    if scope=='negative':return [('v1',k,Y,e) for k,e in product(NEG,('RNA','K2'))]
    assert scope in ('a','b','confirm')
    seeds={'a':SEEDS[:2],'b':SEEDS[2:],'confirm':SEEDS}[scope]
    return [('v1',k,s,e) for k,s,e in product(IDS,seeds,('RNA','K2','LI2'))]
class RNA:
    def __init__(self,k,s):self.k=k;self.s=s
    def __truediv__(self,name):
        assert name=='tape.npz'
        return tape('v1',self.k,self.s,'RNA')
score9.SEEDS=SEEDS;score9.p0=RNA;score9.G6=tuple(IDS)
allatom.D=D/'runtime'
def check_process():
    assert not any((T/k).exists() for k in ('STOP','PAUSE')) and not (D/'SHA256SUMS').exists()
    assert load(T/'state.json')['turn']=='codex_b'
    checked(D,'prereg.sha256')
    assert (D/'check.log').read_text().strip().endswith('COMPLETE')
    assert (len(IDS),len(NEG),len(refs))==(12,13,19)
    assert (sum(len(primary(k)) for k in IDS),sum(len(extended(k)) for k in IDS))==(30,34)
    assert all(IDX[k]['panel']=='Post21' and '2021-09-30'<IDX[k]['ordinal1']<='2025-06-30' for k in IDS)
    assert not set(SEEDS)&{Y,Z}
def decoys(k):
    assert k in TWO
    q=primary(k)
    rev=[r[:1]+r[:0:-1] for r in q]
    swap=[r[:] for r in q];swap[0][0],swap[1][1]=swap[1][1],swap[0][0]
    def ed(z):return {e for a in z for e in frozen.edges(a)}
    assert not ed(q)&ed(rev) and ed(rev)=={(j,i) for i,j in ed(q)}
    assert len(ed(q)-ed(swap))==len(ed(swap)-ed(q))==4
    assert sorted(sum(q,[]))==sorted(sum(swap,[]))==sorted(set(sum(q,[])))
    return dict(Q=q,Jrev=rev,Jswap=swap)
