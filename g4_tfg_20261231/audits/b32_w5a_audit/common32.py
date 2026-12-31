"""Wave 5A. Offline post-lock readout only. Jobs are target plus physical tag."""
from pathlib import Path
from selection import RULES,rank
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
A=T/'exp/w5a_static_enum';E=T/'exp/w5a_controls';Z=20261239
allatom.D=D/'runtime'
def root(k,src=A):return src/'results'/k/str(Z)
def tape(k,entity,src=A):return root(k,src)/(entity+'_tape.npz')
class RNA:
    def __init__(self,k,s):assert s==Z;self.k=k
    def __truediv__(self,name):
        assert name=='tape.npz'
        return tape(self.k,'RNA')
score9.SEEDS=(Z,);score9.p0=RNA;score9.G6=tuple(IDS)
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
pre=load(D/'prechecked.json')
jobs=load(E/'jobs.json')
cand=load(A/'candidates_P6plus2.json')['targets']
def primary(k):return IDX[k]['rings0']
def extended(k):return EXT.get(k,primary(k))
def qcmd(k,tag):
    if tag=='A0':return []
    if tag[0]=='A':return cand[k]['slots'][int(tag[1:])-1]['rings']
    return jobs[k][tag]
def life(k,tag):return 'RNA' if tag=='RNA' else 'K2'
def path(k,tag):return root(k)/('slot'+tag[1:]) if tag[0]=='A' else root(k,E)/tag
def mainjobs():
    return [(k,'A'+str(i)) for k in IDS for i in range(1+len(cand[k]['slots']))]
def ctrl():
    return [(k,v) for k in sorted(jobs) for v in sorted(jobs[k])]
def edge(q):return frozenset((i,j) for cyc in q for i,j in zip(cyc,cyc[1:]+cyc[:1]))
def oriented(q):return tuple(edge([cyc]) for cyc in q)
def covers(cmd,ref):
    x=oriented(cmd);y=oriented(ref)
    return any(x[i:i+len(y)] in (y,y[::-1]) for i in range(len(x)-len(y)+1))
def qmap(k,tag):return dict(id=k,tag=tag,entity=life(k,tag),seed=Z)
def method_locks():
    checked(D,'prereg.sha256')
    for p,h in [(A,'16838f73db57b667b8bb3a1de6a13f90b18529fdc389d6e018654f28d1930419'),
       (B3,'50f35215cbb7c6d248965e784be16cdda9f1306f75fd9f806e44b2b57f6176b4'),
       (B6,'a15748ded755ae00bd9368501395f92d76468220cb2eb15fb02d7907ecd3b46e'),
       (B9,'ab0a3c35145583329560515709439ab0bba4a77d1c39a8b64a573c946c17deec'),
       (B12,'89462ce64fc64638582da1f41fe76818f34d0114d840d7b068ef2e49410b94ee'),
       (B15,'689b83a7f6e3f3e1a90794672f245fd61df123848bf651004a9c9b2a3b3aaae8')]:
        assert sha(p/'SHA256SUMS')==h
        checked(p)
    checked(B6,'validation_tools.sha256');checked(E,'locked.sha256')
    assert sha(E/'jobs.json')==pre['inputs']
    assert len(mainjobs())==100 and len(ctrl())==61
    assert all(IDX[k]['panel']=='Post21' and len(extended(k))==cand[k]['m'] for k in IDS)
    assert sum(len(primary(k)) for k in IDS)==30 and sum(len(extended(k)) for k in IDS)==34
