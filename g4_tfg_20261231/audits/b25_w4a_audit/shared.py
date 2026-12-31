"""Offline checks. No GPU or host model imports."""
from pathlib import Path
import os,sys,math,csv,collections,json,hashlib
from statistics import mean,median
from functools import lru_cache
from itertools import combinations,permutations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent;B12=D.parent/'b12_w1b_audit';B15=D.parent/'b15_w1c_audit'
sys.path.insert(0,str(B12))
from common12 import (T,B3,B6,B9,A11,IDX,IDS,EXT,STAGES,p0,checked,tsv,frozen,score9,allatom,
                      eqnp,mask_check,temps,env,same,load,sha)
A=T/'exp/w4a_scenario_a';E=T/'exp/w4a_controls';F=A11/'results';Z=20261231
sys.path.insert(0,str(B15))
from compaction import bound
allatom.D=D/'runtime'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and score9.G6==tuple(IDS)
def tab(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def js(o):
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,Path):return str(o)
    raise TypeError(type(o))
def save_json(name,v):
    assert not (D/'SHA256SUMS').exists()
    (D/(name+'.json')).write_text(json.dumps(v,sort_keys=True,allow_nan=False,ensure_ascii=False,default=js)+'\n')
def out(name,rs,keys=None):
    assert not (D/'SHA256SUMS').exists()
    rs=list(rs)
    if keys is None:keys=list(dict.fromkeys(k for r in rs for k in r))
    def fmt(x):
        if isinstance(x,(dict,list,tuple)):return json.dumps(x,default=js,allow_nan=False,separators=(',',':'))
        return x
    with (D/(name+'.tsv')).open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(keys)
        for r in rs:w.writerow([fmt(r.get(k)) for k in keys])
def locks(final=False):
    checked(D,'prereg.sha256')
    for root,pin in [(A,'5bbbf52d318ebf794394764adaeeb313d9c6b569ef5a9627f57fa69c85a50fa9'),
        (B3,'50f35215cbb7c6d248965e784be16cdda9f1306f75fd9f806e44b2b57f6176b4'),
        (B6,'a15748ded755ae00bd9368501395f92d76468220cb2eb15fb02d7907ecd3b46e'),
        (B9,'ab0a3c35145583329560515709439ab0bba4a77d1c39a8b64a573c946c17deec'),
        (B12,'89462ce64fc64638582da1f41fe76818f34d0114d840d7b068ef2e49410b94ee'),
        (B15,'689b83a7f6e3f3e1a90794672f245fd61df123848bf651004a9c9b2a3b3aaae8'),
        (A11,'ab4378854555bb3b8983422c5f9b3d7e4ff76764492723de8c7e3a1af42dcbf7')]:
        assert sha(root/'SHA256SUMS')==pin
        checked(root)
    assert sha(E/'locked.sha256')=='821219e0b3b7ba024c09e13eab9adba25827a3805c1c661791876e71ac8174bc'
    checked(E,'locked.sha256')
    if final:checked(E)
R={r['uid']:r for r in load(A/'unique_sets.json')['entries']}
M=load(A/'logical_map.json')
NAMES={'F':'NoForceV2','C':'SetCoordOnly','T':'SetAssemblyV1'}
plan=load(E/'plan.json')
def ex(k):return EXT.get(k,IDX[k]['rings0'])
def bases(k,ext=True):return set(sum(ex(k) if ext else IDX[k]['rings0'],[]))
def data(k,e='K2'):return F/k/str(Z)/(e+'_tape.npz')
def grid():
    for k in IDS:
        for e in (('K2','LI2') if k in ('7Q48','8U5R_A') else ('K2',)):
            yield ('F',k,'F',e,'F',[])
    for uid,v in R.items():
        for arm in ('C','T'):yield ('S',v['id'],uid,'K2',arm,v['S'])
    for v in plan:
        yield (v['tag'],v['id'],v['uid'],v['entity'],v['arm'],v['S'])
def folder(j):
    q,k,uid,e,arm,s=j
    if q=='F':return F/k/str(Z)/(e+'_NoForceV2_a00')
    return (A if q=='S' else E)/'results'/k/str(Z)/uid/(arm if q=='S' else q+'_'+arm)
def ikey(j):return '/'.join(j[:5])
def read_job(j):
    q,k,uid,e,arm,s=j;p=folder(j)
    z=checked(p);m=load(p/'meta.json')
    assert (m['name'],m['seed'],m['entity'],m['arm'],m['eff_amp'])==(k,Z,e,NAMES[arm],0 if q=='F' else .12)
    tp=data(k,e);raw=p0(k,Z)/'tape.npz'
    assert sha(tp)==m['tape_sha'] and mask_check(tp,raw,2)>0
    root=p.parent if q=='F' else p.parents[1]
    assert load(root/(e+'_input.json'))==[dict(name=k,sequences=[dict(rnaSequence=dict(sequence=IDX[k]['seq'],count=1)),dict(ion=dict(ion=e[:-1],count=2))])]
    if q!='F':
        assert (m['S_input'],m['uid'],m['budget'])==(s,uid,.12)
        assert sha(A/'src/SHA256SUMS')==m['src_sha'] and m['tape_sha']==R[uid]['tape_sha']
        if q=='S':assert m['unique_sha']==sha(A/'unique_sets.json')
        else:
            assert m['methods_sha']==sha(E/'locked.sha256')
            eqnp(root/tp.name,tp,True)
    return p,m
def record(j):
    q,k,uid,e,arm,s=j
    return dict(trajectory=ikey(j),run=q,id=k,uid=uid,entity=e,arm=arm,size=len(s),S=sorted(s))
if __name__=='__main__':
    locks();print('physical jobs incl. two replica',collections.Counter(j[0] for j in grid()))
    for j in grid():
        if (folder(j)/'SHA256SUMS').exists():read_job(j)
    print('Available job checks passed.')
