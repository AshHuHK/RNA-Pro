"""CPU-only after the external rank lock. All geometry is reconstructed from coordinate files."""
from selection import D,T,E,SEL,OOF,OOF_PIN,SRC_PIN,FAMPIN,A17,A11,SEED,RULES,selected,offers,check,verify_choices,gate0
import os,sys,json,math,csv
from pathlib import Path
from itertools import combinations,permutations
from collections import defaultdict,Counter
from functools import lru_cache
from statistics import mean,median
from concurrent.futures import ProcessPoolExecutor
import numpy as np
B15=D.parent/'b15_w1c_audit';B12=D.parent/'b12_w1b_audit'
sys.path.insert(0,str(B15))
import common15 as old
from common15 import (B9,B6,B3,P0,IDX,IDS,HINT,GRAPH,frozen,allatom,score9,tsv,eqnp,mask_check,checked,sha,load,STAGES,env,temps,same)
from negatives import scan,ROSTER
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
NEW=(20261234,20261235,20261236)
FAMILY=('8U5R_A','8Q4O')
J=('Jrev','Jswap')
S='CoordTwoStage';Z='NoForceV2'
BASE=('RNA','K2')
O=load(OOF)
ALLJ=offers()
W3={r['id']:r['sequence'] for r in tsv(D/'w3_sequences.tsv')}
assert tuple(W3)==ROSTER and set(IDS)==set(O)
def arm(u):
    return Z if u in BASE else S if u=='Q' else u+'_'+S
def label(u):return 'RNA' if u=='RNA' else 'K2'
def input_rings(job):
    q,k,s,n,u=job
    if u in BASE:return []
    if q=='oof':
        if u=='Q':return O[k]['candidates'][n-1]['candidate']['rings']
        return ALLJ[k,n][u]
    assert q=='family'
    return GRAPH[k][u]
def folder(job):
    q,k,s,n,u=job
    if q=='oof':
        if u in BASE:return A11/'results'/k/str(s)/('RNA_RepairOnlyV2_a00' if u=='RNA' else 'K2_NoForceV2_a00')
        if u=='Q':return A17/'oof'/k/str(s)/f'slot{n}'
        return E/'oof'/k/str(s)/f'slot{n}'/('K2_'+arm(u))
    if q=='family':
        root=E/'oracle' if u in J or u=='sentinel' else A17/'family'
        return root/k/str(s)/(label(u)+'_'+arm('Q' if u=='sentinel' else u))
    assert q=='negative' and u in BASE
    return E/q/k/str(s)/(u+'_'+Z)
def base_tape(q,k,s):
    if q=='oof':return old.prev.p0(k,s)/'tape.npz',A11/'results'/k/str(s)/'K2_tape.npz'
    root=(A17/'family' if q=='family' else E/'negative')/k/str(s)
    return root/'RNA_tape.npz',root/'K2_tape.npz'
class FamilyRNA:
    def __init__(self,k,s):self.rna=base_tape('family',k,s)[0]
    def __truediv__(self,f):
        assert f=='tape.npz'
        return self.rna
score9.p0=lambda k,s:FamilyRNA(k,s) if s in NEW else old.prev.p0(k,s)
score9.SEEDS=(SEED,)+NEW;score9.G6=tuple(IDS);allatom.D=D/'runtime'
def jobs():
    active=selected()
    for k,v in O.items():
        for e in BASE:yield 'oof',k,SEED,0,e
        for rec in v['candidates']:
            n=rec['slot']
            yield 'oof',k,SEED,n,'Q'
            if (k,n) in active:
                for j in J:yield 'oof',k,SEED,n,j
    for k in FAMILY:
        for s in NEW:
            for u in (*BASE,'Q',*J):yield 'family',k,s,0,u
    for k in ROSTER:
        for e in BASE:yield 'negative',k,SEED,0,e
def approvals():
    assert (E/'approved.json').is_file()
    a=load(E/'approved.json')
    assert a['master']==sha(A17/'SHA256SUMS') and a['selection']==sha(SEL)
    assert a['methods']==sha(E/'locked.sha256') and a['n_picked']==len(selected())
    return a
def locks(exp=False):
    assert sha(B15/'SHA256SUMS')=='689b83a7f6e3f3e1a90794672f245fd61df123848bf651004a9c9b2a3b3aaae8'
    old.locks(True,True)
    approvals()
    for f in ('prereg.sha256','negatives.sha256'):checked(D,f)
    for p in (A17,B15):checked(p)
    checked(E,'locked.sha256')
    q=verify_choices()
    assert q==load(D/'selection_audit.json')
    if exp:checked(E)
def output(name,records,fields=None):
    assert not (D/'SHA256SUMS').exists() and records
    with (D/(name+'.tsv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in records for k in r)),delimiter='\t',lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        for r in records:w.writerow({k:json.dumps(v,separators=(',',':'),allow_nan=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})
def dump(name,data):
    assert not (D/'SHA256SUMS').exists()
    (D/(name+'.json')).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
def cross():
    k,s=FAMILY[0],NEW[0]
    a,b=[folder(('family',k,s,0,u)) for u in ('Q','sentinel')]
    x,y=checked(a),checked(b)
    result={}
    for st in ('raw','polished','raw_ions','polished_ions'):
        key=st+'.npz';eqnp(a/key,b/key,True)
        with np.load(a/key) as aa,np.load(b/key) as bb:
            xyz=aa['xyz'];diff=abs(xyz-bb['xyz'])
            result[st]=dict(shape=xyz.shape,n_diff=int(np.count_nonzero(diff)),max_diff=float(diff.max()),sha=x[key])
    for f in ('polished_conf.json','raw_conf.json','step_stats.json','tail.json'):assert x[f]==y[f]
    for f in ('K2_tape.npz','K2_input.json'):assert sha(a.parent/f)==sha(b.parent/f)
    m,n=[load(v/'meta.json') for v in (a,b)]
    for f in ('name','seed','entity','arm','oracle','rings','eff_amp','vjps','updates','tape_sha','rna_tape_sha','seq_sha','raw','polished','max_force_grad_dx','hint_sha'):assert m[f]==n[f],f
    aa,bb=[load(v/'forces.json') for v in (a,b)]
    for r in aa+bb:r.pop('force_s',None)
    assert aa==bb and len(aa)==66
    return dict(id=k,seed=s,arm=S,force_steps=66,tail=40,confidence_exact=True,**result)
