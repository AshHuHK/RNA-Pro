"""Decompose residual clashes and changes to intranucleotide bonds without any guide import."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from measure import B6,IDX,T,frozen
MON=json.loads((B6/'ccd.json').read_text())['atoms']

def anatomy(k,p):
    with np.load(T/p) as data:x=frozen.atoms(data,0,IDX[k]['seq'])
    keys=list(x)
    clashes=[]
    for u,v in sorted(cKDTree(frozen.points(x,keys)).query_pairs(2.)):
        (i,a),(j,b)=keys[u],keys[v]
        if j<i:i,a,j,b=j,b,i,a
        if i==j or (j==i+1 and (a,b)==("O3'",'P')):continue
        r=frozen.d(x,i,j,a,b)
        if r<2.:clashes.append([i,a,j,b,r])
    bonds={}
    for i,s in enumerate(IDX[k]['seq']):
        for a,b in MON[s]:
            if (i,a) in x and (i,b) in x:bonds[i,a,b]=float(np.linalg.norm(x[i,a]-x[i,b]))
    return bonds,clashes
def paired(raw,fix):
    k=raw['id']
    assert all(raw[u]==fix[u] for u in ('phase','id','seed','arm','budget','ref_tape','tape'))
    assert raw['stage']=='raw' and fix['stage']=='polished'
    b0,c0=anatomy(k,raw['source'])
    b1,c1=anatomy(k,fix['source'])
    assert b0.keys()==b1.keys() and len(b0)==raw['bonds'] and len(c0)==raw['lt20'] and len(c1)==fix['lt20']
    delta={key:b1[key]-b0[key] for key in b0}
    largest=max(delta,key=lambda k:abs(delta[k]))
    bad=[[*key,b0[key],b1[key]] for key in b1 if not 1.<=b1[key]<=2.]
    assert len(bad)==fix['outliers']
    adj=lambda c:sum(j-i==1 for i,a,j,b,z in c)
    return dict(phase=raw['phase'],id=k,seed=raw['seed'],arm=raw['arm'],budget=raw['budget'],
                safe7_before=raw['safe7'],safe7_after=fix['safe7'],six_after=fix['safety_ok_six'],
                clash_before=len(c0),clash_after=len(c1),adj_before=adj(c0),adj_after=adj(c1),long_after=len(c1)-adj(c1),
                shortest_after=min(c1,default=None,key=lambda v:v[-1]),bad_before=raw['outliers'],bad_after=len(bad),
                masked_by_six=bool(fix['safety_ok_six'] and bad),new_bad_bonds=bad,
                max_change=abs(delta[largest]),worst=[*largest,b0[largest],b1[largest]],
                rms_change=float(np.sqrt(np.mean(np.square(list(delta.values()))))),
                n_gt010=sum(abs(r)>.10 for r in delta.values()),n_gt025=sum(abs(r)>.25 for r in delta.values()),
                rg_ratio=fix['rg']/raw['rg'],rg_core_ratio=fix['rg_core']/raw['rg_core'],
                clashscore_before=raw['clashscore'],clashscore_after=fix['clashscore'],
                delta_rms=fix['rms_core_AA']-raw['rms_core_AA'],delta_hits=fix['hits']-raw['hits'],
                delta_valid=fix['valid']-raw['valid'],n_rejected=fix['n_rejected'])
