"""Sequence-locked evaluation only. Never import this file into an inference process."""
from geom import *
from census import HERE,load,sha
from pathlib import Path
import argparse,json
def determinant(x,i,s):
    names=["C1'","O4'","C2'",'N9' if s in 'GA' else 'N1']
    a=points(x,[(i,u) for u in names])
    return float(np.linalg.det(a[1:]-a[0]))
def chi(x,i):
    a,b,c,d=points(x,[(i,u) for u in ("O4'","C1'","N9","C4")])
    axis=(c-b)/np.linalg.norm(c-b)
    u=a-b-axis@ (a-b)*axis
    v=d-c-axis@ (d-c)*axis
    return float(np.degrees(np.arctan2(np.cross(axis,u)@v,u@v)))
def assess(x,y,r):
    Q=r['rings0']; core=set(sum(Q,[])); seq=r['seq']
    K=sorted(set(x)&set(y))
    subset=lambda a:[k for k in K if a is None or k[1]==a]
    onlycore=lambda a:[k for k in subset(a) if k[0] in core]
    assert len(onlycore("C1'"))==len(core) and len(subset("C1'"))==r['c1']
    pred=cww(x,seq,r['FR3D_observed'])
    gold={tuple(sorted(t)) for t in r['cww0']}
    tp=len(gold&set(map(tuple,pred)))
    signed=[i for i,s in enumerate(seq) if all((i,a) in x and (i,a) in y for a in ("C1'","O4'","C2'",'N9' if s in 'AG' else 'N1'))]
    checks=safety(x,len(seq))
    available=[i for i,s in enumerate(seq) if all((i,a) in x for a in ("C1'","O4'","C2'",'N9' if s in 'AG' else 'N1'))]
    check_chiral=[i for i in available if determinant(x,i,seq[i])<=0]
    safe=not any(checks[k] for k in ('lt15','lt20','break_gt2','short_lt13','missing_link')) and not check_chiral and len(available)==len(seq)
    evidence=rings(x,Q)
    return dict(safety_ok=safe,safe_path=safe and evidence['path_ok'],c1_nonpositive=check_chiral,id=r['id'],panel=r['panel'],rms_core_AA=rms(x,y,onlycore(None)),rms_core_C1=rms(x,y,onlycore("C1'")),
                rms_C1=rms(x,y,subset("C1'")),tm_C3_fixed=tmfixed(x,y,subset("C3'")),**lddt(x,y,K),
                eval_atoms=len(K),core_atoms=len(onlycore(None)),**checks,**evidence,
                cww_tp=tp,cww_gold=len(gold),cww_pred=pred,cww_f1=2*tp/(len(pred)+len(gold)) if gold else None,
                c1_flip=[i for i in signed if determinant(x,i,seq[i])*determinant(y,i,seq[i])<=0],
                chi_err_gt90=[i for i in sorted(core) if abs((chi(x,i)-chi(y,i)+180)%360-180)>90],
                all_cycles=cycles(x,[i for i,b in enumerate(seq) if b=='G']))
def score(k,p):
    r=load(HERE/'reference/index.json')[k]
    if r['panel']=='Post2506':raise ValueError('Quarantined')
    y=atoms(np.load(HERE/'reference'/f'{k}.npz'))
    z=np.load(p,allow_pickle=False)
    assert z['xyz'].ndim==3 and z['xyz'].dtype==np.float32
    return [dict(sample=s,pred_sha=sha(p),**assess(atoms(z,s,r['seq']),y,r)) for s in range(len(z['xyz']))]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('pred')
    a=ap.parse_args()
    print(json.dumps(score(a.id,a.pred),allow_nan=False,indent=2))
