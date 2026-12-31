"""Independent CPU-only grid. No data from the implementation's design file."""
from pathlib import Path
import sys,os,json,math,csv
B12=Path(__file__).resolve().parent.parent/'b12_w1b_audit'
sys.path.insert(0,str(B12))
import common12 as prev
from common12 import (T,B9,B6,B3,A11,E12,IM,P0,IDX,IDS,HINT,GRAPH,frozen,allatom,score9,tsv,
    eqnp,mask_check,checked,sha,load,STAGES,env,temps,same,ProcessPoolExecutor,np,
    permutations,mean,median,defaultdict,Counter,lru_cache)
D=Path(__file__).resolve().parent
A14=T/'exp/w1c_synergy_and_restart';E15=T/'exp/w1c_decoys'
SRC=A14/'src'
PIN='f2a80d6d9f7f4e4da4c5f1eda10f2266f9f5da70303d21c3389d83874bca5ade'
OLD=tuple(range(20261231,20261234));NEW=tuple(range(20261234,20261239))
PRIMARY='7Q48';OTHER=('7Q6L','7QA2','8U5R_A','8Q4O')
Z,G,TWO,C,H,S,R,SR='NoForceV2','HogOnly','TwoStage','ExplicitCoord','CoordHog','CoordTwoStage','NoForce_Restart','CoordTwoStage_Restart'
js=('Jrev_','Jswap_')
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(IDS)==12
assert tuple(prev.SEEDS)==OLD and all(IDX[k]['panel']=='Post21' for k in IDS)
def p0(k,s):
    if s in NEW:
        assert k==PRIMARY
        return A14/'native'/k/str(s)
    return prev.p0(k,s)
score9.SEEDS=OLD+NEW;score9.p0=p0;score9.G6=tuple(IDS);allatom.D=D/'runtime'
def output(name,records,fields=None):
    assert not (D/'SHA256SUMS').exists() and records
    with (D/(name+'.tsv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in records for k in r)),delimiter='\t',lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        for r in records:w.writerow({k:json.dumps(v,separators=(',',':'),allow_nan=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})
def dump(name,data):
    assert not (D/'SHA256SUMS').exists()
    (D/(name+'.json')).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
def locks(a=False,b=False):
    assert sha(SRC/'SHA256SUMS')==PIN
    assert sha(B12/'SHA256SUMS')=='89462ce64fc64638582da1f41fe76818f34d0114d840d7b068ef2e49410b94ee'
    assert sha(E12/'SHA256SUMS')=='8d5ba10b0f19a7d51d4aa2ec8ab5d5fb3d4250442656755b3026b9264cbb0d98'
    assert sha(A11/'SHA256SUMS')=='ab4378854555bb3b8983422c5f9b3d7e4ff76764492723de8c7e3a1af42dcbf7'
    prev.locks()
    for p in [SRC,B12,E12,A11]:checked(p)
    for f in ['oof_candidates.sha256','prereg.sha256']:checked(D,f)
    for l in (D/'oof_inputs.sha256').read_text().splitlines():
        h,p=l.split('  ',1);assert sha(T.parent/p)==h,p
    if a:checked(E15,'approved.sha256');checked(E15,'locked.sha256');checked(A14)
    if b:checked(E15)
def extras():
    for k in (PRIMARY,)+OTHER:
        for s in (OLD if k==PRIMARY else OLD[:1]):yield k,s
def grid():
    for s in NEW:
        for e,arms in [('RNA',(Z,G,TWO)),('LI2',(Z,G,H)),('K2',(Z,C,G,H,S))]:
            for v in arms:yield ('factor',PRIMARY,s,e,v)
        for j in js:
            for v in (G,H,S):yield ('decoys',PRIMARY,s,'K2',j+v)
        yield ('supplement',PRIMARY,s,'LI2',C)
    for k,s in extras():
        for v in (S,R,SR):yield ('restart',k,s,'K2',v)
        for j in js:
            for v in (S,SR):yield ('decoys',k,s,'K2',j+v)
        yield ('baseline',k,s,'K2',Z)
JOBS=tuple(grid())
assert len(JOBS)==len(set(j[1:] for j in JOBS))==146
assert Counter(r[0] for r in JOBS)==dict(factor=55,decoys=58,supplement=5,restart=21,baseline=7)
def gain(a):return 0. if a in (Z,R) else .12
def folder(job):
    q,k,s,e,a=job
    base=A11/'results' if q=='baseline' else E15/q if q in ('decoys','supplement','sentinel') else A14/'results'
    return base/k/str(s)/f'{e}_{a}_a{round(100*gain(a)):02d}'
@lru_cache(None)
def ref(k,s):
    f=p0(k,s);m=checked(f)
    n=mask_check(f/'tape.npz')
    with np.load(f/'native.npz') as x:assert n==len(frozen.atoms(x,0,IDX[k]['seq']))
    if f.parent.parent.name=='batchB':
        desc=[r for r in load(P0/'batchB/input.json') if r['name']==k]
    else:desc=load(f/'input.json')
    assert desc==[dict(name=k,sequences=[dict(rnaSequence=dict(sequence=IDX[k]['seq'],count=1))])]
    return f,m
def gate(job,final=True):
    prev.gate(job,final)
    d=job/'gate';q=load(d/'gate.json')['restart']
    assert q['updates']==q['exact_steps']==217 and q['vjps']==83 and q['tail_slots']==40 and q['max_diff']==0.
    assert q['max_force_grad_dx']==[0.,0.,0.] and all(v['actual_rms']==0. for v in q['steps'])
    eqnp(d/'restart_noforce.npz',d/'restart_zero.npz',True)
    assert sum(r['pass2'] for r in q['steps'])==17
    if job.parent==E15:
        for f in ['native.npz','zero_all.npz','zero_stride.npz','tape_restart.npz','restart_noforce.npz','restart_zero.npz']:
            eqnp(d/f,A14/'run1/gate'/f,True)
def cross():
    item=(PRIMARY,NEW[0],'K2',H)
    a,b=[folder((q,)+item) for q in ('factor','sentinel')]
    ma,mb=checked(a),checked(b)
    meta=[load(p/'meta.json') for p in (a,b)]
    for r in meta:
        assert (r['name'],r['seed'],r['entity'],r['arm'])==item and r['eff_amp']==.12 and r['src_sha']==PIN
        assert r['vjps']==66 and min(r['max_force_grad_dx'])>0
        for k in ('features_s','trunk_s','elapsed_s'):r.pop(k,None)
    assert meta[0]==meta[1]
    result={}
    for key in ['raw','polished','raw_ions','polished_ions']:
        fn=key+'.npz';eqnp(a/fn,b/fn,True)
        with np.load(a/fn) as x,np.load(b/fn) as y:
            q=x['xyz'];z=y['xyz']
            result[key]=dict(shape=q.shape,diff_count=int(np.count_nonzero(q!=z)),max_diff=float(abs(q-z).max()),sha256=ma[fn])
    for p in ('raw_conf.json','polished_conf.json','tail.json','step_stats.json'):assert ma[p]==mb[p]
    for p in ('K2_input.json','K2_tape.npz'):assert sha(a.parent/p)==sha(b.parent/p)
    f=[load(v/'forces.json') for v in (a,b)]
    for r in f[0]+f[1]:r.pop('force_s',None)
    assert f[0]==f[1] and len(f[0])==66
    return dict(target=item,gain=.12,force_terms_equal=66,tail_steps_equal=40,conf_exact=True,tape_sha=meta[0]['tape_sha'],**result)
