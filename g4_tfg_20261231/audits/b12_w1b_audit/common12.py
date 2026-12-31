"""No model imports. Independent frozen FP64 reference evaluation and FP32 input checks."""
import sys,os,json,math,numpy as np
from pathlib import Path
from itertools import combinations,permutations
from functools import lru_cache
from collections import Counter,defaultdict
from statistics import mean,median
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
B9=D.parent/'b09_w1_pilot_audit'
sys.path.insert(0,str(B9))
import measure as score9
from measure import T,B6,B3,IDX,IDS,EXT,SEEDS,P0,IM,frozen,GRAPH,HINT,sha,load,allatom,bonds,table,mask_check,eqnp,p0,PILOT,G5,G6
from source_checks import checked,ref
from distortion import paired,anatomy
from report import DETAIL,SUM,MEAN,grouped
from census import tsv
A11=T/'exp/w1b_g4_v2'
E12=T/'exp/w1b_decoys_v2'
SRC=A11/'src'
S0=SEEDS[0]
REPAIR='RepairOnlyV2'
ZERO='NoForceV2'
BASIC='Arm1_C1UndirV2'
HOG='Arm2_HogOnly'
TWO='Arm2_TwoStage'
AT='Arm_AntiTrapV2'
C='ExplicitCoord'
H='CoordHog'
J1='Jrev_HogOnly';J2='Jswap_HogOnly'
CJ1='Jrev_CoordHog';CJ2='Jswap_CoordHog'
SPECIAL=('7SXP','7Q48')
PIN='532805a9c00c5ff923f001c2f5773f773d6128c9884175674ce8264e598066bd'
STAGES=('raw','polished')
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(IDS)==12
# Expand the v1 helper's input whitelist to precisely the 12 approved Post21 RNA chains.
score9.G6=tuple(IDS)
allatom.D=D/'runtime'
def output(path,data,cols=None):
    assert not (D/'SHA256SUMS').exists()
    if cols:data=[{k:q.get(k) for k in cols} for q in data]
    table(D/(path+'.tsv'),data)
def dump(path,data):
    assert not (D/'SHA256SUMS').exists()
    (D/(path+'.json')).write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
def locks():
    assert sha(SRC/'SHA256SUMS')==PIN
    assert sha(B9/'SHA256SUMS')=='ab0a3c35145583329560515709439ab0bba4a77d1c39a8b64a573c946c17deec'
    assert sha(B3/'SHA256SUMS')=='50f35215cbb7c6d248965e784be16cdda9f1306f75fd9f806e44b2b57f6176b4'
    assert sha(B6/'SHA256SUMS')=='a15748ded755ae00bd9368501395f92d76468220cb2eb15fb02d7907ecd3b46e'
    assert sha(IM/'SHA256SUMS')=='22663fae454dad15069f5257cbc14e464cfe67cd1636fec98841fc3b551f05e0'
    for p in [SRC,B3,B6,B9,P0/'batchA',P0/'batchB',IM]:checked(p)
    checked(B6,'validation_tools.sha256');checked(E12,'locked.sha256');checked(D,'prereg.sha256')
def folder(k,s,e,a,b,run=None):
    if run is None:run=E12/'decoys' if a in (J1,J2,CJ1,CJ2) else A11/'results'
    return run/k/str(s)/f'{e}_{a}_a{round(b*100):02d}'
def jobs():
    for k in IDS:
        for s in (SEEDS if k in SPECIAL else SEEDS[:1]):
            yield k,s,'RNA',REPAIR,0.
            for e in ('K2','LI2'):yield k,s,e,ZERO,0.
            if k in SPECIAL:
                for e in ('K2','LI2'):yield k,s,e,C,.12
                for a in (H,CJ1,CJ2):yield k,s,'K2',a,.12
            if s==S0:
                if k in PILOT:yield k,s,'RNA',BASIC,.12
                if k in G5:
                    for a in (HOG,TWO,J1,J2):
                        for b in (.12,.16):yield k,s,'RNA',a,b
                if k in ('8TNS','8Q4O'):yield k,s,'RNA',AT,.16
def temps(tape):
    with np.load(tape) as z:sig=z['schedule']
    assert sig.shape==(201,) and sig.dtype==np.float32
    return sig[:-1]*np.where(sig[1:]>1.,np.float32(1.8),np.float32(1.))
def env(t):
    if t>60:return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.
def same(x,y,tol=5e-6):return abs(x-y)<=tol*max(1.,abs(x))
def gate(job,final=True):
    f=job/'gate';checked(f)
    m=load(f/'gate.json')
    assert m['status']=='PASS' and m['model']=='protenix_base_default_v0.5.0'
    assert m['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
    assert m['cycles']==10 and m['steps']==200 and m['verified_before']==m['verified_after']==4092
    for label,n in [('all',200),('stride',66)]:
        q=m[label]
        assert q['vjps']==n and q['exact_steps']==200 and q['max_diff']==0 and q['tail_slots']==40
        assert q['max_force_grad_dx']==[0,0,0] and all(r['actual_rms']==0. for r in q['steps'])
        eqnp(f/('zero_'+label+'.npz'),f/'native.npz',True)
    eqnp(f/'native.npz',p0('7Q48',S0)/'native.npz',True)
    if final:
        checked(job)
        assert load(job/'verified.json')['verified_after']==4092
def cross():
    rel=Path('7Q48/20261231/RNA_Arm2_HogOnly_a12')
    a=A11/'results'/rel;b=E12/'sentinel'/rel
    h0=checked(a);h1=checked(b)
    m0,m1=[load(v/'meta.json') for v in (a,b)]
    for m in [m0,m1]:
        assert m['name']=='7Q48' and m['seed']==S0 and m['arm']==HOG and m['eff_amp']==.12
        assert m['vjps']==66 and min(m['max_force_grad_dx'])>0 and m['src_sha']==PIN
        for name in ('elapsed_s','features_s','trunk_s'):m.pop(name)
    assert m0==m1
    delta={}
    for st in STAGES:
        name=st+'.npz'
        eqnp(a/name,b/name,True)
        with np.load(a/name) as aa,np.load(b/name) as bb:
            x,y=aa['xyz'],bb['xyz']
            delta[st]=dict(sha256=h0[name],shape=list(x.shape),diff_count=int(np.count_nonzero(x!=y)),max_abs_diff=float(np.max(abs(x-y))))
        assert h0[st+'_conf.json']==h1[st+'_conf.json']
    for name in ('tail.json','step_stats.json'):assert h0[name]==h1[name]
    aa,bb=[load(p/'forces.json') for p in (a,b)]
    for q in aa+bb:q.pop('force_s',None)
    assert len(aa)==len(bb)==66 and aa==bb
    assert sha(a.parent/'input.json')==sha(b.parent/'input.json')
    return dict(id='7Q48',seed=S0,arm=HOG,eff_amp=.12,tape=m0['tape_sha'],force_steps=66,
        tail_steps=40,meta_without_time=True,confidence_exact=True,max_force_grad_dx=m0['max_force_grad_dx'],**delta)
