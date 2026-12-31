"""Check pairs in Wave 2B only. No reference file or accuracy metric."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
W=D.parent
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
sel=h(W/'selection/selections_locked.json')
assert sel=='f442267b5afe0764a8819078873d6a1d7baab215dc67a755a33445f65149215f'
verified=load(W/'famrun1/verified.json')
assert verified['frozen_selection']==sel and verified['verified_after']==4092
runs=slots=vjps=unsafe_tail=reject=0
for n in ('8U5R_A','8Q4O'):
    for s in range(20261234,20261237):
        p=W/'family'/n/str(s)
        assert h(p/'native.npz')==h(p/'RNA_NoForceV2/raw.npz')
        with np.load(p/'RNA_tape.npz',allow_pickle=False) as a,np.load(p/'K2_tape.npz',allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                v=b[k]
                if k in ('eps','eps0'):
                    assert v.shape[-2]==a[k].shape[-2]+2
                    v=v[...,:-2,:]
                assert v.dtype==a[k].dtype and v.tobytes()==a[k].tobytes()
        for key in ('RNA_NoForceV2','K2_NoForceV2','K2_CoordTwoStage'):
            x=p/key
            use=key=='K2_CoordTwoStage'
            r=load(x/'meta.json')
            assert n==r['name'] and s==r['seed'] and key==r['entity']+'_'+r['arm']
            assert r['oracle']==use==('rings' in r)
            assert r['native_sha']==h(p/'native.npz') and r['rna_tape_sha']==h(p/'RNA_tape.npz')
            assert r['tape_sha']==h(p/(r['entity']+'_tape.npz'))
            assert r['updates']==200 and r['tail_slots']==40
            assert r['vjps']==(66 if use else 0) and r['eff_amp']==(.12 if use else 0.)
            assert r['src_sha']==verified['src_sha']
            tail=load(x/'tail.json')
            assert len(tail)==40 and all(v['microsteps']==4 for v in tail)
            unsafe_tail+=sum(v['bad_end']>0 for v in tail)
            reject+=sum(v['rejected'] for v in tail)
            ss=load(x/'step_stats.json')
            assert len(ss)==r['vjps'] and not any(v['pass2'] for v in ss)
            if use:
                f=load(x/'forces.json')
                assert [v['i'] for v in ss]==list(range(94,160)) and len(f)==66
                assert len(r['rings'])==3
                for v,log in zip(ss,f):
                    assert v['eff_amp']==.12 and v['t']==log['t']
                    late=v['t']<12
                    assert log['weights']==dict(hog=1.,coord=1.,plan=.20*late,pore_minr=.15*late)
                    assert log['edges']==12 and log.get('plane_masked',0)==0
            runs+=1
            slots+=len(tail)
            vjps+=len(ss)
        print(n,s,h(p/'K2_tape.npz'))
assert runs==18 and vjps==396 and slots==720
print('runs vjps tail_slots bad_tail_slots rejected_microsteps',runs,vjps,slots,unsafe_tail,reject)
