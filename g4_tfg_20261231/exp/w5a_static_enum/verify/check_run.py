"""Wave 5A engineering gates. Never loads reference data, candidate probabilities or selection scores."""
from pathlib import Path
import csv,hashlib,json,os,sys
import numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
HERE=Path(__file__).resolve().parent
W=HERE.parent
SEQ=W.parents[1]/'audits/b03_panel_audit/runlist_Post21.tsv'
SEED=20261239
SRC=W/'src'
POOL=W/'candidates_P6plus2.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(index):
    paths={}
    for line in index.read_text().splitlines():
        h,filename=line.split('  ',1)
        assert filename not in paths
        f=index.parent/filename
        assert f.is_file() and sha(f)==h,f
        paths[filename]=h
    assert paths
    return paths

def gate(job):
    g=read(job/'gate/gate.json')
    verify(job/'gate/SHA256SUMS')
    assert g['model']=='protenix_base_default_v0.5.0'
    assert g['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
    assert g['verified_before']==g['verified_after']==4092
    assert g['batch']==1 and g['cycles']==10 and g['steps']==200 and g['seed']==SEED
    for tag,n in [('all',200),('stride',66)]:
        v=g[tag]
        assert v['vjps']==n and v['updates']==v['exact_steps']==200 and v['max_diff']==0
        assert sha(job/'gate/native.npz')==sha(job/'gate'/('zero_'+tag+'.npz'))
def check_pre():
    assert sha(SEQ)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
    assert sha(W/'prelaunch.sha256')=='301496be9874b3c903e6a0d9953e122175114183c454e83f46978cc09444ff18'
    verify(W/'prelaunch.sha256')
    verify(W/'inputs.sha256')
    verify(SRC/'SHA256SUMS')
    verify(W/'cpu/SHA256SUMS')
    verify(W/'cpu/pre_gpu.sha256')
    assert (W/'cpu/checks_complete.log').read_bytes()==(W/'cpu/checks.log').read_bytes()+b'PASS FP32 RNA, seven gates, K-RNA and K-K collisions, Probe and malformed inputs\n'
    assert sha(POOL)=='61264c38d57c7b549a78b8b8afc628e3ef0e860103c7c42a14a1abc2644618c0'
    with SEQ.open() as f:seq={r['id']:r['sequence'] for r in csv.DictReader(f,delimiter='\t')}
    return seq

def tapes(root):
    with np.load(root/'RNA_tape.npz') as r,np.load(root/'K2_tape.npz') as k:
        assert r.files==k.files
        for q in k.files:
            expected=r[q]
            data=k[q]
            if q in ('eps','eps0'):
                assert data.shape[-2]==expected.shape[-2]+2
                data=data[...,:-2,:]
            assert expected.shape==data.shape and expected.dtype==data.dtype and data.tobytes()==expected.tobytes()
    return sha(root/'RNA_tape.npz'),sha(root/'K2_tape.npz')
def arm_check(folder,tag,h,slot,q,name):
    manifest=verify(folder/'SHA256SUMS')
    m=read(folder/'meta.json')
    assert (m['seed'],m['entity'],m['name'],m['slot'],m['rings'])==(SEED,'K2',name,slot,q)
    assert (m['src_sha'],m['pool_sha'])==(sha(SRC/'SHA256SUMS'),sha(POOL))
    assert m['tape_sha']==h and m['rna_tape_sha']==tag
    assert m['eff_amp']==m['budget']==(.12 if slot else 0.)
    assert m['updates']==200 and m['tail_slots']==40
    t=read(folder/'tail.json')
    assert [v['i'] for v in t]==list(range(160,200))
    assert all(v['microsteps']==4 for v in t)
    steps=read(folder/'step_stats.json')
    assert len(steps)==m['vjps']==(66 if slot else 0)
    assert m['arm']==('CoordTwoStage' if slot else 'NoForceV2')
    count=ties=late=0
    if slot:
        force=np.load(folder/'force.npy',allow_pickle=False)
        assert force.shape==(66,1,m['atoms'],3) and force.dtype==np.float32 and np.isfinite(force).all()
        count=int(np.any(force!=0,axis=(1,2,3)).sum())
        assert float(np.max(np.abs(force)))==m['max_force_grad_dx'][0]
        f=read(folder/'forces.json')
        assert len(f)==66 and [v['i'] for v in steps]==list(range(94,160))
        for log,v in zip(f,steps):
            assert v['t']==log['t'] and not v['pass2'] and v['eff_amp']==.12
            active=log['t']<12
            assert log['weights']==dict(hog=1.,coord=1.,plan=.2 if active else 0.,pore_minr=.15 if active else 0.)
            assert set(log['terms'])=={k for k,w in log['weights'].items() if w}
            assert len(log['ion_assignment'])==len(q)-1 and len(set(log['ion_assignment']))==len(q)-1
            assert log['edges']==4*len(q)
            late+=int(active)
            ties+=int(log['assignment_ties']>1)
        assert late==23
    else:
        assert not ({'force.npy','forces.json'}&manifest.keys())
    fields=dict(name=name,slot=slot,n_rna=m['atoms']-2,n_steps=m['updates'],vjps=m['vjps'],
                nz_force=count,late=late,ties=ties,below_floor=sum(z['vjp_rms']<.01 for z in steps),
                zero_vjp=sum(z['vjp_rms']==0 for z in steps),bad_tail=sum(v['bad_end']>0 for v in t),
                rollbacks=sum(v['rollbacks'] for v in t),rejected=sum(v['rejected'] for v in t),
                tape_sha=h,sha=sha(folder/'SHA256SUMS'))
    for label in ('raw','polished'):
        for key in ('all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20','o3p_lt13',
                    'o3p_gt2','o3p_missing','c1_chirality_nonpos','ccd_bond_outliers','all_safety_ok'):
            fields[label+'_'+key]=m[label][key]
    return fields
def main():
    partial='--partial' in sys.argv
    seq=check_pre()
    job=W/'static1'
    gate(job)
    panel=read(POOL)['targets']
    assert seq.keys()==panel.keys()
    entries=[];tested=0
    for name in sorted(seq):
        root=W/'results'/name/str(SEED)
        if partial and not (root/'slot0/SHA256SUMS').exists():continue
        tag,h=tapes(root)
        tested+=1
        for rec in [dict(slot=0,rings=[]),*panel[name]['slots']]:
            sid=rec['slot']
            folder=root/f'slot{sid}'
            if partial and not (folder/'SHA256SUMS').exists():continue
            entries.append(arm_check(folder,tag,h,sid,rec['rings'],name))
    print('checked',len(entries),'tape pairs',tested,'K2_F',sum(r['slot']==0 for r in entries),
          'guides',sum(r['slot']>0 for r in entries),'unsafe',[(r['name'],r['slot']) for r in entries if not r['polished_all_safety_ok']])
    if partial:return
    verify(job/'SHA256SUMS')
    report=read(job/'verified.json')
    assert report['verified_after']==4092 and report['pool_sha']==sha(POOL)
    assert len(entries)==len(report['inventory'])==100 and tested==12
    assert len(report['external_data'])==4
    assert set(report['external_data'])=={'audits/b03_panel_audit/runlist_Post21.tsv','audits/b06_p0_and_kernel_audit/ccd.json',
                                        'exp/w1b_g4_v2/src/ccd_targets.json','exp/w5a_static_enum/candidates_P6plus2.json'}
    for item in entries:
        check=report['inventory'][item['name']+'/'+str(item['slot'])]
        assert item['sha']==check['sha'] and check['tape_sha']==item['tape_sha']
    for which in (0,1):
        subset=[r for r in entries if int(r['slot']>0)==which]
        print(len(subset),'arms', {k:sum(r[k] for r in subset) for k in list(entries[0])[4:] if k not in ('tape_sha','sha')})
    with (HERE/'arms.tsv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=entries[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(entries)
if __name__=='__main__':main()
