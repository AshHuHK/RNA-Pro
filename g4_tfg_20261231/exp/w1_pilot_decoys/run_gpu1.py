"""GPU 1. Reuse the immutable pilot engine on the fixed list of controls only."""
import sys,os,hashlib,json,time
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1]
S=T/'exp/w1_pilot/src'
H=T/'audits/b03_panel_audit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    if (T/'STOP').exists() or (T/'PAUSE').exists(): raise SystemExit(3)
    for p,v in [(S/'SHA256SUMS','033a9e5e6d6d7fbf39f540fa1f9adedb926a450eaa1e1fb24c1adb4539cfeb17'),
                (H/'host05.py','ea301facfa6628e050d70da6ba8c4e81f8a592f800b2dbc7ec4bd83a454adfc4')]:
        assert sha(p)==v,p
    for line in (D/'locked.sha256').read_text().splitlines():
        v,p=line.split('  ',1)
        assert sha(D/p)==v,p
guard()
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1'
sys.path.insert(0,str(H))
import host05 as h
sys.path.insert(0,str(S))
import runner_tfg as w
assert w.load_host is h.load_host and w.replay is h.replay and w.HERE==S
assert w.TEAM==T and w.SEEDS[0]==20261231
assert w.PILOT+w.DIAG==('7Q48','7SXP','8Q4O','8U5R_A','8TNS')
assert h.torch.cuda.device_count()==1
def verify_sentinel(output):
    sample=Path('7Q48/20261231/Arm2_G4Dir_b14')
    a=S.parent/'results'/sample
    b=output/sample
    assert w.complete(b)
    if not w.complete(a):return {'deferred':True}
    trace={}
    for f in ('raw.npz','polished.npz','tail.json','raw_conf.json','polished_conf.json'):
        assert (a/f).read_bytes()==(b/f).read_bytes(),f
        trace[f]=sha(b/f)
    # Wall time of the force kernel varies. Compare every physical log field.
    def force_data(folder):
        fs=json.loads((folder/'forces.json').read_text())
        assert len(fs)==34
        for step in fs:step.pop('force_s',None)
        return fs
    assert force_data(a)==force_data(b)
    trace['equal_forces']=34
    return trace
@h.torch.no_grad()
def run():
    start=time.monotonic()
    w.guard()
    name=sys.argv[1]
    assert name.isalnum()
    job=D/name
    job.mkdir()
    net,state,info=h.load_host(job,1)
    assert info['verified_before']==4092
    gate=job/'gate'
    gate.mkdir()
    w.gate(net,state,gate,info)
    groups=[]
    for k in ('7Q48',)+w.PILOT+w.DIAG:
        mode='decoys' if groups else 'sentinel'
        seed=w.SEEDS[0]
        target=D/mode
        guard()
        w.guard()
        ref=w.ref_for(k,seed)
        assert ref.parent.parent.name==('batchB' if k in ('8U5R_A','8TNS') else 'batchA')
        w.run_group(net,target,k,seed,mode)
        n=0
        for arm,b in w.arm_grid(k,mode):
            out=target/k/str(seed)/f'{arm}_b{round(b*100):02d}'
            assert w.complete(out)
            meta=json.loads((out/'meta.json').read_text())
            assert meta['arm']==arm and meta['budget']==b and meta['name']==k and meta['seed']==seed
            assert meta['vjps']==34 and meta['tail_slots']==43 and meta['tape_sha']==sha(ref/'tape.npz')
            assert min(meta['max_force_grad_dx'])>0
            n+=1
        assert n==(1 if mode=='sentinel' else 4)
        groups.append(dict(name=k,verified=h.verify(net,state),count=n,mode=mode))
        assert groups[-1]['verified']==4092
        if mode=='sentinel':print('Sentinel',verify_sentinel(target))
    w.guard()
    guard()
    w.write(job/'verified.json',dict(verified_after=h.verify(net,state),elapsed_s=time.monotonic()-start,
                groups=groups,sentinel=verify_sentinel(D/'sentinel'),pilot_lock=sha(S/'SHA256SUMS')))
    w.seal(job)
    print('COMPLETE',name,'groups',len(groups),'trajectories',sum(r['count'] for r in groups))
if __name__=='__main__':run()
