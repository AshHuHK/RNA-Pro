"""GPU 1 only. Reuse frozen §11 implementations with an independent host and output tree."""
import os,sys,json,hashlib,time
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1]
S=T/'exp/w1b_g4_v2/src'
H=T/'audits/b03_panel_audit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    if (T/'STOP').exists() or (T/'PAUSE').exists():raise SystemExit(3)
    assert sha(S/'SHA256SUMS')=='532805a9c00c5ff923f001c2f5773f773d6128c9884175674ce8264e598066bd'
    assert sha(H/'host05.py')=='ea301facfa6628e050d70da6ba8c4e81f8a592f800b2dbc7ec4bd83a454adfc4'
    for line in (D/'locked.sha256').read_text().splitlines():
        h,f=line.split('  ',1)
        assert sha(D/f)==h,f
guard()
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1'
sys.path.insert(0,str(H))
import host05 as h
sys.path.insert(0,str(S))
import runner_tfg as w
import v2_loop
assert w.load_host is h.load_host and w.replay is v2_loop.replay and w.TEAM==T and w.HERE==S
assert h.torch.cuda.device_count()==1 and w.SEEDS==(20261231,20261232,20261233)
def sentinel():
    rel=Path('7Q48/20261231/RNA_Arm2_HogOnly_a12')
    a,b=S.parent/'results'/rel,D/'sentinel'/rel
    assert w.complete(a) and w.complete(b)
    result={}
    for name in ('raw.npz','polished.npz','raw_conf.json','polished_conf.json','tail.json','step_stats.json'):
        assert (a/name).read_bytes()==(b/name).read_bytes(),name
        result[name]=sha(b/name)
    def phys(d):
        steps=json.loads((d/'forces.json').read_text())
        assert len(steps)==66
        for row in steps:row.pop('force_s',None)
        return steps
    assert phys(a)==phys(b)
    result['equal_forces']=66
    return result
def check_design():
    sent=list(w.design('sentinel'))
    assert sent==[('7Q48',20261231,'RNA',[('Arm2_HogOnly',.12)])]
    decoys=list(w.design('decoys'))
    actual=[(k,s,e,a,f) for k,s,e,g in decoys for a,f in g]
    plan={(k,20261231,'RNA',p+'_HogOnly',f) for k in ('7Q48','7SXP','8Q4O','8U5R_A','8TNS')
          for p in ('Jrev','Jswap') for f in (.12,.16)}
    plan.update((k,s,'K2',p+'_CoordHog',.12) for k in ('7SXP','7Q48') for s in w.SEEDS for p in ('Jrev','Jswap'))
    assert len(actual)==len(plan)==32 and set(actual)==plan
@h.torch.no_grad()
def run():
    guard();w.guard();check_design()
    start=time.monotonic()
    label=sys.argv[1]
    assert label.isalnum()
    job=D/label;job.mkdir()
    net,state,info=w.load_host(job,1)
    assert info['verified_before']==4092
    g=job/'gate';g.mkdir()
    w.gate(net,state,g,info)
    groups=[]
    for queue in ('sentinel','decoys'):
        for name,seed,entity,arms in w.design(queue):
            guard();w.guard()
            ref=w.ref_for(name,seed)
            assert w.complete(ref)
            assert ref.parent.parent.name==('batchB' if name in ('8U5R_A','8TNS') else 'batchA')
            root=D/queue/name/str(seed)
            root.mkdir(parents=True,exist_ok=True)
            ctx=None
            for arm,amp in arms:
                w.check_stop()
                target=root/f'{entity}_{arm}_a{round(amp*100):02d}'
                if not w.complete(target):
                    target.mkdir(exist_ok=True)
                    if ctx is None:ctx=w.capture_sample(net,name,seed,entity,ref,root)
                    if entity=='K2':
                        official=S.parent/'results'/name/str(seed)/'K2_tape.npz'
                        assert sha(official)==sha(root/'K2_tape.npz')
                    kw,atoms,src,z,tape,a,seq=ctx
                    meta=dict(src,name=name,seed=seed,entity=entity,arm=arm,eff_amp=amp,budget=amp,oracle=False,
                              batch=ref.parent.parent.name,sha_native=sha(ref/'native.npz'),
                              rna_tape_sha=sha(ref/'tape.npz'),src_sha=sha(S/'SHA256SUMS'))
                    force=w.get_force(arm,a,seq,name,ref,meta)
                    assert force is not None and meta['oracle']
                    w.paired(net,ctx,force,meta,target,ref)
                    del force,kw,atoms,tape,z,a
                assert w.complete(target)
                m=json.loads((target/'meta.json').read_text())
                assert (m['name'],m['seed'],m['entity'],m['arm'],m['eff_amp'])==(name,seed,entity,arm,amp)
                assert m['vjps']==66 and m['tail_slots']==40 and min(m['max_force_grad_dx'])>0
                assert m['rna_tape_sha']==sha(ref/'tape.npz') and m['src_sha']==sha(S/'SHA256SUMS')
            del ctx
            n=w.verify(net,state)
            assert n==4092
            groups.append(dict(name=name,seed=seed,entity=entity,n=len(arms),queue=queue,verified=n))
        if queue=='sentinel':print('sentinel',sentinel(),flush=True)
    guard();w.guard()
    count=sum(row['n'] for row in groups)
    assert count==33
    w.write(job/'verified.json',dict(verified_after=w.verify(net,state),groups=groups,src_sha=sha(S/'SHA256SUMS'),
            elapsed_s=time.monotonic()-start,sentinel=sentinel(),trajectories=count))
    w.seal(job)
    print('COMPLETE',label,count,flush=True)
if __name__=='__main__':run()
