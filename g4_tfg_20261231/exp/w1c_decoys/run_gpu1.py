"""Wave 1C. GPU 1 only. The call site only writes below the independent run tree."""
import os,sys,json,hashlib,time
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1];V=T/'exp/w1c_synergy_and_restart';S=V/'src';H=T/'audits/b03_panel_audit'
PIN='f2a80d6d9f7f4e4da4c5f1eda10f2266f9f5da70303d21c3389d83874bca5ade'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    if (T/'STOP').exists() or (T/'PAUSE').exists():raise SystemExit(3)
    assert not (D/'SHA256SUMS').exists() and sha(S/'SHA256SUMS')==PIN
    assert sha(H/'host05.py')=='ea301facfa6628e050d70da6ba8c4e81f8a592f800b2dbc7ec4bd83a454adfc4'
    for f in ('locked.sha256','approved.sha256'):
        for line in (D/f).read_text().splitlines():
            h,p=line.split('  ',1)
            assert sha(D/p)==h,p
guard()
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1'
sys.path.insert(0,str(H))
import host05 as h
sys.path.insert(0,str(S))
import runner_tfg as w
import loop_c
import torch,numpy as np
from protenix.model.utils import uniform_random_rotation
assert w.load_host is h.load_host and w.replay is loop_c.replay and w.TEAM==T and w.HERE==S
assert torch.cuda.device_count()==1 and w.OLD==tuple(range(20261231,20261234)) and w.NEW==tuple(range(20261234,20261239))
def sentinel():
    rel=Path('7Q48/20261234/K2_CoordHog_a12')
    a,b=V/'results'/rel,D/'sentinel'/rel
    assert w.complete(a) and w.complete(b)
    result={}
    for name in ('raw.npz','polished.npz','raw_ions.npz','polished_ions.npz','raw_conf.json','polished_conf.json','tail.json','step_stats.json'):
        assert (a/name).read_bytes()==(b/name).read_bytes(),name
        result[name]=sha(b/name)
    def phys(d):
        steps=json.loads((d/'forces.json').read_text())
        assert len(steps)==66
        for r in steps:r.pop('force_s',None)
        return steps
    assert phys(a)==phys(b)
    result['equal_forces']=66
    return result
def grid():
    queues={q:list(w.design(q)) for q in ('sentinel','decoys')}
    assert queues['sentinel']==[('7Q48',20261234,'K2',('CoordHog',))]
    actual=[(k,s,e,a) for k,s,e,g in queues['decoys'] for a in g]
    expected={('7Q48',s,'K2',j+'_'+p) for s in w.NEW for j in ('Jrev','Jswap') for p in ('HogOnly','CoordHog','CoordTwoStage')}
    expected.update((k,s,'K2',j+'_CoordTwoStage'+suffix) for k in ('7Q48','7Q6L','7QA2','8U5R_A','8Q4O')
                    for s in (w.OLD if k=='7Q48' else w.OLD[:1]) for j in ('Jrev','Jswap') for suffix in ('','_Restart'))
    assert len(actual)==len(expected)==58 and set(actual)==expected
    queues['supplement']=[('7Q48',s,'LI2',('ExplicitCoord',)) for s in w.NEW]
    return queues

def regenerate(schedule,n,seed,second):
    # Inputs are limited to the common diffusion schedule, atom count and seed.
    z=dict(schedule=schedule,sample_id=torch.zeros(1,device='cuda',dtype=torch.int64))
    offset=seed+(200000 if second else 0)
    g=torch.Generator(device='cuda').manual_seed(offset)
    def draw(size,g=g):return torch.randn(size,dtype=torch.float32,device='cuda',generator=g)
    z['eps0']=draw((1,n,3))
    u=torch.empty((200,1,1,3),device='cuda');noise=torch.empty((200,1,n,3),device='cuda')
    for j in range(200):
        u[j]=draw((1,1,3));noise[j]=draw((1,n,3))
    st=np.random.get_state()
    try:
        np.random.seed(offset)
        z['rotation']=torch.stack([uniform_random_rotation(N_sample=1).float() for _ in range(200)]).cuda()
    finally:np.random.set_state(st)
    z.update(translation=u,eps=noise)
    if second:z['eps_restart']=draw((1,n,3),torch.Generator(device='cuda').manual_seed(seed+300000))
    return z
def assert_equal(u,v):
    assert u.keys()==v.keys()
    for k in u:assert w.identical(u[k],v[k]),k
def compute(net,name,seed,entity,ref,root,official):
    ctx=w.capture_sample(net,name,seed,entity,ref,root)
    kw,atoms,src,z,tape,a,seq=ctx
    assert sha(root/(entity+'_tape.npz'))==sha(official/(entity+'_tape.npz'))==sha(official/'K2_tape.npz')
    rna=regenerate(kw['noise_schedule'],a.n_rna,seed,False)
    assert_equal(rna,w.read_tape(ref/'tape.npz'))
    g=torch.Generator(device='cuda').manual_seed(seed+100000)
    for k,dim in [('eps0',(1,2,3)),('eps',(200,1,2,3))]:
        rna[k]=torch.cat((rna[k],torch.randn(dim,dtype=torch.float32,device='cuda',generator=g)),dim=-2)
    assert_equal(rna,tape)
    return ctx
@torch.no_grad()
def run():
    guard();w.guard();queues=grid()
    start=time.monotonic()
    label=sys.argv[1];assert label.isalnum()
    job=D/label;job.mkdir()
    net,state,info=w.load_host(job,1)
    assert info['verified_before']==4092
    g=job/'gate';g.mkdir();w.gate(net,state,g,info)
    groups=[]
    for queue,rows in queues.items():
        for name,seed,entity,arms in rows:
            guard();w.guard()
            ref=V/'native'/name/str(seed) if seed in w.NEW else w.ref_for(name,seed)
            assert w.complete(ref)
            official=V/'results'/name/str(seed)
            root=D/queue/name/str(seed);root.mkdir(parents=True,exist_ok=True)
            if entity=='LI2':
                common=D/'decoys'/name/str(seed)/'K2_tape.npz'
                assert sha(common)==sha(official/'K2_tape.npz')
                if not (root/'K2_tape.npz').exists():
                    with (root/'K2_tape.npz').open('xb') as f:f.write(common.read_bytes())
                assert sha(common)==sha(root/'K2_tape.npz')
            ctx=compute(net,name,seed,entity,ref,root,official)
            kw,atoms,src,z,tape,a,seq=ctx
            rs=''
            for arm in arms:
                w.check_stop()
                amp=w.amp(arm);assert amp==.12
                target=root/f'{entity}_{arm}_a12'
                restart=None
                if arm.endswith('_Restart'):
                    p=root/'tape_restart.npz'
                    restart=regenerate(kw['noise_schedule'],a.n_rna+2,seed,True)
                    assert_equal(restart,w.read_tape(official/p.name))
                    # Reproduce reference serialization, then use the verified local bytes.
                    w.save_tape(p,w.build_restart(tape,seed))
                    assert sha(p)==sha(official/p.name)
                    assert_equal(restart,w.read_tape(p));rs=sha(p)
                if not w.complete(target):
                    target.mkdir(exist_ok=True)
                    meta=dict(src,name=name,seed=seed,entity=entity,arm=arm,eff_amp=amp,budget=amp,oracle=False,
                              batch=ref.parent.parent.name,sha_native=sha(ref/'native.npz'),restart_sha=rs if restart else '',
                              rna_tape_sha=sha(ref/'tape.npz'),src_sha=PIN)
                    force=w.get_force(arm,a,seq,name,ref,meta)
                    assert force is not None and meta['oracle']
                    w.paired(net,ctx,force,meta,target,ref,restart)
                    del force
                assert w.complete(target)
                m=json.loads((target/'meta.json').read_text())
                assert (m['name'],m['seed'],m['entity'],m['arm'],m['eff_amp'])==(name,seed,entity,arm,amp)
                assert m['vjps']==(83 if restart else 66) and m['tail_slots']==40 and min(m['max_force_grad_dx'])>0
                assert m['rna_tape_sha']==sha(ref/'tape.npz') and m['src_sha']==PIN and m['restart_sha']==(rs if restart else '')
            del ctx,kw,atoms,src,z,tape,a,seq,restart
            n=w.verify(net,state);assert n==4092
            groups.append(dict(name=name,seed=seed,entity=entity,n=len(arms),queue=queue,verified=n,rng_exact=True,restart=rs))
        if queue=='sentinel':print('sentinel',sentinel(),flush=True)
    guard();w.guard()
    count=sum(row['n'] for row in groups)
    assert count==64 and sum(bool(r['restart']) for r in groups)==7
    w.write(job/'verified.json',dict(verified_after=w.verify(net,state),groups=groups,src_sha=PIN,
            elapsed_s=time.monotonic()-start,sentinel=sentinel(),trajectories=count))
    w.seal(job)
    print('COMPLETE',label,count,flush=True)
if __name__=='__main__':run()
