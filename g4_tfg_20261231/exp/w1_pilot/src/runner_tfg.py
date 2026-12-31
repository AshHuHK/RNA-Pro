"""Gate 0 and paired B=1 replay. Default invocation runs the gate only."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[2]
BATCH=TEAM/'exp/p0_native_post21/batchA'
sys.path.insert(0,str(BATCH))
from batch import (capture_z,check_stop,read_tape,save_xyz,seal,complete,
                   sequences,write,BASE,SEEDS,IDS)
from host05 import (describe,file_sha,rot_vec_mul,core,torch,np,json,tape_for,identical,seed_all,tick,replay,verify,load_host)
from confidence import native_confidence
from safe7 import topology,polish,safety
sys.path.append(str(TEAM/"exp/w1_g4_tfg"))
from routes import ref_for
from antitrap import build_anti
from kernels import build_guide

def prepare(net,name,seed,ref,out):
    check_stop()
    seq=sequences()[name]
    assert complete(ref)
    desc=describe(name,seq)
    write(out/'input.json',[desc])
    net.configs.input_json_path=str(out/'input.json')
    kw,atoms,meta,z=capture_z(net,desc,seed)
    tape=read_tape(ref/'tape.npz')
    fresh=tape_for(kw,seed)
    assert tape.keys()==fresh.keys() and all(identical(tape[k],fresh[k]) for k in fresh)
    meta.update(tape_sha=file_sha(ref/'tape.npz'),name=name,seed=seed)
    return kw,atoms,meta,z,tape,topology(kw,atoms,seq),seq

class Tail:
    """Shadow the unmodified trajectory with a polished branch for t < 2.5."""
    def __init__(self,kw,tape,a,enabled):
        self.kw,self.tape,self.a,self.enabled=kw,tape,a,enabled
        self.last=None
        self.logs=[]
        self.args={k:v for k,v in kw.items() if k not in ('denoise_net','N_sample','noise_schedule')}

    @torch.no_grad()
    def __call__(self,raw,i):
        if self.last is None:
            candidate=raw.clone()
        else:
            t=self.tape
            x=self.last
            r=t['rotation'][i][:,None].expand(-1,x.shape[1],-1,-1)
            x=rot_vec_mul(r=r,t=x-x.mean(-2,keepdim=True))+t['translation'][i]
            prev,nxt=t['schedule'][i:i+2]
            th=prev*(1.8 if float(nxt)>1. else 1.)
            x=x+1.003*(th**2-prev**2).sqrt()*t['eps'][i]
            y=self.kw['denoise_net'](x_noisy=x,t_hat_noise_level=th.expand(x.shape[0]),
                                     chunk_size=None,**self.args)
            candidate=core.stock_step(x,y,th,nxt)
        assert torch.isfinite(candidate).all()
        if self.enabled:
            self.last,log=polish(candidate,self.a)
        else:
            assert identical(candidate,raw)
            self.last,log=candidate,dict(exact=True)
        self.logs.append(dict(i=i,**log))
        return raw

class NullForce:
    def __init__(self):self.calls=0
    def __call__(self,y,t):
        self.budget_vec=y.new_full((len(y),),.08)
        self.calls+=1
        return torch.zeros_like(y)

@torch.no_grad()
def gate(net,state,out,info):
    name,seed='7Q48',SEEDS[0]
    ref=ref_for(name,seed)
    for key in ('native.npz','tape.npz'):
        assert file_sha(ref/key)==file_sha(BASE/'trial1'/key)
    kw,atoms,meta,z,tape,a,seq=prepare(net,name,seed,ref,out)
    orig=[]
    def record(mod,args,kwargs):orig.append(kwargs['x_noisy'].clone())
    hook=net.diffusion_module.register_forward_pre_hook(record,with_kwargs=True)
    seed_all(seed)
    start=tick()
    try: native=net.sample_diffusion(**kw)
    finally: hook.remove()
    meta['native_s']=tick()-start
    assert identical(native,torch.from_numpy(np.load(ref/'native.npz')['xyz']).cuda())
    save_xyz(out/'native.npz',native,kw,atoms)
    assert file_sha(out/'native.npz')==file_sha(ref/'native.npz')
    meta['geometry']=safety(native,a)
    for mode in ('all','stride'):
        trace=[]
        full=(mode=='all')
        force=None if full else NullForce()
        tail=Tail(kw,tape,a,False)
        start=tick()
        pred,log=replay(kw,tape,zero_vjp=full,force=force,trace=trace,after=tail)
        log.update(elapsed_s=tick()-start,max_diff=float((pred-native).abs().max()),
                   exact_steps=sum(identical(x,y) for x,y in zip(orig,trace)))
        assert len(orig)==len(trace)==log['exact_steps']==200 and identical(native,pred)
        assert log['max_diff']==0 and log['max_force_grad_dx']==[0.,0.,0.]
        assert log['vjps']==(200 if full else 34) and (full or force.calls==34)
        assert len(tail.logs)==43 and identical(tail.last,pred)
        save_xyz(out/('zero_'+mode+'.npz'),pred,kw,atoms)
        meta[mode]=log
        print('Gate',mode,log,flush=True)
    meta.update(info,verified_after=verify(net,state),status='PASS')
    write(out/'gate.json',meta)
    seal(out)

from batch import extend
import shutil
PILOT=('7Q48','7SXP','8Q4O','8U5R_A')
DIAG=('8TNS',)
PRIOR=TEAM/'exp/p0_ion_pilot'
ION=TEAM/'exp/w1_ion_multi'
def arm_grid(name,queue):
    if queue=='sentinel':
        yield 'Arm2_G4Dir',.14
        return
    if queue=='decoys':
        for arm in ('Jrev','Jswap'):
            for budget in (.14,.25):yield arm,budget
        return
    yield 'Arm_RepairOnly',0.
    if name=='8FYH':return
    for arm in ('Arm1_C1Undir','Arm2_G4Dir'):
        for budget in (.14,.25):yield arm,budget
    if name in PILOT:yield 'Arm2_NoStackDist',.25
    if name in ('8TNS','8Q4O'):yield 'Arm_AntiTrap',.25

def native_at(ref):
    with np.load(ref/'native.npz',allow_pickle=False) as f:
        return torch.from_numpy(f['xyz']).cuda()

def build(arm,budget,a,seq,name,ref,meta):
    if arm=='Arm_RepairOnly':return None
    if arm=='Arm_AntiTrap':
        assert name in ('8TNS','8Q4O')
        force=build_anti(a,seq,native_at(ref),budget)
        meta['native_pairs']=force.pairs
        return force
    source=TEAM/'audits/b03_panel_audit/oracle_decoys.json'
    assert file_sha(source)=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
    row=json.loads(source.read_text())[name]
    rings=row[arm if arm in ('Jrev','Jswap') else 'Q']
    choice={'Arm1_C1Undir':'Arm1','Arm2_NoStackDist':'Arm2_G4Dir'}.get(arm,arm)
    force=build_guide(a,seq,rings,row['stems'],choice,no_stack_dist=arm=='Arm2_NoStackDist')
    force.guide.base_budget=budget
    meta.update(rings=rings,stems=row['stems'],hint_source=file_sha(source))
    return force

@torch.no_grad()
def paired(net,ctx,force,meta,out,count=0):
    kw,atoms,_,z,tape,a,seq=ctx
    n=len(atoms)-count
    tail=Tail(kw,tape,a,True)
    start=tick()
    raw,log=replay(kw,tape,force=force,after=tail)
    assert len(tail.logs)==43 and log['vjps']==(34 if force is not None else 0)
    if force is None and not count:
        assert identical(raw,native_at(ref_for(meta['name'],meta['seed'])))
    meta.update(log,elapsed_s=tick()-start)
    write(out/'tail.json',tail.logs)
    if force is not None:
        assert len(force.logs)==34
        write(out/'forces.json',force.logs)
    for label,coords in [('raw',raw),('polished',tail.last)]:
        assert coords.dtype==torch.float32 and torch.isfinite(coords).all()
        save_xyz(out/(label+'.npz'),coords,kw,atoms,n)
        if count:
            np.savez(out/(label+'_ions.npz'),xyz=coords[:,n:].cpu().numpy(),element=atoms.element[n:],
                     res_name=atoms.res_name[n:],chain_id=atoms.chain_id[n:])
        meta[label]=safety(coords,a)
        write(out/(label+'_conf.json'),native_confidence(net,kw,z,coords))
    core.check_fp32_deterministic()
    write(out/'meta.json',meta)
    return raw

def record(meta,out):
    seal(out)
    print('DONE',meta['name'],meta['seed'],meta['arm'],meta['budget'],round(meta['elapsed_s'],3),
          meta['raw']['clash_lt20'],meta['polished']['clash_lt20'],meta['polished']['ccd_bond_outliers'],flush=True)

def run_group(net,folder,name,seed,queue):
    ref=ref_for(name,seed)
    root=folder/name/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    ctx=None
    for arm,budget in arm_grid(name,queue):
        check_stop()
        out=root/f'{arm}_b{round(budget*100):02d}'
        if complete(out):continue
        out.mkdir(exist_ok=True)
        if ctx is None:ctx=prepare(net,name,seed,ref,root)
        kw,atoms,info,z,tape,a,seq=ctx
        meta=dict(info,arm=arm,budget=budget,batch=ref.parent.parent.name,sha_native=file_sha(ref/'native.npz'))
        force=build(arm,budget,a,seq,name,ref,meta)
        paired(net,ctx,force,meta,out)
        record(meta,out)

def ion_group(net,name,seed):
    ref=ref_for(name,seed)
    seq=sequences()[name]
    original=read_tape(ref/'tape.npz')
    for arm in ['RNA','K2','LI2']:
        check_stop()
        out=ION/name/str(seed)/arm
        if complete(out):continue
        out.mkdir(parents=True,exist_ok=True)
        if arm=='RNA' and seed==SEEDS[0]:
            repair=HERE.parent/'results'/name/str(seed)/'Arm_RepairOnly_b00'
            assert complete(repair)
            for k in ('raw.npz','polished.npz','raw_conf.json','polished_conf.json','tail.json'):
                shutil.copyfile(repair/k,out/k)
            shutil.copyfile(ref/'tape.npz',out/'tape.npz')
            write(out/'input.json',[describe(name,seq)])
            meta=json.loads((repair/'meta.json').read_text())
            meta.update(arm=arm,source='pilot/Arm_RepairOnly_b00')
            write(out/'meta.json',meta)
            record(meta,out)
            continue
        desc=describe(name,seq)
        count=0 if arm=='RNA' else 2
        if count:desc['sequences'].append({'ion':{'ion':arm[:-1],'count':2}})
        write(out/'input.json',[desc])
        net.configs.input_json_path=str(out/'input.json')
        kw,atoms,meta,z=capture_z(net,desc,seed)
        a=topology(kw,atoms,seq)
        with np.load(ref/'native.npz') as r:
            assert all(np.array_equal(r[k],getattr(atoms,k)[:a.n_rna]) for k in ('atom_name','res_name','res_id','chain_id'))
        assert a.n_ions==count and all(e.upper()==arm[:-1] for e in atoms.element[a.n_rna:])
        tape=extend(original,count,seed) if count else original
        np.savez(out/'tape.npz',**{k:v.cpu().numpy() for k,v in tape.items()})
        meta.update(name=name,seed=seed,arm=arm,budget=0.,batch=ref.parent.parent.name,
                    tape_sha=file_sha(out/'tape.npz'),rna_tape_sha=file_sha(ref/'tape.npz'))
        if arm=='LI2':assert meta['tape_sha']==file_sha(out.parent/'K2'/'tape.npz')
        ctx=kw,atoms,meta,z,tape,a,seq
        raw=paired(net,ctx,None,meta,out,count)
        if name in ('7Q48','7SXP') and seed==SEEDS[0]:
            prior=PRIOR/name/arm
            assert complete(prior)
            assert meta['tape_sha']==file_sha(prior/'tape.npz')
            assert identical(raw[:,:a.n_rna],native_at(prior))
            with np.load(prior/'ions.npz') as f:assert identical(raw[:,a.n_rna:],torch.from_numpy(f['xyz']).cuda())
        record(meta,out)

def guard():
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        digest,p=line.split('  ',1)
        assert digest==file_sha(HERE/p),p

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--queue',choices=['gate','pilot','decoys','sentinel','ions'],default='gate')
    p.add_argument('--run',required=True)
    args=p.parse_args()
    guard()
    check_stop()
    assert args.run.isalnum()
    job=HERE.parent/args.run
    job.mkdir()
    net,state,info=load_host(job,1)
    g=job/'gate'
    g.mkdir()
    gate(net,state,g,info)
    if args.queue in ('pilot','decoys','sentinel'):
        targets=PILOT+DIAG
        if args.queue=='pilot':targets+=('8FYH',)
        if args.queue=='sentinel':targets=('7Q48',)
        folder=HERE.parent/('results' if args.queue=='pilot' else args.queue)
        for name in targets:
            run_group(net,folder,name,SEEDS[0],args.queue)
            assert verify(net,state)==info['verified_before']
    if args.queue in ('pilot','ions'):
        for name in ('7SXP','7Q48','8Q4O','8TNS','8U5R_A'):
            for seed in SEEDS if name in ('7SXP','7Q48') else SEEDS[:1]:
                ion_group(net,name,seed)
            assert verify(net,state)==info['verified_before']
    guard()
    write(job/'verified.json',dict(verified_after=verify(net,state),options=vars(args)))
    seal(job)
    print('COMPLETE',args.run,args.queue)
if __name__=='__main__':main()
