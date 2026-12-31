"""Gate 0 and paired B=1 replay. Default invocation runs the gate only."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[2]
BATCH=TEAM/'exp/p0_native_post21/batchA'
sys.path.insert(0,str(BATCH))
from batch import (capture_z,check_stop,read_tape,save_xyz,seal,complete,
                   sequences,write,BASE,SEEDS,IDS)
from host05 import (describe,file_sha,rot_vec_mul,core,torch,np,json,tape_for,identical,seed_all,tick,verify,load_host)
from confidence import native_confidence
sys.path.append(str(TEAM/"exp/w1_pilot/src"))
V2=TEAM/'exp/w1b_g4_v2'
V3=TEAM/'exp/w1c_synergy_and_restart'
sys.path.append(str(V2/'src'))
from safe7_v2 import topology,polish,safety
sys.path.append(str(TEAM/"exp/w1_g4_tfg"))
from routes import ref_for
from guides_c import build_c
from loop_c import replay,build_restart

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
    """Shadow the unmodified trajectory with a polished branch for t < 1.2."""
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
        assert log['vjps']==(200 if full else 66) and (full or force.calls==66)
        assert len(tail.logs)==40 and identical(tail.last,pred)
        save_xyz(out/('zero_'+mode+'.npz'),pred,kw,atoms)
        meta[mode]=log
        print('Gate',mode,{k:v for k,v in log.items() if k!='steps'},flush=True)
    restart=build_restart(tape,seed)
    save_tape(out/'tape_restart.npz',restart)
    plain_trace,zero_trace=[],[]
    expected,plain=replay(kw,tape,restart=restart,trace=plain_trace)
    null=NullForce()
    tail=Tail(kw,tape,a,False)
    actual,test=replay(kw,tape,restart=restart,force=null,trace=zero_trace,after=tail)
    assert all(identical(x,y) for x,y in zip(orig[:143],plain_trace[:143]))
    assert plain['vjps']==0 and test['vjps']==null.calls==83
    assert len(plain_trace)==len(zero_trace)==217
    assert len(tail.logs)==40 and identical(tail.last,actual)
    test.update(max_diff=float((actual-expected).abs().max()),
                exact_steps=sum(identical(x,y) for x,y in zip(plain_trace,zero_trace)))
    assert test['exact_steps']==217 and test['max_diff']==0.0 and identical(actual,expected)
    assert test['max_force_grad_dx']==[0.,0.,0.]
    save_xyz(out/'restart_noforce.npz',expected,kw,atoms)
    save_xyz(out/'restart_zero.npz',actual,kw,atoms)
    meta['restart']=test
    print('Gate Restart vs NoForce_Restart',{k:v for k,v in test.items() if k!='steps'},flush=True)
    meta.update(info,verified_after=verify(net,state),status='PASS')
    write(out/'gate.json',meta)
    seal(out)

from batch import extend
from design import design,amp,NEW,OLD
from routes import sha
import os
HINT=TEAM/'audits/b03_panel_audit/oracle_decoys.json'

def read_hint(name,arm):
    assert sha(HINT)=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
    row=json.loads(HINT.read_text())[name]
    key=arm.split('_')[0] if arm.startswith('J') else 'Q'
    return row[key],row['stems']


def save_tape(p,tape):
    if not p.exists():
        np.savez(p,**{k:v.cpu().numpy() for k,v in tape.items()})
    stored=read_tape(p)
    assert tape.keys()==stored.keys() and all(identical(v,stored[k]) for k,v in tape.items())

def reference(net,name,seed):
    if seed not in NEW:return ref_for(name,seed)
    assert name=='7Q48'
    ref=V3/'native'/name/str(seed)
    if complete(ref):
        assert (ref/'SHA256SUMS').stat().st_size and (ref/'native.npz').exists()
        return ref
    assert HERE.parent==V3
    ref.mkdir(parents=True,exist_ok=True)
    seq=sequences()[name]
    desc=describe(name,seq)
    write(ref/'input.json',[desc])
    net.configs.input_json_path=str(ref/'input.json')
    kw,atoms,m,z=capture_z(net,desc,seed)
    tape=tape_for(kw,seed)
    save_tape(ref/'tape.npz',tape)
    seed_all(seed)
    native=net.sample_diffusion(**kw)
    assert native.dtype==torch.float32 and torch.isfinite(native).all()
    save_xyz(ref/'native.npz',native,kw,atoms)
    write(ref/'native_conf.json',native_confidence(net,kw,z,native))
    write(ref/'meta.json',dict(m,name=name,seed=seed,tape_sha=sha(ref/'tape.npz')))
    seal(ref)
    print('NATIVE',name,seed,sha(ref/'native.npz'),flush=True)
    return ref

def get_force(arm,a,seq,name,ref,meta):
    if amp(arm)==0.:return None
    rings,stems=read_hint(name,arm)
    mode=arm.removeprefix('Jrev_').removeprefix('Jswap_').removesuffix('_Restart')
    if mode=='ExplicitCoord':rings=[sorted(r) for r in rings]
    if mode in ('ExplicitCoord','CoordHog','CoordTwoStage'):stems=[]
    meta.update(oracle=True,rings=rings,stems=stems,hint_sha=sha(HINT))
    return build_c(a,seq,rings,stems,mode)

def capture_sample(net,name,seed,entity,ref,root):
    seq=sequences()[name]
    if entity=='RNA':
        ctx=prepare(net,name,seed,ref,root)
    else:
        assert entity in ('K2','LI2')
        desc=describe(name,seq)
        desc['sequences'].append({'ion':{'ion':entity[:-1],'count':2}})
        ip=root/(entity+'_input.json')
        write(ip,[desc])
        net.configs.input_json_path=str(ip)
        kw,atoms,info,z=capture_z(net,desc,seed)
        a=topology(kw,atoms,seq)
        assert a.n_ions==2 and all(e.upper()==entity[:-1] for e in atoms.element[a.n_rna:])
        tape=extend(read_tape(ref/'tape.npz'),2,seed)
        tp=root/(entity+'_tape.npz')
        save_tape(tp,tape)
        if entity=='LI2':assert sha(tp)==sha(root/'K2_tape.npz')
        if seed in OLD:assert sha(tp)==sha(V2/'results'/name/str(seed)/tp.name)
        if HERE.parent!=V3:assert sha(tp)==sha(V3/'results'/name/str(seed)/tp.name)
        info.update(name=name,seed=seed,tape_sha=sha(tp))
        ctx=kw,atoms,info,z,tape,a,seq
    with np.load(ref/'native.npz') as r:
        assert all(np.array_equal(r[k],getattr(ctx[1],k)[:ctx[5].n_rna]) for k in ('atom_name','res_name','res_id','chain_id'))
    return ctx

def exact_xyz(x,p):
    with np.load(p,allow_pickle=False) as r:
        assert identical(x,torch.from_numpy(r['xyz']).cuda()),p

@torch.no_grad()
def paired(net,ctx,force,meta,out,ref,restart):
    kw,atoms,_,z,tape,a,seq=ctx
    n=a.n_rna
    tail=Tail(kw,tape,a,True)
    start=tick()
    raw,log=replay(kw,tape,restart=restart,force=force,after=tail,eff_amp=meta['eff_amp'])
    elapsed=tick()-start
    assert len(tail.logs)==log['tail_slots']==40
    expected=83 if restart is not None else 66
    assert log['updates']==(217 if restart is not None else 200)
    assert log['vjps']==len(log['steps'])==(expected if force is not None else 0)
    if force is None and not a.n_ions:
        exact_xyz(raw,ref/'native.npz')
        meta['native_exact']=True
    write(out/'step_stats.json',log.pop('steps'))
    meta.update(log,elapsed_s=elapsed)
    write(out/'tail.json',tail.logs)
    if force is not None:
        assert len(force.logs)==expected
        write(out/'forces.json',force.logs)
    for label,coords in [('raw',raw),('polished',tail.last)]:
        assert coords.dtype==torch.float32 and torch.isfinite(coords).all()
        save_xyz(out/(label+'.npz'),coords,kw,atoms,n)
        if a.n_ions:
            np.savez(out/(label+'_ions.npz'),xyz=coords[:,n:].cpu().numpy(),element=atoms.element[n:],
                     res_name=atoms.res_name[n:],chain_id=atoms.chain_id[n:])
        meta[label]=safety(coords,a)
        write(out/(label+'_conf.json'),native_confidence(net,kw,z,coords))
    core.check_fp32_deterministic()
    write(out/'meta.json',meta)
    seal(out)
    print('DONE',meta['name'],meta['seed'],meta['entity'],meta['arm'],meta['eff_amp'],round(elapsed,3),
          meta['raw']['all_clash_lt20'],meta['polished']['all_clash_lt20'],
          meta['polished']['ccd_bond_outliers'],meta['polished']['all_safety_ok'],flush=True)

def guard():
    lines=(HERE/'SHA256SUMS').read_text().splitlines()
    assert len(lines)>=10
    for line in lines:
        digest,p=line.split('  ',1)
        assert digest==file_sha(HERE/p),p

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--queue',choices=['gate','factor','restart','all','decoys','sentinel'],default='gate')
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
    guard()
    folder=HERE.parent/(args.queue if args.queue in ('decoys','sentinel') else 'results')
    for name,seed,entity,arms in design(args.queue):
        check_stop()
        ref=reference(net,name,seed)
        assert complete(ref)
        root=folder/name/str(seed)
        root.mkdir(parents=True,exist_ok=True)
        ctx=None
        for arm in arms:
            check_stop()
            gain=amp(arm)
            out=root/f'{entity}_{arm}_a{round(gain*100):02d}'
            if complete(out):
                assert (out/'SHA256SUMS').stat().st_size and (out/'meta.json').exists()
                continue
            out.mkdir(exist_ok=True)
            if ctx is None:ctx=capture_sample(net,name,seed,entity,ref,root)
            kw,atoms,src,z,tape,a,seq=ctx
            restart=None
            rs=''
            if arm.endswith('_Restart'):
                path=root/'tape_restart.npz'
                if HERE.parent!=V3:
                    path=V3/'results'/name/str(seed)/'tape_restart.npz'
                    assert path.is_file()
                save_tape(path,build_restart(tape,seed))
                restart=read_tape(path)
                rs=sha(path)
            meta=dict(src,name=name,seed=seed,entity=entity,arm=arm,eff_amp=gain,budget=gain,oracle=False,
                      batch=ref.parent.parent.name,sha_native=file_sha(ref/'native.npz'),restart_sha=rs,
                      rna_tape_sha=file_sha(ref/'tape.npz'),src_sha=file_sha(HERE/'SHA256SUMS'))
            force=get_force(arm,a,seq,name,ref,meta)
            assert (force is None)==(gain==0.)
            paired(net,ctx,force,meta,out,ref,restart)
        del ctx
        assert verify(net,state)==info['verified_before']
    guard()
    write(job/'verified.json',dict(verified_after=verify(net,state),options=vars(args)))
    seal(job)
    print('COMPLETE',args.run,args.queue)
if __name__=='__main__':main()
