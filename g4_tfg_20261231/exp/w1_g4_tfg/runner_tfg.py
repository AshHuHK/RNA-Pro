"""Gate 0 and paired B=1 replay. Default invocation runs the gate only."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[1]
BATCH=TEAM/'exp/p0_native_post21/batchA'
sys.path.insert(0,str(BATCH))
from batch import (capture_z,check_stop,read_tape,save_xyz,seal,complete,
                   sequences,write,BASE,SEEDS,IDS)
from host05 import (describe,file_sha,rot_vec_mul,core,torch,np,json,tape_for,identical,seed_all,tick,replay,verify,load_host)
from confidence import native_confidence
from safety import topology,polish,shake,safety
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
    ref=BATCH/name/str(seed)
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

@torch.no_grad()
def oracle(net,name,seed,arm,ref,out,*,no_stack_dist=False,virtual_k=False):
    kw,atoms,meta,z,tape,a,seq=prepare(net,name,seed,ref,out)
    meta.update(arm=arm,no_stack_dist=no_stack_dist,virtual_k=virtual_k)
    force=None
    if arm!='Arm_RepairOnly':
        source=TEAM/'audits/b03_panel_audit/oracle_decoys.json'
        assert file_sha(source)=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
        row=json.loads(source.read_text())[name]
        rings=row[arm if arm in ('Jrev','Jswap') else 'Q']
        force=build_guide(a,seq,rings,row['stems'],arm,no_stack_dist=no_stack_dist,virtual_k=virtual_k)
        meta.update(rings=rings,stems=row['stems'],hint_source=file_sha(source))
    tail=Tail(kw,tape,a,True)
    start=tick()
    raw,log=replay(kw,tape,force=force,after=tail)
    assert len(tail.logs)==43 and log['vjps']==(34 if force else 0)
    if force is None:
        with np.load(ref/'native.npz') as r:assert identical(raw,torch.from_numpy(r['xyz']).cuda())
    fixed=shake(tail.last,a)
    meta.update(log,elapsed_s=tick()-start,pre_shake=safety(tail.last,a))
    write(out/'tail.json',tail.logs)
    if force is not None:write(out/'forces.json',force.logs)
    for label,x in [('raw',raw),('polished',fixed)]:
        save_xyz(out/(label+'.npz'),x,kw,atoms)
        meta[label]=safety(x,a)
        write(out/(label+'_conf.json'),native_confidence(net,kw,z,x))
    core.check_fp32_deterministic()
    write(out/'meta.json',meta)
    seal(out)
    print(name,seed,arm,meta['raw'],meta['polished'],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--arms',nargs='+',default=[])
    parser.add_argument('--targets',nargs='+',default=['7Q48'])
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=[SEEDS[0]])
    parser.add_argument('--virtual-k',action='store_true')
    parser.add_argument('--no-stack-dist',action='store_true')
    args=parser.parse_args()
    assert args.run.isalnum() and all(arm.isidentifier() for arm in args.arms)
    check_stop()
    folder=HERE/args.run
    folder.mkdir()
    net,state,info=load_host(folder,1)
    g=folder/'gate'
    g.mkdir()
    gate(net,state,g,info)
    for name in args.targets:
        assert name in sequences()
        for seed in args.seeds:
            ref=BATCH/name/str(seed)
            for arm in args.arms:
                out=folder/name/str(seed)/arm
                out.mkdir(parents=True)
                oracle(net,name,seed,arm,ref,out,no_stack_dist=args.no_stack_dist,virtual_k=args.virtual_k)
    write(folder/'verified.json',dict(verified_after=verify(net,state),options=vars(args)))
    seal(folder)
if __name__=='__main__':main()
