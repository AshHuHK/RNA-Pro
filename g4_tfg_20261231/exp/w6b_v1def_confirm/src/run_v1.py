"""Secondary no-force comparison only. Keep the original v0.5.0 experiment frozen."""
from pathlib import Path
import sys,os
from contextlib import nullcontext
SRC=Path(__file__).resolve().parent
WAVE=SRC.parent
CHANNEL=SRC.parents[2]
RUNID=sys.argv[1]
assert RUNID.isalnum() and RUNID.startswith('v1run')
JOB=WAVE/RUNID
RESULTS=WAVE/'results'
external=set()
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(CHANNEL):return
    if any(p.is_relative_to(q) for q in (SRC,JOB,RESULTS,CHANNEL/'work/a02_preflight/runtime')):return
    if p.suffix in ('.py','.pyc','.sh'):return
    rel=str(p.relative_to(CHANNEL))
    if rel in {'audits/b03_panel_audit/runlist_Post21.tsv','audits/b18_w2_w3_audit/w3_sequences.tsv',
               'audits/b06_p0_and_kernel_audit/ccd.json','exp/w1b_g4_v2/src/ccd_targets.json'}:
        external.add(rel)
        return
    raise PermissionError(p)
sys.addaudithook(audit)
from engine_v2 import *

def shared(kw,a,seed):
    base={k:v.cuda() for k,v in core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,seed).items()}
    return extend(base,2,seed)

@torch.no_grad()
def zero_gate(net,state,info,context,root,paired_noise):
    kw,atoms,meta,z,a,seq=context
    seed=FIRST
    root.mkdir()
    # First compare an untouched native draw. Then feed the common RNA-prefix
    # noise at the native sampler's random-input boundary and repeat both VJPs.
    tape=shared(kw,a,seed) if paired_noise else tape_for(kw,seed)
    values=dict(meta,**{k:v for k,v in info.items() if k!='model'})
    values.update(tape_sha=save_tape(root/'K2_tape.npz',tape),paired_noise=paired_noise)
    orig=[]
    def record(mod,args,kwargs):orig.append(kwargs['x_noisy'].clone())
    calls=[]
    def normal(*args,**kwargs):
        assert not args and 'size' in kwargs
        ix=len(calls)
        if ix==0: v=tape['eps0']
        elif ix%2: v=tape['translation'][(ix-1)//2]
        else: v=tape['eps'][(ix-2)//2]
        assert tuple(kwargs['size'])==tuple(v.shape) and v.dtype==kwargs.get('dtype',torch.float32)
        assert v.device.type=='cuda' and torch.device(kwargs['device']).type=='cuda'
        calls.append(ix)
        return v.clone()
    seed_all(seed)
    hook=net.diffusion_module.register_forward_pre_hook(record,with_kwargs=True)
    try:
        with (patch.object(torch,'randn',normal) if paired_noise else nullcontext()):
            native=net.sample_diffusion(**kw)
    finally:hook.remove()
    assert len(orig)==200 and len(calls)==(401 if paired_noise else 0)
    values['randn_replay_calls']=len(calls)
    np.save(root/'native.npy',native.cpu().numpy(),allow_pickle=False)
    def hash_trace(xs):
        return [hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest() for x in xs]
    values['native_input_sha256']=hash_trace(orig)
    for mode in ('full','window'):
        check_stop()
        trace=[]
        full=mode=='full'
        force=None if full else NullForce()
        tail=Tail(kw,tape,a,False)
        pred,log=replay(kw,tape,zero_vjp=full,force=force,trace=trace,after=tail)
        log.update(max_diff=float((pred-native).abs().max()),exact_steps=sum(identical(x,y) for x,y in zip(orig,trace)))
        assert len(trace)==log['exact_steps']==200 and log['max_diff']==0. and identical(native,pred)
        assert log['vjps']==(200 if full else 66) and (full or force.calls==66)
        assert log['max_force_grad_dx']==[0.,0.,0.] and len(tail.logs)==40 and identical(tail.last,pred)
        assert [s['i'] for s in log['steps']]==list(range(200) if full else range(94,160))
        np.save(root/(mode+'.npy'),pred.cpu().numpy(),allow_pickle=False)
        assert file_sha(root/'native.npy')==file_sha(root/(mode+'.npy'))
        log['input_sha256']=hash_trace(trace)
        assert log['input_sha256']==values['native_input_sha256']
        values[mode]=log
        print('Gate',root.name,mode,{k:v for k,v in log.items() if k!='steps'},flush=True)
    values['verified_after']=verify(net,state)
    assert values['verified_after']==info['verified_before']
    write(root/'gate.json',values)
    seal(root)
    return native

@torch.no_grad()
def main():
    check_stop()
    src=guard(SRC)
    for module in ('host_v2','roster','confidence_v2','engine_v2','loop_c'):
        assert Path(sys.modules[module].__file__).resolve()==SRC/(module+'.py')
    panel=set(sequences())
    assert len(panel-NEG)==12 and len(NEG)==13
    JOB.mkdir()
    net,state,info=load_host(JOB,1)
    assert info['c_z']==128 and info['params']==368484735 and info['verified_before']==4174
    write(JOB/'host.json',info)
    ctx=capture_entity(net,'7Q48',FIRST,'K2',JOB)
    zero_gate(net,state,info,ctx,JOB/'gate_native',False)
    sentry=zero_gate(net,state,info,ctx,JOB/'gate_shared',True)
    del ctx
    inventory=[]
    for n in sorted(panel,key=lambda x:(x not in NEG,x not in ('7Q48','8K30_A'),x)):
        for seed in ([20261231] if n in NEG else [FIRST,20261241]):
            root=RESULTS/n/str(seed)
            entities=['RNA','K2']+(['LI2'] if n not in NEG else [])
            for entity in entities:
                check_stop()
                ctx=capture_entity(net,n,seed,entity,root)
                kw,atoms,data,z,a,seq=ctx
                if entity=='RNA':
                    base=tape_for(kw,seed)
                    tape=base
                    prefix={k:getattr(atoms,k).copy() for k in ['atom_name','res_name','res_id','chain_id']}
                else:
                    assert all(np.array_equal(v,getattr(atoms,k)[:a.n_rna]) for k,v in prefix.items())
                    tape=extend(base,2,seed)
                    assert identical(tape['schedule'],kw['noise_schedule'])
                    assert all(identical(tape[k][...,:-2,:],base[k]) for k in ('eps0','eps'))
                h=save_tape(root/(entity+'_tape.npz'),tape)
                if entity=='RNA':rsha=h
                if entity=='LI2':assert h==file_sha(root/'K2_tape.npz')
                out=root/(entity+'_NoForceV2')
                if not complete(out):
                    out.mkdir(exist_ok=True)
                    meta=dict(data,arm='NoForceV2',eff_amp=0.,budget=0.,src_sha=src,tape_sha=h,
                              rna_tape_sha=rsha,weights=WEIGHT_SHA,oracle=False)
                    paired(net,ctx,tape,None,meta,out)
                m=json.loads((out/'meta.json').read_bytes())
                assert m['src_sha']==src and m['weights']==WEIGHT_SHA and m['tape_sha']==h
                assert m['vjps']==0 and m['msa_rows']==1 and m['c_z']==128 and m['model']==NAME
                assert complete(out)
                if n=='7Q48' and seed==FIRST and entity=='K2':
                    assert h==file_sha(JOB/'gate_shared/K2_tape.npz')
                    with np.load(out/'raw.npz',allow_pickle=False) as r,np.load(out/'raw_ions.npz',allow_pickle=False) as ions:
                        raw=torch.from_numpy(np.concatenate([r['xyz'],ions['xyz']],axis=1)).cuda()
                    assert identical(sentry,raw)
                    print('Raw K2 shared == native shared, all atoms 0.0 A',flush=True)
                inventory.append(dict(name=n,seed=seed,entity=entity,path=str(out.relative_to(WAVE)),
                                      tape_sha=h,sha=file_sha(out/'SHA256SUMS')))
            assert verify(net,state)==info['verified_before'] and guard(SRC)==src
    assert len(inventory)==98 and len(external)==4
    write(JOB/'verified.json',dict(inventory=inventory,src_sha=src,external_data={p:file_sha(CHANNEL/p)
          for p in sorted(external)},verified_after=verify(net,state)))
    seal(JOB)
    print('COMPLETE',RUNID,len(inventory),flush=True)
if __name__=='__main__':main()
