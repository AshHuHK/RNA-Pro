from host05 import *
import csv

@torch.no_grad()
def main(out):
    seed = 20261231
    name = '7Q48'
    src = ROOT/'work_rfmcofold_v4_g4_20261230'
    seq = json.loads((src/'evidence/g4_sets/data/sequences.json').read_text())[name]
    with open(src/'results/routes.tsv') as h:
        ref = next(r['chain_sha256'] for r in csv.DictReader(h,delimiter='\t') if r['id']==name)
    assert hashlib.sha256(seq.encode()).hexdigest() == ref
    out.mkdir()
    desc = describe(name,seq)
    (out/'input.json').write_text(json.dumps([desc]))
    net,state,info = load_host(out,1)
    kw,atoms,times = capture(net,desc,seed)
    info.update(times, seed=seed, name=name, seq_sha=ref, length=len(seq))
    print(times)
    tape = tape_for(kw,seed)
    np.savez(out/'tape.npz',**{k:v.cpu().numpy() for k,v in tape.items()})
    info.update(tape_sha=file_sha(out/'tape.npz'))
    trace = []
    def record(mod,args,kwargs):
        trace.append(kwargs['x_noisy'].clone())
    handle = net.diffusion_module.register_forward_pre_hook(record,with_kwargs=True)
    seed_all(seed)
    start = tick()
    try:
        native = net.sample_diffusion(**kw)
    finally:
        handle.remove()
    info['native_s']=tick()-start
    assert len(trace)==200 and torch.isfinite(native).all()
    print('Native', info['native_s'])
    zero_trace=[]
    start = tick()
    zero, meta = replay(kw,tape,zero_vjp=True,trace=zero_trace)
    info.update(meta, zero_s=tick()-start)
    diffs = (torch.stack(trace)-torch.stack(zero_trace)).abs().flatten(1).amax(1)
    info.update(max_diff=float((native-zero).abs().max()), max_step_input_diff=float(diffs.max()),
                exact_steps=sum(identical(u,v) for u,v in zip(trace,zero_trace)), exact_final=identical(native,zero),
                verified_after=verify(net,state), peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    print(info)
    assert info['max_diff']==0 and info['exact_final'] and info['exact_steps']==200
    tok = kw['input_feature_dict']['atom_to_token_idx'].cpu().numpy().astype('int64')
    assert len(set(atoms.chain_id))==1 and len(set(tok))==len(seq)
    for arm,x in [('native',native),('zero',zero)]:
        pred=x.cpu().numpy()
        np.savez(out/(arm+'.npz'),xyz=pred,atom_name=atoms.atom_name,token=tok,
                 res_id=atoms.res_id,res_name=atoms.res_name,chain_id=atoms.chain_id)
        info[arm+'_geometry']=geometry(pred,tok,atoms.atom_name)
    info.update(status='PASS')
    (out/'metrics.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info['native_geometry'], 'PASS')

if __name__=='__main__':
    assert sys.argv[1].isalnum()
    main(HERE/sys.argv[1])
