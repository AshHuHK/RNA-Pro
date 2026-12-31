"""Offline weights, trace, paired replay and provenance checks."""
from common36 import *
allowed={'audits/b03_panel_audit/runlist_Post21.tsv','audits/b18_w2_w3_audit/w3_sequences.tsv',
         'audits/b06_p0_and_kernel_audit/ccd.json','exp/w1b_g4_v2/src/ccd_targets.json'}
def files(p):
    a=checked(p)
    assert set(a)=={i.name for i in p.iterdir() if i.is_file() and i.name!='SHA256SUMS'},p
    return a
def validate_host(root,v):
    files(root)
    m=load(root/'host.json');inv=load(root/'verified.json')
    name,cz,params,h=MODEL[v]
    assert m['model']==name and m['sha256']==h and m['params']==params and m['c_z']==cz
    assert len(m['model_dims'])==7 and set(m['model_dims'].values())=={cz} and m['template_blocks']==2
    assert (m['cycles'],m['steps'],m['batch'],m['dtype'])==(10,200,1,'fp32')
    assert m['math_sdpa'] and not any(m[q] for q in ['msa','rna_msa','template','tf32'])
    assert m['skip_amp']['confidence_head'] and m['skip_amp']['sample_diffusion']
    assert m['verified_before']==inv['verified_after']==4174
    if v=='v1':
        assert not any(m['scale_up'].values()) and (m['c_m'],m['diffusion_batch_size'])==(64,48)
    assert inv['external_data']=={p:sha(T/p) for p in allowed}
    return m,inv
def cross():
    a=arm('v2','7Q48',Z,'K2');b=E/'v2run1/K2_NoForceV2'
    ha,inv=validate_host(b.parent,'v2')
    files(E/'sentinel');assert inv['src_sha']==sha(E/'sentinel/SHA256SUMS')
    for t in ('RNA_tape.npz','K2_tape.npz','K2_input.json'):
        assert sha(a.parent/t)==sha(b.parent/t)
    assert inv['source_tape']==sha(a.parent/'K2_tape.npz')
    ma,mb=[load(i/'meta.json') for i in [a,b]]
    assert ma['src_sha']==sha(A/'src/SHA256SUMS') and mb['src_sha']==inv['src_sha']
    for k in ['features_s','trunk_s','elapsed_s','src_sha']:ma.pop(k);mb.pop(k)
    assert ma==mb
    h=files(a);g=files(b)
    assert h.keys()==g.keys()
    results=[]
    for f in sorted(h):
        if f=='meta.json':continue
        assert h[f]==g[f]
        res=dict(file=f,sha256=h[f],identical=True)
        if f.endswith('npz'):
            eqnp(a/f,b/f,True)
            with np.load(a/f) as u,np.load(b/f) as w:
                res.update(shape=u['xyz'].shape,max_diff=float(abs(u['xyz']-w['xyz']).max()))
        results.append(res)
    assert len(results)==8
    return results
def gates(v):
    run=EXP[v]/RUN[v]
    m,inv=validate_host(run,v)
    files(EXP[v]/'src')
    assert inv['src_sha']==sha(EXP[v]/'src/SHA256SUMS')
    assert len(inv['inventory'])==len(list(grid(v)))
    tests=[]
    for shared in (False,True):
        p=run/('gate_shared' if shared else 'gate_native')
        files(p);g=load(p/'gate.json')
        assert all(g[k]==m[k] for k in m) and g['verified_after']==4174
        assert (g['name'],g['seed'],g['entity'],g['msa_rows'])==('7Q48',Z,'K2',1)
        assert not any(g['template_active'].values())
        assert g['paired_noise']==shared and g['randn_replay_calls']==401*shared
        t=p/'K2_tape.npz'; assert g['tape_sha']==sha(t) and g['atoms']==mask_check(t)
        levels=temps(t);native=np.load(p/'native.npy')
        assert native.dtype==np.float32 and native.shape==(1,g['atoms'],3) and np.isfinite(native).all()
        if shared:
            eqnp(t,tape(v,'7Q48',Z,'K2'),True)
            f=arm(v,'7Q48',Z,'K2')
            with np.load(f/'raw.npz') as a,np.load(f/'raw_ions.npz') as b:
                assert native.tobytes()==np.concatenate([a['xyz'],b['xyz']],axis=1).tobytes()
        else:assert sha(t)!=sha(tape(v,'7Q48',Z,'K2'))
        if v=='v1':eqnp(t,A/RUN['v2']/p.name/t.name,True)
        for mode in ('full','window'):
            l=g[mode]
            indices=[i for i,t0 in enumerate(levels) if mode=='full' or 1.2<=t0<=140]
            assert len(indices)==l['vjps']==(200 if mode=='full' else 66)
            assert indices==[r['i'] for r in l['steps']]
            assert l['max_diff']==0 and l['updates']==l['exact_steps']==200 and l['tail_slots']==40
            assert l['max_force_grad_dx']==[0.,0.,0.]
            assert all(r['actual_rms']==r['vjp_rms']==0 and r['t']==levels[r['i']] and not r['pass2'] for r in l['steps'])
            assert sha(p/(mode+'.npy'))==sha(p/'native.npy')
            tests.append(dict(version=v,scheme=p.name,mode=mode,vjps=l['vjps'],exact_steps=200,max_diff=0.,
                          sha=sha(p/'native.npy'),tape=sha(t),params=m['params'],cz=m['c_z'],checkpoints=4174))
    return tests
def tail(d):
    a=load(d/'tail.json');assert [z['i'] for z in a]==list(range(160,200))
    for z in a:
        assert z['microsteps']==len(z['backtracks'])==4 and z['max_atom_move']<=.1001
        assert sum(z['backtracks'])==z['rollbacks'] and z['rejected']==z['backtracks'].count(5)
    return dict(rollbacks=sum(z['rollbacks'] for z in a),rejected=sum(z['rejected'] for z in a),
                tail_bad=sum(z['bad_end']>0 for z in a),last_bad=a[-1]['bad_end'])
def one(job):
    v,k,s,u=job;p=arm(*job)
    files(p);m=load(p/'meta.json')
    assert m['name']==k and m['seed']==s and m['entity']==u
    assert m['arm']==('RepairOnlyV2' if v=='v05' and k in IDS and s==Y and u=='RNA' else 'NoForceV2')
    assert not m['oracle'] and m['eff_amp']==m['budget']==m['vjps']==0 and not m.get('rings')
    assert m['tail_slots']==40 and m['max_force_grad_dx']==[0.,0.,0.] and not load(p/'step_stats.json')
    if v=='v05' and s==Y and k in IDS:
        assert m['src_sha']==sha(A11/'src/SHA256SUMS')
        assert m['w1_exact'] if k in score9.G5 else 'w1_exact' not in m
        if u=='RNA':assert m['native_exact'] and sha(p/'raw.npz')==sha(tape(v,k,s,u).parent/'native.npz')
    else:assert m['updates']==200
    rec=[dict(rnaSequence=dict(sequence=seq(k),count=1))]
    if u!='RNA':rec.append(dict(ion=dict(ion=u[:-1],count=2)))
    inp=p.parent/('input.json' if v=='v05' and k in IDS and s==Y and u=='RNA' else u+'_input.json')
    assert load(inp)==[dict(name=k,sequences=rec)],(inp,load(inp))
    t=tape(*job);r=tape(v,k,s,'RNA')
    assert sha(r)==m['rna_tape_sha'] and sha(t)==m['tape_sha']
    if u=='RNA':n=mask_check(t)
    else:
        n=mask_check(t,r,2)
        if u=='LI2':eqnp(t,tape(v,k,s,'K2'),True)
    assert n==m['atoms']
    if v in EXP:
        eqnp(t,tape('v05',k,s,u),True)
        assert m['model']==MODEL[v][0] and m['c_z']==MODEL[v][1] and m['weights']==MODEL[v][3]
        assert m['seq_sha']==hashlib.sha256(seq(k).encode()).hexdigest() and m['src_sha']==sha(EXP[v]/'src/SHA256SUMS')
        assert m['msa_rows']==1 and not any(m['template_active'].values())
    return dict(version=v,id=k,seed=s,entity=u,group='negative' if k in NEG else 'G4',atoms=n,path=str(p.relative_to(T)),
                manifest=sha(p/'SHA256SUMS'),src=m['src_sha'],input_sha=sha(inp),tape=sha(t),rna=sha(r),**tail(p))
def run(v):
    check_process()
    jobs=list(grid(v))
    if v=='v05':
        from common12 import gate
        gate(A11/'run1')
    with ProcessPoolExecutor(max_workers=3) as pool:data=list(pool.map(one,jobs))
    if v in EXP:
        inv=load(EXP[v]/RUN[v]/'verified.json')['inventory']
        actual={(r['name'],r['seed'],r['entity']):(r['sha'],r['tape_sha'],r['path']) for r in inv}
        expect={(r['id'],r['seed'],r['entity']):(r['manifest'],r['tape'],str((T/r['path']).relative_to(EXP[v]))) for r in data}
        assert actual==expect and len(inv)==len(actual)
        out(v+'_gates',gates(v))
        if v=='v2':out('sentinel',cross())
    out(v+'_execution',data)
    print('PASS',v,len(data),'tapes',len({r['rna'] for r in data}),'unique RNA tapes')
if __name__=='__main__':run(sys.argv[1])
