"""Offline weights, trace, paired replay and provenance checks."""
from common39 import *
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
def gates(v):
    run=A/"v1run1"
    m,inv=validate_host(run,v)
    files(A/'src')
    assert inv['src_sha']==sha(A/'src/SHA256SUMS')
    assert len(inv['inventory'])==98
    tests=[]
    for shared in (False,True):
        p=run/('gate_shared' if shared else 'gate_native')
        files(p);g=load(p/'gate.json')
        assert all(g[k]==m[k] for k in m) and g['verified_after']==4174
        assert (g['name'],g['seed'],g['entity'],g['msa_rows'])==('7Q48',SEEDS[0],'K2',1)
        assert not any(g['template_active'].values())
        assert g['paired_noise']==shared and g['randn_replay_calls']==401*shared
        t=p/'K2_tape.npz'; assert g['tape_sha']==sha(t) and g['atoms']==mask_check(t)
        levels=temps(t);native=np.load(p/'native.npy')
        assert native.dtype==np.float32 and native.shape==(1,g['atoms'],3) and np.isfinite(native).all()
        if shared:
            eqnp(t,tape(v,'7Q48',SEEDS[0],'K2'),True)
            f=arm(v,'7Q48',SEEDS[0],'K2')
            with np.load(f/'raw.npz') as a,np.load(f/'raw_ions.npz') as b:
                assert native.tobytes()==np.concatenate([a['xyz'],b['xyz']],axis=1).tobytes()
        else:assert sha(t)!=sha(tape(v,'7Q48',SEEDS[0],'K2'))
        for mode in ('full','window'):
            l=g[mode]
            assert l["input_sha256"]==g["native_input_sha256"] and len(set(l["input_sha256"]))==200 and all(len(x)==64 for x in l["input_sha256"])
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
def cross():
    for k,s,e in CROSS:
        p=arm(V,k,s,e);q=arm('sentinel',k,s,e)
        a=files(p);b=files(q);assert a.keys()==b.keys()
        ma,mb=[load(x/'meta.json') for x in (p,q)]
        for x in ('features_s','trunk_s','elapsed_s','src_sha'):ma.pop(x);mb.pop(x)
        assert ma==mb
        for f in ('RNA_tape.npz','K2_tape.npz','K2_input.json'):assert sha(p.parent/f)==sha(q.parent/f)
        for f in sorted(a):
            if f=='meta.json':continue
            assert a[f]==b[f]
            d=dict(id=k,seed=s,file=f,sha256=a[f],equal=True)
            if f.endswith('.npz'):
                eqnp(p/f,q/f,True)
                with np.load(p/f) as x,np.load(q/f) as y:
                    d.update(shape=x['xyz'].shape,max_diff=float(abs(x['xyz']-y['xyz']).max()))
            yield d
def one(job):
    v,k,s,u=job;p=arm(*job);files(p)
    owner=E if v!=V or s==SEEDS[2] else A
    m=load(p/'meta.json');body=seq(k)
    assert (m['name'],m['seed'],m['entity'])==(k,s,u)
    assert m['src_sha']==sha(owner/'src/SHA256SUMS') and m['seq_sha']==hashlib.sha256(body.encode()).hexdigest()
    assert m['model']==MODEL[V][0] and m['weights']==MODEL[V][3] and m['c_z']==128
    assert m['msa_rows']==1 and not any(m['template_active'].values())
    assert m['tail_slots']==40 and m['updates']==200
    labels=v in ORA
    assert m['oracle']==labels and m['vjps']==(66 if labels else 0)
    assert m['eff_amp']==m['budget']==(.12 if labels else 0.)
    if labels:
        assert m['arm']=='CoordTwoStage' and m['slot']==v and m['rings']==decoys(k)[v]
        assert m['methods_sha']==sha(E/'oracle.sha256') and min(m['max_force_grad_dx'])>0
    else:
        assert m['arm']=='NoForceV2' and not m.get('rings') and m['max_force_grad_dx']==[0.,0.,0.]
        assert not load(p/'step_stats.json') and not (p/'force.npy').exists()
    inp=p.parent/(u+'_input.json')
    rec=[dict(rnaSequence=dict(sequence=body,count=1))]
    if u!='RNA':rec.append(dict(ion=dict(ion=u[:-1],count=2)))
    assert load(inp)==[dict(name=k,sequences=rec)]
    r=tape(v,k,s,'RNA');q=tape(*job)
    h=sha(q);hr=sha(r)
    assert h==m['tape_sha'] and hr==m['rna_tape_sha']
    n=mask_check(q) if u=='RNA' else mask_check(q,r,2)
    assert n==m['atoms']
    if v in ORA or v=='sentinel':
        for f in ('K2_tape.npz','RNA_tape.npz','K2_input.json'):
            assert sha(p.parent/f)==sha(src(k,s)/f)
    if k in NEG:assert h==sha(E18/'negative'/k/str(s)/q.name)
    if u=='LI2':eqnp(q,tape(V,k,s,'K2'),True)
    return dict(version=v,id=k,seed=s,entity=u,group='negative' if k in NEG else 'G4',atoms=n,path=str(p.relative_to(T)),
                manifest=sha(p/'SHA256SUMS'),src=m['src_sha'],input_sha=sha(inp),tape=h,rna=hr,**tail(p))
def run(scope):
    check_process()
    checked(D,'oracle_pre.sha256')
    if scope=='sentinel':
        data=list(cross());assert len(data)==16
        out('sentinels',data);print('CROSS 16 FILES IDENTICAL');return
    if scope=='a':
        out('gates',gates('v1'))
        jobs=grid('a')+grid('negative');folder=A;job=folder/'v1run1'
    elif scope=='b':
        jobs=grid('b')+grid('sentinel');folder=E;job=folder/'v1run1'
    else:
        assert scope=='oracle';jobs=grid('oracle');folder=E;job=folder/'oracleRun1'
    if scope!='oracle':host,inv=validate_host(job,'v1')
    else:
        files(job)
        host=load(job/'host.json');inv=load(job/'verified.json')
        cmp=load(E/'v1run1/host.json')
        assert all(host[key]==cmp[key] for key in host if key not in ('init_s','load_to_cuda_s'))
        assert inv['verified_after']==4174 and inv['methods_sha']==sha(E/'oracle.sha256')
        ok=allowed|{str((src(k,s)/f).relative_to(T)) for k,s,f in product(TWO,SEEDS,('K2_tape.npz','RNA_tape.npz','K2_input.json'))}
        assert inv['external_data']=={p:sha(T/p) for p in ok}
    files(folder/'src');assert inv['src_sha']==sha(folder/'src/SHA256SUMS')
    with ProcessPoolExecutor(max_workers=3) as pool:data=list(pool.map(one,jobs))
    records={r['path']:(r['sha'],r['tape_sha']) for r in inv['inventory']}
    expect={str((T/r['path']).relative_to(folder)):(r['manifest'],r['tape']) for r in data}
    assert records==expect and len(inv['inventory'])==len(expect)==len(jobs)
    out(scope+'_execution',data)
    print('PASS',scope,len(data),'tapes')
if __name__=='__main__':run(sys.argv[1])
