"""Trace, time-window, tape, frozen-state and nonzero cross-card checks."""
from common32 import *
def gate(d,final=True):
    gate=d/'gate'
    checked(gate)
    m=load(gate/'gate.json')
    assert m['status']=='PASS' and m['model']=='protenix_base_default_v0.5.0'
    assert m['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
    assert m['cycles']==10 and m['steps']==200 and m['verified_before']==m['verified_after']==4092
    assert sha(gate/'tape.npz')==sha(tape('7Q48','RNA'))
    for label,n in [('all',200),('stride',66)]:
        q=m[label]
        assert q['vjps']==n and q['exact_steps']==200 and q['max_diff']==0 and q['tail_slots']==40
        assert q['max_force_grad_dx']==[0,0,0] and all(r['actual_rms']==0. for r in q['steps'])
        eqnp(gate/('zero_'+label+'.npz'),gate/'native.npz',True)
    if final:
        checked(d);assert load(d/'verified.json')['verified_after']==4092
    return {k:m[k] for k in ('status','model','sha256','cycles','steps','verified_before','verified_after','tape_sha')}
def cross():
    ans={}
    for k in ('8K7W_A','8U5R_A'):
        a=path(k,'A1');b=path(k,'X1');checked(a);checked(b)
        dif={}
        for name in ('force.npy','raw.npz','polished.npz','raw_ions.npz','polished_ions.npz'):
            def get(p):
                if name.endswith('.npy'):return np.load(p/name,allow_pickle=False)
                with np.load(p/name,allow_pickle=False) as v:return v['xyz']
            x=get(a);y=get(b);dx=float(np.max(np.abs(x-y)))
            assert dx==0 and x.shape==y.shape and x.tobytes()==y.tobytes() and sha(a/name)==sha(b/name)
            dif[name]=dict(max_abs_diff=dx,sha256=sha(a/name),shape=x.shape)
        for name in ('tail.json','step_stats.json','raw_conf.json','polished_conf.json'):
            assert sha(a/name)==sha(b/name);dif[name]=sha(a/name)
        def trace(p):
            f=load(p/'forces.json')
            assert len(f)==66
            for step in f:assert step.pop('force_s')>=0
            return f
        assert trace(a)==trace(b)
        ans[k]=dif
    return ans
@lru_cache(None)
def tape_info(k,source):
    r=tape(k,'RNA',source);t=tape(k,'K2',source)
    assert mask_check(t,r,2)==mask_check(r)+2
    if source==E:
        for p in [r,t]:eqnp(p,root(k)/p.name,True)
    return dict(RNA=sha(r),K2=sha(t))
def read_job(k,tag):
    d=path(k,tag)
    inv=checked(d)
    m=load(d/'meta.json')
    is_a=tag[0]=='A'
    entity=life(k,tag);q=qcmd(k,tag)
    seq=IDX[k]['seq'];budget=.12 if q else 0.
    assert (m['name'],m['seed'],m['entity'],m['rings'],m['slot'],m['oracle'])==(k,Z,entity,q,int(tag[1:]) if is_a else tag,False)
    assert m['seq_sha']==hashlib.sha256(seq.encode()).hexdigest()
    assert m['arm']==('CoordTwoStage' if q else 'NoForceV2') and m['eff_amp']==m['budget']==budget
    assert m['src_sha']==sha(A/'src/SHA256SUMS')
    if is_a:assert m['pool_sha']==sha(A/'candidates_P6plus2.json')
    else:assert m['methods_sha']==sha(E/'locked.sha256')
    h=tape_info(k,A if is_a else E)
    assert m['rna_tape_sha']==h['RNA'] and m['tape_sha']==h[entity]
    records=[dict(rnaSequence=dict(sequence=seq,count=1))]
    if entity=='K2':records.append(dict(ion=dict(ion='K',count=2)))
    assert load(d.parent/(entity+'_input.json'))==[dict(name=k,sequences=records)]
    assert m['updates']==200 and m['vjps']==(66 if q else 0) and m['tail_slots']==40
    assert (('forces.json' in inv) and ('force.npy' in inv))==bool(q)
    return d,m
def tail(d):
    a=load(d/'tail.json');assert [z['i'] for z in a]==list(range(160,200))
    for z in a:
        assert z['microsteps']==len(z['backtracks'])==4 and z['max_atom_move']<=.1001
        assert sum(z['backtracks'])==z['rollbacks'] and z['rejected']==z['backtracks'].count(5)
    return dict(rollbacks=sum(z['rollbacks'] for z in a),rejected=sum(z['rejected'] for z in a),
                tail_bad=sum(z['bad_end']>0 for z in a),last_bad=a[-1]['bad_end'])
def trace_summary(k,tag):
    d,m=read_job(k,tag)
    steps=load(d/'step_stats.json');q=m['rings'];n=len(q)
    assert len(steps)==m['vjps']
    rec=dict(**qmap(k,tag),tape=m['tape_sha'],manifest=sha(d/'SHA256SUMS'),n=n,steps=len(steps),**tail(d))
    if not q:return rec
    forces=load(d/'forces.json')
    a=np.load(d/'force.npy',allow_pickle=False)
    assert a.shape==(66,1,m['atoms'],3) and a.dtype==np.float32 and np.isfinite(a).all()
    assert len(forces)==66 and min(m['max_force_grad_dx'])>0
    times=temps(tape(k,m['entity']))
    assert [i for i,t in enumerate(times) if 1.2<=t<=140]==list(range(94,160))
    nf=nl=nc=nt=0
    for i,(u,f) in enumerate(zip(steps,forces),94):
        t=float(times[i]);late=t<12
        assert u['i']==i and u['t']==t==f['t'] and not u['pass2'] and same(u['env'],env(t),1e-12)
        req=t*.12*env(t);desired=req*min(u['vjp_rms']/.01,1)
        assert u['eff_amp']==.12 and same(req,u['requested_rms'],1e-12)
        assert 0<=u['actual_rms']<=desired+max(1.,desired)*1.e-5
        nf+=u['vjp_rms']<.01;nl+=late;nc+=u['actual_rms']<desired-max(1.,desired)*1.e-5
        w=dict(coord=1.,hog=1.,plan=.2 if late else 0.,pore_minr=.15 if late else 0.)
        assert f['weights']==w and f['edges']==4*n and set(f['terms'])=={p for p in w if w[p]}
        costs=f['assignment_costs'];ii=costs.index(min(costs))
        assert f['assignment_ties']==costs.count(min(costs)) and len(costs)==2 and np.isfinite(costs).all()
        assert tuple(f['ion_assignment'])==list(permutations(range(2),n-1))[ii]
        o=np.array(f['ion_o6_distances']);assert o.shape==(n-1,8)
        e=float(.5*np.square(o-o.clip(2.5,3.2)).mean())
        assert same(e,costs[ii]) and same(e,f['terms']['coord']['info']['loss'])
        nt+=f['assignment_ties']>1
    nz=int(np.any(a!=0,axis=(1,2,3)).sum())
    assert nl==23
    rec.update(late=nl,floor=nf,capped=nc,ties=nt,nz_force=nz,nz_step=sum(s['actual_rms']>0 for s in steps))
    return rec
def finish():
    method_locks()
    job=E/'gpu1'
    checks=[gate(A/'static1'),gate(job)]
    assert checks[0]==checks[1]
    for f in ['native.npz','zero_all.npz','zero_stride.npz','tape.npz']:
        eqnp(A/'static1/gate'/f,job/'gate'/f,True)
    inventory=load(job/'verified.json')
    assert inventory['methods_sha']==sha(E/'locked.sha256')
    assert all(r[3]==4092 for r in inventory['groups'])
    assert sorted((k,t) for k,e,slots,num in inventory['groups'] for t in slots)==sorted(ctrl())
    assert inventory['inventory']=={str(path(k,t).relative_to(E)):sha(path(k,t)/'SHA256SUMS') for k,t in ctrl()}
    external={B3/'runlist_Post21.tsv',B6/'ccd.json',A11/'src/ccd_targets.json'}|{tape(k,e) for k in IDS for e in ('RNA','K2')}
    assert inventory['external_data']=={str(p.relative_to(T)):sha(p) for p in external}
    records=[trace_summary(k,tag) for k,tag in mainjobs()+ctrl()]
    out('trace',records);save('cross',cross())
    save('execution',dict(gates=checks,groups=inventory['groups'],inputs=inventory['external_data'],traces=len(records)))
if __name__=='__main__':finish()
