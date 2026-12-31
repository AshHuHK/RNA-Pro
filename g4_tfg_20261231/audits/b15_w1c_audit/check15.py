"""Read-only validation of source, tape, energy schedule, tail and final geometry."""
from common15 import *
@lru_cache(None)
def tapecheck(p,base,other,restart):
    n=mask_check(p,base,2)
    eqnp(p,other,True)
    if not restart:return
    with np.load(p) as z,np.load(p.parent/'tape_restart.npz') as v:
        assert set(v.files)==set(z.files)|{'eps_restart'}
        for k in z.files:
            a,b=z[k],v[k]
            assert a.shape==b.shape and a.dtype==b.dtype and np.isfinite(b).all()
            assert (a.tobytes()==b.tobytes())==(k in ('schedule','sample_id'))
        t=v['eps_restart']
        assert t.shape==(1,n,3) and t.dtype==np.float32 and np.isfinite(t).all()
        assert not np.array_equal(t,v['eps0']) and not np.array_equal(t,z['eps0'])
        assert all(not np.array_equal(z[k][126:143],v[k][126:143]) for k in ('eps','rotation','translation'))
def check_source(job):
    queue,k,s,e,a=job;f=folder(job);b=gain(a)
    z=checked(f);m=load(f/'meta.json')
    base,ns=ref(k,s);official=A14/'results'/k/str(s)
    oracle=bool(b);restart=a.endswith('_Restart')
    assert (m['name'],m['seed'],m['entity'],m['arm'],m['eff_amp'],m['budget'])==(k,s,e,a,b,b)
    assert m['batch']==base.parent.parent.name and m['sha_native']==ns['native.npz']
    assert m['src_sha']==(prev.PIN if queue=='baseline' else PIN)
    assert m['oracle']==oracle and m['rna_tape_sha']==ns['tape.npz']
    seq=IDX[k]['seq'];desc=[dict(rnaSequence=dict(sequence=seq,count=1))]
    if e=='RNA':
        tp=base/'tape.npz';ip=f.parent/'input.json'
    else:
        desc.append(dict(ion=dict(ion=e[:-1],count=2)))
        tp=f.parent/(e+'_tape.npz');ip=f.parent/(e+'_input.json')
        tapecheck(tp,base/'tape.npz',official/'K2_tape.npz',restart)
        if e=='LI2':eqnp(tp,f.parent/'K2_tape.npz',True)
        if s in OLD:eqnp(tp,A11/'results'/k/str(s)/'K2_tape.npz',True)
    assert load(ip)==[dict(name=k,sequences=desc)] and sha(tp)==m['tape_sha']
    if restart:
        p=f.parent/'tape_restart.npz';eqnp(p,official/p.name,True)
        assert sha(p)==m['restart_sha']
    else:assert not m.get('restart_sha')
    if oracle:
        key=a.split('_')[0] if a.startswith('J') else 'Q'
        rings=GRAPH[k][key]
        mode=a.removeprefix('Jrev_').removeprefix('Jswap_').removesuffix('_Restart')
        if mode==C:rings=[sorted(v) for v in rings]
        stems=[] if mode in (C,H,S) else GRAPH[k]['stems']
        assert m['rings']==rings and m['stems']==stems and m['hint_sha']==sha(HINT)
        assert min(m['max_force_grad_dx'])>0
    else:
        assert not {'rings','stems','hint_sha'}&m.keys() and m['max_force_grad_dx']==[0.,0.,0.] and 'forces.json' not in z
        if e=='RNA':eqnp(f/'raw.npz',base/'native.npz',True)
    return m,dict(input_sha=sha(ip),source_manifest=sha(f/'SHA256SUMS'),src_sha=m['src_sha'],oracle=oracle,
                  restart_sha=m.get('restart_sha',''),restart=restart,updates=m.get('updates',200))
def check_steps(job,m):
    queue,k,s,e,a=job;f=folder(job);b=gain(a)
    mode=a.removeprefix('Jrev_').removeprefix('Jswap_').removesuffix('_Restart')
    times=temps(p0(k,s)/'tape.npz')
    restart=a.endswith('_Restart')
    lo=int(np.flatnonzero(times<8)[0]);hi=int(np.argmin(abs(times-24)))
    assert (hi,lo)==(126,142)
    order=[(i,False) for i in range(len(times))]
    if restart:order[lo+1:lo+1]=[(i,True) for i in range(hi,lo+1)]
    assert len(order)==m.get('updates',200)==(217 if restart else 200)
    on=[(i,second,float(times[i])) for i,second in order if 1.2<=times[i]<=140.]
    tail=load(f/'tail.json');steps=load(f/'step_stats.json')
    assert m['vjps']==len(steps)==(len(on) if b else 0)
    assert m['tail_slots']==len(tail)==40 and [r['i'] for r in tail]==[i for i,t in enumerate(times) if t<1.2]
    assert [i for i,second,t in on if not second]==list(range(94,160))
    assert len(on)==(83 if restart else 66)
    for r in tail:
        assert r['microsteps']==len(r['backtracks'])==4 and r['max_atom_move']<=.1001
        assert all(0<=n<=5 for n in r['backtracks']) and r['rejected']==r['backtracks'].count(5)
        assert sum(r['backtracks'])==r['rollbacks']
    row=dict(tail_slots=40,n_rejected=sum(r['rejected'] for r in tail),backtracks=sum(r['rollbacks'] for r in tail),
             n_bad_tails=sum(r['bad_end']>0 for r in tail),peak_tail_move=max(r['max_atom_move'] for r in tail),
             last_bad=tail[-1]['bad_end'],vjps=len(steps),max_f=m['max_force_grad_dx'][0],
             max_grad=m['max_force_grad_dx'][1],max_dx=m['max_force_grad_dx'][2])
    if not b:return row
    forces=load(f/'forces.json')
    assert len(forces)==len(steps)
    totals=[];late=0
    for v,r,(i,second,t) in zip(steps,forces,on):
        assert v['i']==i and v['pass2']==second and v['t']==r['t']==t and v['eff_amp']==b and same(v['env'],env(t),1e-12)
        req=t*b*env(t);pred=req*min(v['vjp_rms']/.01,1.)
        assert same(v['requested_rms'],req,1e-12) and 0<=v['actual_rms']<=pred+max(1.,pred)*1e-5
        active={k:v for k,v in r['weights'].items() if v}
        expected={}
        if mode in (C,H,S):
            expected.update(coord=1.)
            costs=r['assignment_costs'];idx=costs.index(min(costs))
            q=len(m['rings'])-1
            assert tuple(r['ion_assignment'])==list(permutations(range(2),q))[idx]
            d=np.array(r['ion_o6_distances']);assert d.shape==(q,8)
            energy=float(.5*np.square(d-np.clip(d,2.5,3.2)).mean())
            assert same(energy,costs[idx]) and same(energy,r['terms']['coord']['info']['loss'])
        if mode!=C:
            assert r['edges']==4*len(m['rings'])
            expected['hog']=1.
            if m['stems']:
                assert r['stems']==len(m['stems']) and not r['dropped_stems']
                expected['cww']=.5
            if mode in (S,TWO) and t<12.:
                expected.update(plan=.20,pore_minr=.15);late+=1
        assert active==expected and set(r['terms'])==set(expected),(job,active,expected)
        totals.append((pred,v['actual_rms'],req,t))
    assert late==((29 if restart else 23) if mode in (S,TWO) else 0)
    row.update(late=late,planes=sum(r.get('planes',0) for r in forces),masked_planes=sum(r.get('plane_masked',0) for r in forces),
               zero_radius=sum(r.get('o6_zero_radius',0) for r in forces),n_floor=sum(v['vjp_rms']<.01 for v in steps),
               n_capped=sum(actual<pred-max(1.,pred)*1e-5 for pred,actual,req,t in totals),
               n_under=sum(actual<.99*req for pred,actual,req,t in totals),n_nonzero=sum(v['actual_rms']>0 for v in steps),
               n_phys_only=sum(r['safe_norm'][0]==0. and r['phys_norm'][0]>0. for r in forces),
               relative_step=mean(v['actual_rms']/v['requested_rms'] for v in steps),
               assignment_ties=sum(r.get('assignment_ties',0)>1 for r in forces),
               mid_amp=mean(actual/t for pred,actual,req,t in totals if 6.<=t<=60.))
    return row
def score(job):
    q,k,s,e,a=job;b=gain(a)
    m,extra=check_source(job);extra.update(check_steps(job,m))
    phase='RNA' if e=='RNA' else 'entity' if not b else 'oracle_ion'
    rows=[]
    for st in STAGES:
        z=score9.measure(k,s,e if e!='RNA' else a,b,st,folder(job),m,phase)
        z.update(extra,entity=e,arm=a,eff_amp=b,queue=q,target_group='new5' if s in NEW else 'old3' if k==PRIMARY else 'other4')
        z.update(ext_safe_valid_full=z['ext_valid'] if z['safe7_full'] else 0,ext_safe_path_full=z['ext_path'] and z['safe7_full'])
        if st=='polished':assert z['last_bad']==z['outliers']+z['c1_wrong']+z['break_gt2']+z['short_lt13']
        rows.append(z)
    return rows
if __name__=='__main__':
    for j in JOBS:
        if not (folder(j)/'SHA256SUMS').exists():continue
        if j[0]=='baseline' and not (A14/'results'/j[1]/str(j[2])/'K2_tape.npz').exists():continue
        m,_=check_source(j)
        print(j,check_steps(j,m).get('late',0))
