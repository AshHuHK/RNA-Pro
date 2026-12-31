"""CPU validation independent of the code under audit. No guide module is imported."""
from common12 import *
def check_source(job):
    k,s,e,a,b=job;f=folder(*job)
    z=checked(f);m=load(f/'meta.json')
    base,ns=ref(k,s)
    oracle=a not in (REPAIR,ZERO,AT)
    assert (m['name'],m['seed'],m['entity'],m['arm'],m['eff_amp'])==job
    assert m['batch']==base.parent.parent.name and m['sha_native']==ns['native.npz'] and m['src_sha']==PIN
    assert m['oracle']==oracle and m['rna_tape_sha']==ns['tape.npz']
    seq=IDX[k]['seq']
    desc=[dict(rnaSequence=dict(sequence=seq,count=1))]
    if e=='RNA':
        tp=base/'tape.npz';ip=f.parent/'input.json'
    else:
        desc.append(dict(ion=dict(ion=e[:-1],count=2)))
        tp=f.parent/(e+'_tape.npz');ip=f.parent/(e+'_input.json')
        mask_check(tp,base/'tape.npz',2)
        if e=='LI2':eqnp(tp,f.parent/'K2_tape.npz',True)
        if a in (CJ1,CJ2):eqnp(tp,A11/'results'/k/str(s)/'K2_tape.npz',True)
    assert load(ip)==[dict(name=k,sequences=desc)] and sha(tp)==m['tape_sha']
    if oracle:
        key='Jswap' if a in (J2,CJ2) else 'Jrev' if a in (J1,CJ1) else 'Q'
        rings=GRAPH[k][key];stems=GRAPH[k]['stems']
        if a==C:rings=[sorted(v) for v in rings];stems=[]
        assert m['rings']==rings and m['stems']==stems and m['hint_sha']==sha(HINT)
    else:assert not {'rings','stems','hint_sha'}&m.keys()
    if not b:
        assert m['max_force_grad_dx']==[0.,0.,0.] and 'forces.json' not in z
        if e=='RNA':eqnp(f/'raw.npz',base/'native.npz',True)
        older=IM/k/str(s)/e
        if older.exists():
            eqnp(tp,older/'tape.npz',True)
            eqnp(f/'raw.npz',older/'raw.npz',True)
            if e!='RNA':eqnp(f/'raw_ions.npz',older/'raw_ions.npz')
    else:assert min(m['max_force_grad_dx'])>0
    return m,dict(input_sha=sha(ip),source_manifest=sha(f/'SHA256SUMS'),src_sha=PIN,oracle=oracle)
def check_steps(job,m):
    k,s,e,a,b=job;f=folder(*job)
    times=temps(p0(k,s)/'tape.npz')
    on=[(i,float(t)) for i,t in enumerate(times) if 1.2<=t<=140.]
    tail=load(f/'tail.json')
    steps=load(f/'step_stats.json')
    assert m['vjps']==len(steps)==(len(on) if b else 0)
    assert m['tail_slots']==len(tail)==40 and [r['i'] for r in tail]==[i for i,t in enumerate(times) if t<1.2]
    assert [i for i,t in on]==list(range(94,160))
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
    assert len(forces)==len(steps)==66
    if a==AT:
        with np.load(p0(k,s)/'native.npz') as raw:
            seq=IDX[k]['seq'];pair=frozen.cww(frozen.atoms(raw,0,seq),seq,range(len(seq)))
        row.update(trap_pairs=pair)
    totals=[]
    for v,r,(i,t) in zip(steps,forces,on):
        assert v['i']==i and v['t']==r['t']==t and v['eff_amp']==b and same(v['env'],env(t),1e-12)
        req=t*b*env(t)
        pred=req*min(v['vjp_rms']/.01,1.)
        assert same(v['requested_rms'],req,1e-12) and 0<=v['actual_rms']<=pred+max(1.,pred)*1e-5
        active={k:v for k,v in r['weights'].items() if v}
        if a==AT:
            expected={'anti':1.}
            assert r['pairs']==pair and 'edges' not in r
        else:
            expected={}
            if a in (C,H,CJ1,CJ2):
                expected.update(coord=1.)
                costs=r['assignment_costs']
                idx=costs.index(min(costs))
                q=len(m['rings'])-1
                assert tuple(r['ion_assignment'])==list(permutations(range(2),q))[idx]
                d=np.array(r['ion_o6_distances'])
                assert d.shape==(q,8)
                energy=float(.5*np.square(d-np.clip(d,2.5,3.2)).mean())
                assert same(energy,costs[idx]) and same(energy,r['terms']['coord']['info']['loss'])
            if a!=C:
                assert r['edges']==4*len(m['rings'])
                expected['pair' if a==BASIC else 'hog']=1.
                if e=='RNA' and m['stems']:
                    assert r['stems']==len(m['stems']) and not r['dropped_stems']
                    expected['cww']=.5
                if a==TWO and t<=12.:expected.update(plan=.20,pore_minr=.15)
        assert active==expected and set(r['terms'])==set(expected),(job,active,expected)
        totals.append((pred,v['actual_rms'],req,t))
    row.update(planes=sum(r.get('planes',0) for r in forces),masked_planes=sum(r.get('plane_masked',0) for r in forces),
               zero_radius=sum(r.get('o6_zero_radius',0) for r in forces),n_floor=sum(v['vjp_rms']<.01 for v in steps),
               n_capped=sum(actual<pred-max(1.,pred)*1e-5 for pred,actual,req,t in totals),
               n_under=sum(actual<.99*req for pred,actual,req,t in totals),n_nonzero=sum(v['actual_rms']>0 for v in steps),
               n_phys_only=sum(r['safe_norm'][0]==0. and r['phys_norm'][0]>0. for r in forces),
               relative_step=mean(v['actual_rms']/v['requested_rms'] for v in steps),
               assignment_ties=sum(r.get('assignment_ties',0)>1 for r in forces),
               mid_amp=mean(actual/t for pred,actual,req,t in totals if 6.<=t<=60.))
    return row
def score(job):
    k,s,e,a,b=job
    m,extra=check_source(job);extra.update(check_steps(job,m))
    phase='RNA' if e=='RNA' else 'entity' if a==ZERO else 'oracle_ion'
    rows=[]
    for st in STAGES:
        z=score9.measure(k,s,e if e!='RNA' else a,b,st,folder(*job),m,phase)
        z.update(extra,entity=e,arm=a,eff_amp=b,target_group='pilot' if k in PILOT else 'diagnostic' if k in G6 else 'panel')
        if a==AT:z['surviving_trap']=sorted(set(map(tuple,z['cww_pred']))&set(map(tuple,z['trap_pairs'])))
        if st=='polished':assert z['last_bad']==z['outliers']+z['c1_wrong']+z['break_gt2']+z['short_lt13']
        rows.append(z)
    return rows
if __name__=='__main__':
    locks()
    for j in jobs():
        if not (folder(*j)/'SHA256SUMS').exists():continue
        m,_=check_source(j)
        print(j,check_steps(j,m).get('n_floor',0))
