"""Oracle work is isolated from the no-force confirmation and negative controls."""
from tables import *
from execution import tail
from grade import ions,coord
from scale39 import fit_scale,coordinates,limit,intervals
def trace(job):
    v,k,s,e=job
    d=arm(*job);m=load(d/'meta.json');q=decoys(k)[v];n=len(q)
    assert m['oracle'] and m['rings']==q
    steps=load(d/'step_stats.json');assert len(steps)==66
    rec=dict(id=k,seed=s,slot=v,tape=m['tape_sha'],manifest=sha(d/'SHA256SUMS'),n=n,steps=len(steps),**tail(d))
    forces=load(d/'forces.json')
    a=np.load(d/'force.npy',allow_pickle=False)
    assert a.shape==(66,1,m['atoms'],3) and a.dtype==np.float32 and np.isfinite(a).all()
    assert len(forces)==66 and min(m['max_force_grad_dx'])>0
    times=temps(tape(*job))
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
def group(b,k,s,t):
    q=decoys(k)
    baseline=b[V,k,s,'K2',t];x,_=coordinates(baseline)
    data=[]
    for v in [V,*ORA]:
        r=b[v,k,s,'K2',t]
        assert r['tape']==baseline['tape'] and r['ref_tape']==baseline['ref_tape']
        y,ion=coordinates(r);assert set(y)==set(x)
        metrics={label:frozen.rings(y,g) for label,g in q.items()}
        assert metrics['Q']['hits']==r['hits'] and metrics['Q']['path_ok']==r['path_ok']
        assert metrics['Jrev']['hits']==r['reverse_hits']
        head=dict(id=k,seed=s,stage=t,slot='F' if v==V else v,oracle=v!=V)
        labels={}
        for z,m in metrics.items():
            labels.update({z+'_hits':m['hits'],z+'_valid':m['valid'],z+'_path':m['path_ok'],
                           z+'_safe_valid':m['valid'] if r['safe7_full'] else 0,z+'_safe_path':m['path_ok'] and r['safe7_full']})
        if v!=V:
            keys=sorted(x)
            fl=fit_scale(*(np.array([z[key] for key in keys]) for z in (x,y)))
            labels.update(self_hits=metrics[v]['hits'],self_valid=metrics[v]['valid'],
                          self_safe_path=labels[v+'_safe_path'],self_O6=coord(y,ion,q[v]),**fl)
        cols=['safe7_full','safe_path_full','safe_valid_full','hits','ext_safe_valid_full','ext_safe_path_full',
              'rms_core_AA','ext_rms_core_AA','rms_C1','lddt30','cww_tp','cww_gold','clashscore','rg_core',
              'O6contacts','ext_O6contacts','last_bad','recovered','ext_recovered','tape','source','pred_sha']
        row=dict(**head,**labels,**limit(r),**{c:r[c] for c in cols+SAFETY[1:]})
        row.update(chi_gt90_1=[i+1 for i in r['chi_err_gt90']])
        data.append(row)
    return data
def decide(rs):
    idx={(r['id'],r['seed'],r['stage'],r['slot']):r for r in rs}
    assert len(idx)==48
    results=[]
    for k,t in product(TWO,STAGES):
        triples={v:[idx[k,s,t,v] for s in SEEDS] for v in ['F',*ORA]}
        def count(v,f):return sum(r[f] for r in triples[v])
        q=triples['Q']
        d=dict(id=k,stage=t,n=3)
        for v,z in triples.items():
            for f in ['safe7_full','safe_path_full','safe_valid_full','hits','ext_safe_path_full','ext_safe_valid_full','full_lt15','full_lt20','break_gt2']:
                d[v+'_'+f]=count(v,f)
            for f in ('rms_core_AA','rms_C1','lddt30','clashscore','cww_tp','rg_core'):
                d[v+'_'+f]=mean(r[f] for r in z)
        controls=['F','Jrev','Jswap']
        gain=[s for i,s in enumerate(SEEDS) if q[i]['safe_path_full'] and not any(triples[v][i]['safe_path_full'] for v in controls)]
        lost=[s for i,s in enumerate(SEEDS) if triples['F'][i]['safe_path_full'] and not q[i]['safe_path_full']]
        unsafe=[s for i,s in enumerate(SEEDS) if not q[i]['safe7_full']]
        beats=all(count('Q','safe_path_full')>count(v,'safe_path_full') for v in controls)
        d.update(strict_new=gain,lost=lost,unsafe=unsafe,strict_total=beats,decision=('PASS' if len(gain)==3 and not lost and not unsafe and beats else 'KILL'))
        results.append(d)
    return results
if __name__=='__main__':
    check_process()
    b=read_result(['a','b','oracle'])
    tr=[trace(j) for j in grid('oracle')]
    assert len(tr)==18 and sum(r['steps'] for r in tr)==1188
    assert all(r['nz_force'] and r['nz_step'] for r in tr)
    rs=[r for k,s,t in product(TWO,SEEDS,STAGES) for r in group(b,k,s,t)]
    out('oracle_trace',tr);out('oracle_arms',rs)
    out('oracle_decisions',decide(rs))
    out('oracle_scaling',[z for r in b.values() if r['version'] in ORA for z in intervals(r)])
    for r in decide(rs):
        print(r['id'],r['stage'],r['decision'],[r[v+'_safe_path_full'] for v in ('F','Q','Jrev','Jswap')],r['unsafe'])
