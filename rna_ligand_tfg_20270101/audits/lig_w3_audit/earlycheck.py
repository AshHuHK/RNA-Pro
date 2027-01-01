"""Early high-noise ORACLE diagnostics. Retain native ranking and arm-specific ranking separately."""
from rep_measure import *
from locks import rank,confidence,check_host,NATIVE,V2,H
O='Diag_EarlyMid_Oracle_2D';J2='Diag_EarlyMid_J_2D_shuf';NF='NoForce'
OT='Diag_Oracle_cWW_NC17_TFG';JT='Diag_J_2D_shuf'
ARMS={O:OT,J2:JT};SUB=['8D28','8KHH']
def window(t):
    if t<1.2 or t>140:return .5
    if t<6:return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(5))
    return 1. if t<=60 else .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
def verify_gate():
    job=EAR/'gpue1';g=job/'gate0';base=NATIVE/'results/7EOI/20270101/L0'
    verify(job);verify(g);verify(base);check_host(job,V2)
    a=load(g/'gate.json');v=load(job/'verified.json')
    assert a['verified_before']==a['verified_after']==v['verified_after']==4174
    assert sha(base/'tape.npz')==a['tape_sha']==sha(g/'tape.npz')
    with np.load(base/'raw.npz',allow_pickle=False) as src:
        for t,n in [('full',200),('window',140)]:
            z=a[t];assert z['max_diff']==0. and z['max_force_grad_dx']==[0.,0.,0.]
            assert z['exact_steps']==z['updates']==200 and z['vjps']==n
            assert z['input_sha256']==a['native_input_sha256']==load(base/'steps.json')
            assert eq(np.load(g/(t+'.npy'),allow_pickle=False),src['xyz']) and eq(np.load(g/'native.npy',allow_pickle=False),src['xyz'])
    return {(r['target'],r['seed'],r['arm']):r['sha'] for r in v['inventory']}
def labels():
    q=EAR/'block_labels.json';assert sha(q)==sha(A48/q.name)
    all_data=load(q)
    for k in SUB:
        a,b=[all_data[k][n+'_edges'] for n in ['true','shuf']]
        def edge(v):return {tuple(sorted([i,j])) for i,j,c in v}
        assert not edge(a)&edge(b) and len(edge(a))==len(a)==len(edge(b))==len(b)
        assert collections.Counter(c for i,j,c in a)==collections.Counter(c for i,j,c in b)
        assert collections.Counter(r for i,j,c in a for r in (i,j))==collections.Counter(r for i,j,c in b for r in (i,j))
    return all_data
def physical_dose(k,s,arm,p,sched,edges):
    z=load(p/'steps.json');steps=z['steps']
    assert z['vjps']==140 and z['updates']==200 and len(steps)==140 and not z['pocket'] and z['edges']==edges and z['mode']=='edge'
    stats=np.asarray(z['guide']);assert stats.shape==(140,4) and np.isfinite(stats).all() and not stats[:,3].any()
    assert abs(stats[:,2]-1).max()<1e-5 and not z.get('inactive_from_oracle')
    for i,x in enumerate(steps,20):
        t=float(sched[i]*np.float32(1.8 if sched[i+1]>1 else 1))
        assert x['i']==i and x['eff_amp']==.10 and x['t']==t and not x['pass2'] and x['vjp_rms']>0
        assert abs(x['env']-window(t))<1.e-12 and abs(x['requested_rms']-.10*window(t)*t)<1.e-9
        assert 0<x['actual_rms']<=x['requested_rms']*1.00001
    path=A48/'poses/v2'/k/str(s)/ARMS[arm];prior=load(path/'steps.json')
    assert prior['edges']==edges and [r['t'] for r in prior['steps']]==[r['t'] for r in steps[74:]]
    assert load(path/'meta.json')['tape_sha']==load(p/'meta.json')['tape_sha']
    out=dict(target=k,seed=s,arm=arm,edges=len(edges))
    for tag,st in [('early',steps),('late',prior['steps'])]:
        out[tag+'_sum']=sum(x['actual_rms'] for x in st)
        out[tag+'_nominal']=sum(x['requested_rms'] for x in st)
        out[tag+'_relative']=sum(x['actual_rms']/x['t'] for x in st)
        out[tag+'_zero']=sum(x['actual_rms']==0 for x in st)
    out.update(ratio=out['early_sum']/out['late_sum'],sigma_ratio=out['early_relative']/out['late_relative'])
    return out
def lock():
    stamp=verify(EAR);assert sha(EAR/'hpolish_v3.py')==H
    inv=verify_gate();assert len(inv)==12
    edges=labels();doses=[];ranks=[]
    for k in SUB:
        for s in range(20270101,20270104):
            raw=NATIVE/'results'/k/str(s)/'L0';verify(raw)
            w=load(raw/'meta.json');hs=load(raw/'steps.json')
            assert len(set(hs))==200 and w['weights']==V2 and w['tape_sha']==sha(raw/'tape.npz')
            with np.load(raw/'tape.npz',allow_pickle=False) as a:
                assert a['eps'].shape[0]==200 and all(np.isfinite(a[t]).all() for t in a)
                schedule=a['schedule']
            for arm in [NF,O,J2]:
                p=EAR/'poses/v2'/k/str(s)/arm
                if arm!=NF:
                    z=load(checkp(p/'meta.json',inv.pop((k,s,arm))))
                    assert (z['name'],z['seed'],z['arm'],z['rate'],z['diagnostic'])==(k,s,arm,.10,'ORACLE WINDOW CLOSURE DIAGNOSTIC')
                    for t in ('input_sha','tape_sha','features_sha','seq_sha','weights','atoms_sha','atom_order_sha','ccd'):assert z[t]==w[t]
                    for f,t in [('steps.json','log_sha'),('trace.json','trace_sha'),('raw.npz','raw_sha'),('raw_conf.json','conf_sha')]:checkp(p/f,z[t])
                    for f,t in [('engine.sha256','diag_sha'),('block_labels.json','label_sha'),('gpue1/gate0/SHA256SUMS','gates_sha')]:checkp(EAR/f,z[t])
                    trace=load(p/'trace.json');assert len(trace)==200 and trace[:21]==hs[:21] and trace[21]!=hs[21]
                    with np.load(p/'raw.npz',allow_pickle=False) as q,np.load(raw/'raw.npz',allow_pickle=False) as a:
                        assert all(eq(q[t],a[t]) for t in a if t!='xyz') and q['xyz'].dtype==np.float32 and np.isfinite(q['xyz']).all()
                    doses.append(physical_dose(k,s,arm,p,schedule,edges[k]['true_edges' if arm==O else 'shuf_edges']))
                else:checkp(p/'raw.npz',w['raw_sha'])
                ranks.append(dict(target=k,base='v2',arm=arm,seed=s,score=confidence(p if arm!=NF else raw),tape_sha=w['tape_sha'],raw_sha=sha(p/'raw.npz')))
            a,b=doses[-2:];b['oracle_to_J']=a['oracle_to_J']=a['early_sum']/b['early_sum']
            assert .90<=a['oracle_to_J']<=1.10
    assert not inv and len(ranks)==18 and len(doses)==12
    rank(ranks);given={(q['target'],int(q['seed']),q['arm']):q for q in read(EAR/'ranks.tsv')}
    for z in ranks:
        z['w0_rank']=next(r['rank'] for r in ranks if r['target']==z['target'] and r['seed']==z['seed'] and r['arm']==NF)
        q=given.pop((z['target'],z['seed'],z['arm']))
        for t in q:assert str(z[t])==q[t],(t,z[t],q[t])
    assert not given
    print('Early lock',stamp,len(ranks),len(doses))
    put(D/'early_ranks.json',dict(source=stamp,ranks=ranks));table(D/'early_dose.tsv',doses)
def scorer():
    jobs=[];plan=[]
    for r in load(D/'early_ranks.json')['ranks']:
        k=r['target'];s=r['seed'];a=r['arm'];folder=EAR/'poses/v2'/k/str(s)/a
        info=load(folder/'polish.json')
        assert info['raw_sha']==r['raw_sha'] and info['rollback']==bool(info['why'])
        assert info['with_rollback_sha']==info[('raw' if info['rollback'] else 'fixed_budget')+'_sha']
        for st in ('raw','fixed_budget','with_rollback'):
            h=info[st+'_sha'];p=checkp(folder/(st+'.npz'),h)
            plan.append(dict(r,state=st,pose_sha=h,rollback=st!='raw' and info['rollback']));jobs.append((p,h,k))
    assert len(plan)==54
    single(jobs,annotate=True)
    def key(q):return tuple(q[t] for t in ('target','seed','arm','state'))
    obs={key(z):z for z in load(EAR/'eval/all/poses.json')};n=0
    old={key(z):z for z in load(B49/'poses.json') if z['base']=='v2' and z['target'] in SUB and z['arm'] in (NF,OT,JT)}
    for q in plan:
        h=q['pose_sha'];k=q['target'];r=obs.pop(key(q));assert r['pose_sha']==h
        m=load(ev.O/(h+'.json'))['m'];m.update(sc.lw_scores(k,h))
        assert m['probe_ok'] and m['pb_complete'] and m['pb_n']==22
        for t in set(m)&set(r):
            assert m[t]==r[t],(key(q),t,m[t],r[t])
            n+=1
        assert r['w0_rank']==q['w0_rank'] and r['native_top1']==(q['w0_rank']==1)
        q.update(m)
        if q['arm']==NF:
            prior=old.pop(key(q))
            for t in (set(m)&set(prior))|{'pose_sha','rank'}:assert q[t]==prior[t],(key(q),t)
    assert not obs and len(old)==36
    print('A data exact',n,'historical late',len(old))
    put(D/'early_scores.json',plan+list(old.values()));table(D/'early_scores.tsv',plan+list(old.values()))
    put(D/'early_count.json',dict(fields=n))
if __name__=='__main__':
    if not (D/'early_ranks.json').is_file():lock()
    scorer()
