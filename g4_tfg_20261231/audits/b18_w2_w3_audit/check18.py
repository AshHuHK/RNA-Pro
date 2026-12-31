"""Post-lock independent reconstruction, trace validation, and safety checks."""
from common18 import *
from scale_native import bonds
@lru_cache(None)
def tape_check(q,k,s):
    rna,tp=base_tape(q,k,s)
    assert mask_check(tp,rna,2)==mask_check(rna)+2
    return sha(rna),sha(tp)
def check_source(job):
    q,k,s,n,u=job;d=folder(job);files=checked(d)
    m=load(d/'meta.json')
    e=label(u);a=arm(u);b=0. if u in BASE else .12
    seq=W3[k] if q=='negative' else IDX[k]['seq']
    rna,tp=base_tape(q,k,s)
    rsha,ksha=tape_check(q,k,s)
    if e=='RNA':ksha=rsha
    archived=q=='oof' and u in BASE
    assert (m['name'],m['seed'],m['entity'],m['budget'],m['eff_amp'])==(k,s,e,b,b)
    assert m['arm']==('RepairOnlyV2' if archived and u=='RNA' else a)
    assert m['tape_sha']==ksha and m.get('rna_tape_sha',rsha)==rsha
    assert m['oracle']==(q=='family' and bool(b))
    ip=d.parent if q!='oof' or u not in J else d.parent.parent
    inp=ip/('input.json' if archived and e=='RNA' else e+'_input.json')
    desc=[dict(rnaSequence=dict(sequence=seq,count=1))]
    if e=='K2':desc.append(dict(ion=dict(ion='K',count=2)))
    assert load(inp)==[dict(name=k,sequences=desc)],inp
    if archived:
        assert m['src_sha']==old.prev.PIN
    else:
        assert m['seq_sha']==__import__('hashlib').sha256(seq.encode()).hexdigest()
        assert m['src_sha']==(FAMPIN if q=='family' and u not in J else SRC_PIN)
        assert m['updates']==200
    if u in J:
        assert m['decoy']==u and m['methods']==sha(E/'locked.sha256')
        eqnp(ip/'K2_tape.npz',tp,True)
    if b:
        Q=input_rings(job)
        assert m['rings']==Q and not m.get('stems',[])
        assert min(m['max_force_grad_dx'])>0 and 'forces.json' in files
        if q=='oof':
            assert m['oof_sha']==OOF_PIN and m['slot']==n
            if u in J:assert m['selection_sha']==sha(SEL) and m['decoy_manifest']==sha(E/'all_oof_js.json')
            else:assert m['fold']==O[k]['fold'] and m['adjacency']==[[v,v+1] for v in range(len(Q)-1)]
        else:assert m['hint_sha']==sha(HINT)
    else:
        assert m['max_force_grad_dx']==[0,0,0] and 'forces.json' not in files and not {'rings','stems','hint_sha'}&m.keys()
        if e=='RNA' and q!='negative':eqnp(d/'raw.npz',rna.parent/'native.npz',True)
    return m,dict(ref_tape=rsha,tape=ksha,input_sha=sha(inp),src_sha=m['src_sha'],output_manifest=sha(d/'SHA256SUMS'),oracle=m['oracle'])
def check_steps(job,m):
    q,k,s,n,u=job;d=folder(job);b=m['eff_amp']
    times=temps(base_tape(q,k,s)[0])
    on=[(i,float(t)) for i,t in enumerate(times) if 1.2<=t<=140.]
    tail=load(d/'tail.json');steps=load(d/'step_stats.json')
    assert [i for i,t in on]==list(range(94,160))
    assert m['vjps']==len(steps)==(len(on) if b else 0)
    assert m['tail_slots']==len(tail)==40 and [r['i'] for r in tail]==[i for i,t in enumerate(times) if t<1.2]
    for r in tail:
        assert r['microsteps']==len(r['backtracks'])==4 and r['max_atom_move']<=.1001
        assert all(0<=n<=5 for n in r['backtracks']) and r['rejected']==r['backtracks'].count(5)
        assert sum(r['backtracks'])==r['rollbacks']
    row=dict(tail_slots=40,n_rejected=sum(r['rejected'] for r in tail),backtracks=sum(r['rollbacks'] for r in tail),
             n_bad_tails=sum(r['bad_end']>0 for r in tail),peak_tail_move=max(r['max_atom_move'] for r in tail),
             last_bad=tail[-1]['bad_end'],vjps=len(steps),max_f=m['max_force_grad_dx'][0],
             max_grad=m['max_force_grad_dx'][1],max_dx=m['max_force_grad_dx'][2])
    if not b:return row
    forces=load(d/'forces.json');assert len(forces)==66
    nf=nc=under=late=0;omitted=Counter()
    gaps=len(m['rings'])-1
    for v,r,(i,t) in zip(steps,forces,on):
        assert v['i']==i and not v['pass2'] and v['t']==r['t']==t and v['eff_amp']==b and same(v['env'],env(t),1e-12)
        req=t*b*env(t);pred=req*min(v['vjp_rms']/.01,1.)
        assert same(v['requested_rms'],req,1e-12) and 0<=v['actual_rms']<=pred+max(1.,pred)*1e-5
        nf+=v['vjp_rms']<.01;nc+=v['actual_rms']<pred-max(1.,pred)*1e-5;under+=v['actual_rms']<.99*req
        active={k:v for k,v in r['weights'].items() if v}
        expected=dict(coord=1.,hog=1.)
        if t<12:
            expected.update(plan=.2,pore_minr=.15);late+=1
        assert active==expected and set(r['terms'])==set(expected)
        assert r['edges']==4*len(m['rings'])
        costs=r['assignment_costs'];idx=costs.index(min(costs))
        assert all(math.isfinite(z) for z in costs) and r['assignment_ties']==costs.count(min(costs))
        if gaps==3:
            assert len(costs)==6 and r['gap_by_ion']==list(list(permutations(range(gaps),2))[idx])
            pairs=sorted([[v,i] for i,v in enumerate(r['gap_by_ion'])])
            assert r['gap_ion_pairs']==pairs and r['ion_assignment']==[u[1] for u in pairs]
            assert r['omitted_gap']==3-sum(r['gap_by_ion']);omitted[r['omitted_gap']]+=1
        else:
            assert len(costs)==2 and tuple(r['ion_assignment'])==list(permutations(range(2),gaps))[idx]
        x=np.array(r['ion_o6_distances']);assert x.shape==(min(gaps,2),8)
        energy=float(.5*np.square(x-np.clip(x,2.5,3.2)).mean())
        assert same(energy,costs[idx]) and same(energy,r['terms']['coord']['info']['loss'])
    assert late==23
    row.update(layers=gaps+1,late=late,masked_planes=sum(r.get('plane_masked',0) for r in forces),
               planes=sum(r.get('planes',0) for r in forces),zero_radius=sum(r.get('o6_zero_radius',0) for r in forces),
               n_floor=nf,n_capped=nc,n_under=under,n_nonzero=sum(v['actual_rms']>0 for v in steps),
               assignment_ties=sum(r['assignment_ties']>1 for r in forces),omitted_gaps=dict(omitted))
    return row
def safety_rebuild(k,seq,x,d,st,e,m):
    y=frozen.safety(x,len(seq));y.update(bonds.audit(x,seq))
    assert y['missing_intra']==0
    y['c1_wrong']=sum(frozen.determinant(x,i,c)<=0 for i,c in enumerate(seq))
    y['ion_lt15']=y['ion_lt20']=0
    if e=='K2':
        with np.load(d/(st+'_ions.npz')) as ion:
            w=ion['xyz']
            assert w.shape==(1,2,3) and w.dtype==np.float32 and np.isfinite(w).all() and list(ion['element'])==['K','K']
            a,b=w[0].astype(float)
        pts=np.array(list(x.values()))
        ds=np.concatenate((np.linalg.norm(pts-a,axis=1),np.linalg.norm(pts-b,axis=1),[np.linalg.norm(a-b)]))
        y.update(ion_lt15=int((ds<1.5).sum()),ion_lt20=int((ds<2).sum()),min_ion_A=float(ds.min()))
    y.update(full_lt15=y['lt15']+y['ion_lt15'],full_lt20=y['lt20']+y['ion_lt20'])
    y['safe7']=not any(y[v] for v in ('lt15','lt20','missing_link','short_lt13','break_gt2','c1_wrong','outliers'))
    y['safe7_full']=y['safe7'] and not y['ion_lt20']
    for theirs,ours in [('clash_lt15','lt15'),('clash_lt20','lt20'),('o3p_gt2','break_gt2'),('o3p_lt13','short_lt13'),
        ('o3p_missing','missing_link'),('c1_chirality_nonpos','c1_wrong'),('ccd_bond_outliers','outliers'),
        ('ccd_bonds','bonds'),('safety_ok','safe7'),('ion_clash_lt15','ion_lt15'),('ion_clash_lt20','ion_lt20'),
        ('all_safety_ok','safe7_full'),('all_clash_lt15','full_lt15'),('all_clash_lt20','full_lt20')]:
        assert m[st][theirs]==y[ours],(k,st,theirs,m[st][theirs],y[ours])
    y.update(allatom.assess_probe(x,seq))
    return y
def overlap(x,k,n,r):
    def canon(q):return min(tuple(q[i:]+q[:i]) for i in range(4))
    def keys(q):return {canon(v) for v in q}
    true=IDX[k]['rings0']
    pred=O[k]['candidates'][n-1]['candidate']['rings'] if n else []
    good={canon(v) for v in true if frozen.rings(x,[v])['valid']}
    assert len(good)==r['valid']
    labels=keys(true);given=keys(pred)
    def edges(Q):return {e for v in Q for e in frozen.edges(v)}
    supplied=edges(pred);truth=edges(true)
    hits={p for p in truth if frozen.hg(x,*p)}
    assert len(hits)==r['hits']
    return dict(slot_matches=given==labels,slot_true_cycles=len(given&labels),slot_true_edges=len(supplied&truth),
          retained_true_cycles=len(good&given),new_true_cycles=len(good-given),new_true_edges=len(hits-supplied),
          safe_new_true_cycles=len(good-given) if r['safe7_full'] else 0)
def score(job):
    q,k,s,n,u=job;d=folder(job);e=label(u)
    m,extra=check_source(job);extra.update(check_steps(job,m))
    seq=IDX[k]['seq'] if q!='negative' else W3[k]
    out=[]
    for st in STAGES:
        p=d/(st+'.npz')
        with np.load(p) as z:
            assert z['xyz'].dtype==np.float32 and z['xyz'].shape[0]==1
            x=frozen.atoms(z,0,seq)
        if q=='negative':
            r=safety_rebuild(k,seq,x,d,st,e,m)
            r.update(scan(x,seq),source=str(p.relative_to(T)),pred_sha=sha(p),ranking_score=load(d/(st+'_conf.json'))['ranking_score'])
        else:
            r=score9.measure(k,s,e if e!='RNA' else Z,m['eff_amp'],st,d,m,q)
            r.update(ext_safe_valid_full=r['ext_valid'] if r['safe7_full'] else 0,ext_safe_path_full=r['ext_path'] and r['safe7_full'])
            if q=='oof':
                r.update(overlap(x,k,n,r))
                if n:
                    dec=ALLJ[k,n]
                    def es(z):return {edge for v in z for edge in frozen.edges(v)}
                    primary=es(O[k]['candidates'][n-1]['candidate']['rings']);swap=es(dec['Jswap']);rev=es(dec['Jrev'])
                    hit=lambda v:sum(frozen.hg(x,*t) for t in v)
                    r.update(input_edges=hit(primary),input_rev_hits=hit(rev),input_swap_hits=hit(swap),
                        input_dropped=hit(primary-swap),input_inserted=hit(swap-primary),shared_layers=dec['shared_layers'])
            assert r['ref_tape']==extra['ref_tape']
        r.update(extra,phase=q,id=k,seed=s,slot=n,variant=u,entity=e,arm=arm(u),stage=st,eff_amp=m['eff_amp'])
        if st=='polished':assert r['last_bad']==r['outliers']+r['c1_wrong']+r['break_gt2']+r['short_lt13']
        out.append(r)
    return out
