"""Per-target, per-budget, paired comparisons. Only unique trajectories enter summaries."""
from check12 import *
def collect(rs):
    idx={(r['id'],r['seed'],r['entity'],r['arm'],r['budget'],r['stage']):r for r in rs}
    assert len(idx)==len(rs)==248
    return lambda k,e,a,b,st,s=S0:idx[k,s,e,a,b,st]
def main4(get):
    scores=[];ctrl=[];elig=[]
    for st in STAGES:
        subset=[]
        for k in PILOT:
            for a,b in [(REPAIR,0.),(BASIC,.12)]+[(a,b) for a in (HOG,TWO,J1,J2) for b in (.12,.16)]:
                subset.append(get(k,'RNA',a,b,st))
        rows=grouped(subset,['stage','arm','budget'])
        assert all(r['n']==4 and r['n_ring']==11 and r['ext_n_ring']==12 for r in rows)
        scores+=rows
        for a in (HOG,TWO):
            for b in (.12,.16):
                outcomes=[]
                for k in PILOT:
                    v=get(k,'RNA',a,b,st);u=get(k,'RNA',REPAIR,0.,'raw')
                    controls={'native':u,'repair':get(k,'RNA',REPAIR,0.,st),'C1_012':get(k,'RNA',BASIC,.12,st),
                              'Jrev_HogOnly':get(k,'RNA',J1,b,st),'Jswap_HogOnly':get(k,'RNA',J2,b,st)}
                    gain=u['rms_core_AA']-v['rms_core_AA']
                    passed=gain>=1 and v['safe_valid']>u['safe_valid']
                    beats=passed and all(v['safe_valid']>r['safe_valid'] for r in controls.values())
                    strict=beats and all(v['rms_core_AA']<r['rms_core_AA'] for r in controls.values())
                    outcomes.append(dict(id=k,core_gain=gain,gate=passed,beats_safe=beats,beats_strict=strict))
                    for label,c in controls.items():
                        assert c['tape']==v['tape']
                        ctrl.append(dict(stage=st,id=k,arm=a,budget=b,control=label,dose_matched=(label!='C1_012' or b==.12),
                            guide_matched_J=(a==HOG if label.startswith('J') else None),core_gain=c['rms_core_AA']-v['rms_core_AA'],
                            safe_valid_delta=v['safe_valid']-c['safe_valid'],safe_path_delta=int(v['safe_path'])-int(c['safe_path']),
                            true_edge_delta=v['hits']-c['hits'],dropped_delta=v['dropped']-c['dropped'],injected_delta=v['injected']-c['injected'],
                            delta_rg=v['rg']-c['rg'],delta_core_rg=v['rg_core']-c['rg_core'],delta_lddt=v['lddt30']-c['lddt30'],
                            delta_probe=v['clashscore']-c['clashscore']))
                elig.append(dict(arm=a,budget=b,stage=st,n=4,pass_native=sum(x['gate'] for x in outcomes),
                     pass_control_rings=sum(x['beats_safe'] for x in outcomes),pass_control_strict=sum(x['beats_strict'] for x in outcomes),
                     ids=[x['id'] for x in outcomes if x['gate']],eligible_native=sum(x['gate'] for x in outcomes)>=2,
                     same_dose_arm1=b==.12,same_guide_J=a==HOG))
    output('main4',scores);output('admission',elig);output('main_pairs',ctrl)
def survey(get):
    rows=[];sums=[]
    for st in STAGES:
        groups=defaultdict(list)
        for k in IDS:
            r,h,l=[get(k,e,REPAIR if e=='RNA' else ZERO,0.,st) for e in ('RNA','K2','LI2')]
            assert h['tape']==l['tape'] and h['ref_tape']==l['ref_tape']==r['tape']
            for u in [r,h,l]:
                groups['Post21'].append(u)
                if u['clean18']:groups['clean18'].append(u)
            raw=get(k,'RNA',REPAIR,0.,'raw')
            row=dict(id=k,stage=st,family=r['family'],clean18=r['clean18'])
            for u in [r,h,l]:
                for key in ('hits','valid','safe_valid_full','safe_path_full','ext_safe_valid','rms_core_AA','full_lt15','full_lt20','outliers','clashscore'):
                    val=u[key]
                    if key=='ext_safe_valid' and not u['safe7_full']:val=0
                    row[u['entity']+'_'+key]=val
            row.update(K_gain_RNA=r['rms_core_AA']-h['rms_core_AA'],K_gain_LI2=l['rms_core_AA']-h['rms_core_AA'],
                       K_more_safe=h['safe_valid_full']>r['safe_valid_full'],K_new_safe=h['safe_valid_full']>0 and not r['safe_valid_full'],
                       K_from_zero=h['safe_valid_full']>0 and not raw['valid'] and not r['valid'],
                       K_new_path=h['safe_path_full'] and not r['safe_path_full'],
                       K_beats_both_rings=h['safe_valid_full']>max(r['safe_valid_full'],l['safe_valid_full']))
            rows.append(row)
        for group,items in groups.items():
            for z in grouped(items,['entity','stage']):
                assert z['n']==(12 if group=='Post21' else 7)
                assert z['n_ring']==(30 if group=='Post21' else 18) and z['ext_n_ring']==(34 if group=='Post21' else 21)
                sub=[r for r in items if r['entity']==z['entity']]
                z.update(group=group,families=len({r['family'] for r in sub}),
                         ext_safe_valid_full=sum(r['ext_valid'] for r in sub if r['safe7_full']),
                         mean_safe_recall_full=mean(r['safe_valid_full']/r['n_ring'] for r in sub),
                         mean_ext_safe_recall_full=mean((r['ext_valid'] if r['safe7_full'] else 0)/r['ext_n_ring'] for r in sub))
                sums.append(z)
    output('survey',rows);output('survey_groups',sums)
def synergy(get):
    sums=[];diff=[];eligible=[];pair=[]
    for k in SPECIAL:
        block=[]
        for s in SEEDS:
            for st in STAGES:
                for e,a in [('RNA',REPAIR),('K2',ZERO),('LI2',ZERO),('K2',C),('LI2',C),('K2',H),('K2',CJ1),('K2',CJ2)]:
                    block.append(get(k,e,a,0. if a in (ZERO,REPAIR) else .12,st,s))
        sums+=grouped(block,['id','stage','entity','arm'])
        for st in STAGES:
            for s in SEEDS:
                t=lambda e,a:get(k,e,a,0. if a==ZERO else .12,st,s)
                q,l,u,v,h,j1,j2=t('K2',ZERO),t('LI2',ZERO),t('K2',C),t('LI2',C),t('K2',H),t('K2',CJ1),t('K2',CJ2)
                assert len({z['tape'] for z in [q,l,u,v,h,j1,j2]})==1
                row=dict(id=k,seed=s,stage=st)
                for label,z in [('K',q),('Li',l),('Kcoord',u),('Licoord',v),('Kboth',h),('Krev',j1),('Kswap',j2)]:
                    for key in ('safe_valid_full','safe_path_full','hits','rms_core_AA','clashscore'):
                        row[label+'_'+key]=z[key]
                # Complete 2x2 interaction of the ion identity and use of explicit coordination, not HogOnly synergy.
                row['coord_interaction_safe']=(u['safe_valid_full']-q['safe_valid_full'])-(v['safe_valid_full']-l['safe_valid_full'])
                row['coord_interaction_gain']=(q['rms_core_AA']-u['rms_core_AA'])-(l['rms_core_AA']-v['rms_core_AA'])
                row['hog_over_coord']=h['safe_valid_full']-u['safe_valid_full']
                pair.append(row)
            entries={}
            for a in [C,H,CJ1,CJ2]:
                delta=[]
                for s in SEEDS:
                    x=get(k,'K2',a,.12,st,s);y=get(k,'K2',ZERO,0.,st,s)
                    new_bonds={tuple(q[:3]) for q in x['intra_out']}-{tuple(q[:3]) for q in y['intra_out']}
                    # Report every bad link in the candidate. No compensated cancellations.
                    bad=x['short_lt13']+x['missing_link']+x['break_gt2']
                    w=dict(id=k,seed=s,stage=st,arm=a,more_safe=x['safe_valid_full']-y['safe_valid_full'],
                           delta_paths=int(x['safe_path_full'])-int(y['safe_path_full']),core_gain=y['rms_core_AA']-x['rms_core_AA'],
                           new_ccd=len(new_bonds),bad_links=bad,true_hits_delta=x['hits']-y['hits'],
                           delta_probe=x['clashscore']-y['clashscore'])
                    diff.append(w);delta.append(w)
                entries[a]={key:sum(z[key] for z in delta) for key in ('more_safe','delta_paths','new_ccd','bad_links')}
            base=[get(k,'K2',ZERO,0.,st,s) for s in SEEDS]
            for a in (C,H):
                vals=entries[a]
                beats=all(vals['more_safe']>entries[j]['more_safe'] and vals['delta_paths']>entries[j]['delta_paths'] for j in [CJ1,CJ2])
                no_joint_gain=all(entries[j]['more_safe']<=0 and entries[j]['delta_paths']<=0 for j in [CJ1,CJ2])
                basic=vals['more_safe']>0 and vals['delta_paths']>=1 and vals['new_ccd']==vals['bad_links']==0
                eligible.append(dict(id=k,stage=st,arm=a,baseline_paths=sum(r['safe_path_full'] for r in base),
                  baseline_safe=sum(r['safe_valid_full'] for r in base),ceiling=all(r['safe_path_full'] for r in base),
                  **vals,net=basic,beats_both_J=beats,no_J_increase=no_joint_gain,J_matched=a==H,
                  pass_matched=basic and no_joint_gain and beats and a==H))
    output('ion_summary',sums);output('ion_delta',diff);output('ion_admission',eligible);output('ion_pairing',pair)
def compare_tail(rs):
    old=load(B9/'endpoints.json')
    old={(r['id'],r['seed'],r['arm']):r for r in old if r['phase']=='ion' and r['stage']=='polished'}
    old.update({('8FYH',S0,'RNA'):next(r for r in load(B9/'endpoints.json') if r['id']=='8FYH' and r['arm']=='Arm_RepairOnly' and r['stage']=='polished')})
    pairs=defaultdict(dict)
    for r in rs:pairs[tuple(r[k] for k in ('id','seed','entity','arm','budget'))][r['stage']]=r
    assert len(pairs)==124
    dist=[];same_force=[]
    for k,v in pairs.items():
        x=v['raw'];y=v['polished']
        info=paired(x,y)
        info.update(entity=y['entity'],full20_raw=x['full_lt20'],full20_post=y['full_lt20'],
            ion20_post=y['ion_lt20'],safety_full=y['safe7_full'],bad_links=y['break_gt2']+y['short_lt13']+y['missing_link'],
            probe_delta=y['clashscore']-x['clashscore'],safe_ring_gain=y['safe_valid_full']-x['safe_valid_full'])
        dist.append(info)
        if k[:3] in old and y['arm'] in (ZERO,REPAIR):
            a=old[k[:3]]
            assert x['tape']==a['tape']
            if k[0]=='8FYH':eqnp(T/x['source'],(T/a['source']).with_name('raw.npz'),True)
            same_force.append(dict(id=y['id'],seed=y['seed'],entity=y['entity'],
                    before_ccd=a['outliers'],after_ccd=y['outliers'],before20=a['full_lt20'],after20=y['full_lt20'],
                    before_probe=a['clashscore'],after_probe=y['clashscore'],before_safe=a['safe_valid_full'],after_safe=y['safe_valid_full'],
                    before_paths=a['safe_path_full'],after_paths=y['safe_path_full'],core_delta=y['rms_core_AA']-a['rms_core_AA']))
    assert len(same_force)==28
    output('tail',dist);output('matched_v1',same_force)
    stats=[]
    for name,rr in [('all',dist)]+[(ph,[q for q in dist if q['phase']==ph]) for ph in ('RNA','entity','oracle_ion')]:
        stats.append(dict(group=name,n=len(rr),**{key:sum(q[key] for q in rr) for key in
          'clash_before clash_after adj_before adj_after long_after bad_before bad_after full20_raw full20_post ion20_post bad_links n_rejected safety_full'.split()},
          probe_mean_before=mean(q['clashscore_before'] for q in rr),probe_mean_after=mean(q['clashscore_after'] for q in rr),
          probe_worse=sum(q['probe_delta']>0 for q in rr),probe_better=sum(q['probe_delta']<0 for q in rr),
          max_probe_delta=max(q['probe_delta'] for q in rr)))
    output('tail_groups',stats)
def summary(rs):
    get=collect(rs)
    dump('endpoints',rs)
    extra='entity oracle eff_amp backtracks n_bad_tails last_bad peak_tail_move n_floor n_capped n_under n_nonzero n_phys_only mid_amp relative_step assignment_ties input_sha source_manifest'.split()
    output('all',rs,DETAIL+extra)
    output('traps',[r for r in rs if r['id'] in ('8TNS','8Q4O') and r['arm'] in (REPAIR,AT)],
        'id arm stage safe7 hits valid safe_valid rms_core_AA cww_pred cww_extra core_cww runs trap_pairs surviving_trap lt15 lt20 break_gt2 short_lt13 outliers clashscore n_floor n_phys_only n_nonzero'.split())
    output('changed',[r for r in rs if r['arm'] in (HOG,TWO,J1,J2,CJ1,CJ2,C,H)],
        'id seed entity arm budget stage safe7_full dropped injected shared hits n_edge Jswap_hits Jrev_hits dropped_list injected_list shared_list'.split())
    output('ion_sites',[r for r in rs if r['entity']!='RNA'],
        'id seed entity arm stage safe7_full full_lt15 full_lt20 ion_lt15 ion_lt20 min_ion_RNA ion_pair assigned_gaps max_mid assigned_d8_min assigned_d8_max sites'.split())
    main4(get);survey(get);synergy(get);compare_tail(rs)
