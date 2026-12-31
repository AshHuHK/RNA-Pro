"""Locked target-weighted comparisons. Never imported by the generation or ranking programs."""
from common18 import *
VR='safe_valid_full';PA='safe_path_full';ER='ext_safe_valid_full';EP='ext_safe_path_full'
SAFETY='safe7_full full_lt15 full_lt20 lt15 lt20 ion_lt15 ion_lt20 break_gt2 short_lt13 missing_link out152_170 c1_wrong outliers'.split()
MEAS='n_ring hits n_edge valid path_ok safe_valid_full safe_path_full ext_n_ring ext_hits ext_valid ext_safe_valid_full ext_safe_path_full'.split()
AVERAGES='rms_core_AA rms_C1 lddt30 clashscore ranking_score rg rg_core'.split()
DETAIL='phase id family clean18 seed slot variant arm entity stage oracle eff_amp'.split()+MEAS+SAFETY+AVERAGES+(
    'cww_f1 cww_gold cww_tp n_cww probe_atoms probe_clashes probe_worst min_link max_link min_ion_RNA min_ion_A '
    'layers slot_matches slot_true_cycles slot_true_edges retained_true_cycles new_true_cycles new_true_edges safe_new_true_cycles '
    'input_edges input_dropped input_inserted input_rev_hits input_swap_hits shared_layers '
    'gg cycles valid_rings paths shared dropped injected Jrev_hits Jswap_hits vjps late n_floor n_capped n_under n_nonzero assignment_ties omitted_gaps '
    'planes masked_planes zero_radius n_bad_tails n_rejected max_dx rna_tape_sha ref_tape tape pred_sha output_manifest source').split()
SCORES=[VR,PA,ER,EP,'hits','rms_core_AA','rms_C1','lddt30','clashscore','rg_core']
def aggregate(rs):
    assert rs
    out=dict(n=len(rs),n_structure=sum(bool(x.get('source')) for x in rs))
    for key in SAFETY+MEAS+['new_true_cycles','safe_new_true_cycles','new_true_edges','vjps','n_floor','n_nonzero','planes','masked_planes','n_rejected','n_bad_tails','n_under','n_capped']:
        out[key]=sum(x.get(key,0) for x in rs)
    for key in AVERAGES+['cww_f1']:
        a=[x[key] for x in rs if x.get(key) is not None]
        out[key]=mean(a) if a else None
    out.update(true_ring_fraction=out[VR]/out['n_ring'] if out['n_ring'] else None,
        path_targets=[r['id'] for r in rs if r.get(PA)],probe_positive=sum(r.get('probe_clashes',0)>0 for r in rs),
        n_cww_evaluable=sum(r.get('cww_f1') is not None for r in rs))
    return out
def strata():
    clean=[k for k in IDS if IDX[k]['clean18']]
    sets={'all12':list(IDS),'folded11':[k for k in IDS if O[k]['candidates']],
          'clean18':clean,'clean18_minus_Mango':[k for k in clean if k!='8U5R_A']}
    assert [(len(x),len({IDX[k]['family'] for k in x})) for x in sets.values()]==[(12,8),(11,7),(7,5),(6,4)]
    return sets
def wave2a(rows):
    assert all(r['seed']==SEED for r in rows)
    pool={(r['id'],r['stage'],r['slot'],r['variant']):r for r in rows}
    assert len(pool)==len(rows)
    lock=load(SEL)['targets']
    records=[];agg=[];pairs=[];gates=[];recov=[]
    guides=[x for x in rows if x['variant']=='Q']
    assert len(guides)==88
    for t in STAGES:
        rules=defaultdict(list)
        for k,d in lock.items():
            def get(n,v='Q'):return pool[k,t,n,'K2' if n==0 and v!='RNA' else v]
            F=get(0);RNA=get(0,'RNA')
            num=len(O[k]['candidates'])
            assert F['ref_tape']==RNA['tape'] and F['tape']!=RNA['tape']
            def empty():
                return dict(id=k,slot=None,variant='failed',n_ring=F['n_ring'],n_edge=F['n_edge'],ext_n_ring=F['ext_n_ring'],
                         source=None,safe_valid_full=0,safe_path_full=0,ext_safe_valid_full=0,ext_safe_path_full=0)
            def best(candidates):
                if not candidates:return empty()
                return max(candidates,key=lambda r:(int(r[PA]),r[VR],r['hits'],-r['rms_core_AA'],-r['slot']))
            allq=[get(i+1) for i in range(num)]
            for v in allq:
                assert v['tape']==F['tape'] and v['ref_tape']==RNA['tape']
                recov.append(dict(id=k,stage=t,seed=SEED,slot=v['slot'],layers=v['layers'],clean18=v['clean18'],
                    selected=[rule for rule,s in d['selected'].items() if s==v['slot']],matches_input=v['slot_matches'],
                    given_correct=v['slot_true_cycles'],given_edges=v['slot_true_edges'],retained=v['retained_true_cycles'],
                    new_cycles=v['new_true_cycles'],new_safe=v['safe_new_true_cycles'],new_edges=v['new_true_edges'],
                    true_edges=v['hits'],safe_rings=v[VR],safe_path=v[PA],ext_safe_rings=v[ER],ext_safe_path=v[EP],
                    ref_rings=F[VR],ref_path=F[PA],core=v['rms_core_AA'],score=v['ranking_score'],clashscore=v['clashscore']))
            view={'RNA_NoForceV2':RNA,'K2_NoForceV2':F}
            for rule in RULES:
                n=d['selected'][rule]
                v=get(n) if n is not None else empty()
                view[rule]=v
                for j in J:view[rule+'_'+j]=get(n,j) if n is not None else empty()
                if n is not None:
                    assert v['tape']==F['tape']
                    for cj,y in [('RNA',RNA),('K2',F)]+[(j,view[rule+'_'+j]) for j in J]:
                        assert v['ref_tape']==y['ref_tape']
                        if cj!='RNA':assert v['tape']==y['tape']
                        pairs.append(dict(stage=t,id=k,family=v['family'],rule=rule,slot=n,control=cj,
                              guided=n!=0,**{key:v[key]-int(y[key]) if isinstance(y[key],bool) else v[key]-y[key] for key in SCORES}))
            view.update(Best_of_Pool_Diagnostic=best([F]+allq),Best_of_Guided_Diagnostic=best(allq))
            for rule,z in view.items():
                slot=z['slot'];has=slot is not None
                out=dict(stage=t,id=k,family=IDX[k]['family'],clean18=IDX[k]['clean18'],rule=rule,slot=slot,variant=z['variant'],
                    failed=not has,no_fold=k=='8FYH',diagnostic='Diagnostic' in rule,used_graph=int(bool(slot)))
                for key in MEAS+SAFETY+AVERAGES+['slot_true_cycles','new_true_cycles','safe_new_true_cycles','cww_f1','pred_sha']:out[key]=z.get(key)
                records.append(out);rules[rule].append(z)
        for tag,ids in strata().items():
            agg_by_rule={}
            for rule,zs in rules.items():
                group=[z for z in zs if z['id'] in ids]
                assert len(group)==len(ids) and len({v['id'] for v in group})==len(ids)
                y=aggregate(group)
                if tag=='all12':assert y['n_ring']==30 and y['ext_n_ring']==34
                v=dict(stage=t,panel=tag,families=len({IDX[k]['family'] for k in ids}),rule=rule,diagnostic='Diagnostic' in rule,
                       used_graph=sum(bool(z['slot']) for z in group),**y)
                agg.append(v);agg_by_rule[rule]=v
            for rule in RULES:
                x=agg_by_rule[rule]
                c=[agg_by_rule[m] for m in ['K2_NoForceV2',rule+'_Jrev',rule+'_Jswap']]
                w=dict(stage=t,panel=tag,rule=rule,n=len(ids),guided=x['used_graph'],paths=x[PA],rings=x[VR],
                       F_paths=c[0][PA],rev_paths=c[1][PA],swap_paths=c[2][PA],F_rings=c[0][VR],rev_rings=c[1][VR],swap_rings=c[2][VR],
                       beats_all_paths=all(x[PA]>y[PA] for y in c),beats_all_rings=all(x[VR]>y[VR] for y in c))
                sel=[v for v in pairs if v['stage']==t and v['id'] in ids and v['rule']==rule and v['control']=='K2']
                w.update(new_path_ids=[r['id'] for r in sel if r[PA]>0],lost_path_ids=[r['id'] for r in sel if r[PA]<0],
                    gained_rings=sum(max(0,r[VR]) for r in sel),lost_rings=sum(max(0,-r[VR]) for r in sel),n_valid_pairs=len(sel))
                gates.append(w)
    for name,r in [('selections',records),('w2a_groups',agg),('w2a_paired',pairs),('w2a_gates',gates),('recovery',recov)]:
        output(name,r)
def wave2b(rows):
    data=list(rows)
    for row in load(B15/'endpoints.json'):
        if row['target_group']!='new5':continue
        pair=(row['entity'],row['arm'])
        variants={('RNA',Z):'RNA',('K2',Z):'K2',('K2',S):'Q',('K2','Jrev_'+S):'Jrev',('K2','Jswap_'+S):'Jswap'}
        if pair not in variants:continue
        data.append(dict(row,variant=variants[pair]))
    assert len(data)==110
    agg=[];gates=[];detail=[]
    for k in ('7Q48',)+FAMILY:
        for t in STAGES:
            samples=old.NEW if k=='7Q48' else NEW
            v={}
            for u in (*BASE,'Q',*J):
                sub=sorted([x for x in data if x['stage']==t and x['id']==k and x['variant']==u],key=lambda x:x['seed'])
                assert [x['seed'] for x in sub]==list(samples)
                v[u]=aggregate(sub)
                agg.append(dict(id=k,stage=t,family=IDX[k]['family'],variant=u,
                       by_seed_paths=[int(x[PA]) for x in sub],by_seed_rings=[x[VR] for x in sub],**v[u]))
            others=[v[u] for u in (*BASE,*J)]
            rule=v['Q']
            path=rule[PA]>=2 and rule[PA]>max(a[PA] for a in others)
            strict=path and rule[VR]>max(a[VR] for a in others)
            gates.append(dict(id=k,stage=t,n=len(samples),family=IDX[k]['family'],n_paths=rule[PA],n_rings=rule[VR],
              max_control_paths=max(a[PA] for a in others),max_control_rings=max(a[VR] for a in others),
              pass_paths=path,pass_paths_rings=strict,**{metric+'_'+u:y[metric] for metric in (PA,VR) for u,y in v.items()}))
            for s in samples:
                cell={x['variant']:x for x in data if x['id']==k and x['stage']==t and x['seed']==s}
                assert len(cell)==5 and len({u['ref_tape'] for u in cell.values()})==1
                assert len({u['tape'] for u in cell.values() if u['variant']!='RNA'})==1
                for control in (*BASE,*J):
                    a,b=cell['Q'],cell[control]
                    detail.append(dict(id=k,seed=s,stage=t,control=control,**{key:a[key]-b[key] for key in SCORES+['dropped','injected','shared']}))
    output('w2b_families',agg);output('w2b_decisions',gates);output('w2b_paired',detail)
def report(rs):
    output('endpoints',rs,DETAIL);dump('endpoints',rs)
    audit=[]
    for t in STAGES:
        for q,kinds in [('oof',('Q',)),('oof',J),('oof',BASE),('family',(*BASE,'Q')),('family',J)]:
            items=[x for x in rs if x['phase']==q and x['stage']==t and x['variant'] in kinds]
            audit.append(dict(stage=t,group=q+'_'+'+'.join(kinds),**aggregate(items)))
        for panel in ('Post21','Pre21'):
            idx=load(D/'references/index.json')
            items=[x for x in rs if x['phase']=='negative' and x['stage']==t and idx[x['id']]['panel']==panel]
            audit.append(dict(stage=t,group='negative_'+panel,**aggregate(items)))
    output('safety',audit)
    wave2a([x for x in rs if x['phase']=='oof'])
    wave2b([x for x in rs if x['phase']=='family'])
