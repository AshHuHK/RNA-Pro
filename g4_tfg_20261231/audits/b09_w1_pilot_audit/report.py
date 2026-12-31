"""Deterministic target-first comparisons. Never rank across RNA and ion conditions."""
from source_checks import *
from distortion import paired
from statistics import mean,median
from collections import defaultdict
from itertools import groupby
from operator import itemgetter
DETAIL='phase id family clean18 target_group seed arm budget stage safe7 safe7_full safety_ok_six safe_path safe_path_full hits n_edge valid n_ring safe_valid safe_valid_full ext_hits ext_n_edge ext_valid ext_n_ring ext_safe_valid ext_path edge_recall ring_recall safe_ring_recall ext_safe_ring_recall rms_core_AA ext_rms_core_AA rms_core_C1 rms_C1 tm_C3_fixed lddt30 lddt15 rg rg_core cww_tp cww_gold n_cww cww_f1 cww_extra core_cww F1 Jrev_hits Jrev_valid Jswap_hits Jswap_valid dropped injected shared total_gg n_cycles chi_err lt15 lt20 full_lt15 full_lt20 nlink break_gt2 short_lt13 missing_link out152_170 c1_wrong bonds missing_intra outliers bond_min bond_max probe_clashes clashscore probe_worst vjps tail_slots n_rejected max_f max_grad max_dx planes masked_planes masked_axes masked_bases zero_radius plddt ranking_score pred_sha tape ref_tape source'.split()
MEAN='rms_core_AA rms_core_C1 ext_rms_core_AA rms_C1 tm_C3_fixed lddt30 edge_recall ring_recall safe_ring_recall ext_safe_ring_recall cww_f1 rg rg_core core_cww clashscore'.split()
SUM='safe7 safe7_full safe_path safe_path_full safe_valid safe_valid_full valid n_ring hits n_edge ext_safe_valid ext_valid ext_n_ring ext_hits ext_n_edge ext_path shared dropped injected Jrev_hits Jswap_hits Jrev_valid Jswap_valid lt15 lt20 full_lt15 full_lt20 nlink break_gt2 short_lt13 missing_link c1_wrong outliers probe_clashes'.split()
def out(name,rows,keys=None):
    if keys:rows=[{k:r.get(k) for k in keys} for r in rows]
    table(B9/(name+'.tsv'),rows)
def dump(name,data):
    (B9/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def grouped(rows,keys):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[key] for key in keys)].append(row)
    result=[]
    for cols,group in groups.items():
        row=dict(zip(keys,cols));row.update(targets=len({r['id'] for r in group}),n=len(group))
        for key in SUM:row[key]=sum(r[key] for r in group)
        for key in MEAN:
            here=[r[key] for r in group if r.get(key) is not None]
            row[key]=round(mean(here),6) if here else None
        result.append(row)
    return result
def admission(rs):
    look={(r['id'],r['arm'],r['budget'],r['stage']):r for r in rs}
    assert len(look)==len(rs)
    detailed=[];controls=[];summary=[]
    for stage in STAGES:
        for budget in (.14,.25):
            current=[]
            for k in PILOT:
                native=look[k,'Native',0.,'raw']
                primary=look[k,A2,budget,stage]
                arm=lambda a:look[k,a,budget if a!=REPAIR else 0.,stage]
                pair=[arm(J1),arm(J2)]
                rms=lambda row:row['rms_core_AA']
                change=lambda row:rms(native)-rms(row)
                passed=lambda row:row['safe_valid']>native['safe_valid'] and change(row)>=1.
                p=passed(primary)
                beat=p and all(primary['safe_valid']>r['safe_valid'] for r in pair)
                strict=beat and all(rms(primary)<rms(r) for r in pair)
                row=dict(id=k,budget=budget,stage=stage,delta_core=change(primary),
                         gained_safe_valid=primary['safe_valid']-native['safe_valid'],safe_valid=primary['safe_valid'],
                         hits=primary['hits'],n_edge=primary['n_edge'],target_changed=primary['dropped'],
                         native_gate=p,beats_both_J_safe=beat,beats_both_J_strict=strict,
                         Jrev_gate=passed(pair[0]),Jswap_gate=passed(pair[1]),arm1_gate=passed(arm(A1)),
                         repair_gate=passed(arm(REPAIR)),rg_ratio=primary['rg']/native['rg'],
                         rg_core_ratio=primary['rg_core']/native['rg_core'])
                detailed.append(row);current.append(row)
            for a in ('Native',REPAIR,A1,J1,J2)+((NS,) if budget==.25 else ()):
                pairs=[]
                for k in PILOT:
                    r=look[k,A2,budget,stage]
                    c=look[k,a,0. if a in (REPAIR,'Native') else budget,'raw' if a=='Native' else stage]
                    assert r['tape']==c['tape']
                    pairs.append((r,c))
                diff=lambda key:[r[key]-s[key] for r,s in pairs if r[key]!=None and s[key]!=None]
                controls.append(dict(stage=stage,budget=budget,vs=a,n=len(pairs),
                    safe_ring_delta=mean(diff('safe_ring_recall')),wins_safe=sum(x>0 for x in diff('safe_ring_recall')),
                    losses_safe=sum(x<0 for x in diff('safe_ring_recall')),delta_hits=sum(diff('hits')),
                    delta_changed_hits=sum(diff('dropped')),delta_injected=sum(diff('injected')),
                    delta_ring=sum(diff('valid')),core_gain_mean=-mean(diff('rms_core_AA')),
                    core_gain_median=-median(diff('rms_core_AA')),wins_core=sum(x<0 for x in diff('rms_core_AA')),
                    lddt30_delta=mean(diff('lddt30')),stem_f1_delta=mean(diff('cww_f1')),
                    rg_delta=mean(diff('rg')),rg_core_delta=mean(diff('rg_core')),clashscore_delta=mean(diff('clashscore'))))
            d=dict(budget=budget,stage=stage,n=len(current))
            for key in ['native_gate','beats_both_J_safe','beats_both_J_strict','Jrev_gate','Jswap_gate','arm1_gate','repair_gate']:
                d[key]=sum(r[key] for r in current)
            d['eligible']=d['native_gate']>=2 and d['beats_both_J_safe']>=2
            summary.append(d)
    out('admission',summary);out('wins',detailed);out('paired_controls',controls)
    return summary
def ion_pairs(rs):
    look={(r['id'],r['seed'],r['arm'],r['stage']):r for r in rs}
    assert len(look)==len(rs)==54
    outrows=[]
    for k in G5:
        for s in (SEEDS if k in ('7SXP','7Q48') else SEEDS[:1]):
            for stage in STAGES:
                r,h,l=[look[k,s,a,stage] for a in ('RNA','K2','LI2')]
                assert h['tape']==l['tape'] and r['ref_tape']==h['ref_tape']==l['ref_tape']
                z=dict(id=k,seed=s,stage=stage)
                for label,x in [('RNA',r),('K2',h),('LI2',l)]:
                    for key in ('rms_core_AA','hits','valid','safe_valid_full','safe7_full','full_lt20','clashscore'):
                        z[label+'_'+key]=x[key]
                z.update(gain_K2_over_RNA=r['rms_core_AA']-h['rms_core_AA'],
                         gain_LI2_over_RNA=r['rms_core_AA']-l['rms_core_AA'],
                         gain_K2_over_LI2=l['rms_core_AA']-h['rms_core_AA'],
                         net_K2_hits=h['hits']-l['hits'],net_K2_rings=h['valid']-l['valid'],
                         net_K2_safe_rings=h['safe_valid_full']-l['safe_valid_full'])
                outrows.append(z)
    out('ion_paired',outrows)
    out('ion_positions',rs,('id seed stage arm ion_lt15 ion_lt20 min_ion_RNA ion_pair assigned_gaps max_mid assigned_d8_min assigned_d8_max sites').split())
def summaries(data):
    pilot=[r for r in data if r['phase']=='pilot']
    ions=[r for r in data if r['phase']=='ion']
    assert len(pilot)==110 and len(ions)==54
    assert len(set(r['family'] for r in pilot if r['id'] in PILOT))==4
    dump('endpoints',data)
    out('pilot',pilot,DETAIL);out('ion_endpoints',ions,DETAIL)
    out('four',grouped([r for r in pilot if r['id'] in PILOT and r['arm']!=AT],['arm','budget','stage']))
    out('ions',grouped(ions,['id','arm','stage']))
    out('changed',pilot,'id seed arm budget stage safe7 dropped injected shared hits n_edge Jswap_hits Jrev_hits dropped_list injected_list shared_list'.split())
    out('traps',[r for r in pilot if r['id'] in ('8Q4O','8TNS') and r['arm'] in ('Native',REPAIR,AT)],
        'id arm stage safe7 hits valid safe_valid rms_core_AA cww_pred cww_extra core_cww runs trap_pairs surviving_trap lt15 lt20 break_gt2 short_lt13 outliers clashscore'.split())
    result=admission(pilot);ion_pairs(ions)
    pairs=defaultdict(dict)
    for r in data:
        if r['arm']!='Native':pairs[tuple(r[k] for k in ('phase','id','seed','arm','budget'))][r['stage']]=r
    assert len(pairs)==79
    distort=[paired(v['raw'],v['polished']) for v in pairs.values()]
    out('distortion',distort)
    return result
