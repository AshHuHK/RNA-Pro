"""Matched contrasts. Never pool across seed, reference label, or tail stage."""
from common36 import *
from scipy.stats import spearmanr
VERSIONS=('v05','v1','v2')
PANELS={'All12':list(IDS),'clean18':[k for k in IDS if IDX[k]['clean18']],'pure':[k for k in IDS if not IDX[k]['cww0']],'stem':[k for k in IDS if IDX[k]['cww0']]}
assert [len(v) for v in PANELS.values()]==[12,7,7,5]
FAMILIES={name:[k for k in IDS if IDX[k]['family']==name] for name in sorted({IDX[k]['family'] for k in IDS})}
assert len(FAMILIES)==8
SAFETY='safe7_full full_lt15 full_lt20 ion_lt15 ion_lt20 lt15 lt20 short_lt13 break_gt2 missing_link c1_wrong outliers out152_170'.split()
SUMMARY='safe_valid_full safe_path_full hits safe_hits n_edge n_ring valid path_ok ext_safe_valid_full ext_safe_path_full ext_hits ext_safe_hits ext_n_edge ext_n_ring ext_valid ext_path_ok cww_tp cww_gold n_cww Jswap_hits Jswap_valid Jrev_hits Jrev_valid total_gg n_cycles core_cww'.split()
AVGS='rms_core_AA ext_rms_core_AA rms_C1 rms_core_C1 lddt30 tm_C3_fixed rg rg_core clashscore ranking_score plddt'.split()
DETAIL='n_c1 length clean18 family pure n_G cww_recall cww_f1 probe_clashes probe_worst unmasked_rings unmasked_path O6contacts ext_O6contacts min_ion_RNA ion_pair max_mid assigned_d8_min assigned_d8_max recovered ext_recovered last_bad rollbacks rejected pred_sha source tape ref_tape'.split()
FLAT='version id seed entity stage'.split()+SAFETY+SUMMARY+AVGS+DETAIL
def read_result(versions):
    data=[r for v in versions for r in load(D/(v+'_graded.json'))]
    by={(r['version'],r['id'],r['seed'],r['entity'],r['stage']):r for r in data}
    assert len(data)==len(by) and set(by)=={j+(st,) for v in versions for j in grid(v) for st in STAGES}
    return by
def select(b,v,s,e,t,ks):return [b[v,k,s,e,t] for k in ks]
def ents(s):return ('RNA','K2','LI2') if s==Y else ('RNA','K2')
def base(s):return ('RNA','LI2') if s==Y else ('RNA',)
def spec(v,s,e,t,unit):return dict(version=v,seed=s,entity=e,stage=t,panel=unit)
def aggregate(rs):
    assert rs
    p=dict(n=len(rs),families=len({r['family'] for r in rs}))
    p.update({f:sum(r[f] for r in rs) for f in SUMMARY+SAFETY})
    p.update({f:mean(r[f] for r in rs) for f in AVGS})
    p.update(cww_recall=p['cww_tp']/p['cww_gold'] if p['cww_gold'] else None,
             failure_count=len(rs)-p['safe7_full'],probe_positive=sum(r['probe_clashes']>0 for r in rs),
             lost_ungated=p['valid']-p['safe_valid_full'],median_core=median(r['rms_core_AA'] for r in rs),
             paths=[r['id'] for r in rs if r['safe_path_full']],any_ring=[r['id'] for r in rs if r['safe_valid_full']],
             failures=[r['id'] for r in rs if not r['safe7_full']],ext_paths=[r['id'] for r in rs if r['ext_safe_path_full']])
    return p
def panels(b,versions,groups):
    for t,v,s in product(STAGES,versions,(Y,Z)):
        for e in ents(s):
            for unit,ks in groups.items():
                yield dict(**spec(v,s,e,t,unit),**aggregate(select(b,v,s,e,t,ks)))
def matrix(b,versions):
    for k,s,t in product(IDS,(Y,Z),STAGES):
        for e in ents(s):
            row=dict(id=k,seed=s,stage=t,entity=e,family=IDX[k]['family'],clean18=IDX[k]['clean18'],
                     pure=not IDX[k]['cww0'],n_ring=len(primary(k)),ext_n_ring=len(extended(k)),cww_gold=len(IDX[k]['cww0']),
                     observed_C1=IDX[k]['c1'],length=len(seq(k)))
            for v in versions:
                r=b[v,k,s,e,t]
                for f in 'safe7_full safe_valid_full safe_path_full hits ext_safe_valid_full ext_safe_path_full ext_hits rms_core_AA rms_C1 lddt30 cww_tp cww_recall clashscore ranking_score'.split():
                    row[v+'_'+f]=r[f]
            yield row
def rho(rs,f):
    x=[r['ranking_score'] for r in rs];y=[r[f] for r in rs]
    if min(len(set(y)),len(set(x)))<2:return None
    return float(spearmanr(x,y).statistic)
def association(b,versions):
    for v,t in product(versions,STAGES):
        for unit,ks in PANELS.items():
            for s in (Y,Z):
                rs=select(b,v,s,'K2',t,ks)
                for key in ('safe_fraction','safe_valid_full','safe_path_full','ring_recall','rms_core_AA','rms_C1','lddt30'):
                    yield dict(**spec(v,s,'K2',t,unit),outcome=key,n=len(rs),distinct=len(set(r[key] for r in rs)),spearman=rho(rs,key))
def concordance(b,versions):
    for v,t in product(versions,STAGES):
        for unit,ks in PANELS.items():
            for key in ('safe_fraction','safe_path_full','ring_recall','rms_core_AA','rms_C1','lddt30'):
                z=[];ties=0
                for k in ks:
                    a,c=(b[v,k,s,'K2',t] for s in (Y,Z))
                    d=c['ranking_score']-a['ranking_score'];y=c[key]-a[key]
                    if key.startswith('rms_'):y=-y
                    if not y or not d:ties+=1
                    else:z.append((k,d*y>0))
                yield dict(version=v,stage=t,panel=unit,entity='K2',outcome=key,n=len(ks),informative=len(z),
                           concordant=sum(same for k,same in z),discordant=sum(not same for k,same in z),ties=ties,
                           better_rank_worse=[k for k,same in z if not same])
def print_summary(b,versions):
    for v in versions:
        for s in (Y,Z):
            for e in ents(s):
                r=aggregate(select(b,v,s,e,'polished',IDS))
                print(v,s,e,*(round(r[f],4) for f in ('safe7_full','safe_valid_full','safe_path_full','hits','ext_safe_valid_full','ext_safe_path_full','rms_core_AA','rms_C1','lddt30','cww_recall','clashscore')),r['paths'],r['failures'])
