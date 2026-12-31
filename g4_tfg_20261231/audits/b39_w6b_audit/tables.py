"""Matched contrasts. Never pool across seed, reference label, or tail stage."""
from common39 import *
from scipy.stats import spearmanr
VERSIONS=('v1',)
PANELS={'All12':list(IDS),'clean18':[k for k in IDS if IDX[k]['clean18']],'pure':[k for k in IDS if not IDX[k]['cww0']],'stem':[k for k in IDS if IDX[k]['cww0']]}
assert [len(v) for v in PANELS.values()]==[12,7,7,5]
FAMILIES={name:[k for k in IDS if IDX[k]['family']==name] for name in sorted({IDX[k]['family'] for k in IDS})}
assert len(FAMILIES)==8
SAFETY='safe7_full full_lt15 full_lt20 ion_lt15 ion_lt20 lt15 lt20 short_lt13 break_gt2 missing_link c1_wrong outliers out152_170'.split()
SUMMARY='safe_valid_full safe_path_full hits safe_hits n_edge n_ring valid path_ok ext_safe_valid_full ext_safe_path_full ext_hits ext_safe_hits ext_n_edge ext_n_ring ext_valid ext_path_ok cww_tp cww_gold n_cww Jswap_hits Jswap_valid Jrev_hits Jrev_valid total_gg n_cycles core_cww'.split()
AVGS='rms_core_AA ext_rms_core_AA rms_C1 rms_core_C1 lddt30 tm_C3_fixed rg rg_core clashscore ranking_score plddt'.split()
DETAIL='n_c1 length clean18 family pure n_G cww_recall cww_f1 probe_clashes probe_worst unmasked_rings unmasked_path O6contacts ext_O6contacts min_ion_RNA ion_pair max_mid assigned_d8_min assigned_d8_max recovered ext_recovered last_bad rollbacks rejected pred_sha source tape ref_tape'.split()
FLAT='version id seed entity stage'.split()+SAFETY+SUMMARY+AVGS+DETAIL
def select(b,v,s,e,t,ks):return [b[v,k,s,e,t] for k in ks]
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
    for t,v,s in product(STAGES,versions,SEEDS):
        for e in ents(s):
            for unit,ks in groups.items():
                yield dict(**spec(v,s,e,t,unit),**aggregate(select(b,v,s,e,t,ks)))
def ents(s):return ('RNA','K2','LI2')
def base(s):return ('RNA','LI2')
def read_result(scopes):
    data=[r for v in scopes for r in load(D/(v+'_graded.json'))]
    by={(r['version'],r['id'],r['seed'],r['entity'],r['stage']):r for r in data}
    jobs=[j for v in scopes for j in grid(v)]
    if 'a' in scopes:jobs+=grid('negative')
    assert len(data)==len(by) and set(by)=={j+(t,) for j in jobs for t in STAGES}
    return by
def confirm():
    b=read_result(['a','b']);return {k:v for k,v in b.items() if v['id'] in IDS}
def _summary(rows0):
    return {k:mean(r[k] for r in rows0) for k in AVGS}
