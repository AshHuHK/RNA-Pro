"""Additional physical duplicates across S and J. Preserve all prespecified branch comparisons."""
from summary25 import *
from grade import paircheck
def compare_groups():
    g=collections.defaultdict(list)
    for j in grid():
        if j[0] in ('S','J','ion'):g[j[1],j[3],j[4],tuple(j[5])].append(j)
    repeated=[]
    for (k,e,u,s),rr in g.items():
        if len(rr)<2:continue
        assert len(rr)==2
        z=paircheck(*[folder(j) for j in rr])
        repeated.append(dict(id=k,entity=e,arm=u,S=s,trajectories=[ikey(j) for j in rr],force_sha=z['force.npy']['sha256'],
                             max_delta=max(r['max_diff'] for r in z.values())))
    assert (len(g),len(repeated))==(76,3)
    out('duplicate_inputs',repeated)
def endpoints(rr):
    grouped=[];bads=[]
    for stage in STAGES:
        z=[r for r in rr if r['stage']==stage]
        assert len(z)==95
        for q,a,e in [('S','C',None),('S','T',None),('S',None,None),('F',None,'K2'),('F',None,'LI2'),
                      ('J','C',None),('J','T',None),('J',None,None),('ion','T',None),('replica','T',None)]:
            g=[r for r in z if r['run']==q and (not a or r['arm']==a) and (not e or r['entity']==e)]
            grouped.append(dict(stage=stage,run=q,arm=a,entity=e,**agg(g)))
        new=[r for r in z if r['run'] in ('S','J','ion')]
        unique={}
        for r in new:
            unit=(r['id'],r['entity'],r['arm'],tuple(r['S']))
            if unit in unique:assert r['pred_sha']==unique[unit]['pred_sha'] and r['id'] in ('7QA2','7SXP')
            unique.setdefault(unit,r)
        assert len(new)==79 and len(unique)==76
        grouped.append(dict(stage=stage,run='new_executions',arm=None,entity=None,**agg(new)))
        grouped.append(dict(stage=stage,run='distinct_inputs',arm=None,entity=None,**agg(list(unique.values()))))
        if stage=='polished':
            for r in z:
                if r['safe7_full']:continue
                bads.append({k:r[k] for k in ('trajectory','S','full_lt15','full_lt20','ion_lt20','break_gt2',
                           'short_lt13','missing_link','c1_wrong','outliers','clashscore','probe_clashes','last_bad',
                           'rejected','rollbacks','tail_bad','pairs','pred_sha')})
    out('safety',grouped);out('failures',bads)
    out('endpoints',rr,('trajectory run id uid entity arm stage size S family clean18 safe7_full full_lt15 full_lt20 '
       'lt15 lt20 ion_lt15 ion_lt20 break_gt2 short_lt13 missing_link out152_170 c1_wrong outliers bond_min bond_max '
       'min_link max_link ion_pair min_ion_RNA hits n_edge valid n_ring path_ok safe_valid_full safe_path_full '
       'ext_hits ext_n_edge ext_valid ext_n_ring ext_safe_valid_full ext_safe_path_full recovered ext_recovered '
       'missing_input_recovered ext_missing_input_recovered rms_core_AA rms_C1 lddt30 cww_tp n_cww cww_gold cww_f1 tm_C3_fixed rms_core_C1 '
       'rg rg_core ranking_score clashscore added_H probe_clashes probe_worst rollbacks rejected tail_bad last_bad '
       'compress_upper scale_upper ext_compress_upper ext_scale_upper tape ref_tape pred_sha source source_sha').split())
if __name__=='__main__':
    rr=load(D/'main_endpoints.json')+load(D/'controls_endpoints.json')
    assert len(rr)==190
    compare_groups();summarize(rr);promotions(rr);endpoints(rr);supplement(rr)
    print('All 190 endpoints tabulated.')
