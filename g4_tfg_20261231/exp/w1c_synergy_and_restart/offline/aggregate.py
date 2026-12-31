"""Score available sealed trajectories and summarize fixed cohorts. Use --final for the full design.

A trajectory contributes once to each raw/polished table. Time and VJP budgets
are summed once per trajectory in budget.tsv. Confidence is never pooled or used
for selection. Probe is RNA-only. The hard safety gate includes both ions.
"""
import sys
sys.dont_write_bytecode = True
from collections import defaultdict
from statistics import mean
from score import JOBS, LABELS, NEW, LEGACY, cohort, expected_vjps, collect, controls, emit

ARM = ('entity','arm','eff_amp')
KEY = ARM + ('label',)
COUNT = ('rings','hits','complete','valid','path_ok','safe_valid','safe_path',
         'ext_rings','ext_hits','ext_complete','ext_valid','ext_path_ok','ext_safe_valid','ext_safe_path',
         'safe','safety_ok','all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20',
         'o3p_missing','o3p_gt2','o3p_lt13','c1_chirality_nonpos','ccd_bond_outliers',
         'native_cww','cww','retained')
AVG = ('core','native_core','gain','RMS_C1','clashscore')
CHANGE = ('safe_valid','safe_path','ext_safe_valid','ext_safe_path','hits','ext_hits','core','clashscore',
          'all_clash_lt20','ccd_bond_outliers','retained')

def group(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    for key,g in sorted(groups.items()):
        yield dict(zip(keys,key)),g

def summarize(rows, keys):
    output = []
    for key,g in group(rows,keys):
        total = {k:sum(r[k] for r in g) for k in COUNT}
        avg = {k:mean(r[k] for r in g) for k in AVG}
        retained = total['retained']/total['native_cww'] if total['native_cww'] else ''
        output.append(dict(key,n=len(g),n_targets=len({r['id'] for r in g}),**total,**avg,
                           native_cww_retention=retained,
                           safe_recall=mean(r['safe_valid']/r['rings'] for r in g),
                           ext_safe_recall=mean(r['ext_safe_valid']/r['ext_rings'] for r in g),
                           gains_ge1_with_safe_ring=sum(r['safe_valid']>0 and r['gain']>=1 for r in g),
                           ccd_failed=sum(r['ccd_bond_outliers']>0 for r in g),
                           zero_clash_ccd_failed=sum(not r['all_clash_lt20'] and r['ccd_bond_outliers']>0 for r in g)))
    return output


def budget(rows):
    actual = {tuple(r[k] for k in ('id','seed',*ARM)):r for r in rows if r['label']=='raw'}
    assert len(actual)*2==len(rows) and actual.keys()<=set(JOBS)
    plans = [dict(cohort=cohort(n,s),id=n,seed=s,entity=e,arm=a,eff_amp=b) for n,s,e,a,b in JOBS]
    out = []
    for key,g in group(plans,('cohort',*ARM)):
        jobs = [tuple(r[k] for k in ('id','seed',*ARM)) for r in g]
        obs = [actual[j] for j in jobs if j in actual]
        out.append(dict(key,planned=len(g),verified=len(obs),pending=len(g)-len(obs),
                        planned_vjps=len(g)*expected_vjps(key['arm']),
                        actual_vjps=sum(r['vjps'] for r in obs),
                        elapsed_s=sum(r['elapsed_s'] for r in obs)))
    return out

# Exact contrasts per seed. A pair means A - B. A quartet means (A - B) - (C - D).
# Coord without Hog is unavailable in LI2 and RNA. Only the K2/LI2 contrast
# conditional on Hog identifies a K2-by-Coord difference here.
R0,RH,RT = 'RNA_NoForceV2','RNA_HogOnly','RNA_TwoStage'
L0,LH,LC = 'LI2_NoForceV2','LI2_HogOnly','LI2_CoordHog'
K0,KH,KC = 'K2_NoForceV2','K2_HogOnly','K2_ExplicitCoord'
KCH,KCT = 'K2_CoordHog','K2_CoordTwoStage'
K0R,KCTR = 'K2_NoForce_Restart','K2_CoordTwoStage_Restart'
FACTOR_TERMS = {
    'K2_vs_RNA_no_force':(K0,R0),
    'K2_vs_LI2_no_force':(K0,L0),
    'Hog_RNA':(RH,R0),
    'Hog_LI2':(LH,L0),
    'Hog_K2':(KH,K0),
    'Coord_K2':(KC,K0),
    'Coord_given_Hog_K2':(KCH,KH),
    'Coord_given_Hog_LI2':(LC,LH),
    'Hog_given_Coord_K2':(KCH,KC),
    'K2_vs_RNA_x_Hog':(KH,K0,RH,R0),
    'K2_vs_LI2_x_Hog':(KH,K0,LH,L0),
    'K2_vs_LI2_x_Coord_given_Hog':(KCH,KH,LC,LH),
    'Coord_x_Hog_K2':(KCH,KH,KC,K0),
    'TwoStage_vs_Hog_RNA':(RT,RH),
    'CoordTwoStage_vs_CoordHog_K2':(KCT,KCH),
    'CoordHog_vs_K2_no_force':(KCH,K0),
    'CoordHog_vs_RNA_Hog':(KCH,RH),
    'CoordHog_vs_LI2_CoordHog':(KCH,LC),
    'CoordTwoStage_vs_K2_no_force':(KCT,K0),
    'CoordTwoStage_vs_RNA_Hog':(KCT,RH),
    'CoordTwoStage_vs_LI2_CoordHog':(KCT,LC),
}
RESTART_TERMS = {
    'Restart_no_force':(K0R,K0),
    'Restart_CoordTwoStage':(KCTR,KCT),
    'CoordTwoStage_no_restart':(KCT,K0),
    'CoordTwoStage_given_Restart':(KCTR,K0R),
    'Restart_x_CoordTwoStage':(KCTR,K0R,KCT,K0),
}

def contrasts(rows):
    out = []
    for key,g in group(rows,('cohort','id','seed','label')):
        cells = {r['entity']+'_'+r['arm']:r for r in g}
        assert len(cells)==len(g)
        assert len({r['tape'] for r in g if r['entity']!='RNA'})<=1
        assert len({r['restart_sha'] for r in g if r['restart_sha']})<=1
        terms = FACTOR_TERMS if key['cohort']=='new5' else RESTART_TERMS
        for name,formula in terms.items():
            if not all(cell in cells for cell in formula):
                continue
            def delta(k):
                v = [cells[cell][k] for cell in formula]
                return (v[0]-v[1]) - ((v[2]-v[3]) if len(v)==4 else 0)
            fields = dict(zip('ABCD',(*formula,'','')))
            out.append(dict(key,term=name,**fields,**{k:delta(k) for k in CHANGE}))
    return out

def effects(pairs):
    """Count deltas are summed. Core and Probe deltas are arithmetic means in original units."""
    out = []
    for key,g in group(pairs,('cohort','label','term','A','B','C','D')):
        stats = {}
        for k in CHANGE:
            if k in ('core','clashscore'):
                stats['mean_delta_'+k] = mean(r[k] for r in g)
            else:
                stats['net_'+k] = sum(r[k] for r in g)
        out.append(dict(key,n=len(g),**stats,
                        positive_paths=sum(r['safe_path']>0 for r in g),
                        negative_paths=sum(r['safe_path']<0 for r in g),
                        positive_rings=sum(r['safe_valid']>0 for r in g),
                        negative_rings=sum(r['safe_valid']<0 for r in g)))
    return out

def admission(rows):
    """Directional decoys belong to the independent audit. This is a partial gate."""
    out = []
    for key,g in group(rows,('label',)):
        by_cell = defaultdict(dict)
        for r in g:
            by_cell[r['entity']+'_'+r['arm']][r['seed']] = r
        for trial in (KCH,KCT):
            cells = (trial,K0,RH,LC)
            matched = [s for s in NEW if all(s in by_cell[k] for k in cells)]
            totals = {k:sum(by_cell[k][s]['safe_valid'] for s in matched) for k in cells}
            paths = sum(by_cell[trial][s]['safe_path'] for s in matched)
            done = len(matched)==len(NEW)
            out.append(dict(key,trial=trial,n_matched=len(matched),safe_path=paths,
                            safe_valid=totals[trial],K2_NoForceV2=totals[K0],
                            RNA_HogOnly=totals[RH],LI2_CoordHog=totals[LC],
                            paths_ge2=paths>=2 if done else '',
                            more_rings_than_controls=all(totals[trial]>totals[k] for k in cells[1:]) if done else '',
                            matched_decoys='pending_independent_audit'))
    return out

def tables(rows,prior):
    new = [r for r in rows if r['cohort']=='new5']
    old = [r for r in rows if r['cohort']!='new5']+prior
    pairs = contrasts(new+old)
    return dict(budget=budget(rows),targets=summarize(rows,('cohort','id',*KEY)),
                factor=summarize(new,KEY),restart=summarize(old,('cohort','id','origin',*KEY)),
                controls_w1b=prior,paired=pairs,effects=effects(pairs),admission=admission(new))

def main():
    final = '--final' in sys.argv
    rows,_ = collect(final)
    outputs = tables(rows,controls())
    if final:
        assert sum(r['verified'] for r in outputs['budget'])==76
        assert len(outputs['factor'])==22 and all(r['n']==5 for r in outputs['factor'])
        assert len(outputs['restart'])==40 and len(outputs['controls_w1b'])==14
        assert len(outputs['admission'])==4 and all(r['n_matched']==5 for r in outputs['admission'])
        assert len(outputs['paired'])==2*(len(NEW)*len(FACTOR_TERMS)+len(LEGACY)*len(RESTART_TERMS))
        assert sum(r['actual_vjps'] for r in outputs['budget'])==3683
    for name,records in outputs.items():
        emit(name,records)
    for label in LABELS:
        g = [r for r in rows if r['label']==label]
        print(label,'W1C verified',len(g),'safe',sum(r['safe'] for r in g),
              'CCD failed',sum(r['ccd_bond_outliers']>0 for r in g),
              'safe paths',sum(r['safe_path'] for r in g))

if __name__=='__main__':
    main()
