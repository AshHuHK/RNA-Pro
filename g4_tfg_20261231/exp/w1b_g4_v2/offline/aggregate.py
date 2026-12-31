"""Score available sealed trajectories and summarize fixed cohorts. Use --final for the full design.

A trajectory contributes once to each raw/polished table. Time and VJP budgets
are summed once per trajectory in budget.tsv. Confidence is never pooled or used
for selection. Probe is RNA-only. The hard safety gate includes both ions.
"""
import sys
sys.dont_write_bytecode = True
from collections import defaultdict
from statistics import mean
from score import D, JOBS, MAIN, MULTI, FIRST, atomic, collect, digest, emit

ARM = ('entity','arm','eff_amp')
KEY = ARM + ('label',)
COUNT = ('rings','hits','complete','valid','path_ok','safe_valid','safe_path',
         'ext_rings','ext_hits','ext_complete','ext_valid','ext_path_ok','ext_safe_valid','ext_safe_path',
         'safe','safety_ok','all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20',
         'o3p_missing','o3p_gt2','o3p_lt13','c1_chirality_nonpos','ccd_bond_outliers',
         'native_cww','cww','retained')
AVG = ('core','native_core','gain','RMS_C1','clashscore')
CHANGE = ('safe_valid','safe_path','ext_safe_valid','ext_safe_path','hits','core','clashscore',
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
    planned = [dict(zip(('id','seed',*ARM),job)) for job in JOBS]
    out = []
    for key,g in group(planned,ARM):
        obs = [actual[tuple(r.values())] for r in g if tuple(r.values()) in actual]
        out.append(dict(key,planned=len(g),verified=len(obs),pending=len(g)-len(obs),
                        planned_vjps=len(g)*(66 if key['eff_amp'] else 0),
                        actual_vjps=sum(r['vjps'] for r in obs),
                        elapsed_s=sum(r['elapsed_s'] for r in obs)))
    return out

def contrasts(rows, repair=False):
    """Deltas are trial minus control. Repair compares polished to raw, otherwise to same-label no force."""
    def key(r):
        cols = ('id','seed',*ARM) if repair else ('id','seed','entity','label')
        return tuple(r[k] for k in cols)
    def is_control(r):
        return r['label']=='raw' if repair else r['eff_amp']==0
    controls = {key(r):r for r in rows if is_control(r)}
    out = []
    for r in rows:
        if is_control(r) or key(r) not in controls:
            continue
        base = controls[key(r)]
        assert base['tape']==r['tape'] and base['entity']==r['entity']
        change = {'delta_'+k:r[k]-base[k] for k in CHANGE}
        out.append(dict(id=r['id'],seed=r['seed'],**{k:r[k] for k in KEY},
                        control_arm=base['arm'],control_label=base['label'],
                        control_safe_valid=base['safe_valid'],control_safe_path=base['safe_path'],
                        safe_valid=r['safe_valid'],safe_path=r['safe_path'],**change,
                        gain_vs_native=r['gain'],new_ring_and_gain_ge1=(change['delta_safe_valid']>0 and r['gain']>=1)))
    return out

def tables(rows):
    fixed = [r for r in rows if r['seed']==FIRST]
    panel = [r for r in fixed if r['eff_amp']==0]
    main = [r for r in fixed if r['id'] in MAIN and r['entity']=='RNA' and r['arm']!='Arm_AntiTrapV2']
    combo = [r for r in rows if r['id'] in MULTI and (r['entity']!='RNA' or r['eff_amp']==0)]
    return dict(budget=budget(rows),targets=summarize(rows,('id',*KEY)),
                main4=summarize(main,KEY),panel12=summarize(panel,KEY),ion_targets=summarize(combo,('id',*KEY)),
                paired=contrasts(rows),repair=contrasts(rows,repair=True))

def main():
    final = '--final' in sys.argv
    rows,paths = collect(final)
    outputs = tables(rows)
    if final:
        assert len(outputs['repair'])==92 and len(outputs['paired'])==88
        assert len(outputs['panel12'])==6 and all(r['n']==12 for r in outputs['panel12'])
        assert len(outputs['main4'])==12 and all(r['n']==4 for r in outputs['main4'])
        assert len(outputs['ion_targets'])==24 and all(r['n']==3 for r in outputs['ion_targets'])
    for name,records in outputs.items():
        emit(name,records)
    paths += [D/'score.py',D/'aggregate.py']
    paths += [D/(k+'.tsv') for k in ('rows','inventory',*outputs)]
    seal = ''.join(f'{digest(p)}  {p.relative_to(D)}\n' for p in sorted(paths))
    atomic(D/'SHA256SUMS',seal.encode())
    for label in ('raw','polished'):
        g = [r for r in rows if r['label']==label]
        print(label,'all gates passed',sum(r['safe'] for r in g),'CCD failed',
              sum(r['ccd_bond_outliers']>0 for r in g),'safe paths',sum(r['safe_path'] for r in g))

if __name__=='__main__':
    main()
