"""Compact summaries for review and independent invariants on all published tables."""
from panels import *
from collections import Counter
def main():
    def read(n):return rows(D/(n+'.tsv'))
    sz={k:len(read(k)) for k in ['endpoints','trace','rank_check','coverage','selections','panels','false_closure','pool_changes',
        'slot_topology','gates','paired_baselines','wrong_set_matched','member_controls','matched_decoys',
        'scale_by_endpoint','sensitivity_7SXP','uniform_fit','duplicate_runs','release','original_consistency','wrong_consistency']}
    print('ROWS',sz)
    assert sz==dict(endpoints=322,trace=161,rank_check=186,coverage=30,selections=744,panels=600,false_closure=1760,
         pool_changes=72,slot_topology=392,gates=12,paired_baselines=1488,wrong_set_matched=336,
         member_controls=12,matched_decoys=32,scale_by_endpoint=644,sensitivity_7SXP=5,uniform_fit=186,
         duplicate_runs=2,release=12,original_consistency=200,wrong_consistency=42)
    for name in ('original','wrong'):
        table=read(name+'_consistency')
        print(name,'nonzero discrepancies',sum(row['safety_delta']!='{}' for row in table),
              sum(row['feature_delta']!='{}' for row in table),
              max(float(row['probe_abs_diff']) for row in table))
    print('changed selections',sum(r['different']=='True' for r in read('rank_check')))
    totals=Counter()
    for r in read('trace'):
        if r['tag']!='X1':
            for col in ('steps','late','nz_force','nz_step','floor','capped','ties','tail_bad','rollbacks','rejected'):
                totals[col]+=int(r[col] or 0)
    assert totals['steps']==135*66 and totals['late']==135*23
    print('unique engineering totals',totals)
    for r in read('safety'):
        print(*(r[k] for k in ('group','stage','n','safe7_full','full_lt15','full_lt20','break_gt2','short_lt13','c1_wrong','outliers','n_probe_positive','clashscore')))
    print('Primary and secondary outcomes, post-polish')
    for r in read('panels'):
        if r['stage']!='polished' or r['panel']!='All12':continue
        if r['view']=='extended' and r['rule'] not in ('R_SelfCmd','K2_F','RNA_F'):continue
        print(*(r[k] for k in ('pool','rule','view','n','n_F','safe_rings','safe_paths','hits','core_A','gained','lost')))
    print('Matched controls')
    for r in read('matched_decoys'):
        if r['stage']=='polished' and r['view']=='main':
            print(*(r[k] for k in ('id','kind','lead','control','self_edges','ctrl_self_edges','hits','ctrl_hits','lead_rings','control_rings','lead_path','control_path','ctrl_core','ctrl_scale_upper')))
    print('Jmax')
    for r in read('wrong_set_matched'):
        if r['stage']=='polished' and r['view']=='main' and r['rule']=='R_SelfCmd':print(*(r[k] for k in ('id','lead','control','lead_rings','control_rings','lead_path','control_path','specific_gain')))
    print('false closure')
    for r in read('false_closure'):
        if (r['stage'],r['panel'],r['scope'],r['closure'])!=('polished','All12','safe','ring') or r['rule'] not in ('all_slots','R_SelfCmd'):continue
        print(*(r[k] for k in ('pool','rule','ref','n','n_wrong','n_closed','n_wrong_closed','n_nonref_self_rings','wrong_recovers_true_path')))
    print('Final decisions')
    for r in read('gates'):
        if r['role']!='diagnostic':print(r)
if __name__=='__main__':main()
