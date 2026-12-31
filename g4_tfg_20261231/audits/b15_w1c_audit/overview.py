"""Read-only compact summaries for the review."""
from common15 import *
from stats15 import VR,PA,EP,ER
rows=load(D/'endpoints.json')
def view(table,keys,select=lambda x:True):
    print(table,keys)
    for r in tsv(D/(table+'.tsv')):
        if select(r):
            print(' '.join((f'{float(r[k]):.4f}' if '.' in r[k] and r[k][-1].isdigit() else r[k]) for k in keys.split()))
view('safety','stage queue n full_lt15 full_lt20 ion_lt15 ion_lt20 short_lt13 break_gt2 missing_link c1_wrong outliers safe7_full clashscore probe_positive vjps n_floor n_capped')
view('factor','arm ring_by_seed safe_path_full ext_safe_valid_full ext_safe_path_full hits rms_core_AA clashscore dropped injected shared rg rg_core',lambda r:r['stage']=='polished')
view('admission','arm paths rings ext_paths min_delta nominal iut_one iut_two iut_one_holm significant',lambda r:r['stage']=='polished')
data=[r for r in tsv(D/'effects.tsv') if r['stage']=='polished']
for c in ('K2_v_RNA_x_Hog','K2_v_LI2_x_Hog','K2_v_LI2_x_Coord_no_Hog','K2_v_LI2_x_Coord_given_Hog','K2_Coord_x_Hog','LI2_Coord_x_Hog','CoordTwoStage_v_CoordHog'):
    q={r['metric']:r for r in data if r['contrast']==c}
    print(c,'dVR',q[VR]['deltas'],'p',q[VR]['p_two'],'paths',q[PA]['total'],'hits',q['hits']['total'],'core gain',round(float(q['rms_core_AA']['mean']),4))
view('restart','id seed zero_rings guide_rings rev_rings swap_rings zero_R_rings guide_R_rings rev_R_rings swap_R_rings net_safe_valid_full net_safe_path_full',lambda r:r['stage']=='polished')
for label in ['CoordHog','CoordTwoStage']:
    for how in ('NoForceV2','Jrev_'+label,'Jswap_'+label):
        t=[r for r in tsv(D/'compaction.tsv') if r['stage']=='polished' and r['group']=='new5' and r['arm']==label and r['control']==how]
        print('scale',label,how,'upper',sum(int(r['scale_upper']) for r in t),'better',sum(r['beyond_isotropic']=='True' for r in t),
            'Rg global,core min max',tuple((round(min(float(r[f]) for r in t),3),round(max(float(r[f]) for r in t),3)) for f in ('ratio_global','ratio_core')))
for tag in ('134','139','63'):
    fix=[r for r in rows if r['stage']=='polished' and r['queue']!='baseline' and (tag=='139' or tag=='134' and r['queue']!='supplement' or tag=='63' and r['queue'] in ['decoys','supplement'])]
    print(tag,'trajectories',len(fix),{f:sum(r.get(f,0) for r in fix) for f in ('n_bad_tails','n_rejected','updates','vjps','n_nonzero','n_floor','n_capped','n_under','planes','masked_planes','zero_radius','out152_170')})
raw=[r for r in rows if r['stage']=='raw' and r['queue']!='baseline']
fix=[r for r in rows if r['stage']=='polished' and r['queue']!='baseline']
print('probe improved,tied,worse, mean core error change',sum(a['clashscore']>b['clashscore'] for a,b in zip(raw,fix)),sum(a['clashscore']==b['clashscore'] for a,b in zip(raw,fix)),sum(a['clashscore']<b['clashscore'] for a,b in zip(raw,fix)),mean(b['rms_core_AA']-a['rms_core_AA'] for a,b in zip(raw,fix)))
