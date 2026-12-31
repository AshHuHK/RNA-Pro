"""Concise read-only inventory of the locked comparisons."""
from common18 import *
def render(v):
    try:return f'{float(v):.4f}' if '.' in v else v
    except ValueError:return v
def view(name,keys,choose):
    print(name,keys)
    for row in tsv(D/(name+'.tsv')):
        if choose(row):print(*[render(row[f]) for f in keys.split()])
def main():
    a=lambda r:r['stage']=='polished'
    view('safety','stage group n safe7_full full_lt15 full_lt20 ion_lt15 ion_lt20 break_gt2 short_lt13 missing_link c1_wrong outliers out152_170 clashscore probe_positive n_bad_tails',lambda r:True)
    view('w2a_groups','panel rule n_ring ext_n_ring hits safe_valid_full safe_path_full ext_safe_valid_full ext_safe_path_full rms_core_AA clashscore safe7_full',
          lambda r:a(r) and (r['panel']=='all12' or r['rule'] in ('K2_NoForceV2','RNA_NoForceV2','R0_Slot1','R1_Conf3D','R2_Conf3D_WithF','Best_of_Pool_Diagnostic')))
    view('w2b_families','id variant by_seed_rings safe_path_full hits rms_core_AA clashscore',a)
    view('negative_groups','panel entity safe7_full n gg cycles valid_rings paths cww_f1 geo_f1 lddt30 rms_C1 clashscore median_delta_cww_f1 median_delta_lddt30 median_delta_rms_C1 worse_cww_f1 worse_lddt30 worse_rms_C1',lambda r:a(r) and r['unit']=='unique')
    view('negative_deltas','panel id cww_f1_RNA cww_f1_K2 lddt30_RNA lddt30_K2 rms_C1_RNA rms_C1_K2 clashscore_RNA clashscore_K2 gg_K2 alert',lambda r:a(r) and (r['representative']=='True' or r['alert']=='True'))
    vv=load(D/'endpoints.json')
    for t in STAGES:
        allnew=[r for r in vv if r['stage']==t and not (r['phase']=='oof' and r['variant'] in BASE)]
        for name,z in [('post_positive',[v for v in allnew if v['phase']!='negative']),('negative_Pre21',[v for v in allnew if v['phase']=='negative' and v['id'] in ROSTER[3:]]),('negative_Post21',[v for v in allnew if v['phase']=='negative' and v['id'] in ROSTER[:3]])]:
            print(t,name,len(z),'probe',mean(r['clashscore'] for r in z),sum(bool(r['probe_clashes']) for r in z),{k:sum(r.get(k,0) for r in z) for k in ['safe7_full','full_lt15','full_lt20','break_gt2','short_lt13','out152_170','n_bad_tails','n_rejected','vjps','n_floor','n_nonzero','n_capped']})
if __name__=='__main__':main()
