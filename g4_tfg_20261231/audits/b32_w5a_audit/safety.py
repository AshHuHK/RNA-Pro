"""Safety, independent scoring, selection and workload denominators."""
from panels import *
from paired import duplicates
SUMS=('full_lt15 full_lt20 ion_lt15 ion_lt20 lt15 lt20 break_gt2 short_lt13 missing_link out152_170 '
      'c1_wrong outliers bonds safe7 safe7_full hits valid path_ok safe_valid_full safe_path_full ext_hits '
      'ext_valid ext_path_ok ext_safe_valid_full ext_safe_path_full self_edges self_rings self_path '
      'probe_atoms probe_clashes tail_bad rollbacks rejected').split()
MEANS=('rms_core_AA ext_rms_core_AA rms_C1 tm_C3_fixed lddt30 clashscore rg rg_core ranking_score').split()
def workload(s):
    omit=set()
    for rec in duplicates(s):
        omit.update((rec['id'],t) for t in rec['tags'][1:])
    def which(r):
        key=r['tag']
        if key=='A0':return 'K2_F'
        if key=='RNA':return 'RNA_F'
        if key[0]=='A':return 'P6' if int(key[1:])<=6 else 'extra2'
        return {'W':'wrong','X':'replica','R':'extra_Jrev','S':'cross_Jswap'}[key[0]]
    for st in STAGES:
        allr=[r for r in s.rs if r['stage']==st]
        for arm in ['K2_F','RNA_F','P6','extra2','wrong','replica','extra_Jrev','cross_Jswap','A_all','B_all','all','unique']:
            def include(r):
                if arm=='all':return True
                if arm=='A_all':return r['tag'][0]=='A'
                if arm=='B_all':return r['tag'][0]!='A'
                if arm=='unique':return (r['id'],r['tag']) not in omit
                return which(r)==arm
            rs=[r for r in allr if include(r)]
            if not rs:continue
            totals={v:sum(r[v] for r in rs) for v in SUMS}
            averages={v:avg(rs,v) for v in MEANS}
            yield dict(group=arm,stage=st,n=len(rs),n_targets=len(set(r['id'] for r in rs)),
               n_probe_positive=sum(r['clashscore']>0 for r in rs),
               bad_end_false_negative=sum(r['last_bad']==0 and not r['safe7_full'] for r in rs) if st=='polished' else None,
               **totals,**averages)
def scoring(s):
    for pool in s.pools:
        for k in participants(pool):
            m=feats(pool,k)
            orig=m['slots']
            prior=(load(A/'rfm2d_only_prelocked.json')['targets'][k][pool] if pool!='P6_Jmax' else pre['wrong'][k]['pre'])
            selected=m['pools'][pool]['selected']
            rs={}
            for tag in ['A0']+candidates(pool,k):
                r=s.row(k,tag);i=int(tag[1:])
                rs[i]={f:r.get(f) for f in FIELDS}
                rs[i].update(safe=r['safe7_full'],sum_log_p=orig[str(i)]['sum_log_p'])
            recomputed=rank(rs,prior)
            for rule,v in selected.items():
                yield dict(id=k,pool=pool,rule=rule,fp32=v,fp64=recomputed[rule],different=v!=recomputed[rule],
                   reason=m['pools'][pool]['decisions'][rule]['reason'])
def detail(s):
    fields=list(dict.fromkeys('id family clean18 seed entity tag stage'.split()+SUMS+MEANS+FIELDS+
        'self_valid_ids self_off_ref ext_self_off_ref hit_layers ext_hit_layers coverage ext_coverage '
        'coord_reference ext_coord_reference allG_rings recovered ext_recovered new_layers ext_new_layers '
        'scale_upper ext_scale_upper q c1_nonpositive intra_out min_link max_link min_ion_RNA ion_pair '
        'cww_gold cww_tp probe_worst last_bad pred_sha source tape ref_tape source_sha'.split()))
    out('endpoints',s.rs,fields)
    out('safety',workload(s))
    out('rank_check',scoring(s))
    failed=[r for r in s.rs if not r['safe7_full'] and r['stage']=='polished']
    out('failures',failed,fields+['pairs'])
    out('collisions',({key:r[key] for key in ['id','tag','stage','full_lt15','full_lt20','pairs']} for r in s.rs if r['pairs']))
if __name__=='__main__':detail(Scores())
