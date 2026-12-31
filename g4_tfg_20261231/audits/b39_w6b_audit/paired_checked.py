from tables import *
KEYS='safe7_full safe_valid_full safe_path_full valid hits safe_hits ext_safe_valid_full ext_safe_path_full ext_hits safe_fraction rms_core_AA rms_C1 lddt30 cww_tp clashscore rg rg_core'.split()
def pairs(versions):
    for s in SEEDS:
        for v in versions:
            for other in base(s):yield s,v,'K2',v,other
        for e in ents(s):
            for base_v,test_v in combinations(versions,2):yield s,test_v,e,base_v,e
def compare(b,versions,groups):
    for s,v,e,w,f in pairs(versions):
        for t in STAGES:
            for panel,ks in groups.items():
                a=select(b,v,s,e,t,ks);c=select(b,w,s,f,t,ks)
                r=dict(stage=t,seed=s,version=v,entity=e,vs_version=w,vs_entity=f,panel=panel,n=len(ks))
                fam=sorted({q['family'] for q in a})
                assert all(i['id']==j['id'] and i['ref_tape']==j['ref_tape'] and
                           (i['tape']==j['tape'] or (i['entity']!=j['entity'] and 'RNA' in [i['entity'],j['entity']])) for i,j in zip(a,c))
                r['families']=len(fam)
                for key in KEYS:
                    ds=[i[key]-j[key] for i,j in zip(a,c)]
                    r['delta_'+key]=(mean if key in AVGS+['safe_fraction'] else sum)(ds)
                    if key in ['rms_core_AA','rms_C1','lddt30','safe_fraction','safe_path_full']:
                        sign=-1 if key.startswith('rms') else 1
                        by_fam=[mean(d for d,i in zip(ds,a) if i['family']==name) for name in fam]
                        r.update({'median_'+key:median(ds),'wins_'+key:sum(sign*d>0 for d in ds),
                                  'ties_'+key:sum(d==0 for d in ds),'equal_family_delta_'+key:mean(by_fam),
                                  'family_wins_'+key:sum(sign*d>0 for d in by_fam)})
                        if len(fam)>1:
                            loo=[mean(d for d,i in zip(ds,a) if i['family']!=name) for name in fam]
                            r.update({'min_without_family_'+key:min(loo),'max_without_family_'+key:max(loo)})
                r['gain_paths']=[i['id'] for i,j in zip(a,c) if i['safe_path_full'] and not j['safe_path_full']]
                r['loss_paths']=[i['id'] for i,j in zip(a,c) if j['safe_path_full'] and not i['safe_path_full']]
                den=sum(i['cww_gold'] for i in a)
                r.update(cww_pairs=den,delta_cww_recall=r['delta_cww_tp']/den if den else None)
                yield r
