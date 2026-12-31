"""All paired differences are first arm minus comparator on identical seeds and tail stage."""
from tables import *
KEYS='safe7_full safe_valid_full safe_path_full valid hits safe_hits ext_safe_valid_full ext_safe_path_full ext_hits safe_fraction rms_core_AA rms_C1 lddt30 cww_tp clashscore rg rg_core Jswap_hits Jrev_hits'.split()
def pairs(versions):
    for s in (Y,Z):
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
def both(b,versions):
    for v,t,k in product(versions,STAGES,IDS):
        g=b[v,k,Y,'K2',t];a=b[v,k,Y,'RNA',t];c=b[v,k,Y,'LI2',t]
        r=dict(stage=t,version=v,id=k,family=IDX[k]['family'],clean18=IDX[k]['clean18'])
        for key in ('safe_valid_full','safe_path_full','hits','rms_core_AA','rms_C1','lddt30','Jrev_hits','Jswap_hits','O6contacts'):
            r['K2_'+key]=g[key];r['RNA_'+key]=a[key];r['LI2_'+key]=c[key]
            if key in ('Jrev_hits','Jswap_hits','O6contacts'):continue
            r['beats_both_'+key]=(g[key]<min(a[key],c[key]) if key.startswith('rms') else g[key]>max(a[key],c[key]))
        yield r
def gate(b):
    # Time-split results only. Not a paired seed expansion or an inferential test.
    arms=['v05','v2'];st='polished';group=PANELS['clean18']
    neg=[b['v2',k,Y,'K2',stage] for k in NEG for stage in STAGES]
    checkreplay=all(float(z['max_diff'])==0 and int(z['exact_steps'])==200 for v in ('v1','v2') for z in rows(D/(v+'_gates.tsv')))
    checkcross=all(r['identical']=='True' for r in rows(D/'sentinel.tsv'))
    def get(v,k,s):return b[v,k,s,'K2',st]
    rows0=[]
    for s in (Y,Z):
        for name,targets in FAMILIES.items():
            ks=[k for k in targets if k in group]
            if not ks:continue
            x,y=[[get(v,k,s) for k in ks] for v in arms]
            new=[k for k,i,j in zip(ks,x,y) if j['safe_path_full'] and not i['safe_path_full']]
            lost=[k for k,i,j in zip(ks,x,y) if i['safe_path_full'] and not j['safe_path_full']]
            d=mean(i['rms_core_AA']-j['rms_core_AA'] for i,j in zip(x,y))
            rows0.append(dict(family=name,ids=ks,seed=s,new_paths=new,lost_paths=lost,core_reduction_A=d,
                   min_v2_core=min(j['rms_core_AA'] for j in y),partially_rescued=[k for k,j in zip(ks,y) if not j['safe_path_full'] and j['safe7_full'] and j['rms_core_AA']<=3.5]))
    out('decision_by_family',rows0)
    gains={s:sorted(k for r in rows0 if r['seed']==s for k in r['new_paths']) for s in (Y,Z)}
    qualified=[name for name in sorted({r['family'] for r in rows0}) if all(r['core_reduction_A']>=1. and r['partially_rescued'] for r in rows0 if r['family']==name)]
    mechanical=checkreplay and checkcross
    neg_ok=all(z['paths']==0 for z in neg)
    return dict(mechanical=mechanical,negative_ok=neg_ok,new_clean18=gains,recurrent_new=sorted(set(gains[Y])&set(gains[Z])),
                unresolved_nearby=qualified,limited_test_only=bool(mechanical and neg_ok and (all(gains.values()) or qualified)))
if __name__=='__main__':
    check_process();b=read_result(VERSIONS)
    out('paired_groups',compare(b,VERSIONS,PANELS));out('paired_targets',compare(b,VERSIONS,{k:[k] for k in IDS}))
    out('paired_family',compare(b,VERSIONS,FAMILIES));out('both_controls',both(b,VERSIONS))
    save('decision',gate(b))
