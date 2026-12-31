"""Replicate-level, per-target, pooled and equally weighted family contrasts."""
from paired_parts import *
PCT={'gate':'safe7_full','path':'safe_path_full','ext_path':'ext_safe_path_full','probe_positive':'probe_positive'}
RATIO={'rings':('safe_valid_full','n_ring'),'ext_rings':('ext_safe_valid_full','ext_n_ring'),
       'edges':('hits','n_edge'),'safe_edges':('safe_hits','n_edge'),'ext_edges':('ext_hits','ext_n_edge'),
       'cww':('cww_tp','cww_gold')}
SCALE=AVGS+['full_lt15','full_lt20','ion_lt15','ion_lt20','short_lt13','break_gt2','missing_link','c1_wrong','outliers']
def rates(rs):
    x=aggregate(rs);z={k:x[v]/len(rs) for k,v in PCT.items()}
    for name,(u,w) in RATIO.items():z[name]=x[u]/x[w] if x[w] else None
    for k in SCALE:z[k]=mean(r[k] for r in rs)
    return z
def avg(rs):
    assert rs
    out={}
    for k in rs[0]:
        values=[x[k] for x in rs if x[k] is not None]
        out[k]=mean(values) if values else None
    return out
def per_unit(b,ks,seeds,t,e):return [b[V,k,s,e,t] for k in ks for s in seeds]
def metric_grid(b):
    pooled=[];byfamily=[];units=[];rawstats=[];delta=[];leave=[]
    for t,subset in product(STAGES,[[s] for s in SEEDS]+[list(SEEDS)]):
        z=subset[0] if len(subset)==1 else 'all3'
        parts={};by_target={}
        for e in ents(0):
            label=dict(stage=t,seed=z,entity=e)
            for unit,ks in PANELS.items():
                a=per_unit(b,ks,subset,t,e)
                pooled.append(dict(**label,panel=unit,targets=len(ks),**aggregate(a)))
            parts[e]={name:rates(per_unit(b,ks,subset,t,e)) for name,ks in FAMILIES.items()}
            by_target[e]={name:rates(per_unit(b,[name],subset,t,e)) for name in IDS}
            for fam,x in parts[e].items():
                byfamily.append(dict(**label,family=fam,n_targets=len(FAMILIES[fam]),**x))
            for k,x in by_target[e].items():
                units.append(dict(**label,id=k,family=IDX[k]['family'],**x))
            rawstats.append(dict(**label,families=8,families_cww=sum(x['cww'] is not None for x in parts[e].values()),**avg(list(parts[e].values()))))
        for f in base(0):
            for weight,stats in [('family',parts),('target',by_target)]:
                for metric in list(PCT)+list(RATIO)+SCALE:
                    dif={k:r[metric]-stats[f][k][metric] for k,r in stats['K2'].items() if r[metric] is not None}
                    ids=sorted(dif)
                    sign=-1 if metric in ['rms_core_AA','ext_rms_core_AA','rms_C1','rms_core_C1','clashscore','probe_positive']+SAFETY[1:] else 1
                    d=list(dif.values())
                    head=dict(stage=t,seed=z,entity='K2',versus=f,unit=weight,metric=metric)
                    delta.append(dict(**head,n=len(d),K2=mean(stats['K2'][k][metric] for k in ids),comparator=mean(stats[f][k][metric] for k in ids),
                         mean_delta=mean(d),median_delta=median(d),positive=sum(u>0 for u in d),negative=sum(u<0 for u in d),
                         equal=sum(u==0 for u in d),lower_is_better=sign<0 if metric not in ['rg','rg_core','ranking_score','plddt'] else None,
                         increased=[k for k in ids if dif[k]>0],decreased=[k for k in ids if dif[k]<0]))
                    if weight=='family':
                        for k in ids:
                            remaining=[dif[i] for i in ids if i!=k]
                            leave.append(dict(**head,excluded=k,delta=mean(remaining) if remaining else None))
    return [('panels',pooled),('rates_by_family',byfamily),('rates_by_target',units),('equal_family',rawstats),('paired_macro',delta),('drop_family',leave)]
def gains(b):
    for s,t,k in product(SEEDS,STAGES,IDS):
        y,r,c=[b[V,k,s,e,t] for e in ('K2','RNA','LI2')]
        assert y['tape']==c['tape'] and y['ref_tape']==c['ref_tape']==r['tape']
        v=dict(id=k,stage=t,seed=s,family=IDX[k]['family'],clean18=IDX[k]['clean18'])
        for key in ('safe_path_full','safe_valid_full','ext_safe_path_full','ext_safe_valid_full','valid','rms_core_AA','rms_C1','lddt30','hits','clashscore'):
            v.update({'K2_'+key:y[key],'RNA_'+key:r[key],'LI2_'+key:c[key]})
            v['beats_both_'+key]=(y[key]<min(r[key],c[key]) if key in ('rms_core_AA','rms_C1','clashscore') else y[key]>max(r[key],c[key]))
        yield v
if __name__=='__main__':
    check_process();b=confirm()
    for name,rs in metric_grid(b):out(name,rs)
    for name,groups in [('groups',PANELS),('targets',{k:[k] for k in IDS}),('families',FAMILIES)]:
        out('paired_'+name,compare(b,VERSIONS,groups))
    out('joint_comparison',gains(b))
