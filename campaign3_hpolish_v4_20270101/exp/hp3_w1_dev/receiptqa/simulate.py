"""Replay a strict clash-count gate on archived W0 scores only. No new polishing."""
from common import *
measure=('probe_clashes','safe','valid','geo2','pb_pass','full20','tetra_fail','outside_narrow','pli','lrms','pocket_c1','c1','clashscore')
means=('pli','lrms','c1','pocket_c1','clashscore')
def metric(m,k):
    t=m[k]
    if k in means:return float(t)
    if t in ('True','False'):return int(t=='True')
    return int(t)
if __name__=='__main__':
    all_rows=[];totals=[]
    for v in ('v4_a','v31'):
        items=[]
        for r in rows:
            raw=scores[r['id'],'raw']
            new=scores[r['id'],v]
            delta=int(new['probe_clashes'])-int(raw['probe_clashes'])
            sim=raw if delta>0 else new
            record=dict(**base(r),version=v,simulated_extra_rollback=delta>0,delta_clashes=delta)
            for k in measure:
                for label,t in [('raw',raw),('observed',new),('simulation',sim)]:
                    record[label+'_'+k]=metric(t,k)
            items.append(record)
        all_rows.extend(items)
        for name in ('top1','all'):
            for b in ('v2','v1def','pooled'):
                part=[q for q in items if (name=='all' or q['top1']) and (b=='pooled' or b==q['base'])]
                out=dict(version=v,scope=name,base=b,n=len(part),extra_rollbacks=sum(q['simulated_extra_rollback'] for q in part))
                for k in measure:
                    for label in ('raw','observed','simulation'):
                        key=label+'_'+k
                        count=sum(q[key] for q in part)
                        out[key]=count/len(part) if k in means else count
                    out['sim_minus_observed_'+k]=out['simulation_'+k]-out['observed_'+k]
                    if k in means:out['sim_minus_raw_'+k]=out['simulation_'+k]-out['raw_'+k]
                totals.append(out)
    tsv(D/'simulated_poses.tsv',all_rows)
    tsv(D/'simulated_groups.tsv',totals)
    bad=[m for m in all_rows if m['simulated_extra_rollback'] and m['version']=='v4_a']
    tsv(D/'v4_increases.tsv',bad)
    for m in bad:
        print(m['id'],m['rank'],*(m[k] for k in ('raw_probe_clashes','observed_probe_clashes','raw_safe','observed_safe','raw_valid','observed_valid','raw_pli','observed_pli','raw_lrms','observed_lrms')))
    for t in totals:
        if t['version']=='v4_a':
            print(t['scope'],t['base'],*(t[k] for k in ('observed_probe_clashes','simulation_probe_clashes','observed_safe','simulation_safe','observed_valid','simulation_valid','sim_minus_observed_pli','sim_minus_observed_lrms','sim_minus_raw_pli')))
