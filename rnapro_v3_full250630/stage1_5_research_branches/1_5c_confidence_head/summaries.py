"""Target-seed and then component averages. No bootstrap over individual draws."""
from collections import defaultdict
import math,statistics
import numpy as np
from contract import check,seed
ARMS=('F','C','FP','CP')
PAIRS=(('C','F'),('CP','FP'),('FP','F'),('CP','C'))
BUDGETS=((5,200),(4,200),(4,20))
BOOT=50000
PROTECTED=('rna','iface','protein','complex','nb_clash_20','o3p_bad_hard')
CAL=('plddt','rna_plddt','plddt_65_75','pde','pae')
METRICS=('mae','bias','ece','positive_bias','negative_bias')
def mean(v):
    a=[t for t in v if t is not None]
    return math.fsum(a)/len(a) if a else None

def component(rows,fn):
    by_target=defaultdict(list);by_component=defaultdict(list)
    for x in rows:
        by_target[(x['component'],x['target'])].append(fn(x))
    for (unit,k),a in by_target.items():by_component[unit].append(mean(a))
    return {k:mean(a) for k,a in by_component.items()}

def delta(a,b):
    return {k:(a[k]-b[k] if a[k] is not None and b[k] is not None else None)for k in a}
def measurements(row,arm):
    z=row['arms'][arm]
    d={'regret':z['regret'],**z['geometry'],**z['quality']}
    for k in CAL:
        for sub in METRICS:
            d['selected_'+k+'_'+sub]=z['calibration'][k].get(sub)
    return d

def contrasts(a):
    out={x+'-'+y:delta(a[x],a[y]) for x,y in PAIRS}
    out['interaction']=delta(out['CP-FP'],out['C-F'])
    return out
def distribution(values,tag):
    a=np.array([v for k,v in sorted(values.items()) if v is not None],np.float64)
    ret=dict(n_components=len(a),missing_components=len(values)-len(a),mean=mean(a))
    if len(a)<2:
        ret.update(ci95=None,reason='insufficient components')
        return ret
    check(np.isfinite(a).all(),'nonfinite component')
    idx=np.random.default_rng(seed('component|'+tag)).integers(len(a),size=(BOOT,len(a)))
    boot=a[idx].mean(1)
    # Conservative bound for each of the six safeguards and the five contrasts
    # within one predeclared budget. No approval follows from internal data.
    q=.05/(len(PROTECTED)*5)
    ret.update(ci95=np.quantile(boot,[.025,.975]).tolist(),
        one_sided_bonferroni=np.quantile(boot,[q,1-q]).tolist(),wins_positive=int((a>0).sum()),
        ties=int((a==0).sum()),wins_negative=int((a<0).sum()))
    return ret

def stratum(rows,tag,intervals):
    check(rows,'empty stratum')
    r=dict(n_targets=len({x['target']for x in rows}),n_components=len({x['component']for x in rows}),
           n_target_seeds=len(rows),candidate_rows=sum(x['S']for x in rows))
    r['oracle']=mean(component(rows,lambda z:z['oracle']).values())
    r['mean_before_selection']=mean(component(rows,lambda z:z['mean']).values())
    stats={(z['target'],z['seed'],a):measurements(z,a) for z in rows for a in ARMS}
    r['arms']={a:dict(top_ties=sum(int(z['arms'][a]['ties_at_top']>1)for z in rows))for a in ARMS}
    r['difference']={}
    def summarize(data):
        return {k:(distribution(v,tag) if intervals else dict(n=sum(u is not None for u in v.values()),mean=mean(v.values())))for k,v in contrasts(data).items()}
    for k in next(iter(stats.values())):
        d={a:component(rows,lambda z:stats[z['target'],z['seed'],a][k])for a in ARMS}
        for a in ARMS:r['arms'][a][k]=dict(mean=mean(d[a].values()),n_components=sum(v is not None for v in d[a].values()))
        for c,s in summarize(d).items():r['difference'].setdefault(c,{})[k]=s
    r['switches']={a+'-'+b:sum(row['arms'][a]['selected']!=row['arms'][b]['selected']for row in rows)for a,b in PAIRS}
    r['all_draws_C_minus_F']={}
    for k in CAL:
        for metric in METRICS:
            d={h:component(rows,lambda z:mean(v[k].get(metric)for v in z['calibration'][h]))for h in ('C','F')}
            diff=delta(d['C'],d['F'])
            r['all_draws_C_minus_F'][k+'_'+metric]=dict(F=mean(d['F'].values()),C=mean(d['C'].values()),
                  contrast=distribution(diff,tag)if intervals else dict(mean=mean(diff.values())))
        r['all_draws_C_minus_F'][k+'_coverage']={h:dict(draws_with_label=sum(v[k]['n']>0 for z in rows for v in z['calibration'][h]),
                labels=sum(v[k]['n'] for z in rows for v in z['calibration'][h]))for h in ('C','F')}
    return r

def report(rows):
    out={'estimator':'equal draw within target for calibration, then seed within target, then equal target within component, then paired component bootstrap',
        'diagnostic_geometry':'all resolved atoms, directed neighbor radius 30 A for nucleotide and 15 A otherwise. Domain pair masks, 0.5/1/2/4 A thresholds. RNA utility if no RNA/protein pairs, otherwise equal RNA and interface.',
        'bins':dict(plddt=list(range(10,100,10)),plddt_65_75=[67.5,70.,72.5],pae_pde=[1,2,4,8,12,16,24,32]),
        'resamples':BOOT,'protected':list(PROTECTED),'status':'Research only. Parent independence unestablished. Scores cannot authorize ranking or teacher replacement.'}
    jobs={}
    for n,t in BUDGETS:
        cohort=[z for z in rows if (z['S'],z['steps'])==(n,t)]
        tag=f'C10_S{n}_{t}'
        ids={(z['target'],z['seed']) for z in cohort}
        check(len(ids)==len(cohort) and ids,'duplicate or missing target')
        jobs[n,t]={ (z['target'],z['seed']):z for z in cohort }
        check(ids==set(jobs[5,200]),'common targets')
        check(all(set(z['arms'])==set(ARMS) and z['draws']==list(range(n)) for z in cohort),'arm coverage')
        out[tag]=dict(global_metrics=stratum(cohort,tag,True),strata={})
        for name,fn in [('RNA',lambda z:z['domain']=='RNA'),('RNP',lambda z:z['domain']=='RNP'),
                        ('MIXED',lambda z:z['domain']=='MIXED'),('L_1_128',lambda z:z['L']<=128),
                        ('L_129_512',lambda z:128<z['L']<=512),('L_over512',lambda z:z['L']>512)]:
            selected=[z for z in cohort if fn(z)]
            out[tag]['strata'][name]=stratum(selected,tag+name,False) if selected else {'n_targets':0,'status':'no evidence'}
    paired={}
    short=jobs[4,20];long=jobs[4,200]
    for key,row in long.items():
        check(row['geometry']==jobs[5,200][key]['geometry'][:4] and row['measures']==jobs[5,200][key]['measures'][:4],'S4 not prefix')
    for a in ARMS:
        paired[a]={}
        for k in ['utility','regret','selected_plddt_mae']:
            diff=component(long.values(),lambda z:measurements(z,a)[k]-measurements(short[z['target'],z['seed']],a)[k])
            paired[a][k]=distribution(diff,'S4paired')
        paired[a]['switches']=sum(z['arms'][a]['selected']!=short[key]['arms'][a]['selected']for key,z in long.items())
    out['S4_200_minus_20_noise_paired']=paired
    return out
