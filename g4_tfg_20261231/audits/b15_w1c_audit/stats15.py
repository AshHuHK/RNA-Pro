"""Exact paired statistics. One target, five fixed validation seeds. No pooling or seed selection."""
from common15 import *
from itertools import product
VR='safe_valid_full';PA='safe_path_full';ER='ext_safe_valid_full';EP='ext_safe_path_full'
METRICS=(VR,PA,ER,EP,'hits','ext_hits','dropped','injected','shared','Jswap_hits','Jrev_hits','rms_core_AA','clashscore','rg','rg_core','lddt30')
SIGNS={k:-1 if k in ('rms_core_AA','clashscore') else 1 for k in METRICS}
IDS_COLS='queue target_group id family seed entity arm eff_amp stage'.split()
SAFETY='lt15 lt20 full_lt15 full_lt20 ion_lt15 ion_lt20 missing_link break_gt2 short_lt13 c1_wrong outliers safe7_full probe_clashes'.split()
SCORES='n_ring n_edge hits valid path_ok safe_valid_full safe_path_full ext_n_ring ext_n_edge ext_hits ext_valid ext_safe_valid_full ext_safe_path_full'.split()
REPORT=IDS_COLS+SCORES+SAFETY+('clashscore probe_worst ion_pair min_ion_RNA rms_core_AA rms_C1 lddt30 tm_C3_fixed n_cww cww_f1 rg rg_core shared dropped injected Jswap_hits Jrev_hits Jswap_valid Jrev_valid ranking_score plddt vjps updates late n_floor n_capped n_nonzero n_under masked_planes planes assignment_ties n_rejected backtracks n_bad_tails peak_tail_move min_link max_link out152_170 tape ref_tape restart_sha oracle pred_sha source').split()
def idx(rs):
    vals={(r['id'],r['seed'],r['stage'],r['entity']+'_'+r['arm']):r for r in rs}
    assert len(vals)==len(rs)
    return lambda k,s,t,v:vals[k,s,t,v]
def stats(x):
    n=len(x);obs=math.fsum(x)
    null=[math.fsum(a*b for a,b in zip(sign,x)) for sign in product((1,-1),repeat=n)]
    return dict(n=n,deltas=x,total=obs,mean=obs/n,median=median(x),wins=sum(v>0 for v in x),losses=sum(v<0 for v in x),
                ties=x.count(0),p_greater=sum(u>=obs for u in null)/len(null),p_two=sum(abs(u)>=abs(obs) for u in null)/len(null))
def holm(vals):
    a={};floor=0.
    for i,(k,p) in enumerate(sorted(vals.items(),key=lambda item:item[1])):
        floor=max(floor,min(1.,p*(len(vals)-i)));a[k]=floor
    return a
def paired(rows):
    assert len({r['ref_tape'] for r in rows})==1
    assert len({r['tape'] for r in rows if r['entity']!='RNA'})<=1
    assert len({r['restart_sha'] for r in rows if r['restart']})<=1
    assert len({(r['id'],r['seed'],r['stage']) for r in rows})==1
def delta(rows):
    paired(rows)
    assert len(rows) in (2,4)
    return {k:SIGNS[k]*math.fsum(a*float(v[k]) for a,v in zip((1,-1,-1,1),rows)) for k in METRICS}
def aggregate(q):
    assert len({r['stage'] for r in q})==1
    result=dict(n=len(q))
    for key in SCORES+SAFETY+['dropped','injected','shared','Jrev_hits','Jswap_hits','out152_170']:
        result[key]=sum(r[key] for r in q)
    for key in ['clashscore','rms_core_AA','rms_C1','rg','rg_core','lddt30','ranking_score']:
        result[key]=mean(r[key] for r in q)
    result.update(probe_positive=sum(r['probe_clashes']>0 for r in q),n_floor=sum(r.get('n_floor',0) for r in q),
                  vjps=sum(r['vjps'] for r in q),n_capped=sum(r.get('n_capped',0) for r in q))
    return result
K,L,A='K2_','LI2_','RNA_'
FACTOR={
    'K2_v_RNA':(K+Z,A+Z),'LI2_v_RNA':(L+Z,A+Z),'K2_v_LI2':(K+Z,L+Z),
    'Hog_RNA':(A+G,A+Z),'Hog_K2':(K+G,K+Z),'Hog_LI2':(L+G,L+Z),
    'Coord_K2':(K+C,K+Z),'Coord_LI2':(L+C,L+Z),
    'CoordHog_K2':(K+H,K+Z),'CoordHog_LI2':(L+H,L+Z),
    'Coord_given_Hog_K2':(K+H,K+G),'Coord_given_Hog_LI2':(L+H,L+G),
    'Hog_given_Coord_K2':(K+H,K+C),'Hog_given_Coord_LI2':(L+H,L+C),
    'K2_v_RNA_x_Hog':(K+G,K+Z,A+G,A+Z),'LI2_v_RNA_x_Hog':(L+G,L+Z,A+G,A+Z),
    'K2_v_LI2_x_Hog':(K+G,K+Z,L+G,L+Z),'K2_v_LI2_x_Coord_given_Hog':(K+H,K+G,L+H,L+G),
    'K2_v_LI2_x_Coord_no_Hog':(K+C,K+Z,L+C,L+Z),'K2_Coord_x_Hog':(K+H,K+G,K+C,K+Z),
    'LI2_Coord_x_Hog':(L+H,L+G,L+C,L+Z),'CoordTwoStage_v_CoordHog':(K+S,K+H),
    'RNA_TwoStage_v_Hog':(A+TWO,A+G)}
def fac(rs,get):
    tot=[];ind=[];summary=[];checks=[];gates=[]
    for t in STAGES:
        req=[r for r in rs if r['target_group']=='new5' and r['stage']==t]
        assert len(req)==90
        for key in sorted({r['entity']+'_'+r['arm'] for r in req}):
            rows=[get(PRIMARY,s,t,key) for s in NEW]
            tot.append(dict(stage=t,arm=key,queue=rows[0]['queue'],ring_by_seed=[x[VR] for x in rows],
                            path_by_seed=[int(x[PA]) for x in rows],**aggregate(rows)))
        for name,arms in FACTOR.items():
            reps=[]
            for s in NEW:
                row=delta([get(PRIMARY,s,t,v) for v in arms])
                reps.append(row)
                ind.append(dict(stage=t,id=PRIMARY,seed=s,contrast=name,cells=arms,**row))
            for key in METRICS:
                summary.append(dict(stage=t,contrast=name,metric=key,scale=SIGNS[key],cells=arms,**stats([r[key] for r in reps])))
        tests={}
        for m in (H,S):
            v=[get(PRIMARY,s,t,K+m) for s in NEW]
            ctrl=[K+Z,A+G,L+H,K+js[0]+m,K+js[1]+m]
            out=[]
            for c in ctrl:
                ref=[get(PRIMARY,s,t,c) for s in NEW]
                q=[delta([u,w]) for u,w in zip(v,ref)]
                for k in METRICS:
                    u=dict(stage=t,arm=m,control=c,metric=k,scale=SIGNS[k],**stats([r[k] for r in q]))
                    checks.append(u)
                    if k==VR:out.append(u)
            n_path=sum(r[PA] for r in v)
            n_ring=sum(r[VR] for r in v)
            assert len(out)==5
            tests[m]=dict(stage=t,arm=m,n=5,paths=n_path,rings=n_ring,ext_paths=sum(r[EP] for r in v),
                paths_pass=n_path>=2,highest_control=max(n_ring-u['total'] for u in out),
                min_delta=min(u['total'] for u in out),beats_all=all(u['total']>0 for u in out),
                nominal=n_path>=2 and all(u['total']>0 for u in out),iut_one=max(u['p_greater'] for u in out),
                iut_two=max(u['p_two'] for u in out),fail_controls=[u['control'] for u in out if u['total']<=0])
        adj=holm({m:v['iut_one'] for m,v in tests.items()})
        for m,q in tests.items():gates.append(dict(**q,iut_one_holm=adj[m],significant=q['nominal'] and adj[m]<=.05))
    for n,x in [('factor',tot),('effects_by_seed',ind),('effects',summary),('controls',checks),('admission',gates)]:output(n,x)
    print('ADMISSION',gates[2:])
def restarts(rs,get):
    details=[];short=[];gains=[]
    for k,s in extras():
        for t in STAGES:
            def row(v):return get(k,s,t,K+v)
            z,f,n,r=[row(v) for v in [Z,S,R,SR]]
            for method,cells in [('without_restart',(f,z)),('with_restart',(r,n)),('restart_only',(n,z)),('restart_under_guide',(r,f)),
                                 ('difference_in_differences',(r,n,f,z))]:
                details.append(dict(id=k,seed=s,stage=t,family=f['family'],contrast=method,**delta(cells)))
            for a,u,ref in [(S,f,z),(SR,r,n)]:
                rev,sw=[row(j+a) for j in js];paired([u,ref,rev,sw])
                dif=delta([u,ref])
                gains.append(dict(id=k,family=u['family'],seed=s,stage=t,arm=a,control=ref['arm'],
                    beats_all=u[VR]>max(ref[VR],rev[VR],sw[VR]),beats_Jrev=u[VR]>rev[VR],beats_Jswap=u[VR]>sw[VR],
                    guide_rings=u[VR],baseline_rings=ref[VR],rev_rings=rev[VR],swap_rings=sw[VR],**dif))
            v=dict(id=k,seed=s,stage=t,family=z['family'])
            for key,arm in zip(['zero','guide','rev','swap','zero_R','guide_R','rev_R','swap_R'],[Z,S,js[0]+S,js[1]+S,R,SR,js[0]+SR,js[1]+SR]):
                x=row(arm)
                for label,field in [('rings',VR),('path',PA),('ext_rings',ER),('edges','hits'),('rms','rms_core_AA')]:v[key+'_'+label]=x[field]
            for name,val in delta([r,n,f,z]).items():v['net_'+name]=val
            short.append(v)
    output('restart_contrasts',details);output('restart',short);output('generalization',gains)
def decoys(rs,get):
    contrasts=[];summary=[]
    for k,s in [(PRIMARY,s) for s in NEW]+list(extras()):
        for t in STAGES:
            for a in ((G,H,S) if s in NEW else (S,SR)):
                x=get(k,s,t,K+a)
                for j in js:
                    y=get(k,s,t,K+j+a)
                    assert x['tape']==y['tape'] and x['restart_sha']==y['restart_sha'] and x['vjps']==y['vjps']
                    diff=delta([x,y])
                    contrasts.append(dict(id=k,family=x['family'],group=x['target_group'],seed=s,stage=t,arm=a,J=j[:-1],
                        Q_rings=x[VR],J_rings=y[VR],Q_path=x[PA],J_path=y[PA],Q_hits=x['hits'],J_hits=y['hits'],
                        Q_dropped=x['dropped'],J_dropped=y['dropped'],Q_injected=x['injected'],J_injected=y['injected'],
                        Q_shared=x['shared'],J_shared=y['shared'],Q_Jhits=x[j+'hits'],J_Jhits=y[j+'hits'],
                        Q_Rg=x['rg'],J_Rg=y['rg'],Q_RgCore=x['rg_core'],J_RgCore=y['rg_core'],**diff))
    assert len(contrasts)==116
    groups=defaultdict(list)
    for r in contrasts:groups[r['id'],r['group'],r['stage'],r['arm'],r['J']].append(r)
    for tag,group in groups.items():
        k,u,t,a,j=tag
        v=dict(id=k,group=u,stage=t,arm=a,J=j,n=len(group))
        for f in ['Q_rings','J_rings','Q_path','J_path','Q_hits','J_hits','Q_dropped','J_dropped','Q_injected','J_injected','Q_shared','J_shared','Q_Jhits','J_Jhits']:
            v[f]=sum(r[f] for r in group)
        v.update(mean_dRg=mean(r['rg'] for r in group),mean_dRgCore=mean(r['rg_core'] for r in group),
                 mean_core_gain=mean(r['rms_core_AA'] for r in group))
        summary.append(v)
    output('decoy_detail',contrasts);output('decoy_summary',summary)
def summary(rs):
    assert len(rs)==292 and len([r for r in rs if r['queue']!='baseline'])==278
    get=idx(rs)
    dump('endpoints',rs);output('endpoints',rs,REPORT)
    safety=[]
    for t in STAGES:
        for q in ['factor','restart','decoys','supplement','baseline','primary134','new139']:
            rows=[r for r in rs if r['stage']==t and (r['queue']==q or (q=='primary134' and r['queue'] in ('factor','decoys','restart')) or (q=='new139' and r['queue']!='baseline'))]
            safety.append(dict(stage=t,queue=q,**aggregate(rows)))
    output('safety',safety)
    fac(rs,get);restarts(rs,get);decoys(rs,get)
if __name__=='__main__':
    assert stats([1,1,1,1,1])['p_two']==.0625 and stats([1,1,1,1,1])['p_greater']==.03125
    assert stats([1,1,0,0,0])['p_greater']==.25 and stats([0]*5)['p_two']==1.
    assert holm({'a':.03125,'b':.2})=={'a':.0625,'b':.2}
    print('PASS exact paired tests')
