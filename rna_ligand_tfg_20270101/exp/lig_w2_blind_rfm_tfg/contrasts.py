"""Unblinded analysis, must only run after rank freeze. No selection."""
import csv
from collections import defaultdict
from statistics import mean
from audit_states import audit, D,load,key,out,metrics,counts,states,stats,sha
A='Blind_RFM_PurePre21_TFG'
SH='J_2D_shuf'
CO='NonSpec_Compress'
NF='NoForce'
def role(name):
    return {NF:'NoForce',A:'RFM',SH:'Shuf',CO:'Compress'}[name]
def read(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def group(data,fields):
    g=defaultdict(list)
    for q in data:g[tuple(q[k] for k in fields)].append(q)
    return g
def average(rows,k):
    a=[r[k] for r in rows if r.get(k)!=None]
    return mean(a) if a else None
def DELTA(x,y,k):
    if x[k] is None or y[k] is None:return None
    return y[k]-x[k]
def paired(x,y):
    assert (x['target'],x['state'],x['family'])==(y['target'],y['state'],y['family'])
    faults='full15 full20 lig_chiral_fail lig_ez_fail tetra_fail short_link break_link bond_bad'.split()
    return dict(target=y['target'],family=y['family'],state=y['state'],seed=y['seed'],control_seed=x['seed'],
        method=role(y['arm']),control=role(x['arm']),valid=int(y['valid']),base_valid=int(x['valid']),
        **{'d_'+k:DELTA(x,y,k) for k in counts+metrics},
        new_fault=any(y[k]>x[k] for k in faults),lost_safe=x['safe'] and not y['safe'],
        new_pb=x['pb_pass'] and not y['pb_pass'],
        RNA_alert=(y['c1']-x['c1']>=2. or y['lddt30']-x['lddt30']<=-.10),
        paired_win=y['lrms']<x['lrms'],pli_win=y['pli']>x['pli'])
def collapse(rows):
    rr=group(rows,['family'])
    # Equal weight per target/family. Seeds are not independent units.
    assert {len(a) for a in rr.values()} in ({3},{1})
    deltas=['d_'+k for k in counts+metrics]
    binary=['new_fault','lost_safe','new_pb','RNA_alert','paired_win','pli_win']
    return dict(n=len(rows),nfam=len(rr),valid=sum(q['valid'] for q in rows),
                base_valid=sum(q['base_valid'] for q in rows),
                **{k:average([dict(v=average(a,k)) for a in rr.values()],'v') for k in deltas},
                **{k:sum(q[k] for q in rows) for k in binary})
def main():
    for line in (D/'ranks.sha256').read_text().splitlines():
        h,p=line.split('  ',1);assert sha(D/p)==h
    ranks={(r['target'],r['seed'],r['arm']):r for r in read(D/'ranks.tsv')}
    data=load(D/'eval/all/poses.json')
    assert len(data)==144
    out(D/'checks_all/decision_audit.tsv',audit(data))
    z=[]
    for r in data:
        m,k,s,a=key(r)
        if m!='v2' or (k,s,a) not in ranks:continue
        q=ranks[k,s,a]
        assert int(q['w0_rank'])==r['w0_rank'] and q['tape_sha']==r['expected_tape_sha']
        if r['state']=='raw':assert r['pose_sha']==q['raw_sha']
        z.append(dict(**r,own_rank=int(q['rank']),own_score=float(q['score']),role=role(a)))
    assert len(z)==144
    comparisons=[];effects=[];level=[];loo=[];arms=[];top=[]
    for selection in ['paired','fixed_W0','own']:
        subset=[r for r in z if selection=='paired' or (selection=='fixed_W0' and r['w0_rank']==1)
                or (selection=='own' and r['own_rank']==1)]
        assert len(subset)==(144 if selection=='paired' else 48)
        if selection=='own':
            top=[{k:r[k] for k in ('target','family','seed','role','state','own_rank','w0_rank','own_score',*counts,*metrics)} for r in subset]
        for (state,name),items in group(subset,['state','role']).items():
            for target in ['all']+sorted({q['target'] for q in items}):
                sample=[q for q in items if target in ('all',q['target'])]
                arms.append(dict(selection=selection,state=state,role=name,target=target,**stats(sample)))
        view={(q['target'],q['seed'] if selection=='paired' else 0,q['state'],q['arm']):q for q in subset}
        for (k,s,t,a),q in view.items():
            if a==NF:continue
            refs=[NF]
            if a==A:refs.extend((SH,CO))
            for arm in refs:
                u=view[k,s,t,arm]
                comparisons.append(dict(selection=selection,**paired(u,q)))
    for (sel,state,method,control),items in group(comparisons,['selection','state','method','control']).items():
        spec=dict(selection=sel,state=state,method=method,control=control)
        effects.append(dict(**spec,**collapse(items)))
        for target in sorted({r['target'] for r in items}):
            sub=[r for r in items if r['target']==target]
            level.append(dict(**spec,target=target,family=sub[0]['family'],**collapse(sub)))
            other=[r for r in items if r['target']!=target]
            if other:loo.append(dict(**spec,excluded=target,**collapse(other)))
    root=D/'checks_all'
    out(root/'arms.tsv',arms);out(root/'paired.tsv',comparisons)
    out(root/'effects.tsv',effects);out(root/'per_family.tsv',level);out(root/'sensitivity.tsv',loo)
    out(root/'own_top1.tsv',top)
    alerts=[q for q in comparisons if q['RNA_alert']]
    if alerts:out(root/'RNA_alerts.tsv',alerts)
    diagnoses=[]
    for t in states:
        for ref in ('NoForce','Shuf','Compress'):
            trials=[r for r in comparisons if r['state']==t and r['selection']=='own' and r['method']=='RFM' and r['control']==ref]
            assert len(trials)==len({r['family'] for r in trials})==4
            ref9=next(r for r in trials if r['target']=='9BZC')
            ok=sum(r['d_valid'] for r in trials)>=2 and mean(r['d_pli'] for r in trials)>=.02 and mean(r['d_lddt30'] for r in trials)>=-.01
            clean=not any(r['new_fault'] or r['new_pb'] or r['lost_safe'] or r['RNA_alert'] for r in trials)
            diagnoses.append(dict(state=t,control=ref,net_valid=sum(r['d_valid'] for r in trials),
                         d_pli=mean(r['d_pli'] for r in trials),d_lddt30=mean(r['d_lddt30'] for r in trials),
                         safety_clean=clean,guard_9BZC=ref9['valid'],meets=bool(ok and clean and ref9['valid'])))
    out(root/'gates.tsv',diagnoses)
    print('alerts',len(alerts),'all comparisons',len(comparisons))
    for a in arms:
        if a['target']=='all' and a['selection']=='paired' and a['state']!='fixed_budget':
            print(*(str(round(a[k],5)) if isinstance(a[k],float) else a[k] for k in 'state role n valid geo2 geo4 safe pb_pass full20 lrms pocket_c1 pli lddt30 cww_f1 nc17_f1'.split()))
    print('primary effects')
    for q in effects:
        if q['method']=='RFM' and q['selection'] in ('paired','own') and q['state']=='with_rollback':
            print(*(str(round(q[k],5)) if isinstance(q[k],float) else q[k] for k in 'selection method control n valid base_valid d_lrms d_pocket_c1 d_pli d_lddt30 d_nc17_f1 new_fault lost_safe RNA_alert'.split()))
if __name__=='__main__':main()
