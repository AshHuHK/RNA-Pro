"""All primary comparisons use pre-polish confidence ranks or fixed seed-paired contrasts."""
from audit_pose import *
from statistics import mean
D=X/'tables'
ABR={NO:'native',EDGE:'2D',SHUF:'J2D',COMP:'compress',FOOT:'pocket',WRONG:'Jpocket',RELAX:'relaxed'}
sums='geo2 safe valid valid4 valid_narrow valid_plus pb_pass stereo_ok full15 full20 rr15 rr20 rl15 rl20 ll15 ll20 missing_link break_link short_link outside_narrow bond_bad tetra_fail sugar1 sugar2 sugar3 sugar4 lig_chiral_fail lig_ez_fail probe_clashes rl_floor_bad rr205 ll205'.split()
avg='lrms lrms_chain c1 pocket_c1 pli lddt30 ligand_contact_f1 clashscore probe_worst cww_f1 nc17_f1'.split()
def stats(rows):
    res=dict(n=len(rows),**{x:sum(q[x] for q in rows) for x in sums})
    for tag in avg:
        a=[q[tag] for q in rows if q[tag]!=None];res[tag]=mean(a) if a else None
    res.update(unsafe_narrow=sum(q['outside_narrow']>0 for q in rows),skip=sum(q['skip'] for q in rows),rolled=sum(q['rollback'] for q in rows),
               moved=sum(not q['skip'] and not q['rollback'] for q in rows),poses20=sum(bool(q['full20']) for q in rows))
    return res
def pair(row,ref):
    assert row['target']==ref['target'] and row['base']==ref['base']
    def worse(k):return row[k]>ref[k]
    changes={'new_'+k:int(row[k]>0 and ref[k]==0) for k in 'full15 full20 short_link missing_link break_link tetra_fail bond_bad lig_chiral_fail lig_ez_fail'.split()}
    changes['new_pb_fail']=int(ref['pb_pass'] and not row['pb_pass'])
    adverse=[k for k,v in changes.items() if v]
    c1=row['c1']-ref['c1'];dl=row['lddt30']-ref['lddt30']
    return dict(target=row['target'],family=row['family'],seed=row['seed'],refseed=ref['seed'],
       net=int(row['valid'])-int(ref['valid']),loss=ref['valid'] and not row['valid'],win=row['valid'] and not ref['valid'],
       safe_loss=ref['safe'] and not row['safe'],severe=bool(adverse),failures=adverse,
       net_geo=int(row['geo2'])-int(ref['geo2']),net_narrow=int(row['valid_narrow'])-int(ref['valid_narrow']),
       net_plus=int(row['valid_plus'])-int(ref['valid_plus']),c1_alarm=c1>=2,lddt_alarm=dl<=-.1,
       **{'d_'+k:row[k]-ref[k] for k in avg if row[k]!=None and ref[k]!=None})
def summarize(items):
    family=sorted(set(r['family'] for r in items));assert len(family)==len(set(q['target'] for q in items))
    metrics='net net_geo net_narrow net_plus d_pli d_lddt30 d_lrms d_c1 d_pocket_c1 d_clashscore d_ligand_contact_f1 d_cww_f1 d_nc17_f1'.split()
    out=dict(n=len(items),families=len(family),wins=sum(i['win'] for i in items),losses=sum(i['loss'] for i in items),
      gained_families=len(set(q['family'] for q in items if q['win'])),safe_loss=sum(i['safe_loss'] for i in items),
      severe=sum(i['severe'] for i in items),c1_alarm=sum(i['c1_alarm'] for i in items),lddt_alarm=sum(i['lddt_alarm'] for i in items))
    for k in metrics:
        groups=[[r[k] for r in items if r['family']==f and k in r] for f in family]
        values=[mean(g) for g in groups if g]
        out[k]=sum(values) if k.startswith('net') else mean(values) if values else None
    return out
def main():
    z=load(X/'poses.json');D.mkdir()
    d4=[];arm=[];contrasts=[];detail=[];jack=[];red=[]
    def add(rows,meta,summary):
        summary.append(dict(**meta,**summarize(rows)))
        for r in rows:detail.append(dict(**meta,**r))
        if len(rows)>1:
            for omit in sorted(set(r['target'] for r in rows)):
                jack.append(dict(**meta,omit=omit,**summarize([t for t in rows if t['target']!=omit])))
        red.extend([dict(**meta,**r) for r in rows if r['severe'] or r['safe_loss'] or r['c1_alarm'] or r['lddt_alarm']])
    for m in MODELS:
        raw={(r['target'],r['seed']):r for r in z if r['base']==m and r['arm']==NO and r['state']=='raw'}
        assert len(raw)==24
        for state in STATES:
            for rule in ['top1','no8U5J','all','no7TD7']:
                s=[r for r in z if r['base']==m and r['arm']==NO and r['state']==state and (rule=='all' or r['rank']==1)
                   and not (rule.startswith('no') and rule[2:]==r['target'])]
                meta=dict(scope='D4',model=m,method='polish',baseline='raw',state=state,selection=rule)
                arm.append(dict(**meta,**stats(s)))
                paired=[pair(r,raw[r['target'],r['seed']]) for r in s]
                add(paired,meta,d4)
                if rule=='top1':
                    print('D4',m,state,stats(s)['valid'],stats(s)['valid_narrow'],'wins',[p['target'] for p in paired if p['win']],'dPLI',round(d4[-1]['d_pli'],6),'severe',d4[-1]['severe'])
    for state in STATES:
        for rule in ['top1','fixed','paired']:
            a=[r for r in z if r['base']=='v2' and r['target'] in TYPEA and r['state']==state and
               (rule=='paired' or r['rank' if rule=='top1' else 'w0_rank']==1)]
            for method in [NO,EDGE,SHUF,COMP,FOOT,WRONG,RELAX]:
                s=[q for q in a if q['arm']==method]
                meta=dict(scope='Oracle',model='v2',method=ABR[method],baseline='',state=state,selection=rule)
                arm.append(dict(**meta,**stats(s)))
            for method,baseline in [(EDGE,NO),(EDGE,SHUF),(EDGE,COMP),(FOOT,NO),(FOOT,WRONG),(FOOT,RELAX),(FOOT,COMP)]:
                key=lambda r:(r['target'],r['seed'] if rule!='top1' else 0)
                m={key(r):r for r in a if r['arm']==method};b={key(r):r for r in a if r['arm']==baseline}
                joined=[pair(m[k],b[k]) for k in sorted(set(m)&set(b))]
                meta=dict(scope='Oracle',model='v2',method=ABR[method],baseline=ABR[baseline],state=state,selection=rule)
                add(joined,meta,contrasts)
                if rule=='top1' and state=='with_rollback':
                    q=contrasts[-1]
                    print('Oracle',ABR[method],ABR[baseline],q['n'],'net',q['net'],'dPLI',round(q['d_pli'],5),'d30',round(q['d_lddt30'],5),'severe',q['severe'])
    table(D/'arms.tsv',arm);table(D/'d4.tsv',d4);table(D/'contrasts.tsv',contrasts)
    table(D/'detail.tsv',detail);table(D/'omit_family.tsv',jack);write(D/'alarms.json',red)
    sel=[r for r in z if r['rank']==1 and r['state']=='with_rollback']
    table(D/'top1.tsv',sel)
    write(D/'summary.json',dict(arms=arm,d4=d4,oracle=contrasts))
if __name__=='__main__':main()
