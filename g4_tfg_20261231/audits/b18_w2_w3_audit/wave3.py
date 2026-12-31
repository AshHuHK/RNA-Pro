"""Full-sequence control readout. All chain copies are evaluated; no training or inference."""
from common18 import *
def f1(a,b):
    a,b=map(lambda q:{tuple(v) for v in q},(a,b))
    return 2*len(a&b)/(len(a)+len(b)) if a or b else 1.
def comparison(z):
    references=load(D/'references/index.json')
    seq=W3[z['id']]
    with np.load(T/z['source']) as b:x=frozen.atoms(b,0,seq)
    rows=[]
    for k,r in references.items():
        if r['rep']!=z['id']:continue
        assert seq==r['sequence']
        with np.load(D/'references'/(k+'.npz')) as data:y=frozen.atoms(data)
        common=sorted(set(x)&set(y));keys=[v for v in common if v[1]=="C1'"]
        assert len(keys)==r['n_c1']
        ld=frozen.lddt(x,y,common)
        pred=frozen.cww(x,seq,r['observed'])
        row={f:r[f] for f in ['rep','id','panel','ordinal1','cluster','length','n_c1','n_observed','missing_c1','n_G']}
        row.update({f:z[f] for f in ['entity','stage','safe7_full','lt15','lt20','ion_lt15','ion_lt20','full_lt15','full_lt20','short_lt13','break_gt2','missing_link','out152_170','c1_wrong','outliers','gg','cycles','valid_rings','paths','probe_clashes','clashscore','probe_worst','min_link','max_link','tape','ref_tape','pred_sha']})
        row.update(representative=k==r['rep'],common_atoms=len(common),rms_C1=frozen.rms(x,y,keys),**ld,
            ref_gg=r['gg'],ref_cycles=r['cycles'],ref_paths=r['paths'],ref_cww=r['n_cww'],pred_cww=len(pred),cww_pred=pred,
            cww_f1=f1(pred,r['cww']),geo_f1=f1(pred,r['cww_geo']),reference_self=f1(r['cww_geo'],r['cww']))
        rows.append(row)
    assert rows
    return rows
def report(rows):
    assert len(rows)==76
    out=[];groups=[];table_by_id={(z['id'],z['stage'],z['entity']):z for z in rows}
    assert len(table_by_id)==76
    for a in rows:
        if a['entity']!='RNA':continue
        b=table_by_id[a['id'],a['stage'],'K2']
        assert a['tape']==a['ref_tape']==b['ref_tape']
        row={v:a[v] for v in ['panel','id','rep','representative','cluster','ordinal1','length','n_c1','stage']}
        for key in ['cww_f1','geo_f1','lddt30','rms_C1','clashscore','gg','cycles','valid_rings','paths']:
            row.update({key+'_RNA':a[key],key+'_K2':b[key],'delta_'+key:b[key]-a[key]})
        row.update(flag_f1=row['delta_cww_f1']<=-.1,flag_lddt=row['delta_lddt30']<=-.1,
                   flag_rms=row['delta_rms_C1']>=2.,new_path=b['paths']>0 and not a['paths'])
        row['alert']=any(row[t] for t in ('flag_f1','flag_lddt','flag_rms','new_path'))
        out.append(row)
    for t in STAGES:
        for panel,expected in [('Pre21',(10,13,9)),('Post21',(3,6,3))]:
            for unit,num in zip(('unique','copies'),expected[:2]):
                eligible=lambda u:u['panel']==panel and u['stage']==t and (unit=='copies' or u['representative'])
                pairs=[r for r in out if eligible(r)]
                assert len(pairs)==num and len({r['cluster'] for r in pairs})==expected[-1]
                for e in BASE:
                    z=[r for r in rows if r['entity']==e and eligible(r)]
                    assert len(z)==num
                    v=dict(panel=panel,stage=t,unit=unit,entity=e,n=num,clusters=expected[-1])
                    for key in ('safe7_full','full_lt15','full_lt20','ion_lt15','ion_lt20','short_lt13','break_gt2','missing_link','out152_170','c1_wrong','outliers','gg','cycles','valid_rings','paths','ref_gg','ref_cycles','ref_paths'):
                        v[key]=sum(r[key] for r in z)
                    v.update(has_gg=sum(bool(r['gg']) for r in z),has_cycle=sum(bool(r['cycles']) for r in z),
                         has_ring=sum(bool(r['valid_rings']) for r in z),has_path=sum(bool(r['paths']) for r in z),
                         probe_positive=sum(r['probe_clashes']>0 for r in z))
                    for key in ('cww_f1','geo_f1','lddt30','rms_C1','clashscore'):
                        v[key]=mean(r[key] for r in z)
                        v['median_'+key]=median(r[key] for r in z)
                        v['median_delta_'+key]=median(r['delta_'+key] for r in pairs)
                        v['worse_'+key]=sum((r['delta_'+key]>0 if key in ('rms_C1','clashscore') else r['delta_'+key]<0) for r in pairs)
                    groups.append(v)
    output('negative_chains',rows);output('negative_deltas',out);output('negative_groups',groups)
    print('negative flags',[(r['id'],r['panel']) for r in out if r['stage']=='polished' and r['alert']])
if __name__=='__main__':
    data=[v for v in load(D/'endpoints.json') if v['phase']=='negative']
    with ProcessPoolExecutor(max_workers=3) as pool:report([q for a in pool.map(comparison,data) for q in a])
