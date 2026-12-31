"""Wave 3 control definitions. Performance never pooled across release strata."""
from tables import *
def run():
    check_process()
    b=read_result(['a'])
    rr=[dict(version=r['version'],**chain) for r in b.values() if r['id'] in NEG for chain in r['chains']]
    idx={(z['id'],z['entity'],z['stage']):z for z in rr}
    assert len(idx)==len(rr)==76
    deltas=[];sel=[];metrics=['cww_f1','geo_f1','rms_C1','lddt30','clashscore','gg','cycles','valid_rings','paths']
    for t in STAGES:
        for k in refs:
            a,c=[idx[k,e,t] for e in ('RNA','K2')]
            assert a['ref_tape']==a['tape']==c['ref_tape'] and a['ordinal1']==c['ordinal1']
            assert a['panel']==c['panel']==refs[k]['panel']
            r=dict(stage=t,id=k,rep=a['rep'],representative=a['representative'],panel=a['panel'],cluster=a['cluster'])
            for key in metrics:
                r.update({key+'_RNA':a[key],key+'_K2':c[key],'delta_'+key:c[key]-a[key]})
            r.update(f1_alert=r['delta_cww_f1']<=-.1,lddt_alert=r['delta_lddt30']<=-.1,
                     rms_alert=r['delta_rms_C1']>=2.,new_path=c['paths']>0 and not a['paths'],
                     new_ring=c['valid_rings']>0 and not a['valid_rings'],unsafe=not c['safe7_full'])
            r['alert']=any(r[f] for f in ('f1_alert','lddt_alert','rms_alert','new_path','new_ring'))
            deltas.append(r)
        for panel,counts in [('Pre21',(10,13,9)),('Post21',(3,6,3))]:
            for i,(unit,ks) in enumerate([('unique',NEG),('copies',list(refs))]):
                group=[k for k in ks if refs[k]['panel']==panel]
                assert len(group)==counts[i] and len({refs[k]['cluster'] for k in group})==counts[-1]
                for e in ('RNA','K2'):
                    rs=[idx[k,e,t] for k in group]
                    g=dict(stage=t,panel=panel,unit=unit,entity=e,n=len(group),clusters=counts[-1])
                    for key in metrics[:5]:
                        g[key]=mean(r[key] for r in rs)
                        ds=[z['delta_'+key] for z in deltas if z['stage']==t and z['id'] in group]
                        g['median_delta_'+key]=median(ds)
                        g['worse_'+key]=sum(d>0 if key in ('rms_C1','clashscore') else d<0 for d in ds)
                    for key in metrics[5:]+SAFETY:g[key]=sum(r[key] for r in rs)
                    g.update(false_paths=sum(bool(r['paths']) for r in rs),false_rings=sum(bool(r['valid_rings']) for r in rs),
                          ids_with_alerts=[r['id'] for r in deltas if r['stage']==t and r['id'] in group and r['alert']],
                          unsafe=[r['id'] for r in rs if not r['safe7_full']])
                    sel.append(g)
                    if unit=='unique' and t=='polished':
                        print(panel,e,g['false_paths'],g['false_rings'],*[round(g[key],4) for key in metrics[:5]],g['ids_with_alerts'],g['unsafe'])
    out('negative_chains',rr);out('negative_delta',deltas);out('negative_groups',sel)
if __name__=='__main__':run()
