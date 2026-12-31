"""Post21 only. Keep chain-copy results separate from the three sequence controls."""
from tables import *
def run():
    check_process()
    b=read_result(['v05','v2'])
    rr=[dict(version=r['version'],**chain) for r in b.values() if r['id'] in NEG for chain in r['chains']]
    idx={(z['version'],z['id'],z['entity'],z['stage']):z for z in rr}
    assert len(idx)==len(rr)==48
    deltas=[];sel=[];metrics=['cww_f1','geo_f1','rms_C1','lddt30','clashscore','gg','cycles','valid_rings','paths']
    for v,t in product(['v05','v2'],STAGES):
        for k in refs:
            a,c=[idx[v,k,e,t] for e in ('RNA','K2')]
            assert a['ref_tape']==a['tape']==c['ref_tape'] and a['ordinal1']==c['ordinal1']
            r=dict(version=v,stage=t,id=k,rep=a['rep'],representative=a['representative'])
            for key in metrics:
                r.update({key+'_RNA':a[key],key+'_K2':c[key],'delta_'+key:c[key]-a[key]})
            r.update(f1_alert=r['delta_cww_f1']<=-.1,lddt_alert=r['delta_lddt30']<=-.1,
                     rms_alert=r['delta_rms_C1']>=2.,new_path=c['paths']>0 and not a['paths'])
            r['alert']=any(r[f] for f in ('f1_alert','lddt_alert','rms_alert','new_path'))
            deltas.append(r)
        for unit,group in [('unique',NEG),('copies',list(refs))]:
            for e in ('RNA','K2'):
                rs=[idx[v,k,e,t] for k in group]
                g=dict(version=v,stage=t,unit=unit,entity=e,n=len(group))
                for key in metrics[:5]:g[key]=mean(r[key] for r in rs)
                for key in metrics[5:]+SAFETY:g[key]=sum(r[key] for r in rs)
                g.update(false_paths=sum(bool(r['paths']) for r in rs),false_rings=sum(bool(r['valid_rings']) for r in rs),
                         ids_with_alerts=[r['id'] for r in deltas if r['version']==v and r['stage']==t and r['id'] in group and r['alert']])
                sel.append(g)
                if unit=='unique' and t=='polished':
                    print(v,e,g['false_paths'],g['false_rings'],*[round(g[key],4) for key in metrics[:5]],g['ids_with_alerts'])
    out('negative_chains',rr);out('negative_delta',deltas);out('negative_groups',sel)
if __name__=='__main__':run()
