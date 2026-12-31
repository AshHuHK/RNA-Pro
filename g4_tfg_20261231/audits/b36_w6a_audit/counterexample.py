"""Post hoc, no trajectory. Reveal a gate failure mode on v2 8U5R_A."""
from scale36 import *
def examples():
    b=read_result(['v2'])
    k='8U5R_A';q=seq(k)
    for s in (Y,Z):
        for e in ents(s):
            r=b['v2',k,s,e,'polished'];x,ions0=coordinates(r)
            limits=next(intervals(r));assert limits['view']=='main'
            for scale in ([1.,.945] if e=='LI2' else [1.]):
                y={key:pos*scale for key,pos in x.items()};ion=ions0*scale
                metrics=frozen.rings(y,primary(k));g=frozen.safety(y,len(q));g.update(bonds.audit(y,q))
                g.update(c1_wrong=sum(frozen.determinant(y,i,c)<=0 for i,c in enumerate(q)),ion_lt15=0,ion_lt20=0)
                if len(ion):
                    a=np.array(list(y.values()));i,j=ion
                    distances=np.r_[np.linalg.norm(a-i,axis=1),np.linalg.norm(a-j,axis=1),np.linalg.norm(i-j)]
                    g.update(ion_lt15=int((distances<1.5).sum()),ion_lt20=int((distances<2).sum()),min_ion_A=min(distances))
                ok=not any(g[z] for z in ('lt15','lt20','ion_lt15','ion_lt20','missing_link','short_lt13','break_gt2','c1_wrong','outliers','missing_intra'))
                probe=allatom.assess_probe(y,q)
                if scale==1.:
                    assert ok==r['safe7_full'] and probe['clashscore']==r['clashscore']
                else:assert ok and metrics['path_ok'] and probe['clashscore']>10.
                assert bool(metrics['path_ok'] and ok)==bool(limits['feasible'] and limits['full_low']<=scale<=limits['full_high'])
                z=dict(id=k,seed=s,entity=e,scale=scale,posthoc=scale!=1.,safe7_full=ok,safe_path=ok and metrics['path_ok'],
                        safe_rings=metrics['valid'] if ok else 0,hits=metrics['hits'],**limit(dict(id=k,dist=metrics['dist'])),
                        lower_factor=limits['full_low'],upper_factor=limits['full_high'],compression_can_close=limits['feasible_by_compression'],
                        **probe,**g,polished_source_sha=r['pred_sha'])
                yield z
if __name__=='__main__':
    check_process()
    data=list(examples());out('counterexample_8U5R',data)
    for r in data:print(*[r[q] for q in ('seed','entity','scale','longest_A','safe7_full','safe_path','clashscore')])
