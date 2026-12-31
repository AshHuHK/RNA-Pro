"""Secondary audit of references, BCL2, and the residual 8EYU_A error."""
from tables import *
from scale36 import limit
def run():
    check_process()
    b=read_result(VERSIONS)
    q=[];results=[]
    for k in IDS:
        with np.load(B3/'reference'/(k+'.npz')) as z:x=frozen.atoms(z)
        c=frozen.rings(x,primary(k));ext=frozen.rings(x,extended(k))
        assert c['path_ok'] and ext['path_ok']
        q.append(dict(id=k,main=c['valid'],extended=ext['valid'],path=c['path_ok'],ext_path=ext['path_ok'],
                      longest_A=max(max(pair) for pair in c['dist']),ref_sha=sha(B3/'reference'/(k+'.npz'))))
    for v,s,t,k in product(VERSIONS,(Y,Z),STAGES,IDS):
        r=b[v,k,s,'K2',t]
        results.append(dict(version=v,seed=s,stage=t,id=k,safe=r['safe7_full'],primary_path=r['safe_path_full'],
            Jswap_hits=r['Jswap_hits'],Jswap_path=r['Jswap_path_ok'],Jrev_hits=r['Jrev_hits'],Jrev_path=r['Jrev_path_ok'],
            valid_layers1=[l+1 for l in r['recovered']],chi_error_gt90_positions1=[i+1 for i in r['chi_err_gt90']],
            **limit(r)))
    assert not any(r['Jswap_path'] or r['Jrev_path'] for r in results if r['stage']=='polished')
    w=rows(D/'distance_sensitivity.tsv')
    for s in [Y,Z]:
        expected={k for k in IDS if b['v1',k,s,'K2','polished']['safe_path_full']}
        assert len(expected)==6
        for h in ['3.4','3.5','3.6','3.7','3.8','3.9']:
            current={r['id'] for r in w if r['version']=='v1' and int(r['seed'])==s and r['stage']=='polished' and
                     r['entity']=='K2' and r['upper_A']==h and r['safe_path']=='True'}
            assert current==expected
    scaled=[r for r in rows(D/'scale_limits.tsv') if r['version']=='v1' and r['id'] in {'7Q48','7Q6L'} and
            r['entity']!='K2' and r['stage']=='polished' and r['view']=='main']
    assert len(scaled)==6 and all(int(r['uniform_upper'])==0 for r in scaled)
    out('reference_self',q);out('k2_residuals',results)
    print('Reference controls',sum(r['main'] for r in q),sum(r['extended'] for r in q),'BCL2 neutral controls',len(scaled))
if __name__=='__main__':run()
