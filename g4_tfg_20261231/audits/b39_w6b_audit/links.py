"""Rebuild every adjacent O3'-P length from atom labels and verify severe failures."""
from tables import *
def audit(b):
    tail=[];abnormal=[]
    for (v,k,s,e,st),r in b.items():
        q=seq(k);n=len(q);p=T/r['source']
        with np.load(p) as z:
            x=frozen.atoms(z,0,q)
            assert len(set(z['chain_id']))==1
            assert np.all(z['res_id']==z['token']+1)
        d=np.array([np.linalg.norm(x[i,"O3'"]-x[i+1,"P"]) for i in range(n-1)])
        assert np.isfinite(d).all() and len(d)==r['nlink']==n-1
        assert (d<1.3).sum()==r['short_lt13'] and (d>2.).sum()==r['break_gt2']
        assert ((d>1.7)|(d<1.52)).sum()==r['out152_170']
        key=dict(version=v,id=k,seed=s,entity=e,stage=st,safe7_full=r['safe7_full'])
        tail.append(dict(**key,count=n-1,min_link=min(d),max_link=max(d),out152_170=r['out152_170'],
                  missing_link=r['missing_link'],break_gt2=r['break_gt2'],short_lt13=r['short_lt13']))
        for i in np.flatnonzero((d<1.3)|(d>2.)):
            abnormal.append(dict(**key,donor1=q[i]+str(i+1),acceptor1=q[i+1]+str(i+2),distance_A=d[i],
                        O3=x[i,"O3'"].tolist(),P=x[i+1,'P'].tolist(),source=r['source']))
    return tail,abnormal
if __name__=='__main__':
    check_process();a,c=audit(read_result(["a","b","oracle"]))
    out('links',a);out('broken_links',c)
    print(len(a),sum(x['count'] for x in a),'links',len(c),'outliers')
    for z in c:
        if z['stage']=='polished':print(z)
