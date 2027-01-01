"""Negative control harms relative to NoForce. Keep flagged raw and restored failures in the denominator."""
from summary import *
def measure(z):
    allrows=[]
    for t in STATES:
        for method in ARMS[1:]:
            for choice in ['top1','paired']:
                def get(arm):
                    return {(r['target'],r['seed'] if choice=='paired' else 0):r for r in z
                            if r['arm']==arm and r['state']==t and (choice=='paired' or r['rank']==1)}
                a,b=get(method),get(NO)
                assert len(a)==(4 if choice=='top1' else 12) and a.keys()==b.keys()
                for k in sorted(a):
                    v,w=a[k],b[k];p=pair(v,w)
                    allrows.append(dict(rule=choice,state=t,arm=method,**p,
                        delta_15=v['full15']-w['full15'],delta_20=v['full20']-w['full20'],
                        delta_probe=v['probe_clashes']-w['probe_clashes'],rollback=v['rollback'],no_rollback=w['rollback']))
    assert len(allrows)==144
    return allrows
if __name__=='__main__':
    z=measure(load(X/'blind_scores.json'));table(X/'negative_controls.tsv',z)
    for a in ARMS[1:]:
        q=[r for r in z if r['rule']=='paired' and r['arm']==a and r['state']=='with_rollback']
        c=[r['d_c1'] for r in q if r['target']=='9BZC']
        print(a,sum(x['c1_alarm'] for x in q),sum(x['lddt_alarm'] for x in q),sum(x['severe'] for x in q),min(c),max(c),
              [(x['target'],x['seed'],x['d_c1'],x['d_lddt30']) for x in q if x['c1_alarm'] or x['lddt_alarm']])
