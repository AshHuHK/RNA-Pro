"""Post-lock failure attribution. These rows are labels for analysis and never decoder inputs."""
from score_oof import D,B,tsv,table,load,keys,canon,json
from collections import Counter
from itertools import product
def relation(q,truth):
    by={frozenset(v):v for v in truth}
    out=[]
    for layer in q:
        x=by.get(frozenset(layer))
        if x is None:out.append('wrong_layer')
        elif canon(layer)==canon(x):out.append('directed')
        elif canon(layer)==canon(x[::-1]):out.append('reversed')
        else:out.append('other_cycle')
    return out
def main():
    index=load(B/'reference/index.json')
    wide={r['id']:json.loads(r['Q']) for r in tsv(B/'extended_reference.tsv')}
    pred=load(D/'oof_candidates.json')
    details=[];agg=[]
    for name in ('main','extended'):
        for k,r in pred.items():
            if not r['fold']:continue
            primary=index[k]['rings0'];truth=wide.get(k,primary) if name=='extended' else primary
            gold=keys(truth);clean=int(index[k]['clean18'])
            for rec in r['candidates']:
                slot=rec['slot'];q=rec['candidate']['rings'];key=keys(q)
                rel=relation(q,truth)
                er=lambda x:{(u,v) for a in x for u,v in zip(a,a[1:]+a[:1])}
                truth_edges=er(truth);offers=er(q)
                details.append(dict(id=k,reference=name,clean18=clean,slot=slot,rule=rec['candidate']['rule'],n_ref=len(truth),n_pred=len(q),
                    n_true_edges=len(truth_edges&offers),n_reversed_edges=len({(v,u) for u,v in truth_edges}&offers),
                    n_true_cycles=rel.count('directed'),n_reverse_cycles=rel.count('reversed'),relations=rel,
                    true_members=len(set(key['members'])&set(gold['members'])),members=int(key['members']==gold['members']),
                    layers=int(key['layers']==gold['layers']),cycles=int(key['cycles']==gold['cycles']),path=int(key['path']==gold['path'])))
    for name,c in product(['main','extended'],[0,1]):
        for k in pred:
            items=[x for x in details if x['id']==k and x['reference']==name and x['clean18']==c]
            if not items:continue
            x=items[0]
            agg.append(dict(id=k,clean18=c,reference=name,n_ref=x['n_ref'],n_candidates=len(items),first_cycles=x['n_true_cycles'],
                max_cycles=max(v['n_true_cycles'] for v in items),first_edges=x['n_true_edges'],max_edges=max(v['n_true_edges'] for v in items),
                fully_correct=[v['slot'] for v in items if v['cycles']],correct_layers=[v['slot'] for v in items if v['layers']],
                reversed_only=[v['slot'] for v in items if v['layers'] and not v['cycles'] and set(v['relations'])<={'reversed','directed'}]))
    assert (len(details),len(agg))==(88,22)
    table(D/'oof_breakdown.tsv',details);table(D/'oof_partial.tsv',agg)
    for name,c in product(['main','extended'],[0,1]):
        a=[r for r in agg if r['reference']==name and (not c or r['clean18'])]
        print(name,'clean' if c else 'all', {f:sum(r[f] for r in a) for f in ('n_ref','first_cycles','max_cycles','first_edges','max_edges')})
if __name__=='__main__':main()
