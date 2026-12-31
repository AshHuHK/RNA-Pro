from validate import *
idx=load(HERE/'reference/index.json')
rows=[]
for k,r in idx.items():
    if r['panel']!='Post21':continue
    x=atoms(np.load(HERE/'reference'/f'{k}.npz'))
    Q=r['rings0']
    possible=[list(canonical(q)) for q in cycles(x,[i for i,s in enumerate(r['seq']) if s=='G']) if canonical(q) not in set(map(canonical,Q))]
    for q in possible:
        good=[]
        for end,U in [('first',[q]+Q),('last',Q+[q])]:
            if rings(x,U)['path_ok']:good.append((end,U))
        assert len(good)==1
        end,U=good[0]
        rows.append(dict(id=k,extra=q,side=end,plane=plane(x,q)[2],h=stack(x,q,Q[0 if end=='first' else -1]),Q=U))
table('extended_reference.tsv',rows)
cs=[]
for k,r in idx.items():
    if r['panel']=='Post2506':continue
    y=atoms(np.load(HERE/'reference'/f'{k}.npz'))
    h=set(map(tuple,cww(y,r['seq'],r['FR3D_observed'])))
    g=set(map(tuple,r['cww0']))
    cs.append(dict(id=k,panel=r['panel'],tp=len(h&g),pred=len(h),gold=len(g),miss=sorted(g-h),extra=sorted(h-g),f1=2*len(h&g)/(len(h)+len(g)) if g else None))
table('cww_self.tsv',cs)
for part in ('Pre21','Post21'):
    rr=[r for r in cs if r['panel']==part and r['gold']]
    print(part,sum(r['tp'] for r in rr),sum(r['pred'] for r in rr),sum(r['gold'] for r in rr))
