"""Exploratory checks after scoring. Do not change any gate, label or input."""
from evaluate import *
from lock import guard
guard(D,'ranking.sha256');guard(D,'methods.sha256')
rs=load(D/'seeds.json')
metals=[];tails=[]
for r in rs:
    k=r['target'];key=Q[k]['ccd']
    x,u,ions=sample(r);y,v=reference(k)
    same=sorted(x.keys()&y.keys())
    z,t=[pts([q[a] for a in same]) for q in (x,y)]
    ca=[(i,"C1'") for i in r['pocket1']]
    f=align(*[pts([w[a] for a in ca]) for w in (x,y)])
    aligned=u[G[key]['perms'][r['perm']]]
    errors=norm(f(aligned)-v)
    assert abs(float(np.sqrt((errors**2).mean()))-r['lrms'])<1.e-4
    pairs=ds(t,v)<6.
    supported=pairs.any(axis=0)
    rec=dict(id=r['id'],rank=r['rank'],base=r['base'],arm=r['arm'],target=k,seed=r['seed'])
    tails.append(dict(**rec,n_lig=len(v),n_PLI_supported=int(supported.sum()),n_other=int((~supported).sum()),
              PLItotal=int(pairs.sum()),pli=r['pli'],lrms=r['lrms'],supp_rms=float(np.sqrt((errors[supported]**2).mean())),
              other_rms=float(np.sqrt((errors[~supported]**2).mean())) if (~supported).any() else None,
              other_sq_share=float(np.sum(errors[~supported]**2)/np.sum(errors**2))))
    if not len(ions):continue
    refs=mg(k)
    d=ds(f(ions),refs)
    # Same cardinality-first matching as evaluate.py, over modelled Mg only.
    rr,cc=linear_sum_assignment((d>2)*10000+d)
    pairs={int(i):int(j) for i,j in zip(rr,cc) if d[i,j]<=2}
    assert len(pairs)==r['mg_tp2']
    def coord(a,l,w):
        # Pure distance diagnostic to common RNA and ligand O/N sites.
        u1={f'{i}.{h}' for (i,h),v1 in zip(same,norm(a-w)) if h[0] in 'ON' and v1<=2.8}
        u2={'L.'+b for b,e,v2 in zip(G[key]['names'],G[key]['elements'],norm(l-w)) if e in ('O','N') and v2<=2.8}
        return u1|u2, bool(u1 and u2)
    gt=[coord(t,v,w) for w in refs]
    for i,ion in enumerate(ions):
        p,bridge=coord(z,aligned,ion)
        j=pairs.get(i);actual=gt[j][0] if j is not None else set()
        dist=norm(np.concatenate((pts(list(x.values())),u))-ion)
        metals.append(dict(**rec,index=i+1,mg_ref=len(refs),ref2=None if j is None else j+1,
                 distance=float(d[i,j]) if j is not None else None,nearest=float(dist.min()),lt15=bool(dist.min()<1.5),lt20=bool(dist.min()<2),
                 ref_bridges=sum(b for q,b in gt),pred_bridge=bridge,matched_bridge=bool(j is not None and bridge and gt[j][1]),
                 gt_contacts_all=sum(len(q) for q,b in gt),gt_contacts_matching=sorted(actual),pred_contacts=sorted(p),
                 shared=len(p&actual),pred_count=len(p),safe=r['safe']))
for u in [metals,[r for r in metals if r['rank']==1]]:
    print('sites',len(u),'reference',sum(r['mg_ref'] for r in u if r['index']==1),'match <=2',sum(r['ref2'] is not None for r in u),
       'safe match',sum(r['ref2'] is not None and r['safe'] for r in u),'bridge true/pred/matched',sum(r['ref_bridges'] for r in u if r['index']==1),
           sum(r['pred_bridge'] for r in u),sum(r['matched_bridge'] for r in u),'coord true/pred/shared',sum(r['gt_contacts_all'] for r in u if r['index']==1),sum(r['pred_count'] for r in u),sum(r['shared'] for r in u))
out('mg_contacts_posthoc',metals);out('lig_support_posthoc',tails)
