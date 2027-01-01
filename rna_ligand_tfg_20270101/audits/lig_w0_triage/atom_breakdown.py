"""Per-atom descriptive decomposition, using the frozen full ligand mapping."""
from evaluate import *
rows=[]
for r in load(D/'seeds.json'):
    if r['rank']!=1:continue
    k=r['target'];key=Q[k]['ccd']
    x,u,_=sample(r);y,v=reference(k)
    idx=sorted(x.keys()&y.keys());a,b=[pts([t[z] for z in idx]) for t in [x,y]]
    ca=[(i,"C1'") for i in r['pocket1']]
    f=align(*[pts([q[i] for i in ca]) for q in (x,y)])
    aligned=u[G[key]['perms'][r['perm']]]
    diff=norm(f(aligned)-v);dr=ds(b,v);dp=ds(a,aligned)
    for j,atom in enumerate(G[key]['names']):
        mask=dr[:,j]<6.
        rows.append(dict(id=r['id'],atom=atom,err=float(diff[j]),sq_fraction=float(diff[j]**2/(diff**2).sum()),
             n_ref=int(mask.sum()),weight=int(mask.sum())/r['npli'],pli=lddt(abs(dp[mask,j]-dr[mask,j])) if mask.any() else None))
    z=rows[-len(v):]
    assert abs(sum(u['weight']*(u['pli'] or 0) for u in z)-r['pli'])<1.e-6
    assert abs((sum(u['err']**2 for u in z)/len(z))**.5-r['lrms'])<1.e-4
    if k=='8U5J':
        worst=sorted(z,key=lambda r:r['err'],reverse=True)[:10]
        print(r['id'],round(max(w['err'] for w in z),3),round(sum(w['sq_fraction'] for w in worst),4),round(sum(w['weight'] for w in worst),4),','.join(w['atom'] for w in worst))
out('top1_atom_posthoc',rows)
