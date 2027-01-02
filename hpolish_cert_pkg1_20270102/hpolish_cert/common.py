"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD. Direct-bond only geometry and predicted-coordinate guards."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
TAG='NON_PRODUCTION_RESEARCH · Stage 2 HOLD'
CATS=('rr','rp','pp','other')

def need(ok,reason):
    if not ok:
        raise ValueError(TAG+' | '+reason)

PLANES={'PHE':'CG CE1 CE2 CD1 CZ CD2 CB','TYR':'CG CE1 CE2 CD1 CZ CD2 OH CB',
        'TRP':'CG NE1 CZ3 CD1 CE2 CD2 CE3 CH2 CZ2 CB','HIS':'CG CE1 NE2 CD2 ND1 CB',
        'ARG':'NE NH1 NH2 CZ','ASN':'CB OD1 ND2 CG','ASP':'CB OD1 OD2 CG',
        'GLN':'CG OE1 NE2 CD','GLU':'CG OE1 OE2 CD'}
CHI={'ILE':'CB CA CG1 CG2','THR':'CB CA OG1 CG2'}

def length(v):
    return np.linalg.norm(v,axis=-1)

def dist(x,edges):
    i,j=edges.T
    return length(x[i]-x[j])

def volume(x,quads,height=False):
    a,b,c,d=(x[u] for u in quads.T)
    v=np.cross(b-a,c-a)
    h=(v*(d-a)).sum(axis=1)
    if not height:
        return h
    m=length(v)
    return np.divide(h,m,out=np.zeros_like(h),where=m>1.e-10),m<=1.e-10

def codes(t,e):
    i,j=e.T
    r,p=t['rna'],t['protein']
    return np.select([r[i]&r[j],(r[i]&p[j])|(p[i]&r[j]),p[i]&p[j]],[0,1,2],3)

def graph(t):
    n=len(t['rna'])
    E=t['bonds']
    i,j=E.T
    t['ex']=np.sort(i*n+j)
    need(np.all(i<j) and (np.diff(t['ex'])>0).all() and j.max()<n and i.min()>=0,'bonds')
    names,chain,uid=t['atom_name'],t['chain_id'],t['res_index']
    groups=defaultdict(dict)
    adjacent=defaultdict(list)
    issues=[]
    for a,b in E:
        adjacent[a].append(b)
        adjacent[b].append(a)
    for k in range(n):
        if names[k] in groups[uid[k]]:
            issues.append(['duplicate',k])
        groups[uid[k]][names[k]]=k
    link=(codes(t,E)==0)&(chain[i]==chain[j])&(((names[i]=="O3'")&(names[j]=='P'))|
                                                ((names[j]=="O3'")&(names[i]=='P')))
    t['links']=E[link]
    link_set={tuple(q) for q in t['links']}
    last={}
    quad,sign,pquad,planes=[],[],[],[]
    legal_res={}
    for u,g in groups.items():
        k=next(iter(g.values()))
        kind=t['res_name'][k]
        if t['rna'][k]:
            try:
                c=g["C1'"]
                glyco=[a for a in adjacent[c] if uid[a]==u and names[a] in ('N1','N9')]
                if len(glyco)==1:
                    quad.append([c,g["O4'"],g["C2'"],glyco[0]])
                    sign.append(1)
                else:
                    issues.append(['glyco',u])
                for q in ("C2' C1' C3' O2'","C3' C2' C4' O3'","C4' C3' C5' O4'"):
                    quad.append([g[a] for a in q.split()])
                    sign.append(-1)
                prev=last.get(chain[k])
                if prev is not None and tuple(sorted((prev["O3'"],g['P']))) not in link_set:
                    issues.append(['unlinked',u])
            except KeyError as err:
                issues.append(['missing',u,str(err)])
            last[chain[k]]=g
        else:
            last.pop(chain[k],None)
        if t['protein'][k]:
            sc=[a for a in g.values() if t['legal_sidechain'][a]]
            if sc:
                legal_res[int(u)]=(str(kind),tuple(sorted(names[sc].tolist())))
            try:
                if kind in CHI:
                    pquad.append([g[a] for a in CHI[kind].split()])
                if kind in PLANES:
                    atom=[g[a] for a in PLANES[kind].split()]
                    planes.extend([*atom[:3],a] for a in atom[3:])
            except KeyError as err:
                issues.append(['incomplete_protein',u,str(err)])
    t['sign']=np.asarray(sign)
    for k,q in [('quads',quad),('planes',planes),('protein_quads',pquad)]:
        t[k]=np.asarray(q,dtype=np.int64).reshape(-1,4)
    bc=codes(t,E)
    ss=(bc==2)&(t['element'][i]=='S')&(t['element'][j]=='S')
    lo=np.select([link,bc==0,ss,bc==2],[1.52,1.,1.90,1.10],0.)
    hi=np.select([link,bc==0,ss,bc==2],[1.70,2.,2.20,2.],np.inf)
    t.update(n=n,issues=issues,link=link,bc=bc,lo=lo,hi=hi,legal_res=legal_res)
    return t

def conflicts(t,x):
    heavy=np.flatnonzero(t['heavy'])
    pairs=heavy[cKDTree(x[heavy]).query_pairs(2.,output_type='ndarray')]
    i,j=pairs.T
    d=dist(x,pairs)
    ok=(d<2.)&~np.isin(i*t['n']+j,t['ex'])
    edge=pairs[ok]
    order=np.lexsort((edge[:,1],edge[:,0]))
    edge=edge[order]
    return edge,d[ok][order],codes(t,edge)


def permissions(t,x,conf):
    legal,r,p,u=t['legal_sidechain'],t['rna'],t['protein'],t['res_index']
    caps=np.where(r&t['heavy'],1.48,0.)
    b=t['bonds']
    i,j=b.T
    use=(legal[i]|legal[j])&(u[i]==u[j])&(t['bc']==2)
    okel=np.array([el==name[0] for el,name in zip(t['element'],t['atom_name'])])
    d=dist(x,b)
    bad=use&((d<1.10)|(d>2.)|~okel[i]|~okel[j])
    good=legal&~np.isin(u,u[i[bad]])
    hot=r&t['heavy']&(cKDTree(x[p&t['heavy']]).query(x)[0]<2.10)
    iface=r&t['heavy']&np.isin(u,u[hot])
    a42=good&(cKDTree(x[iface]).query(x)[0]<3.50)
    # Union conflict endpoints at residue resolution. Only permit legal distal sites.
    E=conf[0]
    pp_bad=(t['bc']==2)&((d<t['lo'])|(d>t['hi']))
    active=np.vstack((E,b[pp_bad]))
    adj=defaultdict(set)
    for a,k in u[active].tolist():
        adj[a].add(k)
        adj[k].add(a)
    rem=set(adj)
    blocks=[]
    while rem:
        seed=min(rem)
        queue=[seed]
        comp=set()
        while queue:
            a=queue.pop()
            if a not in comp:
                comp.add(a)
                queue.extend(adj[a]-comp)
        rem-=comp
        blocks.append(sorted(comp))
    sig=t['legal_res']
    sel=sorted(set(adj)&set(sig))
    pool=sorted(set(sig)-set(adj))
    matched={}
    missing=[]
    for a in sel:
        choices=[j for j in pool if sig[j]==sig[a]]
        if not choices:
            missing.append(a)
        else:
            k=choices[0]
            matched[a]=k
            pool.remove(k)
    B=legal&np.isin(u,sel)
    C=legal&np.isin(u,list(matched.values()))
    need(not (B&C).any() and C.sum()<=B.sum() and (bool(missing) or C.sum()==B.sum()),'controls')
    return dict(A=caps,B=caps+.35*B,C=caps+.35*C,D=caps+.35*legal,A42=caps+.3499*a42),dict(
        blocks=blocks,active=sel,matched_pairs=list(matched.items()),deficit=missing,
        B_atoms=int(B.sum()),C_atoms=int(C.sum()),A42_atoms=int(a42.sum()),A42_hot_res=np.unique(u[hot]))

def evaluate(t,raw,x,caps,conf,source):
    need(x.dtype==raw.dtype==np.float32 and np.isfinite(x).all(),'finite f32')
    fixed=caps==0
    bb=t['backbone_cb']
    need(x[fixed].tobytes()==raw[fixed].tobytes() and x[bb].tobytes()==raw[bb].tobytes(),'frozen atoms')
    a,y=raw.astype(np.float64),x.astype(np.float64)
    move=length(y-a)
    need((move<=caps).all(),'radius')
    r,p=t['rna'],t['protein']
    pairs,d,kind=conf
    counts={k:int(v) for k,v in zip(CATS,np.bincount(kind,minlength=4))}
    n=t['n']
    qid=pairs[:,0]*n+pairs[:,1]
    data=dict(**counts,total=len(pairs),severe=int(sum(d<1.5)),min_nonbonded_under_2=float(d.min(initial=2.)),
              edges=[[i,j,d[k],CATS[kind[k]]] for k,(i,j) in enumerate(pairs)],
              rna_conflicts=int(np.count_nonzero(r[pairs].any(axis=1))),
              max_rna=move[r].max(initial=0.),max_side=move[p].max(initial=0.),
              max_bb=move[bb].max(initial=0.),frozen_identical=True,bb_identical=True)
    b=t['bonds']
    link=t['link']
    db=dist(y,b)
    bad=(db<t['lo'])|(db>t['hi'])
    bad_rr=bad&(t['bc']==0)
    bad_pp=bad&(t['bc']==2)
    delta=np.abs(db-dist(a,b))
    tight=t['bc']!=0
    drift_bad=tight&(delta>.045)
    q=t['quads']
    pv=t['protein_quads']
    v,v0=volume(y,q),volume(a,q)
    w,w0=volume(y,pv),volume(a,pv)
    flip=v*v0<0
    pflip=w*w0<0
    qbad=(v*t['sign']<.35)|(v*v0<=0)
    pbad=(np.abs(w)<.35)|(w*w0<=0)
    h,f=volume(y,t['planes'],True)
    h0,f0=volume(a,t['planes'],True)
    plane_bad=f|f0|(abs(h-h0)>.045)
    events=dict(clash=qid,severe=qid[d<1.50],bond=np.flatnonzero(bad),
                wide=np.flatnonzero(link&((db<1.30)|(db>2.))),long25=np.flatnonzero(link&(db>2.5)),
                long30=np.flatnonzero(link&(db>3.)),rna_chi=np.flatnonzero(qbad),
                prot_chi=np.flatnonzero(pbad),plane=np.flatnonzero(plane_bad),
                rna_flip=np.flatnonzero(flip),prot_flip=np.flatnonzero(pflip),
                tight_drift=np.flatnonzero(drift_bad))
    if source is None:
        source=events
    new={k:np.setdiff1d(v,source[k],assume_unique=True) for k,v in events.items()}
    removed={k:np.setdiff1d(source[k],v,assume_unique=True) for k,v in events.items()}
    ok_r=not (data['rna_conflicts'] or bad_rr.any() or qbad.any() or drift_bad.any() or t['issues'])
    ok_p=not (counts['pp'] or bad_pp.any() or pbad.any() or plane_bad.any() or drift_bad.any())
    data.update(rr_bonds_bad=int(bad_rr.sum()),pp_bonds_bad=int(bad_pp.sum()),
                link_bad=int((bad&link).sum()),link_wide=len(events['wide']),
                link_gt25=len(events['long25']),link_gt30=len(events['long30']),
                tight_max=delta[tight].max(initial=0.),planes_max=np.abs(h-h0).max(initial=0.),
                weak_rna=int(qbad.sum()),weak_prot=int(pbad.sum()),plane_bad=int(plane_bad.sum()),
                rna_flips=int(flip.sum()),prot_flips=int(pflip.sum()),PP=bool(ok_p),
                RI=bool(ok_r),G=bool(ok_r and ok_p and not len(pairs)),new=new,removed=removed,
                violation_ids=events,safe=not any(map(len,new.values())))
    return data,events
