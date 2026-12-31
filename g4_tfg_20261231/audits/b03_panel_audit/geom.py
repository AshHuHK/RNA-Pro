"""Independent structure measurements. Index = label_seq_id - 1. No model or guide imports."""
import math
from itertools import combinations,product
import numpy as np
from scipy.spatial import cKDTree
BASE='N9 C8 N7 C5 C6 O6 N1 C2 N3 C4'.split()
HB=[('N1','O6'),('N2','N7')]
CW={'AU':[('N6','O4'),('N1','N3')],'GC':[('O6','N4'),('N1','N3'),('N2','O2')],'GU':[('O6','N3'),('N1','O2')]}
def atoms(npz,p=0,seq=None):
    x=npz['xyz']; x=x[p] if x.ndim==3 else x
    keys=[(int(i),str(n)) for i,n in zip(npz['token'],npz['atom_name'])]
    assert len(keys)==len(set(keys))==len(x) and x.shape==(len(keys),3) and np.isfinite(x).all()
    if seq is not None:
        assert len(set(npz['chain_id']))==1 and set(npz['token'])==set(range(len(seq)))
        assert all(seq[i]==n for i,n in zip(npz['token'],npz['res_name']))
        assert all(not a.startswith(('H','D')) for _,a in keys)
        for i,s in enumerate(seq):
            expected=set("O5' C5' C4' O4' C3' O3' C2' O2' C1'".split())
            expected.update(dict(A="N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",G="N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
                              U="N1 C2 O2 N3 C4 O4 C5 C6",C="N1 C2 O2 N3 C4 N4 C5 C6")[s].split())
            if i>0:expected.update(('P','OP1','OP2'))
            assert expected<={a for j,a in keys if i==j},('missing heavy atoms',i)
    return dict(zip(keys,x.astype(float)))
def d(x,i,j,u,v):
    if (i,u) not in x or (j,v) not in x: return math.inf
    return float(np.linalg.norm(x[i,u]-x[j,v]))
def points(x,K): return np.array([x[k] for k in K])
def contacts(x,i,j,bonds=HB):return [d(x,i,j,u,v) for u,v in bonds]
def hg(x,i,j):
    return all(2.4<=v<=3.6 for v in contacts(x,i,j))
def edges(q):return list(zip(q,q[1:]+q[:1]))
def rev(q):return [q[0]]+list(q[:0:-1])
def cycles(x,G):
    adj={i:[j for j in G if i!=j and hg(x,i,j)] for i in G}
    return [[i,j,k,l] for i in G for j in adj[i] for k in adj[j] for l in adj[k]
            if len({i,j,k,l})==4 and i in adj[l] and i==min((i,j,k,l),key=str)]
def plane(x,q):
    A=points(x,[(i,a) for i in q for a in BASE])
    _,s,V=np.linalg.svd(A-A.mean(0),full_matrices=False)
    o=points(x,[(i,'O6') for i in q])
    assert s[1]>1.e-6
    return o.mean(0),V[-1],float(s[-1]/np.sqrt(len(A)))
def stack(x,a,b):
    p,u,_=plane(x,a); q,v,_=plane(x,b)
    h=[abs(float((p-q)@n)) for n in (u,v)]
    offset=[float(np.linalg.norm((p-q)-((p-q)@n)*n)) for n in (u,v)]
    tilt=float(np.rad2deg(np.arccos(np.clip(abs(u@v),0,1))))
    return dict(heights=h,offset=offset,tilt=tilt,ok=min(h)>=2.7 and max(h)<=4.1 and max(offset)<=2.5 and tilt<=30)
def rings(x,Q):
    vals=[contacts(x,i,j) for q in Q for i,j in edges(q)]
    h=[all(2.4<=d<=3.6 for d in v) for v in vals]
    pl=[plane(x,q)[2] for q in Q]
    st=[stack(x,a,b) for a,b in zip(Q,Q[1:])]
    complete=[all(h[4*i:4*i+4]) for i in range(len(Q))]
    valid=[c and p<=.65 for c,p in zip(complete,pl)]
    straight=all(np.linalg.norm(plane(x,a)[0]-plane(x,b)[0])>=5.0 for i,a in enumerate(Q) for b in Q[i+2:])
    return dict(hits=sum(h),n_edge=len(h),edge_recall=sum(h)/len(h),complete=sum(complete),valid=sum(valid),
                n_ring=len(Q),ring_recall=sum(valid)/len(Q),plane=pl,stacks=st,
                path_ok=all(valid) and all(r['ok'] for r in st) and straight,dist=vals)
def cww(x,seq,obs):
    pairs=[]
    for i,j in combinations(sorted(obs),2):
        key=seq[i]+seq[j]
        if j-i<4:continue
        if key not in CW and key[::-1] not in CW:continue
        a,b=(i,j) if key in CW else (j,i)
        if 8.5<=d(x,i,j,"C1'","C1'")<=12.0 and sum(2.4<=z<=3.6 for z in contacts(x,a,b,CW[seq[a]+seq[b]]))>=2:
            pairs.append([i,j])
    return pairs
def safety(x,L):
    keys=list(x)
    K=cKDTree(points(x,keys))
    clashes=[]
    for a,b in sorted(K.query_pairs(2.0)):
        (i,u),(j,v)=keys[a],keys[b]
        if i==j or (j==i+1 and u=="O3'" and v=='P') or (i==j+1 and v=="O3'" and u=='P'): continue
        dij=d(x,i,j,u,v)
        if dij<2:clashes.append([dij,i,u,j,v])
    links=[d(x,i,i+1,"O3'",'P') for i in range(L-1)]
    good=[z for z in links if np.isfinite(z)]
    return dict(lt15=sum(z[0]<1.5 for z in clashes),lt20=len(clashes),clash_min=min(clashes,default=None),nlink=len(good),
                missing_link=L-1-len(good),break_gt2=sum(z>2 for z in good),short_lt13=sum(z<1.3 for z in good),
                out152_170=sum(not 1.52<=z<=1.70 for z in good),min_link=min(good),max_link=max(good))
def fit(X,Y,w):
    w=w/w.sum()
    a,b=w@X,w@Y
    u,_,v=np.linalg.svd(((X-a)*w[:,None]).T@(Y-b))
    R=(u*[1,1,np.linalg.det(u@v)])@v
    return np.sum(((X-a)@R+b-Y)**2,axis=1)
def rms(x,y,K):
    return float(np.sqrt(fit(points(x,K),points(y,K),np.ones(len(K))).mean()))
def tmfixed(x,y,K):
    # RNA C3' scale from USalign param_set.h. Fixed sequence mapping, multi-start IRLS.
    X,Y=points(x,K),points(y,K)
    L=len(K)
    scale=next((ds for n,ds in [(11,.3),(15,.4),(19,.5),(23,.6),(29,.7)] if L<=n),.6*np.sqrt(L-.5)-2.5)
    best=0.
    for seg in {L,max(4,L//2),max(4,L//4),4}:
        for start in range(0,L-seg+1,max(1,seg//3)):
            w=np.zeros(L);w[start:start+seg]=1.
            last=-1.
            for _ in range(25):
                f=1/(1+fit(X,Y,w)/scale**2)
                score=float(f.mean()); best=max(best,score)
                if abs(score-last)<1e-9:break
                last=score; w=f*f
    return best
def lddt(x,y,K):
    X,Y=points(x,K),points(y,K)
    i,j=cKDTree(Y).query_pairs(30,output_type='ndarray').T
    idx=np.array([k[0] for k in K])
    a,b=np.linalg.norm(X[i]-X[j],axis=1),np.linalg.norm(Y[i]-Y[j],axis=1)
    z=abs(a-b)
    return {f'lddt{R}':float(np.mean([np.mean(z[(idx[i]!=idx[j])&(b<R)]<t) for t in (.5,1,2,4)])) for R in (15,30)}
