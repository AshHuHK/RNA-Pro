"""Post hoc geometrical diagnostics only. See PLAN.md for definitions."""
from io_w0 import *
from rdkit.Chem import Lipinski
from rdkit import rdBase
from collections import defaultdict
BONDS=readjson(T/'exp/hp3_w1_dev/pkg_hpolish_rna/hpolish_rna/data/rna.json')['bonds']
def unit(x):
    n=norm(x)
    assert n>1.e-7
    return x/n
def angle(x,y):
    return np.rad2deg(np.arccos(np.clip(np.dot(unit(x),unit(y)),F(-1),F(1))))
def amino(p,a,b):
    axis=unit(p-a);v=b-a;side=unit(v-axis*np.dot(axis,v))
    return [F(.5)*axis+t*np.sqrt(F(.75))*side for t in (1,-1)]
def protons(p,h,target):
    kind,adj=h
    if kind=='OH':
        axis=unit(p-adj[0]);v=target-p;w=v-axis*np.dot(axis,v)
        if norm(w)<1.e-6:return []
        return [p+F(.84)*(axis+np.sqrt(F(8))*unit(w))/F(3)]
    if kind=='NH2':dirs=amino(p,*adj)
    else:
        a,b=[unit(p-q) for q in adj]
        mid=unit(a+b)
        if kind=='NH':dirs=[mid]
        else:
            side=unit(np.cross(a,b))
            dirs=[np.sqrt(F(1/3))*mid+t*np.sqrt(F(2/3))*side for t in (1,-1)]
    return [p+F(.86)*d for d in dirs]
def rna(seq,x):
    d={};a={};rings=[]
    for i,b in enumerate(seq,1):
        atoms={n:p for (j,n),p in x.items() if j==i}
        if not atoms:continue
        graph=defaultdict(list)
        for n,m in BONDS[b]:
            if n in atoms and m in atoms:
                graph[n].append(atoms[m]);graph[m].append(atoms[n])
        if (i-1,"O3'") in x:graph['P'].append(x[i-1,"O3'"])
        if (i+1,'P') in x:graph["O3'"].append(x[i+1,'P'])
        tag=b+str(i)
        for n,p in atoms.items():
            t=tag+'.'+n
            if n.startswith('O') or n in {'A':{'N1','N3','N7'},'C':{'N3'},'G':{'N3','N7'},'U':set()}[b]:
                if graph[n]:a[t]=p,graph[n]
            if n=="O2'" or (i==len(seq) and n=="O3'"):
                if graph[n]:d[t]=p,('OH',graph[n][:1])
            if (b,n) in [('G','N1'),('U','N3')] and len(graph[n])==2:
                d[t]=p,('NH',graph[n])
            am={'C':('N4','C4','N3'),'A':('N6','C6','N1'),'G':('N2','C2','N3')}.get(b)
            if am and n==am[0] and all(q in atoms for q in am):
                d[t]=p,('NH2',[atoms[q] for q in am[1:]])
        for names in ['N1 C2 N3 C4 C5 C6']+(['C4 C5 N7 C8 N9'] if b in 'AG' else []):
            if all(n in atoms for n in names.split()):
                rings.append((tag,*plane(pts([atoms[n] for n in names.split()]))))
    return d,a,rings
def systems(m):
    rings=[set(r) for r in m.GetRingInfo().AtomRings() if all(m.GetAtomWithIdx(j).GetIsAromatic() for j in r)]
    todo=set(range(len(rings)))
    while todo:
        ix=min(todo);comp={ix};todo.remove(ix)
        while True:
            new={i for i in todo if any(len(rings[i]&rings[j])>=2 for j in comp)}
            if not new:break
            todo-=new;comp|=new
        yield [sorted(rings[j]) for j in sorted(comp)]
def ligand(key,x):
    m=graph(key)
    names=G[key]['names']
    d={};a={};rings=[]
    for i, in Lipinski._HAcceptors(m):
        atom=m.GetAtomWithIdx(i);el=atom.GetSymbol()
        if el not in ('O','N') or atom.GetFormalCharge()>0:continue
        if el=='N':
            if atom.GetIsAromatic() and (atom.GetDegree()==3 or atom.GetTotalNumHs()):continue
            if str(atom.GetHybridization())=='SP2' and all(b.GetBondTypeAsDouble()==1. for b in atom.GetBonds()):continue
        a[names[i]]=x[i],[x[n.GetIdx()] for n in atom.GetNeighbors()]
    for i, in Lipinski._HDonors(m):
        atom=m.GetAtomWithIdx(i)
        if atom.GetSymbol() not in ('N','O'):continue
        adj=list(atom.GetNeighbors());vv=[x[n.GetIdx()] for n in adj]
        if atom.GetSymbol()=='O':
            assert len(adj)==1;kind='OH'
        elif len(adj)==1:
            assert atom.GetTotalNumHs()==2 and str(atom.GetHybridization())=='SP2'
            kind='NH2';vv.append(x[min(n.GetIdx() for n in adj[0].GetNeighbors() if n.GetIdx()!=i)])
        else:
            assert len(adj)==2 and atom.GetTotalNumHs()==1
            kind='NH' if str(atom.GetHybridization())=='SP2' else 'pyramid'
        d[names[i]]=x[i],(kind,vv)
    for j,sys in enumerate(systems(m),1):
        for ix in sys:rings.append(('ring'+str(j),*plane(x[ix])))
    return d,a,rings
def plane(x):
    c=x.mean(0);n=np.linalg.svd(x-c,full_matrices=False)[2][-1]
    assert n.dtype==c.dtype==F
    return c,n
def stacking(ra,la):
    out={}
    for rid,c,n in ra:
        for lid,p,v in la:
            delta=p-c
            if norm(delta)>F(6.):continue
            theta=angle(n,v);theta=min(theta,F(180)-theta)
            h=(abs(delta@n)+abs(delta@v))/F(2)
            s=(norm(delta-(delta@n)*n)+norm(delta-(delta@v)*v))/F(2)
            if not (theta<=30 and 3.0<=h<=4.2 and s<=2.5):continue
            key=rid+'~'+lid
            strict=bool(theta<=20 and 3.2<=h<=3.9 and s<=2)
            if key not in out or (not out[key]['strict'],out[key]['offset'])>(not strict,s):
                out[key]=dict(height=h,angle=theta,offset=s,strict=strict)
    return out
def hb(rd,ra,ld,la):
    contacts={};near=set()
    for rdon,don,acc in [(True,rd,la),(False,ld,ra)]:
        for d,(p,h) in don.items():
            for a,(q,neigh) in acc.items():
                dst=norm(p-q)
                if not F(2.5)<=dst<=F(3.5):continue
                tag=d+'>'+a if rdon else a+'<'+d
                pair=(d,a) if rdon else (a,d)
                near.add(pair)
                da=min(angle(p-q,n-q) for n in neigh)
                if da<90:continue
                for H in protons(p,h,q):
                    assert H.dtype==F
                    ha=norm(H-q);theta=angle(p-H,q-H)
                    if ha>F(2.6) or theta<135:continue
                    if pair not in contacts or contacts[pair]['DHA']<theta:
                        contacts[pair]=dict(tag=tag,kind=h[0],DA=dst,HA=ha,DHA=theta,acc_angle=da)
    return contacts,len(near)
def measure(key,seq,x,u):
    rd,ra,rr=rna(seq,x);ld,la,lr=ligand(key,u)
    h,n=hb(rd,ra,ld,la)
    s=stacking(rr,lr)
    return h,s,dict(H=len(h),OH=sum(q['kind']=='OH' for q in h.values()),DA=n,S=len(s),
                    strictS=sum(q['strict'] for q in s.values()),simple=len(h)+len(s))
def collect():
    z=[];hh=[];ss=[];pairs=[]
    for k,r,key,seq,ref,prediction in data():
        row=dict(id=k,ccd=key,rank=int(r['rank']),seed=r['seed'],lrms=float(r['lrms']),pocket=float(r['pocket_c1']),perm=r['perm'])
        states=[]
        for which,(x,u) in zip(['ref','pred'],[ref,prediction]):
            h,s,m=measure(key,seq,x,u)
            row.update({which+'_'+j:v for j,v in m.items()})
            states.append((h,s))
            if which=='pred' or row['rank']==1:
                idx=dict(id=k,source=which,seed=r['seed'] if which=='pred' else '')
                hh.extend(dict(**idx,**q) for q in h.values())
                ss.extend(dict(**idx,tag=i,**q) for i,q in s.items())
        for j,l in enumerate(['H','S']):
            a,b=[v[j] for v in states]
            for lab,ix in [('same',a.keys()&b.keys()),('lost',a.keys()-b.keys()),('new',b.keys()-a.keys())]:
                row[l+'_'+lab]=len(ix)
                row[l+'_'+lab+'_ids']=','.join(sorted([a.get(i,b.get(i))['tag'] if j==0 else i for i in ix]))
        z.append(row)
    for k in sorted(W):
        g=[q for q in z if q['id']==k]
        assert len(g)==3 and all(len(set(r['ref_'+key] for r in g))==1 for key in ['H','S','DA','simple'])
        best=max(g,key=lambda r:r['pred_simple'])
        opt=min(g,key=lambda r:r['lrms'])
        pairs.append(dict(id=k,ref_total=g[0]['ref_simple'],top1_total=g[0]['pred_simple'],scores_in_rank_order=','.join(str(r['pred_simple']) for r in g),max_contact_rank=best['rank'],max_contact_lrms=best['lrms'],n_at_max=sum(r['pred_simple']==best['pred_simple'] for r in g),best_geometric_rank=opt['rank'],best_lrms=opt['lrms']))
    save('hb_pairs.tsv',hh);save('stack_pairs.tsv',ss);save('contacts.tsv',z)
    save('top1_contacts.tsv',[r for r in z if r['rank']==1]);save('contact_control.tsv',pairs)
    stamp()
if __name__=='__main__':
    assert not (ROOT/'SHA256SUMS').exists()
    print('FP32 CPU',np.__version__,rdBase.rdkitVersion,gemmi.__version__)
    collect()
