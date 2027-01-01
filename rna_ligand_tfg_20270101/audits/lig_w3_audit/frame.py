"""Reference measurement after rank lock. One receptor transform and bijective all-copy ligand assignment."""
from xlock import *
from functools import lru_cache
from Bio.SeqUtils import seq1
sys.path.insert(0,str(B46))
import lig_eval_core as L
L.G.update(G)
def xyz(v):return np.asarray(v,dtype=float).reshape(-1,3)
def rigid(x,y):
    x=xyz(x);y=xyz(y)
    assert x.shape==y.shape and len(x)>=3 and np.linalg.matrix_rank(y-y.mean(0),tol=1e-5)>=2
    a=x.mean(0);b=y.mean(0);u,_,v=np.linalg.svd((x-a).T@(y-b))
    mat=u@np.diag([1.,1.,np.sign(np.linalg.det(u@v))])@v
    assert abs(np.linalg.det(mat)-1.)<1e-7
    return lambda p:(xyz(p)-a)@mat+b
def rms(x,y):return math.sqrt(float(np.sum(np.square(x-y)))/len(x))
def specs(row):
    rna=row['seq'].split(',');pro=[s for s in row['protein'].split(',') if s]
    return [('r',s) for s in rna]+[('p',s) for s in pro]
@lru_cache(None)
def reference(k):
    row=Z[k];assert row['ccd']==IDS[k]
    b,h,_=structure(k)
    assert h==next(t['sha'] for t in load(D/'audit.json') if t['id']==k and t['eligible'])
    r,p,l=copies(b,row['ccd']);order,ops=assembly(b);raw,other=atomdata(b)
    assert ','.join(v[2] for v in r)==row['seq'] and ','.join(v[2] for v in p)==row['protein']
    assert len(l)==int(row['n_lig'])
    y={};v=[]
    for j,copy in enumerate(r+p):
        chain=place(raw,ops,copy)
        for (i,n),t in chain.items():
            c=raw[copy[0]][i,n][1]
            assert 1<=i<=len(copy[2]) and copy[2][i-1]==(c if j<len(r) else seq1(c))
            y[j,i,n]=t
    for copy in l:
        pos=place(raw,ops,copy);assert not other[copy[0]]
        v.append(xyz([pos[0,n] for n in G[row['ccd']]['names']]))
    return y,v
def read_model(data,row,layout):
    atoms={};lig=[]
    for j,block in enumerate(layout):
        a,b=block['atoms'];t0=block['tokens'][0]
        if block['kind']=='ligand':
            lookup={n:y for n,y in zip(data['atom_name'][a:b],data['xyz'][0,a:b])}
            lig.append(xyz([lookup[n] for n in G[row['ccd']]['names']]))
        else:
            for t,n,v in zip(data['token'][a:b],data['atom_name'][a:b],data['xyz'][0,a:b]):
                key=(j,int(t)-t0+1,str(n));assert key not in atoms
                atoms[key]=v
    assert len(atoms)+sum(map(len,lig))==data['xyz'].shape[1]
    return atoms,lig
def assess(k,x,u):
    y,v=reference(k);row=Z[k];spec=specs(row);key=row['ccd'];n=len(v)
    assert n==len(u)
    truth=np.concatenate(v,axis=0)
    anchors=[a for a in sorted(y) if a[2]==("C1'" if spec[a[0]][0]=='r' else 'CA')]
    frames=[]
    for order in itertools.permutations(range(len(spec))):
        if [spec[q] for q in order]!=spec:continue
        z={(j,i,name):x[order[j],i,name] for j,i,name in y if (order[j],i,name) in x}
        a=[t for t in anchors if t in z]
        if len(a)!=len(anchors):continue
        ax,ay=[xyz([d[t] for t in a]) for d in (z,y)]
        mask=cdist(ay,truth).min(1)<=10
        fit=rigid(ax[mask],ay[mask]);glob=rigid(ax,ay)
        err=rms(fit(ax[mask]),ay[mask]);allerr=rms(glob(ax),ay)
        frames.append(((round(err,6),round(allerr,6),order),order,z,a,mask,fit,err,allerr))
    assert frames
    _,order,z,a,mask,fit,err,allerr=min(frames,key=lambda t:t[0])
    perm=np.array(G[key]['perms']);entries=[]
    for choice in itertools.permutations(range(n)):
        copies=[];score=0.;new=[]
        for j,l in enumerate(choice):
            move=fit(u[l]);ss=np.sum((move[perm]-v[j])**2,axis=(1,2))
            t=int(np.argmin(ss));score+=float(ss[t]);new.append(u[l][perm[t]])
            copies.append(dict(ref=j,pred=l,perm=t,lrms=math.sqrt(ss[t]/len(move))))
        entries.append((score,choice,copies,new))
    score,choice,copies,new=min(entries,key=lambda t:(t[0],t[1]))
    got=np.concatenate(new)
    assert abs(rms(fit(got),truth)-math.sqrt(score/len(got)))<1e-6
    common=sorted(z);xx,yy=[xyz([d[a] for a in common]) for d in [z,y]]
    isrna=np.array([spec[a[0]][0]=='r' for a in common])
    d=cdist(yy,truth);pred=cdist(xx,got)
    reg=d<6.;delta=np.abs(d-pred);rnareg=reg & isrna[:,None]
    assert reg.any() and rnareg.any()
    pli=lambda s:L.lddt(delta[s])
    rx,ry=xx[isrna],yy[isrna]
    resid=np.array([a[0]*10000+a[1] for a in common if spec[a[0]][0]=='r'])
    dr=cdist(ry,ry);i,j=np.where(np.triu((dr<30)&(resid[:,None]!=resid[None,:]),1))
    d30=L.lddt(abs(np.linalg.norm(rx[i]-rx[j],axis=1)-dr[i,j]))
    ar=[k for k in a if k[2]=="C1'"];ca,cb=[xyz([r[k] for k in ar]) for r in (z,y)]
    c1=rms(rigid(ca,cb)(ca),cb) if len(ca)>=3 else None
    lrms=max(q['lrms'] for q in copies)
    for j,t in enumerate(copies):
        h=np.zeros_like(reg);h[:,j*len(v[0]):(j+1)*len(v[0])]=True
        t.update(pli=pli(h&reg),rna_pli=pli(h&rnareg),npli=int((h&reg).sum()),nrna=int((h&rnareg).sum()))
    return dict(lrms=lrms,lrms_joint=math.sqrt(score/len(got)),copies=copies,chain_map=order,assignment=choice,
        n_poly_maps=len(frames),n_lig_maps=len(entries),nperm=len(perm),n_c1=len(ar),n_anchors=len(a),
        n_pocket=int(mask.sum()),n_common=len(common),c1=c1,pocket_rms=err,receptor_rms=allerr,
        pli=pli(reg),rna_pli=pli(rnareg),npli=int(reg.sum()),n_rna_pli=int(rnareg.sum()),lddt30=d30,
        ligand_contact_f1=2*int(((d<4.5)&(pred<4.5)).sum())/(int((d<4.5).sum())+int((pred<4.5).sum())),
        geo2=lrms<2.,geo4=lrms<4.,n_hit=sum(t['lrms']<2 for t in copies))
def selftests():
    report=[]
    for k in Z:
        y,v=reference(k);key=Z[k]['ccd']
        matrix=np.array([[0,1,0],[0,0,1],[1,0,0]],float)
        move=lambda p:p@matrix+np.array([5.,12.,-3.])
        chains=specs(Z[k]);ii=list(range(len(chains)))
        if len(chains)==2 and chains[0]==chains[1]:ii.reverse()
        x={(ii[j],i,n):move(t) for (j,i,n),t in y.items()}
        u=[move(z[G[key]['perms'][-1]]) for z in v[::-1]]
        q=assess(k,x,u)
        assert q['lrms']<.001 and q['pli']==q['rna_pli']==q['lddt30']==1.,(k,q)
        test=assess(k,x,[a+np.array([8.,0.,0.]) for a in u]);assert test['lrms']>=7.99 and not test['geo2']
        bad=None
        if len(v)==2:
            f=assess(k,x,[u[0],u[0]]);bad=f['lrms']
            assert bad>2 and f['n_hit']==1 and not f['geo2']
        report.append(dict(target=k,lrms=q['lrms'],n_pocket=q['n_pocket'],n_c1=q['n_c1'],n_anchors=q['n_anchors'],
          pli=q['pli'],rna_pli=q['rna_pli'],same_copy_error=bad,translation=test['lrms'],stereo=[L.stereo(key,L.ligand(key,d)) for d in v]))
        print(k,report[-1])
    table(D/'frame_selftests.tsv',report)
if __name__=='__main__':selftests()
