"""Historical scoring only. No pose generation and no handoff of coordinates to a predictor."""
from frozen import *
import csv,io,math,itertools,collections
import numpy as np
from rdkit.Chem import rdMolDescriptors
from scipy.spatial.distance import cdist
from functools import lru_cache
from statistics import median

def tab(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write(name,buf.getvalue())
def trio(r):return (r['base'],r['target'],r['seed'])
def inputs():
    bench=z.load(POSE)
    old=z.load(B/'baseline.json')
    a=[dict(r,panel='W0',rank=r['w0_rank'],path=str((z.W0[r['base']]/'results'/r['target']/str(r['seed'])/'L0').relative_to(z.T))) for r in bench if r['version']=='raw']
    hist={r['slug']:r for r in z.load(B/'inventory.json') if r['panel'] in ('C4','X4')}
    a.extend(dict(r,path=hist[r['slug']]['path'],raw_sha=hist[r['slug']]['raw_sha']) for r in old if r['slug'] in hist and r['mode']=='raw')
    v={trio(r):r for r in bench if r['version']=='v4_a'}
    v.update({trio(r):r for r in z.load(B/'final.json') if r['slug'] in hist and r['mode']=='v4_allh'})
    assert len(a)==len(v)==96 and len(set(map(trio,a)))==96
    assert collections.Counter(r['panel'] for r in a)==dict(W0=48,C4=24,X4=24)
    for r in a:
        q=v[trio(r)]
        assert r['rank']==q.get('w0_rank',q.get('rank'))
        for t in [r,q]:
            assert t['pb_complete'] and t['probe_ok']
            assert t['valid']==(t['safe'] and t['lrms']<2)
            if t['safe']:
                assert t["pb_pass"] and t["stereo_ok"] and not any(t[c] for c in ("full20","short_link","break_link","missing_link","bond_bad","tetra_fail"))
        yield r,q

def proper(u,v):
    a=u.mean(0);b=v.mean(0)
    p,s,q=np.linalg.svd((u-a).T@(v-b))
    assert s[1]>1e-9
    r=p@np.diag([1.,1.,np.sign(np.linalg.det(p@q))])@q
    assert abs(np.linalg.det(r)-1.)<1e-9
    return lambda x:(x-a)@r+b
def rms(d):return math.sqrt(np.mean(np.sum(d*d,axis=1)))
def loc(r):
    k=r['target']
    raw=z.check(z.T/r['path']/'raw.npz',r['raw_sha'])
    if r['panel']=='X4':
        row=X.Z[k];assert not row['protein']
        data=z.npz(raw);x,u=X.read_model(data,row,X.layout(data,row))
        y,v=X.reference(k)
        chains=r['chain_map']
        assert sorted(chains)==list(range(len(chains)))
        x={(j,i,a):x[chains[j],i,a] for j,i,a in y if (chains[j],i,a) in x}
        key=row['ccd']
    else:
        key=L.Q[k]['ccd'];x,u,_=L.pred(raw,k,0);y,v=L.reference(k)
        x,y=[{(0,i,a):np.array(val,float) for (i,a),val in d.items()} for d in [x,y]]
        u,v=[np.asarray(u,float)],[np.asarray(v,float)]
    return x,y,u,v,key

def decomp(w,t,perm):
    rawss=((w[perm]-t)**2).sum(2)
    mp=int(rawss.sum(1).argmin());s=w[perm[mp]]
    d=float(np.linalg.norm(s.mean(0)-t.mean(0)))
    q=rms((s-s.mean(0))-(t-t.mean(0)))
    g=min(rms(proper(h,t)(h)-t) for h in w[perm])
    R=rms(s-t)
    assert abs(R**2-q**2-d**2)<1.e-9 and g<=q+1.e-7
    return dict(lrms=R,shift=d,centered=q,shape=g,trans22=math.hypot(q,max(0.,d-.22)),
                rigid2=math.hypot(g,max(0.,d-2.)),flex_com2=max(0.,d-2.),perm=mp),rawss[mp]
@lru_cache(None)
def meta(k):
    b,day,h=z.public(k)
    return b,day,h

def diagnose(r,q):
    z.stop()
    base,k,seed=trio(r)
    b,day,h=meta(k)
    assert r.get('release',r.get('day'))==day
    x,y,u,v,key=loc(r)
    mol=L.graph(key);graph=L.G[key];n=len(u)
    assert n==len(v) and mol.GetNumConformers()==0
    assert [i.GetSymbol().upper() for i in mol.GetAtoms()]==[el.upper() for el in graph['elements']]
    arom=np.array([i.GetIsAromatic() for i in mol.GetAtoms()])
    perm=np.array(graph['perms']);assert all(np.array_equal(arom,arom[p]) for p in perm)
    rots=rdMolDescriptors.CalcNumRotatableBonds(mol,True)
    common=sorted(x.keys()&y.keys())
    xx,yy=[np.array([a[t] for t in common],float) for a in [x,y]]
    vf=np.vstack(v);dist=cdist(yy,vf).min(1)
    near=np.array([a[2]=="C1'" for a in common])&(dist<=10.)
    assert near.sum()==r['n_pocket']
    f=proper(xx[near],yy[near]);pock=rms(f(xx[near])-yy[near])
    e_p=abs(pock-r.get('pocket_c1',r.get('pocket_rms')))
    assert e_p<1.e-4,(k,pock,e_p)
    shell=dist<4.5
    clashes=cdist(f(xx),vf)
    iso=cdist(yy,vf)
    pair={(j,i):decomp(f(s),t,perm) for j,t in enumerate(v) for i,s in enumerate(u)}
    choices=list(itertools.permutations(range(n)))
    def collect(order):return [pair[j,i] for j,i in enumerate(order)]
    best=min(choices,key=lambda c:sum(e.sum() for a,e in collect(c)))
    assert list(best)==r.get('assignment',[0])
    terms=collect(best)
    out=dict(panel=r['panel'],base=base,target=k,seed=seed,rank=r['rank'],day=day,ccd=key,copies=n,
        pocket=pock,nshell=int(shell.sum()),shell=rms(f(xx[shell])-yy[shell]),
        transplant15=int((clashes<1.5).sum()),transplant20=int((clashes<2.).sum()),ref20=int((iso<2).sum()),
        min_transplant=float(clashes.min()),nheavy=mol.GetNumAtoms(),n_aro=int(arom.sum()),rotors=rots,
        pli=r['pli'],contact_f1=r['ligand_contact_f1'],safe=int(r['safe']),valid=int(r['valid']),v4safe=int(q['safe']),v4valid=int(q['valid']),v4lrms=q['lrms'])
    copies=[]
    for j,(m,e) in enumerate(terms):
        if n>1:assert abs(m['lrms']-r['copies'][j]['lrms'])<1.e-5
        sub=dict(out,copy=j,pred=best[j],**m)
        sub.update(aro_rms=math.sqrt(e[arom].mean()) if arom.any() else None,
                   nonaro_rms=math.sqrt(e[~arom].mean()) if not arom.all() else None,
                   aro_sse_share=e[arom].sum()/e.sum(),atom_gt2=int((e>=4.).sum()),atom_gt8=int((e>=64.).sum()))
        copies.append(sub)
    worst=max(copies,key=lambda c:c['lrms'])
    e_l=abs(worst['lrms']-r['lrms'])
    assert e_l<1.e-4,(k,e_l)
    # Optimistic minimum of the worst copy over *all* ligand assignments, independent motion allowed.
    def bound(name):return min(max(m[name] for m,_ in collect(c)) for c in choices)
    out.update(lrms=worst['lrms'],worst_copy=worst['copy'],shift=worst['shift'],centered=worst['centered'],
               **{col+'_lb':bound(col) for col in ['trans22','shape','rigid2','flex_com2']},
               delta_L=e_l,delta_p=e_p,pdb_sha=h,raw_sha=r['raw_sha'])
    return out,copies

def ions(k):
    b,day,h=meta(k);y,v=L.reference(k);key=L.Q[k]['ccd']
    rn=np.array([p for (_,a),p in y.items() if a[0] in 'ON'])
    ln=v[[e.upper() in ['O','N'] for e in L.G[key]['elements']]]
    assert len(rn)*len(ln)>0
    ions={}
    for row in z.rows(b,'atom_site','label_asym_id label_comp_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'):
        c,res,el,alt,occ,x,y,z0,m=row
        if m!='1' or el.upper() not in {'NA','K','CS','MG','MN','CA','SR','BA','ZN','CO','NI','CD'} or float(occ)<=0:continue
        if res.upper()!=el.upper():continue
        priority=(float(occ),int(alt in ('','A')))
        if c in ions and priority<=ions[c][0]:continue
        a=np.array([[x,y,z0]],float)
        ions[c]=(priority,el.upper(),cdist(a,rn).min(),cdist(a,ln).min())
    def count(cutoff):
        return ','.join(sorted(v for _,v,d1,d2 in ions.values() if max(d1,d2)<=cutoff))
    return dict(target=k,day=day,ions=count(float('inf')),both3=count(3.),both35=count(3.5),
                details=' '.join(sorted(f'{el}({d1:.3f},{d2:.3f})' for _,el,d1,d2 in ions.values())))

def summarize(rows):
    grouped=collections.defaultdict(list)
    for r in rows:grouped[r['panel'],r['base'],r['target']].append(r)
    assert len(grouped)==32
    out=[]
    for (p,b,k),items in grouped.items():
        a,b2,c=sorted(items,key=lambda r:r['rank'])
        assert (a['rank'],b2['rank'],c['rank'])==(1,2,3)
        out.append(dict(panel=p,base=b,target=k,raw_top=a['valid'],raw_n=sum(t['valid'] for t in items),
                 v4_top=a['v4valid'],v4_n=sum(t['v4valid'] for t in items),
                 v4_best=min(t['v4lrms'] for t in items),v4_top_L=a['v4lrms'],
                 v4_top_seed=a['seed'],v4_safe_n=sum(t['v4safe'] for t in items),
                 v4_hit_seeds=','.join(str(t['seed']) for t in items if t['v4valid']),
                 k3_rigid2_lb=min(t['rigid2_lb'] for t in items),k3_shape_lb=min(t['shape_lb'] for t in items)))
    for p,b in itertools.product(['W0','C4','X4'],['v2','v1def']):
        xs=[r for r in out if (r['panel'],r['base'])==(p,b)]
        print(p,b,len(xs),'raw top/any V4 top/any',*[sum(t[label]>0 for t in xs) for label in ['raw_top','raw_n','v4_top','v4_n']])
    return out
def mgcontrast(rows):
    old=z.load(z.B46/'seeds.json')
    source={trio(t):t for t in old if t['arm']=='L0'}
    alt={trio(t):t for t in old if t['arm']=='L0_MG2'}
    out=[]
    for r in rows:
        if r['panel']!='W0':continue
        a=source[trio(r)];m=alt[trio(r)]
        assert a['raw_sha']==r['raw_sha'] and a['rank']==r['rank'] and a['valid']==bool(r['valid'])
        out.append(dict(target=r['target'],base=r['base'],seed=r['seed'],rank=r['rank'],rank_mg=m['rank'],
                lrms=a['lrms'],lrms_mg=m['lrms'],delta=m['lrms']-a['lrms'],safe=a['safe'],safe_mg=m['safe'],
                valid=a['valid'],valid_mg=m['valid'],mg_tp3=m['mg_tp3'],mg_true=m['mg_true']))
    assert len(out)==48
    return out

def run():
    rows=[];copies=[]
    for r,q in inputs():
        o,c=diagnose(r,q)
        rows.append(o);copies.extend(c)
    top=[t for t in rows if t['rank']==1]
    print('worst deltas',max(t['delta_L'] for t in rows),max(t['delta_p'] for t in rows))
    pool=summarize(rows)
    mg=mgcontrast(rows)
    ion=[ions(k) for k in sorted({r['target'] for r in rows if r['panel']!='X4'})]
    print('n raw, copies, top, ion',len(rows),len(copies),len(top),len(ion))
    assert len(top)==32 and len(copies)==114 and len(ion)==12
    tab('diagnosis.tsv',rows)
    tab('top.tsv',top)
    tab('percopy.tsv',copies)
    tab('pool.tsv',pool)
    tab('ions.tsv',ion)
    tab('mg_legacy.tsv',mg)
if __name__=='__main__':run()
