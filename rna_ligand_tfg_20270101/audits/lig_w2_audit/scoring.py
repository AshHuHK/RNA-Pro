"""Frozen evaluation core with local in-memory records for newly admitted inputs. No changes to upstream files."""
from locks import *
import subprocess,inspect
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
assert sha(B46/'lig_eval_core.py')=='557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a'
assert sha(B46/'allatom.py')=='ef247a26e44ffd021872a226b61069fa307ccdf84e28ed5d15751b1dbdbebb97'
assert sha(X/'lw.py')==sha(B46/'lw.py')=='3395554ad27edfa7a583c4a116e7da719ac11038b88361f1146a42899c822391'
sys.path.insert(0,str(B46))
import lig_eval_core as L
assert Path(L.__file__).resolve()==B46/'lig_eval_core.py'
assert sha(C/'confirm_inputs.tsv')==CONF and sha(I/'ion_inputs.tsv')==ION
Q={r['id']:r for r in read(C/'confirm_inputs.tsv')}
J={r['id']:r for r in read(I/'ion_inputs.tsv')}
O=load(X/'ion_inventory.json')
assert sha(C/'graphs.json')=='2ae8d23a1509de6c1a7dc2b4d61157752be32ca396f8e4d040c293e3bb8e847b'
G=load(C/'graphs.json')
assert not L.G.keys()&G.keys();L.G.update(G)
for k,r in Q.items():
    t=next(v for v in load(X/'curation.json') if v['id']==k)
    assert t['eligible'] and k not in L.Q and t['sequence_sha']==digest(r['seq'].encode())
    L.Q[k]=r;L.Y[k]=dict(ordinal1=t['release'],assembly='1',RNA='A',lig_asym=t['lig_chain'],missC1=','.join(map(str,t['missing'])),family=t['family'])
for k,r in J.items():L.Q[k]=r
@lru_cache(None)
def ionref(k):
    z=O[k];s=J[k]['seq'];r=index()[k]
    assert z['file_sha']==r['sha256'] and z['seq_sha']==digest(s.encode())
    b=block(k,r);rna={};ions={};prior={}
    for a,c,i,n,e,o,al,x,y,v,m in records(b):
        if m!='1' or float(o)<=0. or e in ('H','D'):continue
        w=np.array([x,y,v],np.float32)
        if a=='A':
            assert s[int(i)-1]==c
            val=(float(o),int(al in ('','A')))
            if (int(i),n) not in prior or val>prior[int(i),n]:
                prior[int(i),n]=val;rna[int(i),n]=w
        if a in z['ion']:
            assert z['ion'][a]==c==e.upper() and c in ('MG','NA')
            if a not in ions or float(o)>ions[a][1]:ions[a]=(c,float(o),al,w)
    assert set(ions)==set(z['ion']) and len([1 for i,n in rna if n=="C1'"])==len(s)
    return rna,ions
def input_ions(p,k,n):
    seq=J[k]['seq']
    x={};ions=[]
    with np.load(p,allow_pickle=False) as z:
        for i,c,a,el,t in zip(z['token'],z['res_name'],z['atom_name'],z['element'],z['xyz'][0],strict=True):
            if i<len(seq):
                assert c==seq[i] and i>=0 and (int(i)+1,str(a)) not in x
                x[int(i)+1,str(a)]=t
            else:
                assert el.upper()==c=='MG'
                ions.append(t)
    assert n==len(ions)
    return x,L.pts(ions)
def physical_ions():
    # Remove just the organic-only graph and min distance expressions on an empty ligand array.
    src=inspect.getsource(L.physical)
    changes=[('topo=Chem.GetDistanceMatrix(graph(key))','topo=None'),("G[key]['names']",'()'),('closest_RL=float(ds(atoms[:rn],u).min())','closest_RL=None')]
    for prev,new in changes:
        assert src.count(prev)==1;src=src.replace(prev,new)
    out={}
    exec(compile(src,'<physical_no_organic_ligand>','exec'),L.__dict__,out)
    return out['physical']
ion_physical=physical_ions()
def coordination(rna,ion):
    names=sorted(rna);q=L.ds(L.pts([rna[n] for n in names]),ion)
    out=[]
    for j in range(len(ion)):
        ids=[names[t] for t in np.flatnonzero(q[:,j]<=3.)]
        res={v[0] for v in ids}
        out.append(dict(min=float(q[:,j].min()),n=len(ids),residues=sorted(res),bridge=len(res)>=2,neighbors=ids))
    return out
def measure_ions(job):
    stop()
    r=job;k=r['target'];a=r['arm'];s=J[k]['seq']
    p=I/'results'/k/str(r['seed'])/a/'raw.npz';assert sha(p)==r['raw_sha']
    x,u=input_ions(p,k,2*int(a=='RNA_MG2'));y,truth=ionref(k)
    ca=sorted(j for j in x.keys()&y.keys() if j[1]=="C1'")
    assert len(ca)==len(s)
    xx,yy=[L.pts([v[j] for j in ca]) for v in [x,y]]
    align=L.align(xx,yy);u1=align(u)
    ids=sorted(truth);els=[truth[i][0] for i in ids]
    v=L.pts([truth[i][-1] for i in ids])
    z=sorted(x.keys()&y.keys());a1,a2=[L.pts([q[j] for j in z]) for q in [x,y]]
    res=np.array([j[0] for j in z]);d30=L.ds(a2,a2)
    i,j=np.where(np.triu((d30<30.)&(res[:,None]!=res[None,:]),1))
    d=np.abs(L.norm(a1[i]-a1[j])-d30[i,j])
    g,details=ion_physical(x,L.pts([]),u,s,'')
    pr=L.assess_probe({(a-1,b):t for (a,b),t in x.items()},s)
    pred_coord=coordination(x,u);ref_coord=coordination(y,v)
    m=dict(**r,n=len(s),c1=L.rms(align(xx),yy),n_c1=len(ca),lddt30=L.lddt(d),common=len(z),safe=g['geometry_full'],**g,**pr,
           safe_narrow=g['geometry_full'] and not g['outside_narrow'],mg_true=els.count('MG'),na_true=els.count('NA'),n_true=len(els),n_pred=len(u),
           predicted_bridges=sum(q['bridge'] for q in pred_coord),true_bridges=sum(q['bridge'] for q in ref_coord))
    dd=L.ds(u1,v)
    cost=dd+np.array([0 if q=='MG' else 1.e6 for q in els],float)[None,:]
    matches={}
    for lim in [2,3]:
        a,b=linear_sum_assignment(cost+(dd>lim)*1.e4)
        h=[(int(i),int(j),float(dd[i,j])) for i,j in zip(a,b) if els[j]=='MG' and dd[i,j]<=lim]
        hits=len(h)
        # For at most 2 magnesium predictions independently enumerate all one-to-one candidate assignments.
        legal=[[j for j,q in enumerate(els) if q=='MG' and dd[i,j]<=lim]+[-1] for i in range(len(u))]
        best=max(sum(t!=-1 for t in sel) for sel in itertools.product(*legal) if len([j for j in sel if j!=-1])==len(set(sel)-{-1}))
        assert hits==best
        matches[lim]=h;m['tp'+str(lim)]=hits
        for name,nt in [('all',len(els)),('mg',m['mg_true'])]:
            f1=2*hits/(nt+len(u)) if nt+len(u) else None
            m[name+'_f1_'+str(lim)]=f1
            m[name+'_safe_f1_'+str(lim)]=f1 if m['safe'] else (0. if f1 is not None else None)
            m[name+'_precision_'+str(lim)]=hits/len(u) if len(u) else None
            m[name+'_recall_'+str(lim)]=hits/nt if nt else None
    details.update(ion_ids=ids,elements=els,occupancy=[truth[i][1] for i in ids],d=dd.tolist(),pairs=matches,pred_coord=pred_coord,ref_coord=ref_coord)
    return m,details
def annotations(batch):
    p=subprocess.Popen(['bash','annotate.sh','lw.py'],stdout=subprocess.PIPE,stdin=subprocess.PIPE,text=True,cwd=X)
    try:
        for q,k,h in batch:
            stop()
            if q is None:x=ionref(k)[0] if k in J else L.reference(k)[0]
            else:
                assert sha(q)==h
                x=input_ions(q,k,2*int(q.parent.name=='RNA_MG2'))[0] if k in J else L.pred(q,k,0)[0]
            dst=X/'lw'/(h+'.json')
            if dst.exists():
                assert load(dst)['id']==h;continue
            payload=dict(id=h,seq=L.Q[k]['seq'],xyz=[[i,n,t.tolist()] for (i,n),t in sorted(x.items())])
            p.stdin.write(dump(payload)+'\n');p.stdin.flush()
            w=json.loads(p.stdout.readline())
            assert w['id']==h and set(map(tuple,w['joint']))==set(map(tuple,w['fr']))&set(map(tuple,w['rna']))
            put(dst,w)
        p.stdin.close();assert p.wait(timeout=60)==0
    finally:
        if p.poll() is None:p.kill();p.wait()
    return len(batch)
def lw_scores(k,h):
    y=ionref(k)[0] if k in J else L.reference(k)[0]
    a=load(X/'lw'/(k+'.json'));b=load(X/'lw'/(h+'.json'))
    valid=L.resolved(k,y);out=dict(annotated_bases=len(valid))
    for t in ['joint','fr','rna']:
        out.update(L.lw_metrics(a[t],b[t],valid,'' if t=='joint' else t+'_'))
    return out
def d2():
    plan=load(X/'rank_ion.json')['ranks']
    (X/'lw').mkdir(exist_ok=True);(X/'ion_details').mkdir(exist_ok=True)
    jobs=[(None,k,k) for k in J]+[(I/'results'/r['target']/str(r['seed'])/r['arm']/'raw.npz',r['target'],r['raw_sha']) for r in plan]
    with ProcessPoolExecutor(max_workers=5) as pool:
        f=pool.submit(annotations,jobs)
        data=list(pool.map(measure_ions,plan))
        assert f.result()==21
    final=[]
    for r,d in data:
        h=r['raw_sha'];k=r['target']
        r.update(lw_scores(k,h))
        put(X/'ion_details'/(h+'.json'),d);final.append(r)
        print('ION',k,r['seed'],r['arm'],r['rank'],r['safe'],r['full20'],r['tp2'],r['tp3'],r['c1'],r['lddt30'])
    table(X/'ion_seeds.tsv',final);put(X/'ion_seeds.json',final)
if __name__=='__main__':d2()
