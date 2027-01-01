"""Use the verbatim §49 CPU measurement function and frozen §46 methods with only roster and destination bindings changed."""
from scoring import *
O=X/'lig_unique'
write=put
NO='NoForce'
BL='Blind_RFM_PurePre21_TFG'
J2='J_2D_shuf'
COMP='NonSpec_Compress'
ARMS=[NO,BL,J2,COMP]
W0=['7EOI','9BZC','8D28','8KHH']
STATES=['raw','fixed_budget','with_rollback']
FOLDERS={'blind':A,'v2':U,'v1def':C}
assert sha(B49/'reeval.py')=='9f493d6f56a08c2fa9e03a26eab2e539616b17b7f5841ebef71de7127b67bab8'
def metrics(job):
    stop()
    p,h,k=job
    assert sha(p)==h
    q=O/(h+'.json')
    if q.exists():
        z=load(q);assert (z['target'],z['sha'])==(k,h);return 'cached'
    seq=L.Q[k]['seq'];key=L.Q[k]['ccd'];y,v=L.reference(k);x,u,ions=L.pred(p,k,0)
    m=L.score_frame(x,u,y,v,key);m['horn_delta']=L.crossfit(x,u,y,v,key,m)
    assert m['horn_delta']<.001
    g,d=L.physical(x,u,ions,seq,key);m.update(g)
    pb,chem=L.pose(key,u,x,ions,seq)
    m.update(pb)
    m.update(L.assess_probe({(i-1,a):z for (i,a),z in x.items()},seq),probe_ok=True)
    assert pb['pb_complete'] and pb['pb_n']==22 and m['probe_atoms']>len(x)
    m['chemistry']=pb['pb_pass'] and pb['stereo_ok']
    m['safe']=m['geometry_full'] and m['chemistry']
    m['geo2']=m['lrms']<2.;m['geo4']=m['lrms']<4.
    m['valid']=m['safe'] and m['geo2'];m['valid4']=m['safe'] and m['geo4']
    m['valid_narrow']=m['valid'] and not m['outside_narrow']
    # Test stated margins on every atom, separately from §43 validity.
    pt=L.Chem.GetPeriodicTable()
    with np.load(p,allow_pickle=False) as z:
        assert z['xyz'].dtype==np.float32
        rna=z['token']<len(seq);xyz=z['xyz'][0].astype(float)
        carb=z['element']=='C';rad=np.array([pt.GetRvdw(str(e).capitalize()) for e in z['element']])
        f=np.where(carb[rna,None]|carb[None,~rna],2.55,2.45)
        lim=.75*(rad[rna,None]+rad[None,~rna]);du=L.ds(xyz[rna],xyz[~rna])
        m['rl_vdw_min']=float((du-lim).min());m['rl_floor_min']=float((du-f).min())
        m['rl_floor_bad']=int((du<f).sum())
    # Independent exhaustive neighbors within 2.05 A with only the frozen bond exemptions.
    aa=sorted(x);rr=L.pts([x[t] for t in aa]).astype(float)
    rrd=[]
    for i,j in L.cKDTree(rr).query_pairs(2.050001):
        (r1,n1),(r2,n2)=aa[i],aa[j]
        if r1==r2 or (r1+1==r2 and n1=="O3'" and n2=='P'):continue
        rrd.append(math.dist(rr[i],rr[j]))
    ll=L.ds(u.astype(float),u.astype(float))[np.triu(L.Chem.GetDistanceMatrix(L.graph(key))>2,1)]
    m['rr205']=sum(d<=2.05 for d in rrd);m['ll205']=int((ll<=2.05).sum())
    m['margin']=not (m['rl_vdw_min']<=0 or m['rl_floor_bad'] or m['rr205'] or m['ll205'])
    m['valid_plus']=m['valid_narrow'] and m['margin']
    data=dict(target=k,sha=h,m=m,d=d,chem=chem,seq_sha=hashlib.sha256(seq.encode()).hexdigest())
    write(q,data)
    return 'new'
def locations(group,r):
    home=FOLDERS[group];m,k,s,a=[r[u] for u in ('base','target','seed','arm')]
    p=home/'poses'/m/k/str(s)/a
    src=(NATIVE if group=='blind' else home)/'results'/k/str(s)/'L0'
    return p,src
def poses(group):
    home=FOLDERS[group];assert sha(home/'hpolish_v3.py')==H
    ranked=load(X/('rank_'+group+'.json'))['ranks']
    for r in ranked:
        k=r['target'];p,raw=locations(group,r)
        if r['arm']=='L0':p=home/'poses'/r['base']/k/str(r['seed'])/NO
        note=load(p/'polish.json')
        assert note['raw_sha']==r['raw_sha']==sha(p/'raw.npz')
        assert note['rollback']==bool(note['why']) and note['skipped']==note['raw']['safe']
        assert not(note['skipped'] and note['rollback'])
        assert note['with_rollback_sha']==note[('raw' if note['rollback'] else 'fixed_budget')+'_sha']
        if note['skipped']:assert note['raw_sha']==note['with_rollback_sha'] and not note['stages']
        else:assert [v['hard'] for v in note['stages']]==[24,256,4096]
        if r['arm'] in ('L0',NO):assert sha(raw/'raw.npz')==r['raw_sha']
        with np.load(raw/'raw.npz',allow_pickle=False) as base:
            arr={a:base[a] for a in base if a!='xyz'}
        with np.load(p/'raw.npz',allow_pickle=False) as base:xyz=base['xyz'][0].astype(float)
        for state in STATES:
            path=p/(state+'.npz');h=sha(path);assert h==note[state+'_sha']
            with np.load(path,allow_pickle=False) as x:
                assert set(x)==set(arr)|{'xyz'} and all(eq(x[tag],v) for tag,v in arr.items())
                delta=x['xyz'][0].astype(float)-xyz
            lig=arr['token']>=len(L.Q[k]['seq']);mv=L.norm(delta)
            spread=float(L.norm(delta[lig]-delta[lig].mean(0)).max())
            assert mv[~lig].max()<1.48002 and mv[lig].max()<.22002 and spread<2.e-5
            entry=dict(**r,state=state,skip=note['skipped'],rollback=note['rollback'],why=note['why'],pose_sha=h,family=L.Y[k]['family'],
                  rna_move=float(mv[~lig].max()),lig_move=float(mv[lig].max()),lig_move_scatter=spread)
            part='raw' if state=='raw' or state=='with_rollback' and note['rollback'] else 'fixed_budget'
            yield entry,note[part],(path,h,k)
def compute(group):
    (X/'lw').mkdir(exist_ok=True);O.mkdir(exist_ok=True)
    jobs={};items={}
    for _,_,(q,h,k) in poses(group):jobs[h]=(q,h,k);items[k]=(None,k,k)
    ann=list(items.values())+[(q,k,h) for h,(q,_,k) in jobs.items()]
    print('group',group,len(jobs),'unique',len(ann),'annotation jobs')
    with ProcessPoolExecutor(max_workers=6) as pool:
        annot=[pool.submit(annotations,ann[i::2]) for i in range(2)]
        a=list(pool.map(metrics,jobs.values()))
        print('scoring',collections.Counter(a),'LW',sum(f.result() for f in annot))
def combine(group):
    results=[]
    for r,checkpoint,(q,h,k) in poses(group):
        m=load(O/(h+'.json'));assert (m['sha'],m['target'])==(h,k)
        r.update(m['m']);r.update(lw_scores(k,h))
        for a,b in [('safe','safe'),('nb15','full15'),('nb20','full20'),('bond_bad','bond_bad'),('flipped','tetra_fail'),('narrow','outside_narrow')]:
            assert r[b]==checkpoint[a],(q,a,b,r[b],checkpoint[a])
        for a in ['pb_pass','pb_complete','lig_chiral_fail','lig_ez_fail','stereo_ok']:assert r[a]==checkpoint['chem'][a]
        if r['state']=='with_rollback' and not r['rollback'] and not r['skip']:
            assert r['safe'] and r['outside_narrow']==r['rr205']==r['ll205']==0 and r['rl_vdw_min']>0
        r.update(A_geom=r['pocket_c1']>2.5,B=r['pocket_c1']<2.5 and not r['geo2'],D=r['geo2'] and not r['safe'])
        for a in ('cww','nc17'):r['low_'+a]=r[a+'_true']>=3 and r[a+'_f1']<.5
        r['A_2D']=r['low_cww'] or r['low_nc17'];r['A']=r['A_geom'] or r['A_2D']
        results.append(r)
    assert len(results)==(144 if group=='blind' else 36)
    table(X/(group+'_scores.tsv'),results);put(X/(group+'_scores.json'),results)
    print('complete',group,len(results),'PB',sum(r['pb_complete'] for r in results),'Probe',sum(r['probe_ok'] for r in results),max(r['horn_delta'] for r in results))
if __name__=='__main__':
    import ast
    a=next(n for n in ast.parse((B49/'reeval.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='metrics')
    assert ast.dump(a)==ast.dump(ast.parse(inspect.getsource(metrics)).body[0])
    step=sys.argv[1];compute(step);combine(step)
