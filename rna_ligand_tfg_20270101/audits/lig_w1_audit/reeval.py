"""Independent CPU replay of every released pose with the frozen §46 evaluator. No reranking here."""
from pathlib import Path
import sys,os,hashlib,json,csv,math,time,collections,subprocess
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
X=Path(__file__).resolve().parent;T=X.parents[1];A=T/'exp/lig_w1_d4_tfg';B=X.parent/'lig_w0_triage'
W=T/'exp/lig_w1_rfm_pure21'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def stop():
    assert not any((T/n).exists() for n in ('STOP','PAUSE'))
stop()
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(q):return json.loads(q.read_bytes())
def verify(q):
    n=0
    for line in q.read_text().splitlines():
        h,k=line.split('  ',1);p=(q.parent/k).resolve()
        assert p.is_relative_to(q.parent) and sha(p)==h,p
        n+=1
    assert n>0
    return sha(q)
frozen=verify(W/'frozen/SHA256SUMS');blind=verify(W/'blind_preds_w0/SHA256SUMS')
assert load(W/'blind_preds_w0/manifest.json')['frozen']==frozen
assert sha(B/'SHA256SUMS')=='b2a7813ab12ee88686365d7ebbb0d7d34ae54b02df90f9256cac0d981e0231a4'
assert sha(B/'lig_eval_core.py')=='557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a'
assert sha(B/'allatom.py')=='ef247a26e44ffd021872a226b61069fa307ccdf84e28ed5d15751b1dbdbebb97'
assert sha(X/'lw.py')==sha(B/'lw.py')=='3395554ad27edfa7a583c4a116e7da719ac11038b88361f1146a42899c822391'
sys.path.insert(0,str(B))
import lig_eval_core as L
assert Path(L.__file__).resolve()==B/'lig_eval_core.py'
O=X/'unique';LW=X/'lw'
STATES=['raw','fixed_budget','with_rollback']
NO='NoForce';EDGE='Diag_Oracle_cWW_NC17_TFG';SHUF='Diag_J_2D_shuf';COMP='Diag_Compress'
FOOT='Diag_Oracle_PocketFootprint_TFG';WRONG='Diag_J_wrong_pocket';RELAX=WRONG+'_relaxed'
TYPEA=['7EOI','8D28','8KHH']
SEEDS=list(range(20270101,20270104));MODELS=['v2','v1def']
def orig(m,k,s):return T/('exp/lig_w0_'+m)/'results'/k/str(s)/'L0'
def pose(m,k,s,a):return A/'poses'/m/k/str(s)/a
def cases():
    for m in MODELS:
        for k in L.Q:
            for s in SEEDS:yield m,k,s,NO
    for k in TYPEA:
        for s in SEEDS:
            for a in [EDGE,SHUF,COMP,FOOT,RELAX if k=='8D28' else WRONG]:yield 'v2',k,s,a
def write(q,data):
    assert not (X/'SHA256SUMS').exists()
    tmp=q.with_suffix('.pending')
    with tmp.open('x') as f:f.write(L.dump(data)+'\n')
    assert not q.exists()
    tmp.rename(q)
def table(q,rows):
    assert not (X/'SHA256SUMS').exists() and rows
    with q.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:L.dump(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def paths(partial=False):
    for m,k,s,a in cases():
        root=pose(m,k,s,a)
        if partial and not (root/'polish.json').is_file():continue
        rec=load(root/'polish.json');src=orig(m,k,s);b=load(src/'meta.json')
        assert b['raw_sha']==sha(src/'raw.npz')
        if a==NO:assert b['raw_sha']==rec['raw_sha']
        else:
            meta=load(root/'meta.json')
            assert meta['tape_sha']==b['tape_sha'] and meta['raw_sha']==rec['raw_sha']
        for state in STATES:
            q=root/(state+'.npz');h=sha(q)
            assert h==rec[state+'_sha'],q
            yield (m,k,s,a,state),(q,h,k)
def unique(partial=False):
    ans={}
    for _,(p,h,k) in paths(partial):assert ans.setdefault(h,(p,h,k))[2]==k
    return list(ans.values())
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
def payload(k,h,x):
    return L.dump(dict(id=h,seq=L.Q[k]['seq'],xyz=[[i,a,r.tolist()] for (i,a),r in sorted(x.items())]))+'\n'
def annotate(batch):
    sub=subprocess.Popen(['bash','annotate.sh','lw.py'],stdout=subprocess.PIPE,stdin=subprocess.PIPE,text=True,cwd=X)
    try:
        for p,h,k in batch:
            stop()
            dest=LW/(h+'.json')
            if dest.exists():
                assert load(dest)['id']==h;continue
            if p is None:x=L.reference(k)[0]
            else:assert sha(p)==h;x=L.pred(p,k,0)[0]
            sub.stdin.write(payload(k,h,x));sub.stdin.flush()
            a=json.loads(sub.stdout.readline())
            assert a['id']==h and set(map(tuple,a['joint']))==set(map(tuple,a['rna']))&set(map(tuple,a['fr']))
            write(dest,a)
        sub.stdin.close();assert sub.wait(timeout=60)==0
    finally:
        if sub.poll() is None:sub.kill();sub.wait()
    return len(batch)
def run():
    stop()
    O.mkdir(exist_ok=True);LW.mkdir(exist_ok=True)
    mode=sys.argv[1];assert mode in ['partial','complete']
    jobs=unique(mode=='partial')
    print('start',mode,len(jobs),frozen,blind)
    sets=[(None,k,k) for k in L.Q]+jobs
    tally=collections.Counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        wrk=[pool.submit(annotate,sets[i::2]) for i in range(2)]
        fut=[pool.submit(metrics,j) for j in jobs]
        for i,z in enumerate(as_completed(fut),1):
            tally[z.result()]+=1
            if i%20==0:print('reeval',i,tally,flush=True)
        print('LW',sum(x.result() for x in wrk))
    print('done',mode,tally)
if __name__=='__main__':run()
