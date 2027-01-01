"""Lock paired predictions, tapes, labels, budgets and rankings with NO score-table input."""
from pathlib import Path
from collections import Counter,defaultdict
import os,csv,json,hashlib,sys,statistics as st
import numpy as np
D=Path(__file__).resolve().parent
W=D.parent/'lig_w0_v2'
T=D.parents[1];Q=T/'audits/lig_b43_review/w0_inputs.tsv'
def load(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p):
    for row in p.read_text().splitlines():
        h,f=row.split('  ',1)
        assert sha(p.parent/f)==h
def write(f,rows):
    with (D/f).open('x') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def blocks(z):
    return 1+sum(b-a>1 for a,b in zip(z,z[1:]))
def check_label(k,r,s):
    a,b=r['true_edges'],r['shuf_edges']
    def degree(edges):return Counter(x for i,j,l in edges for x in (i,j))
    def bins(edges):return Counter((l,min(4,(j-i).bit_length()-1)) for i,j,l in edges)
    assert degree(a)==degree(b) and bins(a)==bins(b)
    assert not {(i,j) for i,j,l in a}.intersection((i,j) for i,j,l in b)
    for z in (a,b):
        assert len({(i,j) for i,j,l in z})==len(z) and all(0<=i<j<len(s) for i,j,l in z)
    x=r['pocket'];y=r['wrong_pocket'] or r['relaxed_pocket']
    assert len(x)==len(y) and not set(x)&set(y) and blocks(x)==blocks(y) and x[-1]-x[0]==y[-1]-y[0]
    counts=lambda group:Counter(s[i] for i in group)
    if r['wrong_pocket']:assert counts(x)==counts(y)
    else:
        u=counts(x);v=counts(y);possible=Counter(s)-u
        assert sum(abs(u[b]-v[b]) for b in 'ACGU')==2*sum((u-possible).values())==6
    wrong='Diag_J_wrong_pocket'+('' if r['wrong_pocket'] else '_relaxed')
    return {'Diag_Oracle_cWW_NC17_TFG':('edge',a,[]),'Diag_J_2D_shuf':('edge',b,[]),
            'Diag_Compress':('compress',[],[]),'Diag_Oracle_PocketFootprint_TFG':('foot',[],x),
            wrong:('foot',[],y)}
def check_gates(job):
    g=job/'gate0'
    verify(g/'SHA256SUMS')
    h=load(job/'host.json')
    assert not h['tf32'] and h['math_sdpa'] and h['dtype']=='fp32' and h['steps']==200 and h['cycles']==10
    assert h['sha256']=='8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'
    assert h['verified_before']==4174 and h['labels_sha']==sha(D/'block_labels.json')
    x=load(g/'gate.json')
    assert x['verified_after']==4174 and x['tape_sha']==sha(g/'tape.npz')
    raw=W/'results/7EOI/20270101/L0'
    assert x['tape_sha']==sha(raw/'tape.npz')
    with np.load(raw/'raw.npz',allow_pickle=False) as z:y=z['xyz']
    for mode,n in [('full',200),('window',66)]:
        a=x[mode]
        assert a['max_diff']==0 and a['vjps']==n and a['exact_steps']==200
        assert a['max_force_grad_dx']==[0.,0.,0.] and a['input_sha256']==x['native_input_sha256']==load(raw/'steps.json')
        assert sha(g/(mode+'.npy'))==sha(g/'native.npy')
        assert np.array_equal(np.load(g/(mode+'.npy')).view('i4'),y.view('i4'))
    print('Gate0 verified',job.name,'full/window and original W0')
def lock(finished):
    for p in ('analysis.sha256','blocks.sha256','polish.sha256','upstream.sha256','plan.sha256'):
        verify(D/p)
    scripts=sha(D/'blocks.sha256');labels=load(D/'block_labels.json')
    seq={r['id']:r['seq'] for r in csv.DictReader(Q.open(),delimiter='\t')}
    budgets=[];rows=[];seen=set();jobs=set()
    for k,r in labels.items():
        arms=check_label(k,r,seq[k])
        for seed in range(20270101,20270104):
            raw=W/'results'/k/str(seed)/'L0'
            verify(raw/'SHA256SUMS')
            w=load(raw/'meta.json');hs=load(raw/'steps.json')
            tape=w['tape_sha'];common=[]
            with np.load(raw/'raw.npz',allow_pickle=False) as q:layout={a:q[a] for a in q if a!='xyz'}
            for arm in ['NoForce',*arms]:
                p=D/'poses/v2'/k/str(seed)/arm
                if arm=='NoForce':
                    path=raw;assert sha(p/'raw.npz')==w['raw_sha']
                else:
                    if not finished and not (p/'meta.json').exists():continue
                    path=p;m=load(p/'meta.json')
                    assert (k,seed,arm)==(m['name'],m['seed'],m['arm'])
                    assert m['rate']==.10 and m['diagnostic']=='ORACLE DIAGNOSTIC' and m['diag_sha']==scripts
                    assert m['label_sha']==sha(D/'block_labels.json')
                    for t in ['input_sha','tape_sha','features_sha','seq_sha','weights','atoms_sha','atom_order_sha','ccd']:
                        assert m[t]==w[t]
                    job=D/m['host_run']
                    if job not in jobs:check_gates(job);jobs.add(job)
                    assert m['gates_sha']==sha(job/'gate0/SHA256SUMS')
                    for f,t in [('raw.npz','raw_sha'),('raw_conf.json','conf_sha'),('steps.json','log_sha'),('trace.json','trace_sha')]:
                        assert sha(p/f)==m[t]
                    with np.load(p/'raw.npz',allow_pickle=False) as q:
                        assert q['xyz'].dtype==np.float32 and np.isfinite(q['xyz']).all()
                        assert all(np.array_equal(q[a],z) for a,z in layout.items())
                    trace=load(p/'trace.json')
                    assert len(trace)==200 and trace[:95]==hs[:95]
                    log=load(p/'steps.json')
                    assert (log['mode'],log['edges'],log['pocket'])==arms[arm]
                    assert log['vjps']==66 and log['updates']==200
                    steps=log['steps']
                    assert [q['i'] for q in steps]==list(range(94,160))
                    assert all(q['eff_amp']==.10 and not q['pass2'] for q in steps)
                    request=[q['requested_rms'] for q in steps]
                    applied=[q['actual_rms'] for q in steps]
                    assert all(0<u<=v*1.00001 for u,v in zip(applied,request))
                    common.append(request)
                    stats=np.asarray(log['guide'],dtype=np.float32)
                    assert stats.shape==(66,4) and np.isfinite(stats).all()
                    assert (np.abs(stats[:,2]-1)<1.e-5).all()
                    if log['mode']!='foot':assert (stats[:,3]==0).all()
                    nr=[u/v for u,v in zip(applied,request)]
                    budgets.append(dict(target=k,seed=seed,arm=arm,steps=len(request),edge_count=len(log['edges']),
                        pocket_size=len(log['pocket']),request=sum(request),applied=sum(applied),
                        rel=sum(applied)/sum(request),min_ratio=min(nr),max_direct_lig_force=float(stats[:,3].max()),
                        init_e=float(stats[0,0]),last_e=float(stats[-1,0]),elapsed_s=m['elapsed_s'],
                        prefix_equal=sum(i==j for i,j in zip(trace,hs)),changed=sha(p/'raw.npz')!=w['raw_sha']))
                    seen.add((k,seed,arm,sha(p/'meta.json')))
                c=load(path/'raw_conf.json')
                assert np.isfinite(c['ranking_score']) and c['ranking_score']==c['summary_confidence']['ranking_score']
                rows.append(dict(target=k,arm=arm,seed=seed,score=c['ranking_score'],tape_sha=tape,raw_sha=sha(p/'raw.npz')))
            assert not common or all(q==common[0] for q in common)
    print('checked',len(budgets),'guided,',sum(q['changed'] for q in budgets),'changed',flush=True)
    if not finished:return
    assert len(rows)==54 and len(seen)==len(budgets)==45
    job=D/finished
    verify(job/'SHA256SUMS')
    v=load(job/'verified.json')
    assert v['verified_after']==4174 and {(q['target'],q['seed'],q['arm'],q['sha']) for q in v['inventory']}==seen
    groups=defaultdict(list)
    for q in rows:groups[q['target'],q['arm']].append(q)
    for group in groups.values():
        assert len(group)==3
        for i,q in enumerate(sorted(group,key=lambda a:(-a['score'],a['seed'])),1):q['rank']=i
    for q in rows:q['w0_rank']=next(x['rank'] for x in groups[q['target'],'NoForce'] if x['seed']==q['seed'])
    write('ranks.tsv',rows);write('budgets.tsv',budgets)
    print('nsteps',sum(r['steps'] for r in budgets),'ratio min/mean/max',min(r['rel'] for r in budgets),
          st.mean(r['rel'] for r in budgets),max(r['rel'] for r in budgets))
if __name__=='__main__':lock(sys.argv[1] if len(sys.argv)==2 else None)
