"""After locking all 120 candidates, score once with §46's frozen experimental frame.
Rotations for pairwise diversity are independently fit with SciPy in float64.
"""
from blind_safety import *
from scipy.spatial.transform import Rotation
from statistics import mean,median,pstdev,stdev
def pose(j,m):
    a,k,s=j
    return L.pred(files(j)[m],k,0)[:2]
def score(j):
    stop();a,k,s=j
    r=load(sub(j));assert tuple(r['job'])==j
    y,v=L.reference(k);key=L.Q[k]['ccd'];out=[]
    for mode in ['raw','v4']:
        q=blind[*j,mode];assert q['evidence']==sha(sub(j)) and q['pose']==sha(files(j)[mode])
        x,u=pose(j,mode)
        g=L.score_frame(x,u,y,v,key)
        t=r[mode]
        assert t['safe']==q['passes']==(t['pb_complete'] and t['pb_pass'] and t['stereo_ok'] and t['geometry_full'])
        out.append(dict(arm=a,id=k,seed=s,mode=mode,rank=q['rank'],native=q['native'],safety=q['safety'],score=q['score'],
           ordinal1=L.Y[k]['ordinal1'],status=r['status'] if mode=='v4' else 'raw',ccd=key,site=g['n_pocket'],**g,**t,
           geo2=g['lrms']<2.,valid=t['safe'] and g['lrms']<2.,valid4=t['safe'] and g['lrms']<4.))
    return out
def pairdelta(A,B,idx,key):
    (x,a),(y,b)=A,B
    p,q=[np.asarray([d[i,"C1'"] for i in idx],np.float64) for d in (x,y)]
    u,v=p.mean(0),q.mean(0);R,_=Rotation.align_vectors(q-v,p-u)
    def rms(t):return float(np.sqrt(np.mean(np.sum(t*t,axis=-1))))
    c1=rms(R.apply(p-u)+v-q);lig=R.apply(a-u)+v
    d=[rms(lig[ix]-b) for ix in L.G[key]['perms']]
    return dict(pocket=c1,ligand=min(d),perm=int(np.argmin(d)),center=float(np.linalg.norm(lig.mean(0)-b.mean(0))))
def best(rows,field):
    return min([z for z in rows if z[field]],key=lambda q:(q['lrms'],q['seed']),default=None)
def one(q,t):return q[t] if q else None
def analyse(rows):
    idx={(r['arm'],r['id'],r['seed'],r['mode']):r for r in rows}
    assert len(idx)==240
    summary=[];pairs=[];across=[];choices=[]
    for k,m in itertools.product(KG,['raw','v4']):
        ref=idx['S0',k,SD[0],m];ix=ref['pocket1'];key=ref['ccd']
        poses={(a,s):pose((a,k,s),m) for a,s in itertools.product(AA,SD)}
        for a in AA:
            subrows=[idx[a,k,s,m] for s in SD]
            assert all(q['pocket1']==ix for q in subrows)
            local=[]
            for i,j in itertools.combinations(SD,2):
                z=pairdelta(poses[a,i],poses[a,j],ix,key)
                local.append(z);pairs.append(dict(arm=a,id=k,mode=m,s1=i,s2=j,**z))
            if a!='S0':
                for s in SD:
                    z=pairdelta(poses['S0',s],poses[a,s],ix,key)
                    across.append(dict(arm=a,id=k,mode=m,seed=s,**z,delta_lrms=idx[a,k,s,m]['lrms']-idx['S0',k,s,m]['lrms']))
            err=[q['lrms'] for q in subrows]
            native,=[q for q in subrows if q['native']]
            safe=next((q for q in subrows if q['safety']),None)
            assert safe==min([q for q in subrows if q['safe']],key=lambda q:q['rank'],default=None)
            b=best(subrows,'safe');h=best(subrows,'valid')
            for name,q in [('native',native),('safety',safe),('best_safe',b)]:
                choices.append(dict(arm=a,id=k,mode=m,selection=name,seed=one(q,'seed'),lrms=one(q,'lrms'),safe=one(q,'safe'),valid=bool(q and q['valid']),pli=one(q,'pli'),probe=one(q,'probe_clashes')))
            metrics={tag+'_'+n:f([d[tag] for d in local]) for tag in ['ligand','pocket','center'] for n,f in [('mean',mean),('med',median),('max',max),('min',min)]}
            summary.append(dict(arm=a,id=k,mode=m,prev=k in GOOD,n_safe=sum(q['safe'] for q in subrows),n_valid=sum(q['valid'] for q in subrows),
               any_valid=bool(h),valid_seeds=[q['seed'] for q in subrows if q['valid']],best_safe=one(b,'lrms'),best_seed=one(b,'seed'),best_rank=one(b,'rank'),
               native_seed=native['seed'],native_lrms=native['lrms'],native_valid=native['valid'],safety_seed=one(safe,'seed'),safety_lrms=one(safe,'lrms'),safety_valid=bool(safe and safe['valid']),
               min_lrms=min(err),max_lrms=max(err),span=max(err)-min(err),sd=pstdev(err),sample_sd=stdev(err),n_pairs=len(local),**metrics))
    assert len(pairs)==480 and len(across)==160
    for name,rs in [('pairs',pairs),('cross_arm',across),('target',summary),('choice',choices)]:
        put(D/(name+'.json'),rs);tab(D/(name+'.tsv'),rs)
    sets=[];deltas=[]
    for a,pick in itertools.product(AA,['all','native','safety']):
        for k,s in itertools.product(KG,SD):
            r=idx[a,k,s,'v4'];w=idx[a,k,s,'raw']
            if pick!='all' and not r[pick]:continue
            deltas.append(dict(arm=a,id=k,seed=s,pick=pick,prior=k in GOOD,raw=w['valid'],v4=r['valid'],probe0=w['probe_clashes'],probe1=r['probe_clashes'],
                dprobe=r['probe_clashes']-w['probe_clashes'],dpli=r['pli']-w['pli'],dlrms=r['lrms']-w['lrms'],dclashscore=r['clashscore']-w['clashscore']))
        z=[r for r in deltas if r['arm']==a and r['pick']==pick]
        y=[idx[a,r['id'],r['seed'],'v4'] for r in z];o=[idx[a,r['id'],r['seed'],'raw'] for r in z]
        n=len(z);valids={r['id'] for r in y if r['valid']};raw={r['id'] for r in o if r['valid']}
        risk=list(sorted({r['id'] for r in z if r['raw'] and not r['v4']}))
        dpli=mean(q['dpli'] for q in z) if n else None
        sets.append(dict(arm=a,pick=pick,n=n,empty=sorted(set(KG)-{q['id'] for q in y}),raw_valid=sum(q['valid'] for q in o),v4_valid=sum(q['valid'] for q in y),n_valid=len(valids),hits=sorted(valids),
           new=sorted(valids-GOOD),lost=sorted(GOOD-valids),v4_loss=risk,raw_hits=sorted(raw),n_safe=sum(r['safe'] for r in y),probe_raw=sum(q['probe0'] for q in z),probe_v4=sum(q['probe1'] for q in z),
           dprobe=sum(q['dprobe'] for q in z),probe_worse=sum(q['dprobe']>0 for q in z),dpli=dpli,dclashscore=mean(q['dclashscore'] for q in z) if n else None,
           pli=mean(r['pli'] for r in y) if n else None,clashscore=mean(r['clashscore'] for r in y) if n else None,all_three=GOOD<=valids))
    for w in sets:
        baseline=next(r for r in sets if r['arm']=='S0' and r['pick']==w['pick'])
        w['vsS0_pli']=w['pli']-baseline['pli'] if w['n'] and baseline['n'] else None
        w['vsS0_probe']=w['probe_v4']-baseline['probe_v4'] if w['n']==baseline['n'] else None
        w['candidate_go']=bool(w['n']==baseline['n'] and w['pick']!='all' and w['new'] and w['all_three'] and not w['v4_loss'] and w['n_valid']>baseline['n_valid'] and w['dpli']>=-.01 and w['dprobe']<=0)
    harm=[]
    for a in AA[1:]:
        for k,s in itertools.product(KG,SD):
            base=idx['S0',k,s,'v4'];q=idx[a,k,s,'v4']
            if base['valid']!=q['valid']:harm.append(dict(id=k,arm=a,seed=s,base=base['valid'],new=q['valid'],base_lrms=base['lrms'],new_lrms=q['lrms'],safe=q['safe'],fail=q['pb_failed']))
    put(D/'paired_harm.json',harm)
    for name,rs in [('gates',sets),('delta',deltas)]:
        put(D/(name+'.json'),rs);tab(D/(name+'.tsv'),rs)
    for r in sets:print(*[r[k] for k in ('arm','pick','n','v4_valid','hits','new','lost','dprobe','dpli','candidate_go')])
    print('Scored',len(rows),len(pairs),len(across),'changes',len(harm))
if __name__=='__main__':
    while not all((D/q).is_file() for q in ['tapes.json','native.json','blind_selection.json']):stop();time.sleep(5)
    blind={(v['arm'],v['id'],v['seed'],v['mode']):v for v in load(D/'blind_selection.json')}
    assert len(blind)==240
    put(D/'score_inputs.json',{f:sha(D/f) for f in ['tapes.json','native.json','blind_selection.json','score79.py','blind_safety.py']})
    with ProcessPoolExecutor(3) as pool:rows=sum(pool.map(score,ALL),[])
    put(D/'scores.json',rows)
    if not (D/'scores.tsv').exists():tab(D/'scores.tsv',rows)
    analyse(rows)
