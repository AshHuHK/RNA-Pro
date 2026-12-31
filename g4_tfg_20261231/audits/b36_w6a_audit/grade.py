"""Strictly offline. FP64 geometry and frozen Reduce and Probe, without engine imports."""
from execution import *
from scipy.spatial import cKDTree
def ions(p,st):
    with np.load(p/(st+'_ions.npz')) as data:return data['xyz'][0].astype(float)
def clash_details(x,seq,ion,r):
    keys=list(x);pts=np.array([x[key] for key in keys])
    labels=[(seq[i]+str(i+1),a) for i,a in keys]+[('ion1',''),('ion2','')]
    vals=np.concatenate((pts,ion));pairs=[]
    for a,b in cKDTree(vals).query_pairs(2.):
        if b<len(keys):
            (i,u),(j,v)=keys[a],keys[b]
            if i==j or (j-i==1 and (u,v)==("O3'",'P')) or (i-j==1 and (v,u)==("O3'",'P')):continue
        dist=float(np.linalg.norm(vals[a]-vals[b]))
        if dist<2:pairs.append([dist,*labels[a],*labels[b]])
    assert len(pairs)==r['full_lt20'] and sum(z[0]<1.5 for z in pairs)==r['full_lt15']
    return sorted(pairs)
def coord(x,ions,Q):
    if len(ions)==0 or not Q:return None
    scores=[]
    for alloc in permutations(range(2),len(Q)-1):
        hits=0
        for i,z in enumerate(alloc):
            for pos in Q[i]+Q[i+1]:
                hits+=int(2.5<=np.linalg.norm(x[pos,'O6']-ions[z])<=3.2)
        scores.append(hits)
    return max(scores)
def unmasked(x,seq,m):
    valid=[q for q in frozen.cycles(x,[i for i,b in enumerate(seq) if b=='G']) if frozen.rings(x,[q])['valid']]
    n=0;path=False
    for size in range(1,min(m,len(valid))+1):
        for rings in combinations(valid,size):
            if len(set(sum(rings,[])))!=4*size:continue
            n=size
            if size==m and any(frozen.rings(x,order)['path_ok'] for order in permutations(rings)):path=True
    return dict(unmasked_rings=n,unmasked_path=path,allG_rings=valid)
SAFETY_KEYS={'all_clash_lt15':'full_lt15','all_clash_lt20':'full_lt20','ion_clash_lt15':'ion_lt15',
 'ion_clash_lt20':'ion_lt20','clash_lt15':'lt15','clash_lt20':'lt20','o3p_gt2':'break_gt2',
 'o3p_lt13':'short_lt13','o3p_missing':'missing_link','c1_chirality_nonpos':'c1_wrong',
 'ccd_bond_outliers':'outliers','ccd_bonds':'bonds','added_H':'added_H','probe_clashes':'probe_clashes',
 'probe_atoms':'probe_atoms','o3p_out_152_170':'out152_170','all_safety_ok':'safe7_full','safety_ok':'safe7'}
def safety_rebuild(k,seq,x,d,st,e,m):
    y=frozen.safety(x,len(seq));y.update(bonds.audit(x,seq))
    assert y['missing_intra']==0
    y['c1_wrong']=sum(frozen.determinant(x,i,c)<=0 for i,c in enumerate(seq))
    y['ion_lt15']=y['ion_lt20']=0
    if e=='K2':
        with np.load(d/(st+'_ions.npz')) as ion:
            w=ion['xyz']
            assert w.shape==(1,2,3) and w.dtype==np.float32 and np.isfinite(w).all() and list(ion['element'])==['K','K']
            a,b=w[0].astype(float)
        pts=np.array(list(x.values()))
        ds=np.concatenate((np.linalg.norm(pts-a,axis=1),np.linalg.norm(pts-b,axis=1),[np.linalg.norm(a-b)]))
        y.update(ion_lt15=int((ds<1.5).sum()),ion_lt20=int((ds<2).sum()),min_ion_A=float(ds.min()))
    y.update(full_lt15=y['lt15']+y['ion_lt15'],full_lt20=y['lt20']+y['ion_lt20'])
    y['safe7']=not any(y[v] for v in ('lt15','lt20','missing_link','short_lt13','break_gt2','c1_wrong','outliers'))
    y['safe7_full']=y['safe7'] and not y['ion_lt20']
    for theirs,ours in [('clash_lt15','lt15'),('clash_lt20','lt20'),('o3p_gt2','break_gt2'),('o3p_lt13','short_lt13'),
        ('o3p_missing','missing_link'),('c1_chirality_nonpos','c1_wrong'),('ccd_bond_outliers','outliers'),
        ('ccd_bonds','bonds'),('safety_ok','safe7'),('ion_clash_lt15','ion_lt15'),('ion_clash_lt20','ion_lt20'),
        ('all_safety_ok','safe7_full'),('all_clash_lt15','full_lt15'),('all_clash_lt20','full_lt20')]:
        assert m[st][theirs]==y[ours],(k,st,theirs,m[st][theirs],y[ours])
    y.update(allatom.assess_probe(x,seq))
    return y
def f1(a,b):
    a,b=map(lambda q:{tuple(v) for v in q},(a,b))
    return 2*len(a&b)/(len(a)+len(b)) if a or b else 1.
def comparison(z):
    references=refs
    seq=refs[z['id']]['sequence']
    with np.load(T/z['source']) as b:x=frozen.atoms(b,0,seq)
    rows=[]
    for k,r in references.items():
        if r['rep']!=z['id']:continue
        assert seq==r['sequence']
        with np.load(B18/'references'/(k+'.npz')) as data:y=frozen.atoms(data)
        common=sorted(set(x)&set(y));keys=[v for v in common if v[1]=="C1'"]
        assert len(keys)==r['n_c1']
        ld=frozen.lddt(x,y,common)
        pred=frozen.cww(x,seq,r['observed'])
        row={f:r[f] for f in ['rep','id','panel','ordinal1','cluster','length','n_c1','n_observed','missing_c1','n_G']}
        row.update({f:z[f] for f in ['entity','stage','safe7_full','lt15','lt20','ion_lt15','ion_lt20','full_lt15','full_lt20','short_lt13','break_gt2','missing_link','out152_170','c1_wrong','outliers','gg','cycles','valid_rings','paths','probe_clashes','clashscore','probe_worst','min_link','max_link','tape','ref_tape','pred_sha']})
        row.update(representative=k==r['rep'],common_atoms=len(common),rms_C1=frozen.rms(x,y,keys),**ld,
            ref_gg=r['gg'],ref_cycles=r['cycles'],ref_paths=r['paths'],ref_cww=r['n_cww'],pred_cww=len(pred),cww_pred=pred,
            cww_f1=f1(pred,r['cww']),geo_f1=f1(pred,r['cww_geo']),reference_self=f1(r['cww_geo'],r['cww']))
        rows.append(row)
    assert rows
    return rows
def grade(j):
    v,k,s,e=j;p=arm(*j);m=load(p/'meta.json');t=tail(p)
    result=[];q=seq(k)
    for st in STAGES:
        pred=p/(st+'.npz')
        with np.load(pred) as data:
            x=frozen.atoms(data,0,q)
            assert data['xyz'].dtype==np.float32 and np.isfinite(data['xyz']).all()
        ion=ions(p,st) if e!='RNA' else np.empty((0,3))
        if k in NEG:
            r=safety_rebuild(k,q,x,p,st,e,m)
            r.update(scan(x,q),ranking_score=load(p/(st+'_conf.json'))['ranking_score'])
            r.update(tape=m['tape_sha'],ref_tape=m['rna_tape_sha'],source=str(pred.relative_to(T)))
        else:
            r=score9.measure(k,s,e,0.,st,p,m,'wave6')
            assert r['nlink']==len(q)-1 and r['ref_tape']==m['rna_tape_sha']
            ext=frozen.rings(x,extended(k))
            assert ext['valid']==r['ext_valid'] and ext['hits']==r['ext_hits']
            r.update(ext_path_ok=bool(ext['path_ok']),ext_safe_valid_full=ext['valid'] if r['safe7_full'] else 0,
                     ext_safe_path_full=bool(ext['path_ok'] and r['safe7_full']),n_c1=IDX[k]['c1'],length=len(q),
                     cww_recall=r['cww_tp']/r['cww_gold'] if r['cww_gold'] else None,
                     pure=not bool(IDX[k]['cww0']),**unmasked(x,q,len(extended(k))))
            for prefix,y in [('',primary(k)),('ext_',extended(k))]:
                recovered=[i for i,z in enumerate(y) if frozen.rings(x,[z])['valid']]
                assert len(recovered)==r[prefix+'valid']
                r[prefix+'safe_hits']=r[prefix+'hits'] if r['safe7_full'] else 0
                r[prefix+'recovered']=recovered
                r[prefix+'O6contacts']=coord(x,ion,y)
                r[prefix+'safe_fraction']=r[prefix+'safe_valid_full']/len(y)
                r.update({prefix+a:b for a,b in bound(frozen.rings(x,y)).items()})
        assert len(x)+len(ion)==m['atoms']
        r.update(version=v,id=k,stage=st,seed=s,entity=e,**t,pairs=clash_details(x,q,ion,r),
                 instance_sha=sha(p/'SHA256SUMS'),pred_sha=sha(pred),n_G=q.count('G'))
        assert st=='raw' or t['last_bad']==r['outliers']+r['c1_wrong']+r['short_lt13']+r['break_gt2']
        if k in NEG:r['chains']=comparison(r)
        result.append(r)
    return result
def close(a,b):
    if a is None:return b==''
    if isinstance(a,(float,np.floating)):return math.isclose(a,float(b),abs_tol=1.e-10,rel_tol=1.e-10)
    return str(a)==b
@lru_cache(None)
def tables():
    a={(r['id'],int(r['seed']),r['entity'],r['state']):r for r in rows(A/'verify/safety_confidence.tsv')}
    b={(r['id'],r['entity'],r['stage']):r for r in rows(B12/'all.tsv') if int(r['seed'])==Y and r['arm'] in ('RepairOnlyV2','NoForceV2') and r['eff_amp']=='0.0'}
    c={(r['id'],r['entity'],r['stage']):r for r in rows(B32/'endpoints.tsv') if r['tag'] in ('A0','RNA')}
    d={(r['id'],r['entity'],r['stage']):r for r in rows(B18/'negative_chains.tsv') if r['panel']=='Post21'}
    assert (len(a),len(b),len(c),len(d))==(132,72,48,24)
    return a,b,c,d
def consistency(r):
    a,b,c,d=tables()
    v,k,s,e,t=[r[key] for key in ('version','id','seed','entity','stage')]
    h=(k,e,t);details=[]
    if v=='v2':
        orig=a[k,s,e,t]
        assert not json.loads(orig['gpu_differences'])
        for f,f2 in {**SAFETY_KEYS,'clashscore':'clashscore','ranking_score':'ranking_score','probe_worst':'probe_worst'}.items():
            assert close(r[f2],orig[f]),(v,h,f,r[f2],orig[f])
        details.append(dict(version=v,id=k,entity=e,seed=s,stage=t,archive='A35',n_checks=len(SAFETY_KEYS)+3))
    elif v=='v05':
        if k in NEG:comp=[(z,d[z['id'],e,t],'B18') for z in r['chains']]
        else:comp=[(r,(b if s==Y else c)[h],'B12' if s==Y else 'B32')]
        for y,orig,archive in comp:
            metrics=['safe7_full','full_lt15','full_lt20','short_lt13','break_gt2','missing_link','outliers','c1_wrong',
                     'probe_clashes','clashscore','rms_C1','lddt30','pred_sha','tape']
            if k in NEG:metrics+=['gg','cycles','valid_rings','paths','cww_f1']
            else:metrics+=['hits','valid','safe_valid_full','safe_path_full','ext_valid','ext_hits','rms_core_AA','ext_rms_core_AA','ranking_score']
            for f in metrics:
                assert close(y[f],orig[f]),(v,h,f,y[f],orig[f])
            details.append(dict(version=v,id=y['id'],entity=e,seed=s,stage=t,archive=archive,n_checks=len(metrics)))
    return details
def run(v,repeat=False):
    check_process()
    jobs=list(grid(v));inv=rows(D/(v+'_execution.tsv'))
    assert len(jobs)==len(inv)
    assert all(z['manifest']==sha(arm(*j)/'SHA256SUMS') and z['tape']==sha(tape(*j)) for j,z in zip(jobs,inv))
    with ProcessPoolExecutor(max_workers=4) as workers:recs=[r for pair in workers.map(grade,jobs) for r in pair]
    assert len(recs)==len(jobs)*2
    details=[z for r in recs for z in consistency(r)]
    print('PASS',v,'endpoints',len(recs),'checks vs lock',sum(u['n_checks'] for u in details))
    name=v+'_graded'
    if repeat:
        assert dumps(recs)==dumps(load(D/(name+'.json')))
        print('repeat identical',sha(D/(name+'.json')))
    else:
        if details:out(v+'_consistency',details)
        save(name,recs)
if __name__=='__main__':run(sys.argv[1],'--repeat' in sys.argv)
