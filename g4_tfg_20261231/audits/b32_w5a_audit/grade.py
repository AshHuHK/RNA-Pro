"""Independent reference and self-closure audit. Do not import into generation or selection."""
from common32 import *
from execution import tail,read_job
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
def command(x,q,ion):
    if not q:return dict(self_path=False,self_rings=0,self_edges=0,coord_contacts=None,self_valid_ids=[])
    g=frozen.rings(x,q)
    v=[i for i,r in enumerate(q) if frozen.rings(x,[r])['valid']]
    assert g['valid']==len(v)
    return dict(self_path=bool(g['path_ok']),self_rings=len(v),self_edges=g['hits'],coord_contacts=coord(x,ion,q),
                self_valid_ids=v,self_plane=g['plane'],self_stack=g['stacks'],self_dist=g['dist'])
def topology(x,q,y,un,cmd,ion):
    cq=oriented(q);cy=oriented(y)
    truth=set(cy);actual=set(cq)
    recalled=[i for i,r in enumerate(y) if frozen.rings(x,[r])['valid']]
    assigned=[i for i,r in enumerate(cy) if r in actual]
    allg=oriented(un['allG_rings']);present=[i for i,r in enumerate(cy) if r in allg]
    assert recalled==present
    return dict(coverage=covers(q,y),exact=len(q)==len(y) and covers(q,y),layer_identity=actual==truth,
                hit_layers=assigned,member_hits=len(set(sum(q,[]))&set(sum(y,[]))),edge_overlap=len(edge(q)&edge(y)),
                recovered=recalled,new_layers=sorted(set(recalled)-set(assigned)),
                self_off_ref=[i for i in cmd['self_valid_ids'] if cq[i] not in truth],
                unmasked_off_ref=sum(c not in truth for c in allg),coord_reference=coord(x,ion,y))
def grade(job):
    k,tag=job;d,m=read_job(k,tag);seq=IDX[k]['seq'];q=m['rings']
    tel=tail(d);result=[]
    for st in STAGES:
        r=score9.measure(k,Z,m['entity'],m['eff_amp'],st,d,m,'Wave5A')
        assert r['tape']==sha(tape(k,m['entity'])) and r['nlink']==len(seq)-1
        with np.load(d/(st+'.npz')) as z:x=frozen.atoms(z,0,seq)
        ext=frozen.rings(x,extended(k))
        assert ext['valid']==r['ext_valid'] and ext['hits']==r['ext_hits']
        ion=ions(d,st) if m['entity']=='K2' else np.empty((0,3))
        un=unmasked(x,seq,cand[k]['m']);cmd=command(x,q,ion)
        r.update(**qmap(k,tag),**tel,**cmd,**un,q=q,stage=st,source_sha=sha(d/'SHA256SUMS'),
                 ext_path_ok=bool(ext['path_ok']),ext_safe_valid_full=ext['valid'] if r['safe7_full'] else 0,
                 ext_safe_path_full=bool(ext['path_ok'] and r['safe7_full']),pairs=clash_details(x,seq,ion,r),
                 pred_sha=sha(d/(st+'.npz')))
        if st=='polished':assert tel['last_bad']==r['outliers']+r['c1_wrong']+r['short_lt13']+r['break_gt2']
        for prefix,y in [('',primary(k)),('ext_',extended(k))]:
            info=topology(x,q,y,un,cmd,ion)
            assert len(info['recovered'])==r[prefix+'valid']
            info.update(bound(frozen.rings(x,y)))
            r.update({prefix+f:v for f,v in info.items()})
        result.append(r)
    return result
SAFETY_KEYS={'all_clash_lt15':'full_lt15','all_clash_lt20':'full_lt20','ion_clash_lt15':'ion_lt15',
 'ion_clash_lt20':'ion_lt20','clash_lt15':'lt15','clash_lt20':'lt20','o3p_gt2':'break_gt2',
 'o3p_lt13':'short_lt13','o3p_missing':'missing_link','c1_chirality_nonpos':'c1_wrong',
 'ccd_bond_outliers':'outliers','ccd_bonds':'bonds','added_H':'added_H','probe_clashes':'probe_clashes',
 'probe_atoms':'probe_atoms','o3p_out_152_170':'out152_170','all_safety_ok':'safe7_full','safety_ok':'safe7'}
def compare(recs,mode):
    orig=load(D/'original_locked.json')['targets']
    ctrl_data=load(D/'wrong_locked.json')['targets'] if mode!='original' else {}
    archive={(r['id'],'A'+r['slot'],r['state']):r for r in rows(A/'verify/safety.tsv')}
    report=[]
    for z in recs:
        k,t,s=z['id'],z['tag'],z['stage'];fp={};ge={}
        if t[0]=='A':
            a=archive[k,t,s]
            fp={i:(a[i]=='True' if a[i] in ['True','False'] else int(a[i])) for i in SAFETY_KEYS}
            fp['clashscore']=float(a['clashscore'])
        if s=='polished' and t[0] in ('A','W'):
            a=(orig if t[0]=='A' else ctrl_data)[k]['slots'][t[1:]]
            assert a['manifest_sha256']==z['source_sha']
            fp.update({i:a['gates'][i] if i in a['gates'] else a['probe'][i] for i in SAFETY_KEYS})
            fp['clashscore']=a['clashscore']
            ge={i:a[i] for i in ('self_path','self_rings','self_edges','coord_contacts','ranking_score','unmasked_path','unmasked_rings') if i in a}
        if not fp:continue
        dif={i:[a,z[SAFETY_KEYS[i]]] for i,a in fp.items() if i!='clashscore' and z[SAFETY_KEYS[i]]!=a}
        flips={i:[a,z[i]] for i,a in ge.items() if a!=z[i]}
        report.append(dict(id=k,tag=t,stage=s,safety_counts=len(fp)-1,safety_delta=dif,feature_count=len(ge),
                           feature_delta=flips,probe_abs_diff=abs(fp['clashscore']-z['clashscore'])))
    return report
def run(mode):
    assert mode in ('original','wrong','repeat')
    method_locks()
    checked(D,'readout.sha256');checked(D,'endpoint_method.sha256')
    grid={'original':mainjobs(),'wrong':ctrl(),'repeat':mainjobs()+ctrl()}[mode]
    if mode!='original':assert (D/'wrong_locked.json').is_file()
    result=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for j,r in zip(grid,ex.map(grade,grid)):
            result.extend(r)
            print('verified',len(result),j)
    report=compare(result,mode)
    assert len(report)=={'original':200,'wrong':42,'repeat':242}[mode]
    print('Match counts',len(report),'gates',sum(bool(r['safety_delta']) for r in report),'features',
          sum(bool(r['feature_delta']) for r in report),'max_probe_error',max(r['probe_abs_diff'] for r in report))
    if mode=='repeat':
        assert dumps(result)==dumps(load(D/'original_endpoints.json')+load(D/'wrong_endpoints.json'))
        print('Full repeat identical',len(result))
    else:
        save(mode+'_endpoints',result);out(mode+'_consistency',report)
if __name__=='__main__':run(sys.argv[1])
