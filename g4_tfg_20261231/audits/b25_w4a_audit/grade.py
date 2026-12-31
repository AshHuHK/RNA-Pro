"""Fixed prior evaluator. All raw and polished endpoints, including failures and repetition."""
from shared import *
from scipy.spatial import cKDTree
from common12 import gate
from wrong_import import jmax

def inputs():
    # Independent validation, from reference memberships only AFTER RFM and B inference locks.
    a=load(A/'inputs_a1/A1_ext.json')
    short=load(A/'inputs_a1/A1_7Q48_8.json')
    assert a=={k:sorted(bases(k)) for k in IDS} and short=={'7Q48':sorted(bases('7Q48',False))}
    assert load(A/'inputs_a1/m.json')=={k:len(ex(k)) for k in IDS}
    assert sum(map(lambda k:len(ex(k)),IDS))==34 and sum(len(IDX[k]['rings0']) for k in IDS)==30
    rows=[]
    for uid,u in R.items():
        k=u['id'];v=u['S'];seq=IDX[k]['seq'];j=jmax(seq,v)
        jj=[t for t in plan if t['uid']==uid and t['tag']=='J']
        assert (j is None)==(not jj)
        assert all(t['S']==j for t in jj)
        assert {t['arm'] for t in jj}==({'T','C'} if M['A1_ext'][k]==uid else {'T'}) if j else not jj
        # Direct replication of the max-replacement construction.
        def rank(i):return hashlib.sha256(('W4J.v1|'+seq+'|'+str(i)).encode()).hexdigest(),i
        complement={i for i,x in enumerate(seq) if x=='G'}-set(v)
        n=min(len(v),len(complement))
        assert (j==sorted(sorted(v,key=rank)[:len(v)-n]+sorted(complement,key=rank)[:n])) if n else j is None
        tp=lambda z,b:len(set(z)&bases(k,b))
        rows.append(dict(id=k,uid=uid,branches=[b for b,z in M.items() if z.get(k)==uid],nG=seq.count('G'),
                    n_main=len(bases(k,False)),n_ext=len(bases(k)),n=len(v),S=v,main_tp=tp(v,False),ext_tp=tp(v,True),
                    ext_exact=set(v)==bases(k),n_replaced=n,J=j,main_J_tp=tp(j,False) if j else None,
                    ext_J_tp=tp(j,True) if j else None))
    return rows
def paircheck(a,b):
    checked(a);checked(b);z={}
    for name in ('force.npy','raw.npz','polished.npz','raw_ions.npz','polished_ions.npz'):
        def get(p):
            if name.endswith('.npy'):return np.load(p/name,allow_pickle=False)
            with np.load(p/name,allow_pickle=False) as v:return v['xyz']
        x=get(a);y=get(b);delta=float(np.abs(x-y).max())
        assert delta==0.0 and x.tobytes()==y.tobytes() and sha(a/name)==sha(b/name)
        z[name]=dict(max_diff=delta,shape=x.shape,sha256=sha(a/name))
    for name in ('step_stats.json','diagnostics.json','tail.json','raw_conf.json','polished_conf.json'):
        assert sha(a/name)==sha(b/name)
    def physics(p):
        r=load(p/'forces.json');assert len(r)==66
        for q in r:assert q.pop('force_s')>=0
        return r
    assert physics(a)==physics(b)
    return z
def cross():
    z={}
    for j in grid():
        q,k,uid,e,arm,s=j
        if q=='replica':
            a=A/'results'/k/str(Z)/uid/'T';b=folder(j)
            sent=load(a/'meta.json')['S_input'];sc=load(a.with_name('T_shuffle')/'meta.json')['S_input']
            assert sent!=sc and s!=sc and s!=sent and sorted(s)==sorted(sc)==sent
            z[uid]=dict(id=k,original=sent,shuffle_A=sc,shuffle_B=s,same_card=paircheck(a,a.with_name('T_shuffle')),cross=paircheck(a,b))
    assert set(z)=={'u18','u25'}
    return z
def clash_details(x,seq,p,st,r):
    keys=list(x);coords=np.array([x[k] for k in keys])
    with np.load(p/(st+'_ions.npz')) as f:ions=f['xyz'][0].astype(float)
    labels=[(seq[i]+str(i+1),a) for i,a in keys]+[('ion1',''),('ion2','')]
    vals=np.concatenate((coords,ions));pairs=[]
    for a,b in cKDTree(vals).query_pairs(2.):
        if b<len(keys):
            (i,u),(j,v)=keys[a],keys[b]
            if i==j or (j-i==1 and (u,v)==("O3'",'P')) or (i-j==1 and (v,u)==("O3'",'P')):continue
        dist=float(np.linalg.norm(vals[a]-vals[b]))
        if dist<2:pairs.append([dist,*labels[a],*labels[b]])
    assert len(pairs)==r['full_lt20'] and sum(z[0]<1.5 for z in pairs)==r['full_lt15']
    return sorted(pairs)
def tail(p,m):
    l=load(p/'tail.json')
    assert len(l)==m['tail_slots']==40
    if m['arm']=='NoForceV2':assert m['vjps']==0 and load(p/'step_stats.json')==[] and 'updates' not in m
    else:assert m['updates']==200
    assert [x['i'] for x in l]==list(range(160,200))
    for v in l:
        assert v['microsteps']==len(v['backtracks'])==4 and v['max_atom_move']<=.1001
        assert sum(v['backtracks'])==v['rollbacks'] and v['rejected']==v['backtracks'].count(5)
    return dict(rollbacks=sum(v['rollbacks'] for v in l),rejected=sum(v['rejected'] for v in l),
                tail_bad=sum(v['bad_end']>0 for v in l),last_bad=l[-1]['bad_end'])
def grade(j):
    q,k,uid,e,arm,s=j;p,m=read_job(j);seq=IDX[k]['seq']
    tel=tail(p,m);v=[]
    for st in STAGES:
        r=score9.measure(k,Z,e,m['eff_amp'],st,p,m,q)
        assert r['tape']==sha(data(k,e)) and r['nlink']==len(seq)-1
        with np.load(p/(st+'.npz')) as z:x=frozen.atoms(z,0,seq)
        ext=frozen.rings(x,ex(k))
        assert ext['valid']==r['ext_valid'] and ext['hits']==r['ext_hits']
        r.update(ext_safe_valid_full=r['ext_valid'] if r['safe7_full'] else 0,ext_safe_path_full=bool(ext['path_ok'] and r['safe7_full']))
        if st=='polished':assert tel['last_bad']==r['outliers']+r['c1_wrong']+r['short_lt13']+r['break_gt2']
        for prefix,rings in [('',IDX[k]['rings0']),('ext_',ex(k))]:
            recovered=[i for i,z in enumerate(rings) if frozen.rings(x,[z])['valid']]
            assert len(recovered)==r[prefix+'valid']
            r[prefix+'recovered']=recovered
            r[prefix+'missing_input_recovered']=[i for i in recovered if not set(rings[i])<=set(s)]
        r.update(record(j),**tel,stage=st,source_sha=sha(p/'SHA256SUMS'),pairs=clash_details(x,seq,p,st,r),**bound(r))
        r.update({'ext_'+kk:vv for kk,vv in bound(ext).items()})
        v.append(r)
    return v
def verify(rs):
    src=tab(A/'cpu/results_safety.tsv')
    expected={(r['id'],r['uid'],r['arm'],r['state']):r for r in src}
    fields={'all_clash_lt15':'full_lt15','all_clash_lt20':'full_lt20','ion_clash_lt15':'ion_lt15',
           'ion_clash_lt20':'ion_lt20','clash_lt15':'lt15','clash_lt20':'lt20','o3p_gt2':'break_gt2',
           'o3p_lt13':'short_lt13','o3p_missing':'missing_link','c1_chirality_nonpos':'c1_wrong',
           'ccd_bond_outliers':'outliers','ccd_bonds':'bonds','added_H':'added_H','probe_clashes':'probe_clashes',
           'probe_atoms':'probe_atoms','o3p_out_152_170':'out152_170'}
    archived={(r['id'],r['entity'],r['stage']):r for r in load(B12/'endpoints.json') if
              r['seed']==Z and r['arm']=='NoForceV2'}
    report=[]
    for r in rs:
        if r['run']=='S':
            a=expected[r['id'],r['uid'],r['arm'],r['stage']]
            for k,v in fields.items():assert int(a[k])==r[v],(k,v,a[k],r[v],r['trajectory'])
            assert a['all_safety_ok']==str(r['safe7_full']) and a['safety_ok']==str(r['safe7'])
            delta=abs(float(a['clashscore'])-r['clashscore'])
            assert delta<1e-8
            report.append(dict(trajectory=r['trajectory'],stage=r['stage'],matches=len(fields)+2,probe_absdiff=delta))
        if r['run']=='F':
            b=archived[r['id'],r['entity'],r['stage']]
            for name in ('pred_sha','tape','safe7_full','full_lt15','full_lt20','hits','valid','safe_path_full','ext_valid','rms_core_AA','clashscore'):
                assert b[name]==r[name],(name,r['trajectory'])
    return report
def execute(mode):
    if mode=='sample':
        a=list(grid());ix=[0,1,14,15,45,64,65]
        for i in ix:
            j=a[i]
            if not (folder(j)/'SHA256SUMS').exists():continue
            rs=grade(j);verify(rs);print('smoke',ikey(j),len(json.dumps(rs,default=js,allow_nan=False)))
        return
    if mode=='main':
        selected=[j for j in grid() if j[0] in ('S','F','replica')]
    elif mode=='controls':selected=[j for j in grid() if j[0] in ('J','ion')]
    elif mode=='repeat':selected=list(grid())
    else:raise ValueError(mode)
    assert all((folder(j)/'SHA256SUMS').is_file() for j in selected)
    dest=D/(mode+'_endpoints.json');assert not dest.exists() and not (D/'SHA256SUMS').exists()
    rs=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,recs in zip(selected,pool.map(grade,selected)):
            assert len(recs)==2
            rs+=recs;print('CHECKED',len(rs),ikey(j))
    comp=verify(rs)
    if mode=='main':
        assert len(comp)==100 and len(rs)==132
        out('cross_safety',comp);save_json('cross',cross());out('members',inputs())
    if mode=='controls':assert len(rs)==58
    if mode=='repeat':
        assert len(rs)==190
        assert json.loads(json.dumps(rs,default=js,allow_nan=False))==load(D/'main_endpoints.json')+load(D/'controls_endpoints.json')
        print('exact repeat 190 endpoints');return
    save_json(mode+'_endpoints',rs)
    print(mode,sha(dest))
if __name__=='__main__':execute(sys.argv[1])
