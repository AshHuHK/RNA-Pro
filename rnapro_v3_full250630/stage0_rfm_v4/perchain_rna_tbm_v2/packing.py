"""Strict and expanded chain-local diagnostic packs, using the frozen SeqOnly scorer and V2 ABI."""
from base import *
import io,pickle
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
old=rd(T/'summary.json')
strict='tier_strict'
expanded='tier_expanded'
tierset=[strict,expanded]
pairridge=rd(ret.M2/'reranker_refit/pairridge.json')
def describe(q,z):
    adp.source_check(z)
    i=z['row_i'];r=lib[i]
    assert r['row']==i and legal(q,r) and q['pdb']!=r['pdb'] and q['sha']!=r['seq_sha256']
    assert r['seq_sha256']==z['seq_sha'] and r['snapshot_sha256']==z['snapshot_sha256']
    assert r['release_date']==z['release_date']<=z['last_local_revision']==r['last_local_revision']<=q['cut']==cutoff(q['date'])
    n,m,d=ret.mapping(q,r,z['m'],obs)
    assert (n,m,d)==(z['n_match'],z['n_aligned'],z['n_direct'])
    assert 0<=n<=m<=min(q['L'],r['length']) and m>=2 and 0<=d<=m and 50*n<=49*m
    score=float((np.array([z['feats'][j] for j in pairridge['keys']],dtype='f8')/np.asarray(pairridge['std']))@np.asarray(pairridge['coef']))
    assert score==z['t3'] and math.isfinite(score)
    L=q['L'];t=r['length'];s=r['seq_sha256'];a=q['sha']
    rf6=match(hits6[a],hits6[s])
    rf5=match(hits5[a],hits5[s])
    proof=dict(source='seqonly',n_match=n,n_aligned=m,n_direct=d,L=L,T=t,equal_sequence=False,missing_rinalmo=not z['has_ri'],t3_score=score,rfam=rf6)
    legacy=adp.decision(proof,policy['tau'])
    direct=10*d>=7*L
    common=bool(z['has_ri']) and d>=3
    if 20*n>19*m:
        sub='near_95_98'
        gate=common and direct and 2*m>=t and score>=.25
    elif 5*n<3*m:
        sub='rfam_remote'
        gate=common and 10*n>=3*m and score>=.15 and 20*m>=9*t and rf5 is not None
        proof['rfam']=rf5
    else:
        sub='strict'
        gate=common and score>=.25 and 2*m>=t and (direct or rf6 is not None)
    return dict(proof,key=q['key'],aid=q['aid'],query_pdb=q['pdb'],query_cutoff=q['cut'],pool_row=i,pdb=r['pdb'],
        seq_sha256=s,alias=r['alias'],release=r['release_date'],revision=r['last_local_revision'],donor_aid=r['asym_id_int'],
        snapshot_sha256=r['snapshot_sha256'],pkl_sha256=r['pkl_sha256'],features=z['feats'],
        seq_id=n/m,align_t_cov=m/t,direct_cov=d/L,sub_tier=sub,gate_pass=bool(gate),
        mapping_sha256=sha(z['m'].astype('<i4').tobytes()),frozen_reason=legacy)
def make_payload(tier,q,proof,hits):
    k=q['key'];K=len(hits);route=V/tier/'accepted'
    assert len(proof)==K<=4 and len({h['pdb'] for h in hits})==len({h['seq_sha'] for h in hits})==K
    subs=[p['sub_tier'] for p in proof]
    n_hi=subs.count('near_95_98')
    meta=dict(version='PerChain_Rfam15_v2_isolated',domain=q['domain'],aid=q['aid'],pdb=q['pdb'],key=k,seq_sha256=q['sha'],L=q['L'],query_date=q['date'],query_cutoff=q['cut'],K=K,n_std=K-n_hi,n_high=n_hi,
        tiers=['std_le95' if sub!='near_95_98' else 'near_95_98' for sub in subs],sub_tiers=subs,
        t3_scores=[round(h['t3'],6) for h in hits],hit_pdbs=[h['pdb'] for h in hits],hit_dates=[h['release_date'] for h in hits],
        hit_rev_dates=[h['last_local_revision'] for h in hits],hit_pool_rows=[int(h['row_i']) for h in hits],hit_seq_shas=[h['seq_sha'] for h in hits],
        hit_seq_ids=[round(h['feats']['seq_id'],4) for h in hits],hit_missing_rinalmo=[False]*K,relpath='npz/'+k[:2]+'/'+k+'.npz',payload_sha256=None)
    if not K:return meta
    arr=adp.materialize(q,hits)
    assert set(arr)==set(adp.TYPES)|set(adp.VECTOR)
    for field,v in arr.items():
        dtype=adp.TYPES[field][1] if field in adp.TYPES else adp.VECTOR[field]
        shape=(K,q['L'],*adp.TYPES[field][2]) if field in adp.TYPES else (K,)
        assert v.shape==shape and v.dtype==np.dtype(dtype) and np.isfinite(v).all()
    assert np.array_equal(arr['mapped_mask'],arr['template_index']>=0)
    for j,p in enumerate(proof):
        r=lib[p['pool_row']];m=arr['template_index'][j]
        n,t,d=ret.mapping(q,r,m,obs)
        assert (n,t,d)==(p['n_match'],p['n_aligned'],p['n_direct']) and sha(m.tobytes())==p['mapping_sha256']
        assert arr['seq_id'][j]==np.float32(n/t) and arr['coverage'][j]==np.float32(d/q['L']) and arr['align_coverage'][j]==np.float32(t/q['L']) and arr['t3_score'][j]==np.float32(p['t3_score']) and not arr['missing_rinalmo'][j]
        am=arr['atom_mask'][j];cf=arr['align_conf'][j]
        assert am[:,2].sum()==d and not am[m<0].any() and np.all((cf>0)<=am[:,2])
        for atom in range(4):
            mask=am[:,atom]
            assert np.array_equal(arr['coords'][j,mask,atom],obs[r['offset']+m[mask],atom])
    buf=io.BytesIO();np.savez_compressed(buf,**arr);data=buf.getvalue()
    path=route/meta['relpath']
    path.parent.mkdir(exist_ok=True,parents=True)
    write(path,data)
    meta['payload_sha256']=sha(data)
    return meta
compat='frozen_rule_control'
tierset.append(compat)
def pack_seq(h):
    raw=(V/'staging'/(h+'.pkl')).read_bytes()
    assert sha(raw)==manifest['hits'][h]
    out=[]
    for q,info,std,near in pickle.loads(raw):
        assert q==qbykey[q['key']] and q['sha']==h
        ls=[i for i,r in enumerate(lib) if legal(q,r)]
        assert len(ls)==info['n_legal'] and key(ls)==info['legal_sha256']
        assert len(std)<=20 and len(near)<=20 and all(z['row_i'] in ls for z in std+near)
        pairs=[(describe(q,z),z) for z in std+near]
        assert len(pairs)==len(set(z['row_i'] for _,z in pairs))
        spairs=[t for t in pairs if t[0]['sub_tier']=='strict' and t[0]['gate_pass']]
        xpairs=sorted([t for t in pairs if t[0]['sub_tier']!='strict' and t[0]['gate_pass']],key=lambda t:(-t[1]['t3'],t[1]['seq_uid'],t[1]['pdb'],t[1]['row_i']))
        cpairs=[t for t in pairs if t[0]['frozen_reason']=='pass']
        selected={strict:spairs[:4],compat:cpairs[:4],expanded:spairs[:4]}
        for t in xpairs:
            if len(selected[expanded])==4:break
            if any(z['pdb']==t[1]['pdb'] or z['seq_sha']==t[1]['seq_sha'] for _,z in selected[expanded]):continue
            selected[expanded].append(t)
        assert [p['pool_row'] for p,_ in selected[strict]]==[p['pool_row'] for p,_ in selected[expanded]][:len(selected[strict])]
        meta={}
        for tier in tierset:
            ps=[p for p,_ in selected[tier]]
            zs=[z for _,z in selected[tier]]
            proofs=ps if tier!=compat else [dict(p,sub_tier='frozen_rule') for p in ps]
            meta[tier]=make_payload(tier,q,proofs,zs)
        packet=dict(q=q['key'],info=info,meta=meta,proofs=[p for p,_ in pairs])
        out.append(packet)
    # Keep bulky evidence on disk, emit in stable order when merging.
    path=V/'work'/f'{h}.json'
    emit(path,out)
    return len(out),dg(path)
def init():
    global hits5,hits6,manifest,qbykey
    manifest=rd(V/'retrieval.json')
    for k in ('search','engine','base'):guard(V/(k+'.py'),manifest[k+'_sha'])
    guard(V/'queries.jsonl',manifest['queries_sha'])
    qbykey={q['key']:q for q in rows(V/'queries.jsonl')}
    hits5=rd(V/'cm/hits.json')
    hits6=rd(V/'cm/hits_strict.json')
    assert len(qbykey)==9572 and len(hits5)==3846 and hits5.keys()==hits6.keys()==manifest['hits'].keys()=={q['sha'] for q in qbykey.values()}
    assert hits6=={k:[r for r in rec if r['cov']>=.60] for k,rec in hits5.items()}
    for h,seq in {(q['sha'],q['seq']) for q in qbykey.values()}:
        for r in hits5[h]:
            assert 0<=r['e']<=1e-5 and (r['end']-r['start']+1)/len(seq)==r['cov']>=.5
    guard(ret.M2/'reranker_refit/pairridge.json',ret.PIN[ret.M2/'reranker_refit/pairridge.json'])
def populate():
    start=time.monotonic()
    (V/'work').mkdir(exist_ok=True)
    hashes={};n=0
    with ProcessPoolExecutor(max_workers=10,mp_context=mp.get_context('fork')) as pool:
        order=sorted(manifest['hits'])
        for i,(h,(done,sha256)) in enumerate(zip(order,pool.map(pack_seq,order,chunksize=3)),1):
            n+=done;hashes[h]=sha256
            if i%200==0 or i==1:print('pack',i,n,round(time.monotonic()-start,2),flush=True)
    assert n==len(qbykey) and hashes.keys()==manifest['hits'].keys()
    emit(V/'work_manifest.json',hashes)
    print('done',len(hashes),n,round(time.monotonic()-start,2),flush=True)
def assemble():
    hashes=rd(V/'work_manifest.json')
    assert hashes.keys()==manifest['hits'].keys()
    binding={k:{i:v for i,v in q.items() if i!='seq'} for k,q in qbykey.items()}
    indices={t:{} for t in tierset}
    files={}
    accepted={t:collections.Counter() for t in tierset}
    passed={t:collections.Counter() for t in tierset}
    for t in tierset:
        (V/t/'ledger').mkdir(exist_ok=True,parents=True)
        for part in ('queries','candidates'):files[t,part]=(V/t/'ledger'/(part+'.jsonl.tmp')).open('w',buffering=2**20)
    for h,d in sorted(hashes.items()):
        buf=(V/'work'/(h+'.json')).read_bytes()
        assert sha(buf)==d
        for item in json.loads(buf):
            k=item['q'];info=item['info'];q=qbykey[k]
            assert q['sha']==h
            for tier in tierset:
                meta=item['meta'][tier]
                assert k not in indices[tier]
                indices[tier][k]=meta
                accepted[tier].update(meta['sub_tiers'])
                sel={j:i for i,j in enumerate(meta['hit_pool_rows'])}
                total=0;npass=0;slots=set()
                for p in item['proofs']:
                    if tier!=expanded and p['sub_tier']=='near_95_98':continue
                    total+=1
                    if tier==compat:
                        p=dict(p,sub_tier='frozen_rule',rfam=match(hits6[q['sha']],hits6[p['seq_sha256']]))
                        ok=p['frozen_reason']=='pass'
                        assert ok==(adp.decision(p,policy['tau'])=='pass')
                    else:ok=p['gate_pass'] and (tier==expanded or p['sub_tier']=='strict')
                    slot=sel.get(p['pool_row'])
                    if slot is not None:
                        slots.add(slot)
                        assert ok and meta['sub_tiers'][slot]==p['sub_tier']
                    if ok:npass+=1;passed[tier].update([p['sub_tier']])
                    rec=dict(p,gate_pass=ok,reason='pass' if ok else 'outside_policy',slot=slot,rank=total)
                    if tier==strict and p['sub_tier']!='strict':rec['rfam']=match(hits6[q['sha']],hits6[p['seq_sha256']])
                    files[tier,'candidates'].write(canon(rec)+'\n')
                assert slots==set(range(meta['K']))
                files[tier,'queries'].write(canon(dict(info,key=k,pdb=q['pdb'],aid=q['aid'],K=meta['K'],n_scored=total,n_pass=npass))+'\n')
    for (tier,part),file in files.items():
        file.close()
        path=Path(file.name)
        path.replace(path.with_suffix(''))
    policies={
        strict:dict(name='§12 literal strict',tau_min=.25,identity_inclusive=[.60,.95],template_coverage_min=.50,direct_or_cm=[.70,.60]),
        expanded:dict(name='§12 strict plus extra slots',priority='Retain strict slots, add highest T3 without repeated PDB or sequence',remote=dict(tau_min=.15,identity='[0.30,0.60)',template_coverage_min=.45,cm_min=.50),near=dict(tau_min=.25,identity='(0.95,0.98]',direct_min=.70,template_coverage_min=.50)),
        compat:dict(name='Original adapter.decision control',policy=policy,identity_or_cm=[.60,.60],direct_min=.70)}
    policies[expanded]['strict']=policies[strict]
    result={}
    for tier in tierset:
        folder=V/tier
        dest=folder/'accepted'
        assert indices[tier].keys()==binding.keys()
        emit(folder/'policy.json',dict(details=policies[tier],source='SeqOnly + Rfam 15.0',production=False,
            required_ri=True,no_self_or_successor=True,revision_asof=True,lag_days=60,first_release_cutoff='2025-06-30',
            donor_length_ratio=[.5,2.],pre_k=20,max_k=4,min_direct_anchors=3,e_max=1e-5))
        emit(dest/'bindings.json',binding)
        emit(dest/'index.json',indices[tier])
        stamp=dict(stage='ISOLATED_PER_CHAIN_DIAGNOSTIC',tier=tier,policy=dg(folder/'policy.json'),index=dg(dest/'index.json'),bindings=dg(dest/'bindings.json'),
           cm50=dg(V/'cm/hits.json'),cm60=dg(V/'cm/hits_strict.json'),retrieval=dg(V/'retrieval.json'),catalog=fhash['catalog.jsonl'],
           lib=fhash['tbm/library.json'],coords=fhash['tbm/observed.npy'],candidates=dg(folder/'ledger/candidates.jsonl'),
           query_ledger=dg(folder/'ledger/queries.jsonl'),implementation=dg(V/'packing.py'))
        emit(dest/'manifest.json',stamp)
        write(folder/'BUILD_ID',key(stamp)+'\n')
        positive=[qbykey[k] for k,m in indices[tier].items() if m['K']]
        result[tier]=dict(queries=len(binding),positive_chains=len(positive),positive_seq=len(set(q['sha'] for q in positive)),positive_pdb=len(set(q['pdb'] for q in positive)),slots=sum(accepted[tier].values()),by_sub_tier=accepted[tier],passed_by_sub_tier=passed[tier],build=key(stamp))
        print(tier,result[tier],flush=True)
    emit(V/'pack_summary.json',result)
if __name__=='__main__':
    init()
    if '--merge-only' not in sys.argv:populate()
    assemble()
