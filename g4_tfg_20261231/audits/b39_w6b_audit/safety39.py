"""Tidy raw and tail endpoints, all hard failures, contact details, group summaries."""
from tables import *
def safety(b):
    failures=[];collisions=[];aggregates=[]
    for v in sorted({j[0] for j in b}):
        for group in ('G4','Post21','Pre21'):
            for t in STAGES:
                data=[r for r in b.values() if r['version']==v and ('G4' if r['id'] in IDS else refs[r['id']]['panel'])==group and r['stage']==t]
                if not data:continue
                a=dict(version=v,group=group,stage=t,n=len(data))
                a.update({k:sum(r[k] for r in data) for k in SAFETY})
                a.update(mean_clashscore=mean(r['clashscore'] for r in data),probe_positive=sum(r['probe_clashes']>0 for r in data),
                        false_safe_if_bad_end=sum(not r['safe7_full'] and r['last_bad']==0 for r in data) if t=='polished' else None)
                aggregates.append(a)
                for r in data:
                    if r['safe7_full']:continue
                    z={k:r[k] for k in ('version','id','seed','stage','entity')}
                    failures.append({**z,'group':group,**{f:r[f] for f in SAFETY+['clashscore','probe_worst','min_link','max_link','bond_min','bond_max','last_bad','source']},'worst_pair':r['pairs'][0] if r['pairs'] else None})
                    for d,a1,b1,a2,b2 in r['pairs']:
                        collisions.append(dict(**z,distance_A=d,left=a1,a=b1,right=a2,b=b2,severe=d<1.5))
    assert len(collisions)==sum(r['full_lt20'] for r in aggregates)
    assert len(failures)==sum(r['n']-r['safe7_full'] for r in aggregates)
    return aggregates,failures,collisions
def detail_ions(recs):
    # A two-layer G4 has only one gap. Do not credit both ions to the same gap.
    for r in recs:
        if r['entity']=='RNA':continue
        sites=r['sites']
        distances=[(i,j,site) for i,u in enumerate(sites) for j,site in enumerate(u)]
        for i,j,site in distances:
            assert site['gap']==j and len(site['d8'])==8
        n=r['n_ring']-1
        assert all(len(a)==n for a in sites)
        assignments=list(permutations(range(2),n))
        def contacts(perm):return sum(2.5<=x<=3.2 for j,i in enumerate(perm) for x in sites[i][j]['d8'])
        winner=min(assignments,key=lambda perm:sum(sites[i][j]['mid']**2 for j,i in enumerate(perm)))
        maximum=max(contacts(a) for a in assignments)
        assert maximum==r['O6contacts']
        z={f:r[f] for f in ('version','id','seed','entity','stage','safe7_full','safe_path_full','min_ion_RNA','ion_pair')}
        yield dict(**z,n_gaps=n,max_contacts=maximum,midpoint_assignment=winner,midpoint_contacts=contacts(winner),possible=8*n,
                   max_mid_A=max(sites[i][j]['mid'] for j,i in enumerate(winner)),
                   max_contact_A=max(sites[i][j]['maximum'] for j,i in enumerate(winner)),
                   min_contact_A=min(sites[i][j]['minimum'] for j,i in enumerate(winner)))
def rings_and_edges(recs):
    for r in recs:
        q=primary(r['id'])
        z={f:r[f] for f in ('version','id','seed','entity','stage','safe7_full','safe_path_full')}
        hits=0
        for l,layer in enumerate(q):
            for i,(u,v) in enumerate(frozen.edges(layer)):
                d1,d2=r['dist'][4*l+i];hit=2.4<=d1<=3.6 and 2.4<=d2<=3.6
                hits+=hit
                yield dict(**z,layer1=l+1,donor1=u+1,acceptor1=v+1,N1_O6_A=d1,N2_N7_A=d2,hit=hit,
                           plane_A=r['plane'][l],geometric_ring=l in r['recovered'])
        assert hits==r['hits']
def off_reference(recs):
    for r in recs:
        q=extended(r['id'])
        def canonical(layer):return frozenset(frozen.edges(layer))
        c={canonical(v) for v in q}
        other=[z for z in r['allG_rings'] if canonical(z) not in c]
        assert len(r['allG_rings'])==r['ext_valid']+len(other)
        yield {**{f:r[f] for f in ('version','id','seed','entity','stage','safe7_full','unmasked_path','ext_safe_path_full','safe_path_full')},
               'unmasked_valid':len(r['allG_rings']),'ext_valid':r['ext_valid'],'nonreference':len(other),'other0':other}
def matched_seeds(b):
    """Verify the actual atom order and all fields of each tape rather than assuming seed equality."""
    ans=[]
    for k in IDS:
        for e in ents(0):
            allseeds=(Y,Z)+SEEDS if e!='LI2' else (Y,)+SEEDS
            ids=[];fingerprints={};rows0=[]
            for s in allseeds:
                q=(B36E/'results'/k/str(s)) if s in (Y,Z) else src(k,s)
                with np.load(q/(e+'_tape.npz')) as z:
                    f={key:hashlib.sha256(z[key].tobytes()).hexdigest() for key in z.files}
                    fingerprints[s]=f
                ids.append(sha(q/(e+'_input.json')))
                with np.load(q/(e+'_NoForceV2/raw.npz')) as z:
                    order=hashlib.sha256(b''.join(z[key].tobytes() for key in ('token','atom_name','res_id','res_name','chain_id'))).hexdigest()
                rows0.append(order)
            assert len(set(ids))==len(set(rows0))==1
            for key in ('eps','eps0','translation','rotation','schedule','sample_id'):
                distinct=len({f[key] for f in fingerprints.values()})
                assert distinct==(1 if key in ('schedule','sample_id') else len(allseeds)),(k,e,key,distinct)
            for s in SEEDS:
                ans.append(dict(id=k,entity=e,seed=s,sequence_input_sha=ids[0],order=rows0[0],checked_seeds=allseeds,
                                tape=b[V,k,s,e,'raw']['tape'],**fingerprints[s]))
    return ans
def firm(b):
    pos=[r for r in b.values() if r['id'] in IDS and r['version']==V]
    assert len(pos)==216
    out('endpoints',pos,[key for key in FLAT if not key.startswith(('Jrev','Jswap'))])
    out('ion_geometry',detail_ions(pos));out('contacts',rings_and_edges(pos));out('off_reference',off_reference(pos))
    out('independent_draws',matched_seeds(b))
def full(b):
    a,f,c=safety(b)
    out('safety',a);out('failures',f);out('collisions',c)
    assert len(b)==304
    print('failed',len(f),'of',len(b),'collisions',len(c))
if __name__=='__main__':
    check_process()
    if sys.argv[1]=='noforce':firm(read_result(['a','b']))
    else:full(read_result(['a','b','oracle']))
