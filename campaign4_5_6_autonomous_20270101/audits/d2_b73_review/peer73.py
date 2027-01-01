"""Cross-read A's immutable quality screen. All input masks and distances come from separate B parser."""
from blocks73 import *
extras={'decoding_site':'1J7T 1LC4 1MWL 1YRJ 2BE0 2BEE 2ESI 2ESJ 2ET3 2ET4 2ET5 2ET8 2F4T 2G5K 2O3V 2O3W 2O3X 3WRU 4GPW 4GPX 4GPY 4K31 4K32 4P20 5Z1H 5Z71',
'TPP':'2HOL 2HOM','SAM_II':'2QWY','SAM_I_IV':'2YGH','adenine_guanine':'2XNW 2XNZ 2XO1 3FO4 3FO6 3GOG','flavin':'3F4H 5C45 5KX9 6BFB 6DN2 6DN3','SAH':'3NPN 3NPQ','ARG_duplex':'5KVJ','yybP':'6CB3','PRPP':'6CK5','NAD':'6TF2 6TFE','Mango':'6V9D','trna':'6UGJ 1EUY 1GTR 1GTS 1N77 1N78 1QRS 1QRT 1QRU 1QTQ 2CV2 2DR2 2RD2 2RE8 2ZXU 2ZZM 2ZZN 4JXX 4JXZ 4YCO 5CCB 5OMW 7NQ4','rRNA':'6AAX','U_tail':'5W0O'}
fam.update({k:g for g,s in extras.items() for k in s.split()})
q0={r['id']:r for r in read(check(A/'quality.tsv','91e87fd01d3b262633f85e87e4fe9c1568913e6d5571b7120ff4aef23e46cde8'))}
q={k:r for k,r in q0.items() if r['primary']=='keep'}
obs={r['id']:r for r in load(D/'assemblies.json')}
bc={(r['id'],r['asym'],r['op'],r['ccd']):r for r in load(D/'copies.json')}
ac={(r['id'],r['chain'],r['op'],r['ccd']):r for r in read(A/'site_audit.tsv') if r['id'] in q and r['ccd']==q[r['id']]['ccd']}
census={r['id']:r for r in read(A/'census.tsv')}
def peerrec():
    z={k:record(k,*a) for k,a in holdouts().items()}
    z.update({k:record(k,obs[k]['group'],r['seq'].split(','),[r['ccd']]) for k,r in q.items()})
    assert all(t['fam'] for t in z.values())
    return z
def audit(k):
    stop()
    t=obs[k];r=q[k];h=census[k]
    check(path(k),h['sha'])
    b,ent,ra,p,l,ops=view(k)
    seqs=sorted(s for a,j,s in ra)
    assert t['sha']==h['sha'] and t['release']==h['date']==r['date']==days[k][0]
    assert t['method']==r['method']=='X-RAY DIFFRACTION' and 0<float(t['res'])==float(r['res'])<=3.
    assert not t['mods'] and not r['mods'] and sorted(r['seq'].split(','))==seqs,k
    assert int(r['n_nt'])==sum(map(len,seqs)) and int(r['n_rna'])==len(ra)
    raw,partial=xt.atomdata(b)
    links=[];adj=[]
    for a,j,s in ra:
        xy=xt.place(raw,ops,(a,j,s))
        for i in range(1,len(s)):
            if not all((z,"C1'") in xy for z in (i,i+1)):continue
            left=xy.get((i,"O3'"));right=xy.get((i+1,'P'))
            dist=math.dist(left,right) if left is not None and right is not None else None
            if dist is None or not 1.30<=dist<=2.0:links.append([a,j,i,dist])
    chains={a for a,j,s in ra}
    for typ,a,c,m,n in cat(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr2_label_asym_id ptnr1_label_comp_id ptnr2_label_comp_id'):
        if typ.startswith('cov') and (a in chains or c in chains):adj.append([a,c,m,n])
    lens=[];sites=[];flags=set()
    for a,j,c in l:
        key=k,a,j,c
        w=bc[key];flags.update(w['fail'])
        if key not in ac:continue
        ar=ac[key]
        element={n:e for (i,n),(v,u,e) in raw[a].items()}
        assert element==chem[c]['atoms']==dict(zip(json.loads(ar['atomnames']),json.loads(ar['elements']),strict=True))
        assert not partial[a] and ar['linked']=='0' and not ar['fail'] and not set(w['fail'])&{'mask_or_occ','declared_cov','no_direct_RNA'}
        lens.append(len(element))
        sites.append(dict(id=k,asym=a,op=j,ccd=c,group=t['group'],heavy=len(element),
                 abs_RNA_min_delta=abs(w['min_RNA']-float(ar['rna_min'])),d45=w['n45_R']-int(ar['nc']),n45_R=w['n45_R'],n45_P=w['n45_P'],
                 protein_dominant=w['protein_dominant'],nres=int(ar['nres'])))
    assert len(sites)==int(r['copies']),k
    return dict(id=k,group=t['group'],copies=len(sites),B_pass=t['strict'],flags=flags,
                missing=t['missing'],missing_delta=t['missing']-(int(r['n_nt'])-int(r['n_c1'])),links=links,
                cov=adj,allP=all(t['protein_dominant'] for t in sites),oneP=any(t['protein_dominant'] for t in sites),
                polymer_alt=int(r['n_alt']),caution=sorted(caution[c] for a,j,c in l if c in caution),family=fam[k]),sites
def reportpeer():
    assert all(obs[k]['release']==h['date']==days[k][0] and obs[k]['sha']==h['sha'] for k,h in census.items() if k in obs)
    print('quality',len(q0),'in B',len(set(obs)&set(q0)),'kept',len(q))
    with ProcessPoolExecutor(4) as pool:out=list(pool.map(audit,sorted(q),chunksize=4))
    o=[t for t,s in out];ss=[s for t,z in out for s in z];assert len(ss)==len(ac)
    print('all',len(ss),sum(s['heavy'] for s in ss),max(s['abs_RNA_min_delta'] for s in ss),'d45',[(s['id'],s['d45']) for s in ss if s['d45']])
    print('dc1',[(t['id'],t['missing_delta']) for t in o if t['missing_delta']])
    for g in ('pure','rnp'):
        sample=[r for r in o if r['group']==g]
        print(g,len(sample),'B_pass',sum(t['B_pass'] for t in sample),Counter(f for t in sample for f in t['flags']),{key:sum(bool(t[key]) for t in sample) for key in ['allP','oneP','polymer_alt','caution']})
    print('links',[(t['id'],t['links']) for t in o if t['links']])
    diff=[dict(id=k,group=r['group'],a=q0.get(k,{}).get('primary','absent'),ccd=r['org']) for k,r in obs.items() if r.get('strict') and k not in q]
    print('B-only',diff)
    rec=peerrec();post=set(holdouts())
    edges={(k,h):e for k,h in combinations(sorted(rec),2) if (e:=edge(rec[k],rec[h]))}
    hist=[];slices=[]
    for g in ('pure','rnp','both'):
        sel={k for k in q if g=='both' or obs[k]['group']==g}
        zs,ch=evidence(rec,sel,post,edges,g);hist.extend(zs);slices.extend(ch)
        print(g,[(z['stage'],z['n'],z['blocks'],round(z['n_eff'],2)) for z in zs if z['stage'] in ('pdb','20mer','family','joint')])
    table(D/'A_sites_delta.tsv',ss);table(D/'A_entry_check.tsv',o);table(D/'B_only.tsv',diff)
    table(D/'A_capacity.tsv',hist);table(D/'A_components.tsv',slices)
    table(D/'A_edges.tsv',[dict(i=i,j=j,tags=sorted(e)) for (i,j),e in edges.items()])
if __name__=='__main__':reportpeer()
