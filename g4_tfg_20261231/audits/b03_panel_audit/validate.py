"""Reference and adversarial controls, no fitting. Indices are zero-based."""
from evaluate import *
from census import save,table,meta,coords,SRC
def canonical(q):return min(tuple(q[i:]+q[:i]) for i in range(4))
def jdecoys(Q):
    a,b=Q[:2]
    Jrev=[rev(q) for q in Q]
    # Swap one site between adjacent layers with smallest change in edge-length histogram.
    def spans(P):return sorted(abs(i-j) for q in P for i,j in edges(q))
    E={e for q in Q for e in edges(q)}
    S=spans(Q)
    tests=[]
    for l in range(len(Q)-1):
        for i,j in product(range(4),repeat=2):
            t=[list(q) for q in Q]
            t[l][i],t[l+1][j]=t[l+1][j],t[l][i]
            tests.append((sum(abs(x-y) for x,y in zip(spans(t),S)),t))
    delta,Jswap=min(tests)
    assert not (E&{e for q in Jrev for e in edges(q)})
    assert len(E-{e for q in Jswap for e in edges(q)})==4
    return dict(Jrev=Jrev,Jswap=Jswap,span_L1=delta)
def main():
    idx=load(HERE/'reference/index.json')
    rows=[]; dec={};extra=[]
    for k,r in idx.items():
        x=atoms(np.load(HERE/'reference'/f'{k}.npz'))
        Q=r['rings0']
        a=rings(x,Q)
        J=jdecoys(Q)
        b=rings(x,J['Jrev'])
        c=rings(x,J['Jswap'])
        assert b['hits']==0
        if r['panel']!='Post2506':dec[k]=dict(Q=Q,**J,stems=r['cww0'])
        calls=cycles(x,[i for i,s in enumerate(r['seq']) if s=='G'])
        rows.append(dict(id=k,panel=r['panel'],hits=a['hits'],n_edge=a['n_edge'],complete=a['complete'],valid=a['valid'],
             n_ring=a['n_ring'],path_ok=a['path_ok'],plane=a['plane'],stacks=a['stacks'],j_rev_hits=b['hits'],j_swap_hits=c['hits'],
             j_swap_valid=c['valid'],extra=[q for q in calls if canonical(q) not in set(map(canonical,Q))],
             d_min=min(sum(a['dist'],[])),d_max=max(sum(a['dist'],[])),**safety(x,r['length'])))
        if k in ['7Q48','7Q6L','7QA2','8Q4O','8TNS']:
            bl,_,_=meta(k)
            for model in range(1,r['n_models']+1):
                z,ids=coords(bl,r['auth'],model)
                t=rings(z,Q)
                more=[q for q in cycles(z,[i for i,s in enumerate(r['seq']) if s=='G']) if canonical(q) not in set(map(canonical,Q))]
                extra.append(dict(id=k,model=model,valid=t['valid'],n_ring=t['n_ring'],path=t['path_ok'],extra=more,**safety(z,r['length'])))
    table('reference_checks.tsv',[r for r in rows if r['panel']!='Post2506'])
    table('Post2506_check.tsv',[r for r in rows if r['panel']=='Post2506'])
    table('nmr.tsv',extra)
    save('oracle_decoys.json',dec)
    for part in ['Pre21','Post21']:
        R=[r for r in rows if r['panel']==part]
        print(part,{k:sum(r[k] for r in R) for k in ['hits','n_edge','complete','valid','n_ring','path_ok','j_rev_hits','j_swap_hits','j_swap_valid']})
        print('extras',[(r['id'],r['extra']) for r in R if r['extra']])
        print('failed path',[(r['id'],r['plane'],r['stacks']) for r in R if not r['path_ok']])
    ligand=[]
    for k in ('9HRD','9HRF','9HRG'):
        bl,m,seqs=meta(k)
        for c,seq in sorted(seqs.items()):
            z,ids=coords(bl,c)
            G=[i for i in ids if type(i)==str or seq[i]=='G']
            cyc=cycles(z,G)
            ligand.append(dict(id=k,auth=c,gg_cycles0=cyc,plane=[plane(z,q)[2] for q in cyc],
                       links=[(i,j) for i,j in combinations(range(len(cyc)),2) if stack(z,cyc[i],cyc[j])['ok']],
                       cww_geom0=cww(z,seq,range(len(seq))),**safety({k:v for k,v in z.items() if type(k[0])==int},len(seq))))
    table('Post2506_GTP_geometry.tsv',ligand)
    # Positive, rotation/translation invariance, reflection and collapse controls.
    k='7Q48';r=idx[k]; y=atoms(np.load(HERE/'reference'/f'{k}.npz'))
    t=assess({a:p[[1,2,0]]+[1.,-4.,2.] for a,p in y.items()},y,r)
    assert t['rms_core_AA']<1e-10 and abs(t['tm_C3_fixed']-1)<1e-10 and t['lddt30']==1 and t['path_ok']
    mirror=assess({a:p*[1.,-1.,1.] for a,p in y.items()},y,r)
    assert len(mirror['c1_flip'])==r['length'] and mirror['rms_core_AA']>1 and mirror['edge_recall']==1
    shrink=assess({a:p*.5 for a,p in y.items()},y,r)
    assert shrink['short_lt13']==r['length']-1 and shrink['lt20']>0 and not shrink['path_ok']
    save('adversarial.json',dict(rigid=t,mirror=mirror,half_scale=shrink))
    print('mirror',mirror['hits'],mirror['rms_core_AA'],len(mirror['c1_flip']),mirror['lt20'],mirror['break_gt2'])
if __name__=='__main__':main()
