"""Pin labels to observed canonical residues, with ambiguous alignment positions excluded."""
import gemmi,collections
def align(observed,seq):
    # Maximum weighted ordered matching. Unknown/modified tokens can absorb a position but never carry labels.
    ids=sorted(observed);first=[observed[i] for i in ids]
    def weight(a,b):
        if a=='N' or b=='N':return 1
        return 10 if a==b else -10000
    if len(first)==len(seq) and all(weight(a,b)>0 for a,b in zip(first,seq)):
        return dict(zip(ids,range(1,len(seq)+1))),'observed'
    def matrix(u,v):
        h=[[0]*(len(v)+1) for a in range(len(u)+1)]
        for i,a in enumerate(u):
            hi,hn=h[i],h[i+1]
            for j,b in enumerate(v):
                hn[j+1]=max(hi[j+1],hn[j],hi[j]+weight(a,b))
        return h
    h=matrix(first,seq);g=matrix(first[::-1],seq[::-1]);top=h[-1][-1]
    n,m=len(first),len(seq);result={}
    for i,(ix,v) in enumerate(zip(ids,first)):
        if any(h[i][j]+g[n-i-1][m-j]==top for j in range(m+1)):continue
        opt=[j+1 for j,b in enumerate(seq) if h[i][j]+weight(v,b)+g[n-i-1][m-j-1]==top]
        if len(opt)==1:result[ix]=opt[0]
    assert len(set(result.values()))==len(result)
    return result,'unique_optimum'
def match_positions(r,b):
    groups=collections.defaultdict(set)
    for a,auth in b.find('_struct_asym.',['id','entity_id']):
        groups[gemmi.cif.as_string(auth)].add(gemmi.cif.as_string(a))
    chain={};obs=collections.defaultdict(dict);pure={}
    for e,t in b.find('_entity_poly.',['entity_id','type']):
        typ=gemmi.cif.as_string(t)
        if 'polyribonucleotide' in typ:
            for a in groups[gemmi.cif.as_string(e)]:pure[a]=typ=='polyribonucleotide'
    auths=set(r['auth'])
    for row in b.find('_atom_site.','auth_asym_id label_asym_id label_seq_id label_comp_id pdbx_PDB_model_num'.split()):
        if row[4]!='1':continue
        q,a,i,c=map(gemmi.cif.as_string,(row[k] for k in range(4)))
        if q not in auths or a not in pure or not i:continue
        assert chain.setdefault(q,a)==a
        obs[a].setdefault(int(i),set()).add(c)
    mapping={};diag=[]
    for j,(auth,seq) in enumerate(zip(r['auth'],r['seq'])):
        a=chain[auth];assert not r['chain'][j] or a==r['chain'][j]
        raw={i:next(iter(s)) if len(s)==1 and next(iter(s)) in ('A','U','C','G') else 'N' for i,s in obs[a].items()}
        m,kind=align(raw,seq)
        exact={i:h for i,h in m.items() if raw[i]!='N' and raw[i]==seq[h-1]}
        mapping[a]=(j,exact)
        diag.append(dict(asym=a,canonical_polymer=pure[a],rule=kind,n_seq=len(seq),n_observed=len(raw),n_exact=len(exact),map=sorted(exact.items())))
    return mapping,diag
