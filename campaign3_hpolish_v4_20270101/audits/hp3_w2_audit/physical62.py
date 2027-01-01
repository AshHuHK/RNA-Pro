"""Rebuild contacts and chirality from exported coordinates. No inference or hpolish import."""
from reference import *
L46=U/'lig_w0_triage';sys.path.insert(0,str(L46))
check(L46/'allatom.py','ef247a26e44ffd021872a226b61069fa307ccdf84e28ed5d15751b1dbdbebb97')
from allatom import assess_probe
signs=load(check(U/'b12_w1b_audit/ideal_signs.json','797ef4531b8ea1434a7788925f9258a025c97b1c56ee38a6b9397166b94819ef'))
stereo={"C1'":["O4'","C2'",'N9'],"C2'":["C1'","C3'","O2'"],"C3'":["C2'","C4'","O3'"],"C4'":["C3'","C5'","O4'"]}
def measure(x,seq):
    keys=sorted(x);P=np.array([x[t] for t in keys],np.float32);assert np.isfinite(P).all()
    hits=[];kind={h:[] for h in ('rr','rp','pp')}
    for l,u in sorted(cKDTree(P).query_pairs(2.00001)):
        g,i,a=keys[l];h,j,b=keys[u]
        if g==h and (i==j or (j==i+1 and (g,a,b) in [('p','C','N'),('r',"O3'",'P')])):continue
        cat='rp' if h!=g else h+g
        d=float(np.linalg.norm(P[l]-P[u]))
        if d<2:
            hits.append([cat,keys[l],keys[u],d]);kind[cat].append(d)
    out={}
    for name,vs in kind.items():
        out[name+'15']=sum(t<1.5 for t in vs);out[name+'20']=len(vs)
    for suffix in ('15','20'):out['nb'+suffix]=out['rr'+suffix]+out['rp'+suffix]
    rna={(i,a):v for (g,i,a),v in x.items() if g=='r'}
    assert len(seq)==sum(a=="C1'" for i,a in rna)
    signed=[];bond_len=[];links=[];bad=[];miss=[];flips=[]
    for i,c in enumerate(seq,1):
        for a,b in bonds[c]:
            if 'OP3' in (a,b) and (i,'OP3') not in rna:continue
            if (i,a) not in rna or (i,b) not in rna:bad.append([i,a,b,None]);continue
            d=float(np.linalg.norm(rna[i,a]-rna[i,b]));bond_len.append(d)
            if d<1. or d>2.:bad.append([i,a,b,d])
        if i<len(seq):
            if (i,"O3'") not in rna or (i+1,'P') not in rna:miss.append(i)
            else:links.append([i,float(np.linalg.norm(rna[i,"O3'"]-rna[i+1,'P']))])
        for a,neighbors in stereo.items():
            vec=np.array([rna[i,b if b!='N9' or c in 'AG' else 'N1']-rna[i,a] for b in neighbors],dtype=np.float64)
            vol=float(np.dot(np.cross(vec[0],vec[1]),vec[2])*np.sign(signs[c][a])); signed.append(vol)
            if vol<=0:flips.append([i,a,vol])
    d=[v for i,v in links]
    out.update(link_min=min(d),link_max=max(d),link_count=len(d),link_missing=len(miss),link_short=sum(v<1.3 for v in d),
        link_break=sum(v>2. for v in d),narrow=sum(not 1.52<=v<=1.70 for v in d),bond_count=len(bond_len),bond_min=min(bond_len),bond_max=max(bond_len),
        bond_bad=len(bad),flipped=len(flips),sugar_count=len(signed),min_signed=min(signed))
    out['link_bad']=len(miss)+out['link_short']+out['link_break']
    for j,c in enumerate(stereo,1):out['sugar'+str(j)]=sum(a==c for i,a,z in flips)
    out['safe']=not any(out[key] for key in ('nb20','bond_bad','flipped','link_bad'))
    out['safe_narrow']=out['safe'] and not out['narrow']
    out['safe_plus_pp']=out['safe'] and not out['pp20']
    out.update(assess_probe({(i-1,a):v for (i,a),v in rna.items()},seq))
    return out,dict(pairs=hits,bond_errors=bad,link_distances=links,missing=miss,flips=flips)
def concordance(measured,gate):
    terms='rr15 rr20 rp15 rp20 nb15 nb20 bond_bad flipped narrow link_bad link_count link_short link_break safe'.split()
    for name in terms:assert measured[name]==gate[name],(name,measured[name],gate[name])
    for j in range(1,5):assert measured['sugar'+str(j)]==gate['sugar_failures'][f"C{j}'"]
    for name in ('bond_min','bond_max','link_min','link_max'):assert abs(measured[name]-gate[name])<1e-6
    return len(terms)+4+4
