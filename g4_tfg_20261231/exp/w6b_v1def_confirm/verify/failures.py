"""List failed end states, reporting RNA residues as one-based and all ion contacts separately."""
import numpy as np
from audit import W,read,load_sequences,expected,manifest,FILES,with_ions
from checks import _load,safety,norm,monomer
seqs=load_sequences()
for n,s,e in expected(seqs):
    d=W/'results'/n/str(s)/(e+'_NoForceV2')
    if not (d/'SHA256SUMS').exists():continue
    manifest(d,FILES if e=='RNA' else with_ions)
    if read(d/'meta.json')['polished']['all_safety_ok']:continue
    seq=seqs[n]
    x,ion=_load(d,'polished',seq,{'K2':'K','LI2':'LI','RNA':None}[e])
    g=safety(x,ion,seq)
    assert not g['all_safety_ok']
    raw,ri=_load(d,'raw',seq,{'K2':'K','LI2':'LI','RNA':None}[e])
    assert x.keys()==raw.keys()
    ident=list(x)+[(len(seq)+i,e[:-1]) for i in range(len(ion))]
    xyz=np.concatenate([np.stack(list(x.values())),ion])
    xyz0=np.concatenate([np.stack([raw[k] for k in x]),ri])
    def atom(k):
        i,name=ident[k]
        return f'{seq[i]}{i+1}/{name}' if i<len(seq) else f'{name}#{i+1-len(seq)}'
    pairs=[]
    for a,(u,i) in enumerate(ident):
        dist=norm(xyz[a+1:]-xyz[a])
        for b in np.flatnonzero(dist<2)+a+1:
            v,j=ident[b]
            if u==v or ((v==u+1 and i=="O3'" and j=='P') or (u==v+1 and j=="O3'" and i=='P')):continue
            pairs.append(dict(pair=[atom(a),atom(b)],raw_A=float(norm(xyz0[a]-xyz0[b])),polished_A=float(norm(xyz[a]-xyz[b]))))
    assert len(pairs)==g['all_clash_lt20']
    tail=read(d/'tail.json')[-1]
    links=[]
    bonds=[]
    chirality=[]
    for t,base in enumerate(seq):
        if t+1<len(seq):
            a,b=(t,"O3'"),(t+1,'P')
            h=norm(x[a]-x[b])
            if h<np.float32(1.3) or h>np.float32(2):
                links.append(dict(residue=t+1,next=t+2,raw_A=float(norm(raw[a]-raw[b])),polished_A=float(h)))
        for u,v in monomer(base,(t,'OP3') in x):
            a,b=(t,u),(t,v)
            h=norm(x[a]-x[b])
            if h<1 or h>2:
                bonds.append(dict(residue=t+1,bond=(u,v),raw_A=float(norm(raw[a]-raw[b])),polished_A=float(h)))
        def sign(y):
            a=y[t,"C1'"]
            v=[y[t,k]-a for k in ("O4'","C2'",'N9' if base in 'AG' else 'N1')]
            return (np.cross(v[0],v[1])*v[2]).sum(dtype=np.float32)
        if sign(x)<=0:
            chirality.append(dict(residue=t+1,raw=float(sign(raw)),polished=float(sign(x))))
    assert len(links)==g['o3p_gt2']+g['o3p_lt13'] and len(bonds)==g['ccd_bond_outliers']
    assert len(chirality)==g['c1_chirality_nonpos']
    print(n,s,e,'final_bad_end',tail['bad_end'],'all_clash_lt20',len(pairs),
          'ion_clash_lt20',g['ion_clash_lt20'],'O3P',links,'CCD',bonds,'chirality',chirality,
          'worst_clash',min(pairs,key=lambda q:q['polished_A'],default=None))
    import json
    print(json.dumps(dict(name=n,seed=s,entity=e,tail=tail,gates=g,clashes=pairs,links=links,
                          bonds=bonds,chirality=chirality),allow_nan=False))
