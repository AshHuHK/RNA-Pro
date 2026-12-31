"""List failed end states, reporting RNA residues as one-based and all ion contacts separately."""
import numpy as np
from audit import W,read,load_sequences,expected,manifest,FILES,with_ions
from checks import _load,safety,norm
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
    print(n,s,e,'final tail',tail,'gates',g,'clashes',pairs)
