"""Supplementary sugar chirality stress check. Keep independent of the seven registered criteria."""
from common12 import *
import gemmi
ORDER={"C1'":["O4'","C2'",'N9'],"C2'":["C1'","C3'","O2'"],"C3'":["C2'","C4'","O3'"],"C4'":["C3'","C5'","O4'"]}
def values(x,b):
    vals={}
    for key,v in ORDER.items():
        names=[key]+[a if a!='N9' or b in 'AG' else 'N1' for a in v]
        if all(a in x for a in names):
            p=np.array([x[a] for a in names],dtype=np.float64)
            vals[key]=float(np.linalg.det(p[1:]-p[0]))
    return vals
def monomers():
    spec=load(B6/'ccd.json')
    p=Path(spec['source'])
    assert sha(p)==spec['sha256']
    raw=p.read_bytes()
    out={}
    for b in 'ACGU':
        start=raw.index(('\ndata_'+b+'\n').encode())+1
        stop=raw.index(b'\ndata_',start+1)
        c=gemmi.cif.read_string(raw[start:stop]).sole_block()
        data={r.str(0):[float(r[j]) for j in (1,2,3)] for r in c.find('_chem_comp_atom.',['atom_id']+['pdbx_model_Cartn_'+a+'_ideal' for a in 'xyz'])}
        out[b]=values(data,b)
        assert len(out[b])==4 and out[b]["C1'"]>0
    return out
def read(k,f,ref):
    seq=IDX[k]['seq']
    with np.load(f) as q:x=frozen.atoms(q)
    sub=defaultdict(dict)
    for (i,n),v in x.items():sub[i][n]=v
    total=Counter();bad=Counter();events=[]
    for i,row in sub.items():
        for center,v in values(row,seq[i]).items():
            total[center]+=1
            if ref[seq[i]][center]*v<=0:
                bad[center]+=1
                events.append([i,seq[i],center,v])
    return dict(n1=total["C1'"],n2=total["C2'"],n3=total["C3'"],n4=total["C4'"],
                bad1=bad["C1'"],bad2=bad["C2'"],bad3=bad["C3'"],bad4=bad["C4'"],events=events)
def scan(preview):
    ref=monomers()
    res=[]
    for k in IDS:
        res.append(dict(id=k,seed=0,arm='reference',entity='RNA',budget=0,stage='reference',**read(k,B3/'reference'/(k+'.npz'),ref)))
    for j in __import__('common12').jobs():
        k,s,e,a,b=j
        f=folder(*j)
        if preview and not (f/'SHA256SUMS').exists():continue
        m=load(f/'meta.json')
        for st in STAGES:
            r=read(k,f/(st+'.npz'),ref)
            assert r['bad1']==m[st]['c1_chirality_nonpos']
            res.append(dict(id=k,seed=s,arm=a,entity=e,budget=b,stage=st,**r))
    for st in ['reference','raw','polished']:
        g=[r for r in res if r['stage']==st]
        print(st,len(g),{k:sum(r[k] for r in g) for k in ('n1','n2','n3','n4','bad1','bad2','bad3','bad4')})
        print('examples',[(r['id'],r['entity'],r['arm'],r['events'][:2]) for r in g if r['events']][:3])
    if not preview:
        assert len(res)==260
        output('stereo',res);dump('ideal_signs',ref)
if __name__=='__main__':scan('preview' in sys.argv)
