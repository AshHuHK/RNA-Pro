"""Check whether the split even supports same-RNA, alternate-ligand controls."""
from assembly import *
from rdkit import Chem
guard()
g=json.load(open(D/'chem/ccd.json'))
rows=read('train.tsv')+read('internal_dev.tsv')
def pairs(c):
    return [tuple(u.split('@')) for u in c.split(',')]
def check(r):
    k=r['id']; assert sha(path(k))==r['sha256']
    b=get(k);cc=r['ccd'];m=Chem.MolFromSmiles(g[cc]['smiles'])
    assert m.GetNumHeavyAtoms()==g[cc]['n_heavy']
    aa=pairs(r['rna_chains']);ab=pairs(r['ligand_chains'])
    units={(ch,op):(R,t) for ch,op,R,t in assembly(b)}
    raw=atoms(b,{ch for ch,op in aa+ab})
    lig=np.concatenate([xyz(raw[ch],*units[ch,op]) for ch,op in ab])
    assert len(lig)==len(ab)*g[cc]['n_heavy']
    seq=r['seq'].split(',');assert len(seq)==len(aa)
    lab=[];obs=[]
    for i,(ch,op) in enumerate(aa):
        a=[v for v in raw[ch] if v[5]>0]
        assert all(not v[4] for v in a)
        d=dist2(xyz(a,*units[ch,op]),lig)
        assert np.min(d)>=F(1.8)**2
        lab.append({int(a[j][0]) for j in np.nonzero((d<F(4.5)**2).any(axis=1))[0]})
        obs.append({int(v[0]) for v in a if v[2]=="C1'"})
        assert lab[-1]<=obs[-1]
    assert sum(map(len,obs))==int(r['n_c1'])
    return dict(id=k,partition=r['partition'],stream=r['stream'],block=r['block'],ccd=cc,copies=len(ab),heavy=m.GetNumHeavyAtoms(),
                charge=Chem.GetFormalCharge(m),observed=[sorted(a) for a in obs],pocket=[sorted(a) for a in lab])
def compare(x,y):
    a,b=sites[x['id']],sites[y['id']]
    ax=x['seq'].split(',');ay=y['seq'].split(',')
    assert a['block']==b['block'] and x['partition']==y['partition']
    c=[]
    for p in itertools.permutations(range(len(ay))):
        if ax!=[ay[i] for i in p]:continue
        denom=0;changes=0
        for i,j in enumerate(p):
            common=set(a['observed'][i])&set(b['observed'][j])
            u=set(a['pocket'][i])&common;v=set(b['pocket'][j])&common
            denom+=len(u|v);changes+=len(u^v)
        c.append((changes,denom))
    low,n=min(c)
    size=max(a['heavy'],b['heavy'])*5<=min(a['heavy'],b['heavy'])*6
    occ=a['copies']==b['copies'];charge=a['charge']==b['charge']
    return dict(partition=a['partition'],stream=a['stream'],block=a['block'],id1=x['id'],id2=y['id'],ccd1=a['ccd'],ccd2=b['ccd'],
                matched_size=int(size),matched_charge=int(charge),matched_copies=int(occ),
                matched=int(size and charge and occ),n_permutations=len(c),min_symmetric_diff=low,union_at_min=n)
sites={r['id']:check(r) for r in rows}
table('pockets.tsv',list(sites.values()))
comp=[compare(x,y) for x,y in itertools.combinations(rows,2) if x['stream']==y['stream'] and x['ccd']!=y['ccd'] and sorted(x['seq'].split(','))==sorted(y['seq'].split(','))]
table('contrasts.tsv',comp)
for s in ('RNA','RNP'):
    for p in ('train','internal_dev'):
        q=[a for a in comp if a['partition']==p and a['stream']==s]
        print(s,p,'contrasts',len(q),'matched',sum(a['matched'] for a in q),'matched and changed',sum(a['matched'] for a in q if a['min_symmetric_diff']),'changed matched blocks',len({a['block'] for a in q if a['matched'] and a['min_symmetric_diff']}))

