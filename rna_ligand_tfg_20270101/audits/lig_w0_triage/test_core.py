"""Synthetic transformations, isolated CCD test compounds, explicit failures. No benchmark poses."""
from lig_eval_core import *
from rdkit.Chem import AllChem
from rdkit import rdBase
print('rdkit',rdBase.rdkitVersion,'posebusters',posebusters.__version__)
rng=np.random.default_rng(1183)
for g in G:
    m=Chem.AddHs(Chem.Mol(graph(g)))
    assert AllChem.EmbedMolecule(m,randomSeed=201)==0
    m=Chem.RemoveHs(m);u=pts(m.GetConformer().GetPositions())
    out=stereo(g,ligand(g,u))
    print(g,'stereo',out)
    if g=='GMP':
        assert not any(out)
        other=u.copy();other[:,0]*=-1
        assert len(stereo(g,ligand(g,other))[0])==4
    if g=='J8F':
        v=u[G[g]['perms'][-1]]
        assert rms(u,v)>0 and sym_fit(v,u,g)[0]==0
        assert abs(sym_fit(v+np.array([5,0,0],F),u,g)[0]-5)<1.e-5
        y={(i,"C1'"):p for i,p in enumerate(rng.uniform(-3.,3.,size=(32,3)).astype(F),1)}
        a=score_frame(y,v,y,u,g)
        assert a['lrms']<1.e-5 and a['pli']==a['lddt30']==1.
        c=score_frame(y,v+np.array([5,0,0],F),y,u,g)
        assert abs(c['lrms']-5)<1.e-5
        print('sym',a['lrms'],c['lrms'])
    if g=='141':
        x={(1,'N1'):u[1],(1,'N2'):u[3]}
        t,d=pose(g,u,x,pts([]),'G')
        print('pb overlap',t,d)
        assert not t['pb_pass'] and t['pb_complete'] and 'minimum_distance_to_protein' in t['pb_failed']
        t,d=pose(g,u,x,pts([u[2],u[0]]),'G')
        assert not t['pb_pass'] and 'minimum_distance_to_inorganic_cofactors' in t['pb_failed']
        print('pb ion overlap',t,d)
print('PASS')
