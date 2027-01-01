from lig_eval_core import *
from rdkit.Chem import AllChem
key='J8F';m=Chem.AddHs(Chem.Mol(graph(key)))
assert AllChem.EmbedMolecule(m,randomSeed=201)==0
m=Chem.RemoveHs(m);u=pts(m.GetConformer().GetPositions())
rng=np.random.default_rng(553)
for i in range(10):
    from scipy.spatial.transform import Rotation
    R=Rotation.from_rotvec(rng.normal(size=3)).as_matrix().astype(F)
    t=rng.uniform(-100.,100.,size=3).astype(F)
    y={(i,"C1'"):p for i,p in enumerate(rng.uniform(-4.,4.,size=(36,3)).astype(F),1)}
    x={k:pt@R+t for k,pt in y.items()}
    z=u@R+t
    d=2.2*i
    z[:,0]+=d
    f=score_frame(x,z,y,u,key)
    assert abs(f['lrms']-d)<1.e-4
    print(i,crossfit(x,z,y,u,key,f))
assert lw_metrics([],[],set(),'')['cww_f1'] is None
assert lw_metrics([[2,3,'cSW']],[[2,3,'cWS']],{2,3},'')['nc17_f1']==0
assert lw_metrics([[2,3,'tWW']],[[2,3,'tWW']],{2,3},'')['nc17_f1']==1.
x={(1,'N1'):u[1],(1,'N2'):u[3]}
p,d=pose(key,u,x,pts([[50,50,50]]),'G')
assert p['pb_complete'] and not p['pb_pass'] and d['numbers']['closest_inorganic_cofactors']>6
print('PASS')
