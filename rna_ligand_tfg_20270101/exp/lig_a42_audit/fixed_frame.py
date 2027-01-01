"""FP32 comparison in an already aligned receptor frame. Same heavy atom graph, synthetic checks only."""
import numpy as np
from rdkit import Chem,rdBase
def fixed_rmsd(graph,pred,ref,cap=10000):
    assert graph and all(a.GetAtomicNum()>1 for a in graph.GetAtoms())
    assert pred.dtype==ref.dtype==np.float32 and pred.shape==ref.shape==(graph.GetNumAtoms(),3)
    assert np.isfinite(pred).all() and np.isfinite(ref).all()
    perms=graph.GetSubstructMatches(graph,uniquify=False,useChirality=True,maxMatches=cap+1)
    if not 0<len(perms)<=cap:raise ValueError('empty or truncated map')
    sq=[np.mean(np.sum((pred[list(p)]-ref)**2,axis=1),dtype=np.float32) for p in perms]
    i=int(np.argmin(sq))
    return np.sqrt(sq[i]),perms[i],len(sq)
if __name__=='__main__':
    m=Chem.MolFromSmiles('O=C(O)C(O)=O')
    ref=np.array([[0,1,0],[0,0,0],[-1,0,0],[1,0,0],[2,0,0],[1,-1,0]],dtype=np.float32)
    perm=[5,3,4,1,2,0]
    swapped=ref[perm]
    print('rdkit',rdBase.rdkitVersion,'numpy',np.__version__)
    for shift in (0,5):
        pred=swapped+np.array([shift,0,0],dtype=np.float32)
        e,p,n=fixed_rmsd(m,pred,ref)
        assert e.dtype==np.float32 and e==shift and list(p)==perm
        print('dx',shift,'fixed no permutation',np.sqrt(np.mean(np.sum((ref-pred)**2,axis=1))),'fixed symmetry',e,'perms',n)
    try:fixed_rmsd(m,ref,ref,cap=1)
    except ValueError:print('truncated mapping rejected')
    else:raise AssertionError
