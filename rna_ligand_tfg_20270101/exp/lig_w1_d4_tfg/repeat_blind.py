"""Bitwise repeat on a new CPU process. Never writes in the prediction tree."""
from polish_batch import *

def repeat(path):
    model,key,seed,arm=path.relative_to(D/'poses').parts
    seq=roster[key]['seq'];lig=roster[key]['ccd']
    assert not (T/'STOP').exists()
    src=path/'raw.npz'
    with np.load(src,allow_pickle=False) as z:q=dict(z)
    r=int((q['token']<len(seq)).sum())
    idx={a:r+j for j,a in enumerate(q['atom_name'][r:])}
    order=np.array(list(range(r))+[idx[a] for a in c.G[lig]['names']])
    inv=np.argsort(order)
    tok,at,el=[q[k][order] for k in ('token','atom_name','element')]
    def chem(x):
        RNA={(int(i)+1,str(a)):p for i,a,p in zip(tok[:r],at[:r],x[:r],strict=True)}
        res,detail=c.pose(lig,x[r:],RNA,np.empty((0,3),np.float32),seq)
        res.update(lig_stereo=detail['lig_stereo'],lig_ez=detail['lig_ez'])
        return res
    g=Geometry(q['xyz'][0,order],seq,tok,at,el,c.BOND,c.IDEAL,c.graph(lig))
    a,b,info=polish(g,chem)
    saved=c.load(path/'polish.json')
    for k in ('skipped','rollback','why','stages'):
        assert saved[k]==info[k],(path,k)
    for name,u in [('fixed_budget',a),('with_rollback',b)]:
        p=path/(name+'.npz')
        assert c.sha(p)==saved[name+'_sha']
        with np.load(p,allow_pickle=False) as z:
            assert np.array_equal(z['xyz'][0].view('i4'),u[inv].view('i4')),path
    return [model,key,seed,arm,'exact',saved['rollback']]
if __name__=='__main__':
    arm={'native':'NoForce','oracle':'Diag_*'}[sys.argv[1]]
    paths=sorted(p.parent for p in (D/'poses').glob('*/*/*/'+arm+'/polish.json'))
    assert len(paths)==(48 if arm=='NoForce' else 45)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(repeat,paths):print(*row,flush=True)
