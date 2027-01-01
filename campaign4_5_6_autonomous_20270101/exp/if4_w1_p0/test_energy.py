"""Synthetic planar donor and acceptor example, never a W0 evaluation."""
from common import *
from energy_iface import *
def toy():
    # Artificial ring and two exocyclic acceptors
    ang=t.arange(6)*t.pi/3
    base=1.39*t.stack((ang.cos(),ang.sin(),ang*0),1)
    r=t.cat([base,base[[1,3]]*1.95])
    k=[(1,a) for a in ['N1','C2','N3','C4','C5','C6','O2','O4']]
    m=Chem.MolFromSmiles('n1cc(N)cnc1')
    idx=[0,1,2,4,5,6]
    x=t.zeros(7,3)
    x[idx]=base
    x[3]=base[2]*2
    x+=t.tensor([.65,.2,3.78])
    return m,k,r,x
def go():
    m,k,r,x=toy()
    base=Interface('U',k,r,m,x)
    x=x[None]
    assert t.equal(x,base.kin.apply(x,t.zeros(1,6+base.kin.nrot)))
    def calc(a,z):
        z=z.detach().requires_grad_()
        val,s=a.score(z)
        g=t.stack([t.autograd.grad(e.sum(),z,retain_graph=True)[0] for e in val.values()])
        return t.stack(list(val.values())),g
    e,g=calc(base,x)
    print('e,g',e.detach().ravel().tolist(),g.flatten(1).norm(dim=1).tolist())
    assert t.isfinite(e).all() and t.isfinite(g).all()
    M=t.tensor([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    assert t.det(M)>0
    def transform(z):return z@M+t.tensor([1.,2.,-3.])
    i=list(reversed(range(len(r))))
    q=Interface('U',[k[j] for j in i],transform(r[i]),m,transform(x[0]))
    e2,g2=calc(q,transform(x))
    t.testing.assert_close(e,e2,rtol=1e-4,atol=1e-5)
    t.testing.assert_close(g@M,g2,rtol=1e-3,atol=1e-4)
    s=[6,5,4,3,2,1,0]
    m2=Chem.RenumberAtoms(m,s)
    q=Interface('U',k,r,m2,x[0,s])
    e2,g2=calc(q,x[:,s]);t.testing.assert_close(e,e2,rtol=1e-4,atol=1e-5)
    t.testing.assert_close(g[:,:,s],g2,rtol=1e-3,atol=1e-4)
    v=t.tensor([[.4,-.2,.5,.1,-.08,.15]])
    a=(g[0]*t.einsum('bijk,bk->bij',base.kin.jac(x),v)).sum()
    eps=.0015
    def energy(u):return base.score(base.kin.apply(x,u))[0]['TrueForce'].sum()
    b=(energy(eps*v)-energy(-eps*v))/(2*eps)
    print('FP32 projection',float(a),float(b),float((a-b).abs()))
    assert abs(a)>1e-3 and (abs(a-b)<=1e-5 or abs(a-b)<1e-3*abs(a))
    for z in [x*0, x+1, x-1, x+20, x.repeat(3,1,1)]:
        e0,g0=calc(base,z)
        assert t.isfinite(e0).all() and t.isfinite(g0).all()
    e1,g1=calc(base,x)
    assert t.equal(e1,e) and t.equal(g1,g)
    print('PASS synthetic rotation, reorder, translation, degenerate, zero step, large moves, deterministic')
if __name__=='__main__':go()
