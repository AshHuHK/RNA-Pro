"""Only synthetic molecules and coordinates. Run with bash cpu.sh test_physics75.py."""
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent/'if4_w1_p0'))
import torch as t
from rdkit import Chem
from physics75 import Physics,ARMS
from energy_iface import Interface
from projection import steps


def ring():
    a=t.arange(6)*t.pi/3
    return 1.39*t.stack((a.cos(),a.sin(),a*0),1)


def model():
    r=ring()
    key=[(1,k) for k in ('N1','C2','N3','C4','C5','C6','O2','O4')]
    chain=('U',key,t.cat([r,r[[1,3]]*1.95]))
    m=Chem.MolFromSmiles('n1cc(N)cnc1')
    z=t.zeros(7,3)
    z[[0,1,2,4,5,6]]=r
    z[3]=2*r[2]
    z+=t.tensor([.65,.2,3.78])
    return chain,m,z


def check_eq(phys,chain,m,anchor,x,flex):
    q=Interface(*chain,m,anchor)
    e,f,new,_,_=steps(q,x,flex,t.zeros_like(x))
    a,b,c=phys.scores(x[:,None],grad=True)
    a0,b0,c0=phys.scores(x[:,None])
    assert b0=={} and tuple(a)==tuple(b)==ARMS
    assert all(not v.requires_grad for y in (a,b,c) for v in y.values())
    assert c['hard'].dtype==t.bool and c['contacts'].dtype==t.int64
    assert all(t.equal(c[k],f[k]) and t.equal(c[k],c0[k]) for k in c)
    y=phys.project(x[:,None],b,flex)
    assert all(t.equal(a[k],e[k]) and t.equal(a0[k],e[k]) for k in ARMS)
    assert all(t.equal(y[k][:,0],new[k]) for k in ARMS)
    for k in ARMS:
        u=x.clone().requires_grad_()
        direct=-t.autograd.grad(q.score(u)[0][k].sum(),u)[0]
        t.testing.assert_close(b[k][:,0],direct,atol=2e-5,rtol=3e-5)
    print('IF4 1+1 energies/metadata/steps bitwise identical; independent force VJP close; flex',flex)


def check_fd(phys,x,flex):
    _,f,_=phys.scores(x,True)
    v=t.tensor([[.4,-.2,.5,.1,-.08,.15]+([.37]*phys.kin.nrot if flex else [])])
    jac=phys.kin.jac(x[:,0])
    d=t.einsum('bijk,bk->bij',jac,v)
    a=-(f['TrueForce'][:,0]*d).sum()
    eps=.0015
    def fun(q):
        y=phys.kin.apply(x[:,0],q)
        return phys.scores(y[:,None])[0]['TrueForce'].sum()
    b=(fun(eps*v)-fun(-eps*v))/(2*eps)
    assert abs(a)>1e-4 and (abs(a-b)<1e-5 or abs(a-b)<1e-3*abs(a)),(a,b)
    print('FP32 tangent derivative',a.item(),b.item(),'flex',flex)


def check_covariance(chain,m,z):
    seq,keys,r=chain
    rot=t.tensor([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    assert t.det(rot)>0
    def affine(x):
        return x@rot+t.tensor([1.,2.,-3.])
    idx=list(reversed(range(len(z))))
    other=Chem.RenumberAtoms(m,idx)
    receptor=(seq,list(reversed(keys)),affine(r.flip(0)))
    a=Physics([chain],m,z[None])
    b=Physics([receptor],other,affine(z[idx])[None])
    x=z[None,None]
    e,f,g=a.scores(x,True)
    with t.no_grad():
        ee,ff,gg=b.scores(affine(x[:,:,idx]),True)
    for k in ARMS:
        t.testing.assert_close(e[k],ee[k],rtol=1e-4,atol=1e-5)
        t.testing.assert_close(f[k][:,:,idx]@rot,ff[k],rtol=1e-3,atol=1e-4)
    assert t.equal(g['hard'],gg['hard']) and t.equal(g['contacts'],gg['contacts'])
    for k in ARMS:
        assert t.equal(f[k],a.scores(x,True)[1][k])
    print('synthetic atom reordering, proper rotation, translation and repeatability PASS')


def check_multi(chain,m,z):
    seq,keys,r=chain
    trans=t.tensor([12.,1.,-1.])
    chain2=(seq,keys,r+trans)
    anchor=t.stack((z,z+trans))
    x=anchor[None].repeat(3,1,1,1)
    x[1,1,3,0]+=.13
    x[2,1]=x[2,0]  # Isolated copy/copy hard clash
    u=Physics([chain,chain2],m,anchor)
    e,f,meta=u.scores(x,True)
    assert meta['hard'].tolist()==[False,False,True]
    I=sum(Interface(*chain,m,anchor[i]).kin.internal(x[:,i]) for i in range(2))
    assert t.equal(I,meta['I']) and I[1]>0
    assert e['RepulsionOnly'][2]-I[2]>1
    assert all(v.shape==x.shape and t.isfinite(v).all() for v in f.values())
    for arm in ARMS:
        assert e[arm].shape==(3,) and not e[arm].requires_grad and e[arm].dtype==t.float32
    # Reorder chains and copies, keeping each anchor paired with its copy.
    e2,f2,c2=Physics([chain2,chain],m,anchor.flip(0)).scores(x.flip(1),True)
    for arm in ARMS:
        t.testing.assert_close(e2[arm],e[arm],rtol=2e-5,atol=1e-5)
        t.testing.assert_close(f2[arm].flip(1),f[arm],rtol=2e-5,atol=2e-5)
    for k in meta:
        assert t.equal(meta[k],c2[k])
    y=u.project(x,f,True)
    for k in y:
        rms=(y[k]-x).square().sum(-1).mean(-1).sqrt()
        assert rms.max()<=.10
    # Mechanical force and its opposite act independently on each copy.
    force=t.zeros_like(x)
    force[:,0,:,1]=1
    force[:,1,:,1]=-1
    force[1,0,0,0]=t.nan
    y=u.project(x,dict(control=force,zero=t.zeros_like(x)),False)
    assert t.equal(x,y['zero']) and t.equal(y['control'][1,0],x[1,0])
    assert (y['control'][0,0,:,1]>x[0,0,:,1]).all() and (y['control'][0,1,:,1]<x[0,1,:,1]).all()
    # Near-copy overlap should have opposite interaction forces.
    distant=(seq,keys,r+100)
    v=Physics([distant],m,anchor)
    pair=x[0:1].clone()
    pair[:,1]=pair[:,0]+t.tensor([0.,0.,1.8])
    ev,fv,cv=v.scores(pair,True)
    assert cv['hard'].item() and cv['contacts'].item()==0
    assert fv['RepulsionOnly'][0,0,:,2].sum()<0 and fv['RepulsionOnly'][0,1,:,2].sum()>0
    # Force batching and degenerate rejection.
    u._batch=1
    ee,ff,mm=u.scores(x,True)
    for arm in ARMS:
        t.testing.assert_close(ee[arm],e[arm])
        t.testing.assert_close(ff[arm],f[arm],atol=5e-5,rtol=2e-5)
    broken=x.clone()
    broken[2,0]=0
    assert t.equal(u.project(broken,dict(push=force),True)['push'][2,0],broken[2,0])
    print('multi-chain and multi-copy order, contacts, I once, cross repulsion, cap, degeneration PASS')


def main():
    chain,m,z=model()
    phys=Physics([chain],m,z[None])
    x=t.stack([z,z+.25,z-.15])
    check_eq(phys,chain,m,z,x,False)
    check_fd(phys,x[:1,None],False)
    check_covariance(chain,m,z)
    check_multi(chain,m,z)
    # Synthetic flexible chain, coordinates hand-constructed in Angstroms.
    m2=Chem.MolFromSmiles('CCCO')
    y=t.tensor([[-1.,0.,3.3],[.4,.3,3.4],[.7,1.6,3.1],[2.,1.9,3.6]])
    q=Physics([chain],m2,y[None])
    assert q.kin.nrot>0
    check_eq(q,chain,m2,y,t.stack([y,y+.15]),True)
    check_fd(q,y[None,None],True)
    print('PASS synthetic only; threads',t.get_num_threads(),'dtype',t.get_default_dtype())


if __name__=='__main__':
    main()
