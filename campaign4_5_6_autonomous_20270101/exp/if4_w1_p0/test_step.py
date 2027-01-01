from test_energy import *
from projection import *
m,k,r,x=toy()
obj=Interface('U',k,r,m,x)
with t.no_grad():
    z=x[None].repeat(5,1,1)
    z=z+t.randn((len(z),1,3),generator=sampling('test'))*.15
    E,g,y,q,a=steps(obj,z,False,t.randn(z.shape,generator=sampling('motion')))
    assert (a[0]>0).all()
    for n in ARMS+EXTRA:
        v=dose(y,z,n)
        assert v['D'].max()<=.10
        print(n,'RMS',v['D'].tolist(),'attraction',v['Datt'].tolist())
        assert t.isfinite(y[n]).all()
        assert t.equal(motions(obj.kin,z,q[n])['Dtorsion'],t.zeros(len(z)))
    assert t.equal(z,y['RepulsionOnly'])
    assert all(t.equal(g[k],obj.terms(z)[k]) for k in g)
    print('PASS synthetic direct nonzero attraction, projection, no common repulsion, no torsions')
