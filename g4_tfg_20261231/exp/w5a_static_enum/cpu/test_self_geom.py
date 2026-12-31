"""Synthetic, FP32 CPU only. No structure, sequence, command or score files."""
import os
import json
import numpy as np
from self_geom import BASE, _plane, _packing, _stack, self_cmd, unmasked

F = np.float32
Q = [list(range(4*i,4*i+4)) for i in range(3)]
ions = np.array([[0,0,1.7],[0,0,5.1]],dtype=F)


def fixture(heights):
    x = {}
    square = np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],dtype=F)
    for row,z in zip(Q,heights):
        p = np.array([0,0,z],dtype=F)
        for i,u,v in zip(row,square,np.roll(square,-1,axis=0)):
            for name in BASE:
                x[i,name] = p+F(4)*u
            x[i,"O6"] = p+F(2)*u
            x[i,"N7"] = p+F(3)*u
            x[i,"N1"] = p+F(2)*v+F(3)*u
            x[i,"N2"] = p+F(3)*v+F(3)*u
    return x


def check():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    x = fixture([0,3.4,6.8])
    p = _plane(x,Q[0])
    assert all(v.dtype==F for v in p)
    checked = self_cmd(x,ions,Q)
    assert checked==dict(self_path=1,self_rings=3,self_edges=12,coord_contacts=16)
    assert self_cmd(x,ions[::-1],Q)==checked
    assert self_cmd(x,ions,Q[:2])["coord_contacts"]==8
    assert self_cmd(x,ions[::-1],Q[:2])["coord_contacts"]==8
    duplicated = np.array([[0,0,3.4],[0,0,50]],dtype=F)
    # With both gaps identical only one ion can earn the eight contacts.
    folded = fixture([0,3.4,0])
    duplicated[0,2] = F(1.7)
    assert self_cmd(folded,duplicated,Q)["coord_contacts"]==8
    assert self_cmd(folded,ions,Q)["self_path"]==0
    assert unmasked(folded,"G"*12,3)==dict(unmasked_path=0,unmasked_rings=3)
    assert self_cmd(x,ions,[q[::-1] for q in Q])["self_edges"]==0
    assert self_cmd(x,ions,[Q[1],Q[0],Q[2]])["self_path"]==0
    assert unmasked(x,"G"*12,3)==dict(unmasked_path=1,unmasked_rings=3)
    assert unmasked(x,"G"*12,2)==dict(unmasked_path=1,unmasked_rings=2)
    assert unmasked(x,"G"*8,3)==dict(unmasked_path=0,unmasked_rings=2)
    assert unmasked(x,"G"*3,2)==dict(unmasked_path=0,unmasked_rings=0)
    print("three-layer",json.dumps(checked),"FP32, dual direction, assignment and non-neighbor checks PASS")
    # An isolated adjacent pair and a disjoint third ring do not form a three-layer path.
    isolated=fixture([0,3.4,20])
    assert unmasked(isolated,"G"*12,3)==dict(unmasked_path=0,unmasked_rings=3)
    assert unmasked(isolated,"G"*12,2)==dict(unmasked_path=1,unmasked_rings=2)
    for atom,d in (("N1",F(2.4)),("N2",F(3.6))):
        tmp=x.copy()
        tmp[0,atom]=tmp[1,("O6" if atom=="N1" else "N7")]+np.array([d,0,0],dtype=F)
        assert self_cmd(tmp,ions,Q)["self_edges"]==12
        tmp[0,atom]=tmp[1,("O6" if atom=="N1" else "N7")]+np.array([4,0,0],dtype=F)
        assert self_cmd(tmp,ions,Q)["self_edges"]==11
    tmp=x.copy()
    tmp[0,"C8"]=np.array([0,0,12],dtype=F)
    assert self_cmd(tmp,ions,Q)["self_rings"]==2
    print("directed dual-window boundaries, 40-atom plane, isolated third ring PASS")
    # First quartet conflicts with every remaining quartet. Greedy packing fails.
    def ring(ids,z):
        return (frozenset(ids),(np.array([0,0,z],dtype=F),np.array([0,0,1],dtype=F)))
    a,b,c=(ring(q,z) for q,z in zip(Q,[0,3.4,6.8]))
    trap=ring([0,4,8,9],30)
    assert _packing([trap,a,b,c],3)==(1,3)
    assert _packing([a,b,ring([0,8,9,10],6.8)],3)==(0,2)
    assert _packing([a,a,a],3)==(0,1)
    assert _packing([c,a,b],3)==(1,3)
    p0,n0=a[1]
    p1,n1=b[1]
    assert not _stack((p0,n0),(p1+np.array([2.6,0,0],dtype=F),n1))
    assert not _stack((p0,n0),(p1,np.array([1,0,0],dtype=F)))
    assert _stack((p0,n0),(p1,-n1))
    assert not _stack((p0,n0),(F(.7)*p1,n1))
    print("non-greedy packing, mutually exclusive endpoints, stack offsets and normals PASS")
    try:
        self_cmd(x,ions.astype("float64"),Q)
    except ValueError:
        pass
    else:
        raise AssertionError("non-FP32 input accepted")
    print("PASS synthetic CPU FP32")


if __name__=="__main__":
    check()
