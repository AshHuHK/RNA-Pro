"""FP32, batched one-step generalized rigid and torsional coordinate projection."""
from common import *
from energy_iface import ARMS,unit,cd,ids
EXTRA=('Reverse','Random')
def grad(v,x):
    g=t.autograd.grad(v.sum(),x,retain_graph=True)[0]
    assert t.isfinite(g).all()
    return g
def project(kin,x,forces,flex):
    jac=kin.jac(x).flatten(1,2)
    if not flex:jac=jac[:,:,:6]
    tr=jac.transpose(-2,-1)
    G=tr@jac
    pre=t.linalg.solve(G+1.e-3*t.eye(G.shape[-1]),tr)
    f=t.stack(list(forces.values()),0)
    q=(pre[None]@f.flatten(2)[...,None]).squeeze(-1)
    amp=(jac[None]@q.unsqueeze(-1)).squeeze(-1).square().sum(-1).div(x.shape[1]).sqrt()
    q=q*(.095/amp.clamp_min(1.e-7)*(amp>1.e-7))[...,None]
    if not flex:q=t.nn.functional.pad(q,(0,kin.nrot))
    X=x.repeat(len(forces),1,1)
    Q=q.flatten(0,1)
    def motion(q):return kin.apply(X,q)
    for _ in range(2):
        y=motion(Q);size=magnitude(y-X)
        Q=Q*(.095/size.clamp_min(1.e-7)*(size>1.e-7))[:,None]
    y=motion(Q);size=magnitude(y-X)
    reject=(size>.10)|(size<=1.e-7)
    Q[reject]=0
    y=motion(Q)
    assert t.isfinite(y).all() and magnitude(y-X).max()<=.10
    return ({n:v for n,v in zip(forces,y.view_as(f))},
            {n:v for n,v in zip(forces,Q.reshape(len(f),len(x),-1))},amp)

def steps(obj,x,flex,noise):
    with t.enable_grad():
        z=x.detach().requires_grad_()
        energies,f=obj.score(z)
        common=-grad(energies['RepulsionOnly'],z)
        h,j,p,s,o,b,c=(grad(f[k],z) for k in 'HJPSOBC')
    core=common+.25*b
    vectors=[core+h+p,core+j+p,core+h+s,core+h+o,common+4*c,common]
    forces=dict(zip(ARMS,vectors))
    forces.update(Reverse=-vectors[0],Random=noise,noH=core+p,noP=core+h)
    y,params,amp=project(obj.kin,x,forces,flex)
    return {n:v.detach() for n,v in energies.items()},{k:v.detach() for k,v in f.items()},y,params,amp

def dose(y,x,arm):
    true=y['TrueForce'];real=y[arm]
    shared=y['RepulsionOnly']
    wo=y[{'J_perm_DA':'noH','J_shift_stack':'noP','J_ortho_stack':'noP'}.get(arm,'RepulsionOnly')]
    changed=real-wo;ref=true-wo
    return dict(D=magnitude(real-x),Datt=magnitude(real-shared),Dpart=magnitude(changed),
                Dpart_true=magnitude(ref),part_gap=magnitude(changed-ref),
                max_move=t.linalg.vector_norm(real-x,dim=-1).amax(-1))
def motions(kin,x,q):
    qr=q.clone();qr[:,:3]=0;qr[:,6:]=0
    qt=q.clone();qt[:,:6]=0
    return dict(Drotation=magnitude(kin.apply(x,qr)-x),Dtorsion=magnitude(kin.apply(x,qt)-x),
                Dtrans=t.linalg.vector_norm(q[:,:3],dim=-1))
