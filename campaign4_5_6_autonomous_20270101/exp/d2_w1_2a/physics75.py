"""FP32 assembly adapter for the frozen IF4 interface and one-step projector.

The caller supplies the complete assembly and heavy graph. No label inputs.
The IF4 directory must be on sys.path before importing this module.
"""
from copy import copy
import torch as t
from rdkit import Chem
from energy_iface import Interface, ARMS, RADII, grouped, cd
from kinematics import Kinematics
from projection import project as project68, grad as derivative


def _merged_receptor(chains, mol, anchor):
    """Build riding H locally, then combine all sites before any saturation."""
    sub = [Interface(seq, keys, r.detach().clone(), mol, anchor)
           for seq, keys, r in chains]
    if not sub:
        raise ValueError('empty receptor')
    if len(sub) == 1:
        return sub[0]
    obj = copy(sub[0])
    obj.r = t.cat([s.r for s in sub])
    obj.rij = t.cat([s.rij for s in sub], 1)
    obj.exempt = t.cat([s.exempt for s in sub], 1)
    obj.f = {k:t.cat([s.f[k] for s in sub]) for k in ('hydrogen','polar','acceptor')}
    parents, neighbors, rings = [], [], []
    offset = 0
    for j,s in enumerate(sub):
        parents.append(s.f['parent'] + offset)
        ix = s.f['neighbors']
        neighbors.append(t.where(ix >= 0, ix + offset, ix))
        for i, ring in s.f['rings']:
            rings.append(((j,i), [a+offset for a in ring]))
        offset += len(s.r)
    obj.f.update(parent=t.cat(parents), neighbors=t.cat(neighbors), rings=rings)
    obj.rd = obj.f['parent'][obj.f['polar']]
    obj.rh = obj.f['hydrogen'][obj.f['polar']]
    obj.ra = t.where(obj.f['acceptor'])[0]
    obj.hg = grouped(obj.rd.tolist())
    obj.hgroups = grouped((obj.la if len(obj.rd) else []) + (obj.ld if len(obj.ra) else []))
    obj.rb = grouped([i for i,_ in rings])
    if obj.rb:
        obj.rc = t.cat([s.rc for s in sub if s.rb])
        obj.rn = t.cat([s.rn for s in sub if s.rb])
    return obj


class Physics:
    def __init__(self, chains, mol, anchor):
        if (anchor.ndim!=3 or len(anchor) not in (1,2) or anchor.dtype!=t.float32
                or anchor.device.type!='cpu' or anchor.shape[1:]!=(mol.GetNumAtoms(),3)):
            raise ValueError('expected CPU FP32 anchor [1 or 2, atoms, 3]')
        first = _merged_receptor(chains, mol, anchor[0])
        self.kin = first.kin
        self._sites = [first]
        self._shape = anchor.shape
        if len(anchor)==2:
            second = copy(first)
            graph = Chem.Mol(mol)
            Chem.SanitizeMol(graph)
            Chem.GetSymmSSSR(graph)
            second.kin = Kinematics(graph, anchor[1])
            if second.kin.axes!=self.kin.axes:
                raise ValueError('copies have inconsistent kinematics')
            self._sites.append(second)
            r = t.tensor([RADII[a.GetSymbol().upper()] for a in mol.GetAtoms()], dtype=t.float32)
            self._limit = (.85*(r[:,None]+r[None,:])).clamp_min(2.05)
        # Bound peak workspace for explicit dense FP32 distances and angular fields.
        self._batch = max(1,min(128,3_000_000//(len(first.r)*first.natoms*len(anchor))))

    def _check(self,x):
        if (x.device.type!='cpu' or x.dtype!=t.float32 or tuple(x.shape[1:])!=self._shape
                or not len(x) or not t.isfinite(x).all()):
            raise ValueError('expected nonempty finite CPU FP32 [B, copies, atoms, 3]')

    def _part(self, x, grad):
        z = x.detach().requires_grad_(grad)
        energy, f = self._sites[0].score(z[:,0])
        if len(self._sites)==2:
            extra,g = self._sites[1].score(z[:,1])
            dist = cd(z[:,0],z[:,1])
            cross = ((self._limit-dist).relu()/.35).square().sum((1,2))
            energy = {a:energy[a]+extra[a]+cross for a in ARMS}
            f = {**{k:f[k]+g[k] for k in ('I','contacts','H','J','P','S','O','B','C')},
                 'hard':f['hard'] | g['hard'] | (dist.amin((1,2))<2)}
        forces = {}
        if grad:
            # Same decomposition and addition order as projection.steps in IF4.
            rep = -derivative(energy['RepulsionOnly'], z)
            h,j,p,s,o,b,c = (derivative(f[k],z) for k in 'HJPSOBC')
            common = rep + .25*b
            forces = dict(zip(ARMS,(common+h+p,common+j+p,common+h+s,common+h+o,rep+4*c,rep)))
        if not all(t.isfinite(y).all() for y in (*energy.values(),*forces.values())):
            raise FloatingPointError('nonfinite score or force')
        return ({k:v.detach() for k,v in energy.items()},
                {k:v.detach() for k,v in forces.items()},
                {k:f[k].detach() for k in ('I','contacts','hard')})

    def scores(self, x, grad=False):
        """Total scores, optional negative Cartesian gradients, and shared checks."""
        self._check(x)
        with t.set_grad_enabled(grad):
            if len(x)<=self._batch:
                return self._part(x,grad)
            chunks = [self._part(block,grad) for block in x.split(self._batch)]
            return tuple({k:t.cat([d[k] for d in group]) for k in group[0]} for group in zip(*chunks))

    @t.no_grad()
    def project(self, x, forces, flex):
        """One rigid or rigid+torsion step per copy. Degenerate copies stay fixed."""
        self._check(x)
        if not forces:
            return {}
        flat = x.detach().reshape(-1,self.kin.n,3)
        i,j = self.kin.bonds.T
        bad = ((flat[:,i]-flat[:,j]).square().sum(-1)<=1e-12).any(-1)
        vectors = {}
        for k,f in forces.items():
            if f.shape!=x.shape or f.device.type!='cpu' or f.dtype!=t.float32:
                raise ValueError('force must match CPU FP32 coordinate shape')
            v = f.detach().reshape_as(flat)
            invalid = bad | ~t.isfinite(v).all((1,2))
            vectors[k] = v.masked_fill(invalid[:,None,None],0.)
        out,_,_ = project68(self.kin,flat,vectors,bool(flex))
        return {a:y.reshape_as(x).detach() for a,y in out.items()}
