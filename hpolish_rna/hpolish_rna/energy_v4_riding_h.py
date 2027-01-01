"""Differentiable riding hydrogens for standard RNA. All distances are in Å.

Only movable RNA atoms carry modelled hydrogens. The chemistry monitor and
output coordinates always use the original heavy-atom graph. No external
force field, structure lookup, residue-specific scoring or random sampling.
"""
import math
import torch
from . import energy_v31 as base
from .energy_v31 import polish, F, dist

WEIGHT = 6.0
HH = 2.08
# Aromatic CH, aliphatic CH, imino NH and hydroxyl OH lengths.
CH_AR, CH_AL, NH, OH = .93, .98, .86, .84
RING = {
    'A': (('C2','N1','N3'),('C8','N7','N9')),
    'G': (('N1','C2','C6'),('C8','N7','N9')),
    'U': (('C5','C4','C6'),('C6','C5','N1'),('N3','C2','C4')),
    'C': (('C5','C4','C6'),('C6','C5','N1')),
}
AMINO = {'A': ('N6','C6','N1'), 'C': ('N4','C4','N3'), 'G': ('N2','C2','N3')}
ACCEPT_N = {'A': {'N1','N3','N7'}, 'G': {'N3','N7'}, 'C': {'N3'}, 'U': set()}

def unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1.e-6)

def _frames(x, idx):
    p,a,b = x[idx].unbind(1)
    axis = unit(p-a)
    side = b-a
    side = unit(side-axis*(axis*side).sum(-1,keepdim=True))
    return p,axis,side

def _tetra(x, idx):
    p,a,b,c = x[idx].unbind(1)
    return p+CH_AL*unit(unit(p-a)+unit(p-b)+unit(p-c))

def _ring(x, idx, length):
    p,a,b = x[idx].unbind(1)
    return p+length*unit(unit(p-a)+unit(p-b))

def _methylene(x, idx):
    p,a,b = x[idx].unbind(1)
    mid=unit(unit(p-a)+unit(p-b))*math.sqrt(1/3)
    normal=unit(torch.linalg.cross(a-p,b-p))*math.sqrt(2/3)
    return torch.cat([p+CH_AL*(mid+normal),p+CH_AL*(mid-normal)])

def _amino(x, idx):
    p,axis,side=_frames(x,idx)
    return torch.cat([p+NH*(.5*axis+math.sqrt(.75)*side),
                      p+NH*(.5*axis-math.sqrt(.75)*side)])

def _oh(x,idx,rot):
    p,axis,side=_frames(x,idx)
    plane=side*rot[:,0:1]+torch.linalg.cross(axis,side)*rot[:,1:2]
    return p+OH*(axis/3+math.sqrt(8/9)*plane)

def pair_dist(a,b):
    return torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist')

def _tensor(rows,n):
    return torch.tensor(rows,dtype=torch.long).reshape(-1,n)

class RidingHydrogens:
    """Fixed topology and OH rotamers, differentiable local frames at every step."""
    def __init__(self,g,seq,token,names,elements):
        lookup={(int(i),str(n)):j for j,(i,n) in enumerate(zip(token[:g.r],names[:g.r]))}
        ring=[];length=[];sugar=[];ch2=[];amino=[];oh=[]
        linked=set(g.links[0].tolist())
        for i,b in enumerate(seq):
            def ids(*atoms):
                return [lookup[i,a] for a in atoms]
            for p,a,c in RING[b]:
                ring.append(ids(p,a,c))
                length.append(NH if p.startswith('N') else CH_AR)
            for p,near in base.SUGAR.items():
                sugar.append(ids(p,*('N1' if k=='N9' and b in 'CU' else k for k in near)))
            ch2.append(ids("C5'","C4'","O5'"))
            if b in AMINO:amino.append(ids(*AMINO[b]))
            oh.append(ids("O2'","C2'","C1'"))
            if lookup[i,"O3'"] not in linked:oh.append(ids("O3'","C3'","C4'"))
        self.ring=_tensor(ring,3)
        self.length=torch.tensor(length,dtype=F)[:,None]
        self.sugar=_tensor(sugar,4)
        self.ch2=_tensor(ch2,3)
        self.amino=_tensor(amino,3)
        self.oh=_tensor(oh,3)
        self.parent=torch.cat([a[:,0] for a in (self.sugar,self.ch2,self.ch2,self.ring,self.amino,self.amino,self.oh)])
        self.donor=torch.tensor([str(elements[i]).upper() in ('O','N') for i in self.parent.tolist()])
        self.acceptor=torch.tensor([str(e).upper()=='O' or
            (str(e).upper()=='N' and (j>=g.r or str(names[j]) in ACCEPT_N[seq[int(token[j])]]))
            for j,e in enumerate(elements)])
        # Heavy graph shells. H--heavy excludes parent through graph distance 2.
        # H--H excludes same or directly bonded parents (through 1-4).
        adj=[{j} for j in range(g.r)]
        for a,b in torch.cat([g.bonds,g.links],dim=1).T.tolist():
            adj[a].add(b);adj[b].add(a)
        one=_tensor([(a,b) for a,l in enumerate(adj) for b in sorted(l)],2).T
        two=_tensor([(a,b) for a,l in enumerate(adj) for b in sorted(set().union(*(adj[k] for k in l)))],2).T
        x=g.ref
        with torch.no_grad():
            # For local O-H torsions choose a staggered orientation using only the
            # input heavy atoms. Never differentiate through a discrete choice.
            self.two=two
            self.rot=self._rotamers(x,two)
            self._neighbors(x,g,one,two,elements)

    def _rotamers(self,x,two):
        angles=torch.arange(12,dtype=F)*(math.pi/6)
        rot=torch.stack((angles.cos(),angles.sin()),dim=1)
        forbidden=torch.zeros((len(self.oh),len(x)),dtype=torch.bool)
        mapping=torch.full((len(x),),-1,dtype=torch.long)
        mapping[self.oh[:,0]]=torch.arange(len(self.oh))
        r=mapping[two[0]]
        take=r>=0
        forbidden[r[take],two[1,take]]=True
        vals=[]
        for candidate in rot:
            h=_oh(x,self.oh,candidate.expand(len(self.oh),-1))
            d=pair_dist(h,x).masked_fill(forbidden,20.)
            score=(torch.where(self.acceptor,1.65,2.45)-d).relu().square()
            attract=torch.exp(-((d-1.9)/.4).square())*self.acceptor
            vals.append(score.sum(1)-.04*attract.amax(1))
        return rot[torch.stack(vals).argmin(0)]

    def _neighbors(self,x,g,one,two,elements):
        # Chunking bounds memory even when the protein is much larger than RNA.
        # The parent displacements cannot exceed CAP. Use a conservative shell.
        p=self.parent
        relation=torch.zeros((g.r,g.r),dtype=torch.uint8)
        relation[two[0],two[1]]=2
        relation[one[0],one[1]]=1
        hh=[];heavy=[]
        for i in range(0,len(p),256):
            ps=p[i:i+256]
            mask=pair_dist(x[ps],x[:g.r]) < HH+2*(CH_AL+base.CAP)+.01
            mask &= relation[ps]!=1
            a,b=torch.where(mask[:,p])
            t=(a+i)<b
            hh.append(torch.stack([a[t]+i,b[t]]))
            mask=pair_dist(x[ps],x) < 2.65+CH_AL+2*base.CAP+.01
            mask[:,:g.r] &= relation[ps]==0
            mask &= ~(self.donor[i:i+256,None] & self.acceptor[None,:])
            a,b=torch.where(mask)
            heavy.append(torch.stack([a+i,b]))
        self.hh=torch.cat(hh,dim=1)
        self.heavy=torch.cat(heavy,dim=1)
        radius=torch.tensor([{'O':2.45,'N':2.50,'C':2.65}.get(str(e).upper(),2.60) for e in elements],dtype=F)
        self.limit=radius[self.heavy[1]]

    def coordinates(self,x):
        return torch.cat((_tetra(x,self.sugar),_methylene(x,self.ch2),
            _ring(x,self.ring,self.length),_amino(x,self.amino),_oh(x,self.oh,self.rot)))

    def energy(self,x):
        h=self.coordinates(x)
        i,j=self.heavy
        hdist=torch.linalg.vector_norm(h[i]-x[j],dim=-1)
        return (self.limit-hdist).relu().square().sum()+(HH-dist(h,self.hh)).relu().square().sum()

class Geometry(base.Geometry):
    """V3.1 constraints plus explicit RNA riding hydrogen repulsion."""
    def __init__(self,coords,seq,token,names,elements,bond_table,ideal,ligand=None,**options):
        super().__init__(coords,seq,token,names,elements,bond_table,ideal,ligand,**options)
        self.hydrogen=RidingHydrogens(self,seq,token,names,elements)

    def energy(self,u,hard):
        return super().energy(u,hard)+WEIGHT*self.hydrogen.energy(self.xyz(u))
