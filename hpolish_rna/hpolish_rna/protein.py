"""Conservative interface side-chain relaxation on canonical protein heavy atoms.

Only complete side chains are eligible. Closed proline and cysteine (possible
crosslinks) are immutable. Constraints are relative to the starting conformer.
This is a local correction and does not repair pre-existing protein defects.
"""
from itertools import combinations
import torch
from .energy_v31 import edges,clamp_norm,volume,dist,length
from .energy_v4_riding_h import pair_dist,unit

# Canonical bonds beyond CB. Polymer and C-alpha stereocentres are never moved.
PATHS={
    'ARG':'CB-CG-CD-NE-CZ-NH1 CZ-NH2',
    'ASN':'CB-CG-OD1 CG-ND2', 'ASP':'CB-CG-OD1 CG-OD2',
    'GLN':'CB-CG-CD-OE1 CD-NE2', 'GLU':'CB-CG-CD-OE1 CD-OE2',
    'HIS':'CB-CG-ND1-CE1-NE2-CD2-CG',
    'ILE':'CB-CG1-CD1 CB-CG2', 'LEU':'CB-CG-CD1 CG-CD2',
    'LYS':'CB-CG-CD-CE-NZ', 'MET':'CB-CG-SD-CE',
    'PHE':'CB-CG-CD1-CE1-CZ-CE2-CD2-CG',
    'SER':'CB-OG', 'THR':'CB-OG1 CB-CG2',
    'TRP':'CB-CG-CD1-NE1-CE2-CD2-CG CD2-CE3-CZ3-CH2-CZ2-CE2',
    'TYR':'CB-CG-CD1-CE1-CZ-CE2-CD2-CG CZ-OH',
    'VAL':'CB-CG1 CB-CG2',
}
# Each group uses three well-separated reference atoms followed by in-plane sites.
PLANES={
    'PHE':'CG CE1 CE2 CD1 CZ CD2 CB', 'TYR':'CG CE1 CE2 CD1 CZ CD2 OH CB',
    'TRP':'CG NE1 CZ3 CD1 CE2 CD2 CE3 CH2 CZ2 CB', 'HIS':'CG CE1 NE2 CD2 ND1 CB',
    'ARG':'NE NH1 NH2 CZ', 'ASN':'CB OD1 ND2 CG', 'ASP':'CB OD1 OD2 CG',
    'GLN':'CG OE1 NE2 CD', 'GLU':'CG OE1 OE2 CD',
}
CHI={'ILE':'CB CA CG1 CG2', 'THR':'CB CA OG1 CG2'}
CAP=.3499
BOND_TOL=.045
PLANE_TOL=.045

def height(x,quads):
    a,b,c,d=x[quads].unbind(1)
    return (unit(torch.linalg.cross(b-a,c-a))*(d-a)).sum(-1)

def _quads(rows):return torch.tensor(rows,dtype=torch.long).reshape(-1,4)
def _max(x):return float(x.max()) if x.numel() else 0.

class SideChains:
    def __init__(self,g,s):
        x=g.ref
        start=g.r+g.m
        stop=start+g.n_protein
        self.selected=[]
        self.index=torch.empty(0,dtype=torch.long)
        # Only atoms themselves within 3.5 A of clashing RNA residues qualify.
        token=torch.as_tensor(s.token)
        hot=g.rp[0,dist(x,g.rp)<2.10]
        if not len(hot):return
        colliding=torch.isin(token[:g.r],token[hot].unique())
        near=pair_dist(x[start:stop],x[:g.r][colliding]).amin(1)<3.5
        interface={i+start for i in torch.where(near)[0].tolist()}
        table={}
        for i in range(start,stop):
            table.setdefault(int(token[i]),{})[str(s.atom_name[i])]=i
        bonds=[];shape=[];chiral=[];planes=[]
        for atoms in table.values():
            aa=str(s.res_name[next(iter(atoms.values()))])
            if aa not in PATHS:continue
            paths=[p.split('-') for p in PATHS[aa].split()]
            expected={a for path in paths for a in path}|{'N','CA','C','O'}
            if set(atoms)-{'OXT'}!=expected:continue
            if any(str(s.element[atoms[a]]).upper()!=a[0] for a in expected):continue
            allowed=(set(atoms.values())&interface)-set(g.backbone)
            if not allowed:continue
            pairs=[(atoms[a],atoms[b]) for path in paths for a,b in zip(path,path[1:])]
            if any(float(length(x[i]-x[j]))>2. or float(length(x[i]-x[j]))<1.1 for i,j in pairs):continue
            self.selected.extend(sorted(allowed))
            bonds.extend((i,j) for i,j in pairs if i in allowed or j in allowed)
            # Restrain 1-3 and other short intramolecular distances, including
            # the anchoring CA-CB-X angles. Retain dihedral flexibility.
            shape.extend((i,j) for i,j in combinations(atoms.values(),2)
                         if (i in allowed or j in allowed) and float(length(x[i]-x[j]))<3.25)
            if aa in CHI:chiral.append([atoms[k] for k in CHI[aa].split()])
            if aa in PLANES:
                ids=[atoms[k] for k in PLANES[aa].split()]
                planes.extend([*ids[:3],last] for last in ids[3:])
        self.index=torch.tensor(self.selected,dtype=torch.long)
        if not self.selected:return
        self.bonds=edges(bonds);self.shape=edges(shape)
        self.chi=_quads(chiral);self.plane=_quads(planes)
        self.b0=dist(x,self.bonds);self.r0=dist(x,self.shape)
        self.v0=volume(x,self.chi);self.p0=height(x,self.plane)
        # Every new clash below 2.0 must start within 2.0+2*CAP. Include both
        # intra- and inter-residue nonbonds. The fixed backbone never changes.
        a,b=torch.where(pair_dist(x[self.index],x[start:stop])<2.85)
        bonded={tuple(sorted(ij)) for ij in bonds}
        candidates={tuple(sorted((self.selected[i],j+start))) for i,j in zip(a.tolist(),b.tolist())
                    if self.selected[i]!=j+start}-bonded
        self.nonbond=edges(sorted(candidates))
        self.d0=dist(x,self.nonbond)
        self.limit=torch.where(self.d0<2.,self.d0,2.08)

    def apply(self,x,u):
        # index_copy keeps signed zeros on frozen atoms exactly intact.
        return x.index_copy(0,self.index,x[self.index]+clamp_norm(u,CAP))

    def energy(self,x,hard):
        db=dist(x,self.bonds)-self.b0
        dv=volume(x,self.chi)-self.v0
        dp=height(x,self.plane)-self.p0
        dr=dist(x,self.shape)-self.r0
        overlap=(self.limit-dist(x,self.nonbond)).relu()
        return (160*db.square().sum()+18*dr.square().sum()+18*dv.square().sum()+
                65*dp.square().sum()+hard*(overlap.square().sum()+
                (db.abs()-.022).relu().square().sum()+(dp.abs()-.022).relu().square().sum()))

    def check(self,x):
        d=dist(x,self.nonbond)
        b=dist(x,self.bonds)
        v=volume(x,self.chi)
        dp=(height(x,self.plane)-self.p0).abs()
        return dict(new_clashes=int(((d<2.)&(self.d0>=2.)).sum()),
                    bond_bad=int(((b<1.10)|(b>2.)|((b-self.b0).abs()>BOND_TOL)).sum()),
                    stereo_bad=int(((v*self.v0<=0.)|(v.abs()<.35)).sum()),
                    plane_bad=int((dp>PLANE_TOL).sum()),bond_delta_max=_max((b-self.b0).abs()),
                    plane_delta_max=_max(dp),checked_bonds=len(b),checked_planes=len(dp),
                    checked_chiral=len(v),checked_nonbonds=len(d))
