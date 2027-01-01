"""Local clean-atom anchors, discrete mid-run OH reorientation and optional protein motion."""
import torch
from types import SimpleNamespace
from .energy_v31 import F, dist, length, polish, Geometry as Heavy
from .energy_v4_riding_h import Geometry as RidingGeometry

ANCHOR = 2.0
HYDROGEN = 6.0
SHELL = 3.0

def shell(g,s):
    """Keep other residues out of the anchoring atoms' soft contact shells.

    Suppress repulsion across the phosphodiester graph through 1-3 and
    shorten the N/O contact shell to allow base hydrogen bonds.
    """
    radii=torch.tensor([{'C':1.75,'O':1.45,'P':1.80,'N':1.55}[str(e).upper()]
                        for e in s.element[:g.r]],dtype=F)
    i,j=g.rr
    a,b=g.hydrogen.two
    take=~torch.isin(i*g.r+j,a*g.r+b)
    i,j=i[take],j[take]
    limit=radii[i]+radii[j]-.22
    both_polar=(radii[i]<=1.55)&(radii[j]<=1.55)
    limit=torch.where(both_polar,limit.clamp_max(2.64),limit)
    return torch.stack((i,j)),limit

def clean_atoms(g):
    """Detect the active sites on raw coordinates. Return the complementary RNA mask."""
    x=g.ref
    h=g.hydrogen
    y=h.coordinates(x)
    active=torch.zeros(len(x),dtype=torch.bool)
    active[g.pairs[:,dist(x,g.pairs)<2.1]]=True
    i,j=h.heavy
    close=length(y[i]-x[j])<1.85
    active[h.parent[i[close]]]=True
    active[j[close]]=True
    active[h.parent[h.hh[:,dist(y,h.hh)<1.85]]]=True
    return ~active[:g.r]

class Geometry(RidingGeometry):
    protein_cap=.35
    shell_range=3.38

    def __init__(self,coords,seq,token,names,elements,bond_table,ideal,ligand=None,
                 *,sidechain=False,res_names=None,**kwargs):
        super().__init__(coords,seq,token,names,elements,bond_table,ideal,ligand,**kwargs)
        if sidechain and self.n_protein and (res_names is None or len(res_names)!=len(coords)):
            raise ValueError("Protein residue names are required for side-chain mode")
        s=SimpleNamespace(token=token,atom_name=names,element=elements,res_name=res_names)
        self.clean=clean_atoms(self)
        self.contact,self.limit=shell(self,s)
        self.protein=None
        self.movable=[]
        start=self.r+self.m
        self.backbone=[i for i in range(start,start+self.n_protein)
                       if s.atom_name[i] in ('N','CA','C','O','OXT','CB')]
        self.sidechain=sidechain
        if sidechain and self.n_protein:
            from .protein import SideChains
            self.protein=SideChains(self,s)
            self.movable=self.protein.selected
        self.frozen=torch.arange(len(self.ref))>=start
        self.frozen[self.movable]=False

    def xyz(self,u):
        n=self.r+self.n_copies
        x=super().xyz(u[:n])
        if self.movable:
            x=self.protein.apply(x,u[n:])
        return x

    def energy(self,u,hard):
        # Single evaluation of each physical term. Do not double-count riding H.
        x=self.xyz(u)
        z=Heavy.energy(self,u,hard)
        z=z+HYDROGEN*self.hydrogen.energy(x)
        z=z+SHELL*(self.limit-dist(x,self.contact)).relu().square().sum()
        z=z+ANCHOR*(x[:self.r][self.clean]-self.ref[:self.r][self.clean]).square().sum()
        if self.movable:
            z=z+self.protein.energy(x,hard)
        return z

    def protein_check(self,x,report):
        def maximum(a):return float(a.max()) if a.numel() else 0.
        delta=length(x-self.ref)
        end=self.r+self.m
        info=dict(enabled=self.sidechain,movable_atoms=len(self.movable),
                  backbone_cb_max=maximum(delta[self.backbone]),
                  nonselected_max=maximum(delta[self.frozen]),
                  sidechain_max=maximum(delta[self.movable]),
                  protein_max=maximum(delta[end:end+self.n_protein]),
                  new_clashes=0,bond_bad=0,stereo_bad=0,plane_bad=0)
        if self.movable:
            info.update(self.protein.check(x))
        info['ok']=info['sidechain_max']<=.35 and not any(info[k] for k in
            ('new_clashes','bond_bad','stereo_bad','plane_bad','backbone_cb_max','nonselected_max'))
        report.update(protein=info,clean_rna_atoms=int(self.clean.sum()))
        report['safe']=report['safe'] and info['ok']

    def _solve(self):
        nvar=self.r+self.n_copies+len(self.movable)
        u=torch.zeros((nvar,3),dtype=F,requires_grad=True)
        log=[]
        for hardness,n in ((24,48),(256,72),(4096,96)):
            # The discrete update must be between fresh quasi-Newton solves.
            # It changes neither the number of independent variables nor the graph.
            switched=0
            if hardness==256:
                with torch.no_grad():
                    h=self.hydrogen
                    rot=h._rotamers(self.xyz(u),h.two)
                    switched=int((rot!=h.rot).any(1).sum())
                    h.rot=rot
            optimizer=torch.optim.LBFGS([u],lr=1.,max_iter=n,max_eval=n*2,history_size=12,
                                       line_search_fn='strong_wolfe',tolerance_change=1.e-9,tolerance_grad=1.e-7)
            def closure():
                optimizer.zero_grad(set_to_none=True)
                loss=self.energy(u,hardness)
                assert torch.isfinite(loss) and loss.dtype==F
                loss.backward()
                assert torch.isfinite(u.grad).all()
                return loss
            optimizer.step(closure)
            with torch.no_grad():
                log.append(dict(hard=hardness,steps=optimizer.state[u]['n_iter'],
                                evaluations=optimizer.state[u]['func_evals'],loss=float(self.energy(u,hardness)),
                                oh_rescanned=len(self.hydrogen.oh) if hardness==256 else 0,oh_changed=switched))
        return self.xyz(u.detach()),log
