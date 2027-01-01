"""Blind HpolishV3.1 CPU FP32 constrained relaxation. No ID, reference, trajectory or ranking arguments."""
import numpy as np
import torch
from rdkit import Chem

if not __debug__:
    raise RuntimeError('Run without -O to preserve geometry checks')
F=torch.float32
assert torch.get_default_dtype()==F
CAP=1.48
LCAP=.22
SUGAR={"C1'":("O4'","C2'",'N9'),"C2'":("C1'","C3'","O2'"),
       "C3'":("C2'","C4'","O3'"),"C4'":("C3'","C5'","O4'")}

def length(v):
    return torch.linalg.vector_norm(v,dim=-1)

def dist(x,ij):
    i,j=ij
    return length(x[i]-x[j])

def volume(x,quads):
    a,b,c,d=x[quads].unbind(1)
    return ((b-a)*torch.linalg.cross(c-a,d-a)).sum(-1)

def clamp_norm(v,cap):
    return v*(cap/length(v).clamp_min(cap))[...,None]

def edges(pairs):
    return torch.tensor(pairs,dtype=torch.long).reshape(-1,2).T.contiguous()

# Unit-strength squared hinge (V3 hard coefficients are 24, 256 and 4096).
# Cap the slope inside the severe-clash region already covered by the hard term.
SOFT_START=2.0
SOFT_END=2.55

def soft_energy(d):
    gap=(SOFT_END-d).relu()
    excess=(SOFT_START-d).relu()
    return (gap.square()-excess.square()).sum()

class Geometry:
    """Atom blocks: [RNA][each heavy RDKit ligand copy][protein][ions].

    RNA residue tokens are numbered globally from zero. seq concatenates the
    RNA chains; chain_lengths supplies each positive length. Non-RNA tokens
    follow the RNA range. Protein and ion atoms are fixed in the input frame.
    """
    def __init__(self,coords,seq,token,names,elements,bond_table,ideal,ligand=None,
                 *,chain_lengths=None,n_protein=0,n_ions=0):
        token=np.asarray(token)
        assert coords.dtype==np.float32 and coords.shape==(len(token),3) and np.isfinite(coords).all()
        assert len(names)==len(elements)==len(token) and token.ndim==1 and token.dtype.kind in 'iu'
        assert len(seq)>0 and set(seq)<=set('ACGU')
        assert all(str(e).upper() not in ('H','D','T') for e in elements)
        chains=(len(seq),) if chain_lengths is None else tuple(chain_lengths)
        assert all(isinstance(n,(int,np.integer)) and n>0 for n in chains) and sum(chains)==len(seq)
        assert all(isinstance(n,(int,np.integer)) and n>=0 for n in (n_protein,n_ions))
        # Accept the zero-heavy-atom placeholder sometimes used by RNA-only adapters.
        if ligand is None:
            copies=[]
        elif isinstance(ligand,(list,tuple)):
            copies=list(ligand)
        else:
            copies=[ligand] if ligand.GetNumAtoms() else []
        sizes=[mol.GetNumAtoms() for mol in copies]
        assert all(n>0 for n in sizes)
        self.ref=x=torch.from_numpy(coords.copy())
        r=self.r=int((token<len(seq)).sum())
        m=self.m=sum(sizes)
        self.n_lig=m
        self.n_copies=len(copies)
        self.sizes=sizes
        self.n_protein=int(n_protein)
        self.n_ions=int(n_ions)
        end=r+m
        pend=end+self.n_protein
        assert pend+self.n_ions==len(x)
        assert set(token[:r].tolist())==set(range(len(seq))) and np.all(token[r:]>=len(seq))
        ids={(int(k),str(a)):j for j,(k,a) in enumerate(zip(token[:r],names[:r]))}
        assert len(ids)==r
        stops=set(np.cumsum(chains).tolist())
        bonds=[];links=[];quad=[];sign=[]
        for i,base in enumerate(seq):
            for a,b in bond_table[base]:
                if 'OP3' in (a,b) and (i,'OP3') not in ids:continue
                bonds.append((ids[i,a],ids[i,b]))
            for a,ns in SUGAR.items():
                quad.append([ids[i,a]]+[ids[i,'N1' if n=='N9' and base in 'CU' else n] for n in ns])
                sign.append(ideal[base][a])
            if i+1 not in stops:
                links.append((ids[i,"O3'"],ids[i+1,'P']))
        assert len(links)==len(seq)-len(chains)
        self.bonds=edges(bonds)
        self.links=edges(links)
        self.quads=torch.tensor(quad)
        self.v0=volume(x,self.quads)
        self.sign=torch.tensor(sign,dtype=F).sign()
        assert bool((self.sign.abs()==1).all())
        self.b0=dist(x,self.bonds).clamp(1.04,1.96)
        self.l0=dist(x,self.links).clamp(1.55,1.67)
        # Candidate sets cover all distances reachable under the two move caps.
        def pair_dist(a,b):
            return torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist')
        rr=pair_dist(x[:r],x[:r])
        t=torch.as_tensor(token[:r].astype(np.int64))
        same=t[:,None]==t[None,:]
        nonbond=torch.triu(~same,diagonal=1)
        nonbond[self.links[0],self.links[1]]=False
        nonbond[self.links[1],self.links[0]]=False
        self.rr=(nonbond & (rr<getattr(self,"shell_range",SOFT_END)+2*CAP+.02)).nonzero().T.contiguous()
        self.inner=torch.triu(same & (rr<4.25),diagonal=1).nonzero().T.contiguous()
        self.inner0=dist(x,self.inner)
        # Empty ligand blocks never construct a distance matrix from a missing Mol.
        intra=[]
        all_lig=[]
        inter=[]
        a=r
        for mol,n in zip(copies,sizes):
            assert all(str(elements[a+i]).upper()==v.GetSymbol().upper() for i,v in enumerate(mol.GetAtoms()))
            intra.append(torch.triu(torch.tensor(Chem.GetDistanceMatrix(mol)>2),diagonal=1).nonzero().T.contiguous()+a)
            all_lig.append(torch.triu_indices(n,n,offset=1)+a)
            if a>r:
                inter.append(torch.cartesian_prod(torch.arange(r,a),torch.arange(a,a+n)).T.contiguous())
            a+=n
        self.lig_all=torch.cat(all_lig,1) if all_lig else edges([])
        self.ll=torch.cat(intra+inter,1) if copies else edges([])
        if copies:
            pt=Chem.GetPeriodicTable()
            radius=torch.tensor([pt.GetRvdw(str(e).capitalize()) for e in elements[:pend]],dtype=F)
            carbon=torch.tensor([str(e).upper()=='C' for e in elements[:pend]])
        def ligand_pairs(i,j,cap):
            if m==0 or i==j:return edges([]),torch.empty(0,dtype=F),torch.empty(0,dtype=F)
            limit=.75*(radius[i:j,None]+radius[None,r:end])
            floor=torch.where(carbon[i:j,None]|carbon[None,r:end],2.55,2.45)
            d=pair_dist(x[i:j],x[r:end])
            a,b=torch.where(d<torch.maximum(limit,floor)+cap+LCAP+.20)
            pb=limit[a,b]
            return torch.stack((a+i,b+r)),pb,torch.maximum(pb,floor[a,b])+.075
        self.rl,self.pb,self.rl_goal=ligand_pairs(0,r,CAP)
        self.pl,self.pl_pb,pl_goal=ligand_pairs(end,pend,getattr(self,'protein_cap',0.))
        def across(i,j,k,l,cap):
            if i==j or k==l:return edges([])
            a,b=torch.where(pair_dist(x[i:j],x[k:l])<2.17+cap)
            return torch.stack((a+i,b+k))
        self.rp=across(0,r,end,pend,CAP+getattr(self,'protein_cap',0.))
        self.ri=across(0,r,pend,len(x),CAP)
        self.li=across(r,end,pend,len(x),LCAP)
        self.pi=across(end,pend,pend,len(x),getattr(self,'protein_cap',0.))
        self.ii=torch.triu_indices(self.n_ions,self.n_ions,offset=1)+pend
        self.extra=torch.cat([self.rp,self.ri,self.li,self.pi,self.ii],dim=1)
        self.pairs=torch.cat([self.rr,self.rl,self.ll,self.pl,self.extra],dim=1)
        self.soft_count=self.rr.shape[1]+self.rl.shape[1]
        def hard(ij):return torch.full((ij.shape[1],),2.135,dtype=F)
        self.goal=torch.cat([hard(self.rr),self.rl_goal,hard(self.ll),pl_goal,hard(self.extra)])

    def xyz(self,u):
        assert u.dtype==F and u.shape==(self.r+self.n_copies,3)
        moved=[clamp_norm(u[:self.r],CAP)]
        for i,n in enumerate(self.sizes):
            shift=clamp_norm(u[self.r+i:self.r+i+1]/n**.5,LCAP)
            moved.append(shift.expand(n,-1))
        end=self.r+self.m
        return torch.cat([self.ref[:end]+torch.cat(moved),self.ref[end:]],dim=0)

    def energy(self,u,hard):
        x=self.xyz(u)
        b=dist(x,self.bonds);l=dist(x,self.links);v=volume(x,self.quads)
        z=(x-self.ref).square().sum()
        # Preserve short intranucleotide distances, covalent distances and
        # signed tetrahedral volumes. More distant within-ligand nonbonds are
        # constrained by the rigid parameterization as well as the barrier.
        z=z+1.5*(dist(x,self.inner)-self.inner0).square().sum()
        z=z+40*(b-self.b0).square().sum()+14*(l-self.l0).square().sum()
        z=z+3*(v-self.v0).square().sum()
        d=dist(x,self.pairs)
        z=z+soft_energy(d[:self.soft_count])
        z=z+hard*((self.goal-d).relu().square().sum()
                +(b-1.96).relu().square().sum()+(1.04-b).relu().square().sum()
                +(l-1.68).relu().square().sum()+(1.54-l).relu().square().sum()
                +(.35-v*self.sign).relu().square().sum())
        return z

    def optimize(self):
        # Make a device-local copy only for the continuous solver. Topology,
        # typed chemistry, and acceptance checks remain on the CPU.
        if getattr(self,'solver_device','cpu')=='cuda':
            import copy
            def move(obj):
                out=copy.copy(obj)
                for k,v in vars(obj).items():
                    if torch.is_tensor(v):setattr(out,k,v.to('cuda'))
                return out
            solver=move(self)
            if hasattr(self,'hydrogen'):solver.hydrogen=move(self.hydrogen)
            xyz,log=solver._solve()
            return xyz.cpu(),log
        return self._solve()

    def _solve(self):
        u=torch.zeros((self.r+self.n_copies,3),dtype=F,device=self.ref.device,requires_grad=True)
        log=[]
        for hardness,n in ((24,48),(256,72),(4096,96)):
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
                                evaluations=optimizer.state[u]['func_evals'],loss=float(self.energy(u,hardness))))
        return self.xyz(u.detach()),log

    def check(self,x,chemical=None):
        assert x.dtype==F and torch.isfinite(x).all()
        b=dist(x,self.bonds);l=dist(x,self.links);v=volume(x,self.quads)
        def low(a):return float(a.min()) if a.numel() else None
        def high(a):return float(a.max()) if a.numel() else 0.
        d=dist(x,self.pairs)
        delta=length(x-self.ref)
        end=self.r+self.m
        frozen=getattr(self,'frozen',slice(end,None))
        assert torch.equal(x[frozen].contiguous().view(torch.uint8),self.ref[frozen].contiguous().view(torch.uint8))
        if self.m:
            if not callable(chemical):raise ValueError('A ligand requires the predictor-only chemistry check')
            tests=chemical(x.numpy().copy())
            flags=[tests['pb_pass'],tests['stereo_ok'],tests.get('pb_complete',True)]
            if tests.get('pb_status') in ('unavailable','disabled') and tests['pb_pass'] is None:
                flags=[tests['stereo_ok']]
            chem_ok=all(isinstance(v,(bool,np.bool_)) and bool(v) for v in flags)
        else:
            tests=dict(pb_pass=None,stereo_ok=None,applicable=False)
            chem_ok=True
        report=dict(chem=tests,nb20=int((d<2).sum()),nb15=int((d<1.5).sum()),
                    rr_min=low(dist(x,self.rr)),ll_min=low(dist(x,self.ll)),rl_min=low(dist(x,self.rl)),
                    rl_pb_margin=low(dist(x,self.rl)-self.pb),
                    pl_pb_margin=low(dist(x,self.pl)-self.pl_pb),
                    extra_min=low(dist(x,self.extra)),
                    link_min=low(l),link_max=high(l) if l.numel() else None,narrow=int(((l<1.52)|(l>1.70)).sum()),
                    link_bad=int(((l<1.3)|(l>2.)).sum()),bond_bad=int(((b<1)|(b>2)).sum()),
                    flipped=int((v*self.sign<=0).sum()),volume_min_signed=float((v*self.sign).min()),
                    volume_delta_max=float((v-self.v0).abs().max()),
                    lig_internal_delta_max=high((dist(x,self.lig_all)-dist(self.ref,self.lig_all)).abs()),
                    max_move=float(delta.max()),lig_move=high(delta[self.r:end]),
                    frozen_move=high(delta[frozen]),rms_move=float(delta.square().mean().sqrt()))
        for k in ('rr','rl','ll','rp','pl','ri','li','pi','ii'):
            dd=dist(x,getattr(self,k))
            report[k+'20']=int((dd<2.).sum())
            report[k+'15']=int((dd<1.5).sum())
        report['safe']=bool(chem_ok and not any(report[k] for k in ('nb20','link_bad','bond_bad','flipped')))
        if hasattr(self,'protein_check'):
            self.protein_check(x,report)
        return report

def polish(g,chemical=None):
    original=g.check(g.ref,chemical)
    if original['safe']:
        y=g.ref;history=[];fixed=original;why=[]
    else:
        y,history=g.optimize()
        fixed=g.check(y,chemical)
        why=[key for key,fail in dict(
            incomplete_safety=not fixed['safe'],narrow=fixed['narrow']>0,
            rr_margin=fixed['rr_min'] is not None and fixed['rr_min']<=2.05,
            ll_margin=fixed['ll_min'] is not None and fixed['ll_min']<=2.05,
            extra_margin=fixed['extra_min'] is not None and fixed['extra_min']<=2.05,
            pb_margin=fixed['rl_pb_margin'] is not None and fixed['rl_pb_margin']<=0,
            protein_pb_margin=fixed['pl_pb_margin'] is not None and fixed['pl_pb_margin']<=0,
            displacement=fixed['max_move']>CAP+1.e-5 or fixed['lig_move']>LCAP+1.e-5,
            ligand_shape=fixed['lig_internal_delta_max']>2.e-5,
            sugar_orientation=bool((g.v0*volume(y,g.quads)<=0).any())).items() if fail]
    if 'protein' in fixed and not fixed['protein']['ok']:
        why.extend('protein_'+key for key in ('new_clashes','bond_bad','stereo_bad','plane_bad')
                   if fixed['protein'][key])
        if fixed['protein']['sidechain_max']>.35:why.append('protein_displacement')
    info=dict(skipped=original['safe'],rollback=bool(why),why=why,stages=history,raw=original,fixed_budget=fixed)
    return y.numpy(),(g.ref if why else y).numpy(),info
