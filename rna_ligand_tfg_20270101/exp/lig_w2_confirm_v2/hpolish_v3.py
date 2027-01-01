"""Blind, CPU FP32 constrained relaxation. No ID, reference, trajectory or ranking arguments."""
import os
import numpy as np
import torch
from rdkit import Chem

assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0' and os.environ['LAYERNORM_TYPE']=='torch'
assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cuda.enable_cudnn_sdp(False)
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

class Geometry:
    def __init__(self,coords,seq,token,names,elements,bond_table,ideal,ligand):
        assert coords.dtype==np.float32 and coords.shape==(len(token),3) and np.isfinite(coords).all()
        self.ref=x=torch.from_numpy(coords.copy())
        r=self.r=int((token<len(seq)).sum())
        m=self.m=len(x)-r
        assert m==ligand.GetNumAtoms() and len(seq)>=2
        assert np.all(token[:r]<len(seq)) and np.all(token[r:]>=len(seq))
        # Ligand is in frozen heavy CCD order. It has only three translation DOFs.
        assert all(elements[r+i].upper()==a.GetSymbol().upper() for i,a in enumerate(ligand.GetAtoms()))
        ids={(int(k),str(a)):j for j,(k,a) in enumerate(zip(token[:r],names[:r]))}
        assert len(ids)==r
        bonds=[];links=[];quad=[];sign=[]
        for i,base in enumerate(seq):
            for a,b in bond_table[base]:
                if 'OP3' in (a,b) and (i,'OP3') not in ids:continue
                bonds.append((ids[i,a],ids[i,b]))
            for a,ns in SUGAR.items():
                quad.append([ids[i,a]]+[ids[i,'N1' if n=='N9' and base in 'CU' else n] for n in ns])
                sign.append(ideal[base][a])
            if i+1<len(seq):links.append((ids[i,"O3'"],ids[i+1,'P']))
        self.bonds=edges(bonds)
        self.links=edges(links)
        self.quads=torch.tensor(quad)
        self.v0=volume(x,self.quads)
        self.sign=torch.tensor(sign,dtype=F).sign()
        self.b0=dist(x,self.bonds).clamp(1.04,1.96)
        self.l0=dist(x,self.links).clamp(1.55,1.67)
        # Independent float32 distances. Include every pair able to enter the
        # active range under the two displacement caps. All link pairs excluded.
        rr=torch.cdist(x[:r],x[:r],compute_mode='donot_use_mm_for_euclid_dist')
        t=torch.as_tensor(token[:r])
        same=t[:,None]==t[None,:]
        nonbond=torch.triu(~same,diagonal=1)
        nonbond[self.links[0],self.links[1]]=False
        nonbond[self.links[1],self.links[0]]=False
        self.rr=(nonbond & (rr<2.17+2*CAP)).nonzero().T.contiguous()
        self.inner=torch.triu(same & (rr<4.25),diagonal=1).nonzero().T.contiguous()
        self.inner0=dist(x,self.inner)
        pt=Chem.GetPeriodicTable()
        radius=torch.tensor([pt.GetRvdw(str(e).capitalize()) for e in elements],dtype=F)
        carbon=torch.tensor([str(e).upper()=='C' for e in elements])
        limit=.75*(radius[:r,None]+radius[None,r:])
        floor=torch.where(carbon[:r,None]|carbon[None,r:],2.55,2.45)
        rl=torch.cdist(x[:r],x[r:],compute_mode='donot_use_mm_for_euclid_dist')
        a,b=torch.where(rl<torch.maximum(limit,floor)+CAP+LCAP+.20)
        self.rl=torch.stack((a,b+r))
        self.pb=limit[a,b]
        self.rl_goal=torch.maximum(self.pb,floor[a,b])+.075
        self.ll=torch.triu(torch.tensor(Chem.GetDistanceMatrix(ligand)>2),diagonal=1).nonzero().T.contiguous()+r
        self.pairs=torch.cat([self.rr,self.rl,self.ll],dim=1)
        self.goal=torch.cat([torch.full((self.rr.shape[1],),2.135),self.rl_goal,torch.full((self.ll.shape[1],),2.135)])
        self.lig_all=torch.triu_indices(m,m,offset=1)+r

    def xyz(self,u):
        dx=clamp_norm(u[:self.r],CAP)
        shift=clamp_norm(u[-1:]/self.m**.5,LCAP)
        return self.ref+torch.cat((dx,shift.expand(self.m,-1)))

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
        z=z+hard*((self.goal-dist(x,self.pairs)).relu().square().sum()
                +(b-1.96).relu().square().sum()+(1.04-b).relu().square().sum()
                +(l-1.68).relu().square().sum()+(1.54-l).relu().square().sum()
                +(.35-v*self.sign).relu().square().sum())
        return z

    def optimize(self):
        u=torch.zeros((self.r+1,3),dtype=F,requires_grad=True)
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

    def check(self,x,chemical):
        assert x.dtype==F and torch.isfinite(x).all()
        b=dist(x,self.bonds);l=dist(x,self.links);v=volume(x,self.quads)
        def low(a):return float(a.min()) if a.numel() else None
        d=dist(x,self.pairs)
        delta=length(x-self.ref)
        tests=chemical(x.numpy())
        report=dict(chem=tests,nb20=int((d<2).sum()),nb15=int((d<1.5).sum()),
                    rr_min=low(dist(x,self.rr)),ll_min=low(dist(x,self.ll)),rl_min=low(dist(x,self.rl)),
                    rl_pb_margin=low(dist(x,self.rl)-self.pb),
                    link_min=float(l.min()),link_max=float(l.max()),narrow=int(((l<1.52)|(l>1.70)).sum()),
                    link_bad=int(((l<1.3)|(l>2.)).sum()),bond_bad=int(((b<1)|(b>2)).sum()),
                    flipped=int((v*self.sign<=0).sum()),volume_min_signed=float((v*self.sign).min()),
                    volume_delta_max=float((v-self.v0).abs().max()),
                    lig_internal_delta_max=float((dist(x,self.lig_all)-dist(self.ref,self.lig_all)).abs().max()),
                    max_move=float(delta.max()),lig_move=float(delta[self.r:].max()),
                    rms_move=float(delta.square().mean().sqrt()))
        report['safe']=bool(tests['pb_pass'] and tests['stereo_ok'] and
                         not any(report[k] for k in ('nb20','link_bad','bond_bad','flipped')))
        return report

def polish(g,chemical):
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
            pb_margin=fixed['rl_pb_margin'] is not None and fixed['rl_pb_margin']<=0,
            displacement=fixed['max_move']>CAP+1.e-5 or fixed['lig_move']>LCAP+1.e-5,
            ligand_shape=fixed['lig_internal_delta_max']>2.e-5,
            sugar_orientation=bool((g.v0*volume(y,g.quads)<=0).any())).items() if fail]
    info=dict(skipped=original['safe'],rollback=bool(why),why=why,stages=history,raw=original,fixed_budget=fixed)
    return y.numpy(),(g.ref if why else y).numpy(),info
