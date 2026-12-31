"""Dynamic set-only cotangents. Indices in matching diagnostics are local to sorted S."""
from itertools import permutations
import torch
from set_match import Solver
import guides_v2 as v
import kernels

ARMS={'C':'SetCoordOnly','T':'SetAssemblyV1'}

def canonical(seq,S):
    s=list(S)
    if (len(s) not in (8,12) or any(type(i) is not int or not 0<=i<len(seq)
            or seq[i]!='G' for i in s) or len(set(s))!=len(s)):
        raise ValueError('Expected 8 or 12 distinct zero-based G indices')
    return sorted(s)

def overlap(groups,rings):
    if not groups:return None,None
    q=[set(row) for row in rings]
    return (sum(set(g) in q for g in groups),
            max(sum(len(set(g)&s) for g,s in zip(groups,p)) for p in permutations(q)))

class SetGuide(v.GuideV2):
    def __init__(self,a,seq,S,arm):
        self.S=canonical(seq,S)
        self.dev=a.token.device
        self.arm=arm
        self.meta=dict(arm=ARMS[arm])
        self.n_rna=a.n_rna
        self.n_atoms=a.n_rna+a.n_ions
        assert a.n_ions==2 and len(a.names)==a.n_rna
        lookup={(i,str(n)):j for j,(i,n) in enumerate(zip(a.token.tolist(),a.names))}
        assert len(lookup)==a.n_rna
        self.idx=self.ids([[lookup[i,name] for i in self.S] for name in ('O6','N1','N2','N7')])
        self.solver=Solver(len(self.S),self.dev)
        self.weights={'set_coord':1.}
        if arm=='T':self.weights['set_hog']=1.
        self.logs,self.trace,self.current=[],[],{}
        terms=[v.core.ModalityTerm(key,self._channel(key),weight=1.,t_min=v.T_MIN,t_max=v.T_MAX)
               for key in self.weights]
        self.guide=v.PrefixGuide(a,terms,t_min=v.T_MIN,t_max=v.T_MAX,budget=1.,phys_budget=1.)

    def measure(self,x):
        # Both matchers are measured even when the hog term is disabled.
        # No match, gradient or group label is reused from a previous evaluation.
        o,n1,n2,n7=x[0,self.idx].unbind()
        ions=x[0,self.n_rna:]
        d=(ions[:,None]-o[None]).norm(dim=-1)
        kk=(ions[0]-ions[1]).norm()
        ec,c=self.solver.coord(d,kk)
        h1=(n1[:,None]-o[None]).norm(dim=-1)
        h2=(n2[:,None]-n7[None]).norm(dim=-1)
        dist=torch.stack((h1,h2),dim=-1)
        eh,h=self.solver.hog(kernels.well(dist,2.5,3.3).mean(-1))
        with torch.no_grad():
            c['all_d']=d.tolist()
            win=(d>=2.5)&(d<=3.2)
            c['all_hits']=int(win.sum())
            c['all_covered']=int(win.any(0).sum())
            assigned=c['indices']
            mask=win.tolist()
            which=range(2) if len(assigned)==2 else [c['ion']]
            c['assigned_covered']=len({j for k,row in zip(which,assigned) for j in row
                                       if mask[k][j]})
            e=self.ids(h['edges'])
            hd=dist[e[:,0],e[:,1]]
            h['contacts']=hd.tolist()
            active=(hd>=2.5)&(hd<=3.3)
            h['in_window']=int(active.sum())
            h['both']=int(active.all(1).sum())
            h['total']=hd.numel()
        exact,total=overlap(c['groups'],h['rings'])
        return ec,eh,dict(coord=c,hog=h,groups_matched=exact,best_intersection=total)

    def energies(self,x,t):
        ec,eh,stats=self.measure(x)
        values={'set_coord':ec}
        if self.arm=='T' and t<25.:values['set_hog']=eh
        stats['hog_active']='set_hog' in values
        stats.update(self.meta)
        for ch in ['coord','hog']:
            match=stats[ch]
            match['changed']=None if not self.logs else match['best_idx']!=self.logs[-1][ch]['best_idx']
        return values,stats

    @torch.no_grad()
    def __call__(self,y,t):
        f=super().__call__(y,t)
        self.trace.append(f.detach().clone())
        return f

    @torch.no_grad()
    def endpoint(self,x):
        return self.measure(x)[2]
