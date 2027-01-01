"""Static-receptor FP32 interface scores. No file, target name, evaluation or label inputs."""
import torch
from rdkit import Chem
from rdkit.Chem import Lipinski
from kinematics import Kinematics
from frames import prepare
F=torch.float32
assert torch.get_default_dtype()==F
ARMS=('TrueForce','J_perm_DA','J_shift_stack','J_ortho_stack','NonSpec_Compress','RepulsionOnly')
RADII={'C':1.70,'N':1.55,'O':1.52,'P':1.80,'S':1.80,'F':1.47,'CL':1.75,'BR':1.85,'I':1.98}
def ids(v):return torch.as_tensor(v,dtype=torch.long)
def length(v):return torch.linalg.vector_norm(v,dim=-1)
def unit(v):return v/length(v).clamp_min(1e-6)[...,None]
def dot(v,w):return (v*w).sum(-1)
def cd(v,w):return torch.cdist(v,w,compute_mode='donot_use_mm_for_euclid_dist')
def sat(t):return -torch.expm1(-t)
def normpeak(t,w):return torch.exp(-.5*(t/w).square())
def softbest(t):
    if t.shape[-1]==1:return t[...,0]
    return (t*(10*t).softmax(-1)).sum(-1)
def plane(points):
    c=points.mean(-2); r=points-c.unsqueeze(-2)
    area=torch.linalg.cross(r,r.roll(-1,-2)).sum(-2)
    normal=area/torch.sqrt(dot(area,area)+1e-8).unsqueeze(-1)
    return c,normal
def rings(m):
    rr=[tuple(r) for r in m.GetRingInfo().AtomRings() if all(m.GetAtomWithIdx(j).GetIsAromatic() for j in r)]
    todo=set(range(len(rr)));groups=[]
    while todo:
        comp={min(todo)};todo-=comp
        while True:
            more={i for i in todo if any(len(set(rr[i])&set(rr[j]))>=2 for j in comp)}
            if not more:break
            todo-=more;comp|=more
        groups.append(sorted(comp))
    return rr,groups
def polar(m):
    acc=[];don=[]
    for i, in Lipinski._HAcceptors(m):
        a=m.GetAtomWithIdx(i)
        if a.GetSymbol() not in ('N','O') or a.GetFormalCharge()>0:continue
        if a.GetSymbol()=='N':
            if a.GetIsAromatic() and (a.GetDegree()==3 or a.GetTotalNumHs()):continue
            if str(a.GetHybridization())=='SP2' and all(b.GetBondTypeAsDouble()==1. for b in a.GetBonds()):continue
        acc.append(i)
    for i, in Lipinski._HDonors(m):
        a=m.GetAtomWithIdx(i)
        if a.GetSymbol() in ('N','O') and a.GetTotalNumHs():don.append(i)
    return sorted(don),sorted(acc)
def cycle(ix,exclude):
    p=list(range(len(ix)))
    active=[i for i,q in enumerate(ix) if q not in exclude]
    for i,j in zip(active,active[1:]+active[:1]):p[i]=j
    return ids(p)
def adjacent(m):
    v=[sorted(a.GetIdx() for a in b.GetNeighbors()) for b in m.GetAtoms()]
    assert max(map(len,v))<=4
    return v,ids([ns+[-1]*(4-len(ns)) for ns in v])
def donor_frames(m,don,adj):
    out=[]
    for i in don:
        a=m.GetAtomWithIdx(i);ns=adj[i];h=a.GetTotalNumHs()
        if len(ns)==1:
            j=ns[0];other=[k for k in adj[j] if k!=i]
            if not other:continue
            if a.GetSymbol()=='O' and h==1:kind='OH'
            elif a.GetSymbol()=='N' and h==2 and str(a.GetHybridization())=='SP2':kind='NH2'
            else:continue
            out.append((i,j,other[0],kind))
        elif len(ns)==2 and h==1 and a.GetSymbol()=='N':
            out.append((i,*ns,'NH' if str(a.GetHybridization())=='SP2' else 'amine'))
    return out
def donor_h(x,frames):
    coords=[];ix=[]
    for i,j,k,kind in frames:
        p=x[:,i];a=x[:,j];b=x[:,k];axis=unit(p-a)
        if kind in ('NH2','OH'):
            side=unit(b-a-dot(b-a,axis)[:,None]*axis)
            if kind=='OH':
                # Single graph-defined staggered direction, away from the next substituent.
                coords.append(p+.84*(axis-8**.5*side)/3)
            else:
                coords.extend([p+.86*(.5*axis+t*.75**.5*side) for t in (1,-1)])
                ix.append(i)
        else:
            other=unit(p-b);mid=unit(axis+other)
            if kind=='NH':d=mid
            else:d=mid*(1/3)**.5+unit(torch.linalg.cross(axis,other))*(2/3)**.5
            coords.append(p+.86*d)
        ix.append(i)
    return torch.stack(coords,1),ix

def acc_neigh(x,ix,adj):
    nbr=adj[ix]
    if x.ndim==2:x=x[None]
    return unit(x[:,nbr.clamp_min(0)]-x[:,ix,None,:])*(nbr>=0)[None,:,:,None]
def acc_rule(d,h,a,neigh,nbrmask):
    cos=dot(unit(d-h),unit(a-h))
    b=dot(neigh,unit(d-a).unsqueeze(-2)).masked_fill(~nbrmask,-1.).amax(-1)
    return torch.sigmoid((-cos-.75)/.08)*torch.sigmoid(-b/.1)
def merge_columns(x,groups):
    # Merge last-axis groups, all non-empty.
    return torch.stack([softbest(x[...,g]) for g in groups],-1)
def grouped(indices):
    g={}
    for i,n in enumerate(indices):g.setdefault(n,[]).append(i)
    return list(g.values())
def groupsum(z,g):
    if not g:return z.sum(-1)
    return sum(sat(z[...,ix].sum(-1)) for ix in g)

class Interface:
    def __init__(self,seq,keys,receptor,mol,anchor):
        assert receptor.dtype==anchor.dtype==F and receptor.device.type==anchor.device.type=='cpu'
        assert receptor.shape==(len(keys),3) and anchor.shape==(mol.GetNumAtoms(),3)
        assert mol.GetNumConformers()==0 and mol.GetNumAtoms()==mol.GetNumHeavyAtoms()
        mol=Chem.Mol(mol)
        Chem.SanitizeMol(mol)
        Chem.GetSymmSSSR(mol)
        self.r=receptor
        self.kin=Kinematics(mol,anchor)
        fr=prepare(seq,keys,receptor)
        self.f=fr
        self.rd=fr['parent'][fr['polar']]
        self.rh=fr['hydrogen'][fr['polar']]
        self.ra=torch.where(fr['acceptor'])[0]
        self.hg=grouped(self.rd.tolist())
        self.adj,self.an=adjacent(mol)
        ld,la=polar(mol)
        self.df=donor_frames(mol,ld,self.adj)
        self.ld=[r[0] for r in self.df];self.la=la
        self.dp=cycle(self.ld,set(la));self.ap=cycle(la,set(ld))
        self.nperm=int((self.dp!=torch.arange(len(self.dp))).sum()+(self.ap!=torch.arange(len(self.ap))).sum())
        labels=(self.la if len(self.rd) else [])+(self.ld if len(self.ra) else [])
        self.hgroups=grouped(labels)
        self.rings,self.systems=rings(mol)
        self.rb=grouped([i for i,_ in fr['rings']])
        if self.rb:
            self.rc,self.rn=[torch.stack(z) for z in zip(*(plane(receptor[ids(r)]) for _,r in fr['rings']))]
        elements=[a.GetSymbol().upper() for a in mol.GetAtoms()]
        vr=torch.tensor([RADII[n[0]] for i,n in keys],dtype=F)
        vl=torch.tensor([RADII[e] for e in elements],dtype=F)
        self.rij=(.85*(vr[None]+vl[:,None])).clamp_min(2.05)
        ok=torch.zeros_like(self.rij,dtype=torch.bool)
        if la:ok[ids(la)[:,None],self.rd[None]]=True
        if ld:ok[ids(ld)[:,None],self.ra[None]]=True
        self.rij=torch.where(ok,self.rij.clamp_max(2.5),self.rij)
        self.hlim=torch.tensor([{'O':2.45,'N':2.50,'C':2.65}.get(e,2.60) for e in elements],dtype=F)
        self.exempt=torch.tensor([i in la for i in range(len(elements))])[:,None]&fr['polar'][None]
        self.natoms=anchor.shape[0]

    def hbond(self,x):
        r=self.r
        v=[];z=[]
        if self.la and len(self.rd):
            i=ids(self.la)
            D=r[self.rd][None,:,None];H=self.rh[None,:,None];A=x[:,None,i,:]
            n=acc_neigh(x,i,self.an)[:,None];mask=(self.an[i]>=0)[None,None]
            ang=acc_rule(D,H,A,n,mask)
            radial=normpeak(length(D-A)-2.95,.30)
            # Permute only angular channels within supported single-role heavy sites.
            for dest,weight in [(v,ang),(z,ang[:,:,self.ap])]:
                y=(radial*weight).transpose(1,2)
                double=[ii for ii in self.hg if len(ii)>1]
                s=y.sum(-1)
                if double:
                    t=y[:,:,ids(double)]
                    s=s+(softbest(t)-t.sum(-1)).sum(-1)
                dest.append(s)
        if self.df and len(self.ra):
            h,ix=donor_h(x,self.df)
            D=x[:,ids(ix),None];H=h[:,:,None];A=r[self.ra][None,None]
            n=acc_neigh(r,self.ra,self.f['neighbors'])[:,None]
            mask=(self.f['neighbors'][self.ra]>=0)[None,None]
            ang=acc_rule(D,H,A,n,mask)
            ii=grouped(ix)
            ang=merge_columns(ang.transpose(1,2),ii).transpose(1,2)
            rad=normpeak(length(x[:,ids(self.ld),None]-A)-2.95,.30)
            v.append((ang*rad).sum(-1));z.append((ang[:,self.dp]*rad).sum(-1))
        if not v:return (x.sum((1,2))*0,)*2
        return tuple(groupsum(torch.cat(t,dim=-1),self.hgroups) for t in (v,z))
    def stack(self,x):
        zero=x.sum((1,2))*0
        if not self.rb or not self.systems:return (zero,)*5
        c,n=[torch.stack(z,1) for z in zip(*(plane(x[:,ids(r)]) for r in self.rings))]
        delta=c[:,:,None]-self.rc
        ah=dot(delta,n[:,:,None]);bh=dot(delta,self.rn)
        h=.5*((ah.square()+1e-8).sqrt()+(bh.square()+1e-8).sqrt())
        rho=.5*(length(delta-ah[...,None]*n[:,:,None])+length(delta-bh[...,None]*self.rn))
        par=dot(n[:,:,None],self.rn).square().clamp(0,1)
        quality=dot(n,n)[:,:,None]*dot(self.rn,self.rn)
        common=normpeak(h-3.5,.35)*quality
        out=[]
        for score in [common*normpeak(rho,1.8)*torch.exp(-4*(1-par)),
                      common*normpeak(rho-2.4,1.8)*torch.exp(-4*(1-par)),
                      common*normpeak(rho,1.8)*torch.exp(-4*par)]:
            fused=[]
            for system in self.systems:
                y=score[:,system,:].transpose(-1,-2)
                bylen=[]
                for num in (1,2):
                    groups=[g for g in self.rb if len(g)==num]
                    if groups:bylen.append(softbest(y[:,ids(groups)].flatten(-2)).sum(-1))
                fused.append(2*sat(sum(bylen)/2))
            out.append(sum(fused))
        peak,where=score.flatten(1).max(-1)
        theta=torch.rad2deg(torch.acos(par.flatten(1).gather(1,where[:,None]).squeeze(-1).sqrt()))
        return *out,peak.detach(),theta.detach()
    def terms(self,x):
        assert x.device.type=='cpu' and x.dtype==F and x.shape[1:]==(self.natoms,3)
        d=cd(x,self.r)
        R=((self.rij-d).relu()/.35).square().sum((1,2))
        hd=cd(x,self.f['hydrogen'])
        V=6*(self.hlim[None,:,None]-hd).relu().square().masked_fill(self.exempt,0.).sum((1,2))
        I=self.kin.internal(x)
        H,J=self.hbond(x)
        P,S,O,peak,theta=self.stack(x)
        B=sat(torch.sigmoid((4.5-d)/.35).sum(-1)/4).mean(-1)
        C=sat(torch.sigmoid((4.0-d)/.35).sum(-1)/4).mean(-1)
        return dict(R=R,V=V,I=I,H=H,J=J,P=P,S=S,O=O,B=B,C=C,
                    peak=peak,theta=theta,hard=(d.amin((1,2))<2)|self.kin.hard(x),
                    contacts=(d<4.5).sum((1,2)),density=(d<6.).sum((1,2)),minimum=d.amin((1,2)))
    def score(self,x):
        t=self.terms(x);common=t['R']+t['V']+t['I'];burial=.25*t['B']
        out=[common-t['H']-t['P']-burial,common-t['J']-t['P']-burial,
             common-t['H']-t['S']-burial,common-t['H']-t['O']-burial,common-4*t['C'],common]
        assert all(y.dtype==F and y.shape==(len(x),) and torch.isfinite(y).all() for y in out)
        return dict(zip(ARMS,out)),t
