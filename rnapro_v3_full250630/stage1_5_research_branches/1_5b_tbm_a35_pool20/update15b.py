"""Two-rank assembly averaging, audit before clipping, and update-only clock."""
import math
from collections import defaultdict, Counter
from common15b import *
import torch
import torch.distributed as dist

def lr_factor(u,total):
    require(1<=u<=total and total>25, 'update clock')
    return u/25 if u<=25 else .1+.45*(1+math.cos(math.pi*(u-26)/(total-25)))

def vector(params):
    return torch.cat([p.grad.detach().flatten().float() if p.grad is not None else torch.zeros_like(p).flatten()
                      for p in params])

def state_hash(model):
    import ddp_resume_state as resume
    return resume.state_sha256({name:p.detach() for name,p in model.state_dict().items()})

def attribution(grad, slots):
    # Each row is already g_i/N, restored from the rank-local 2/N accumulation.
    g=grad.detach().double().cpu()
    require(len(g)==len(slots) and torch.isfinite(g).all(),'invalid raw gradients')
    total=g.sum(dim=0)
    norm=float(total.norm())
    parts=[]
    groups=defaultdict(list)
    masses=g.norm(dim=1)
    sums=float(masses.sum())
    for i,s in enumerate(slots):
        groups[s['root']].append(i)
        parts.append(dict(slot=s['slot_idx'],root=s['root'],pdb=s['pdb_id'],norm=float(masses[i]),
                          norm_share=float(masses[i])/sums if sums else None,inner=float(g[i]@total)))
    roots={}
    for root,ix in groups.items():
        v=g[ix].sum(0)
        mass=float(masses[ix].sum())
        roots[root]=dict(assemblies=len(ix),norm=float(v.norm()),sum_norm=mass,share=mass/sums if sums else None,
                         inner=float(v@total),cancel=1-float(v.norm())/mass if mass else None)
    return dict(per_assembly=parts,by_root=roots,preclip=norm,cancel=1-norm/sums if sums else None)

class Updater:
    def __init__(self,bridge,total,sync):
        self.bridge=bridge
        self.params=list(bridge.parameters())
        require(sum(p.numel() for p in self.params)==15301 and all(p.requires_grad and p.dtype==torch.float32 for p in self.params),'bridge scope')
        self.device=self.params[0].device
        self.sync=sync
        self.optimizer=torch.optim.AdamW(self.params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
        self.ema={k:v.detach().clone() for k,v in bridge.named_parameters()}
        self.u=0
        self.total=total

    def digest(self):
        import ddp_resume_state as resume
        return resume.state_sha256(dict(live=self.bridge.state_dict(),optimizer=self.optimizer.state_dict(),ema=self.ema,step=self.u))

    def start(self,slots,step):
        self.optimizer.zero_grad(set_to_none=True)
        self.slots=slots
        self.n=sum(x['active'] for x in slots)
        self.rank=dist.get_rank()
        self.step=step
        require(len(slots)==8 and dist.get_world_size()==2 and self.n==step['n'] and
                step['update']==self.u+int(self.n>0) and
                all(x['rank_owner']==i%2 and x['step']==step['step'] for i,x in enumerate(slots)), 'clock mismatch')
        self.before=self.digest() if not self.n else None
        self.prev=torch.zeros(15301,device=self.device)
        self.local=self.prev.new_zeros((4,len(self.prev)))
        self.seen=set()
        return 2./self.n if self.n else 0.

    def record(self,s):
        i=s['slot_idx']%8
        require(s==self.slots[i] and s['active'] and s['rank_owner']==self.rank and i not in self.seen,'bad assembly')
        require(all(p.grad is not None for p in self.params),'disconnected bridge')
        now=vector(self.params)
        self.local[i//2].copy_((now-self.prev)*.5)
        self.prev=now
        self.seen.add(i)

    def finish(self):
        expected={i for i,s in enumerate(self.slots) if s['active'] and s['rank_owner']==self.rank}
        require(self.seen==expected and len(expected)==self.step['ranks'][self.rank], 'active roster')
        if not self.n:
            require(all(p.grad is None for p in self.params) and self.before==self.digest(),'empty step drift')
            return dict(update=self.u,skipped=True,digest=self.before,lr=None)
        gathered=[torch.empty_like(self.local) for _ in range(2)]
        dist.all_gather(gathered,self.local)
        matrix=torch.stack(gathered,dim=1).reshape(8,-1)
        indices=[i for i,s in enumerate(self.slots) if s['active']]
        report=attribution(matrix[indices],[self.slots[i] for i in indices])
        # Production sync is SUM then /2, including a rank with no active slots.
        stats=self.sync([('tbm',self.params,1.)],world_size=2,device=self.device)
        require(stats['n_tbm_part']==len(self.params),'missing synchronized parameter')
        g=matrix.sum(0)
        ref=g*(1./(g.norm()+1e-6)).clamp(max=1.)
        got=vector(self.params)
        err=float((got-ref).abs().max())
        torch.testing.assert_close(got,ref,atol=3e-6,rtol=2e-5)
        self.u+=1
        lr=1e-4*lr_factor(self.u,self.total)
        self.optimizer.param_groups[0]['lr']=lr
        self.optimizer.step()
        with torch.no_grad():
            for name,v in self.bridge.named_parameters():
                self.ema[name].mul_(.99).add_(v,alpha=.01)
                require(torch.isfinite(v).all() and torch.isfinite(self.ema[name]).all(),'nonfinite state')
                require(int(self.optimizer.state[v]['step'])==self.u,'optimizer drift')
        return dict(report,update=self.u,skipped=False,lr=lr,clipped=stats['tbm_clipped'],reconstruction_error=err)

def aggregate(log):
    sums=defaultdict(Counter)
    steps=Counter()
    for rec in log:
        if rec['skipped']:
            continue
        steps['updates']+=1
        steps['clipped']+=int(rec['clipped'])
        for k,row in rec['by_root'].items():
            sums[k].update({j:row[j] for j in ('sum_norm','inner','assemblies','norm')})
    mass=sum(row['sum_norm'] for row in sums.values())
    for row in sums.values():
        row['share']=row['sum_norm']/mass if mass else None
    return dict(roots=dict(sums),max_root=max(sums,key=lambda k:sums[k]['sum_norm']) if sums else None,
                clip_rate=steps['clipped']/steps['updates'] if steps['updates'] else None,
                updates=steps['updates'],skips=len(log)-steps['updates'])
