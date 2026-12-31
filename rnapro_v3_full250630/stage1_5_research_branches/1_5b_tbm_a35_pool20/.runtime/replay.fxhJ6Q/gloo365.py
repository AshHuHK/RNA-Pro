"""Unit test only: H2 schedule, actual production gradient sync, synthetic linear CPU losses."""
from tools365 import *
from typing import Any,Dict,Tuple,List
import torch,torch.distributed as dist,torch.multiprocessing as mp,tempfile
code=frag(147,238);exec(code)
unit=rd('weight365.json');assert dg('units365.jsonl')==unit['units']
jobs=defaultdict(list)
for x in rows('units365.jsonl'):jobs[x['step']].append(x)
def runner(rank,d):
 torch.set_num_threads(1)
 dist.init_process_group('gloo',rank=rank,world_size=2,init_method='file://'+str(Path(d)/'sync'))
 try:
  p=torch.nn.Parameter(torch.zeros(15301));ema=p.detach().clone()
  optimizer=torch.optim.AdamW([p],lr=1e-4,weight_decay=1e-4)
  def lr(u):return u/25 if u<=25 else .1+.45*(1+math.cos(math.pi*(u-26)/(len(jobs)-25)))
  scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda i:lr(i+1))
  def stamp():
   state=optimizer.state[p]
   return key([ck(x.detach().numpy().tobytes())for x in [p,ema,*state.values()]]+[scheduler.last_epoch,optimizer.param_groups[0]['lr']])
  u=0;skips=0;singles=0;peak=0.;unit_grads=Counter();prj=Counter();cancel=0;clipped=0
  # Unit direction, amplified by 5 for a selected root purely as an attribution stress test.
  basis=torch.zeros_like(p);basis[:16]=.25
  def vector(z):
   return (5 if z['root']=='4e8k'else 1)*(-1 if z['i']%3==1 else 1)*basis
  for j in range(1,501):
   optimizer.zero_grad(set_to_none=True)
   batch=jobs.get(j,[]);local=[z for z in batch if z['owner']==rank]
   nc=torch.tensor(len(local));dist.all_reduce(nc);n=int(nc)
   assert n==len(batch)
   if n==0:
    before=stamp()
    stats=sync_grads_and_indclip_multi([('bridge',[p],1.)],world_size=2,device=torch.device('cpu'))
    assert p.grad is None and stats['n_bridge_part']==0 and stamp()==before
    skips+=1;continue
   singles+=int(len(set(z['owner']for z in batch))==1)
   u+=1;assert u==scheduler.last_epoch+1 and all(z['update']==u for z in batch)
   assert abs(optimizer.param_groups[0]['lr']-1.e-4*batch[0]['lr_coeff'])<1e-12
   raw=torch.zeros_like(p)
   for z in local:
    x=vector(z);assert abs(z['ddp_mean_pre']-2/n)<1e-12
    (p.dot(x)*z['ddp_mean_pre']).backward()
    raw+=x/n
   dist.all_reduce(raw)
   ref=sum(vector(z)for z in batch)/n
   assert torch.allclose(raw,ref,rtol=1e-6,atol=1e-7)
   stats=sync_grads_and_indclip_multi([('bridge',[p],1.)],world_size=2,device=torch.device('cpu'))
   norm=float(torch.linalg.vector_norm(ref))
   for z in batch:
    g=vector(z)/n
    unit_grads[z['root']]+=float(torch.linalg.vector_norm(g))
    prj[z['root']]+=float(g.dot(ref))
   if norm==0:cancel+=1
   clipped+=int(stats['bridge_clipped'])
   err=float((p.grad-ref*min(1.,1./(norm+1.e-6))).abs().max());peak=max(peak,err);assert err<1e-6
   optimizer.step();scheduler.step()
   with torch.no_grad():ema.mul_(.99).add_(p,alpha=.01)
  assert (u,skips,singles)==(486,14,122) and int(optimizer.state[p]['step'])==scheduler.last_epoch==u
  pair=[None,None];dist.all_gather_object(pair,stamp());assert pair[0]==pair[1]
  s=unit_grads['4e8k']/sum(unit_grads.values());assert abs(s-unit['diagnostic4e8k']['5'])<1e-6
  if rank==0:emit('gloo365.json',dict(sync_sha=ck(code.encode()),slots=dg('units365.jsonl'),updated=u,skipped=skips,single_rank=singles,clipped=clipped,exact_cancellations=cancel,worst_error=peak,tworank_shared_state=pair[0],simulated_5x_4e8k_norm=s,simulated_projection=prj['4e8k']/sum(prj.values()),scope='Synthetic stress only. 15301 CPU scalars. Not actual bridge gradients or H800.'))
 finally:dist.destroy_process_group()
if __name__=='__main__':
 with tempfile.TemporaryDirectory(dir=D)as d:mp.start_processes(runner,args=(d,),nprocs=2,join=True,start_method='fork')

