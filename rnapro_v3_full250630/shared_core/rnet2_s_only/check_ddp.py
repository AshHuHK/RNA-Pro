"""torchrun with 2 H800s. Run 'save' and 'resume' in distinct process groups."""
from __future__ import annotations
import datetime, hashlib, os, random, json, sys, pickle
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from rnet2_s_only_branch import (RNet2CacheProvider,RNet2SOnlyBranch,pack_cond,slot_dropped,
    synchronize_activity,update_ema,LR,DROP)

U=Path(__file__).resolve().parent
D=U.parent/'rnet2_v4_delta'
H=U.parent.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def raw(t): return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
def digest(x):
    h=hashlib.sha256()
    def visit(y):
        if isinstance(y,torch.Tensor):
            h.update(str((y.shape,y.dtype)).encode())
            h.update(raw(y))
        elif isinstance(y,dict):
            for k in sorted(y):
                visit(k)
                visit(y[k])
        elif isinstance(y,(list,tuple)):
            for e in y: visit(e)
        else: h.update(pickle.dumps(y))
    visit(x)
    return h.hexdigest()
def dump(p,x):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
    t.replace(p)
def match_all(fingerprint):
    results=[None]*2
    dist.all_gather_object(results,fingerprint)
    assert results[0]==results[1],results

class RMSLog:
    """A non-container sink passed intact through DDP scatter, including the grad-enabled recycle."""
    def __init__(self):
        self.records=[]
    def append(self,record):
        self.records.append(record)

def check_alignment():
    provider=RNet2CacheProvider(H/'nodeA/rnet2_cache_w0_46',D)
    rows=[json.loads(l) for l in (H/'phase0_full250630/stage0_shards/rnet2_missing_for_nodeC.jsonl').open()]
    a=next(r['sequence'] for r in rows if 32<len(r['sequence'])<100 and 'N' not in r['sequence'])
    b=next(r['sequence'] for r in rows if len(r['sequence'])>1024 and 'N' not in r['sequence'])
    unknown=next(r['sequence'] for r in rows if set(r['sequence'])=={'N'})
    # Simulate crop in non-contiguous order, with a second copy of the short chain.
    seqs={'a':a,'b':b,'c':'A'*1501,'d':unknown}
    ent=['a','a','a','a','b','b','b','c','d','a','a','a','a','a','a']
    ids=[1,1,1,2,3,3,3,4,5,1,1,1,1,1,1]
    pos=[7,2,2,7,len(b),512,1,1,1,'?',0,len(a)+1,5,'1.0',6]
    rna=[True]*len(ent)
    rna[-1]=False
    args=(seqs,rna,ids,ent,pos)
    x=provider.align(*args)
    assert set(torch.where(x['s_mask'])[0].tolist())=={0,3,4,5,6,12}
    assert x['n_masked_dup']==2 and x['n_masked_unknown_base']==1 and x['n_masked_overlen']==1
    assert x['n_masked_unverified_pos']==4 and not x['s_rnet'][~x['s_mask']].count_nonzero()
    for t in (0,3,4,5,6,12):
        assert np.array_equal(x['s_rnet'][t].numpy(),provider._load_chain(seqs[ent[t]])[pos[t]-1])
    assert not provider.align(*args,dropped=True)['has_rnet2']
    assert not provider.align(*args[:-1],None)['has_rnet2']
    assert not provider.align({},[],[],[],None)['has_rnet2']
    assert provider._load_chain.cache_info().currsize==2
    drops=[slot_dropped(str(i),True) for i in range(2000)]
    assert 400<sum(drops)<600 and not any(slot_dropped(str(i),False) for i in range(2000))
    assert drops==[slot_dropped(str(i),True) for i in range(2000)]
    return x,sum(drops)

def states():
    return dict(model=digest(model.state_dict()),optimizer=digest(opt.state_dict()),ema=digest(ema),scheduler=digest(sched.state_dict()))
def rng():
    return dict(py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(device))
def restore(r):
    random.setstate(r['py'])
    np.random.set_state(r['np'])
    torch.set_rng_state(r['cpu'])
    torch.cuda.set_rng_state(r['gpu'],device)
def step(number,enabled,initial=False):
    on=enabled[rank]
    before=states()
    base=torch.randn(mask.shape[0],384,device=device)
    target=torch.randn_like(base)
    scale=random.random()+float(np.random.rand())+float(torch.rand(1))
    opt.zero_grad(set_to_none=True)
    audit=RMSLog()
    with torch.no_grad():
        for cycle in (0,1):
            probe=model(base.to(torch.bfloat16),cond if on else None,cycle=cycle,audit=audit,max_ratio=1.)
            assert raw(probe[~mask])==raw(base.to(torch.bfloat16)[~mask])
            if initial or not on:
                assert raw(probe)==raw(base.to(torch.bfloat16))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=ddp(base,cond if on else None,cycle=2,audit=audit,max_ratio=1.)
    assert [m['cycle'] for m in audit.records]==[0,1,2]
    assert all(m['layer']=='L308' and m['active']==(int(mask.sum()) if on else 0) for m in audit.records)
    if initial or not on:
        assert raw(y)==raw(base)
    elif on:
        assert not torch.equal(y[mask],base[mask])
    assert raw(y[~mask])==raw(base[~mask])
    loss=(y-target).square().mean()*scale
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    grad=digest([p.grad for p in model.parameters()])
    match_all(grad)
    active=synchronize_activity(model,on)
    assert active==any(enabled)
    norm=0.
    w_grad=0.
    if active:
        w_grad=float(model.rnet2_s_inj.out.weight.grad.norm())
        assert w_grad>0
        if initial:
            assert all(not p.grad.count_nonzero() for n,p in model.named_parameters() if n!='rnet2_s_inj.out.weight')
        else:
            assert model.rnet2_s_inj.logit.grad.norm()>0 and model.rnet2_s_inj.ff[0].weight.grad.norm()>0
        # Test clipping with a low, fixture-only bound. No other group participates.
        other=torch.nn.Parameter(torch.ones(1,device=device))
        other.grad=torch.full_like(other,111.)
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),0.05,error_if_nonfinite=True))
        assert torch.stack([p.grad.norm() for p in model.parameters()]).norm()<=.050001 and other.grad.item()==111.
    else:
        assert all(p.grad is None for p in model.parameters())
    opt.step()
    if active: sched.step()
    update_ema(model,ema,0.99,active)
    after=states()
    match_all(after)
    if not active:
        assert before==after
    else:
        assert all(before[k]!=after[k] for k in ('model','optimizer','ema'))
    return dict(number=number,enabled=enabled,output_sha256=digest(y),loss=float(loss.detach()),grad_sha256=grad,
        w_grad=w_grad,preclip_norm=norm,post=after,optimizer_skipped=not active,rng_sha256=digest(rng()),
        nontarget_bit_exact=True,identity_bit_exact=True if initial or not on else None,rms=audit.records)

def run():
    global rank,device,model,ddp,opt,ema,sched,cond,mask
    rank=int(os.environ['LOCAL_RANK'])
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=4))
    assert __debug__ and dist.get_world_size()==2 and 'H800' in torch.cuda.get_device_name()
    mode=sys.argv[1]
    assert mode in ('save','resume')
    seed=411+rank+(100 if mode=='resume' else 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data,drops=check_alignment()
    cond=pack_cond(data,device)
    mask=cond['s_mask']
    assert set(cond)=={'s_rnet','s_mask'}
    snap=digest(rng())
    model=RNet2SOnlyBranch().to(device)
    assert snap==digest(rng())
    net=model.rnet2_s_inj
    assert net.out.bias is None and torch.count_nonzero(net.out.weight)==0
    assert (2*torch.sigmoid(net.logit)==1).all()
    ddp=DDP(model,device_ids=[rank],find_unused_parameters=False)
    opt=torch.optim.AdamW(model.trainable_param_groups(),foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    ema={name:p.detach().clone() for name,p in model.named_parameters()}
    assert set(ema)==set(model.state_dict()) and all(n.startswith('rnet2_s_inj.') for n in ema)
    assert len(opt.param_groups)==1 and opt.param_groups[0]['lr']==LR==5e-5 and DROP==0.25
    assert {id(p) for p in opt.param_groups[0]['params']}=={id(p) for p in model.parameters()}
    checkpoint=U/f'rank{rank}.pt'
    baseline=U/f'rank{rank}_reference.json'
    if mode=='save':
        allsteps=[step(1,[True,True],True),step(2,[False,False]),step(3,[True,False]),step(4,[False,True])]
        assert any(m['preclip_norm']>.05 for m in allsteps)
        assert len(opt.state)==len(ema)
        checkpoint_tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),ema=ema,scheduler=sched.state_dict(),
                   rng=rng(),cursor=4,hashes=states(),cache=sha(D/'manifest.json')),checkpoint_tmp)
        checkpoint_tmp.replace(checkpoint)
        gold=step(5,[True,True])
        dump(baseline,dict(steps=allsteps,next_step=gold,checkpoint_sha256=sha(checkpoint)))
    else:
        saved=json.loads(baseline.read_text())
        assert sha(checkpoint)==saved['checkpoint_sha256']
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert ck['cache']==sha(D/'manifest.json')
        model.load_state_dict(ck['model'],strict=True)
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['scheduler'])
        ema={n:p.to(device) for n,p in ck['ema'].items()}
        restore(ck['rng'])
        assert states()==ck['hashes']
        actual=step(ck['cursor']+1,[True,True])
        assert actual==saved['next_step'],[k for k in actual if actual[k]!=saved['next_step'][k]]
        guard=False
        try:
            with torch.no_grad(): model(torch.ones_like(cond['s_rnet']).float(),cond,max_ratio=0.)
        except FloatingPointError:
            guard=True
        assert guard
        report=dict(rank=rank,device=torch.cuda.get_device_name(),torch=torch.__version__,backend=dist.get_backend(),
            n_params=sum(p.numel() for p in model.parameters()),keys=sorted(ema),lr=LR,drop=DROP,drop_count_of_2000=drops,
            eval_drop_count=0,nonzero_gate_initial=1.,step0_bit_exact_fp32_bf16=True,empty_no_drift=True,
            active_ranks=[[0,1],[],[0],[1],[0,1]],rms_guard_trip_test=guard,first_W_grad=saved['steps'][0]['w_grad'],
            replay_bit_exact=True,checkpoint_sha256=saved['checkpoint_sha256'],replay=actual)
        both=[None]*2
        dist.all_gather_object(both,report)
        if rank==0:
            dump(U/'acceptance.json',dict(status='PASS',scope='isolated 384-channel host injection at L308, real cache inputs and synthetic host activations',
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cache_manifest_sha256=sha(D/'manifest.json'),
                module_sha256=sha(U/'rnet2_s_only_branch.py'),ranks=both))
    dist.barrier()
    print(mode,rank,'PASS',flush=True)
    dist.destroy_process_group()

if __name__=='__main__': run()
