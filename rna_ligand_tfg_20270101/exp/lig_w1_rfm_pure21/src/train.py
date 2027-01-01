"""Only local pinned preparation files and freshly initialized RFM parameters."""
from offline import W,guard
from network import *
from quality import assess,extra,validate
import time,random,collections,itertools
SEED=20270149
EPOCHS=32
TEAM=W.parents[1]
def configure():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1' and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    assert torch.cuda.device_count()==1
    torch.set_num_threads(2)
def reset():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
def check():
    if any((TEAM/n).exists() for n in ('STOP','PAUSE')):raise SystemExit(3)
def state_hash(net):
    h=hashlib.sha256()
    for name,t in net.state_dict().items():
        h.update(name.encode());h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def datasets(device):
    path=W/'prep'
    rows=lines(path/'ids.jsonl');bp={r['id']:phys(r) for r in lines(path/'bpp.jsonl')}
    assert len(rows)==len(bp)==712
    grouped={'train':[],'dev':[]}
    for r in rows:
        k=r['id'];assert r['ordinal1']<='2021-09-29'
        y=load(path/'labels'/(k+'.json'))
        z,idx=fields(r,bp[k],y)
        grouped[r['split']].append((k,z))
    sets={}
    for mode,samples in grouped.items():
        samples.sort(key=lambda r:(len(r[1]['nt']),r[0]))
        assert len(samples)==(681 if mode=='train' else 31)
        blocks=[];tmp=[]
        for k,t in samples:
            l=((len(t['nt'])+7)//8)*8
            if len(tmp)>0 and ((len(tmp)+1)*l**2>70000 or len(tmp)>=16):
                blocks.append(tmp);tmp=[]
            tmp.append((k,t))
        if tmp:blocks.append(tmp)
        sets[mode]=[([k for k,_ in items],batch([v for k,v in items],device)) for items in blocks]
    return sets
@torch.no_grad()
def dev_arrays(dev,net=None,therm=False):
    if net is not None:net.eval()
    truth=[];scores=[];pdb=[];indices=[]
    for names,q in dev:
        p=probabilities(net(q,therm),q) if net is not None else q['p'][...,None].expand(-1,-1,-1,18)
        ix=torch.triu(q['use'],1)
        s=p[ix].cpu().numpy();ys=(q['y'][ix]==2).cpu().numpy()
        assert np.isfinite(s).all()
        a,i,j=ix.nonzero(as_tuple=True)
        pdb.extend(np.asarray(names)[a.cpu().numpy()])
        indices.append(torch.stack([i,j],dim=1).cpu().numpy().astype('<i2'))
        truth.append(ys);scores.append(s)
    return np.concatenate(scores),np.concatenate(truth),np.asarray(pdb,dtype='U4'),np.concatenate(indices)
def run(runid):
    check();configure();guard([]);validate()
    p=W/runid
    assert runid.startswith('fit') and runid.isalnum() and not (W/'frozen').exists()
    p.mkdir()
    pin=verify(W/'prep')
    code=verify(W/'src')
    print('START',runid,pin,code,torch.__version__,torch.cuda.get_device_name(),flush=True)
    groups=datasets('cuda')
    train,dev=groups['train'],groups['dev']
    print('BATCHES',len(train),len(dev))
    rng=random.Random(SEED)
    order=[rng.sample(range(len(train)),len(train)) for i in range(EPOCHS)]
    write(p/'plan.json',dict(seed=SEED,epochs=EPOCHS,prep=pin,src=code,protocol=sha(W/'PROTOCOL.md'),
                         batches=[names for names,z in train],order=order,dev=[names for names,z in dev],lw=LW))
    vienna,y,pdb,index=dev_arrays(dev)
    assert int(y[:,0].sum())==373 and int(y[:,1:].sum())==18 and len(set(pdb))==31
    random_prior=np.random.default_rng(SEED).random(y.shape,dtype=np.float32)
    base={'vienna':assess(vienna,y),'random':assess(random_prior,y)}
    print('BASE',base)
    np.savez(p/'dev_truth.npz',y=y,pdb=pdb,ij=index,bpp=vienna[:,0],random_prior=random_prior)
    write(p/'baselines.json',base)
    start=time.monotonic();t0=start;history=[]
    init=None
    for mode in ['seq','thermal']:
        thermal=mode=='thermal'
        reset();net=Pure().cuda()
        h=state_hash(net);init=init or h;assert h==init
        print('INIT',mode,h,sum(v.numel() for v in net.parameters()))
        optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.035,betas=(.9,.98),foreach=False)
        total=len(train)*EPOCHS
        for epoch,permutation in enumerate(order,1):
            check();net.train()
            loss_s=0.;gn=0.
            for j,ix in enumerate(permutation):
                if j%16==0:check()
                step=(epoch-1)*len(train)+j+1
                warm=len(train)*2
                lr=.0008*step/warm if step<=warm else .00003+.00077*(.5+.5*math.cos(math.pi*(step-warm)/(total-warm)))
                optimizer.param_groups[0]['lr']=lr
                q=train[ix][1]
                optimizer.zero_grad(set_to_none=True)
                output=net(q,thermal)
                loss=objective(output,q)
                assert loss.dtype==torch.float32
                loss.backward()
                norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                loss_s=loss_s+loss.detach();gn=gn+norm.detach()
                if step==1:print('FIRST',mode,float(loss.detach()),float(norm),flush=True)
            trainloss=float(loss_s)/len(train)
            print('epoch',mode,epoch,'loss',round(trainloss,5),'grad',round(float(gn)/len(train),4),'elapsed',round(time.monotonic()-t0,2),flush=True)
            t0=time.monotonic()
            if epoch%2:continue
            scores,gt,names,ij=dev_arrays(dev,net,thermal)
            assert np.array_equal(pdb,names) and np.array_equal(ij,index) and np.array_equal(gt,y)
            stats=assess(scores,y);tag=f'{mode}_{epoch:02d}'
            stats.update(tag=tag,mode=mode,epoch=epoch,training_loss=trainloss,steps=step,init_sha=init)
            np.save(p/(tag+'.npy'),scores,allow_pickle=False)
            stats['dev_sha']=sha(p/(tag+'.npy'))
            if stats['selection']>max((q['selection'] for q in history if q['mode']==mode),default=-1.):
                torch.save(net.state_dict(),p/(tag+'.pt'));stats['model_sha']=sha(p/(tag+'.pt'))
            write(p/(tag+'.json'),stats)
            history.append(stats)
            print('DEV',tag,*(round(v,6) for v in [stats['selection'],stats['cww']['f1'],stats['nc17']['ap'],stats['nc17']['f1']]),flush=True)
        del optimizer,net
    assert verify(W/'prep')==pin and verify(W/'src')==code and len(history)==EPOCHS
    best=max(history,key=lambda r:r['selection'])
    write(p/'done.json',dict(best=best,history=history,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),init_sha=init))
    print('COMPLETE',best,flush=True)
if __name__=='__main__':run(sys.argv[1])
