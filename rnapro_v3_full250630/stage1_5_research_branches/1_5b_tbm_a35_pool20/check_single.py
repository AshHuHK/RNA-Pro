"""One CPU-only forward/backward diagnostic, FP32 without CUDA RNG, no optimizer step."""
from check_inputs import SCHEDULE_SHA
from train_stage15b_tbm_3arms import *

def main():
    cpu_only()
    tr=runtime()
    torch.set_num_threads(2)
    slots,steps,U=read_schedule(SCHEDULE_SHA)
    i=16
    s=slots[i]
    sample,cond,info=from_cache(s,cache_receipts(slots)[i])
    require(s['active'] and info['length']==90,'CPU case')
    model,cfg,bridges=host_setup(tr,torch.device('cpu'))
    before=frozen_digest(model)
    print('loaded',before)
    fn=micro_loss(tr)
    # Only the diagnostic function, never the live torch module, receives a CPU RNG shim.
    cuda=types.SimpleNamespace(get_rng_state=lambda:None,set_rng_state=lambda x:None,manual_seed=lambda seed:None)
    fn.__globals__['torch']=types.SimpleNamespace(**{**vars(torch),'cuda':cuda})
    original=model.forward_trunk
    def cpu_trunk(*a,**kw):
        kw['use_bf16_trunk']=False
        return original(*a,**kw)
    model.forward_trunk=cpu_trunk
    objectives=dict(disto_loss_fn=tr.DistogramLoss(**cfg.loss.distogram),mse_loss_fn=tr.MSELoss(**cfg.loss.diffusion.mse),
                    sigma_data=float(cfg.model.diffusion_module.sigma_data))
    off=model.tbm_bridge
    state=tr._pack_sdev(sample,cond,s,model.host,torch.device('cpu'))
    results={}
    grads={}
    for arm in ARMS:
        rec=run_micro(fn,model,off if arm=='off' else bridges[arm],arm,s,state,objectives,1.)
        results[arm]=rec['loss']
        if arm!='off':
            require(all(p.grad is not None for p in bridges[arm].parameters()),'disconnected')
            grads[arm]=vector(bridges[arm].parameters())
            require(grads[arm].norm()>0 and torch.isfinite(grads[arm]).all(),'bad derivative')
        print(arm,results[arm],float(grads[arm].norm()) if arm in grads else None)
    require(len(set(results.values()))==1 and not torch.equal(*grads.values()),'initial equality and independent gradients')
    require(frozen_digest(model)==before and not torch.cuda.is_initialized(),'host drift')
    emit(HERE/'extra_cpu/single.json',dict(status='PASS',scope='CPU FP32 one real slot from native V1, no CUDA RNG or update',
         slot=i,pdb=info['pdb'],cycles=s['n_cycle'],diff_bs=8,diff_chunk=2,loss=results,gradient={k:float(v.norm()) for k,v in grads.items()},
         frozen_drift=0,host=HOST_SHA,source=CACHE_SHA,impl=digest(Path(__file__))))

if __name__=='__main__':
    main()
