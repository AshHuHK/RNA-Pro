"""Frozen V1/clean Stage-1 EMA host, shared-input controls and production diffusion loss."""
from cpu15b import *
from update15b import *
import copy
import inspect
import types

MODEL='protenix_base_20250630_v1.0.0'
HOST_SHA='e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611'

def fixed111(original):
    # Legacy zero_geom also replaces column 107 with the distance mask.
    # Derive the control from the real features to keep the exact direction-validity bit.
    def checked(ifd,slot,block,*,zero_geom=False):
        f,d,c,valid=original(ifd,slot,block,zero_geom=False)
        if zero_geom:
            f[...,0:39]=0
            f[...,104:107]=0
        return f,d,c,valid
    return checked

def control(bridge):
    module=load_v2()
    fn=module.V2RNATemplateBridge.compute_delta_fp32
    # Private function globals avoid patching other experiments, across arms or processes.
    scope=dict(fn.__globals__,features111_v2=fixed111(module.features111_v2))
    impl=types.FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__,fn.__closure__)
    impl.__kwdefaults__=fn.__kwdefaults__
    bridge.compute_delta_fp32=types.MethodType(impl,bridge)
    bridge.use_mutual_consistency=False
    require(bridge.max_rel_rms==.015 and bridge.scale_mode=='sqrt_m','bridge limits')
    require(not torch.count_nonzero(bridge.W0.weight) and not torch.count_nonzero(bridge.gate.weight)
            and not torch.count_nonzero(bridge.gate.bias),'nonzero bridge initialization')
    require(sum(p.numel() for p in bridge.parameters())==15301,'bridge shape')
    return bridge

def load_parent(model,parent,pin):
    require(parent.name=='ema_eval.pt' and parent.parent.name=='ckpt_step_3500' and pin and len(pin)==64,
            'explicit signed Stage 1 EMA@3500 required')
    parent=check(parent,pin)
    obj=torch.load(parent,map_location='cpu',weights_only=True)
    contract=obj['contract']
    config=contract['config']
    manifest=contract['manifest']
    require(obj['ema_only'] is True and obj['step']==3500 and obj['frozen_sha256']==model.frozen_sha256==contract['frozen_sha256'],'parent identity')
    require(contract['world_size']==2 and config['total_steps']==3500 and config['prebuild_tbm_bridge'] and not config['enable_tbm']
            and config['use_rfm'] and config['use_rnet2'] and config['enable_rna_msa'] and config['crop_size']==512,'parent config')
    require(manifest['rfm_v4_bindings_sha256']==OOF_SHA and manifest['rna_msa_index_sha256']==MSA_SHA
            and manifest['folds_sha256']==FOLDS_SHA and manifest['tbm_build_id']=='DORMANT'
            and manifest['tape_sha256']=='ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda','parent manifest')
    state=model.trainable_state_dict()
    require(state.keys()==obj['ema'].keys(),'EMA keys')
    for name,v in obj['ema'].items():
        require(v.shape==state[name].shape and v.dtype==state[name].dtype and torch.isfinite(v).all(),name)
        if name.startswith('tbm_bridge.'):
            require(torch.equal(v,state[name].detach().cpu()),'parent bridge drift')
    model.load_trainable_state_dict(obj['ema'])

def host_setup(tr,device,parent=None,pin=None):
    tr.enforce_fp32_no_tf32()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    host,cfg,host_sha=tr.load_frozen_protenix_host(MODEL,device)
    cfg.enable_tf32=False
    tr.enforce_fp32_no_tf32(cfg)
    require(host_sha==HOST_SHA and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'host or TF32')
    cfg.use_msa=cfg.use_rna_msa=cfg.use_template=True
    model=tr.UnifiedFlagshipV3J2Model(host,use_rfm_branch=True,use_rnet2_s_only=True,prebuild_tbm_bridge=True,
            prediff_blocks=2,init_seed=SEED,rnet2_max_rms_ratio=.25,tbm_max_rel_rms=.015)
    if parent is not None:
        load_parent(model,parent,pin)
    model.requires_grad_(False).eval()
    require(model.verify_frozen_intact() and not any(p.requires_grad for p in model.parameters()),'frozen host')
    initial=model.tbm_bridge
    initial.use_mutual_consistency=False
    bridges={arm:control(copy.deepcopy(initial)).train().requires_grad_(True) for arm in ARMS[1:]}
    require(state_hash(bridges['zero_geom'])==state_hash(bridges['true_geom']),'mismatched init')
    return model,cfg,bridges

def frozen_digest(model):
    import ddp_resume_state as resume
    state={n:t for n,t in list(model.named_parameters())+list(model.named_buffers()) if not n.startswith('tbm_bridge.')}
    require(not any(p.requires_grad or p.grad is not None for p in state.values() if isinstance(p,torch.nn.Parameter)), 'host gradient')
    return resume.state_sha256(state)

def micro_loss(tr):
    # Pin the original loss. No changes to any loss term, data branch, RNG or precision.
    check(PROD/'train_rnapro_v3_full250630_ddp.py',TRAIN_PIN)
    src=inspect.getsource(tr._step_micro)
    updates={'train_grad=True,':'train_grad=enable_tbm,',
             '(loss * float(loss_multiplier)).backward()':'if enable_tbm:\n                (loss * float(loss_multiplier)).backward()',
             '"loss": round(float(loss.detach().item()), 6),':'"loss": float(loss.detach().item()),'}
    for old,new in updates.items():
        require(src.count(old)==1,'production step drift')
        src=src.replace(old,new)
    ns=dict(vars(tr))
    exec(compile(src,'<pinned stage1 loss, conditional backward>','exec'),ns)
    return ns['_step_micro']

def run_micro(step_fn,model,bridge,arm,slot,sdev,losses,scale):
    active=bool(slot['active'] and arm!='off')
    model.tbm_bridge=bridge
    require(not model.host.training and not model.host.template_embedder.training and not bridge.use_mutual_consistency,'host mode')
    ifd=dict(sdev['ifd'])
    ifd['rna_tpl_zero_geom']=arm=='zero_geom'
    require(bool(ifd['rna_tpl_has'])==slot['active'] and (not active or scale>0),'bad support')
    with torch.set_grad_enabled(active):
        result=step_fn(model,dict(sdev,ifd=ifd),n_cycle=slot['n_cycle'],diff_bs=8,diff_chunk=2,
                       loss_multiplier=scale if active else 0.,trunk_seed=slot['trunk_seed'],diff_seed=slot['diff_seed'],
                       w_clash=5.,w_bond=.10,w_rg=.10,enable_tbm=active,**losses)
    require(result['tbm_used']==active and math.isfinite(result['loss']),'route mismatch')
    return result
