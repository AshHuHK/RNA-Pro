"""Matched FP32 native inference and active J2 conditioning. Never invoke a training or evaluation CLI upstream."""
from features import *
import struct,types,typing
TRAIN=P/'stage1_2gpu_official_20261230/train_stage1_3500'
LOADER_SHA='773d99abedd8d2472a2d57b6d865400986ce621212a0be5d49c5ed389a4cbd4b'

def head_sha(host):
    h=hashlib.sha256()
    for k,t in sorted(host.confidence_head.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy()
        v=np.ascontiguousarray(a,dtype=a.dtype.newbyteorder('<')).tobytes()
        header=json.dumps(dict(dtype=str(t.dtype),name=k,shape=list(t.shape)),separators=(',',':'),sort_keys=True).encode()
        for b in (header,v):h.update(struct.pack('<Q',len(b)));h.update(b)
    return h.hexdigest()

def lock(cfg):
    import torch
    from v1_host_loader import enforce_fp32_no_tf32
    enforce_fp32_no_tf32(cfg)
    if cfg is not None:cfg.enable_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'TF32')

def host_model(device,profile):
    import torch
    exact(V1/'v1_core/v1_host_loader.py',LOADER_SHA)
    from v1_host_loader import load_frozen_protenix_host
    import protenix
    import protenix.model.modules.primitives as prim
    import protenix.model.triangular.layers as layers
    need(sys.path[0]==str(PT) and Path(protenix.__file__).is_relative_to(PT),'Protenix import')
    lock(None)
    # Strict state loading replaces every parameter. Bypass only transient random initialization.
    a,b=prim.trunc_normal_init_,layers.trunc_normal_init_
    prim.trunc_normal_init_=layers.trunc_normal_init_=lambda *a,**kw:None
    old=torch.load
    def validated(f,*args,**kwargs):
        need(f==HOST,'unexpected host source')
        return old(io.BytesIO(exact(HOST,HOST_SHA)),*args,**kwargs)
    try:
        torch.load=validated
        host,cfg,h=load_frozen_protenix_host(MODEL,device,n_cycle=profile[0],n_sample=profile[1],n_step=profile[2])
    finally:
        torch.load=old
        prim.trunc_normal_init_,layers.trunc_normal_init_=a,b
    lock(cfg)
    need(h==HOST_SHA and host.N_model_seed==1 and not host.training and not host.train_confidence_only,'host model')
    need(sum(p.numel()for p in host.confidence_head.parameters())==12901966,'confidence parameters')
    return host,cfg

def j2(host):
    import torch
    from omniv21_modules import OmniV21MultiDepthAdapter
    src=OM/'stage1f_omniv2_msa_train.py'
    # Only this class is needed. Its module-level imports would enter unrelated historical pipelines.
    node,=[n for n in ast.parse(pinned(src)).body if isinstance(n,ast.ClassDef) and n.name=='OmniV2MSAMultiDepthAdapter']
    mod=types.ModuleType('stage1f_omniv2_msa_train')
    mod.__dict__.update(torch=torch,nn=torch.nn,Dict=typing.Dict,OmniV21MultiDepthAdapter=OmniV21MultiDepthAdapter)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),mod.__dict__)
    sys.modules[mod.__name__]=mod
    pinned(P/'unified_model_v3_j2.py');pinned(RN/'rnet2_s_only_branch.py')
    from unified_model_v3_j2 import UnifiedFlagshipV3J2Model
    model=UnifiedFlagshipV3J2Model(host,use_rfm_branch=True,use_rnet2_s_only=True,prebuild_tbm_bridge=True,prediff_blocks=2,init_seed=20261230)
    model.set_eval_mode();model.eval();model.requires_grad_(False)
    check_frozen(model)
    return model
def check_frozen(m):
    need(m.verify_frozen_intact() and not m.training and not m.host.training and not any(p.requires_grad for p in m.parameters()),'model not frozen')
def lock_ema(g,model,step,digest):
    import torch
    need(type(step)==int and step in (2500,3500) and re.fullmatch('[0-9a-f]{64}',digest or ''),'EMA step or approval')
    folder=TRAIN/f'ckpt_step_{step:04d}'
    g.allowed.update(folder/k for k in ('SHA256SUMS','metadata.json','ema_eval.pt','state.pt'))
    tab=sums(exact(folder/'SHA256SUMS',digest))
    need(set(tab)=={'state.pt','metadata.json','ema_eval.pt'},'incomplete checkpoint')
    meta=strict(exact(folder/'metadata.json',tab['metadata.json']))
    need(type(meta['step'])==int and meta['step']==step and [r['rank']for r in meta['ranks']]==[0,1],'ranks/step')
    c=meta['contract'];config=c['config'];m=c['manifest']
    need(c['format']=='rnapro_v3.ddp.1' and c['world_size']==2 and c['frozen_sha256']==model.frozen_sha256,'checkpoint host')
    need(config['arm']=='RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL' and config['enable_tbm'] is False and m['tbm_build_id']=='DORMANT','wrong arm')
    need(all(config[k] is True for k in ['use_rfm','use_rnet2','enable_rna_msa','prebuild_tbm_bridge','deterministic']),'missing condition')
    need(config['total_steps']==3500 and config['seed']==20261230 and config['crop_size']==512,'training setup')
    for key,val in dict(tape_sha256='ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda',
            steps_sha256='8ce9256b65adde5844790403a416b65a54c532341e6acb2de9ae2ec833ab80ba',
            folds_sha256='e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438',
            rfm_v4_bindings_sha256='687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7',
            rna_msa_index_sha256=PINS[MSA],rnet2_old_sha256=PINS[RN0/'rnet2_cache_manifest.json'],rnet2_delta_sha256=PINS[RN1/'manifest.json']).items():
        need(m[key]==val,'checkpoint source '+key)
    need((folder/'state.pt').resolve()==folder/'state.pt' and file_sha(folder/'state.pt')==tab['state.pt'],'state digest')
    payload=torch.load(io.BytesIO(exact(folder/'ema_eval.pt',tab['ema_eval.pt'])),weights_only=True,map_location='cpu')
    need(payload['step']==step and payload['ema_only'] is True and payload['version']==c['format']
         and payload['frozen_sha256']==model.frozen_sha256 and encode(payload['contract'])==encode(c),'EMA contract')
    target=model.trainable_state_dict();sd=payload['ema']
    need(target.keys()==sd.keys(),'EMA keys')
    for k,v in sd.items():
        need(target[k].shape==v.shape and target[k].dtype==v.dtype and torch.isfinite(v).all().item(),'EMA tensor')
        if k.startswith('tbm_bridge.'):need(torch.equal(target[k].cpu(),v),'dormant bridge changed')
    model.load_trainable_state_dict(sd)
    check_frozen(model)
    return dict(step=step,checksums=digest,ema_eval_sha256=tab['ema_eval.pt'],n_tensors=len(sd))

def move(tree,dev):
    if isinstance(tree,dict):return {k:move(v,dev) for k,v in tree.items()}
    return tree.to(dev) if hasattr(tree,'to') else tree
def infer(host,cfg,model,data,rec,device,profile):
    import torch
    bio,s,tok,rc=data
    seed=rec['seed'];random.seed(seed);np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    gpu=device.type=='cuda'
    if gpu:torch.cuda.manual_seed(seed)
    lock(cfg)
    ifd=move(s['input_feature_dict'],device)
    seen=[];tape=[];samples=[];rfm_activity=[]
    audit=dict(trunk='native_host',rfm=False,s_only=False,tbm=False)
    def observe(module,args):
        seen.append(tuple(args[0]['msa'].shape))
        tape.append((h_tensor(torch.get_rng_state()),h_tensor(torch.cuda.get_rng_state(device)) if gpu else None))
    msa_hook=host.msa_module.register_forward_pre_hook(observe)
    def denoise(module,args):
        if not samples:samples.append([h_tensor(torch.get_rng_state()),h_tensor(torch.cuda.get_rng_state(device)) if gpu else None])
    df_hook=host.diffusion_module.register_forward_pre_hook(denoise)
    original=host.get_pairformer_output
    if model is not None:
        tok=tok.to(device);cond=move(s['cond_2d'],device);rc=move(rc,device)
        audit.update(trunk='UnifiedFlagshipV3J2Model.forward_trunk',rfm=True,s_only=True)
        def conditioned(input_feature_dict,N_cycle,inplace_safe,chunk_size,mc_dropout):
            need(not mc_dropout and not inplace_safe and N_cycle==profile[0],'trunk controls')
            ctx=model.encode_2d(tok,input_feature_dict['asym_id'],has_protein_context=s['orig_has_protein'],cond=cond)
            need(ctx['has_2d'] and ctx['h_rfm'] is not None and torch.isfinite(ctx['h_rfm']).all().item(),'unmounted Full')
            activity=[]
            xx,ss,zz,tbm=model.forward_trunk(input_feature_dict,ctx,n_cycle=N_cycle,train_grad=False,
                      use_bf16_trunk=False,depth_feat=s['depth_feat'],rnet2_cond=rc,enable_tbm=False,
                      rnet2_audit=activity,chunk_size=chunk_size)
            need(not tbm and len(activity)==N_cycle and all(a['active']==rc['n_valid_tokens'] for a in activity),'host conditioning counts')
            audit.update(embedding_sha256=h_tensor(ctx['h_rfm']),rnet2_cycles=activity)
            return xx,ss,model.refine_pair(zz,tok,ctx)
        host.get_pairformer_output=conditioned
        adapter=model.base.adapter
        old_scales=adapter.cycle_scales
        def traced(*a,**kw):
            rfm_activity.append([a[0],kw['depth_feat'].hex()])
            return old_scales(*a,**kw)
        adapter.cycle_scales=traced
    else:need(rc is None and not s['cond_2d']['rfm_used'],'native contamination')
    if gpu:torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    try:
        with torch.no_grad():
            pred,_,_=host(input_feature_dict=ifd,label_full_dict=None,label_dict=None,mode='inference',
                         disable_inplace=True,mc_dropout_apply_rate=0.)
        if gpu:torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start
    finally:
        msa_hook.remove();df_hook.remove()
        if model is not None:host.get_pairformer_output=original;adapter.cycle_scales=old_scales
    need(len(seen)==profile[0] and all(u[0]==rec['msa_rows'] for u in seen) and samples,'recycle and diffusion execution')
    if model is not None:need(rfm_activity==[[i,rec['depth_hex']]for i in range(profile[0])],'depth actually used')
    audit.update(msa_shapes=seen,msa_rng_sha256=sha(encode(tape)),diffusion_rng_sha256=sha(encode(samples)),depth_received=rfm_activity)
    for k in ('coordinate','plddt','pae','pde','resolved','contact_probs'):
        need(torch.isfinite(pred[k]).all().item(),'nonfinite prediction '+k)
    xyz=pred['coordinate'].detach().cpu().numpy()
    need(xyz.shape==(profile[1],len(bio['atom_array']),3) and xyz.dtype==np.float32,'candidate shape')
    scores=[float(d['ranking_score']) for d in pred['summary_confidence']]
    need(len(scores)==profile[1] and all(math.isfinite(v) for v in scores),'ranking')
    top=min(range(len(scores)),key=lambda i:(-scores[i],i))
    rna=bio['atom_array'].is_rna.astype(bool)
    plddt=[math.fsum(float(x)*100 for x in d['atom_plddt'].cpu().numpy()[rna])/int(rna.sum()) for d in pred['full_data']]
    return dict(timing_forward_s=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
             peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if gpu else None,
             ranking_scores=scores,top1_idx=top,rna_mean_plddt=plddt,xyz_sha256=sha(xyz.tobytes()),audit=audit),xyz

