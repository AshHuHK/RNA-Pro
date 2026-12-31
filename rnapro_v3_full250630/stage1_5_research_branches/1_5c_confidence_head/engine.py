"""Frozen native/EMA generator, shared C10 trunk, native FP32 diffusion and head."""
from contract import *
import ast,contextlib,io,types,random,copy,time
import torch, numpy as np
from scipy.spatial.transform import Rotation
from protenix.model.protenix import update_input_feature_dict
from protenix.model import utils as ptx_utils
from protenix.model.loss import PAELoss,PDELoss,PLDDTLoss,ExperimentallyResolvedLoss,calculate_atom_bespoke_lddt
from protenix.model import sample_confidence as conf
from omniv21_modules import extract_rna_token_mask,OmniV21MultiDepthAdapter
from v1_host_loader import enforce_fp32_no_tf32,load_frozen_protenix_host
from ddp_resume_state import state_sha256 as _hash
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model

def isolate_adapter():
    # The legacy train module imports other entrypoints that mkdir at import time.
    # Compile ONLY the exact adapter class, under its expected import name.
    name='stage1f_omniv2_msa_train'
    if name in sys.modules:
        check(getattr(sys.modules[name],'c1_isolated',False),'legacy module imported')
        return
    p=M/'omniv21_work'/f'{name}.py'
    check(sha(p)=='78ff6d2c6239d4ce07a0641bd03a9f8729cf50f726d17978b1e5898d594dc885','adapter')
    mod=types.ModuleType(name)
    mod.__dict__.update(torch=torch,nn=torch.nn,OmniV21MultiDepthAdapter=OmniV21MultiDepthAdapter,
                        Dict=dict,c1_isolated=True,__file__=str(p))
    body=[v for v in ast.parse(p.read_text()).body if isinstance(v,ast.ClassDef) and v.name=='OmniV2MSAMultiDepthAdapter']
    check(len(body)==1,'adapter class')
    exec(compile(ast.Module(body,type_ignores=[]),str(p),'exec'),mod.__dict__)
    sys.modules[name]=mod

def set_seed(u):
    random.seed(u);np.random.seed(u);torch.manual_seed(u)
    if torch.cuda.is_initialized():torch.cuda.manual_seed(u)
def move(x,dev):
    if torch.is_tensor(x):return x.to(dev,non_blocking=True)
    if isinstance(x,dict):return {k:move(v,dev)for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(move(q,dev)for q in x)
    return x
def tf32_off(cfg):
    check(not cfg.enable_tf32 and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32 and torch.get_float32_matmul_precision()=='highest','TF32')
def frozen_digest(model):
    return statehash({'parameters':dict(model.named_parameters()),'buffers':dict(model.named_buffers())})

def parent_contract(ck,parent,size,frozen):
    ct=ck['contract'];cfg=ct['config'];mf=ct['manifest']
    check(ck['ema_only'] is True and ck['frozen_sha256']==frozen==ct['frozen_sha256'],'parent identity')
    check(ct['world_size']==2 and ck['version']==ct['format']=='rnapro_v3.ddp.1','parent world and version')
    check(not cfg['enable_tbm'] and cfg['prebuild_tbm_bridge'] and cfg['crop_size']==cfg['full_max_tokens']==size,'parent bridge and window')
    common=dict(folds_sha256=F/'folds.jsonl',rna_msa_index_sha256=RNA,rfm_v4_bindings_sha256=OOF,
                rnet2_delta_sha256=DELTA/'manifest.json',rnet2_old_sha256=RNET/'rnet2_cache_manifest.json')
    if size==512:
        check(parent.parent.name=='ckpt_step_3500' and cfg['total_steps']==ck['step']==3500 and cfg['enable_rna_msa']
              and cfg['use_rfm'] and cfg['use_rnet2'] and mf['tbm_build_id']=='DORMANT','Stage 1 EMA')
        for name,p in dict(**common,tape_sha256=F/'schedule.json').items():check(mf[name]==PINS[p],name)
    else:
        check(parent.parent.name=='checkpoint_0500' and cfg['steps']==ck['step']==500 and cfg['mode']=='paired'
              and not cfg['NON_PRODUCTION_DEBUG'] and cfg['ema']==.99 and cfg['onehop_size']==512
              and cfg['origin']=='EMA3500' and len(cfg['parent_ema_sha256'])==64 and cfg['host']==HOST_SHA,'1.5A 640 EMA')
        check(mf['tape_sha256']=='6133ca376743c737c163ee1ba44c98bc2645f6c27dd7af60f107e7fc669db4d0','A configuration')
        for p in list(common.values())+[F/'schedule.json']:check(mf['inputs'][str(p)]==PINS[p],str(p))

def build(dev,parent=None,expected=None,size=512,bridge_ema=None,bridge_sha=None):
    check(size in (512,640),'crop size')
    check(size==512 or parent is not None,'640 only with an accepted 640 parent')
    isolate_adapter()
    if sys.path[0]!=str(PT):sys.path.insert(0,str(PT))
    check(Path(sys.modules['protenix'].__file__).resolve().is_relative_to(PT),'package')
    torch.use_deterministic_algorithms(True)
    set_seed(SEED)
    enforce_fp32_no_tf32()
    host,cfg,h=load_frozen_protenix_host(HOST,dev,verify_sha=True,n_cycle=10,n_sample=4,n_step=20)
    cfg.enable_tf32=False;enforce_fp32_no_tf32(cfg);tf32_off(cfg)
    check(h==HOST_SHA and host.configs is cfg,'host identity')
    cfg.use_msa=cfg.use_rna_msa=cfg.use_template=True
    model=UnifiedFlagshipV3J2Model(host,use_rfm_branch=True,use_rnet2_s_only=True,prebuild_tbm_bridge=True,
            prediff_blocks=2,init_seed=SEED,rnet2_max_rms_ratio=.25)
    if parent is not None:
        parent=Path(parent).resolve()
        check(parent.is_relative_to(H) and parent.name=='ema_eval.pt' and expected and sha(parent)==expected,'parent SHA')
        ck=torch.load(parent,map_location='cpu',weights_only=True)
        parent_contract(ck,parent,size,model.frozen_sha256)
        check(set(ck['ema'])==model.trainable_name_set,'EMA registry')
        for k,p in model.trainable_state_dict().items():
            q=ck['ema'][k]
            check(q.shape==p.shape and q.dtype==p.dtype and bool(torch.isfinite(q).all()),'EMA shape/dtype')
            if k.startswith('tbm_bridge.'):check(torch.equal(p.detach().cpu(),q),'non-dormant TBM parent')
        model.load_trainable_state_dict(ck['ema'])
        check(statehash(model.trainable_state_dict())==statehash(ck['ema']),'parent load parity')
        del ck
    else:check(expected is None,'unexpected SHA')
    bmeta=False
    check(bool(bridge_ema)==bool(bridge_sha),'bridge identity')
    if bridge_ema:
        from bridge import apply
        bmeta=apply(model,expected,bridge_ema,bridge_sha,size)
    model.c1_bridge_enabled=bool(bmeta)
    model.eval().requires_grad_(False)
    check(model.verify_frozen_intact() and all(not m.training for m in model.modules()),'frozen')
    check(not any(p.requires_grad for p in model.parameters()),'grad leakage')
    # An entirely separate trainable sidecar. Never unfreeze the reference head.
    head=copy.deepcopy(host.confidence_head)
    head.train().requires_grad_(True);head.stop_gradient=True;head.pairformer_stack.blocks_per_ckpt=1
    check(sum(p.numel() for p in head.parameters())==12901966,'confidence_head registry')
    check(not {id(p) for p in model.parameters()} & {id(p) for p in head.parameters()},'parameter alias')
    frozen=frozen_digest(model)
    old=statehash(host.confidence_head.state_dict())
    check(old==statehash(head.state_dict()),'head init')
    metadata=dict(host_sha=h,frozen_model=frozen,native_head=old,parent_ema=expected,
                  parent_step=(3500 if size==512 else 500) if parent else None,
                  mode='native_0630_dryrun_only' if parent is None else 'fixed_ema_mechanism_only',
                  main_crop=size,aux_crop=512,bridge=bmeta,rfm_sha=PINS[OOF],
                  msa_sha=PINS[RNA],rnet_delta=PINS[DELTA/'manifest.json'],confidence_parameters=12901966)
    return model,head,cfg,metadata

def unpack(raw,slot,dev):
    b,templ,r,a,cpu_s,pid=raw
    s=torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
    rn=torch.load(io.BytesIO(r),map_location='cpu',weights_only=False) if r is not None else None
    check(s['pdb_id']==slot['pdb_id'] and not a['forbidden_rfm_reads'] and not a['verification_failures'],'source failure')
    check(not s['cond_2d']['corrupted'] and a['tbm_stats']['tbm_has']==bool(s['input_feature_dict'].get('rna_tpl_has')),'unexpected augmentation')
    check(s['public_release_date']==slot['release_date'] and min(slot['release_date'],s['pkl_release_date'])==s['query_release_date'],'query date')
    check((dt.date.fromisoformat(s['query_release_date'])-dt.timedelta(days=60)).isoformat()==s['template_cutoff'],'template cutoff')
    expected=min(1.,math.log1p(s['rna_nonq_depth'])/math.log1p(16384.))
    check(s['depth_feat']==expected and s['req_rna_msa']==(slot['domain']!=AUX),'MSA depth or drop')
    check(not rn or not any(k.startswith('z')for k in rn),'unexpected z')
    if rn and rn.get('has_rnet2'):
        rn={k:rn[k]for k in ('has_rnet2','s_rnet','s_mask')}
    else:rn=None
    inputs=move(dict(ifd=s['input_feature_dict'],cond=s['cond_2d'],rn=rn,depth=expected,prot=s['orig_has_protein']),dev)
    gt=move(dict(x=s['gt_coords'],mask=s['gt_atom_mask']),dev)
    audit=dict(slot=slot['slot_idx'],pdb=slot['pdb_id'],uid=slot['uid'],domain=slot['domain'],source=slot['pkl_sha256'],
               input_sha=s['input_sha256'],date=slot['release_date'],rank=slot['rank'],cpu_seconds=cpu_s,
               pkl_release_date=s['pkl_release_date'],template_cutoff=s['template_cutoff'],query_release_date=s['query_release_date'],
               L=s['cropped_n_tokens'],atoms=gt['x'].shape[0],crop=s['crop_method'],is_cropped=s['is_cropped'],
               msa_rows=len(s['input_feature_dict']['msa']),rna_nonq=s['rna_nonq_depth'],depth=expected,
               rfm=s['cond_2d']['prior_source'],rfm_used=s['cond_2d']['rfm_used'],rfm_route=slot['rfm_route'],
               tbm=a['tbm_stats'],templates=sum(k['n_selected']for k in templ),rnet2=a['rnet2_stats'],template_audit_sha=signature(templ))
    return inputs,gt,audit,s.get('topology')

@contextlib.contextmanager
def rotations(u):
    rng=np.random.default_rng(u)
    old=ptx_utils.uniform_random_rotation
    def draw(N_sample=1):
        return torch.from_numpy(Rotation.random(num=N_sample,random_state=rng).as_matrix()).float()
    ptx_utils.uniform_random_rotation=draw
    try:yield
    finally:ptx_utils.uniform_random_rotation=old

@torch.no_grad()
def trunk(model,inputs,tag):
    tf32_off(model.host.configs)
    check(not any(m.training for m in model.modules()) and not torch.is_grad_enabled(),'generator mode')
    set_seed(seed(tag+'|trunk'))
    host=model.host
    f=update_input_feature_dict(host.relative_position_encoding.generate_relp(dict(inputs['ifd'])))
    tok=extract_rna_token_mask(f,len(f['token_index']))
    ctx=model.encode_2d(tok,f['asym_id'],has_protein_context=inputs['prot'],cond=inputs['cond'])
    rn_log=[]
    s,h,z,bridge=model.forward_trunk(f,ctx,n_cycle=10,train_grad=False,use_bf16_trunk=False,
           depth_feat=inputs['depth'],rnet2_cond=inputs['rn'],enable_tbm=model.c1_bridge_enabled,rnet2_audit=rn_log)
    check(bool(bridge)==bool(f.get('rna_tpl_has',False)),'bridge application')
    z=model.refine_pair(z,tok,ctx)
    check(all(not t.requires_grad and t.dtype==torch.float32 and bool(torch.isfinite(t).all())for t in [s,h,z]),'trunk')
    return dict(input_feature_dict=f,s_inputs=s,s_trunk=h,z_trunk=z),rn_log

@torch.no_grad()
def rollout(host,state,tag,steps=20,draws=4):
    check((steps,draws) in ((20,4),(200,5),(200,4)) and not host.training,'rollout protocol')
    f,s,h,z=(state[k]for k in ('input_feature_dict','s_inputs','s_trunk','z_trunk'))
    noise=host.inference_noise_scheduler(N_step=steps,device=s.device,dtype=torch.float32)
    check(len(noise)==steps+1 and bool((noise[:-1]>noise[1:]).all()),'noise schedule')
    dm=host.diffusion_module
    pz=dm.diffusion_conditioning.prepare_cache(f['relp'],z,False)
    p,c=dm.atom_attention_encoder.prepare_cache(**{k:f[k] for k in
        ('ref_pos','ref_charge','ref_mask','ref_element','ref_atom_name_chars','atom_to_token_idx','d_lm','v_lm','pad_info')},
        r_l=True,z=pz,inplace_safe=False)
    # Fixed groups of two. The exact S4 tape is the prefix of S5 and the first
    # twenty standardized noise draws are shared with the 20-step protocol.
    result=[];counts=[];groups=[]
    def count(mod,args,kwargs):
        check(not torch.is_grad_enabled() and not mod.training,'denoiser mode')
        counts.append(int(kwargs['x_noisy'].shape[-3]))
    handle=dm.register_forward_pre_hook(count,with_kwargs=True)
    try:
        for i in range(0,draws,2):
            n=min(2,draws-i)
            u=seed(tag+f'|diff{i}');v=seed(tag+f'|rotation{i}')
            groups.append(dict(first=i,count=n,noise_seed=u,rotation_seed=v))
            set_seed(u)
            with rotations(v):
                result.append(host.sample_diffusion(denoise_net=dm,input_feature_dict=f,s_inputs=s,s_trunk=h,
                    z_trunk=None,pair_z=pz,p_lm=p,c_l=c,N_sample=n,noise_schedule=noise,
                    inplace_safe=False,enable_efficient_fusion=host.enable_efficient_fusion))
    finally:handle.remove()
    x=torch.cat(result,dim=0).detach()
    check(sum(counts)==draws*steps and x.shape==(draws,len(f['ref_pos']),3),'denoising work')
    check(x.dtype==torch.float32 and bool(torch.isfinite(x).all()),'predictions')
    return x,dict(cycles=10,draws=draws,steps=steps,denoiser_calls=len(counts),denoised_draw_steps=sum(counts),
                  noise_groups=groups,noise_schedule_sha=statehash(noise),rollout_sha=statehash(x),trunk_seed=seed(tag+'|trunk'))

def call_head(head,state,x):
    return head(**state,pair_mask=None,x_pred_coords=x,triangle_multiplicative='torch',
                triangle_attention='torch',inplace_safe=False,chunk_size=None)

class Losses:
    def __init__(self,cfg,dev):
        self.pa=PAELoss(**cfg.loss.pae).to(dev)
        self.pd=PDELoss(**cfg.loss.pde).to(dev)
        self.pl=PLDDTLoss(**cfg.loss.plddt).to(dev)
        self.rs=ExperimentallyResolvedLoss(**cfg.loss.resolved).to(dev)

    @staticmethod
    @torch.no_grad()
    def truth(f,gt,x):
        g=gt['mask'].bool()
        check(bool(g.any()) and bool(torch.isfinite(gt['x'][g]).all()),'no resolved supervision')
        score,weight=calculate_atom_bespoke_lddt(pred_coordinate=x[:,g],true_coordinate=gt['x'][g],
            is_nucleotide=(f['is_rna'].bool()|f['is_dna'].bool())[g],is_polymer=~f['is_ligand'][g].bool(),
            rep_atom_mask=f['plddt_m_rep_atom_mask'][g].bool(),is_nucleotide_threshold=30.,is_not_nucleotide_threshold=15.)
        frames=f['frame_atom_index'][f['has_frame'].bool()].long()
        den=dict(pae=int(g[frames].all(-1).sum())*int(g[f['pae_rep_atom_mask'].bool()].sum()),
                 pde=int(g[f['distogram_rep_atom_mask'].bool()].sum())**2,plddt=int(g.sum()),
                 resolved=len(g),plddt_no_neighbors=int((weight==0).sum()))
        return score,weight,den

    def backward(self,head,state,gt,x,weight,tag):
        check(x.shape[0]==4 and not x.requires_grad and head.training and head.stop_gradient,'head protocol')
        f=state['input_feature_dict'];g=gt['mask'].bool()
        atom,w,den=self.truth(f,gt,x)
        parts=[]
        for i in range(4):
            set_seed(seed(tag+f'|head{i}'))
            pl,pa,pd,rs=call_head(head,state,x[i:i+1])
            common=dict(pred_coordinate=x[i:i+1],true_coordinate=gt['x'],coordinate_mask=gt['mask'])
            losses=dict(
                pae=self.pa(logits=pa,rep_atom_mask=f['pae_rep_atom_mask'],has_frame=f['has_frame'],
                    frame_atom_index=f['frame_atom_index'],**common) if den['pae'] else pa.sum()*0,
                pde=self.pd(logits=pd,rep_atom_mask=f['distogram_rep_atom_mask'],**common) if den['pde'] else pd.sum()*0,
                plddt=self.pl.forward_given_atom_lddt(logits=pl[:,g],per_atom_lddt=atom[i:i+1],per_atom_weight=w),
                resolved=self.rs(logits=rs,coordinate_mask=gt['mask']))
            loss=losses['pae']+losses['pde']+losses['plddt']+.1*losses['resolved']
            check(bool(torch.isfinite(loss)),'nonfinite confidence loss')
            (loss*(weight/4)).backward()
            parts.append({k:float(v.detach())for k,v in dict(**losses,loss=loss).items()})
            del loss,losses,pa,pd,pl,rs
        return dict(denominators=den,per_draw=parts,means={k:math.fsum(d[k]for d in parts)/4 for k in parts[0]},weight=weight)

def statehash(x):
    """Canonicalize empty and unit strided views before byte hashing."""
    def normalize(v):
        if torch.is_tensor(v) and v.numel()<=1:
            q=torch.empty(v.shape,dtype=v.dtype,device='cpu')
            if v.numel():q.copy_(v.detach().cpu())
            return q
        if isinstance(v,dict):return {k:normalize(y)for k,y in v.items()}
        if isinstance(v,(tuple,list)):return type(v)(normalize(y)for y in v)
        return v
    return _hash(normalize(x))
