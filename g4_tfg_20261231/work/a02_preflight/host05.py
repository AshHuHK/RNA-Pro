"""Sequence-only Protenix v0.5.0. Called through gpu0.sh in this directory."""
import sys, os, time, json, hashlib, random
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRO = Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
NAME = 'protenix_base_default_v0.5.0'
WEIGHT = PRO/'checkpoint'/(NAME+'.pt')
WEIGHT_SHA = '9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
sys.path[:0] = [str(PRO), str(ROOT/'work_v3_multimodal_tfg_20261225/shared_engine')]
assert __debug__ and all(os.environ[k] == v for k,v in dict(CUDA_VISIBLE_DEVICES='0',
    NVIDIA_TF32_OVERRIDE='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', LAYERNORM_TYPE='torch').items())
import torch
import numpy as np
import v3_tfg_core as core
core.lock_fp32_deterministic()
from configs.configs_base import configs
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from protenix.config.config import parse_configs
from protenix.model.protenix import Protenix
from protenix.model import protenix as model_source
from protenix.model.modules import primitives
from protenix.model.triangular import layers
from protenix.model.utils import rot_vec_mul
from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.utils.torch_utils import to_device

def file_sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def tick():
    torch.cuda.synchronize()
    return time.perf_counter()

def raw(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)

def identical(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(raw(a),raw(b))

def fp32(t):
    if isinstance(t,dict):
        for v in t.values(): fp32(v)
    elif isinstance(t,(tuple,list)):
        for v in t: fp32(v)
    elif torch.is_tensor(t) and t.is_floating_point():
        assert t.dtype == torch.float32, t.dtype

def verify(net, state):
    tensors = net.state_dict()
    assert tensors.keys() == state.keys()
    for k, v in tensors.items():
        assert identical(v.cpu(),state[k]), k
    assert not any(p.requires_grad or p.grad is not None for p in net.parameters())
    core.check_fp32_deterministic()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    return len(state)

def load_host(out, batch):
    assert torch.cuda.device_count()==1 and Path(model_source.__file__).resolve().is_relative_to(PRO.resolve())
    assert file_sha(WEIGHT) == WEIGHT_SHA
    desc = out/'input.json'
    cfg = parse_configs({**configs, 'data':data_configs, **inference_configs},
                        arg_str='--model_name '+NAME, fill_required_with_null=True)
    cfg.dump_dir, cfg.input_json_path = str(out), str(desc)
    cfg.use_template = cfg.use_rna_msa = cfg.use_msa = False
    cfg.model.N_cycle, cfg.sample_diffusion.N_step, cfg.sample_diffusion.N_sample = 10,200,batch
    cfg.dtype = 'fp32'
    cfg.enable_tf32 = cfg.enable_efficient_fusion = cfg.infer_setting.dynamic_chunk_size = False
    cfg.enable_diffusion_shared_vars_cache = True
    cfg.infer_setting.chunk_size = cfg.infer_setting.sample_diffusion_chunk_size = None
    cfg.triangle_multiplicative = cfg.triangle_attention = 'torch'
    cfg.skip_amp.sample_diffusion = cfg.skip_amp.confidence_head = True
    sd = cfg.sample_diffusion
    assert (sd.gamma0,sd.gamma_min,sd.noise_scale_lambda,sd.step_scale_eta,sd.guidance.enable)==(.8,1.,1.003,1.5,False)
    seed_all(0)
    t0 = tick()
    skipped = []
    def skip(weight, *args, **kwargs):
        skipped.append(weight)
    with patch.object(primitives,'trunc_normal_init_',skip), patch.object(layers,'trunc_normal_init_',skip):
        net = Protenix(cfg)
    core.lock_fp32_deterministic()
    t1 = tick()
    original = torch.load(WEIGHT, map_location='cpu', weights_only=False)['model']
    state = {k.removeprefix('module.'):v for k,v in original.items()}
    assert len(state) == len(original)
    fp32(state)
    params = {id(p) for k,p in net.named_parameters() if k in state}
    assert skipped and all(id(v) in params for v in skipped)
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False).to('cuda')
    for m in net.diffusion_module.modules():
        if hasattr(m,'blocks_per_ckpt'): m.blocks_per_ckpt = None
    t2 = tick()
    info = dict(model=NAME, sha256=WEIGHT_SHA, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                skipped=len(skipped), init_s=t1-t0, load_to_cuda_s=t2-t1, params=sum(p.numel() for p in net.parameters()),
                verified_before=verify(net,state), batch=batch, cycles=net.N_cycle, steps=sd.N_step)
    print(info)
    return net, state, info

@torch.no_grad()
def capture(net, desc, seed):
    seed_all(seed)
    core.check_fp32_deterministic()
    start = tick()
    data, atoms, _ = InferenceDataset(net.configs).process_one(desc)
    feat = to_device(data['input_feature_dict'], torch.device('cuda'))
    end = tick()
    assert len(feat['msa']) == 1 and len(atoms)==len(feat['atom_to_token_idx'])
    cache = {}
    class Captured(Exception): pass
    def hook(**kw):
        cache.update(kw)
        raise Captured()
    with patch.object(net, 'sample_diffusion',hook):
        try:
            net(input_feature_dict=feat, label_full_dict=None, label_dict=None, mode='inference',
                mc_dropout_apply_rate=0., disable_inplace=True)
        except Captured: pass
    assert cache['noise_schedule'].shape == (201,) and not cache['inplace_safe']
    fp32(cache)
    core.check_fp32_deterministic()
    return cache, atoms, dict(features_s=end-start, trunk_s=tick()-end, atoms=len(atoms))

def tape_for(kw, seed):
    return {k:v.cuda() for k,v in core.build_diffusion_tape(kw['noise_schedule'],
           len(kw['input_feature_dict']['atom_to_token_idx']),kw['N_sample'],seed).items()}

def describe(name, sequence):
    assert sequence and set(sequence) <= set('ACGU')
    return dict(name=name,sequences=[dict(rnaSequence=dict(sequence=sequence,count=1))])

@torch.no_grad()
def replay(kw, tape, *, force=None, zero_vjp=False, trace=None, after=None):
    core.check_fp32_deterministic()
    assert not (force is not None and zero_vjp)
    sched = tape['schedule']
    assert identical(sched,kw['noise_schedule'])
    batch = kw['N_sample']
    x = tape['eps0'] * sched[0]
    args = {k:v for k,v in kw.items() if k not in ['denoise_net','N_sample','noise_schedule']}
    net = kw['denoise_net']
    levels = sched.tolist()
    count, tail = 0, 0
    grads = []
    for i,(prev,nxt) in enumerate(zip(sched[:-1],sched[1:])):
        r = tape['rotation'][i][:,None].expand(-1,x.shape[1],-1,-1)
        x = rot_vec_mul(r=r,t=x-x.mean(-2,keepdim=True)) + tape['translation'][i]
        th = prev * (1.8 if levels[i+1] > 1.0 else 1.)
        x = x + 1.003 * (th**2 - prev**2).sqrt() * tape['eps'][i]
        level = th.expand(batch)
        t = float(th)
        if trace is not None: trace.append(x.clone())
        def predict(z):
            y = net(x_noisy=z,t_hat_noise_level=level,chunk_size=None,**args)
            assert y.dtype == z.dtype == torch.float32 and y.shape==z.shape
            return y
        if zero_vjp or (force is not None and i%2==0 and 2.5<=t<=165):
            with torch.enable_grad():
                z = x.detach().clone().requires_grad_(True)
                y = predict(z)
                with torch.no_grad():
                    f = torch.zeros_like(y) if zero_vjp else force(y.detach(),t)
                g, = torch.autograd.grad(y,z,grad_outputs=f.detach())
            rms = core.batch_rms(g)
            budget = .08 if zero_vjp else force.budget_vec
            dx = core.cap_atom_norm(g * ((core.default_amp(t)*t*budget)/rms.clamp_min(.01))[:,None,None],2.8*t)
            grads.append(torch.stack([f.abs().max(),g.abs().max(),dx.abs().max(),y.abs().max()]))
            x = x + dx
            count += 1
        x = core.stock_step(x,predict(x),th,nxt)
        if t<2.5:
            tail += 1
            if after is not None: x = after(x,i)
    maxima = torch.stack(grads).amax(0) if grads else torch.zeros(4)
    assert torch.isfinite(maxima).all() and torch.isfinite(x).all()
    if zero_vjp:
        assert count==200 and torch.count_nonzero(maxima[:3])==0
    core.check_fp32_deterministic()
    return x,dict(vjps=count, tail_slots=tail, max_force_grad_dx=maxima[:3].tolist())

def geometry(xyz, token, names):
    # Single RNA chain. Include adjacent residues except the bonded O3'-P pair.
    atoms = {(int(i),str(n)):k for k,(i,n) in enumerate(zip(token,names))}
    assert len(atoms)==len(names)
    links = np.asarray([(atoms[i,"O3'"],atoms[i+1,'P']) for i in range(int(max(token)))])
    a,b = np.triu_indices(len(token),1)
    keep = token[a]!=token[b]
    cov = np.zeros((len(token),len(token)),bool)
    cov[tuple(links.T)] = True
    keep &= ~(cov[a,b] | cov[b,a])
    result=[]
    for p in xyz:
        dist = np.linalg.norm(p[a[keep]]-p[b[keep]],axis=-1)
        dl = np.linalg.norm(p[links[:,0]]-p[links[:,1]],axis=-1)
        result.append(dict(clash_lt15=int(sum(dist<1.5)),clash_lt20=int(sum(dist<2)),
                  links=len(dl),o3p_gt2=int(sum(dl>2)),o3p_out_152_170=int(sum((dl<1.52)|(dl>1.70))),
                  link_min=float(dl.min()),link_max=float(dl.max())))
    return result
