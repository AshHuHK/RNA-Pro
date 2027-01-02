"""Load only the native V1 host, with query-preserving MSA sampling."""
from __future__ import annotations

import copy
import io
import hashlib
import sys
import torch
import torch.utils.checkpoint

from contracts import P3, RAW, RAW_NAME, RAW_SHA, sha, require, setup

FROZEN_SHA="1c951f21708293cf1d0161d2a2e12a0f93c7ee05d5bcae952ebc882d0d2b6a6d"
PREFIXES=("msa_module.","pairformer_stack.","diffusion_module.")
FOURIER="diffusion_conditioning.fourier_embedding."
DISTO="distogram_head."
MSA_FIELDS=("msa","has_deletion","deletion_value")


def digest_tensors(named):
    h=hashlib.sha256()
    for k,v in sorted(named.items()):
        if not torch.is_tensor(v):
            raise TypeError(k)
        a=v.detach().contiguous()
        h.update(repr((k,str(a.dtype),tuple(a.shape))).encode())
        h.update(a.reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def frozen_digest(host):
    frozen={k:p for k,p in host.named_parameters() if not p.requires_grad}
    frozen.update(dict(host.named_buffers()))
    return digest_tensors(frozen)


def trainable(host):
    return {k:p for k,p in host.named_parameters() if p.requires_grad}


def groups(host):
    params=trainable(host)
    expected={k for k,_ in host.named_parameters()
              if (k.startswith(PREFIXES) and FOURIER not in k) or k.startswith(DISTO)}
    require(params.keys()==expected,"wrong training scope")
    ds=[p for k,p in params.items() if k.startswith(DISTO)]
    base=[p for k,p in params.items() if not k.startswith(DISTO)]
    require(sum(p.numel() for p in ds)==8256 and base,"distance head size")
    require(len({id(p) for p in ds+base})==len(params),"repeated optim parameter")
    return [{"name":"host","params":base},{"name":"distogram_head","params":ds}]


def sample_query(feat_dict,dim_dict,cutoff=512,lower_bound=1,strategy="random"):
    """As in Protenix sample_indices, except row zero is a verified mandatory query."""
    require(set(dim_dict)==set(MSA_FIELDS) and strategy in ("random","topk"),"MSA schema")
    m=feat_dict["msa"]
    n=m.shape[-2]
    require(n>0 and lower_bound>=1 and all(feat_dict[k].shape[d]==n for k,d in dim_dict.items()),
            "MSA row count")
    query=feat_dict.get("v4_true_query")
    require(query is not None and torch.equal(m.select(-2,0),query),"missing or changed query")
    require(all(bool((feat_dict[k].select(-2,0)==0).all()) for k in MSA_FIELDS[1:]),
            "query has deletions")
    size=int(torch.randint(min(lower_bound,n),n+1,(1,)).item())
    if cutoff>0:
        size=min(size,cutoff)
    if "_v4_depths" in feat_dict:
        feat_dict["_v4_depths"].append(size)
    other=(torch.randperm(n-1,device=m.device)+1 if strategy=="random"
           else torch.arange(1,n,device=m.device))
    chosen=torch.cat([other.new_zeros(1),other[:size-1]])
    return {k:feat_dict[k].index_select(d,chosen) for k,d in dim_dict.items()}


def _msa_size(mod,args):
    if args and torch.is_tensor(args[0]) and args[0].ndim>=3:
        mod.msa_max_size=int(args[0].shape[-3])


def _merge(d,s):
    for k,v in s.items():
        if isinstance(v,dict) and isinstance(d.get(k),dict):
            _merge(d[k],v)
        else:
            d[k]=copy.deepcopy(v)


def build(device):
    setup()
    buf=RAW.read_bytes()
    require(sha(buf)==RAW_SHA,"unapproved RAW")
    import protenix
    require(str(protenix.__file__).startswith(str(P3)+"/"),"wrong Protenix")
    from configs.configs_base import configs
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config import parse_configs
    from protenix.model.protenix import Protenix
    from protenix.model.modules import pairformer as pf
    from protenix.model.loss import DistogramLoss
    cfg=copy.deepcopy({**configs,"data":data_configs,**inference_configs})
    _merge(cfg,model_configs[RAW_NAME])
    cfg.update(model_name=RAW_NAME,load_checkpoint_dir=str(RAW.parent),load_strict=True,
               dtype="fp32",use_msa=True,use_rna_msa=True,use_template=True,enable_tf32=False,
               need_atom_confidence=True,triangle_attention="torch",triangle_multiplicative="torch",
               enable_diffusion_shared_vars_cache=True,blocks_per_ckpt=1)
    cfg["model"]["N_cycle"]=10
    cfg["sample_diffusion"].update(N_sample=5,N_step=200)
    cfg["model"]["diffusion_module"]["use_fine_grained_checkpoint"]=True
    argv=sys.argv
    try:
        sys.argv=argv[:1]
        config=parse_configs(configs=cfg,fill_required_with_null=True)
    finally:
        sys.argv=argv
    host=Protenix(config)
    raw=torch.load(io.BytesIO(buf),map_location="cpu",weights_only=False)["model"]
    raw={k.removeprefix("module."):v for k,v in raw.items()}
    host.load_state_dict(raw,strict=True)
    del raw,buf
    require((host.c_z,host.c_s,host.msa_module.c_m,host.template_embedder.n_blocks,
             len(host.pairformer_stack.blocks))==(128,384,64,2,48),"host geometry")
    require(not host.train_confidence_only and config.model.diffusion_module.sigma_data==16,"config")
    torch.set_float32_matmul_precision("highest")
    if torch.device(device).type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    host.to(device)
    host.eval()
    host.training=True  # last recycle gets gradients, frozen input and template stay in eval
    for name,p in host.named_parameters():
        p.requires_grad_((name.startswith(PREFIXES) and FOURIER not in name) or name.startswith(DISTO))
    for m in (host.msa_module,host.pairformer_stack,host.diffusion_module,host.distogram_head):
        m.train()
    pf.sample_msa_feature_dict_random_without_replacement=sample_query
    hooks=[m.register_forward_pre_hook(_msa_size) for m in host.msa_module.modules()
           if isinstance(m,pf.MSAStack)]
    require(len(hooks)==host.msa_module.n_blocks-1 and len(hooks)>0,"MSA hooks")
    groups(host)
    require(frozen_digest(host)==FROZEN_SHA,"unexpected frozen RAW")
    require(host.msa_module.msa_configs["strategy"]=="random" and
            host.msa_module.msa_configs["train_cutoff"]==16384 and
            host.msa_module.msa_configs["train_lowerb"]==1,"MSA settings")
    return host,DistogramLoss(**config.loss.distogram).to(device)


def trunk(host,ifd,n_cycle):
    from protenix.model.protenix import update_input_feature_dict
    require(1<=n_cycle<=4,"recycle count")
    ifd=update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd))
    ifd["_v4_depths"]=[]
    with torch.autocast(ifd["ref_pos"].device.type,dtype=torch.bfloat16,enabled=ifd["ref_pos"].is_cuda,cache_enabled=False):
        inp,s,z=host.get_pairformer_output(ifd,N_cycle=n_cycle,inplace_safe=False,chunk_size=None)
    require(len(ifd["_v4_depths"])==n_cycle,"one MSA call per cycle")
    require(z.requires_grad,"no last-cycle trunk gradient")
    return ifd,inp.float(),s.float(),z.float()

