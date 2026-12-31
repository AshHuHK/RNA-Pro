"""Single paired CPU-only constructor timing. Does not run predictions."""
import os,sys,time,json,random
from pathlib import Path
from unittest.mock import patch
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path[:0]=['/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3',str(Path(__file__).resolve().parents[3]/'work_v3_multimodal_tfg_20261225/shared_engine')]
import numpy as np
import torch
from v3_tfg_core import lock_fp32_deterministic
lock_fp32_deterministic()
from configs.configs_base import configs
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from protenix.config.config import parse_configs
from protenix.model.protenix import Protenix
from protenix.model.modules import primitives
from protenix.model.triangular import layers
cfg=parse_configs({**configs,'data':data_configs,**inference_configs},arg_str='--model_name protenix_base_default_v0.5.0',fill_required_with_null=True)
cfg.model.N_cycle=10
cfg.sample_diffusion.N_step, cfg.sample_diffusion.N_sample = 200,1
cfg.enable_tf32=cfg.enable_efficient_fusion=cfg.use_msa=cfg.use_template=cfg.use_rna_msa=False
cfg.triangle_attention=cfg.triangle_multiplicative='torch'
cfg.dtype='fp32'
def build():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    start=time.perf_counter()
    m=Protenix(cfg)
    dt=time.perf_counter()-start
    assert all(p.dtype==torch.float32 and p.device.type=='cpu' for p in m.parameters())
    print('init',dt,flush=True)
    return dt,[(k,tuple(v.shape)) for k,v in m.state_dict().items()]
def skip(*args,**kwargs): pass
with patch.object(primitives,'trunc_normal_init_',skip),patch.object(layers,'trunc_normal_init_',skip):
    fast,keys=build()
regular,keys2=build()
assert keys==keys2 and not torch.cuda.is_initialized()
print(json.dumps(dict(init_fast=fast,init_regular=regular,ratio=regular/fast)))
