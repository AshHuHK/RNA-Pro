from pathlib import Path
import sys,os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
PRO=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
sys.path.insert(0,str(PRO))
from configs.configs_base import configs
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from protenix.config.config import parse_configs
NAME='protenix_base_default_v1.0.0'
source=(Path(__file__).resolve().parents[1]/'src/host_v2.py').read_text()
start=source.index('    from configs.configs_model_type')
end=source.index('    seed_all(0)')
import textwrap
out=Path(__file__).parent
desc=out/'dummy.json'
batch=1
exec(textwrap.dedent(source[start:end]))
print(cfg.c_z,cfg.model_name,cfg.skip_amp.to_dict(),cfg.use_msa,cfg.use_rna_msa,cfg.use_template)
