"""Determinism test on one preselected W0 development example, no labels."""
import os,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
TEAM=D.parents[1]
assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and os.environ['LAYERNORM_TYPE']=='torch'
sys.path[:0]=[str(D/'pkg_hpolish_rna'),str(TEAM/'audits/lig_w0_triage/runtime/pb')]
import torch,numpy as np
from hpolish_rna import polish_bytes
from hpolish_rna.polish import encode_json
from hpolish_rna.cif_io import parse_cif
assert torch.cuda.device_count()==1
print(torch.cuda.get_device_name(0),torch.__version__)
for mode,version in [('v4_allh','v4_a'),('v31','v31')]:
    root=D/'integration'/version/'v2/7EOI/20270101'
    data=(root/'raw.cif').read_bytes()
    out=[]
    for i in range(2):
        assert not any((TEAM/q).exists() for q in ('STOP','PAUSE'))
        buf,r=polish_bytes(data,mode=mode,pb='on',device='cuda')
        print(mode,i,r['status'],r.get('error'),r['reasons'],len(r.get('stages',[])),torch.cuda.max_memory_allocated())
        assert r['status']=='accepted' and len(r['stages'])==3 and torch.cuda.max_memory_allocated()>0
        out.append((buf,encode_json(r)))
    assert out[0]==out[1]
    (D/(mode+'_gpu.cif')).write_bytes(out[0][0])
    (D/(mode+'_gpu.json')).write_bytes(out[0][1])
    cpu=parse_cif((root/'polished.cif').read_bytes()).xyz
    gpu=parse_cif(out[0][0]).xyz
    print(mode,'cuda_exact_twice',hashlib.sha256(out[0][0]).hexdigest(),'cpu_vs_cuda_max_A',float(abs(cpu-gpu).max()))
