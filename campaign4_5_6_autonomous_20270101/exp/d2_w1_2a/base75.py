"""Shared CPU-only execution and table helpers."""
from pathlib import Path
import hashlib, csv, io, json, os, sys, math, collections, itertools, time
import numpy as np
import torch as t
D=Path(__file__).resolve().parent
T=D.parents[1]; A=D.parent/'d2_a72_audit'; B=T/'audits/d2_b73_review'; P=D.parent/'if4_w1_p0'
sys.path.append(str(P))
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
t.set_num_threads(1)
t.set_default_dtype(t.float32)
t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
t.backends.cuda.enable_flash_sdp(False)
t.backends.cuda.enable_mem_efficient_sdp(False)
t.backends.cuda.enable_math_sdp(True)
def guard():
    assert not any((T/s).exists() for s in ('STOP','PAUSE'))
    assert not (D/'SHA256SUMS').exists()
def sha(p):
    with (D/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def number(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'big')
def gen(*parts):
    return t.Generator(device='cpu').manual_seed(number(*parts))
def rows(p):
    with (D/p).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def dump(p,rows):
    values=list(rows);assert values
    with (D/p).open('x') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in values for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(values)
def jsave(p,data):
    with (D/p).open('x') as f:json.dump(data,f,indent=1,sort_keys=True,allow_nan=False);f.write('\n')
def save(p,**data):
    with (D/p).open('xb') as f:np.savez(f,**{k:v.detach().contiguous().numpy() if isinstance(v,t.Tensor) else v for k,v in data.items()})
def fetch(p):
    with np.load(D/p,allow_pickle=False) as z:return {k:t.from_numpy(z[k]) for k in z.files}
def verify(p):
    for line in (D/p).read_text().splitlines():
        h,q=line.split('  ',1);assert sha(q)==h,q
def chunks(n,b=32):
    for i in range(0,n,b):yield slice(i,min(n,i+b))
def cd(x,y):
    return t.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist')
def rms(x):
    return x.square().sum(-1).mean(-1).sqrt()
def cpuinfo():
    print(t.__version__,np.__version__,sys.version,t.get_num_threads(),t.are_deterministic_algorithms_enabled())

