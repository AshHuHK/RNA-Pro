import os,sys,hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
import torch as t
t.set_default_dtype(t.float32)
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
t.backends.cuda.enable_flash_sdp(False)
t.backends.cuda.enable_mem_efficient_sdp(False)
t.backends.cuda.enable_math_sdp(True)
D=Path(__file__).resolve().parent
def check():
    assert not (D/'SHA256SUMS').exists()
    assert not any((D.parents[1]/s).exists() for s in ['STOP','PAUSE'])
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(manifest):
    for line in (D/manifest).read_text().splitlines():
        sha,p=line.split('  ',1);assert digest(D/p)==sha,p
def seed64(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(parts).encode()).digest()[:8],'big')
def sampling(*parts):return t.Generator(device='cpu').manual_seed(seed64(*parts))
def magnitude(v):return v.square().sum(-1).mean(-1).sqrt()
