"""Create a local GPU1 copy of the shared sampler harness. No edits to its sources."""
import hashlib
from pathlib import Path
p=Path(__file__).resolve().parent; original=p.parent/'lig_w0_v2/src'; a=p.parent/'hp3_w2_foldbench_v2';b=p/'src'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(fn,buf):
    if fn.exists():assert fn.read_bytes()==buf
    else:
        with fn.open('xb') as f:f.write(buf)
def sub(s,k,v):
    assert s.count(k)==1,k
    return s.replace(k,v)
sig='368dc17e11a62321e40c6a08851378820192988f1351d404697ccbf66bedccd9'
assert sha(original/'SHA256SUMS')==sig
for ln in (original/'SHA256SUMS').read_text().splitlines():
    h,n=ln.split('  ');q=original/n;assert sha(q)==h and q.parent==original
    s=q.read_bytes()
    if n in ['host_v1.py','host_v2.py']:
        s=sub(sub(s,b"CUDA_VISIBLE_DEVICES='0'",b"CUDA_VISIBLE_DEVICES='1'"),b'gpu0.sh',b'gpu1.sh')
    write(b/n,s)
write(b/'SHA256SUMS',''.join(sha(q)+'  '+q.name+'\n' for q in sorted(b.glob('*.py'))).encode())
q=a/'run_foldbench.py';assert sha(q)=='c4f15dd9793d20d4dab11105382996ed7e903a673d457af1accbfd5165e9f6f0'
s=sub(q.read_text(),"SRC=D.parent/'lig_w0_v2/src'","SRC=D/'src'")
s=sub(s,sig,sha(b/'SHA256SUMS'));s=sub(s,'if not SINGLE:tasks.extend','if SINGLE:tasks.extend')
s=sub(s,"TEAM/'work/a02_preflight/runtime'","D/'runtime'")
s=sub(s,'    seen=[]','''    from protenix.model import utils as sampler_utils
    native_rotation=sampler_utils.uniform_random_rotation
    rotations=[]
    def observe_rot(*args,**kwargs):
        result=native_rotation(*args,**kwargs)
        rotations.append(result.clone())
        return result
    seen=[]''')
s=sub(s,"with patch.object(torch,'randn',observe):xyz=net.sample_diffusion(**kw)",'''with patch.object(torch,'randn',observe),patch.object(sampler_utils,'uniform_random_rotation',observe_rot):
            xyz=net.sample_diffusion(**kw)''')
s=sub(s,'    assert len(seen)==401','''    assert len(rotations)==200 and identical(torch.stack(rotations),tape['rotation'].cpu())
    assert identical(kw['noise_schedule'],tape['schedule'])
    assert len(seen)==401''')
s=sub(s,'native_randn_verified=401','native_randn_verified=401,native_rotations_verified=200')
s=sub(s,'    integrity()\n    JOB.mkdir()',"""    integrity()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and D.name=='hp3_w2_foldbench_v1def' and not (D/'SHA256SUMS').exists()
    JOB.mkdir()""")
compile(s,'run_foldbench.py','exec');write(p/'run_foldbench.py',s.encode())
assert sha(p/'writer.sha256')=='4439aa0e2e14c5555d19a186b4ab99f493f3b212f495585410b08afb9f24222c'
assert sha(p/'foldbench_inputs.json')=='5fe2525059e93836b010f9f6f0099ecc6df68c97ff3252740002ec19d4fe0102'
write(p/'engine.sha256',''.join(sha(p/k)+'  '+k+'\n' for k in ['run_foldbench.py','src/SHA256SUMS','writer.sha256','foldbench_inputs.json','PLAN.md']).encode())
