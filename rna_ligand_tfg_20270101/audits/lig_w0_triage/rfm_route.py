"""CPU-only synthetic test of architecture, no training files, model loads, or target sequences."""
import hashlib,os,sys,ast
from contextlib import nullcontext
from pathlib import Path
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
R=D.parents[2]
w=R/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222/train_rfmcofold_omni_scratch.py'
src=R/'RFMcoFold_K1234_training_unified_v4_20261203/src'
sys.path.insert(0,str(src))
import torch
from torch import nn
from torch.nn import functional as F
from rfmcofold.model import RFMcoFold,ModelConfig
from rfmcofold.features import compose_features
from rfmcofold.model_state import State
from rfmcofold.model_blocks import fourier as fourier_feat
from rfmcofold.layout import make_layout,Layout
for f in [w,*[src/'rfmcofold'/(q+'.py') for q in ['layout','features','model','model_blocks','model_state']]]:
    print(hashlib.sha256(f.read_bytes()).hexdigest(),f)
code=w.read_text()
nodes=ast.parse(code).body
cls={'_OrientedResConv2d','UnifiedOriented18LWHead','RFMcoFoldOmniScratch','sym_prob_from_logits'}
constants={'LW_TO_IDX','ORIENTED_18_LW','_TRANSPOSE_NAMES','TRANSPOSE_18_IDX'}
selected=[]
for v in nodes:
    if isinstance(v,(ast.FunctionDef,ast.ClassDef)) and v.name in cls:selected.append(v)
    if isinstance(v,ast.Assign) and isinstance(v.targets[0],ast.Name) and v.targets[0].id in constants:selected.append(v)
assert len(selected)==8
exec(compile(ast.Module(body=selected,type_ignores=[]),str(w),'exec'))
assert not torch.cuda.is_initialized()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(431)
net=RFMcoFoldOmniScratch(use_trunk_film=False,grad_ckpt=False).cpu().eval()
seq='ACGGAUACGUCAUCAUGGUCACAU'
def inputs(s):
    layout=make_layout([dict(id='A',sequence=s)],torch.device('cpu'))
    values,masks=compose_features(layout,{},feature_dir=None,require_embedding=False)
    assert not any(x.any() for x in masks.values())
    return layout,values,masks
def run(inp):
    p,s,l,c=net.forward_recycled(*inp,ctx_id=0,depth=2,run_lw=True)
    q=sym_prob_from_logits(p,s,inp[0].domain)
    assert all(x.isfinite().all() and x.dtype==torch.float32 for x in [p,s,l,c,q])
    assert torch.equal(l,l.transpose(0,1).index_select(-1,net.lw_head.t_perm))
    return p,s,l,c,q
x=inputs(seq)
with torch.no_grad():
    a=run(x)
    for v in x[1].values():v.normal_()
    b=run(x)
    assert all(torch.equal(q,t) for q,t in zip(a,b))
    c=run(inputs('U'+seq[1:]))
    print('random init; all external masks false',sum(p.numel() for p in net.parameters()),[tuple(t.shape) for t in a])
    print('input perturbation under mask max',max(float((q-t).abs().max()) for q,t in zip(a,b)))
    print('base perturbation max',float((a[2]-c[2]).abs().max()))
    assert not torch.equal(a[2],c[2])
a=run(inputs(seq))
loss=a[0].square().mean()+a[2].square().mean()
loss.backward()
assert net.net.nt_embed.weight.grad.norm()>0 and net.lw_head.proj_lw18.weight.grad.norm()>0
assert not net.net.emb_proj.weight.grad.any()
assert not torch.cuda.is_initialized()
print('backward nt_embed LW18 >0, external emb_proj=0; no optimization')
