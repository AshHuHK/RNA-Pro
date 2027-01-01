"""CPU-only synthetic labels and frozen W0 predictions. No annotation data."""
from pathlib import Path
import csv
import hashlib
import json
import os
import itertools

assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
import numpy as np
import torch
from guide import build

HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[2]
assert TEAM.name=='team_rfm_protenix_g4_tfg_20261231'
w0=TEAM/'exp/lig_w0_v2'
inputs=TEAM/'audits/lig_b43_review/w0_inputs.tsv'
paths={}
def digest(path):
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    paths[str(path.relative_to(TEAM))]=h
    return h
assert digest(inputs)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
seqs={r['id']:r['seq'] for r in csv.DictReader(inputs.open(),delimiter='\t')}
torch.set_num_threads(1)
torch.manual_seed(4501)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.set_float32_matmul_precision('highest')
classes=[''.join(v) for v in itertools.product('ct','WHS','WHS')]

def load(target,arm):
    folder=w0/'results'/target/'20270101'/arm
    m=json.loads((folder/'meta.json').read_bytes())
    digest(folder/'meta.json')
    assert m['raw_sha']==digest(folder/'raw.npz')
    with np.load(folder/'raw.npz',allow_pickle=False) as f:
        x=torch.from_numpy(f['xyz'])
        m.update(atom_name=f['atom_name'],token=f['token'])
    return m,seqs[target],x

def val(f,x):
    q=x.detach().clone().requires_grad_(True)
    y=f(q)
    g,=torch.autograd.grad(y,q)
    assert y.ndim==0 and y.dtype==g.dtype==torch.float32
    assert torch.isfinite(y) and torch.isfinite(g).all()
    return y.detach(),g

def expect_fail(fn):
    try:fn()
    except (TypeError,ValueError,RuntimeError):return
    raise AssertionError('unexpectedly accepted invalid input')

def run(target,arm):
    meta,seq,x=load(target,arm)
    n=meta['n_rna']; ligand_end=n+meta['n_lig']; L=len(seq)
    ri=[0,2,4,7,10,L-1]
    edges=[[i,L-1-i,k] for i,k in enumerate(['cWW','tHS','cSH','cHH','tWH','cWW'])]
    rot,_=torch.linalg.qr(torch.randn((3,3)))
    rot[:,0]*=torch.det(rot).sign()
    shift=torch.tensor([2.75,3.4,-4.3])
    log=[]
    traj={}
    stripped={k:v for k,v in meta.items() if k not in ('token','atom_name')}
    for mode in ('edge','foot','combo','compress'):
        f=build(meta,seq,edges,ri,mode,'cpu')
        act,grad=val(f,x)
        assert grad.abs().max()>0
        traj[mode]=(act,grad)
        assert grad[:,ligand_end:].count_nonzero()==0
        assert grad.sum(dim=(0,1)).abs().max()<5.e-6
        # Reordering the unordered sets and dropping extra atom-map checks must be bitwise equivalent.
        b=build(stripped,seq,edges[::-1],ri[::-1],mode,'cpu')
        assert all(torch.equal(q,p) for q,p in zip(val(b,x),(act,grad)))
        if mode in ('compress','edge'):
            changed=x.clone();changed[:,n:]=float('nan')
            assert all(torch.equal(q,p) for q,p in zip(val(f,changed),(act,grad)))
            assert grad[:,n:].count_nonzero()==0
        if mode in ('foot','combo'):
            assert grad[:,n:ligand_end].abs().max()>0
        if mode=='foot':
            mask=torch.from_numpy(~np.isin(meta['token'][:n],ri))
            assert grad[:,:n][:,mask].count_nonzero()==0
        if mode=='compress':
            assert grad[:,torch.from_numpy(meta['atom_name']!="C1'")].count_nonzero()==0
        bval,bgrad=val(f,x@rot+shift)
        err=(bval-act).abs().item(); eg=(bgrad-grad@rot).abs().max().item()
        assert err<1e-4 and eg<1e-4,(target,mode,err,eg)
        direction=grad/grad.norm()
        h=.01
        fd=(f(x+h*direction)-f(x-h*direction))/(2*h)
        dif=abs(fd.item()-grad.norm().item())
        assert dif<8.e-4+2.e-3*grad.norm().item(),(target,mode,fd,dif)
        assert f(x-.01*direction)<act
        val(f,torch.zeros_like(x))
        val(f,x*1.e-5)
        val(f,100*x)
        expect_fail(lambda:f(x.half()))
        expect_fail(lambda:f(x.repeat(2,1,1)))
        log.append([target,arm,mode,float(act),float(grad.norm()),err,eg,dif])
    for k in (0,1):
        assert torch.allclose(traj['combo'][k],.5*(traj['edge'][k]+traj['foot'][k]),atol=1.e-7,rtol=1.e-6)
    bad_names=meta['atom_name'].copy();bad_names[0]='?'
    def bad(m=meta,a=edges,p=ri,mode='combo'):
        return build(m,seq,a,p,mode,'cpu')
    for tweak in (dict(atom_name=bad_names),dict(n_rna=n+1),dict(seq_sha=''),dict(atoms_sha={'token':'f'})):
        expect_fail(lambda:bad(m={**meta,**tweak}))
    for e in ([],edges*2,[(1,0,'tWH')],[(0,L,'tWH')],[(0,2,'sHH')]):
        expect_fail(lambda:bad(a=e))
    for p in ([],[3,3],[-1]):
        expect_fail(lambda:bad(p=p))
    expect_fail(lambda:bad(mode='none'))
    return log

def all_edges():
    m,seq,x=load('7EOI','L0')
    combos=[]
    for a,b in itertools.product('ACGU',repeat=2):
        i,j=seq.find(a),seq.rfind(b)
        assert 0<=i<j
        combos.extend([(i,j,c) for c in classes])
    assert len(combos)==288
    f=build(m,seq,combos,None,'edge','cpu')
    y,g=val(f,x)
    assert g.abs().max()>0
    print('all directed LW classes and base combinations',len(combos),'finite energy',float(y))
    # Same endpoints with changed faces or sense must change the gradient for a nondegenerate example.
    energy=lambda c: build(m,seq,[(0,len(seq)-1,c)],None,'edge','cpu')
    assert not torch.equal(val(energy('cHS'),x)[1],val(energy('cSH'),x)[1])
    assert not torch.equal(val(energy('cWW'),x)[1],val(energy('tWW'),x)[1])
    # A translated ligand should feel a restoring force towards footprint residues.
    f=build(m,seq,None,[1,2,3],'foot','cpu')
    z=x.clone();z[:,m['n_rna']:,0]+=100
    assert val(f,z)[1][:,m['n_rna']:,0].sum()>0
    # Generic compression ignores both annotations and all non-C1′ atoms.
    assert torch.equal(build(m,seq,None,None,'compress','cpu')(x),build(m,seq,combos,[0],'compress','cpu')(x))

if __name__=='__main__':
    print('torch',torch.__version__,'cpu only')
    all_edges()
    log=[r for t in ('7EOI','8D28','8KHH') for a in ('L0','L0_MG2') for r in run(t,a)]
    assert len(log)==24
    print('n',len(log),'max energy rotation+translation error',max(r[5] for r in log),
          'max gradient covariance error',max(r[6] for r in log),
          'max central derivative error',max(r[7] for r in log))
    with (HERE/'unit.tsv').open('x') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['target','arm','mode','synthetic_energy','grad_norm','invariance_error','grad_covariance_error','directional_error'])
        w.writerows(log)
    with (HERE/'inputs.sha256').open('x') as f:
        for k,v in sorted(paths.items()):print(v,k,sep='  ',file=f)
    print('PASS')
