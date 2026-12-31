"""Empirical v1 force composition. Static diagnostics, no inference or VJP."""
import os,sys,hashlib,json,csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
EXP=D.parents[1]
sys.path[:0]=[str(EXP/'w1_pilot/src'),str(EXP/'w1_g4_tfg')]
import kernels, safe7
import v3_tfg_core as core
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
def validate(path):
    for line in (path/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert hashlib.sha256((path/f).read_bytes()).hexdigest()==h
def read(path):
    return json.loads(path.read_text())

rows=[]
for path in sorted((EXP/'w1_pilot/results').glob('*/20261231/Arm2_G4Dir_b*/')):
    validate(path)
    log=read(path/'forces.json')
    m=read(path/'meta.json')
    assert len(log)==34
    with np.load(path/'raw.npz',allow_pickle=False) as data:
        x=torch.from_numpy(data['xyz']).requires_grad_(True)
        tokens=data['token']
        seq=''.join(v for k,v in sorted(dict(zip(tokens,data['res_name'])).items()))
        atoms=SimpleNamespace(**{k:data[k].tolist() for k in ('atom_name','res_name','chain_id')})
    a=safe7.topology(dict(input_feature_dict=dict(atom_to_token_idx=torch.from_numpy(tokens)),s_inputs=torch.zeros(1)),atoms,seq)
    guide=kernels.build_guide(a,seq,m['rings'],m['stems'],m['arm'])
    costs,_=guide.energies(x)
    keys=['hog','plan','pore','stack']
    gradients=[]
    for name in keys:
        grad=-torch.autograd.grad(costs[name],x,retain_graph=True)[0]
        gradients.append(grad/core.batch_rms(grad).clamp_min(.001))
    hog=gradients[0]
    aux=sum(gradients[1:])
    total=hog+aux
    high=[q for q in log if q['t']>60]
    main=[q for q in log if 6<=q['t']<=60]
    assert len(main)>0 and all(abs(q['budget'][0]-m['budget'])<1e-6 for q in main)
    row=dict(id=m['name'],b=m['budget'],mid_gain=.16*m['budget'],mid_steps=len(main),early_steps=len(high),
             terms=len(log[0]['terms']),total_vjp=len(log),
             raw_static_pre_projection_hog_aux_cos=float(torch.nn.functional.cosine_similarity(hog.flatten(),aux.flatten(),dim=0)),
             raw_static_pre_projection_hog_fraction=float((hog*total).sum()/total.square().sum()),
             raw_static_pre_projection_aux_fraction=float((aux*total).sum()/total.square().sum()),
             raw_static_norm_sum=float(core.batch_rms(total)))
    print(row)
    rows.append(row)
with (D/'v1_check.tsv').open('w') as h:
    w=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
