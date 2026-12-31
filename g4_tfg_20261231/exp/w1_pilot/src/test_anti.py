"""Run with cpu.sh using only the two specified Phase 0 Native samples."""
from pathlib import Path
import os, json, hashlib
import numpy as np
import torch
import v3_tfg_core as core
from antitrap import build_anti

assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
core.lock_fp32_deterministic()
root = Path(__file__).resolve().parents[2]/'p0_native_post21'
for name in ['batchA/8Q4O','batchB/8TNS']:
    file = root/name/'20261231/native.npz'
    with np.load(file,allow_pickle=False) as z:
        x = torch.from_numpy(z['xyz'])
        tok = torch.as_tensor(z['token'],dtype=torch.long)
        atoms = z['atom_name'].astype(str)
        c1 = torch.from_numpy(np.flatnonzero(atoms=="C1'"))
        seq = ''.join(z['res_name'][c1.numpy()].astype(str))
        lookup = {(int(i),a):k for k,(i,a) in enumerate(zip(tok,atoms))}
        links = torch.tensor([[lookup[i,"O3'"],lookup[i+1,'P']] for i in range(len(seq)-1)])
        topo = core.AtomTopology(tok,torch.zeros(len(seq),dtype=torch.long),links,c1,atoms)
    guide = build_anti(topo,seq,x,.25)
    force = guide(x,15.)
    assert guide.pairs and torch.equal(force,guide(x,15.))
    assert guide.budget_vec.tolist()==[.25]
    json.dumps(guide.logs,allow_nan=False)
    print(name,hashlib.sha256(file.read_bytes()).hexdigest(),len(guide.pairs),guide.pairs)

# Synthetic 5-token test, one end-to-end AU. Other candidates excluded by sequence separation.
names = ["C1'","N6","N1","C1'","C1'","C1'","C1'","O4","N3"]
topo = core.AtomTopology(torch.tensor([0,0,0,1,2,3,4,4,4]),torch.zeros(5,dtype=torch.long),
                         torch.empty(0,2,dtype=torch.long),torch.tensor([0,3,4,5,6]),names)
x = torch.zeros(1,9,3)
x[0,6:,0] = torch.tensor([10.,3.,3.])
g = build_anti(topo,'AAAAU',x,.14)
assert g.pairs == [[0,4]]
f,_ = g.repulsion(x,10.)
assert f[0,0,0] == -4 and f[0,6,0] == 4 and f.sum() == 0
for d in [14.,18.]:
    x[0,6,0] = d
    assert g.repulsion(x,10.)[0].count_nonzero() == 0
x[0,6,0] = 10.
x[0,8,0] = 9.
empty = build_anti(topo,'AAAAU',x,.25)
assert not empty.pairs and empty.repulsion(x,10.)[0].count_nonzero() == 0
assert g.pairs == [[0,4]]
print('PASS FP32 CPU, frozen selection, sign, boundary, empty')
