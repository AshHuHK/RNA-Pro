"""Extra device repeatability only. No inference, no re-selection."""
import os,json,hashlib,time,sys
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and __debug__
import torch,numpy as np,gemmi
D=Path(__file__).resolve().parent;T=D.parents[1]
assert torch.cuda.device_count()==1
from hpolish_rna import polish_bytes
from hpolish_rna.polish import encode_json
sha=lambda v:hashlib.sha256(v).hexdigest()
def xyz(v):
    z=gemmi.cif.read_string(v).sole_block().get_mmcif_category('_atom_site.')
    return np.column_stack([np.array(z['Cartn_'+key],np.float32) for key in 'xyz'])
def verify(q,h):assert sha(q.read_bytes())==h
pk=T/'exp/hp3_w1_dev/pkg_hpolish_rna'
verify(pk/'SHA256SUMS','b4ee718a02dc7bb677c6bbb5479a36952b4ba9304fe321cb803ec83c7926d82e')
for row in (pk/'SHA256SUMS').read_text().splitlines():
    h,p=row.split('  ',1);verify(pk/p,h)
pins={Path(p).name:h for h,p in [line.split('  ',1) for line in (D/'protocol.sha256').read_text().splitlines()]}
graph=D/'inputs/graphs.json';verify(graph,pins[graph.name])
print(torch.cuda.get_device_name(),torch.__version__,flush=True)
data=[]
for slug in ['p0101','p0032']:
    for mode in ['v4_allh','v31']:
        name=slug+'.cif';path=D/'inputs'/name;verify(path,pins[name])
        inp=path.read_bytes();cpu=(D/'pred'/mode/name).read_bytes()
        earlier=None
        for ix in [0,1]:
            assert not any((T/f).exists() for f in ('STOP','PAUSE')) and not (D/'SHA256SUMS').exists()
            output,a=polish_bytes(inp,mode=mode,device='cuda',pb='on',probe='off',ccd_path=graph)
            assert not a.get('error') and a['after']['safe'] and a['status']=='accepted',a.get('error') or a['reasons']
            receipt=encode_json(a)
            if earlier:assert earlier==(output,receipt)
            earlier=output,receipt
        out=D/'gpu'/mode;out.mkdir(parents=True,exist_ok=True)
        for f,v in [(out/name,output),(out/(slug+'.json'),receipt)]:
            if f.exists():assert f.read_bytes()==v
            else:
                with f.open('xb') as stream:stream.write(v)
        row=dict(slug=slug,mode=mode,repeat_exact=True,output=sha(output),audit=sha(receipt),cpu_equal=output==cpu,
            max_component_A=float(np.max(np.abs(xyz(output)-xyz(cpu)))),cpu_sha=sha(cpu),gpu=torch.cuda.get_device_name())
        data.append(row);print(row,flush=True)
with (D/'gpu.json').open('x') as h:json.dump(data,h,sort_keys=True)
