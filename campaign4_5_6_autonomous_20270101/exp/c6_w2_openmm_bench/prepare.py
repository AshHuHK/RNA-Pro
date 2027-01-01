"""Predictions only. Copy the source CIF unchanged or encode W0 in full FP32."""
import csv, json, hashlib, os, io, ast
from pathlib import Path
import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io import pdbx
D=Path(__file__).resolve().parent
TEAM=D.parents[1]
EX=D.parent
required={'hp3_w2_foldbench_v1def':'a9a7e87bc4b4d56ba5ae8633f72d419b02fdb214530040b317824ec8fc9617d9',
 'hp3_w2_foldbench_v2':'4aaeae8f2a6c47c8403815d1261974faa2fcad169d1a64fe78d8f8e4aa12e610',
 'c6_w1_fb_rfm':'fd29b4301e39d5a4cd975ffa568427b4f9a9aaafe75ddff34b80a8fed401328a',
 'lig_w0_v2':'3e6f1cc1d0901d219cab9b6b510d50be2bad467b06b76a83c651f48ff15a1b0c'}
def digest(b):return hashlib.sha256(b).hexdigest()
def put(path,b):
    if path.exists():assert path.read_bytes()==b
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:f.write(b)
def table(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()
def load(p):
    b=p.read_bytes()
    assert digest(b)==pins[p],p
    return b
def add(panel,base,target,seed,source):
    case=f'{panel}_{base}_{target}_{seed}'
    p=Path('inputs')/(case+'.cif')
    b=load(source)
    if panel=='w0':
        with np.load(io.BytesIO(b),allow_pickle=False) as z:b=cif(dict(z))
    put(D/p,b)
    rows.append(dict(case_id=case,panel=panel,base=base,target=target,seed=seed,
                     input=p,input_sha=digest(b),source=source.relative_to(TEAM),source_sha=pins[source]))
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
pins={}
for name,h in required.items():
    folder=EX/name
    b=(folder/'SHA256SUMS').read_bytes()
    assert digest(b)==h
    for line in b.decode().splitlines():
        if line:pins[folder/line[66:]]=line[:64]
rows=[]
for base in ('v2','v1def'):
    for t in range(4,9):
        for seed in range(20270201,20270204):
            tag=f'fb{t:02d}'
            add('rnp',base,tag,seed,EX/f'hp3_w2_foldbench_{base}'/'results'/tag/str(seed)/'raw.cif')
mon=EX/'c6_w1_fb_rfm'
lookup={r['name']:r['id'].upper() for r in csv.DictReader(io.StringIO(load(mon/'declared.tsv').decode()),delimiter='\t') if r['name']}
assert set(lookup)=={f'fb{i:02d}' for i in range(1,10)}
for tag,k in sorted(lookup.items()):
    for seed in range(20270301,20270304):
        add('monomer','v2',k,seed,mon/'results'/tag/str(seed)/'raw.cif')
old=EX/'hp3_w1_dev/w0_integration.py'
pins[old]='d8030cfeeaca9927440886d342ad40b64455622552562d1cf90d5b70a6c97d61'
func,=[x for x in ast.parse(load(old)).body if isinstance(x,ast.FunctionDef) and x.name=='cif']
exec(compile(ast.Module(body=[func],type_ignores=[]),str(old),'exec'))
rank=[]
for key in '7E9I 7EOI 7TD7 8Q6N 8U5J 9BZC 8D28 8KHH'.split():
    folder=EX/'lig_w0_v2/results'/key
    vals=[]
    for seed in range(20270101,20270104):
        path=folder/str(seed)/'L0/raw_conf.json'
        score=json.loads(load(path))['ranking_score']
        assert np.isfinite(score)
        vals.append((score,seed,path))
    for i,(score,seed,path) in enumerate(sorted(vals,key=lambda r:(-r[0],r[1])),1):
        rank.append(dict(target=key,seed=seed,ranking_score=score,rank=i,conf_sha=pins[path]))
        if i==1:add('w0','v2',key,seed,path.parent/'raw.npz')
assert len(rows)==len({r['case_id'] for r in rows})==65
put(D/'w0_rank.tsv',table(rank))
put(D/'inputs.tsv',table(rows))
print('Input ledger pinned',len(rows))
