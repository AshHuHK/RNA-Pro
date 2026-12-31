"""A2 routing only, after predictions and simulated counts are independently frozen."""
from pathlib import Path
import hashlib,os,sys,json
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
root=Path(__file__).resolve().parents[1]
files=[root/'inputs_rfm/rfm_sets_locked.json',root/'inputs_a1/m.json']
out=root/'inputs_a2'
opened={}
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.is_relative_to(out):return
    if p not in files:raise PermissionError(p)
sys.addaudithook(audit)
def read(p):
    b=p.read_bytes()
    opened[str(p.relative_to(root))]=hashlib.sha256(b).hexdigest()
    return json.loads(b)
rfm=read(files[0])['targets']
m=read(files[1])
assert m.keys()==rfm.keys() and len(m)==12 and sum(m.values())==34
r1={};r2={}
for k,v in rfm.items():
    assert m[k] in (2,3)
    if k=='8FYH':
        assert v['status']=='no_fold'
        r1[k]=r2[k]=None
    else:
        r1[k]=v['Top'+str(m[k]*4)]
        r2[k]=v['Slot1']
        assert len(r1[k])==4*m[k] and len(r2[k])==8
        for S in [r1[k],r2[k]]:assert sorted(set(S))==S
out.mkdir()
manifest=[]
for name,obj in [('A2_RFM_m',r1),('A2_RFM_Slot1',r2),('inputs',opened)]:
    p=out/(name+'.json')
    with p.open('x') as f: print(json.dumps(obj,sort_keys=True),file=f)
    manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name)
with (out/'SHA256SUMS').open('x') as f:print(*manifest,sep='\n',file=f)
print('A2 locked',opened,manifest)
