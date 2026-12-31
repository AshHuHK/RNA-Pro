"""Sequence-only v1-default input and deterministic RNA-prefix noise."""
from pathlib import Path
import csv
from host_v2 import *
OUT=Path(__file__).resolve().parent
TEAM=OUT.parents[2]
NEG={'9L6X_B','8K30_A','6XJQ_A','2HW8_B','1I6U_C','6D12_C','1YKV_B','2D6F_E','1J2B_C','3AM1_B','3ADD_C','4L81_A','4OQU_A'}
RUN=TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
W3=TEAM/'audits/b18_w2_w3_audit/w3_sequences.tsv'
def sequences():
    assert file_sha(RUN)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
    assert file_sha(W3)=='638f0926d7aaea93ff0c2d8effa5c747e7e1f2bfe557607d28504c3022571600'
    seqs={}
    for path in (RUN,W3):
        with path.open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                n=r['id']
                assert (path==W3)==(n in NEG)
                assert hashlib.sha256(r['sequence'].encode()).hexdigest()==r['sha256']
                assert n not in seqs
                seqs[n]=r['sequence']
    assert len(seqs)==25 and len(NEG)==len({seqs[k] for k in NEG})==13 and NEG<=seqs.keys()
    return seqs
def write(p,obj):
    p.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False)+'\n')

def capture_z(net,desc,seed):
    zs=[]
    orig=net.get_pairformer_output
    def keep(*args,**kwargs):
        result=orig(*args,**kwargs)
        zs.append(result[2].clone())
        return result
    with patch.object(net,'get_pairformer_output',keep):
        kw,atoms,meta=capture(net,desc,seed)
    assert len(zs)==1 and zs[0].shape[-1]==128 and zs[0].dtype==torch.float32
    return kw,atoms,meta,zs[0]

def save_xyz(p,x,kw,atoms,n=None):
    tok=kw['input_feature_dict']['atom_to_token_idx'].cpu().numpy().astype('int64')[:n]
    pred=x[:,:n].cpu().numpy()
    np.savez(p,xyz=pred,atom_name=atoms.atom_name[:n],token=tok,res_id=atoms.res_id[:n],
             res_name=atoms.res_name[:n],chain_id=atoms.chain_id[:n])


def read_tape(p):
    with np.load(p,allow_pickle=False) as t:
        return {k:torch.from_numpy(v).cuda() for k,v in t.items()}

def extend(base,count,seed):
    gen=torch.Generator(device='cuda').manual_seed(seed+100000)
    t=base.copy()
    for k in ('eps0','eps'):
        v=t[k]
        q=torch.randn((*v.shape[:-2],2,3),device='cuda',generator=gen)
        t[k]=torch.cat((v,q[...,:count,:]),dim=-2)
    return t

def check_stop():
    if (TEAM/'STOP').exists() or (TEAM/'PAUSE').exists(): raise SystemExit(3)

def seal(folder):
    with (folder/'SHA256SUMS').open('x') as h:
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS':print(file_sha(p),p.name,sep='  ',file=h)

def complete(folder):
    if not (folder/'SHA256SUMS').exists():return False
    files={'meta.json','step_stats.json','tail.json','raw.npz','polished.npz','raw_conf.json','polished_conf.json'}
    if not folder.name.startswith('RNA_'): files.update({'raw_ions.npz','polished_ions.npz'})
    lines=(folder/'SHA256SUMS').read_text().splitlines()
    assert len(lines)==len(files) and {z.split('  ',1)[1] for z in lines}==files
    assert {p.name for p in folder.iterdir()}==files|{'SHA256SUMS'}
    for line in lines:
        digest,path=line.split('  ',1)
        assert file_sha(folder/path)==digest
    return True

