"""Rerun sequence-only CPU model and require exact parity with §49 reserve probability arrays."""
from pathlib import Path
import os,sys,hashlib,csv,json
X=Path(__file__).resolve().parent;T=X.parents[1]
W=T/'exp/lig_w1_rfm_pure21';F=W/'frozen';P=W/'blind_preds_w0'
C=T/'exp/lig_w2_confirm_v1def';inputfile=C/'confirm_inputs.tsv'
sys.path.insert(0,str(W/'decisions'))
from predict import run_once,Pure,torch,np,LW,REV,sha,verify,load,deny_network
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha(inputfile)=='84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'
assert sha(F/'SHA256SUMS')=='7f1d3d77d082651c75fc0c99e60385ea07c475412ab3743745585c8ab64a743e'
assert sha(P/'SHA256SUMS')=='a9cd6a88449b3e5f79bc95fb62d66a1efffae397ff78708149f5bd5616c6e6c2'
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    f=Path(os.path.abspath(os.fsdecode(args[0])))
    if f.is_relative_to(T) and not (f.is_relative_to(W/'src') or f.is_relative_to(P/'extension') or f.is_relative_to(X/'runtime') or f in (F/'model.pt',F/'criteria.json',F/'SHA256SUMS',P/'SHA256SUMS',inputfile,X/'rfm_map_check.json')):raise PermissionError(f)
sys.addaudithook(audit);deny_network()
c=load(F/'criteria.json')
assert c['mode']=='seq' and verify(W/'src')==c['src'] and sha(F/'model.pt')==c['model_sha']
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
net=Pure().eval();net.load_state_dict(torch.load(F/'model.pt',map_location='cpu',weights_only=True),strict=True)
items=[]
for r in csv.DictReader(inputfile.open(),delimiter='\t'):
    name,seq=r['id'],r['seq'];n=len(seq)
    p=run_once(net,False,dict(id='redacted',seq=[seq]),torch.zeros(n,n))
    file=P/'extension'/(name+'.npz')
    assert sha(file)+'  extension/'+file.name in (P/'SHA256SUMS').read_text().splitlines()
    with np.load(file,allow_pickle=False) as d:
        assert d['seq_sha']==hashlib.sha256(seq.encode()).hexdigest() and d['model_sha']==c['model_sha']
        assert d['lw18'].tobytes()==p.tobytes() and d['cww'].tobytes()==p[:,:,0].tobytes() and d['nc17'].tobytes()==p[:,:,1:].tobytes()
        assert d['classes'].tolist()==LW and d['reverse'].tolist()==REV
    items.append(dict(id=name,length=n,filename=file.name,sha=sha(file),bit_equal=True))
assert len(items)==4
with (X/'rfm_map_check.json').open('x') as f:json.dump(items,f,sort_keys=True)
print(items)
