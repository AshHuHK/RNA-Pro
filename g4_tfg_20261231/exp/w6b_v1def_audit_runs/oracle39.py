"""Oracle only. Requires completed independent NoForceV2 jobs for all inputs."""
import json,os,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1];S=D/'src';A=T/'exp/w6b_v1def_confirm';OUT=D/'oracle'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1' and sys.argv[1].startswith('oracleRun') and sys.argv[1].isalnum()
JOB=D/sys.argv[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_files():
    assert not (D/'SHA256SUMS').exists()
    for f in [D/'oracle.sha256',S/'SHA256SUMS']:
        for row in f.read_text().splitlines():
            h,k=row.split('  ',1);assert sha(f.parent/k)==h,k
def root(n,s):return (D if s==20261242 else A)/'results'/n/str(s)
def read(p):return json.loads(p.read_bytes())
check_files()
assert read(D/'v1run1/verified.json')['verified_after']==4174
graphs=read(D/'graphs.json');assert set(graphs)=={'8EYU_A','8F0N_A'}
seeds=(20261240,20261241,20261242)
pin=sha(D/'oracle.sha256')
used=set()
allowed={T/'audits/b03_panel_audit/runlist_Post21.tsv',T/'audits/b18_w2_w3_audit/w3_sequences.tsv',
         T/'audits/b06_p0_and_kernel_audit/ccd.json',T/'exp/w1b_g4_v2/src/ccd_targets.json'}
for k in graphs:
    for s in seeds:
        allowed.update(root(k,s)/x for x in ['K2_tape.npz','RNA_tape.npz','K2_input.json'])
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(T):return
    if any(p.is_relative_to(q) for q in (OUT,JOB,D/'runtime')):return
    assert not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT),p
    if p in allowed:
        used.add(p);return
    if p.suffix in ('.py','.pyc') or p.is_relative_to(S) or p in {D/'oracle.sha256',D/'gpu1.sh',D/'graphs.json'}:return
    raise PermissionError(p)
sys.addaudithook(audit)
sys.path.insert(0,str(S))
import engine_v2 as w
from guides_c import build_c
import numpy as np,torch
class Trace:
    def __init__(self,guide,out):
        self.guide=guide;self.logs=guide.logs;self.steps=[];self.out=out
    def __call__(self,y,t):
        f=self.guide(y,t)
        self.steps.append(f.detach().clone())
        if len(self.steps)==66:
            np.save(self.out/'force.npy',torch.stack(self.steps).cpu().numpy(),allow_pickle=False)
        return f
@torch.no_grad()
def run():
    w.check_stop()
    assert w.HERE==S and w.TEAM==T and w.NAME=='protenix_base_default_v1.0.0'
    assert torch.cuda.device_count()==1
    for mod in ('host_v2','loop_c','roster','confidence_v2','engine_v2'):assert Path(sys.modules[mod].__file__)==S/(mod+'.py')
    JOB.mkdir()
    src=w.guard(S)
    net,state,info=w.load_host(JOB,1)
    assert info['params']==368484735 and info['verified_before']==4174
    w.write(JOB/'host.json',info)
    records=[]
    for n in sorted(graphs):
        for seed in seeds:
            w.check_stop()
            folder=OUT/n/str(seed)
            ctx=w.capture_entity(net,n,seed,'K2',folder)
            kw,atoms,data,z,a,seq=ctx
            assert sha(folder/'K2_input.json')==sha(root(n,seed)/'K2_input.json')
            base={k:v.cuda() for k,v in w.core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,seed).items()}
            ext=w.extend(base,2,seed)
            for kind,generated in [('RNA',base),('K2',ext)]:
                p=root(n,seed)/(kind+'_tape.npz')
                r=w.read_tape(p)
                assert r.keys()==generated.keys() and all(w.identical(r[j],generated[j]) for j in r)
                assert w.save_tape(folder/p.name,r)==sha(p)
                if kind=='RNA':rsha=sha(p)
                else:tape=r;fullsha=sha(p)
            for slot in ['Q','Jrev','Jswap']:
                w.check_stop()
                q=graphs[n][slot]
                assert len(q) in (2,3) and len(set(sum(q,[])))==4*len(q)
                assert all(len(r)==4 and all(0<=j<len(seq) and seq[j]=='G' for j in r) for r in q)
                out=folder/slot;out.mkdir()
                g=Trace(build_c(a,seq,q,(),'CoordTwoStage'),out)
                meta=dict(data,arm='CoordTwoStage',slot=slot,eff_amp=.12,budget=.12,rings=q,src_sha=src,
                          methods_sha=pin,tape_sha=fullsha,rna_tape_sha=rsha,weights=w.WEIGHT_SHA,oracle=True)
                print('ORACLE',n,seed,slot,flush=True)
                w.paired(net,ctx,tape,g,meta,out)
                assert len(g.steps)==meta['vjps']==66 and meta['updates']==200 and meta['tail_slots']==40
                assert min(meta['max_force_grad_dx'])>0. and meta['oracle']
                w.guard(out)
                records.append(dict(name=n,seed=seed,slot=slot,tape_sha=fullsha,path=str(out.relative_to(D)),sha=sha(out/'SHA256SUMS')))
            assert w.verify(net,state)==4174 and w.guard(S)==src and sha(D/'oracle.sha256')==pin
    assert len(records)==18 and used==allowed,(used-allowed,allowed-used)
    w.write(JOB/'verified.json',dict(inventory=records,methods_sha=pin,src_sha=src,verified_after=w.verify(net,state),
                                  external_data={str(p.relative_to(T)):sha(p) for p in sorted(used)}))
    w.seal(JOB)
    print('COMPLETE',JOB.name,len(records))
if __name__=='__main__':run()
