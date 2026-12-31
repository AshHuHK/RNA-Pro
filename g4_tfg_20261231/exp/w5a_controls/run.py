"""B-only GPU 1 driver. No reference labels or selection data."""
import sys,os,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parents[1];A=T/'exp/w5a_static_enum'
B=T/'audits/b03_panel_audit';S=A/'src';JOB=D/sys.argv[1]
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1' and JOB.parent==D and JOB.name.isalnum() and JOB.name.startswith('gpu')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def guard():
    assert sha(B/'host05.py')=='ea301facfa6628e050d70da6ba8c4e81f8a592f800b2dbc7ec4bd83a454adfc4'
    assert sha(S/'SHA256SUMS')=='9fa4d324e98fc2759ed49ad0f4837748c2f4f9a1f3b976391c72f5e3ffd81c64'
    assert sha(D/'jobs.json')=='4eca471c8a5bb638c76419df3d71342a40ff3031d8e6b9ea5d1dbcc1c29bf11f'
    for f in (S/'SHA256SUMS',D/'locked.sha256'):
        for row in f.read_text().splitlines():
            h,k=row.split('  ',1);assert sha(f.parent/k)==h
    assert not (D/'SHA256SUMS').exists()
guard()
pin=sha(D/'locked.sha256'); plan=read(D/'jobs.json');expected=read(D/'check.json')
access=set()
allowed={B/'runlist_Post21.tsv',T/'audits/b06_p0_and_kernel_audit/ccd.json',T/'exp/w1b_g4_v2/src/ccd_targets.json'}
allowed.update(A/'results'/k/'20261239'/(e+'_tape.npz') for k in plan for e in ('RNA','K2'))
def checkopen(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(T) or p.is_relative_to(D):return
    assert not (args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT)),p
    if p.suffix in ('.py','.pyc','.sh') or p.is_relative_to(S):return
    if p not in allowed:raise PermissionError(p)
    access.add(p)
sys.addaudithook(checkopen)
sys.path.insert(0,str(B))
import host05 as h
sys.path.insert(0,str(S))
import engine as w
from guides_c import build_c
import torch,numpy as np
assert w.HERE==S and w.TEAM==T and w.load_host is h.load_host and torch.cuda.device_count()==1
class Record:
    def __init__(self,g):self.g=g;self.logs=g.logs;self.trace=[]
    def __call__(self,y,t):
        f=self.g(y,t);self.trace.append(f.detach().clone());return f

@torch.no_grad()
def run():
    w.check_stop()
    seed=w.FIRST
    assert seed==20261239 and set(plan)==set(w.sequences()) and len(plan)==12
    net,state,info=w.initialize(JOB)
    checks=[];done={}
    def group(k,entity,branches):
        w.check_stop();guard();assert sha(D/'locked.sha256')==pin
        folder=D/'results'/k/str(seed)
        ctx=w.capture_entity(net,k,seed,entity,folder)
        kw,atoms,data,z,a,seq=ctx
        base={key:x.cuda() for key,x in h.core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,seed).items()}
        ext=w.extend(base,2,seed)
        for e,q in [('RNA',base),('K2',ext)]:
            tp=A/'results'/k/str(seed)/(e+'_tape.npz')
            prev=w.read_tape(tp)
            assert prev.keys()==q.keys() and all(h.identical(q[c],prev[c]) for c in q)
            assert w.save_tape(folder/tp.name,q)==sha(tp)==expected['tapes'][k][e]
        tape=base if entity=='RNA' else ext
        assert h.identical(tape['schedule'],kw['noise_schedule']) and tape['eps0'].shape==(1,len(atoms),3)
        for slot in branches:
            w.check_stop();q=plan[k][slot];out=folder/slot
            assert (slot=='RNA')==(not q)==(entity=='RNA')
            if q:
                assert len(q) in (2,3) and len(set(i for row in q for i in row))==4*len(q)
                assert all(len(row)==4 and all(0<=i<len(seq) and seq[i]=='G' for i in row) for row in q)
            arm='CoordTwoStage' if q else 'NoForceV2'
            b=.12 if q else 0.
            if not w.complete(out):
                out.mkdir(exist_ok=True)
                force=Record(build_c(a,seq,q,(),arm)) if q else None
                meta=dict(data,slot=slot,rings=q,arm=arm,eff_amp=b,budget=b,src_sha=sha(S/'SHA256SUMS'),
                      methods_sha=pin,tape_sha=expected['tapes'][k][entity],rna_tape_sha=expected['tapes'][k]['RNA'],oracle=False)
                print('START',k,slot,flush=True)
                w.paired(net,ctx,tape,force,meta,out)
            assert w.complete(out)
            m=read(out/'meta.json')
            assert (m['slot'],m['methods_sha'],m['tape_sha'],m['rings'],m['arm'])==(slot,pin,expected['tapes'][k][entity],q,arm)
            assert m['updates']==200 and m['vjps']==(66 if q else 0) and m['tail_slots']==40
            if slot=='X1':
                assert all(sha(out/f)==v for f,v in expected['replicas'][k].items())
                print('CROSS',k,'RNA ions raw polished 66 forces identical',flush=True)
            done[str(out.relative_to(D))]=sha(out/'SHA256SUMS')
        assert w.verify(net,state)==4092
        checks.append([k,entity,branches,4092])
        print('GROUP',len(done),'/61',k,entity,flush=True)
    for k in ['8K7W_A','8U5R_A']:group(k,'K2',['X1'])
    for k in sorted(plan):
        group(k,'RNA',['RNA'])
        other=sorted(set(plan[k])-{'RNA','X1'})
        if other:group(k,'K2',other)
    assert access==allowed and len(done)==61
    guard()
    w.write(JOB/'verified.json',dict(inventory=done,verified_after=w.verify(net,state),groups=checks,
              external_data={str(p.relative_to(T)):sha(p) for p in sorted(access)},methods_sha=pin))
    w.seal(JOB)
    print('COMPLETE',len(done),'runs',len(checks),'weight checks',flush=True)
if __name__=='__main__':run()
