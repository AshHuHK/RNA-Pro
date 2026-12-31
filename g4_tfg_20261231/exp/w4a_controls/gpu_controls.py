"""Run only prelocked Wave 4A B jobs with the GPU 1 host."""
from pathlib import Path
from hashlib import sha256
import os,sys,json,itertools
D=Path(__file__).resolve().parent
T=D.parents[1];S=T/'exp/w4a_scenario_a/src';B=T/'audits/b03_panel_audit';F=T/'exp/w1b_g4_v2'
JOB=D/sys.argv[1]
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1' and JOB.parent==D and JOB.name.isalnum() and JOB.name.startswith('gpu')
assert not (D/'SHA256SUMS').exists()
def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def guard():
    assert sha(B/'host05.py')=='ea301facfa6628e050d70da6ba8c4e81f8a592f800b2dbc7ec4bd83a454adfc4'
    assert sha(S/'SHA256SUMS')=='0fbc6eb4dbf26f8c3451ac783039ca7e0e1b0b840c907c0f637c4d0c32fc82b1'
    for f in [S/'SHA256SUMS',D/'locked.sha256']:
        for line in f.read_text().splitlines():
            h,name=line.split('  ',1);assert h==sha(f.parent/name)
    assert not (D/'SHA256SUMS').exists()
guard()
plan=read(D/'plan.json');pin=sha(D/'locked.sha256')
allowed={B/'runlist_Post21.tsv',T/'audits/b06_p0_and_kernel_audit/ccd.json',F/'src/ccd_targets.json'}
allowed.update(F/'results'/r['id']/str(r['seed'])/(r['entity']+'_tape.npz') for r in plan)
access=set()
def checkopen(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(T):return
    if p.suffix in ('.py','.pyc','.sh') or p.is_relative_to(D) or p.is_relative_to(S):return
    if p not in allowed:raise PermissionError(p)
    access.add(p)
sys.addaudithook(checkopen)
sys.path.insert(0,str(B))
import host05 as h
sys.path.insert(0,str(S))
import engine as w
import torch,numpy as np
from set_guide import SetGuide,canonical,ARMS
assert w.HERE==S and w.TEAM==T and w.load_host is h.load_host and torch.cuda.device_count()==1
def capture(net,k,s,e,root):
    root.mkdir(parents=True,exist_ok=True)
    seq=w.sequences()[k];desc=h.describe(k,seq)
    ion={'K2':'K','LI2':'LI'}[e]
    desc['sequences'].append({'ion':{'ion':ion,'count':2}})
    file=root/(e+'_input.json')
    if not file.exists():w.write(file,[desc])
    assert read(file)==[desc]
    net.configs.input_json_path=str(file)
    kw,atoms,data,z=w.capture_z(net,desc,s);a=w.topology(kw,atoms,seq)
    assert a.n_ions==2 and all(str(x).upper()==ion for x in atoms.element[a.n_rna:])
    data.update(name=k,seed=s,entity=e,seq_sha=sha256(seq.encode()).hexdigest())
    return kw,atoms,data,z,a,seq
def run(net,k,s,e,runs):
    root=D/'results'/k/str(s);ctx=capture(net,k,s,e,root)
    kw,atoms,data,z,a,seq=ctx
    tp=F/'results'/k/str(s)/(e+'_tape.npz')
    tape=w.read_tape(tp)
    fresh={key:t.cuda() for key,t in h.core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,s).items()}
    ext=w.extend(fresh,2,s)
    assert tape.keys()==ext.keys() and all(h.identical(tape[x],ext[x]) for x in tape)
    assert h.identical(tape['schedule'],kw['noise_schedule']) and tape['eps0'].shape==(1,len(atoms),3)
    assert w.save_tape(root/tp.name,tape)==sha(tp)
    done={}
    for r in runs:
        w.check_stop();uid,arm,tag,v=r['uid'],r['arm'],r['tag'],r['S']
        assert (k,s,e)==(r['id'],r['seed'],r['entity']) and r['tape_sha']==sha(tp)
        assert (canonical(seq,v)!=v)==(tag=='replica')
        out=root/uid/(tag+'_'+arm)
        if not w.complete(out):
            out.mkdir(parents=True,exist_ok=True)
            m=dict(data,tape_sha=r['tape_sha'],uid=uid,S_input=v,arm=ARMS[arm],tag=tag,
                   src_sha=sha(S/'SHA256SUMS'),eff_amp=.12,budget=.12,methods_sha=pin)
            guide=SetGuide(a,seq,v,arm)
            w.paired(net,ctx,tape,guide,m,out)
            del guide
        assert w.complete(out)
        m=read(out/'meta.json')
        assert (m['methods_sha'],m['uid'],m['tape_sha'],m['S_input'],m['arm'],m['tag'])==(pin,uid,sha(tp),v,ARMS[arm],tag)
        assert m['updates']==200 and m['vjps']==66 and m['tail_slots']==40 and min(m['max_force_grad_dx'])>0
        logs=read(out/'forces.json')
        assert len(logs)==66 and all(z['hog_active']==(z['t']<25 and arm=='T') for z in logs)
        if tag=='replica':
            expected=read(D/'replica_hashes.json')[uid]
            assert all(sha(out/p)==hv for p,hv in expected.items())
            print('CROSS',uid,'66 per-step force arrays, raw, polished, ions, diagnostics, confidences, step stats and tail byte-identical',flush=True)
        done[str(out.relative_to(D))]=sha(out/'SHA256SUMS')
    return done
@torch.no_grad()
def start():
    w.check_stop()
    net,state,info=w.initialize(JOB)
    done={};validations=[]
    for key,g in itertools.groupby(plan,lambda r:(r['id'],r['seed'],r['entity'])):
        guard();assert pin==sha(D/'locked.sha256')
        done.update(run(net,*key,list(g)))
        assert w.verify(net,state)==4092
        validations.append(key)
        print('GROUP',key,'4092/4092',len(done),'/',len(plan),flush=True)
    assert len(done)==len(plan)==31 and access==allowed
    guard()
    w.write(JOB/'verified.json',dict(inventory=done,verified_after=w.verify(net,state),groups=validations,
              external_data={str(p.relative_to(T)):sha(p) for p in sorted(access)},methods_sha=pin))
    w.seal(JOB)
    print('COMPLETE',len(done),'runs',len(validations),'weight checks',flush=True)
if __name__=='__main__':start()
