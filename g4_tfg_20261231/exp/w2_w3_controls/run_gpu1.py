"""Independent execution root. Each program runs in its own FP32 process and verifies Gate 0."""
from pathlib import Path
import os,sys,hashlib,json,csv,time
from collections import defaultdict
from oof_js import D,TEAM,OOF,OOF_PIN,SRC_PIN,SEQ_PIN,A17,SEL,SEED,sha,read,selected
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='1'
MODE,LABEL=sys.argv[1:]
assert MODE in ('oracle','oof','negative') and LABEL.startswith(MODE) and LABEL.isalnum()
B3=TEAM/'audits/b03_panel_audit'
B18=TEAM/'audits/b18_w2_w3_audit'
SRC=A17/'src'
FROZEN=TEAM/'exp/w1b_g4_v2/results'
ORACLE=B3/'oracle_decoys.json'
NEG=B18/'w3_sequences.tsv'
ROOT=D/MODE
S='CoordTwoStage';Z='NoForceV2'
ALLOWED={B3/'runlist_Post21.tsv',TEAM/'audits/b06_p0_and_kernel_audit/ccd.json',
         TEAM/'exp/w1b_g4_v2/src/ccd_targets.json',SRC/'SHA256SUMS',SRC/'guides_oof.log',SRC/'select_test.log',
         A17/'SHA256SUMS',D/'locked.sha256',D/'approved.json'}
if MODE=='oof':ALLOWED.update((OOF,SEL,D/'all_oof_js.json'))
if MODE=='oracle':ALLOWED.add(ORACLE)
if MODE=='negative':ALLOWED.add(NEG)
external=set()
def on_open(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(TEAM):return
    if p.is_relative_to(D/'runtime') or p.is_relative_to(D/LABEL) or p.is_relative_to(ROOT):return
    if p.suffix in ('.py','.pyc','.sh'):return
    if p in ALLOWED or (MODE=='oof' and p.is_relative_to(FROZEN) and p.name=='K2_tape.npz' and p.parent.name==str(SEED)) or (
            MODE=='oracle' and p.is_relative_to(A17/'family')):
        external.add(str(p.relative_to(TEAM)));return
    raise PermissionError(str(p))
sys.addaudithook(on_open)
def guard():
    if (TEAM/'STOP').exists() or (TEAM/'PAUSE').exists():raise SystemExit(3)
    assert not (D/'SHA256SUMS').exists() and sha(SRC/'SHA256SUMS')==SRC_PIN
    pin=read(D/'approved.json')
    assert sha(A17/'SHA256SUMS')==pin['master'] and sha(D/'locked.sha256')==pin['methods']
    for line in (D/'locked.sha256').read_text().splitlines():
        h,p=line.split('  ',1);assert sha(D/p)==h,p
    assert sha(B3/'host05.py')=='ea301facfa6628e050d70da6ba8c4e81f8a592f800b2dbc7ec4bd83a454adfc4'
    if MODE=='oof':
        assert sha(SEL)==pin['selection'] and sha(OOF)==OOF_PIN
        assert sha(D/'all_oof_js.json')=='cf2896286367b1eaa0abf1c2f3ff8a76b4442d60feb4ed7039585ff0f56ab3de'
    if MODE=='oracle':assert sha(ORACLE)=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
    if MODE=='negative':assert sha(NEG)=='638f0926d7aaea93ff0c2d8effa5c747e7e1f2bfe557607d28504c3022571600'
guard()
sys.path.insert(0,str(B3))
import host05 as h
sys.path.insert(0,str(SRC))
import engine as w
import loop_c
import torch,numpy as np
from guides_oof import build_oof
assert torch.cuda.device_count()==1 and w.load_host is h.load_host and w.TEAM==TEAM and w.HERE==SRC and w.replay is loop_c.replay

def audit_sentinel():
    rel=Path('8U5R_A/20261234/K2_CoordTwoStage')
    a,b=A17/'family'/rel,ROOT/rel
    assert w.complete(a) and w.complete(b)
    result={}
    for name in ('raw.npz','polished.npz','raw_ions.npz','polished_ions.npz','raw_conf.json','polished_conf.json','tail.json','step_stats.json'):
        assert (a/name).read_bytes()==(b/name).read_bytes(),name
        result[name]=sha(b/name)
    def physics(p):
        r=read(p/'forces.json')
        for u in r:u.pop('force_s',None)
        assert len(r)==66
        return r
    assert physics(a)==physics(b)
    print('CROSS 8U5R_A matched bytes, 66 VJP and 40 tail frames',flush=True)
    return result
def grid():
    if MODE=='oof':
        plan=selected()
        frozen={(r['id'],r['slot']):r for r in read(D/'all_oof_js.json')}
        assert len(plan)==read(D/'approved.json')['n_picked']
        groups=defaultdict(list)
        for (k,n),v in sorted(plan.items()):
            assert frozen[k,n]==dict(id=k,slot=n,**v)
            for tag in ('Jrev','Jswap'):groups[k].append((n,tag,v[tag]))
        for k,l in groups.items():yield k,SEED,l
    elif MODE=='oracle':
        q=read(ORACLE)
        for k in ('8U5R_A','8Q4O'):
            for s in range(20261234,20261237):
                tags=['Jrev','Jswap']
                if (k,s)==('8U5R_A',20261234):tags.insert(0,'Q')
                yield k,s,[(0,j,q[k][j]) for j in tags]
    else:
        with NEG.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
        assert len(rows)==len(set(r['sequence'] for r in rows))==13
        for row in rows:
            assert hashlib.sha256(row['sequence'].encode()).hexdigest()==row['sha256']
            yield row['id'],SEED,row['sequence']
def verify_sample(out,k,s,e,arm,tape_pin):
    assert w.complete(out)
    m=read(out/'meta.json')
    assert (m['name'],m['seed'],m['entity'],m['arm'])==(k,s,e,arm)
    assert m['tape_sha']==tape_pin and m['tail_slots']==40 and m['updates']==200
    assert m['vjps']==(0 if arm==Z else 66)
    if arm==Z:assert m['max_force_grad_dx']==[0.,0.,0.]
    else:assert min(m['max_force_grad_dx'])>0
    return dict(arm=arm,sha=sha(out/'SHA256SUMS'),path=str(out.relative_to(D)))
def guide(net,k,s,items):
    root=ROOT/k/str(s)
    ctx=w.capture_entity(net,k,s,'K2',root)
    kw,atoms,data,z,a,seq=ctx
    origin=(FROZEN if MODE=='oof' else A17/'family')/k/str(s)
    tp=origin/'K2_tape.npz';tape=w.read_tape(tp);pin=sha(tp)
    assert h.identical(tape['schedule'],kw['noise_schedule']) and tape['eps0'].shape==(1,len(atoms),3)
    # Recreate the RNA noise independently from the atom count and the shared noise schedule.
    rna={t:v.cuda() for t,v in h.core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,s).items()}
    regenerated=w.extend(rna,2,s)
    assert tape.keys()==regenerated.keys() and all(w.identical(tape[t],regenerated[t]) for t in tape)
    assert w.save_tape(root/tp.name,tape)==pin
    receipts=[]
    for n,tag,Q in items:
        w.check_stop()
        arm=S if tag=='Q' else tag+'_'+S
        parent=root/('slot'+str(n)) if n else root
        out=parent/('K2_'+arm)
        if not w.complete(out):
            out.mkdir(parents=True,exist_ok=True)
            m=dict(data,tape_sha=pin,arm=arm,rings=Q,eff_amp=.12,budget=.12,src_sha=SRC_PIN,
                oracle=MODE=='oracle',decoy=tag,methods=sha(D/'locked.sha256'))
            if MODE=='oof':
                m.update(oof_sha=OOF_PIN,slot=n,selection_sha=sha(SEL),decoy_manifest=sha(D/'all_oof_js.json'))
            else:m.update(hint_sha=sha(ORACLE),rna_tape_sha=sha(origin/'RNA_tape.npz'))
            force=build_oof(a,seq,Q)
            w.paired(net,ctx,tape,force,m,out)
            del force
        receipts.append(verify_sample(out,k,s,'K2',arm,pin))
        if tag=='Q':audit_sentinel()
    assert sha(tp)==pin
    return receipts
def negative(net,k,s,seq):
    root=ROOT/k/str(s);root.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for e in ('RNA','K2'):
        w.check_stop()
        desc=h.describe(k,seq)
        if e=='K2':desc['sequences'].append({'ion':{'ion':'K','count':2}})
        ip=root/(e+'_input.json')
        if not ip.exists():w.write(ip,[desc])
        assert read(ip)==[desc]
        net.configs.input_json_path=str(ip)
        kw,atoms,data,z=w.capture_z(net,desc,s)
        a=w.topology(kw,atoms,seq)
        assert a.n_ions==(2 if e=='K2' else 0) and all(x.upper()=='K' for x in atoms.element[a.n_rna:])
        if e=='RNA':
            base=w.tape_for(kw,s);tape=base
            atom_meta={f:np.array(getattr(atoms,f)) for f in ('res_id','res_name','chain_id','atom_name')}
        else:
            assert all(np.array_equal(getattr(atoms,t)[:a.n_rna],v) for t,v in atom_meta.items())
            tape=w.extend(base,2,s)
            assert all(w.identical(tape[t][...,:-2,:],base[t]) for t in ('eps0','eps'))
        assert w.identical(tape['schedule'],kw['noise_schedule'])
        pin=w.save_tape(root/(e+'_tape.npz'),tape)
        out=root/(e+'_'+Z)
        if not w.complete(out):
            out.mkdir(exist_ok=True)
            meta=dict(data,name=k,seed=s,entity=e,arm=Z,oracle=False,eff_amp=0.,budget=0.,src_sha=SRC_PIN,
                seq_sha=hashlib.sha256(seq.encode()).hexdigest(),tape_sha=pin,rna_tape_sha=sha(root/'RNA_tape.npz'),
                methods=sha(D/'locked.sha256'))
            w.paired(net,(kw,atoms,data,z,a,seq),tape,None,meta,out)
        receipts.append(verify_sample(out,k,s,e,Z,pin))
        del kw,atoms,data,z,a,tape
    return receipts
@torch.no_grad()
def main():
    start=time.monotonic()
    guard();assert w.guard(SRC)==SRC_PIN
    groups=list(grid())
    path=D/LABEL
    net,state,info=w.initialize(path)
    assert info['verified_before']==4092
    results=[]
    for k,s,items in groups:
        guard()
        rows=(negative if MODE=='negative' else guide)(net,k,s,items)
        count=w.verify(net,state);assert count==4092
        results.append(dict(name=k,seed=s,verified=count,samples=rows))
    n=sum(len(r['samples']) for r in results)
    assert n==dict(oracle=13,negative=26,oof=2*read(D/'approved.json')['n_picked'])[MODE]
    guard();assert w.guard(SRC)==SRC_PIN
    receipt=audit_sentinel() if MODE=='oracle' else None
    w.write(path/'verified.json',dict(verified_after=w.verify(net,state),sentinel=receipt,queue=MODE,trajectories=n,
        methods=sha(D/'locked.sha256'),groups=results,external=sorted(external),elapsed_s=time.monotonic()-start))
    w.seal(path)
    print('COMPLETE',LABEL,n,flush=True)
if __name__=='__main__':main()
