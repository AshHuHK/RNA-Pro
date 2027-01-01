"""Sequence/CCD-only L0 v2 confirm predictions. No score or reference access."""
import ast,hashlib,csv,json,os,sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
D=Path(__file__).resolve().parent
TEAM=D.parents[1];W=D.parent/'lig_w0_v2';SRC=W/'src'
INPUT=D/'xray_confirm_inputs.tsv'
INPUT_SHA='1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec'
RESULTS=D/'results'
JOB=D/sys.argv[1]
assert JOB.name.isalnum() and JOB.name.startswith('gpu') and JOB.parent==D
FIRST=20270121;DIM=256
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.pdb','.cif','.mmcif','.ent','.parquet') and not p.name=='components.cif':raise PermissionError(p)
    if not p.is_relative_to(TEAM):return
    if p in (INPUT,D/'run_xray.py',D/'input_xray.py',D/'layout_xray.py',D/'engine.sha256'):return
    if any(p.is_relative_to(t) for t in (JOB,SRC,TEAM/'work/a02_preflight/runtime')):return
    if p.is_relative_to(RESULTS):return
    raise PermissionError(p)
sys.addaudithook(audit)
sys.path.insert(0,str(SRC))
import host_v2 as H
sys.modules['trajectory_host']=H
from host_v2 import *
from loop_c import replay
from protenix.data.core import ccd
from confidence import native_confidence
from input_xray import describe_xray
from layout_xray import layout_xray
assert Path(H.__file__).resolve()==SRC/'host_v2.py'
assert Path(sys.modules['loop_c'].__file__).resolve()==SRC/'loop_c.py'
assert Path(sys.modules['confidence'].__file__).resolve()==SRC/'confidence.py'
assert file_sha(SRC/'run_lig.py')=='01001de74ad9cf92734b8ee02acf1b7097e09ec1bfadd26dd66a13f4ef5aa818'
f=SRC/'run_lig.py'
wanted='write seal guard check_stop digest features cap layout save_tape trace_hash NullForce zero_gate checks'.split()
units=[n for n in ast.parse(f.read_bytes()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
assert [n.name for n in units]==wanted
exec(compile(ast.Module(body=units,type_ignores=[]),str(f),'exec'))
def load(p):return json.loads(p.read_bytes())
def integrity():
    for line in (D/'engine.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        assert file_sha((D/p).resolve())==h
    assert guard(SRC)=='368dc17e11a62321e40c6a08851378820192988f1351d404697ccbf66bedccd9'
    assert file_sha(INPUT)==INPUT_SHA

@torch.no_grad()
def main():
    check_stop();integrity()
    JOB.mkdir()
    RESULTS.mkdir(exist_ok=True)
    rows=list(csv.DictReader(INPUT.open(),delimiter='\t'))
    assert len(rows)==len({q['id'] for q in rows}) in range(1,7)
    ccddict=dict(checks())
    net,state,info=load_host(JOB,1)
    assert info['params']==464442431 and info['verified_before']==4174
    assert info['c_z']==DIM and info['steps']==200 and info['cycles']==10
    write(JOB/'host.json',dict(**info,ccd=ccddict,input_sha=INPUT_SHA,src_sha=guard(SRC)))
    inventory=[]
    for i,q in enumerate(rows):
        name,seq,lig=q['id'],q['seq'].replace(',',''),q['ccd']
        for seed in range(FIRST,FIRST+3):
            check_stop();integrity()
            sent=i==0 and seed==FIRST
            dest=RESULTS/name/str(seed)/'L0'
            dest.mkdir(parents=True)
            desc=describe_xray(q)
            ip=dest/'input.json'
            write(ip,[desc])
            kw,atoms,meta,z=cap(net,desc,seed,ip)
            arr,extra=layout_xray(kw,atoms,q)
            ft=features(kw['input_feature_dict'])
            write(dest/'features.json',ft)
            tape=tape_for(kw,seed)
            h=save_tape(dest/'tape.npz',tape)
            meta.update(extra,name=name,seed=seed,arm='L0',nucleotide_count=len(seq),model=NAME,
                 input_sha=file_sha(ip),features_sha=file_sha(dest/'features.json'),
                 ccd=lig,roster_sha=INPUT_SHA,ccd_sha=ccddict,src_sha=guard(SRC),weights=WEIGHT_SHA,
                 shared_prefix_tape_sha=h,seq_sha=hashlib.sha256(seq.encode()).hexdigest())
            print('START',name,seed,meta['atoms'],meta['n_lig'],flush=True)
            if sent:
                assert name==rows[0]['id']
                expected,hs=zero_gate(net,state,info,kw,meta.copy(),JOB/'gate0',tape,False)
                assert file_sha(JOB/'gate0/tape.npz')==h
            trace=[]
            start=tick()
            xyz,log=replay(kw,tape,trace=trace)
            elapsed=tick()-start
            assert log['updates']==len(trace)==200 and log['vjps']==0 and not log['steps']
            assert xyz.shape==(1,len(atoms),3) and xyz.dtype==torch.float32 and torch.isfinite(xyz).all()
            hashes=trace_hash(trace)
            if sent:assert identical(xyz,expected) and hs==hashes
            write(dest/'steps.json',hashes)
            np.savez(dest/'raw.npz',xyz=xyz.cpu().numpy(),**arr)
            write(dest/'raw_conf.json',native_confidence(net,kw,z,xyz))
            assert features(kw['input_feature_dict'])==ft and save_tape(dest/'tape.npz',tape)==h
            meta.update(log,tape_sha=h,elapsed_s=elapsed,atom_order_sha=hashlib.sha256(json.dumps(
                meta['atoms_sha'],sort_keys=True).encode()).hexdigest(),raw_sha=file_sha(dest/'raw.npz'),
                conf_sha=file_sha(dest/'raw_conf.json'),trace_sha=file_sha(dest/'steps.json'))
            write(dest/'meta.json',meta)
            seal(dest)
            inventory.append(dict(name=name,seed=seed,arm='L0',path=str(dest.relative_to(D)),sha=guard(dest),
                 raw_sha=meta['raw_sha'],conf_sha=meta['conf_sha'],features_sha=meta['features_sha'],
                 tape_sha=h,trace_sha=meta['trace_sha']))
            assert verify(net,state)==4174
            print('DONE',name,seed,round(elapsed,3),h[:12],flush=True)
            del trace,z,kw,tape,atoms
    integrity()
    assert len(inventory)==3*len(rows)
    write(JOB/'verified.json',dict(inventory=inventory,verified_after=verify(net,state)))
    seal(JOB)
    print('COMPLETE',len(inventory),flush=True)
if __name__=='__main__':main()
