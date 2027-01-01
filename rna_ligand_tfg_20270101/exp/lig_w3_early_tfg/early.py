"""ORACLE WINDOW CLOSURE DIAGNOSTIC. Frozen W1 labels, matched shuffles, W0 tapes."""
import ast,hashlib,csv,json,os,sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
D=Path(__file__).resolve().parent
TEAM=D.parents[1];W=D.parent/'lig_w0_v2';SRC=W/'src'
INPUT=TEAM/'audits/lig_b43_review/w0_inputs.tsv'
INPUT_SHA='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
LABEL=D/'block_labels.json'
JOB=D/sys.argv[1]
assert JOB.name.isalnum() and JOB.name.startswith('gpu') and JOB.parent==D
FIRST=20270101;DIM=256;RATE=.10
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.pdb','.cif','.mmcif','.ent','.parquet') and not p.name=='components.cif':raise PermissionError(p)
    if not p.is_relative_to(TEAM):return
    if p in (INPUT,LABEL,D/'early.py',D/'loop_matched.py',D/'energy/guide.py',D/'engine.sha256',W/'SHA256SUMS'):return
    if any(p.is_relative_to(t) for t in (JOB,SRC,TEAM/'work/a02_preflight/runtime')):return
    if p.is_relative_to(W/'results') and p.parent.name=='L0':return
    if p.is_relative_to(D/'poses/v2') and p.parent.name in ('Diag_EarlyMid_Oracle_2D','Diag_EarlyMid_J_2D_shuf'):return
    raise PermissionError(p)
sys.addaudithook(audit)
sys.path.insert(0,str(SRC))
import host_v2 as H
sys.modules['trajectory_host']=H
from host_v2 import *
from loop_matched import replay
from protenix.data.core import ccd
from confidence import native_confidence
from energy.guide import build
assert Path(H.__file__).resolve()==SRC/'host_v2.py'
assert Path(sys.modules['energy.guide'].__file__).resolve()==D/'energy/guide.py'
assert Path(sys.modules['loop_matched'].__file__).resolve()==D/'loop_matched.py'
assert Path(sys.modules['confidence'].__file__).resolve()==SRC/'confidence.py'
assert file_sha(SRC/'run_lig.py')=='01001de74ad9cf92734b8ee02acf1b7097e09ec1bfadd26dd66a13f4ef5aa818'
f=SRC/'run_lig.py'
wanted='write seal guard check_stop digest features cap layout save_tape trace_hash NullForce zero_gate checks'.split()
units=[n for n in ast.parse(f.read_text().replace('200 if full else 66','200 if full else 140').replace('force.calls==66','force.calls==140').replace('range(94,160)','range(20,160)')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
assert [n.name for n in units]==wanted
exec(compile(ast.Module(body=units,type_ignores=[]),str(f),'exec'))
def load(p):return json.loads(p.read_bytes())
def integrity():
    for line in (D/'engine.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        assert file_sha((D/p).resolve())==h
    assert guard(SRC)=='368dc17e11a62321e40c6a08851378820192988f1351d404697ccbf66bedccd9'
    assert file_sha(INPUT)==INPUT_SHA and file_sha(LABEL)=='73eec6e340ac5453f4fac1d414d97edb51de0a1b2bd4d8f26b5f57d48f0ec2da'
    assert file_sha(W/'SHA256SUMS')=='3e6f1cc1d0901d219cab9b6b510d50be2bad467b06b76a83c651f48ff15a1b0c'

def arms(label):
    yield 'Diag_EarlyMid_Oracle_2D','edge',label['true_edges'],[]
    yield 'Diag_EarlyMid_J_2D_shuf','edge',label['shuf_edges'],[]


class Force:
    def __init__(self,g,r,mode,inactive):
        self.inactive=inactive
        self.g=g;self.r=r;self.mode=mode;self.trace=[]
    def __call__(self,y,t):
        with torch.enable_grad():
            x=y.detach().requires_grad_(True)
            e=self.g(x)
            grad,=torch.autograd.grad(e,x)
        assert e.dtype==grad.dtype==torch.float32
        norm=core.batch_rms(grad)
        f=-grad/norm.clamp_min(1.e-9)[:,None,None]
        if len(self.trace)+20 in self.inactive:f=torch.zeros_like(f)
        self.trace.append(torch.stack([e.detach(),norm[0],core.batch_rms(f)[0],grad[:,self.r:].abs().max()]))
        return f

@torch.no_grad()
def main():
    check_stop();integrity()
    JOB.mkdir()
    manifest={str(Path(n)):h for h,n in (q.split('  ',1) for q in (W/'SHA256SUMS').read_text().splitlines())}
    ccddict=dict(checks())
    rows={r['id']:r for r in csv.DictReader(INPUT.open(),delimiter='\t')}
    labels=load(LABEL)
    order=['7EOI','8D28','8KHH']
    assert sorted(labels)==sorted(order)
    net,state,info=load_host(JOB,1)
    assert info['params']==464442431 and info['verified_before']==4174
    assert info['c_z']==DIM and info['steps']==200 and info['cycles']==10
    write(JOB/'host.json',dict(**info,ccd=ccddict,input_sha=INPUT_SHA,src_sha=guard(SRC),
               labels_sha=file_sha(LABEL),diagnostic='ORACLE WINDOW CLOSURE DIAGNOSTIC',rate=RATE))
    passed=False;inventory=[]
    for name in order:
        seq=rows[name]['seq'];lig=rows[name]['ccd']
        for seed in range(FIRST,FIRST+(1 if name=="7EOI" else 3)):
            check_stop();integrity()
            base=W/'results'/name/str(seed)/'L0'
            assert guard(base)==manifest[str((base/'SHA256SUMS').relative_to(W))]
            orig=load(base/'meta.json')
            desc=describe('rna_ligand',seq)
            desc['sequences'].append({'ligand':{'ligand':'CCD_'+lig,'count':1}})
            assert [desc]==load(base/'input.json')
            ip=JOB/(name+'_'+str(seed)+'.json')
            write(ip,[desc])
            assert file_sha(ip)==orig['input_sha']
            kw,atoms,meta,z=cap(net,desc,seed,ip)
            arr,extra=layout(kw,atoms,seq,lig,0)
            assert all(v==orig[k] for k,v in extra.items())
            ft=features(kw['input_feature_dict'])
            assert ft==load(base/'features.json')
            with np.load(base/'tape.npz',allow_pickle=False) as f:
                tape={k:torch.from_numpy(f[k]).cuda() for k in f}
            rebuilt=tape_for(kw,seed)
            assert set(tape)==set(rebuilt) and all(identical(tape[k],rebuilt[k]) for k in tape)
            assert file_sha(base/'tape.npz')==orig['tape_sha']
            if not passed:
                assert name=='7EOI' and seed==FIRST
                native,hs=zero_gate(net,state,info,kw,orig.copy(),JOB/'gate0',tape,False)
                with np.load(base/'raw.npz',allow_pickle=False) as q:assert identical(native,torch.from_numpy(q['xyz']).cuda())
                assert hs==load(base/'steps.json')
                assert file_sha(JOB/'gate0/tape.npz')==orig['tape_sha']
                print('GATE 0 exact vs W0, 200/200 inputs',flush=True)
                passed=True
            if name=="7EOI":
                del kw,atoms,z,tape,rebuilt,native
                continue
            totals=[]
            for arm,mode,edges,pocket in arms(labels[name]):
                check_stop()
                assert passed and file_sha(LABEL)==load(JOB/'host.json')['labels_sha']
                dest=D/'poses/v2'/name/str(seed)/arm
                if (dest/'meta.json').exists():
                    result=load(dest/'meta.json')
                    assert result['diag_sha']==file_sha(D/'engine.sha256') and result['tape_sha']==orig['tape_sha']
                    assert result['features_sha']==orig['features_sha'] and result['host_run'].startswith('gpu')
                    for f,k in [('raw.npz','raw_sha'),('steps.json','log_sha'),('trace.json','trace_sha'),('raw_conf.json','conf_sha')]:
                        assert file_sha(dest/f)==result[k]
                    totals.append(sum(x['actual_rms'] for x in load(dest/'steps.json')['steps']))
                    inventory.append(dict(target=name,seed=seed,arm=arm,sha=file_sha(dest/'meta.json')))
                    print('REUSED',name,seed,arm,flush=True)
                    continue
                dest.mkdir(parents=True,exist_ok=True)
                assert not list(dest.iterdir())
                guide=build(dict(orig,**arr),seq,edges,pocket,mode,'cuda')
                inactive=[]
                if arm!='Diag_EarlyMid_Oracle_2D':
                    schedule=load(dest.parent/'Diag_EarlyMid_Oracle_2D/steps.json')['steps']
                    inactive=[q['i'] for q in schedule if q['actual_rms']==0.]
                force=Force(guide,orig['n_rna'],mode,inactive)
                trace=[]
                print('BEGIN',name,seed,arm,flush=True)
                seed_all(seed)
                start=tick()
                coords,log=replay(kw,tape,force=force,trace=trace,eff_amp=RATE)
                elapsed=tick()-start
                assert log['vjps']==len(force.trace)==140 and log['updates']==len(trace)==200
                assert coords.dtype==torch.float32 and torch.isfinite(coords).all()
                requests=[q['requested_rms'] for q in log['steps']]
                actual=[q['actual_rms'] for q in log['steps']]
                print('ZERO VJP',name,seed,arm,[(q['i'],q['t']) for q in log['steps'] if q['vjp_rms']==0],sum(actual)/sum(requests),flush=True)
                assert all(0<=a<=b*1.00001 for a,b in zip(actual,requests)) and [q['i'] for q in log['steps']]==list(range(20,160))
                totals.append(sum(actual))
                hashes=trace_hash(trace)
                assert hashes[:21]==load(base/'steps.json')[:21]
                stats=torch.stack(force.trace)
                assert torch.isfinite(stats).all() and (stats[:,1]>=0).all()
                if mode!='foot':assert not bool(stats[:,3].any())
                assert features(kw['input_feature_dict'])==ft
                assert all(identical(tape[k],rebuilt[k]) for k in tape)
                write(dest/'trace.json',hashes)
                write(dest/'steps.json',dict(**log,guide_fields=['energy','raw_grad_rms','force_rms','max_ligand_dEdx'],
                     inactive_from_oracle=inactive,guide=stats.tolist(),mode=mode,edges=edges,pocket=pocket))
                np.savez(dest/'raw.npz',xyz=coords.cpu().numpy(),**arr)
                write(dest/'raw_conf.json',native_confidence(net,kw,z,coords))
                result={k:orig[k] for k in ('atoms','n_rna','n_lig','n_mg','model','nucleotide_count','features_sha',
                         'input_sha','atom_order_sha','atoms_sha','tape_sha','weights','seq_sha','ccd')}
                result.update(diagnostic='ORACLE WINDOW CLOSURE DIAGNOSTIC',name=name,seed=seed,arm=arm,mode=mode,
                       raw_sha=file_sha(dest/'raw.npz'),conf_sha=file_sha(dest/'raw_conf.json'),
                       label_sha=file_sha(LABEL),diag_sha=file_sha(D/'engine.sha256'),elapsed_s=elapsed,
                       trace_sha=file_sha(dest/'trace.json'),log_sha=file_sha(dest/'steps.json'),
                       rate=RATE,updates=200,vjps=140,gates_sha=file_sha(JOB/'gate0/SHA256SUMS'),
                       w0_path=str(base.relative_to(W)),host_run=JOB.name)
                write(dest/'meta.json',result)
                inventory.append(dict(target=name,seed=seed,arm=arm,sha=file_sha(dest/'meta.json')))
                print('DONE',len(inventory),name,seed,arm,round(elapsed,3),orig['tape_sha'][:12],flush=True)
                del trace,force,guide
            assert len(totals)==2 and max(totals)/min(totals)<=1.1 and min(totals)/max(totals)>=.90
            print('DOSE PASS',name,seed,totals,flush=True)
            assert verify(net,state)==4174
            del kw,atoms,z,tape,rebuilt
    assert len(inventory)==12
    integrity()
    write(JOB/'verified.json',dict(inventory=inventory,verified_after=verify(net,state)))
    seal(JOB)
    print('COMPLETE',len(inventory),flush=True)

if __name__=='__main__':main()
