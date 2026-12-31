"""Secondary no-force comparison only. Keep the original v0.5.0 experiment frozen."""
from pathlib import Path
import sys,os
from contextlib import nullcontext
SRC=Path(__file__).resolve().parent
WAVE=SRC.parent
CHANNEL=SRC.parents[2]
RUNID=sys.argv[1]
assert RUNID.isalnum() and RUNID.startswith('v1run')
JOB=WAVE/RUNID
RESULTS=WAVE/'results'
external=set()
A=CHANNEL/'exp/w6b_v1def_confirm/results'
SENTRY={('7Q48',20261240):'85c277f7f9b4acbfae9516dad24676130512fd98f211e55e0a1e71eb9fccc2bd',
        ('8K30_A',20261231):'b7875c10357f49d7de705c0eafd68e26e2f9eb7cb8cd482bfa92a67fdcd76845'}
TAPES={A/k/str(s)/'K2_tape.npz' for k,s in SENTRY}
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(CHANNEL) or p in TAPES:return
    if any(p.is_relative_to(q) for q in (SRC,JOB,RESULTS,WAVE/'runtime')):return
    if p.suffix in ('.py','.pyc','.sh'):return
    rel=str(p.relative_to(CHANNEL))
    if rel in {'audits/b03_panel_audit/runlist_Post21.tsv','audits/b18_w2_w3_audit/w3_sequences.tsv',
               'audits/b06_p0_and_kernel_audit/ccd.json','exp/w1b_g4_v2/src/ccd_targets.json'}:
        external.add(rel)
        return
    raise PermissionError(p)
sys.addaudithook(audit)
from engine_v2 import *

@torch.no_grad()
def main():
    check_stop()
    src=guard(SRC)
    for module in ('host_v2','roster','confidence_v2','engine_v2','loop_c'):
        assert Path(sys.modules[module].__file__).resolve()==SRC/(module+'.py')
    panel=set(sequences())
    assert len(panel-NEG)==12 and len(NEG)==13
    JOB.mkdir()
    net,state,info=load_host(JOB,1)
    assert info['c_z']==128 and info['params']==368484735 and info['verified_before']==4174
    write(JOB/'host.json',info)
    inventory=[]
    groups=list(SENTRY)+[(k,20261242) for k in sorted(panel-NEG)]
    assert len(groups)==14
    for n,seed in groups:
        sentry=(n,seed) in SENTRY
        root=RESULTS/n/str(seed)
        entities=['K2'] if sentry else ['RNA','K2','LI2']
        for entity in entities:
            check_stop()
            ctx=capture_entity(net,n,seed,entity,root)
            kw,atoms,data,z,a,seq=ctx
            if sentry:
                src_tape=A/n/str(seed)/'K2_tape.npz'
                assert file_sha(src_tape)==SENTRY[n,seed]
                tape=read_tape(src_tape)
                base={k:v.cuda() for k,v in core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,seed).items()}
                generated=extend(base,2,seed)
                assert tape.keys()==generated.keys() and all(identical(tape[k],generated[k]) for k in tape)
                rsha=save_tape(root/'RNA_tape.npz',base)
            elif entity=='RNA':
                base=tape_for(kw,seed)
                tape=base
                prefix={k:getattr(atoms,k).copy() for k in ['atom_name','res_name','res_id','chain_id']}
            else:
                assert all(np.array_equal(v,getattr(atoms,k)[:a.n_rna]) for k,v in prefix.items())
                tape=extend(base,2,seed)
                assert identical(tape['schedule'],kw['noise_schedule'])
                assert all(identical(tape[k][...,:-2,:],base[k]) for k in ('eps0','eps'))
            h=save_tape(root/(entity+'_tape.npz'),tape)
            if entity=='RNA':rsha=h
            if entity=='LI2':assert h==file_sha(root/'K2_tape.npz')
            if sentry:assert h==SENTRY[n,seed]
            out=root/(entity+'_NoForceV2')
            out.mkdir()
            meta=dict(data,arm='NoForceV2',eff_amp=0.,budget=0.,src_sha=src,tape_sha=h,
                      rna_tape_sha=rsha,weights=WEIGHT_SHA,oracle=False)
            paired(net,ctx,tape,None,meta,out)
            assert complete(out) and meta['vjps']==0 and meta['msa_rows']==1 and meta['c_z']==128
            inventory.append(dict(name=n,seed=seed,entity=entity,path=str(out.relative_to(WAVE)),
                                  tape_sha=h,sha=file_sha(out/'SHA256SUMS')))
        assert verify(net,state)==info['verified_before'] and guard(SRC)==src
    assert len(inventory)==38 and len(external)==4
    write(JOB/'verified.json',dict(inventory=inventory,src_sha=src,external_data={p:file_sha(CHANNEL/p)
          for p in sorted(external)},verified_after=verify(net,state)))
    seal(JOB)
    print('COMPLETE',RUNID,len(inventory),flush=True)
if __name__=='__main__':main()
