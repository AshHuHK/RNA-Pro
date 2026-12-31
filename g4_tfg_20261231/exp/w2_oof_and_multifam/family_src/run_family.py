"""Wave 2B only. The OOF process and its selector never import this module."""
from pathlib import Path
import sys
FAMILY_SRC=Path(__file__).resolve().parent
W=FAMILY_SRC.parent
sys.path.insert(0,str(W/'src'))
from engine import *
from guides_c import build_c
TARGETS=('8U5R_A','8Q4O')
SEEDS_NEW=(20261234,20261235,20261236)
ARM='CoordTwoStage'
ORACLE_SHA='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'

def locked():
    p=W/'selection'
    guard(p)
    validated=json.loads((p/'selections_locked.json').read_text())
    assert len(validated['targets'])==12 and validated['seed']==20261231
    assert all(len(v['selected'])==3 for v in validated['targets'].values())
    return file_sha(p/'selections_locked.json')

def hints():
    p=TEAM/'audits/b03_panel_audit/oracle_decoys.json'
    assert file_sha(p)==ORACLE_SHA
    registry=json.loads(p.read_text())
    q={k:registry[k]['Q'] for k in TARGETS}
    assert all(len(v)==3 for v in q.values())
    return q

@torch.no_grad()
def family(net,state,info,name,seed,q,srcsha):
    root=W/'family'/name/str(seed)
    check_stop()
    ctx=capture_entity(net,name,seed,'RNA',root)
    kw,atoms,data,z,a,seq=ctx
    base=tape_for(kw,seed)
    rsha=save_tape(root/'RNA_tape.npz',base)
    seed_all(seed)
    native=net.sample_diffusion(**kw)
    assert native.dtype==torch.float32 and torch.isfinite(native).all()
    expected=root/'native.npz'
    if not expected.exists():save_xyz(expected,native,kw,atoms)
    with np.load(expected,allow_pickle=False) as x:
        assert identical(native,torch.from_numpy(x['xyz']).cuda())
    for entity in ('RNA','K2'):
        if entity=='RNA':
            tape=base
            h=rsha
        else:
            ctx=capture_entity(net,name,seed,entity,root)
            kw,atoms,data,z,a,seq=ctx
            with np.load(expected,allow_pickle=False) as x:
                for k in ('res_id','chain_id','atom_name','res_name'):
                    assert np.array_equal(x[k],getattr(atoms,k)[:a.n_rna])
            tape=extend(base,2,seed)
            assert identical(tape['schedule'],kw['noise_schedule'])
            assert all(identical(tape[k][...,:-2,:],base[k]) for k in ('eps','eps0'))
            h=save_tape(root/'K2_tape.npz',tape)
        for arm in (('NoForceV2',) if entity=='RNA' else ('NoForceV2',ARM)):
            check_stop()
            guided=arm==ARM
            out=root/(entity+'_'+arm)
            if not complete(out):
                out.mkdir(exist_ok=True)
                force=build_c(a,seq,q,(),ARM) if guided else None
                gain=.12 if guided else 0.
                meta=dict(data,tape_sha=h,rna_tape_sha=rsha,arm=arm,eff_amp=gain,budget=gain,oracle=guided,
                          native_sha=file_sha(expected),src_sha=srcsha)
                if guided:meta.update(rings=q,hint_sha=ORACLE_SHA)
                paired(net,ctx,tape,force,meta,out)
            m=json.loads((out/'meta.json').read_text())
            assert m['src_sha']==srcsha and m['tape_sha']==h and m['oracle']==guided
            if entity=='RNA':assert file_sha(out/'raw.npz')==file_sha(expected)
    assert verify(net,state)==info['verified_before']

@torch.no_grad()
def main():
    run=sys.argv[1]
    assert run.isalnum() and run.startswith('famrun')
    sel=locked()
    assert not (W/'SHA256SUMS').exists()
    srcsha=guard(FAMILY_SRC)
    assert guard(W/'src')=='dcf1e9c311081bdb1c66674c0a9a4a0840a5bb40764d09f383c6e3f89c7706dd'
    job=W/run
    net,state,info=initialize(job)
    q=hints()
    for name in TARGETS:
        for seed in SEEDS_NEW:family(net,state,info,name,seed,q[name],srcsha)
    assert locked()==sel and guard(FAMILY_SRC)==srcsha
    guard(W/'src')
    write(job/'verified.json',dict(verified_after=verify(net,state),frozen_selection=sel,src_sha=srcsha))
    seal(job)
    print('COMPLETE',run,flush=True)
if __name__=='__main__':main()
