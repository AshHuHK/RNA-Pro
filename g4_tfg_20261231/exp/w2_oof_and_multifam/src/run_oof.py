"""Wave 2A. Read only frozen OOF candidates and the approved sequence roster for hints."""
import sys,os
from pathlib import Path
SRC=Path(__file__).resolve().parent
WAVE=SRC.parent
CHANNEL=SRC.parents[2]
FROZEN=CHANNEL/'exp/w1b_g4_v2/results'
OOF=CHANNEL/'audits/b15_w1c_audit/oof_candidates.json'
SEQ=CHANNEL/'audits/b03_panel_audit/runlist_Post21.tsv'
CCD=CHANNEL/'audits/b06_p0_and_kernel_audit/ccd.json'
PIN='0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a'
external=set()
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(CHANNEL):return
    if p.is_relative_to(WAVE) or p.is_relative_to(CHANNEL/'work/a02_preflight/runtime'):return
    if p.suffix in ('.py','.pyc','.sh'):return
    if p in (SEQ,OOF,CCD,CHANNEL/'exp/w1b_g4_v2/src/ccd_targets.json'):
        external.add(str(p.relative_to(CHANNEL)))
        return
    if p.is_relative_to(FROZEN) and p.name=='K2_tape.npz' and p.parent.name=='20261231':
        external.add(str(p.relative_to(CHANNEL)))
        return
    raise PermissionError(str(p))
sys.addaudithook(audit)
from engine import *
from guides_oof import build_oof

def inputs():
    assert file_sha(OOF)==PIN
    records=json.loads(OOF.read_text())
    seq=sequences()
    assert records.keys()==seq.keys() and len(records)==12
    count=four=0
    for n,r in records.items():
        assert seq[n]==r['seq']
        pool=r['candidates']
        if n=='8FYH':
            assert r['status']=='no_fold' and not pool and r['fold'] is None
            continue
        assert r['status']=='ok' and r['fold'] in ('fold1','fold2','fold3')
        assert [q['slot'] for q in pool]==list(range(1,len(pool)+1)) and pool
        for item in pool:
            rings=item['candidate']['rings']
            assert 2<=len(rings)<=4
            assert item['adjacency']==[[i,i+1] for i in range(len(rings)-1)]
            assert all(len(layer)==4 for layer in rings)
            assert len({i for g in rings for i in g})==len(rings)*4
            assert all(0<=i<len(seq[n]) and seq[n][i]=='G' for g in rings for i in g)
            count+=1
            four+=len(rings)==4
    assert count==44 and four==4
    return records

@torch.no_grad()
def main():
    check_stop()
    source=guard(SRC)
    records=inputs()
    run=sys.argv[1]
    assert run.isalnum() and run.startswith('oofrun')
    job=WAVE/run
    net,state,info=initialize(job)
    assert guard(SRC)==source
    inventory=[]
    for n,row in records.items():
        if not row['candidates']:continue
        check_stop()
        root=WAVE/'oof'/n/str(FIRST)
        ctx=capture_entity(net,n,FIRST,'K2',root)
        kw,atoms,data,z,a,seq=ctx
        path=FROZEN/n/str(FIRST)/'K2_tape.npz'
        tape=read_tape(path)
        assert identical(tape['schedule'],kw['noise_schedule']) and tape['eps0'].shape==(1,len(atoms),3)
        h=file_sha(path)
        for item in row['candidates']:
            check_stop()
            slot=item['slot']
            out=root/f'slot{slot}'
            if not complete(out):
                out.mkdir(exist_ok=True)
                rings=item['candidate']['rings']
                force=build_oof(a,seq,rings)
                meta=dict(data,slot=slot,fold=row['fold'],rings=rings,adjacency=item['adjacency'],
                          arm='CoordTwoStage',eff_amp=.12,budget=.12,tape_sha=h,
                          src_sha=source,oracle=False,oof_sha=PIN)
                paired(net,ctx,tape,force,meta,out)
            done=json.loads((out/'meta.json').read_text())
            assert done['slot']==slot and done['oof_sha']==PIN and done['tape_sha']==h and done['src_sha']==source
            assert done['rings']==item['candidate']['rings']
            inventory.append(dict(name=n,slot=slot,tape=h,sha=file_sha(out/'SHA256SUMS')))
        assert verify(net,state)==info['verified_before'] and h==file_sha(path)
    assert len(inventory)==44 and guard(SRC)==source and file_sha(OOF)==PIN
    write(job/'verified.json',dict(verified_after=verify(net,state),inventory=inventory,external_data=sorted(external)))
    seal(job)
    print('COMPLETE',run,len(inventory),flush=True)
if __name__=='__main__':main()
