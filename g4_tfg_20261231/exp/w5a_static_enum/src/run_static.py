"""Replay K2 F and all eight fixed hypotheses with the same RNA-prefix tape."""
from pathlib import Path
import sys,os,hashlib
SRC=Path(__file__).resolve().parent
WAVE=SRC.parent
CHANNEL=SRC.parents[2]
PLAN=WAVE/'candidates_P6plus2.json'
PIN='61264c38d57c7b549a78b8b8afc628e3ef0e860103c7c42a14a1abc2644618c0'
SEQ=CHANNEL/'audits/b03_panel_audit/runlist_Post21.tsv'
CCD=CHANNEL/'audits/b06_p0_and_kernel_audit/ccd.json'
RUN=sys.argv[1]
assert RUN.isalnum() and RUN.startswith('static')
JOB=WAVE/RUN
RESULTS=WAVE/'results'
access=set()
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(CHANNEL):return
    if any(p.is_relative_to(q) for q in [SRC,JOB,RESULTS,CHANNEL/'work/a02_preflight/runtime']):return
    if p.suffix in ('.py','.pyc','.sh'):return
    if p in (SEQ,PLAN,CCD,CHANNEL/'exp/w1b_g4_v2/src/ccd_targets.json'):
        access.add(str(p.relative_to(CHANNEL)))
        return
    raise PermissionError(p)
sys.addaudithook(audit)
from engine import *
from guides_c import build_c
class Record:
    def __init__(self,guide):
        self.guide=guide
        self.logs=guide.logs
        self.trace=[]
    def __call__(self,y,t):
        f=self.guide(y,t)
        self.trace.append(f.detach().clone())
        return f

def read(p):return json.loads(p.read_bytes())

def tapes(kw,a,root):
    base={k:v.cuda() for k,v in core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,FIRST).items()}
    tape=extend(base,2,FIRST)
    rsha=save_tape(root/'RNA_tape.npz',base)
    h=save_tape(root/'K2_tape.npz',tape)
    assert all(identical(tape[k][...,:-2,:],base[k]) for k in ('eps0','eps'))
    assert identical(tape['schedule'],kw['noise_schedule'])
    return tape,rsha,h

def checked(out,source,n,slot,q,tape_hash):
    assert complete(out)
    m=read(out/'meta.json')
    assert (m['src_sha'],m['pool_sha'],m['tape_sha'])==(source,PIN,tape_hash)
    assert (m['name'],m['slot'],m['rings'],m['entity'],m['seed'])==(n,slot,q,'K2',FIRST)
    assert m['vjps']==(66 if slot else 0)
    if slot:
        steps=read(out/'step_stats.json')
        assert [s['i'] for s in steps]==list(range(94,160))
        forces=read(out/'forces.json')
        assert len(forces)==66 and sum(s['t']<12 for s in steps)==23
        assert all(f['weights']=={'coord':1.,'hog':1.,'plan':.2 if f['t']<12 else 0.,
                                  'pore_minr':.15 if f['t']<12 else 0.} for f in forces)
    return dict(path=str(out.relative_to(WAVE)),sha=file_sha(out/'SHA256SUMS'),tape_sha=tape_hash)

@torch.no_grad()
def main():
    check_stop()
    source=guard(SRC)
    assert file_sha(PLAN)==PIN and FIRST==20261239
    panel=read(PLAN)['targets']
    roster=sequences()
    assert panel.keys()==roster.keys() and len(panel)==12
    assert sum(len(r['slots']) for r in panel.values())==88
    for n,row in panel.items():
        assert row['m'] in (2,3)
        assert [s['slot'] for s in row['slots']]==([] if n=='8FYH' else list(range(1,9)))
        for slot in row['slots']:
            rings=slot['rings']
            assert len(rings)==row['m'] and all(len(g)==4 for g in rings)
            assert len(set(i for g in rings for i in g))==4*row['m']
            assert all(0<=i<len(roster[n]) and roster[n][i]=='G' for g in rings for i in g)
    net,state,info=initialize(JOB)
    inventory={}
    for n in sorted(panel):
        check_stop()
        root=RESULTS/n/str(FIRST)
        ctx=capture_entity(net,n,FIRST,'K2',root)
        kw,atoms,data,z,a,seq=ctx
        tape,rsha,h=tapes(kw,a,root)
        for slot in [dict(slot=0,rings=[]),*panel[n]['slots']]:
            check_stop()
            sid=slot['slot']
            q=slot['rings']
            out=root/f'slot{sid}'
            arm='CoordTwoStage' if sid else 'NoForceV2'
            if not complete(out):
                out.mkdir(exist_ok=True)
                force=Record(build_c(a,seq,q,(),arm)) if sid else None
                meta=dict(data,slot=sid,rings=q,arm=arm,eff_amp=.12 if sid else 0.,
                          budget=.12 if sid else 0.,src_sha=source,pool_sha=PIN,tape_sha=h,
                          rna_tape_sha=rsha,oracle=False)
                print('START',n,sid,h,flush=True)
                paired(net,ctx,tape,force,meta,out)
            inventory[n+'/'+str(sid)]=checked(out,source,n,sid,q,h)
        assert verify(net,state)==4092 and guard(SRC)==source and file_sha(PLAN)==PIN
        assert save_tape(root/'K2_tape.npz',tape)==h
    assert len(inventory)==100 and len(access)==4
    write(JOB/'verified.json',dict(verified_after=verify(net,state),inventory=inventory,
          external_data={p:file_sha(CHANNEL/p) for p in sorted(access)},src_sha=source,pool_sha=PIN))
    seal(JOB)
    print('COMPLETE',RUN,len(inventory),flush=True)
if __name__=='__main__':main()
