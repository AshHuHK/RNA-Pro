"""Wave 4A set-only replay. Neither reference tables nor branch mappings allowed."""
from pathlib import Path
import sys,os,random
SRC=Path(__file__).resolve().parent
WAVE=SRC.parent
CHANNEL=SRC.parents[2]
FROZEN=CHANNEL/'exp/w1b_g4_v2/results'
PLAN=WAVE/'unique_sets.json'
PIN='3822628b10f3f71fdf3172eebdbf7c07702230cadadb130d37db69ac63547cd5'
SEQ=CHANNEL/'audits/b03_panel_audit/runlist_Post21.tsv'
CCD=CHANNEL/'audits/b06_p0_and_kernel_audit/ccd.json'
RUN=sys.argv[1]
assert RUN.isalnum() and RUN.startswith('setrun')
JOB=WAVE/RUN
RESULTS=WAVE/'results'
access=set()
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(CHANNEL):return
    if any(p.is_relative_to(q) for q in [SRC,JOB,RESULTS,CHANNEL/'work/a02_preflight/runtime']):return
    if p.suffix in ('.py','.pyc','.sh'):return
    if p in (SEQ,PLAN,CCD,CHANNEL/'exp/w1b_g4_v2/src/ccd_targets.json') or (
            p.is_relative_to(FROZEN) and p.name=='K2_tape.npz' and p.parent.name=='20261231'):
        access.add(str(p.relative_to(CHANNEL)))
        return
    raise PermissionError(p)
sys.addaudithook(audit)
from engine import *
from set_guide import SetGuide,canonical,ARMS

def read(p):
    return json.loads(p.read_bytes())

def check_arm(out,row,arm,S,src):
    assert complete(out)
    m=read(out/'meta.json')
    assert m['src_sha']==src and m['unique_sha']==PIN and m['tape_sha']==row['tape_sha']
    assert m['uid']==row['uid'] and m['S_input']==S and m['arm']==ARMS[arm]
    stats=read(out/'step_stats.json')
    forces=read(out/'forces.json')
    assert [e['i'] for e in stats]==list(range(94,160))
    assert [e['t'] for e in stats]==[e['t'] for e in forces]
    assert sum(e['t']<25 for e in stats)==35
    assert all(e['hog_active']==(arm=='T' and e['t']<25) for e in forces)
    assert len(forces)==66 and all(e['weights']['set_coord']==1 for e in forces)
    assert m['max_force_grad_dx'][0]>0 and m['max_force_grad_dx'][1]>0
    return file_sha(out/'SHA256SUMS')

def compare(a,b):
    result={}
    for item in ['force.npy','raw.npz','raw_ions.npz','polished.npz','polished_ions.npz']:
        def load(f):
            if item.endswith('npy'):return np.load(f,allow_pickle=False)
            with np.load(f,allow_pickle=False) as z:return z['xyz']
        arr,other=load(a/item),load(b/item)
        assert arr.dtype==other.dtype==np.float32 and arr.shape==other.shape
        md=float(np.max(np.abs(arr-other)))
        assert md==0 and file_sha(a/item)==file_sha(b/item),item
        result[item]=dict(max_diff=md,sha=file_sha(a/item),shape=arr.shape)
    for item in ['step_stats.json','forces.json','diagnostics.json','tail.json']:
        assert file_sha(a/item)==file_sha(b/item),item
    return result

def load_entity(net,row):
    n=row['id']
    root=RESULTS/n/str(FIRST)
    ctx=capture_entity(net,n,FIRST,'K2',root)
    kw,atoms,data,z,a,seq=ctx
    p=FROZEN/n/str(FIRST)/'K2_tape.npz'
    assert file_sha(p)==row['tape_sha']
    tape=read_tape(p)
    fresh={k:v.cuda() for k,v in core.build_diffusion_tape(kw['noise_schedule'],a.n_rna,1,FIRST).items()}
    expected=extend(fresh,2,FIRST)
    assert tape.keys()==expected.keys() and all(identical(tape[k],v) for k,v in expected.items())
    assert identical(tape['schedule'],kw['noise_schedule']) and tape['eps0'].shape==(1,len(atoms),3)
    print('TAPE',n,'verified all tensors',row['tape_sha'],flush=True)
    return ctx,tape,root

@torch.no_grad()
def main():
    check_stop()
    src=guard(SRC)
    assert file_sha(PLAN)==PIN
    plan=read(PLAN)
    allrows=plan['entries']
    rows={e['uid']:e for e in allrows}
    roster=sequences()
    assert len(rows)==len(allrows)==25 and {v['id'] for v in allrows}==roster.keys()
    for r in allrows:
        assert r['entity']=='K2' and r['seed']==FIRST and canonical(roster[r['id']],r['S'])==r['S']
    net,state,info=initialize(JOB)
    verified={}
    inventory={}
    def run(entry,arm,entity,shuffle=False):
        check_stop()
        ctx,tape,root=entity
        kw,atoms,data,z,a,seq=ctx
        uid=entry['uid']
        S=list(entry['S'])
        if shuffle:
            random.Random(20261231).shuffle(S)
            assert S!=entry['S']
        out=root/uid/(arm+'_shuffle' if shuffle else arm)
        if not complete(out):
            out.mkdir(parents=True,exist_ok=True)
            guide=SetGuide(a,seq,S,arm)
            meta=dict(data,uid=uid,S_input=S,arm=ARMS[arm],budget=.12,eff_amp=.12,
                      src_sha=src,unique_sha=PIN,tape_sha=entry['tape_sha'])
            paired(net,ctx,tape,guide,meta,out)
        digest=check_arm(out,entry,arm,S,src)
        if not shuffle:
            inventory[uid+'/'+arm]=dict(path=str(out.relative_to(WAVE)),sha=digest)
        return out
    for uid in plan['sentinels']:
        row=rows[uid]
        a=run(row,'T',load_entity(net,row))
        b=run(row,'T',load_entity(net,row),True)
        verified[uid]=compare(a,b)
        assert verify(net,state)==4092
        print('SHUFFLE',uid,verified[uid],flush=True)
    assert len(verified)==2
    write(JOB/'permutation.json',verified)
    for name in sorted(roster):
        group=[e for e in allrows if e['id']==name]
        entity=load_entity(net,group[0])
        assert len({r['tape_sha'] for r in group})==1
        for row in group:
            for arm in ('C','T'):
                if row['uid']+'/'+arm not in inventory:
                    run(row,arm,entity)
        assert verify(net,state)==4092 and guard(SRC)==src and file_sha(PLAN)==PIN
    assert len(inventory)==50 and sum(p.endswith('K2_tape.npz') for p in access)==12
    write(JOB/'verified.json',dict(verified_after=verify(net,state),inventory=inventory,
          external_data={p:file_sha(CHANNEL/p) for p in sorted(access)},src_sha=src,plan_sha=PIN))
    seal(JOB)
    print('COMPLETE',RUN,len(inventory),flush=True)
if __name__=='__main__':main()
