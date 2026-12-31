"""C1 sources, disjoint component split and 250-step tape. No training imports."""
import datetime as dt, hashlib, json, math, os, pathlib, sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

def check(ok,why):
    if not ok: raise ValueError(why)

check(__debug__ and sys.flags.optimize==0 and sys.dont_write_bytecode, 'Use pinned python -B without optimization')
Z=Path(__file__).resolve().parent
H=Z.parents[1]
C=Z.parent
P=H/'phase0_full250630'
OLD=H/'nodeC_stage0'
ROOT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh')
D=ROOT/'group_sync_20261218/work_codex2'
F=D/'phase0_362/freeze02_3500'
PT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
RT=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
V1=ROOT/'work_protenix_v1_0630_20261226'
V2=V1/'v2_clean'
T=ROOT/'work_nodeB/T001_highcap_msa_rfm/code'
M=ROOT/'work_protenix_v2_rna_20261224'
R=ROOT/'work_phase2_20261225'
AUX='ONEHOP_RBP'
CUT=dt.date(2025,6,30)
SEED=20261230
HOST='protenix_base_20250630_v1.0.0'
HOST_SHA='e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611'
OOF=P/'rfm_v4_oof_export/oof_v4_bindings_6107.json'
RNA=P/'stage0_shards/rna_msa_sequence357.json'
RNET=H/'nodeA/rnet2_cache_w0_46'
DELTA=P/'rnet2_v4_union744'
EXPECTED={'PYTHONHASHSEED':'0','NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8','LAYERNORM_TYPE':'torch','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','PROTENIX_ROOT_DIR':str(RT)}
check(Z==Path(os.environ['CF']) and Z.name=='c_w1_3_15c_conf_dryrun' and C.name=='nodeC_wave1','deployment')
check(Path(sys.executable)==Path(os.environ['PY']) and all(os.environ.get(k)==v for k,v in EXPECTED.items()),'source ops/env.sh')
sys.path.insert(0,str(PT))
for p in [P,OLD/'rnet2_s_only_unit_check',H/'shared_code',V2/'dev_post_waveB/flagship_v1_0630_ddp',T,V1/'v1_core',V2/'core',R/'p2_core',R/'p2_data',M,M/'omniv21_work']:
    if str(p) not in sys.path:sys.path.append(str(p))

ALLOWED=[Z]+[C/'ops'/s for s in ['tmp','cache','home']]
def audit(event,args):
    if event not in ('open','os.mkdir','os.remove','os.rename','os.rmdir'):return
    for p in (args[:2] if event=='os.rename' else args[:1]):
        if not isinstance(p,(str,bytes,os.PathLike)):continue
        name=os.fsdecode(p)
        low=name.casefold().replace('-','').replace('_','').replace(' ','')
        if any(x in low for x in ['d2025h2','/e2026/','sealed71','lockbox','mcblindtest','rfam15.1','sharc','tbseq','bannedtemplate','banfuture','exclusionlist','rfmv4fullexport','/rfmv4runs/full/']):
            raise PermissionError('Out of scope')
        if event!='open' or args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if name=='/dev/null' or name.startswith(('/dev/nvidia','/dev/shm/')):continue
            resolved=Path(name).resolve()
            if not any(resolved.is_relative_to(d) for d in ALLOWED):raise PermissionError('write outside C1 sandbox '+name)
sys.addaudithook(audit)
# H800 host occasionally stalls on THP compaction. Only affect this process.
import ctypes
_libc=ctypes.CDLL(None,use_errno=True)
check(_libc.prctl(41,1,0,0,0)==0 and _libc.prctl(42,0,0,0,0)==1,"THP per-process control")

def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def signature(x):return digest(canon(x).encode())
def emit(p,x):
    p=Path(p)
    q=p.with_name('.'+p.name+'.'+str(os.getpid())+'.tmp')
    q.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
    q.replace(p)
def rows(p):
    with p.open() as f:
        for line in f:yield json.loads(line)
def seed(tag):return int(digest(tag.encode())[:8],16)
def lr(t):
    check(1<=t<=250,'LR step')
    return 2e-5*(t/20 if t<=20 else .1+.45*(1+math.cos(math.pi*(t-20)/230)))
PINS={
 F/'catalog.jsonl':'5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a',
 F/'onehop_final.jsonl':'ba6365b84893b77ab89bceb6e7e00a887ba9a1c62d866a18da1d91aad15a4812',
 F/'folds.jsonl':'e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438',
 F/'schedule.json':'ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda',
 F/'crop_replay.jsonl':'f0d26e7eabda73d2d7003a10f4468adda2c28c38b57858f79d650c52982f79f3',
 P/'RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md':'af3a92a6780a6e373664cc54887f41a0de0d595a2e71478a1f8dab8a0a16fd7c',
 D/'phase0_366/CONFIDENCE367.md':'5095f6d913cee64abc82a3aa2c1a8a6b55b7ae2bde96f8369754ac05e85732c0',
 P/'rfm_v4_provider.py':'d5df621ee6ac33a2b740e4bbd5e78754c0f1fbbf2bbab4eba6a6a1d9d625e582',
 P/'unified_model_v3_j2.py':'0d1e14068c1a481a77cfd7580665ee277fb63d9443bf4401c5476595fd040a32',
 T/'t001_dataset.py':'402a529a9724ef183485f151b7d568a0a58029441c081e48ed298fa4fa090d4a',
 OOF:'687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7',
 RNA:'ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb',
 RNET/'rnet2_cache_manifest.json':'8b8c7497e0c305fdd3e1cf6599e93884fd676d703ddfcdba4cb361640086c312',
 DELTA/'manifest.json':'482028363d5cb002ae036edf38144f5467215923d352b389b41a528cdcfc1cc6'}
def plan():
    for p,key in PINS.items():check(sha(p)==key,'source changed '+str(p))
    main=list(rows(F/'catalog.jsonl')); aux=list(rows(F/'onehop_final.jsonl'))
    check(Counter(x['domain'] for x in main)=={'RNA':2053,'RNP':5233,'MIXED':1230} and len(aux)==1873,'pool size')
    data={x['pdb_id']:x for x in main+aux}
    check(len(data)==10389,'duplicate identity')
    for k,x in data.items():
        check(dt.date.fromisoformat(x['release_date'])<=CUT,'release date')
        check(Path(x['bioassembly_pkl']) in [q/(k+'.pkl.gz') for q in [RT/'mmcif_bioassembly',V1/'bioassembly_cache',D/'phase0_348/recovered']],'unapproved source')
        check(x.get('parser_release',x['release_date'])==x['release_date'] and dt.date.fromisoformat(x.get('input_release_date',x['release_date']))<=CUT,'release mismatch')
    folds={x['pdb_id']:x for x in rows(F/'folds.jsonl')}
    check(set(folds)=={x['pdb_id'] for x in main},'fold pool')
    idx=json.loads((F/'schedule.json').read_bytes())
    crop={x['slot_idx']:x for x in rows(F/'crop_replay.jsonl')}
    chosen={}
    for s in idx['slots']+idx['onehop_slots']:
        k=s['pdb_id'];x=data[k];q=crop[s['slot_idx']]
        check(all(x[a]==s[a] for a in ['bioassembly_pkl','pkl_sha256','domain','release_date','n_tokens']),'source')
        check(q['pdb_id']==k and q['n_tokens']>0,'crop')
        if k in folds:check(s['comp_id']==folds[k]['component'],'component mismatch')
        else:check(s['target_entities']==x['target_entities'],'aux target')
        chosen.setdefault(k,s)
    check(len(chosen)==len(data) and len(crop)==30624,'slots')
    def order(a,tag):
        return sorted(a,key=lambda k:digest(f'C1|{SEED}|{tag}|{k}'.encode()))
    domains={'RNA':700,'RNP':1060,'MIXED':240}
    held=set();panel=[]
    # A new predeclared mechanism-only split. No external test or exclusion lists.
    for d in domains:
        candidates=[k for k in folds if data[k]['domain']==d and 24<=data[k]['n_tokens']<=512 and folds[k]['component_size']==1]
        check(len(candidates)>=8,d+' mechanism components')
        for k in order(candidates,'panel')[:8]:
            held.add(folds[k]['component']);panel.append(k)
    check(len(held)==24,'panel overlap')
    main_keys=[]
    for d,n in domains.items():
        eligible=[k for k in folds if data[k]['domain']==d and folds[k]['component'] not in held]
        main_keys+=order(eligible,'pick')[:n]
    todo=iter(order(main_keys,'global'))
    extras=iter(order((x['pdb_id'] for x in aux),'aux')[:188])
    def slot(k,t,r,m,weight,idx):
        s=chosen[k];cr=crop[s['slot_idx']]
        o={j:s[j] for j in ('pdb_id','bioassembly_pkl','pkl_sha256','domain','release_date','n_tokens','comp_id','rfm_route','rfm_view','slot_seed_tag')}
        if o['domain']==AUX:o['target_entities']=s['target_entities']
        tag=f'C1|{SEED}|{t}|{r}|{m}|{k}'
        o.update(step=t,rank=r,micro=m,slot_idx=idx,source_idx=s['slot_idx'],crop512=cr['n_tokens'],crop_method=cr['method'],weight=float(weight),uid=tag)
        o['sha256']=signature(o)
        return o
    tape=[];total=Fraction();naux=0
    for t in range(1,251):
        a=(94*t)//250-(94*(t-1))//250
        naux+=a;wa=Fraction(25*a,188);total+=wa
        for rank in range(2):
            for mi in range(4+a):
                k=next(extras) if mi==4 else next(todo)
                tape.append(slot(k,t,rank,mi,wa if mi==4 else (1-wa)/4,len(tape)))
    check(naux==94 and total/250==Fraction(1,20),'aux weight')
    check(len({s['pdb_id'] for s in tape})==len(tape)==2188,'repeated PDB')
    check(Counter(s['domain'] for s in tape)=={**domains,AUX:188},'quota')
    check(not held.intersection(s['comp_id'] for s in tape),'held overlap')
    evaluation=[slot(k,0,0,i,0,-i-1) for i,k in enumerate(panel)]
    return {'version':'C1_250_internal_component_research_v1','scope':'mechanism only, parent independence unproven',
        'pins':{str(p):v for p,v in PINS.items()},'n_aux_steps':naux,'average_aux_weight':str(total/250),
        'counts':dict(Counter(x['domain']for x in tape)),'training':tape,'panel':evaluation}

if __name__=='__main__':
    x=plan();print(signature(x),x['counts'],x['average_aux_weight'])
    print(Counter(s['domain']for s in x['training'] if s['step']<=3))
    print([(s['pdb_id'],s['crop512']) for s in x['panel']])
    emit(Z/'schedule_c1.json',x)
