"""A paired manifest derived from the approved original draw and destination bijection."""
import guard_io,os,json,hashlib,datetime,math
from pathlib import Path
from collections import Counter,defaultdict
A=Path(__file__).resolve().parent
C=A.parent
H=C.parent
D=Path(os.environ['D'])
P=H/'phase0_full250630'
K=D/'phase0_364'
F=D/'phase0_362/freeze02_3500'
F0=D/'phase0_348/freeze01'
R=Path(os.environ['PROTENIX_ROOT_DIR'])
OOF=P/'rfm_v4_oof_export/oof_v4_bindings_6107.json'
MSA=P/'stage0_shards/rna_msa_sequence357.json'
OLD=H/'nodeA/rnet2_cache_w0_46'
DELTA=P/'rnet2_v4_union744'
pins={
 F/'schedule.json':'ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda',
 F0/'schedule.json':'aad5281883ffc46abb5baa9258587fef302260eb7ffaf2aa30bf8daf904ece5b',
 F0/'steps.jsonl':'52810997cf0d4d7f7ef0ebd10d7c756a4eb4b47f896dad3984fd09276fb416b4',
 F/'folds.jsonl':'e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438',
 K/'order365.jsonl':'a370f58626034608a8f3b84a3a83ce466eb170f0376845dbcc996b64e6e72f5b',
 K/'probes365.jsonl':'13732e301d803ccc11589d3e59ce187b94112be0a800a5c73cd2de9e9ba02da5',
 D/'phase0_362/long363.jsonl':'47d2344fddf5623c695e4dc2155512b1d492c8c5d934d5da843f794104761eff',
 OOF:'687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7',
 MSA:'ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb',
 OLD/'rnet2_cache_manifest.json':'8b8c7497e0c305fdd3e1cf6599e93884fd676d703ddfcdba4cb361640086c312',
 DELTA/'manifest.json':'482028363d5cb002ae036edf38144f5467215923d352b389b41a528cdcfc1cc6',
 P/'train_rnapro_v3_full250630_ddp.py':'ce4e9a28ab306634e3ff5a52a0dc33ff14597231d9b42d99f016ae0ae6dec66a',
 P/'rfm_v4_provider.py':'d5df621ee6ac33a2b740e4bbd5e78754c0f1fbbf2bbab4eba6a6a1d9d625e582',
 P/'guard351.py':'c9b33e820b7b56b03c208d783ba30d8e9fe41d66ace74ab261951487fbc47dcc',
 P/'unified_model_v3_j2.py':'0d1e14068c1a481a77cfd7580665ee277fb63d9443bf4401c5476595fd040a32',
 H/'shared_code/ddp_resume_state.py':'d9546811da7fb63cd0cc6d182f269a36930560370eaf75ae5fcb5612451361af'}
def check(ok,why):
    if not ok:raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def encoded(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def key(x):return sha(encoded(x))
def pinned(p):
    b=p.read_bytes()
    check(sha(b)==pins[p],p)
    return b
def rows(p):return [json.loads(x) for x in pinned(p).splitlines()]
def seed(tag):return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4],'little')
def lr(i):return (i+1)/25 if i<25 else .2+.4*(1+math.cos(math.pi*min(1,(i-25)/475)))
def emit(name,content):
    dest=A/'data'/name
    if dest.exists():check(dest.read_bytes()==content,name)
    else:
        t=dest.with_suffix('.tmp');t.write_bytes(content);t.replace(dest)
def make():
    for p in pins:pinned(p)
    old=json.loads(pinned(F0/'schedule.json'));base=json.loads(pinned(F/'schedule.json'))
    byid={r['slot_idx']:r for r in base['slots']+base['onehop_slots']}
    folds={r['pdb_id']:r for r in rows(F/'folds.jsonl')}
    oof=json.loads(pinned(OOF))['bindings']
    check(len(oof)==6107 and len(folds)==8516 and len(byid)==30624,'roster')
    check(set(oof)=={p for p,z in folds.items() if z['view']!='OFF'},'OOF coverage')
    for p,v in oof.items():
        check(v['mode']=='oof' and v['teacher']==folds[p]['teacher'] and v['temp_T']==1 and v['pdb_id']==p,p)
    draws=rows(D/'phase0_362/long363.jsonl');order=rows(K/'order365.jsonl')
    check(len(draws)==len(order)==4376 and sorted(r['draw'] for r in order)==list(range(4376)),'order')
    steps=defaultdict(list)
    for i,z in enumerate(order):
        r=draws[z['draw']];dest=draws[i];parent=byid[r['parent']]
        s=parent.copy();p=r['p'];tag=r['tag'];aux=i>=4000
        check(z==dict(dest=i,draw=r['i'],draw_sha256=key(r),pdb=p,rank=r['rank'],step=dest['step'],tag=tag),z)
        check(p==s['pdb_id'] and s['domain']==r['domain']==dest['domain'] and r['rank']==dest['rank'] and r['cycles']==dest['cycles'],p)
        check(tag==f"s1p5a|plan363|{r['i']}|{p}" and (s['stream']=='onehop')==aux and (not aux or r['i']==i),i)
        s.update(parent_slot=r['parent'],parent_sha256=s.pop('slot_sha256'),slot_idx=i,draw=r['i'],draw_sha256=z['draw_sha256'],
             slot_seed_tag=tag,trunk_seed=seed(tag+'|trunk'),diff_seed=seed(tag+'|diff'),step=z['step'],n_cycle=r['cycles'],rank_owner=z['rank'],
             mi=8+i%2 if aux else i%8,local_mi=4 if aux else (i%8)//2,window=(z['step']-1)*8//100,
             crop512=r['base'],crop640=r['base'] if aux else r['alt'])
        s['slot_sha256']=key(s);steps[s['step']].append(s)
    check(Counter(z['domain'] for z in draws)==dict(RNA=1400,RNP=2120,MIXED=480,ONEHOP_RBP=376),'domain')
    check(len({z['p'] for z in draws[4000:]})==376 and len(steps)==500 and len({z['parent'] for z in draws})==4376,'parent IDs')
    plans={}
    for j in range(1,501):
        aux=int(j*188//500>(j-1)*188//500);lst=steps[j];w=aux*25/188
        check(len(lst)==len({s['pdb_id'] for s in lst})==8+2*aux and len({s['n_cycle'] for s in lst})==1,j)
        plans[j]=dict(step=j,aux_per_rank=aux,aux_micro_loss_multiplier=w,main_micro_loss_multiplier=(1-w)/4,slots=lst)
    check(abs(math.fsum(t['aux_micro_loss_multiplier'] for t in plans.values())/500-.05)<1e-15,'weight')
    prev=rows(F0/'steps.jsonl')[2329];check(prev['step']==2330,'old')
    plans[2330]=dict(prev,slots=[s for s in old['slots']+old['onehop_slots'] if s['step']==2330])
    for j,v in plans.items():
        for rank in (0,1):
            check([s['local_mi'] for s in v['slots'] if s['rank_owner']==rank]==list(range(4+v['aux_per_rank'])),(j,rank))
        for s in v['slots']:
            p=s['pdb_id']
            check(datetime.date.fromisoformat(s['release_date'])<=datetime.date(2025,6,30) and Path(s['bioassembly_pkl']) in [base_dir/(p+'.pkl.gz') for base_dir in (R/'mmcif_bioassembly',Path(os.environ['ROOT'])/'work_protenix_v1_0630_20261226/bioassembly_cache', D/'phase0_348/recovered')],p)
            check(s['rfm_route']==(oof[p]['teacher'] if p in oof else 'OFF'),p)
            check(s['trunk_seed']==seed(s['slot_seed_tag']+'|trunk') and s['diff_seed']==seed(s['slot_seed_tag']+'|diff'),p)
    probes=rows(K/'probes365.jsonl')
    for r in probes:
        j=r['step'];s,=[s for s in plans[j]['slots'] if s['slot_idx']==r['i']]
        check(r['source_sha']==pins[(F0 if j==2330 else F)/'schedule.json'] and s['slot_seed_tag']==r['tag'] and s['n_cycle']==r['cycles'] and s['rank_owner']==r['rank'] and s['pdb_id']==r['pdb'],r)
        if j!=2330:check(r['paired_alt']==s['crop640'],r)
    body=b''.join(encoded(v)+b'\n' for v in plans.values())
    summary=dict(tape_sha256=sha(body),inputs={str(k):v for k,v in pins.items()},steps=500,main=4000,aux=376,paired=188,
                 main_domain=Counter(z['domain'] for z in draws[:4000]),n_oof=len(oof),legacy_step=2330,probes=probes,
                 host_lr_sum=math.fsum(lr(i)*5e-6 for i in range(500)),final_host_lr=lr(499)*5e-6,aux_weight=.05)
    emit('steps.jsonl',body);emit('summary.json',encoded(summary)+b'\n')
    print(sha(body),[len(plans[k]['slots']) for k in (2330,108,293,27)],summary['host_lr_sum'],summary['final_host_lr'])
if __name__=='__main__':make()
