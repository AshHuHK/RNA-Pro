"""Bind the frozen square-root allocation to fresh crops and A35 compact files. No labels used."""
import os
import ctypes
# This process and its children only. Keep temporary memory local to each rank.
ctypes.CDLL(None).prctl(41,1,0,0,0)
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
from reader15b import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import multiprocessing as mp
import pickle
import random
import time

TAPE = HERE/'schedule'
ORD = WORK/'phase0_362'
TRAIN_PIN='ce4e9a28ab306634e3ff5a52a0dc33ff14597231d9b42d99f016ae0ae6dec66a'
DRAW_PIN='8cd68c6ebb3f263d3790f2cb73c3ea712ec8eacbfb0287ea58f43d3856a4a9ac'
CROPS_PIN='b43e31099ece2955a44a9fc1f941c8788a5805dc7961cb9c4f19ac09cee19689'

def runtime():
    check(PROD/'train_rnapro_v3_full250630_ddp.py',TRAIN_PIN)
    check(PROD/'prefetch_worker_v3_full250630.py','c236653bbdefa327c4321bc9243549424278668c5aca3998347ec269b50a9df2')
    check(PROD/'unified_model_v3_j2.py','0d1e14068c1a481a77cfd7580665ee277fb63d9443bf4401c5476595fd040a32')
    sys.path.insert(1,str(PROD))
    import train_rnapro_v3_full250630_ddp as tr
    import protenix
    require(Path(protenix.__file__).resolve().is_relative_to(P3),'Protenix origin')
    # Some legacy module imports prepend their own paths. Re-pin before using the runtime.
    sys.path[:]=[str(P3)]+[v for v in sys.path if v!=str(P3)]
    require(Path(tr.__file__)==PROD/'train_rnapro_v3_full250630_ddp.py' and sys.path[0]==str(P3),'production import')
    return tr

def domain(r):
    return ('mono' if r['n_rna_chains']==1 else 'multi') if r['domain']=='RNA' else r['domain']

def frozen_draws(pool):
    draws=list(rows(check(ORD/'h2fixed363.jsonl',DRAW_PIN)))
    require(len(draws)==4000,'draws')
    ratios={'mono':20,'multi':15,'RNP':53,'MIXED':12}
    for i,d in enumerate(draws):
        p=d['p']
        r=pool.graph[p]
        tag=f's1p5b|plan363|slot{i}|{p}'
        require((d['i'],d['step'],d['owner'],d['positive'])==(i,i//8+1,i%2,i%8<6) and d['positive']==r['positive'],i)
        require(d['tag']==tag and d['domain']==domain(pool.catalog[p]) and d['g']==(r['component'] if r['positive'] else None),i)
        require(d['drop']==(rng(tag+'|rna_tpl|rna_tpl_drop').random()<.5),i)
    require(all(len(set(s['p'] for s in draws[i:i+8]))==8 for i in range(0,4000,8)),'duplicate PDB')
    pos=[s for s in draws if s['positive']]
    neg=[s for s in draws if not s['positive']]
    require(len(set(s['p'] for s in neg))==1000,'K=0 reuse')
    require(max(Counter(s['p'] for s in draws).values())<=24,'PDB cap')
    for subset,scale in ((pos,30),(neg,10)):
        require(Counter(s['domain'] for s in subset)=={k:v*scale for k,v in ratios.items()},'domain quotas')
    groups=Counter(s['g'] for s in pos)
    require(len(groups)==68 and max(groups.values())<=180,'root cap')
    # Independent reconstruction of the quota allocator (before within-cell shuffling).
    cells=Counter((domain(pool.catalog[p]),v['component']) for p,v in pool.graph.items() if v['positive'])
    assigned,used,root_count=Counter(),Counter(),Counter()
    for _ in range(3000):
        kind=min(ratios,key=lambda d:((assigned[d]+1)/ratios[d],d))
        options=[(k,g) for k,g in cells if k==kind and root_count[g]<180 and used[k,g]<24*cells[k,g]]
        cell=min(options,key=lambda c:(used[c]/np.sqrt(cells[c]),root_count[c[1]],c[1]))
        used[cell]+=1
        root_count[cell[1]]+=1
        assigned[kind]+=1
    require(used==Counter((s['domain'],s['g']) for s in pos),'square-root quotas')
    return draws

def load_assembly(r):
    path=Path(r['bioassembly_pkl'])
    require(r['release_date']==r['parser_release']<='2025-06-30' and
            path.parent in {DATA/'mmcif_bioassembly', HIST/'work_protenix_v1_0630_20261226/bioassembly_cache', FZ.parent/'recovered'}
            and path.name==r['pdb_id']+'.pkl.gz',path)
    raw=path.read_bytes()
    require(sha(raw)==r['pkl_sha256'],r['pdb_id'])
    bio=pickle.loads(gzip.decompress(raw))
    require(bio['pdb_id'].lower()==r['pdb_id'],'assembly mismatch')
    return bio

def crop_for(bio,assembly,tag):
    import torch
    from t001_dataset import crop_bioassembly_v2, T001BioassemblyFeaturizer
    seed=int(sha((tag+'|cpu_crop').encode())[:8],16)
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    c=crop_bioassembly_v2(bio,domain=assembly['domain'],training=True,rnp_interface_safe_crop=True,
                          crop_size=512,full_max_tokens=512,crop_seed_tag=tag+'|crop')
    ta,aa=c['token_array'],c['atom_array']
    reps=load_v2()._extract_c1p_center_mask(ta,aa)
    shas=T001BioassemblyFeaturizer._entity_rna_seq_shas(bio,ta,aa)
    return bind_positions(assembly,c,shas,reps)

def one(p):
    r=pool.catalog[p]
    bio=load_assembly(r)
    out=[]
    for d in by_pdb[p]:
        tag,i=d['tag'],d['i']
        axes,loc,rna,asym=crop_for(bio,r,tag)
        if d['positive']:
            require(dict(i=i,p=p,**axes,keep=not d['drop'])==old_crop[i],('crop parity',i,p))
        plan=pool.select(p,tag,axes)
        test=pool.attach({'asym_id':tr.torch.from_numpy(asym)},p,plan,loc,rna,asym)
        active=plan['status']=='active'
        require(test['rna_tpl_has']==active and (not active or test['rna_tpl_anchor'].shape[0]<=4),i)
        seeds=[int(sha((tag+'|'+name).encode())[:8],16) for name in ('trunk','diff')]
        slot=dict(slot_idx=i,step=d['step'],rank_owner=d['owner'],domain=r['domain'],category=d['domain'],
                  slot_seed_tag=tag,pdb_id=p,stream='main',root=pool.graph[p]['component'],bioassembly_pkl=r['bioassembly_pkl'],
                  positive=d['positive'],plan=plan,active=active,trunk_seed=seeds[0],diff_seed=seeds[1],
                  n_cycle=int(rng('s1p5b|cycle|'+str(d['step'])).integers(1,5)))
        out.append(dict(slot,slot_sha256=sha(canon(slot).encode())))
    return out

def main():
    global pool,old_crop,by_pdb,tr
    cpu_only()
    require(not (TAPE/'SHA256SUMS').exists(),'schedule already signed')
    pool=Pool()
    draws=frozen_draws(pool)
    old_crop={c['i']:c for c in rows(check(ORD/'h2crop363.jsonl',CROPS_PIN))}
    require(len(old_crop)==3000,'crop coverage')
    by_pdb=defaultdict(list)
    for s in draws:
        by_pdb[s['p']].append(s)
    tr=runtime()
    import t001_dataset
    tr.torch.set_num_threads(1)
    require(not tr.torch.cuda.is_initialized(),'cpu only')
    slots=[]
    start=time.monotonic()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as workers:
        jobs=[workers.submit(one,p) for p in sorted(by_pdb,key=lambda p:-pool.catalog[p]['n_tokens']*len(by_pdb[p]))]
        for i,f in enumerate(as_completed(jobs),1):
            try:
                slots.extend(f.result())
            except Exception:
                for pending in jobs:
                    pending.cancel()
                raise
            if i%100==0 or i==1:
                print(i,len(slots),round(time.monotonic()-start,2))
    slots.sort(key=lambda s:s['slot_idx'])
    require(len(slots)==4000 and len({(s['trunk_seed'],s['diff_seed']) for s in slots})==4000,'slots')
    steps=[]
    updates=0
    weight=Counter()
    for i in range(0,4000,8):
        group=slots[i:i+8]
        n=sum(t['active'] for t in group)
        ranks=[sum(t['active'] for t in group[r::2]) for r in (0,1)]
        updates+=int(n>0)
        for t in group:
            if t['active']:
                weight[t['root']]+=1/n
        steps.append(dict(step=i//8+1,n=n,ranks=ranks,update=updates,n_cycle=group[0]['n_cycle']))
    actual=Counter(q['plan']['status'] for q in slots)
    chains=[c for q in slots for c in q['plan']['chains']]
    summary=dict(scope='A35 compact pack, real CPU 512/512 safe crop and support replay. No host training.',steps=len(steps),
        signed_updates=updates,all_empty=500-updates,single_rank=sum(sum(v>0 for v in s['ranks'])==1 for s in steps),
        slots=actual,roots=len(weight),weight_share={k:v/updates for k,v in weight.items()},mode=Counter(c['mode'] for c in chains),
        selected=sum(len(c['draw']) for c in chains),accepted=sum(len(c['keep']) for c in chains),
        tail=sum(r['j']>=4 for c in chains for r in c['keep']),draw_source=DRAW_PIN,pool=POOL_SHA,reader=digest(HERE/'reader15b.py'),
        schedule_code=digest(Path(__file__)),positive_axes_checked=len(old_crop))
    require(actual['natural_k0']==1000 and updates>25 and abs(sum(weight.values())-updates)<1e-7,'actual clock')
    dump(TAPE/'slots.jsonl',slots)
    dump(TAPE/'steps.jsonl',steps)
    emit(TAPE/'summary.json',summary)
    print(actual,updates,seal(TAPE))

if __name__=='__main__':
    main()
