"""Real OOF, RNet2, protein and RNA features for paired arms. CPU workers never load exclusions."""
from datetime import date, timedelta
from time import perf_counter
from schedule15b import *

DATES_SHA='8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142'
OOF_SHA='687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7'
MSA_SHA='ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb'
FOLDS_SHA='e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438'

class PublicOnly:
    def __init__(self,dates):
        self.allowed={k.lower():d for k,d in dates.items() if type(d) is date and d<=date(2025,6,30)}
        require(self.allowed, 'no valid public dates')

    def __contains__(self,pdb):
        return pdb.lower() not in self.allowed

    def audit(self,records,assembly):
        p,release=assembly['pdb_id'],assembly['release_date']
        cutoff=date.fromisoformat(release)-timedelta(days=60)
        selected=0
        for r in records:
            require(r['pdb_id']==p and r['query_release_date']==release and r['cutoff']==cutoff.isoformat(),(p,'query date'))
            require(r['n_selected']==len(r['selected_templates']),'template count')
            for x in r['selected_templates']:
                d=x['pdb'].lower()
                require(d!=p and d not in self and self.allowed[d]==date.fromisoformat(x['release_date'])<=cutoff,'invalid template')
                selected+=1
        return dict(chains=len(records),selected=selected,cutoff=cutoff.isoformat(),audit=sha(canon(records).encode()))

def init_worker():
    global tr,torch,reader,feat,dates,rnet,rfm
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_PORT','MASTER_ADDR'):
        os.environ.pop(key,None)
    cpu_only()
    tr=runtime()
    tr.pworker.isolate_worker_env(HERE/'.runtime'/f'cpu_{os.getpid()}')
    torch=tr.torch
    torch.set_num_threads(1)
    require(not torch.cuda.is_initialized(),'CPU worker CUDA init')
    check(PROD/'rfm_v4_provider.py','d5df621ee6ac33a2b740e4bbd5e78754c0f1fbbf2bbab4eba6a6a1d9d625e582')
    check(DATA/'common/release_date_cache.json',DATES_SHA)
    import fast_msa_v3
    fast_msa_v3.install()
    from t001_dataset import T001BioassemblyFeaturizer
    from rfm_v4_provider import RFMv4PriorProvider
    import rnet2_s_only_branch as rnet_s
    reader=Pool()
    rfm=RFMv4PriorProvider(mode='train_oof',
        bindings_json=check(PROD/'rfm_v4_oof_export/oof_v4_bindings_6107.json',OOF_SHA),
        folds_jsonl=check(Z/'folds.jsonl',FOLDS_SHA),max_cache_items=32)
    require(len(rfm.bindings)==6107 and len(rfm.expected_route)==8516,'OOF coverage')
    rnet=rnet_s.RNet2CacheProvider(ROOT/'nodeA/rnet2_cache_w0_46',PROD/'rnet2_v4_union744')
    feat=T001BioassemblyFeaturizer(rfm_provider=rfm,
        rna_msa_index_json=check(PROD/'stage0_shards/rna_msa_sequence357.json',MSA_SHA),
        rna_msa_raw_dir=DATA/'rna_msa/msas',enable_prot_msa=True,enable_prot_template=True,enable_rna_msa=True,
        rna_msa_drop_prob=.50,rfm_drop_prob=.25,rfm_corrupt_prob=.20,stage='train',ref_pos_augment=True,
        global_cutoff_date='2025-06-30')
    tf=feat.template_featurizer
    require(tf.global_cutoff_date_only==date(2025,6,30),'global cutoff')
    dates=PublicOnly(tf._release_dates_parsed)
    tf.banned_template_pdbs=dates
    sys.path[:]=[str(P3)]+[p for p in sys.path if p!=str(P3)]

def sample_cpu(slot):
    start=perf_counter()
    p,tag=slot['pdb_id'],slot['slot_seed_tag']
    r=reader.catalog[p]
    require(slot['bioassembly_pkl']==r['bioassembly_pkl'] and slot['domain']==r['domain'],'unbound sample')
    require(slot['slot_sha256']==sha(canon({k:v for k,v in slot.items() if k!='slot_sha256'}).encode()),'slot digest')
    bio=load_assembly(r)
    axes,loc,rna,asym=crop_for(bio,r,tag)
    plan=reader.select(p,tag,axes)
    require(plan==slot['plan'] and reader.graph[p]['component']==slot['root'],'clock mismatch')
    kw=dict(domain=slot['domain'],slot_seed_tag=tag,crop_size=512,full_max_tokens=512,
            training=True,rnp_interface_safe_crop=True,forbidden_centers=None)
    require(feat.template_featurizer.banned_template_pdbs is dates,'public filter missing')
    sample=feat.build_sample(bio,**kw,force_rna_msa=None,include_gt_labels=True)
    rec=feat.template_featurizer._last_strict_audit
    audit=dates.audit(rec,r)
    require(sample['pdb_id']==p and sample['cropped_n_tokens']==len(asym),'sample binding')
    for a,by_pos in loc.items():
        for pos,t in by_pos.items():
            require(sample['token_orig_res_id'][t].item()==pos+1,('position',p,a,t))
    sample['input_feature_dict']=reader.attach(sample['input_feature_dict'],p,plan,loc,rna,asym)
    cond=rnet.build_rnet2_cond(bio,**kw,rnet2_drop_prob=.25)
    require(len(cond['s_mask'])==len(asym) and 'z_rnet' not in cond,'S-only RNet2')
    require(rfm.forbidden_rfm_reads==rfm.verification_failures==0,'OOF failure')
    require(not torch.cuda.is_initialized(),'GPU touched in worker')
    info=dict(slot=slot['slot_idx'],pdb=p,sha=slot['slot_sha256'],input_sha=sample['input_sha256'],
              prior=sample['cond_2d']['prior_source'],oof_expected=rfm.expected_route[p],rnet=bool(cond['has_rnet2']),
              msa_rows=sample['input_feature_dict']['msa'].shape[0],status=plan['status'],length=len(asym),
              template=audit,seconds=perf_counter()-start)
    return sample,cond,info

def encoded(slot):
    buf=io.BytesIO()
    torch.save(sample_cpu(slot),buf)
    return buf.getvalue()

def check_slot(s):
    sample,cond,info=sample_cpu(s)
    require(s['active']==sample['input_feature_dict']['rna_tpl_has'],'active mismatch')
    return info

def preflight():
    cpu_only()
    slots=list(rows(TAPE/'slots.jsonl'))[:24]
    require(len(slots)==24,'missing schedule')
    with ProcessPoolExecutor(2,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
        info=[]
        for x in pool.map(check_slot,slots):
            info.append(x)
            print(x['slot'],x['pdb'],x['status'],x['length'],x['template']['selected'],round(x['seconds'],2))
    dump(HERE/'cpu_checks/inputs24.jsonl',info)
    print('CPU input pass',len(info),sum(x['template']['selected'] for x in info))

if __name__=='__main__':
    preflight()
