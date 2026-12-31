"""Build an approved internal diagnostic panel and inspect the actual aligned features."""
from local_gate import *
import numpy as np

def feat(g,provider):
    from t001_dataset import T001BioassemblyFeaturizer
    with g.checked_reads():
        f=T001BioassemblyFeaturizer(rfm_provider=provider,banned_template_pdbs=(),
            rna_msa_index_json=MSA,rna_msa_raw_dir=RT/'rna_msa/msas',enable_prot_msa=True,
            enable_prot_template=True,enable_rna_msa=True,rna_msa_drop_prob=0.,
            rfm_drop_prob=0.,rfm_corrupt_prob=0.,stage='eval',ref_pos_augment=False,
            global_cutoff_date=CUTOFF.isoformat())
    tf=f.template_featurizer
    need(tf.global_cutoff_date_only==CUTOFF and tf.stage=='train' and tf._deterministic_eval and
            tf.online_featurizer._max_hits==4 and tf.online_featurizer._shuffle_top_k_prefiltered is None,
            'query cutoff or template sampling')
    tf.banned_template_pdbs=Positive(g.dates)
    return f

def get_input(g,f,row):
    p=row['pdb_id']
    bio=g.begin(row)
    with g.checked_reads():
        sample=f.build_sample(bio,domain=row['domain'],crop_size=100000,full_max_tokens=100000,
                 slot_seed_tag='NODE_C_W1_5|'+p,training=False,rnp_interface_safe_crop=False,
                 force_rna_msa=True,include_gt_labels=False)
    return bio,sample,f.template_featurizer._last_strict_audit


def full_bindings(g):
    ledger=strict(pinned(P/'rfm_v4_teachers_ledger.json'))['binding_tables']['eval_full_6107']
    need(ledger==dict(path=str(BIND),sha256=PINS[BIND],role='FULL_EVAL_ONLY_NEVER_TRAIN_OOF',
                      dir_sha256sums_sha256=PINS[FULL/'SHA256SUMS']),'Full ledger')
    raw=strict(pinned(BIND))
    inventory=sums(pinned(FULL/'SHA256SUMS'))
    b=raw['bindings']
    need(len(b)==6107 and set(b)=={p for p,r in g.catalog.items() if r['rfm']!='OFF'},'Full eligible set')
    for p,v in b.items():
        r=g.catalog[p]
        date(r['release_date'])
        need(r['release_date']==r['parser_release'] and re.fullmatch(r'[0-9a-z]{4}',p),'query identity')
        seq=sorted(r['rna_chains'],key=lambda s:s['asym_id_int'])
        f=FULL/'assemblies/full'/f'{p}.npz'
        need(str(f)==v['npz_path'] and inventory[str(f.relative_to(FULL))]==v['file_sha256'],'Full NPZ pin')
        need(v['pdb_id']==p and v['mode']==v['teacher']=='full' and v['temp_T']==1.0 and v['model_sha256']==RFM_SHA,'Full teacher')
        need(v['target_chain_lengths']==[s['len'] for s in seq] and v['target_asym_id_ints']==[s['asym_id_int'] for s in seq] and
             v['target_chain_shas']==[s['seq_sha256'] for s in seq],'Full query chain identity '+p)
        n=r['rna_layout_len']
        need(n<=1500 and n==sum(v['target_chain_lengths'])+8*(len(seq)-1),'layout')
        need(v['window_starts']==([0] if n<=1024 else [0,n-1024]),'starts')
    return b

def scan_full(write=True):
    import time
    setup();g=Boundary();g.metadata()
    pinned(P/'guard351.py')
    from guard351 import check_npz
    start=time.monotonic()
    b=full_bindings(g)
    n=0
    counts=collections.Counter()
    for i,(p,r) in enumerate(b.items(),1):
        f=Path(r['npz_path'])
        g.allowed.add(f)
        buf=exact(f,r['file_sha256'])
        g.allowed.remove(f)
        n+=len(buf)
        with np.load(io.BytesIO(buf),allow_pickle=False) as z:check_npz({k:z[k] for k in z.files},r)
        counts[r['window_mode']]+=1
        if i%500==0:print(i,round(time.monotonic()-start,1),flush=True)
    need(not g.denied and dict(counts)=={'full':6067,'window_1024_512_right':40},'tier totals')
    out=dict(mode='FULL_EVAL_ONLY_NEVER_TRAIN_OOF',binding_sha256=PINS[BIND],model_sha256=RFM_SHA,
             n_bindings=len(b),read_bytes=n,checks='all byte hashes + guard351.check_npz + freeze02 identity',
             per_tier=dict(counts),unbound_long_3d_retained=len(g.catalog)-len(b),
             elapsed_s=time.monotonic()-start,passed=True)
    if write:(E/'full6107_check.json').write_bytes(encode(out))
    else:
        prior=strict((E/'full6107_check.json').read_bytes())
        prior.pop('elapsed_s');out.pop('elapsed_s')
        need(encode(prior)==encode(out),'all-prior replay mismatch')
    print(out)

if __name__=='__main__':scan_full()

