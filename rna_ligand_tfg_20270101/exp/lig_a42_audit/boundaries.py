"""Evidence only, no unpickling or model loading."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json
d=Path(__file__).resolve().parent
root=d.parents[2]
base=root/'RFMcoFold_data_recovery_20261202/K1234_rebuilt_v4'
u=root/'RFMcoFold_K1234_training_unified_v4_20261203'
vn=root/'work_rfmcofold_paper_upgrade_B_20261227/partB_vnext_v3b_k1234_clean'
nc=root/'work_rfmcofold_nc_bench_20261227'
om=root/'work_protenix_v2_rna_20261224'
rfm=root/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222'
td=om/'omniv21_runs/OmniV21_TrackA_LoRA_PhaseCyc_Clash'
external=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai')
datefile=external/'project/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
files={}
def add(p):
    if p not in files:
        with p.open('rb') as f: files[p]=hashlib.file_digest(f,'sha256').hexdigest()
    return p
def load(p):return json.loads(add(p).read_bytes())
def rows(p):return [json.loads(line) for line in add(p).read_text().splitlines() if line.strip()]
def bounds(k,records):
    ds=[r['release_date'] for r in records]
    assert min(ds) and max(ds)<='2021-09-30'
    print(k,len(ds),min(ds),max(ds))
with add(datefile).open() as f:
    dates={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader(f) if '2021-09-30'<r['Release Date']<='2025-06-30'}
add(Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/common/release_date_cache.json'))
mp=base/'splits/manifest.json'
splits=load(mp)['splits']
rc=load(u/'data/receipt.json')
assert files[mp]==rc['manifest_sha256']
print('manifest',files[mp])
post={}
for k,s in [('K1','K1'),('K23','K2'),('K4','K4')]:
    train=splits[s]['train']
    hits=[t.split(':')[0].upper() for t in train if t.split(':')[0].upper() in dates]
    post[k]=set(hits)
    for seed in (42,137):
        path=vn/'runs'/f'final_{k}_s{seed}'
        c=load(path/'contract.json')
        assert c['train_n']==len(train) and c['seed']==seed
        add(path/'final_weights.pt')
    rnet=load(root/'RFMcoFold_v4_ft_baselines_20261208/runs/ribonanzanet_ss'/s/'spec.json')
    assert rnet['train_file']==rc['splits'][s]['release_train_sha256']
    for fname in [f'stage2_nc_v2/ckpt_RFM_NC_v2_blend_{k}.pt',f'stage6_nc_v3_fusion/ckpt_HetFusion_v3_{k}.pt']:
        add(nc/fname)
    print(k,'train rows',len(train),'Post21 matched rows',len(hits),'unique PDB',len(set(hits)),'9BZ1',dates.get('9BZ1') if '9BZ1' in hits else '-')
for p in ('train_nc_data/train_pre2021_dual_nc.jsonl','monomer_hr/train_pre2021_monomers_nc.jsonl'):
    bounds(p,rows(nc/p))
corpus=load(om/'stage1a_cache/STAGE1C_XRAY_CORPUS.json')
for k in ('train','dev'):
    bounds('OmniV21 '+k,corpus[k])
    bounds('RFM temporal '+k,rows(rfm/'data'/f'omni_temporal_{k}.jsonl'))
summary=load(td/'RUN_SUMMARY.json')
print('OmniV21 best, final',summary['best_step'],summary['history'][-1]['step'])
for ck in ('ckpt_best_ema.pt','ckpt_last_full.pt'):
    print(ck,files[add(td/ck)])
print('scratch best',load(rfm/'runs/sweetspot_B_temporal_14k/DONE.json')['best_step'])
add(rfm/'runs/sweetspot_B_temporal_14k/best_scratch.pt')
for p in [nc/'src'/s for s in ['run_nc_v2_and_whsmatch.py','run_stage6_nc_v3_fusion.py','run_stage6b_export_and_arm5.py','extract_rnet_pair_feats.py']]+[
    vn/'src/train_vnext_v3_v4.py',om/'omniv21_work/stage1d_omniv21_train.py',om/'stage1c_cache_xray563.py',
    rfm/'train_rfmcofold_omni_scratch.py',rfm/'build_wave15_scratch_corpus.py',rfm/'eval_wave15_scratch.py',rfm/'sweetspot_B_temporal_14k.log']:
    add(p)
for p in ('Protenix_v1','Protenix_v3'):
    add(external/p/'protenix/data/inference/json_parser.py')
for p in ('main.py','pxmeter/metrics/rmsd.py','pxmeter/metrics/rmsd_metrics.py','pxmeter/metrics/lddt_metrics.py','pxmeter/metrics/pb_valid/core.py','pxmeter/metrics/pb_valid/energy.py','pxmeter/mapping.py'):
    add(external/'GITHUB/PXMeter'/p)
add(external/'GITHUB/FoldBench/evaluation/eval_by_ost.py')
with (d/'candidate_train_ids.tsv').open('x') as f:
    print('pdb','date','splits',sep='\t',file=f)
    for pdb in sorted(set.union(*post.values())):
        print(pdb,dates[pdb],','.join(k for k in post if pdb in post[k]),sep='\t',file=f)
with (d/'evidence.sha256').open('x') as f:
    for p,h in sorted(files.items()):print(h,p,sep='  ',file=f)
