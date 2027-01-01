"""CPU-only provenance audit. No import of any model code, checkpoint reads, or structure files."""
import hashlib,json,csv,sys,os
from pathlib import Path
from collections import defaultdict
from datetime import date
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
HERE=Path(__file__).resolve().parent
CHANNEL=HERE.parents[2]
ROOT=CHANNEL.parent
assert CHANNEL.name=='team_rfm_protenix_g4_tfg_20261231'
LW=ROOT/'work_rfm_lw_ssadapter_20261221'
F=LW/'wave14_rfmcofold_omni_20261222'
O=LW/'wave15_overnight_omni_20261222'
MAIN=O/'data'
Q=CHANNEL/'audits/lig_b43_review/w0_inputs.tsv'
files={}
def read(file):
    assert file.suffix in {'.py','.md','.json','.jsonl','.tsv','.log'}
    b=file.read_bytes()
    key=str(file.relative_to(ROOT))
    files[key]=hashlib.sha256(b).hexdigest()
    return b.decode()
def table(name,rows):
    with (HERE/name).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader(); w.writerows(rows)
def norm(s):return s.upper().replace('T','U')
qs={x['id']:norm(x['seq']) for x in csv.DictReader(read(Q).splitlines(),delimiter='\t')}
assert len(qs)==8 and files[str(Q.relative_to(ROOT))]=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
sources=[
    LW/'train_rfm_lw.py',LW/'train_rfm_lw_v2_conv.py',
    LW/'dir3_cond_rfm_lw_20261222/train_cond_rfm_lw.py',
    LW/'wave13_omni_data_20261222/rebuild_firewall_v3_chainlevel.py',
    F/'train_rfmcofold_omni.py',O/'train_rfmcofold_omni_scratch.py',O/'build_wave15_scratch_corpus.py',
    LW/'wave17_lora_upperbound_20261223/train_ssadapter_lora_temporal.py',
    LW/'wave18_stage1_omnihinge_v4_20261223/train_omnihinge_v4.py',
    LW/'wave21_real_cryoem_and_shape_20261224/extract_and_infer_rfmcofold_wave21.py',
    ROOT/'work_rfmcofold_nc_bench_20261227/src/train_and_eval_2d_nc.py',
    ROOT/'work_rfmcofold_vnext_20261226/src/train_vnext_v3.py',
    ROOT/'work_rfmcofold_v4_g4_20261230/README.md',
    LW/'FINAL_REPORT_WAVE15_OVERNIGHT_OMNI_SCRATCH_AND_3D.md']
for path in sources: read(path)
m14=['omni_temp_rnp0','omni_temp_rnp10_k23','omni_temp_rnp15','omni_temp_rnp30']
m15=['flagship_B_temporal_48k','pilot_A_pure0_s1','pilot_A_pure0_s2',
     'pilot_B_anneal_s1','pilot_B_anneal_s2','pilot_C_protect_s1','pilot_D_film_s1','pilot_D_film_s2','sweetspot_B_temporal_14k']
rows=[]
for stage,base,tags in [('W14',F,m14),('W15',O,m15)]:
    for tag in tags:
        p=base/'runs'/tag
        info=json.loads(read(p/'DONE.json'))
        assert info['tag']==tag and info['manifest']=='temporal'
        best=max(info['history'],key=lambda r:r['dev']['score'])
        assert best['step']==info['best_step'] and best['dev']['score']==info['best_dev_score']
        ck=p/('best_rfm_omni.pt' if stage=='W14' else 'best_scratch.pt')
        assert ck.is_file() and ck.stat().st_size>0
        if stage=='W14':
            assert info['train_counts']['mc_replay']==1099
            log=read(base/('train_'+tag+'.log'))
            assert 'best_rfm_lw_v2.pt' in log and 'mc_replay=1099' in log
            flag='warm-start RFM-LW v2 + MC replay'
        else:
            log=read(base/(('pilot_'+tag.split('_')[1]+'_'+tag.split('_')[-1] if tag.startswith('pilot_') else tag)+'.log'))
            assert 'k23=214, mc=1003, cb_pos=1336, cb_neg=695, aux=674' in log and 'mc=24' in log
            assert not '[RESUMED]' in log
            flag='K23 + MC + chainbreak + aux + MC dev'
        rows.append(dict(stage=stage,tag=tag,steps=info['steps'],best_step=info['best_step'],
                         best_score=info['best_dev_score'],scheme=info.get('scheme',''),no_aux_eligible='no',
                         reason=flag,path=str(ck.relative_to(ROOT))))
table('run_metadata.tsv',rows)
print('temporal runs',len(rows),'no-aux eligible',sum(r['no_aux_eligible']=='yes' for r in rows))
def kmers(s,k):
    return {s[i:i+k] for i in range(len(s)-k+1) if set(s[i:i+k])<=set('ACGU')}
def audit(name,rows):
    print(name,len(rows),min(x['release_date'] for x in rows),max(x['release_date'] for x in rows))
    seqs={norm(s) for x in rows for s in x['sequences']}
    assert not set(qs)&{x['pdb'].upper() for x in rows}
    for target,q in qs.items():
        qr={k:kmers(q,k) for k in (18,20)}
        obs={k:set() for k in qr}
        for x in rows:
            for s in map(norm,x['sequences']):
                for k in qr:
                    if any(token in s for token in qr[k]): obs[k].add(x['pdb'].upper())
        yield dict(panel=name,id=target,length=len(q),same_sequence=int(q in seqs),
            query_contained=int(any(q in s for s in seqs)),n_pdb18=len(obs[18]),n_pdb20=len(obs[20]),
            exact_witness=','.join(sorted({x['pdb'].upper() for x in rows if q in map(norm,x['sequences'])})),
            witness18=','.join(sorted(obs[18])[:3]),witness20=','.join(sorted(obs[20])[:3]))
pairs=[]
for role in ['train','dev']:
    rows=[json.loads(l) for l in read(MAIN/('omni_temporal_'+role+'.jsonl')).splitlines() if l.strip()]
    assert all(date.fromisoformat(r['release_date'])<=date(2021,9,29) for r in rows)
    pure=[r for r in rows if r['context'] in ['pure_mono','pure_multi']]
    pairs+=list(audit('pure_'+role,pure))
    if role=='train':
        assert len(pure)==1095
        candidate=[r for r in rows if r['context'] in ['pure_mono','pure_multi'] or r.get('is_structured_rnp')]
        assert len(candidate)==1691
        pairs+=list(audit('pure_struct_rnp_train',candidate))
table('sequence_overlap.tsv',pairs)
for row in pairs:
    if row['n_pdb18']:print(row)
with (HERE/'sources.sha256').open('x') as out:
    for k,h in sorted(files.items()):print(h,k,sep='  ',file=out)
