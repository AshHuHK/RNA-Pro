"""Verify a finished Node C run before publishing any checksums."""
from pathlib import Path
import sys,os,json,math,hashlib,statistics,collections,datetime,subprocess,fcntl
R=Path(__file__).resolve().parent
H=R.parent.parent
P=H/'phase0_full250630'
src=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rfmcofold_250630_20261225/src')
sys.path.insert(0,str(src))
grid=[3500,7000,10500,14000]
def file_sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,s):
    tmp=p.with_name('.'+p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(s)
    os.replace(tmp,p)
def read(p):return json.loads(p.read_text())
def validate_update(row,number):
    assert row['step']==number and len(row['slots'])==2
    assert 0<=row['peak_gib']<=70 and 0<row['lr']<=.000301 and row['seconds']>0
    assert 0<=row['grad_norm'] and math.isfinite(row['grad_norm'])
    for s in row['slots']:
        assert 1<=s['L']<=1024 and math.isfinite(s['loss']) and math.isfinite(s['grad_norm']) and s['grad_norm']>=0
    json.dumps(row,allow_nan=False)

def validate_contract(f,contract):
    assert f in (1,2) and contract['seed']==20261231+f
    assert contract['grid']==grid and contract['steps']==14000 and contract['n_rows']==[0,12890,12639][f]
    assert contract['max_layout_len']==1024 and contract['mode']=='T3'
    assert contract['msa_policy']=='PHYSICALLY_DISABLED_ZERO_MSA_V4'
    assert Path(contract['manifest_path'])==P/f'rfm_v4_manifests_8515/v4_fold{f}_train.jsonl'
    assert Path(contract['feature_index'])==P/'rfm_v4_features_delta/feature_index_v4_nomsa.json'
    assert contract['fit']['training_pairs']>0

def main(f):
    import torch
    torch.set_num_threads(2)
    d=R/f'fold{f}'
    assert __debug__ and (R/f'fold{f}.exit').read_text().strip()=='0'
    contract=read(d/'contract.json')
    validate_contract(f,contract)
    assert read(d/'thermo_fit.json')==contract['fit']
    summary=read(d/'summary.json')
    assert summary['n_rows']==contract['n_rows'] and summary['steps']==14000 and summary['peak_reserved_gib']<=70
    json.dumps(summary,allow_nan=False)
    telemetry=summary['nomsa_telemetry']
    assert telemetry['clean_files_opened']>0
    assert all(telemetry[k]==0 for k in ('msa_files_opened','msa_arrays_loaded','msa_nonzero_mask_count','msa_nonzero_value_count'))
    counts=collections.Counter()
    lengths,losses,norms,durations=[],[],[],[]
    ids={r['id'] for r in map(json.loads,Path(contract['manifest_path']).open())}
    assert len(ids)==contract['n_rows']
    for num,r in enumerate(map(json.loads,(d/'updates.jsonl').open()),1):
        validate_update(r,num)
        norms.append(r['grad_norm'])
        durations.append(r['seconds'])
        for s in r['slots']:
            assert s['id'] in ids
            losses.append(s['loss'])
            lengths.append(s['L'])
            counts[s['source']]+=1
    assert len(norms)==14000 and len(losses)==28000 and max(norms)>0
    checkpoints=[]
    for k in grid:
        name=f'step{k}.pt'
        p=d/name
        ck=torch.load(p,map_location='cpu',weights_only=False)
        assert ck['step']==k and ck['contract']==contract
        assert ck['live'] and ck['live'].keys()==ck['ema'].keys()
        for n,v in ck['live'].items():
            assert torch.isfinite(v).all() and torch.isfinite(ck['ema'][n]).all()
            assert v.shape==ck['ema'][n].shape
        assert ck['optimizer']['state'] and sum(ck['sampler'].count.values())==2*k
        assert all(torch.isfinite(v).all() for state in ck['optimizer']['state'].values() for v in state.values() if isinstance(v,torch.Tensor))
        assert all(ck[q].dtype==torch.uint8 and ck[q].numel()>0 for q in ('cpu_rng','cuda_rng'))
        checkpoints.append(dict(step=k,file=name,bytes=p.stat().st_size,sha256=file_sha(p),keys=len(ck['live'])))
        del ck
    result=dict(fold=f,status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                checkpoints=checkpoints,updates=len(norms),slots=len(losses),sources=counts,nomsa=telemetry,
                loss_min=min(losses),loss_max=max(losses),last100_slot_mean=statistics.mean(losses[-200:]),
                grad_max=max(norms),grad_median=statistics.median(norms),mean_step_s=statistics.mean(durations),
                peak_gib=summary['peak_reserved_gib'],longest_sample=max(lengths),checked_inputs=file_sha(R/'inputs.sha256'))
    write(d/'final_audit.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    checks=''.join(f'{file_sha(d/name)}  {name}\n' for name in ['summary.json','contract.json','thermo_fit.json','updates.jsonl','final_audit.json'])
    checks+=''.join(f"{it['sha256']}  {it['file']}\n" for it in checkpoints)
    subprocess.run(['sha256sum','--strict','--quiet','-c','-'],cwd=d,input=checks,text=True,check=True)
    write(d/'SHA256SUMS',checks)
    print('AUDIT PASS',f,file_sha(d/'SHA256SUMS'),flush=True)

if __name__=='__main__':
    f=int(sys.argv[1])
    with (R/f'fold{f}.audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(f)
