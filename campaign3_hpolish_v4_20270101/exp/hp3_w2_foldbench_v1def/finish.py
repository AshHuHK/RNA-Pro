"""Final experiment-level check. Predictions only. Rank by unrounded model score."""
import sys,json,os,hashlib,csv,statistics,itertools
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parents[1]
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and not any((T/t).exists() for t in ('STOP','PAUSE'))
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(path,manifest='SHA256SUMS'):
    done=set()
    for line in (path/manifest).read_text().splitlines():
        h,p=line.split('  ',1);q=path/p
        assert q.resolve().is_relative_to(D) and sha(q)==h and q not in done
        done.add(q)
    return sha(path/manifest)
def load(f):return json.loads(f.read_bytes())
def run():
    for p in ('engine.sha256','pipeline.sha256'):check(D,p)
    check(D/'src')
    for run,model,n in [('gpuv2a','v2',1),('gpuv1a','v1def',28)]:
        path=D/run;check(path);check(path/'gate0')
        block=load(path/'verified.json');assert block['verified_after']==4174 and len(block['inventory'])==n
        for r in block['inventory']:
            folder=D/r['path'];assert check(folder)==r['sha'];check(folder/'predictions')
            assert r['sentinel']==(folder==D/'sentinel_fb01'/model)
            if not r['sentinel']:assert model=='v1def' and folder==D/'results'/r['name']/str(r['seed'])
            m=load(folder/'meta.json')
            assert m['native_randn_verified']==401 and m['native_rotations_verified']==200 and len(set(load(folder/'steps.json')))==200
            assert m['tape_sha']==sha(folder/'tape.npz')==r['tape_sha']
            assert m['cif_sha']==r['cif_sha']==sha(folder/'raw.cif')==sha(folder/'predictions'/(r['name']+'_sample_0.cif'))
            assert m['ranking_score']==r['rank_score']==load(folder/'predictions'/(r['name']+'_summary_confidence_sample_0.json'))['ranking_score']
    summary=load(D/'cli/summary.json')
    assert summary['all_ok'] and summary['n_inputs']==27 and summary['n_pairs']==54 and summary['n_runs']==108
    rows=[];paired=[]
    for ix in range(1,10):
        k=f'fb{ix:02}';samp=[]
        for s in range(20270201,20270204):
            root=D/'results'/k/str(s);m=load(root/'meta.json')
            samp.append(dict(name=k,seed=s,score=m['ranking_score'],atoms=m['atoms'],n_protein=m['n_protein'],n_rna=m['n_rna'],
                       raw=m['cif_sha'],tape=m['tape_sha'],conf=m['conf_sha'],trace=m['trace_sha'],elapsed_s=m['elapsed_s']))
        for rank,z in enumerate(sorted(samp,key=lambda r:(-r['score'],r['seed'])),1):
            rows.append(dict(z,rank=rank))
            for mode in ['v31','v4_allh']:
                out=D/'cli/outputs'/k/str(z['seed'])/mode;v=load(out/'pair.json')
                assert v['ok'] and v['input_sha256']==z['raw']
                for rep in ['first','repeat']:
                    q=out/rep;check(q)
                    assert v['output_sha256']==sha(q/'polished.cif')
                    assert v['receipt_sha256']==sha(q/'receipt.json')==sha(q/'stdout.log')
                t=load(out/'first/receipt.json')
                assert not t.get('error') and t['after']['frozen_move']==0.
                paired.append(dict(name=k,seed=z['seed'],rank=rank,mode=mode,status=t['status'],reasons=','.join(t['reasons']),rc=v['first_returncode'],
                   n_rna=z['n_rna'],n_protein=z['n_protein'],raw=z['raw'],pose=v['output_sha256'],receipt=v['receipt_sha256'],**{k:t['after'][k] for k in ('safe','narrow','rr20','rp20','frozen_move')}))
    assert len(rows)==len({v['tape'] for v in rows})==27 and len(paired)==54
    for f,a in [('native.tsv',rows),('cli_checks.tsv',paired)]:
        if (D/f).exists():assert [list(map(str,r.values())) for r in a]==list(csv.reader((D/f).read_text().splitlines(),delimiter='\t'))[1:]
        else:
            assert not (D/'SHA256SUMS').exists()
            with (D/f).open('x') as fp:
                w=csv.DictWriter(fp,list(a[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(a)
    print('PASS',len(rows),len(paired),sum(q['atoms'] for q in rows),sum(q['n_protein'] for q in rows),summary['by_mode'])
if __name__=='__main__':run()
