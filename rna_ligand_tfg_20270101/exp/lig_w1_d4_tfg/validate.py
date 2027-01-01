"""Read-only downstream audit. Uses only frozen per-trajectory statistics and hashes."""
from collections import Counter
from pathlib import Path
import csv,hashlib,json,statistics as st
D=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(p):
    for line in p.read_text().splitlines():
        h,f=line.split('  ',1)
        assert sha(p.parent/f)==h,p.parent/f
def read(file):return list(csv.DictReader((D/file).open(),delimiter='\t'))
def load(p):return json.loads((D/p).read_bytes())
def main():
    for f in ('plan','upstream','polish','d4','analysis','blocks','ranks','oracle','dose','native','diag'):
        manifest(D/(f+'.sha256'))
    for s in ('labels','check_blocks','probe_audit','energy','gpua2','gpua2/gate0'):
        manifest(D/s/'SHA256SUMS')
    for t in ['methods','smoke']:manifest(D/'eval'/(t+'.sha256'))
    for loc in ['lig_w0_v1def','lig_w0_v2']:manifest(D.parent/loc/'SHA256SUMS')
    manifest(D.parents[1]/'audits/lig_w0_triage/SHA256SUMS')
    for mode,n,skip,roll in [('native',48,11,4),('all',93,11,23)]:
        c=load('eval/'+mode+'/coverage.json')
        assert c['rows']==c['pb_complete']==c['probe_ok']==n*3 and c['native_raw_exact']==48
        z=read('checks_'+mode+'/decision_audit.tsv')
        assert len(z)==n and sum(q['rollback']=='True' for q in z)==roll and sum(q['skipped']=='True' for q in z)==skip
        assert len({(q['base'],q['target'],q['seed'],q['arm']) for q in z})==n
        for q in load('eval/'+mode+'/poses.json'):
            assert sha(D.parents[1]/q['source'])==q['pose_sha']
            for tag in ['details_file','annotation_file']:assert (D/'eval'/q[tag]).is_file()
    for m,n in [('native',48),('oracle',45)]:
        log=(D/('repeat_'+m+'.log')).read_text().splitlines()
        assert len(log)==n and all(' exact ' in line for line in log)
    rows=read('checks_all/top1_changes.tsv')
    for model in ('v2','v1def'):
        z=[r for r in rows if r['base']==model and r['state']=='with_rollback']
        assert len(z)==len({r['family'] for r in z})==8
        before={r['target'] for r in z if r['before_valid']=='True'}
        after={r['target'] for r in z if r['after_valid']=='True'}
        assert before=={'8Q6N'} and before<after and len(after-before)==2
        assert all(r['before_safe']=='False' or r['after_safe']=='True' for r in z)
        diff=st.mean(float(r['dpli']) for r in z)
        assert diff>=-.01
        print(model,'D4 improved',sorted(after-before),'net ΔPLI',diff)
    out=load('eval/all/poses.json')
    for stage in ('raw','with_rollback'):
        z=[r for r in out if r['diagnostic'] and r['state']==stage]
        print(stage,len(z),min(r['lrms'] for r in z),sum(r['valid'] for r in z))
        assert len(z)==45 and not any(r['geo2'] for r in z)
    print('D4 raw, fixed, rollback reproduced. ORACLE DIAGNOSTIC received zero strict successes.')
    print('all validation checks passed')
if __name__=='__main__':main()
