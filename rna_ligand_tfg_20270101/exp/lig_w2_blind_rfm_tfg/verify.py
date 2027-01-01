"""Read-only integrity and scientific gate checks for W2 v2 blind results."""
import csv,os,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
P=D.parent/'lig_w1_d4_tfg'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(m):
    for row in m.read_text().splitlines():
        h,path=row.split('  ',1)
        assert sha(m.parent/path)==h,m.parent/path
def read(p):return list(csv.DictReader((D/p).open(),delimiter='\t'))
def load(p):return json.loads((D/p).read_bytes())
def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and __debug__
    for p in ('plan','engine','pre_resume','resume','match','calibration','polish','secondary','poses','ranks','upstream'):
        check(D/(p+'.sha256'))
    for name in ('gpubl1/gate0','gpubl2/gate0','gpubl3','gpubl3/gate0'):check(D/name/'SHA256SUMS')
    check(D/'eval/methods.sha256')
    for f in ('hpolish_v3.py','blind_chem.py','energy/guide.py'):
        assert sha(D/f)==sha(P/f)
    assert sha(D/'hpolish_v3.py')=='d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6'
    assert (D/'loop_matched.py').read_text()==(D.parent/'lig_w0_v2/src/loop_c.py').read_text().replace('rms.clamp_min(.01)','rms.clamp_min(1.e-18)')
    v=load('eval/all/coverage.json')
    assert v['rows']==v['pb_complete']==v['probe_ok']==144 and v['native_raw_exact']==12
    print('coverage',v)
    rows=load('eval/all/poses.json')
    assert len(rows)==144
    for q in rows:
        assert sha(D.parents[1]/q['source'])==q['pose_sha']
        for tag in ('details_file','annotation_file'):assert (D/'eval'/q[tag]).is_file()
        if q['arm']=='NoForce':
            old=P/'poses/v2'/q['target']/str(q['seed'])/'NoForce'/(q['state']+'.npz')
            assert q['pose_sha']==sha(old)
    repeated=(D/'repeat.log').read_text().splitlines()
    assert len(repeated)==48 and all(' exact ' in line for line in repeated)
    r=read('ratios.tsv')
    ratios=[float(q[k]) for q in r for k in ('blind_j','blind_c','j_c')]
    assert len(r)==12 and all(.9<=v<=1.1 for v in ratios)
    print('36 raw trajectories, ratios (min/max)',min(ratios),max(ratios))
    budgets=read('budgets.tsv')
    assert len(budgets)==36 and all(q['changed']=='True' and float(q['max_direct_lig_force'])==0 for q in budgets)
    print('Logged steps',sum(int(q['steps']) for q in budgets),'total seconds',sum(float(q['elapsed_s']) for q in budgets))
    for q in budgets:
        if not int(q['nzero']):continue
        log=load(D/'poses/v2'/q['target']/q['seed']/q['arm']/'steps.json')
        inactive=[(s['i'],g) for s,g in zip(log['steps'],log['guide']) if s['actual_rms']==0]
        print('zero',q['target'],q['seed'],q['arm'],q['rel'],[i for i,g in inactive])
    decisions=read('checks_all/decision_audit.tsv')
    print('Skipped/rollback',Counter(q['arm'] for q in decisions if q['skipped']=='True'),Counter(q['arm'] for q in decisions if q['rollback']=='True'))
    for q in read('checks_all/gates.tsv'):
        if q['state']=='with_rollback':print(q)
    print('PASS verification')
if __name__=='__main__':main()
