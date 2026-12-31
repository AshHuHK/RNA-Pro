"""Post-lock safety only. Uses predicted coordinates and sequence, no ring labels."""
import os,sys,hashlib,json,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
W=D.parent
TEAM=W.parents[1]
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(TEAM/'audits/b06_p0_and_kernel_audit'))
import allatom
allatom.D=D
def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(p):
    return dict(reversed(r.split('  ',1)) for r in (p/'SHA256SUMS').read_text().splitlines())
def main(group):
    use=W/group
    locked=W/'selection'
    assert h(locked/'selections_locked.json')==manifest(locked)['selections_locked.json']
    run=TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
    assert h(run)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
    seq={r['id']:r['sequence'] for r in csv.DictReader(run.open(),delimiter='\t')}
    rows=[]
    for sha in sorted(use.glob('*/*/*/SHA256SUMS')):
        d=sha.parent
        name,seed,tag=d.relative_to(use).parts
        checks=manifest(d)
        assert all(h(d/k)==v for k,v in checks.items())
        meta=json.loads((d/'meta.json').read_text())
        assert meta['name']==name and str(meta['seed'])==seed
        for state in ('raw','polished'):
            with np.load(d/(state+'.npz'),allow_pickle=False) as r:
                u=r['xyz'][0]
                assert u.dtype==np.float32 and np.isfinite(u).all()
                assert [seq[name][i] for i in r['token']]==list(r['res_name'])
                x=dict(zip(zip(r['token'].tolist(),r['atom_name'].tolist()),u))
                assert len(x)==len(u)
            probe=allatom.assess_probe(x,seq[name])
            metrics=meta[state]
            rows.append(dict(id=name,seed=seed,arm=tag,state=state,**metrics,**probe))
    assert len(rows)==(88 if group=='oof' else 36)
    with (D/(group+'_safety.tsv')).open('x') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for state in ('raw','polished'):
        r=[v for v in rows if v['state']==state]
        cols=('all_safety_ok','all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20','o3p_gt2',
              'o3p_lt13','o3p_missing','c1_chirality_nonpos','ccd_bond_outliers')
        print(group,state,len(r),{k:sum(q[k] for q in r) for k in cols},
              np.mean([q['clashscore'] for q in r],dtype=np.float32),sum(q['clashscore']>0 for q in r))
    print('tools',{k:h(allatom.TOOLS/k) for k in ('reduce','probe','reduce_wwPDB_het_dict.txt')})
if __name__=='__main__':
    assert sys.argv[1] in ('oof','family')
    main(sys.argv[1])
