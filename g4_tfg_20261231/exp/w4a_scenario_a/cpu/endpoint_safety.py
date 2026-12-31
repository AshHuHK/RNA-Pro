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
    assert h(W/'unique_sets.json')=='3822628b10f3f71fdf3172eebdbf7c07702230cadadb130d37db69ac63547cd5'
    plan=json.loads((W/'unique_sets.json').read_text())
    entries={r['uid']:r for r in plan['entries']}
    run=TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
    assert h(run)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
    seq={r['id']:r['sequence'] for r in csv.DictReader(run.open(),delimiter='\t')}
    rows=[]
    for sha in sorted(use.glob('*/*/*/*/SHA256SUMS')):
        d=sha.parent
        name,seed,uid,tag=d.relative_to(use).parts
        if tag=='T_shuffle':continue
        assert tag in ('C','T') and name==entries[uid]['id']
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
            cache=D/f'{uid}_{tag}_{state}.json'
            digest=checks[state+'.npz']
            if cache.exists():
                cached=json.loads(cache.read_text())
                assert cached['sha']==digest
                probe=cached['probe']
            else:
                probe=allatom.assess_probe(x,seq[name])
                with cache.open('x') as f:
                    print(json.dumps(dict(sha=digest,probe=probe),allow_nan=False),file=f)
            metrics=meta[state]
            rows.append(dict(id=name,seed=seed,uid=uid,arm=tag,state=state,**metrics,**probe))
    if '--partial' in sys.argv:
        print('cached',len(rows),'endpoints')
        return
    assert len(rows)==100 and len({(z['uid'],z['arm'],z['state']) for z in rows})==100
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
    main('results')
