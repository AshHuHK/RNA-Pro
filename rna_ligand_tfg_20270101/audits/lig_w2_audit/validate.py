"""Read-only consistency checks of final evidence, including strict vs narrow success and family denominators."""
from common import *
import ast
def check():
    stop()
    for p in X.glob('*.py'):ast.parse(p.read_text())
    for p in ['protocol.sha256','adapter.sha256']:verify(X,p)
    d=X/'tables';out=load(d/'summary.json');gate=load(d/'judgment.json')
    checks=load(X/'checked.json')
    assert len(checks['artifacts'])==4 and not any(r['extra'] for r in checks['artifacts'])
    assert all(checks[x]['n_diff']==0 for x in ['a51','b49','v2'])
    assert len(read(X/'crosscard.tsv'))==12
    assert len(read(X/'negative_controls.tsv'))==144
    assert len(read(X/'compactness.tsv'))==144
    assert len(read(X/'delivered.tsv'))==288 and len(read(X/'quality.tsv'))==8
    assert len(read(X/'headroom.tsv'))==24
    assert len(read(X/'d2_top1.tsv'))==18 and len(read(X/'d2_summary.tsv'))==12
    assert len(read(X/'ion_sensitivity.tsv'))==36 and len(read(X/'ion_seeds.tsv'))==18
    assert len(read(X/'dose.tsv'))==36 and len(read(X/'calibration.tsv'))==4
    assert len(gate['criteria'])==5 and len(gate['primary'])==2
    jobs=[('v2','D4','v2',36),('v1def','D4','v1def',36),('blind','D1','v2',144)]
    for file,task,model,n in jobs:
        rows=load(X/(file+'_scores.json'))
        assert len(rows)==n and len({(r['target'],r['arm'],r['seed'],r['state']) for r in rows})==n
        assert len(set(r['family'] for r in rows))==4
        for r in rows:
            assert r['pb_complete'] and r['pb_n']==22 and r['probe_ok'] and not r['pb_missing']
            assert r['pb_pass']==(not r['pb_failed'])
            assert r['stereo_ok']==(r['lig_chiral_fail']==r['lig_ez_fail']==0)
            assert r['full15']<=r['full20']
            assert r['tetra_fail']==sum(r['sugar'+str(j)] for j in (1,2,3,4))
            safe=(r['pb_pass'] and r['stereo_ok'] and not any(r[t] for t in
               ('full15','full20','missing_link','short_link','break_link','tetra_fail','bond_bad')))
            assert safe==r['safe'] and r['valid']==(r['lrms']<2 and safe)
            assert r['valid_narrow']==(r['valid'] and r['outside_narrow']==0)
            assert r['valid_plus']==(r['valid_narrow'] and r['margin'])
            assert 0<=r['pli']<=1 and 0<=r['lddt30']<=1 and math.isfinite(r['lrms'])
        for a in out['arms']:
            if (a['task'],a['model'])!=(task,model):continue
            q=[r for r in rows if (task=='D4' or r['arm']==a['arm']) and r['state']==a['state'] and
               (a['rule']=='paired' or r['w0_rank' if a['rule']=='fixed' else 'rank']==1)]
            assert len(q)==a['n']==(12 if a['rule']=='paired' else 4)
            for k in ('full15','full20','probe_clashes','valid','valid_narrow','valid_plus','safe','geo2','pb_pass'):
                assert sum(r[k] for r in q)==a[k]
            for k in ('pli','lddt30','c1','lrms'):
                assert abs(math.fsum(t[k] for t in q)/len(q)-a[k])<1.e-12
        print(file,len(rows),'PB',sum(r['pb_complete'] for r in rows),'Probe',sum(r['probe_ok'] for r in rows))
    print('verified report')
if __name__=='__main__':check()
