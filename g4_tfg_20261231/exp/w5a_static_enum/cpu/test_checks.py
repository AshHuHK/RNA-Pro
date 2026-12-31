"""CPU test on allowed prior predictions only, without labels or saved metrics."""
from pathlib import Path
import os,json
import numpy as np
import checks

def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('input should have been rejected')

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    p=Path(__file__).resolve().parents[2]/'w4a_scenario_a/results/8K7W_A/20261231/u18/T'
    with np.load(p/'raw.npz',allow_pickle=False) as z:
        seq=''.join(b for i,b in sorted(dict(zip(z['token'],z['res_name'])).items()))
    for label in ('raw','polished'):
        x,ions,g,probe=checks.evaluate(p,label,seq)
        assert ions.dtype==np.float32 and ions.shape==(2,3)
        assert all(type(i) is int and type(a) is str and v.dtype==np.float32 and v.shape==(3,)
                   for (i,a),v in x.items())
        assert probe['probe_atoms']==probe['added_H']+len(x) and probe['added_H']>0
        assert probe['clashscore']==1000*probe['probe_clashes']/probe['probe_atoms']
        assert g['all_clash_lt20']==g['clash_lt20']+g['ion_clash_lt20']
        print(label,json.dumps(dict(safety=g,probe=probe),allow_nan=False))
    assert g['all_safety_ok']
    def run(y,ions=ions):return checks.safety(y,ions,seq)
    assert run(x,np.empty((0,3),np.float32))['all_safety_ok']
    mirror=run({k:-v for k,v in x.items()},-ions)
    assert mirror['c1_chirality_nonpos']==len(seq) and not mirror['all_safety_ok']
    for dist,want15,want20 in [(1.49,1,1),(1.5,0,1),(2.,0,0)]:
        p2=np.array([[1000.,0.,0.],[1000.,dist,0.]],dtype=np.float32)
        out=run(x,p2)
        assert out['ion_clash_lt15']==want15 and out['ion_clash_lt20']==want20
        assert out['safety_ok'] and out['all_safety_ok']==(want20==0)
    clash=run(x,np.stack([x[0,"C1'"],x[1,"C1'"]]))
    assert clash['ion_clash_lt15']>=2 and not clash['all_safety_ok']
    y=x.copy()
    y[0,"O3'"]=x[1,'P'].copy()
    assert run(y)['o3p_lt13']>0
    y[0,"O3'"]=x[1,'P']+np.array([20,0,0],dtype=np.float32)
    assert run(y)['o3p_gt2']>0 and run(y)['ccd_bond_outliers']>0
    y=x.copy()
    y[0,"C1'"]=x[1,"C1'"].copy()
    assert run(y)['clash_lt15']>0
    y.pop((0,"C1'"))
    expect_error(lambda:run(y))
    expect_error(lambda:run(x,ions.astype(np.float64)))
    expect_error(lambda:checks.evaluate_rna(p,'polished',seq))
    expect_error(lambda:checks.evaluate(p,'raw','U'+seq))
    print('PASS FP32 RNA, seven gates, K-RNA and K-K collisions, Probe and malformed inputs')

if __name__=='__main__':
    main()
