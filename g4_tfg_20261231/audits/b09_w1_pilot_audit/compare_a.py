"""Compare independently rebuilt results only after scoring. Fail closed on discrete disagreements."""
from report import *
import csv,sys
A8=T/'work/a08_eval'
def rows(name):
    with (A8/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def compare(rs):
    checked(A8)
    rec={(r['id'],r['seed'],r['arm'],r['budget'],r['stage']):r for r in rs}
    check=rows('pilot.tsv')+rows('ions.tsv')
    assert len(check)==118
    delta=[]
    fields={'hits':'hits','valid':'valid','rings':'n_ring','safe_valid':'safe_valid_full','ext_valid':'ext_valid',
            'all15':'full_lt15','all20':'full_lt20','safe':'safe7_full','clash_lt15':'lt15','clash_lt20':'lt20',
            'o3p_gt2':'break_gt2','o3p_lt13':'short_lt13','o3p_missing':'missing_link',
            'c1_chirality_nonpos':'c1_wrong','safety_ok':'safe7','ccd_bond_outliers':'outliers','ccd_bonds':'bonds',
            'ion_clash_lt15':'ion_lt15','ion_clash_lt20':'ion_lt20','all_safety_ok':'safe7_full','tape':'tape','sha':'pred_sha'}
    for a in check:
        key=(a['id'],int(a['seed']),a['arm'],float(a['budget']),a['label'])
        z=rec[key]
        bad={k:[a[k],z[t]] for k,t in fields.items() if a[k]!=str(z[t])}
        assert not bad,(key,bad)
        d=dict(id=key[0],seed=key[1],arm=key[2],budget=key[3],stage=key[4],matched_fields=len(fields))
        for col,v in {'core':'rms_core_AA','RMS_C1':'rms_C1','clashscore':'clashscore','ccd_min':'bond_min','ccd_max':'bond_max'}.items():
            d[col]=abs(float(a[col])-z[v])
        d.update(cww_A=int(a['cww']),cww_B=z['n_cww'])
        delta.append(d)
    diff={c:max(r[c] for r in delta) for c in ('core','RMS_C1','clashscore','ccd_min','ccd_max')}
    print('rows',len(delta),'fields',len(fields),'max abs discrepancy',diff,'cww discrepancy',sum(r['cww_A']!=r['cww_B'] for r in delta))
    return delta
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='test':
        grid=[j for j in jobs() if j[3] not in (J1,J2,'Native')]
        with ProcessPoolExecutor(max_workers=3) as pool:
            data=[row for result in pool.map(score_job,grid) for row in result]
        compare(data)
    else:
        assert not (B9/'SHA256SUMS').exists()
        out('cross_eval',compare(load(B9/'endpoints.json')))
