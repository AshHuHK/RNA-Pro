"""After scoring, compare B's measurements against the separately archived §11 A tables."""
from common12 import *
def compare(rs,preview=False):
    tab=tsv(A11/'offline/rows.tsv')
    if not preview:assert len(tab)==184
    records={(r['id'],r['seed'],r['entity'],r['arm'],r['budget'],r['stage']):r for r in rs}
    fields={'all15':'full_lt15','all20':'full_lt20','all_safety_ok':'safe7_full','ccd_bond_outliers':'outliers',
        'ccd_bonds':'bonds','clash_lt15':'lt15','clash_lt20':'lt20','c1_chirality_nonpos':'c1_wrong','added_H':'added_H',
        'hits':'hits','valid':'valid','rings':'n_ring','complete':'complete','path_ok':'path_ok','safe_path':'safe_path_full',
        'ext_hits':'ext_hits','ext_rings':'ext_n_ring','ext_valid':'ext_valid','ion_clash_lt15':'ion_lt15','ion_clash_lt20':'ion_lt20',
        'o3p_gt2':'break_gt2','o3p_lt13':'short_lt13','o3p_missing':'missing_link','probe_atoms':'probe_atoms',
        'probe_clashes':'probe_clashes','safe_valid':'safe_valid_full','safety_ok':'safe7','sha':'pred_sha','tape':'tape','vjps':'vjps'}
    out=[];seen=set()
    for r in tab:
        key=(r['id'],int(r['seed']),r['entity'],r['arm'],float(r['budget']),r['label'])
        assert key not in seen
        seen.add(key)
        if preview and key not in records:continue
        z=records[key]
        bad={k:(r[k],z[v]) for k,v in fields.items() if r[k]!=str(z[v])}
        f=T/z['source']
        ion=sha(f.with_name(z['stage']+'_ions.npz')) if z['entity']!='RNA' else ''
        assert r['ion_sha']==ion
        assert not bad,(key,bad)
        out.append(dict(id=z['id'],seed=z['seed'],entity=z['entity'],arm=z['arm'],eff_amp=z['budget'],stage=z['stage'],
            matched=len(fields)+1,core_diff=abs(float(r['core'])-z['rms_core_AA']),c1_diff=abs(float(r['RMS_C1'])-z['rms_C1']),
            probe_diff=abs(float(r['clashscore'])-z['clashscore']),cww_A=int(r['cww']),cww_B=z['n_cww']))
    print('A rows checked',len(out),'discrete fields',len(fields)+1,
          {k:max(r[k] for r in out) for k in ['core_diff','c1_diff','probe_diff']},'cww disagree',sum(r['cww_A']!=r['cww_B'] for r in out))
    if not preview:output('cross_score',out)
if __name__=='__main__':
    if 'preview' in sys.argv:
        from check12 import jobs,score
        grid=[j for j in jobs() if (folder(*j)/'SHA256SUMS').exists() and j[0] in ['7Q48','7SXP','8U5R_A','8TNS'] and j[1]==S0]
        with ProcessPoolExecutor(max_workers=3) as pool:
            data=[r for rs in pool.map(score,grid) for r in rs]
        compare(data,True)
    else:compare(load(D/'endpoints.json'))
