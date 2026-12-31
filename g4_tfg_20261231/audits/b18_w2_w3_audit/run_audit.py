"""Independent end-to-end offline score on all verified trajectories."""
from check18 import *
import wave2,wave3,time
def external_check(mode,files):
    names=set(files)
    def rel(p):return str(p.relative_to(T))
    assert rel(B3/'runlist_Post21.tsv') in names
    assert (rel(OOF) in names)==(mode=='oof')
    assert (rel(SEL) in names)==(mode=='oof')
    assert (rel(HINT) in names)==(mode=='oracle')
    assert (rel(D/'w3_sequences.tsv') in names)==(mode=='negative')
    forbidden=['oof_scores','oof_labels_separate','oof_breakdown','oof_targets','OOF.md','reference/','controls.tsv','w3_reference']
    assert not any(f in p for p in names for f in forbidden)
    if mode=='oof':
        assert not any('family/' in p for p in names)
        assert len([p for p in names if p.endswith('/K2_tape.npz')])==11
def runs():
    approved=approvals()
    expected=dict(oracle=13,oof=2*approved['n_picked'],negative=26)
    stats={}
    for mode,n in expected.items():
        job=E/(mode+'1');gate0(job)
        v=load(job/'verified.json')
        assert v['queue']==mode and v['methods']==approved['methods'] and v['trajectories']==n
        assert len(v['groups'])=={'oracle':6,'oof':11,'negative':13}[mode]
        assert all(x['verified']==4092 for x in v['groups'])
        actual=[r for x in v['groups'] for r in x['samples']]
        assert len(actual)==len(set(y['path'] for y in actual))==n
        expected_paths={folder(j) for j in jobs() if folder(j).is_relative_to(E/mode)}
        if mode=='oracle':expected_paths.add(folder(('family',FAMILY[0],NEW[0],0,'sentinel')))
        assert expected_paths=={E/r['path'] for r in actual}
        for s in actual:
            assert sha(E/s['path']/'SHA256SUMS')==s['sha'];checked(E/s['path'])
        external_check(mode,v['external'])
        assert (E/(mode+'1.log')).read_text().rstrip().endswith('COMPLETE '+mode+'1 '+str(n))
        stats[mode]=dict(n=n,seconds=v['elapsed_s'],manifest=sha(job/'SHA256SUMS'),external=v['external'])
    return stats
def cross_cpu(results):
    records=[]
    mapping={'all_clash_lt15':'full_lt15','all_clash_lt20':'full_lt20','ion_clash_lt15':'ion_lt15','ion_clash_lt20':'ion_lt20',
       'clash_lt15':'lt15','clash_lt20':'lt20','o3p_gt2':'break_gt2','o3p_lt13':'short_lt13','o3p_missing':'missing_link',
       'c1_chirality_nonpos':'c1_wrong','ccd_bond_outliers':'outliers','ccd_bonds':'bonds','all_safety_ok':'safe7_full',
       'added_H':'added_H','probe_clashes':'probe_clashes','probe_atoms':'probe_atoms'}
    for group,n in [('oof',88),('family',36)]:
        p=A17/'cpu'/(group+'_safety.tsv')
        if not p.is_file():continue
        data=tsv(p)
        assert len(data)==n
        expected={(r['id'],r['seed'],(T/r['source']).parent.name,r['stage']):r for r in results
            if r['phase']==group and (T/r['source']).is_relative_to(A17)}
        assert len(expected)==n
        for u in data:
            key=u['id'],int(u['seed']),u['arm'],u['state']
            z=expected.pop(key)
            diff={x:(u[x],str(z[y])) for x,y in mapping.items() if u[x]!=str(z[y])}
            assert not diff,(key,diff)
            records.append(dict(phase=group,id=z['id'],seed=z['seed'],arm=u['arm'],stage=z['stage'],n_equal=len(mapping),
                                probe_diff=abs(z['clashscore']-float(u['clashscore']))))
        assert not expected
    if records:output('cross_safety',records)
    print('cross safety',len(records),'fields',len(mapping),'Probe max',max([r['probe_diff'] for r in records],default=None))
def audit():
    start=time.monotonic();locks(True)
    summary=runs();sentinel=cross()
    print('CROSS',sentinel)
    grid=list(jobs())
    assert len(set(grid))==len(grid)==124+2*len(selected())
    assert len({folder(j) for j in grid})==len(grid)
    rs=[];nprev=0
    baseline={(r['id'],r['entity'],r['stage']):r for r in load(B12/'endpoints.json') if
          r['seed']==SEED and ((r['entity']=='K2' and r['arm']==Z) or (r['entity']=='RNA' and r['arm']=='RepairOnlyV2'))}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,scores in zip(grid,pool.map(score,grid)):
            q,k,s,n,u=j
            if q=='oof' and u in BASE:
                for r in scores:
                    archive=baseline[k,u,r['stage']]
                    assert all(r[f]==archive[f] for f in ('pred_sha','tape','valid','safe_path_full','full_lt15','full_lt20','clashscore','rms_core_AA'))
                    nprev+=1
            rs.extend(scores)
            print('SCORED',len(rs),*j,scores[1]['safe7_full'],scores[1].get('safe_valid_full'),scores[1].get('paths'))
    assert nprev==48
    assert len(rs)==2*len(grid)
    assert sum(r.get('layers')==4 and r['variant']=='Q' and r['stage']=='polished' for r in rs)==4
    for r in rs:
        if r['phase']=='oof' and r['variant'] in ('Q','K2') and r['stage']=='polished':
            chosen=load(SEL)['targets'][r['id']]['slots'][r['slot']]
            assert r['safe7_full']==chosen['eligible'] and r['ranking_score']==chosen['ranking_score']
    cross_cpu(rs);wave2.report(rs)
    negative=[r for r in rs if r['phase']=='negative']
    assert len(negative)==52
    with ProcessPoolExecutor(max_workers=3) as pool:
        wave3.report([row for a in pool.map(wave3.comparison,negative) for row in a])
    locks(True)
    dump('cross',sentinel);dump('execution',summary)
    dump('inputs',{str(p.relative_to(T)):dict(sha=sha(p/'SHA256SUMS'),n=len(checked(p))) for p in [A11,A17,E,B3,B6,B9,B12,B15]})
    print('PASS',len(rs),time.monotonic()-start)
if __name__=='__main__':audit()
