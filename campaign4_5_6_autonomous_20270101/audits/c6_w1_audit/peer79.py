"""Compare the independent sealed choice and scores with A only after both are available."""
from common import *
from blind_safety import sub
def audit():
    archive=verify(A)
    ranking=load(D/'native.json');assert len(ranking)==120
    choices={(row['arm'],row['id'],row['seed']):row for row in load(D/'blind_selection.json') if row['mode']=='v4'}
    assert len(choices)==120 and set(choices)==set(ALL)
    upper=read(A/'eval/poses.tsv');assert len(upper)==240
    rows={(r['arm'],r['id'],r['seed'],r['mode']):r for r in load(D/'scores.json')}
    assert len(rows)==240
    seen=set();maxima=collections.Counter();counts=collections.Counter()
    for z in upper:
        j=z['arm'],z['target'],int(z['seed']);m=z['version']
        ref=rows[*j,m];sel=choices[j]
        assert (j,m) not in seen;seen.add((j,m))
        assert ref['score']==float(z['ranking_score']) and int(z['rank'])==sel['rank']==ref['rank']
        assert int(z['safe_top'])==sel['safety'] and int(z['native_top'])==sel['native']==ref['native']
        assert int(z['choice_safe'])==sel['passes']
        assert z['input_sha']==load(sub(j))['sig'][m]
        counts['ranking']+=1
        for k,v in ref.items():
            if k not in z or k in ('status','rank','score','id','mode','seed','native','safety'):continue
            q=z[k]
            if v is None:assert q=='',(j,k,q)
            elif isinstance(v,(list,dict)):assert json.loads(q)==v,(j,k)
            elif isinstance(v,bool):assert int(q)==v,(j,k,v,q)
            elif isinstance(v,(float,int)):
                delta=abs(float(q)-v)
                maxima[k]=max(maxima[k],delta)
                assert delta==0,(j,m,k,v,q)
            else:assert str(v)==q,(j,m,k,v,q)
            counts['scalars_and_lists']+=1
        assert all(k in ref and k in z for k in 'lrms pli pocket_c1 c1 lddt30 pb_n pb_pass stereo_ok full15 full20 sugar1 sugar2 sugar3 sugar4 break_link short_link tetra_fail probe_clashes clashscore safe valid'.split())
    for v in ranking:
        j=v['arm'],v['id'],v['seed']
        assert sha(src(*j)/'SHA256SUMS')==v['rawfolder']
        p=A/'polish'/j[0]/j[1]/str(j[2]);q=dest(*j)
        verify(p);verify(q,v['manifest'])
        for f in ['receipt.json','with_rollback.npz']:
            assert sha(p/f)==sha(q/f),(j,f)
            counts[f]+=1
        l=load(sub(j));r=load(p/'safety.json')
        assert r['pb_version']=='0.7.1' and r['npz_sha']==v['v4hash']
        for k,x in r['metrics'].items():
            if k=='chemistry':assert x==(l['v4']['pb_pass'] and l['v4']['stereo_ok'])
            else:assert l['v4'][k]==x,(j,k)
        counts['full_physics']+=1
    pairs=read(A/'stats/pairs.tsv');assert len(pairs)==480
    our={(r['arm'],r['id'],r['mode'],r['s1'],r['s2']):r for r in load(D/'pairs.json')}
    diffs=[];checked=set()
    for r in pairs:
        key=(r['arm'],r['target'],r['version'],int(r['seed1']),int(r['seed2']))
        assert key not in checked;checked.add(key);v=our[key]
        diffs.append(dict(arm=key[0],id=key[1],mode=key[2],seed1=key[3],seed2=key[4],lig_error=abs(v['ligand']-float(r['pair_lig'])),pocket_error=abs(v['pocket']-float(r['pair_c1']))))
    assert set(our)==checked and max(max(r['lig_error'],r['pocket_error']) for r in diffs)<.0001
    assert archive['sha']==sha(A/'SHA256SUMS') and len(seen)==240
    out=dict(archive=archive,counts=counts,max_score_abs=max(maxima.values()),metrics=sorted(maxima),n_pairs=len(pairs),
      max_pair_lig_abs=max(r['lig_error'] for r in diffs),max_pair_c1_abs=max(r['pocket_error'] for r in diffs))
    put(D/'peer.json',out);tab(D/'pair_errors.tsv',diffs)
    print(dump({k:v for k,v in out.items() if k!='metrics'}))
if __name__=='__main__':audit()
