"""Final read-only parent checks, legacy denominator crosswalk and independent A/B comparisons."""
from facts import *
sigs={A:'4aaeae8f2a6c47c8403815d1261974faa2fcad169d1a64fe78d8f8e4aa12e610',
      B:'a9a7e87bc4b4d56ba5ae8633f72d419b02fdb214530040b317824ec8fc9617d9',
      W:'95d5214d91273095cadf1642ac420c9d4068430784cbe2a0746c14936fb22ee3',
      DEV:'9b18f69aa29a5d18fff2652d93153e5dc784be593e625afcca755aad2e5c3795',
      DEV/'pkg_hpolish_rna':'b4ee718a02dc7bb677c6bbb5479a36952b4ba9304fe321cb803ec83c7926d82e'}
def parent(q):return verify(q,sigs[q])
def w1():
    src=read(DEV/'score/reports/a48/poses.tsv')
    z=load(W/'baseline.json')+load(W/'final.json');allrows=[]
    for b,m in itertools.product(PRED,['raw','v31','v4_allh']):
        inputs=[q for q in src if q['version']==('v4_a' if m=='v4_allh' else m) and q['base']==b and q['native_top1']=='True']
        new=[q for q in z if q['base']==b and q['mode']==m and q['rank']==1 and q['panel'] in ('C4','X4')]
        assert len(inputs)==len(new)==8
        safe=[q['target'] for q in inputs if q['safe']=='True']+[q['target'] for q in new if q['safe']]
        hit=[q['target'] for q in inputs if q['valid']=='True']+[q['target'] for q in new if q['valid']]
        allrows.append(dict(base=b,mode=m,n_dev=8,n_held=8,n_safe=len(safe),n_valid=len(hit),valid=sorted(hit)))
    assert [q['n_valid'] for q in allrows]==[1,4,4,2,4,4]
    assert [q['n_safe'] for q in allrows]==[2,16,16,2,14,14]
    put(D/'legacy.json',allrows)
    if not (D/'legacy.tsv').exists():table(D/'legacy.tsv',allrows)
def cross():
    with ProcessPoolExecutor(max_workers=4) as pool:
        report={p.name:q for p,q in zip(sigs,pool.map(parent,sigs))}
    print(report,flush=True)
    for root in [A,B]:
        pp=load(root/'cli/install.json');assert pp['wheel_sha256']==WHEEL and pp['release_manifest']==sigs[DEV]
        assert pp['package_manifest']==sigs[DEV/'pkg_hpolish_rna'] and len(pp['payload'])==11
        for name,h in pp['payload'].items():
            check(DEV/'pkg_hpolish_rna'/name,h);check(root/'cli/wheel_site'/name,h)
        assert pp['core_sha256']=='ecf32effa49d36dd5f04d01b86eba666130692b88d29db1a0222d63c0bc02019'
        assert not pp['cuda_initialized'] and pp['intraop_threads']==1
        recs=load(root/'cli/summary.json')
        assert all(recs[t]==54 for t in ['n_pairs','cif_equal','receipt_equal','returncode_equal']) and recs['n_runs']==108 and recs['all_ok']
    assert sha(A/'cli/pipeline.py')==sha(B/'cli/pipeline.py')
    check(DEV/'dist/hpolish_rna-0.1.0-py3-none-any.whl',WHEEL)
    for line in (B/'writer.sha256').read_text().splitlines():
        h,src=line.split('  ',1);check(Path(src),h)
    ranks={(v['base'],v['code'],v['seed']):v for v in load(D/'ranks.json')};assert len(ranks)==54
    for b,tab in [('v2',A/'matrix.tsv'),('v1def',B/'native.tsv')]:
        group=read(tab);assert len(group)==27
        for q in group:
            v=ranks[b,q['name'],int(q['seed'])]
            assert int(q['rank'])==v['rank'] and q.get('tape',q.get('tape_sha'))==v['tape']
            assert float(q.get('score',q.get('rank_score')))==v['score'] and q.get('raw',q.get('cif_sha'))==v['cif']
    scores=load(D/'scores.json');index={(v['base'],v['code'],v['seed'],v['mode']):v for v in scores}
    n=0
    for r in read(A/'decisions.tsv'):
        k=r['id'];s=int(r['seed']);m=r['mode'];q=index['v2',k,s,m]
        assert q['status']==r['status'] and q['rank']==int(r['rank']) and json.loads(r['reasons'])==q['reasons']
        for prefix,which in [('before_','raw'),('after_',m)]:
            for key in 'safe rr15 rr20 rp15 rp20 nb15 nb20 bond_bad flipped link_bad narrow'.split():
                assert int(r[prefix+key])==index['v2',k,s,which][key];n+=1
    assert n==1188
    for r in read(B/'cli_checks.tsv'):
        q=index['v1def',r['name'],int(r['seed']),r['mode']]
        assert q['rank']==int(r['rank']) and r['status']==q['status'] and q['pose']==r['pose']
        for k in ['safe','rr20','rp20','narrow']:assert r[k]==str(q[k])
    assert len(index)==162 and len(load(D/'secondary.json'))==162 and len(load(D/'deltas.json'))==108
    assert all(r['prot_move']==0 for r in scores)
    assert all(r['safe'] or not r['raw_safe'] for r in load(D/'deltas.json'))
    assert all(r.get('d_fnat',0)==0 and r.get('d_p15',0)==0 for r in load(D/'deltas.json'))
    counts=dict(scored=len(scores),reference_complete=sum(r['n_missing_pred']==0 for r in scores),records=sum(r['n'] for r in scores),
        frozen_records=sum(r['n_p'] for r in scores),processed_records=sum(r['n'] for r in scores if r['mode']!='raw'),
        frozen_processed=sum(r['n_p'] for r in scores if r['mode']!='raw'),cli_pairs=108,cli_calls=216,rank_checks=len(ranks),
        A_gate_fields=n,independent_gate_checks=22*2*108,paired_tapes=len(load(D/'tapes.json')),cross_max=0,
        qfit_max=max(r['c1_difference'] for r in load(D/'secondary.json')),annotations=len(list((D/'lw_calls').glob('*.json'))))
    put(D/'cross.json',dict(archives=report,counts=counts));print(counts)
if __name__=='__main__':cross();w1()
