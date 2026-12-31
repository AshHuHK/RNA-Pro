"""Check receipts and make a one-time immutable manifest for each completed independent tree."""
from common15 import *
def main(tag):
    p={'exp':E15,'audit':D}[tag]
    assert not (p/'SHA256SUMS').exists()
    locks(True,tag=='audit')
    if tag=='exp':
        gate(p/'run1');gate(A14/'run1')
        cross()
        m=load(p/'run1/verified.json')
        assert m['trajectories']==64 and m['verified_after']==4092
        assert len(m['groups'])==18 and all(g['verified']==4092 and g['rng_exact'] for g in m['groups'])
        assert len(set(g['restart'] for g in m['groups'] if g['restart']))==7
        assert (p/'run1.log').read_text().strip().endswith('COMPLETE run1 64')
        for name,n in [('decoys',58),('sentinel',1),('supplement',5)]:
            jobs=list((p/name).glob('*/*/*/SHA256SUMS'))
            assert len(jobs)==n
            for h in jobs:checked(h.parent)
    else:
        assert len(load(p/'endpoints.json'))==292
        for name,count in [('cross_score',166),('oof_scope',11),('oof_scores',44),('oof_targets',12),
             ('effects_by_seed',230),('admission',4),('decoy_detail',116),('generalization',28),('restart',14),('bond_changes',146),('compaction',174)]:
            assert len(tsv(p/(name+'.tsv')))==count,name
        assert (p/'VERDICT.md').is_file()
        checked(p,'prereg.sha256');checked(p,'oof_candidates.sha256');checked(p,'methods.sha256')
    content=[]
    for f in sorted(p.rglob('*')):
        rel=f.relative_to(p)
        if not f.is_file() or 'runtime' in rel.parts or '__pycache__' in rel.parts:continue
        assert not f.is_symlink()
        content.append(sha(f)+'  '+str(rel)+'\n')
    with (p/'SHA256SUMS').open('x') as h:h.writelines(content)
    print(tag,len(content),len(checked(p)),sha(p/'SHA256SUMS'))
if __name__=='__main__':main(sys.argv[1])
