"""One-time archive after all designated runs have finished. Read each nested receipt before hashing."""
from common12 import *
from hashlib import sha256
def main(tag):
    p={'exp':E12,'audit':D}[tag]
    assert not (p/'SHA256SUMS').exists()
    if tag=='exp':
        locks();gate(p/'run1');gate(p/'posthoc1')
        checked(E12,'extra_inputs.sha256')
        assert load(E12/'run1/verified.json')['trajectories']==33
        assert (p/'run1.log').read_text().strip().endswith('COMPLETE run1 33')
        assert (p/'posthoc1.log').read_text().strip().endswith('COMPLETE posthoc1 TwoStage 3')
        for name,n in [('decoys',32),('sentinel',1),('two_stage',3)]:
            jobs=list((p/name).glob('*/*/*/SHA256SUMS'))
            assert len(jobs)==n
            for h in jobs:checked(h.parent)
    else:
        assert len(load(p/'endpoints.json'))==248 and len(load(p/'twostage_posthoc.json'))==6
        assert len(tsv(p/'cross_score.tsv'))==184 and len(tsv(p/'static.tsv'))==53
        assert (p/'VERDICT.md').is_file()
        checked(E12);checked(p,'prereg.sha256');checked(p,'extra.sha256')
    content=[]
    for f in sorted(p.rglob('*')):
        rel=f.relative_to(p)
        if not f.is_file() or 'runtime' in rel.parts or '__pycache__' in rel.parts:continue
        assert not f.is_symlink()
        content.append(sha(f)+'  '+str(rel)+'\n')
    with (p/'SHA256SUMS').open('x') as h:h.writelines(content)
    print(tag,len(content),len(checked(p)),sha(p/'SHA256SUMS'))
if __name__=='__main__':main(sys.argv[1])
