"""Write a new top-level manifest once. Include nested controls, exclude scratch trees."""
from pathlib import Path
from hashlib import sha256
import sys,json
here=Path(__file__).resolve().parent
team=here.parents[1]
targets={'exp':team/'exp/w1_pilot_decoys','audits':here}
def archive(tag):
    p=targets[tag]
    out=p/'SHA256SUMS'
    assert not out.exists() and not (team/'STOP').exists()
    if tag=='exp':
        v=json.loads((p/'run1/verified.json').read_text())
        assert v['verified_after']==4092 and sum(r['count'] for r in v['groups'])==21
        assert v['sentinel']['equal_forces']==34
        assert len(list((p/'decoys').glob('*/*/*/SHA256SUMS')))==20
        assert len(list((p/'sentinel').glob('*/*/*/SHA256SUMS')))==1
        assert (p/'run1.log').read_text().strip().endswith('COMPLETE run1 groups 6 trajectories 21')
    else:
        assert len(json.loads((p/'endpoints.json').read_text()))==164
        assert (p/'cross_eval.tsv').read_text().count('\n')==119
    content=[]
    for f in sorted(p.rglob('*')):
        rel=f.relative_to(p)
        if not f.is_file() or 'runtime' in rel.parts or '__pycache__' in rel.parts:continue
        assert not f.is_symlink() and f!=out
        content.append(sha256(f.read_bytes()).hexdigest()+'  '+str(rel)+'\n')
    with out.open('x') as t:t.writelines(content)
    print(tag,len(content),sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':archive(sys.argv[1])
