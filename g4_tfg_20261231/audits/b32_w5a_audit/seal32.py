"""Create or verify only B32 archives. No overwrites."""
from common32 import *
from pathlib import Path
def files(root):
    assert root in (E,D)
    found={}
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p==root/'SHA256SUMS':continue
        if set(p.relative_to(root).parts)&{'runtime','__pycache__'}:continue
        assert p.resolve()==p
        found[str(p.relative_to(root))]=sha(p)
    return found
def seal(root):
    data=files(root)
    with (root/'SHA256SUMS').open('x') as f:
        for path,h in data.items():f.write(h+'  '+path+'\n')
        f.flush();os.fsync(f.fileno())
    assert checked(root)==data
def verify(root):
    z=checked(root);assert files(root)==z
    print(root.name,len(z),sha(root/'SHA256SUMS'))
def validate():
    method_locks()
    assert load(E/'gpu1/verified.json')['verified_after']==4092
    assert (E/'gpu1.log').read_text().strip().splitlines()[-1].startswith('COMPLETE 61 runs')
    assert len(list((E/'results').rglob('SHA256SUMS')))==61
    for f in ('prereg','readout','endpoint_method','tables_method','wrong'):
        checked(D,f+'.sha256')
    assert 'Full repeat identical 322' in (D/'repeat.log').read_text()
    assert 'Final decisions' in (D/'report32_complete.log').read_text()
    assert len(rows(D/'gates.tsv'))==12 and len(rows(D/'selections.tsv'))==744
    assert len(rows(D/'trace.tsv'))==161 and len(rows(D/'endpoints.tsv'))==322
    assert len(rows(D/'rank_check.tsv'))==186
    for p in E.rglob('SHA256SUMS'):checked(p.parent)
    for name in ('original','wrong'):
        z=load(D/(name+'_locked.json'))
        assert all(sha(T/p)==pin for p,pin in z['reads'].items())
    for p in [E/'README.md',D/'README.md',D/'VERDICT.md']:assert p.is_file()
if __name__=='__main__':
    validate()
    if sys.argv[1]=='exp':seal(E)
    verify(E)
    if sys.argv[1]=='audit':seal(D)
    if sys.argv[1]!='exp':verify(D)
