"""Call after §14 on a live §15 turn. Validate every locked source before any GPU run."""
from check15 import *
import hashlib
def main():
    assert not (T/'STOP').exists() and not (T/'PAUSE').exists()
    import re
    s=(T/'CHANNEL_LOG.md').read_text()
    assert re.findall(r'^## (\d+)\. (\w+)',s,re.M)[-1]==('14','codex_a')
    assert not (E15/'approved.sha256').exists()
    pin=sys.argv[1];assert len(pin)==64 and sha(A14/'SHA256SUMS')==pin and pin in s.split('## 14.')[-1]
    a=checked(A14)
    checked(E15,'locked.sha256');locks()
    gate(A14/'run1')
    watched=[]
    for j in JOBS:
        if j[0] in ('decoys','supplement'):continue
        p=folder(j);m,_=check_source(j)
        check_steps(j,m);watched.append(j)
        if j[0]!='baseline':
            assert any(str((p/v).relative_to(A14)) in a for v in ('SHA256SUMS','meta.json'))
    assert len(watched)==83
    assert len(list((A14/'results').glob('*/*/*/SHA256SUMS')))==76
    assert len(list((A14/'native').glob('*/*/SHA256SUMS')))==5
    assert len(list((A14/'results').glob('*/*/tape_restart.npz')))==7
    assert sha(A14/'SHA256SUMS')==pin and checked(A14)==a
    with (E15/'approved.sha256').open('x') as h:
        for p in (A14/'SHA256SUMS',E15/'locked.sha256'):
            print(sha(p),os.path.relpath(p,E15),sep='  ',file=h)
    print('PASS A14',len(a),pin,len(watched),'B15 inputs',sha(E15/'approved.sha256'))
if __name__=='__main__':main()
