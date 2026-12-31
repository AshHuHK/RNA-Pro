"""Registry pinned to the two Phase 0 manifests. CPU only."""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
TEAM=Path(__file__).resolve().parents[3]
P0=TEAM/'exp/p0_native_post21'
A=('7Q48','7Q6L','7QA2','7SXP','8FYH','8Q4O')
B=('8TNS','8EYU_A','8F0N_A','8K7W_A','8U5J_A','8U5R_A')
ROOTS={**dict.fromkeys(A,'batchA'),**dict.fromkeys(B,'batchB')}
PIN={'batchA':'e5979f08eae024a3c8da0c463db1b6b5b70a45b9fe07c36f288b2a5c4734d0a5',
     'batchB':'865f1ed08bc9aec432d4d7d5d42487f88866da438bc0a6528c455bef223f6420'}
def sha(p):return sha256(p.read_bytes()).hexdigest()
@lru_cache
def manifest(batch):
    path=P0/batch/'SHA256SUMS'
    assert sha(path)==PIN[batch]
    return {Path(k):h for h,k in (s.split('  ',1) for s in path.read_text().splitlines())}
def ref_for(name,seed):
    batch=ROOTS[name]
    sub=Path(name)/str(seed)
    ref=P0/batch/sub
    for key in ['tape.npz','native.npz','SHA256SUMS']:
        assert sha(ref/key)==manifest(batch)[sub/key],(name,seed,key)
    return ref
if __name__=='__main__':
    assert len(ROOTS)==12
    for n in A+B:
        for s in (20261231,20261232,20261233):
            r=ref_for(n,s)
            print(n,s,ROOTS[n],sha(r/'tape.npz'))
    print('PASS')
