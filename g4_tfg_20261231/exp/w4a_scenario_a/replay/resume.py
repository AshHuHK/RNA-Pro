"""Resume the same sealed jobs. Only wall-clock durations are excluded from log equality."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import run_sets as job
import numpy as np

def compare(a,b):
    result={}
    for item in ['force.npy','raw.npz','raw_ions.npz','polished.npz','polished_ions.npz']:
        def load(f):
            if item.endswith('npy'):return np.load(f,allow_pickle=False)
            with np.load(f,allow_pickle=False) as z:return z['xyz']
        arr,other=load(a/item),load(b/item)
        assert arr.dtype==other.dtype==np.float32 and arr.shape==other.shape
        md=float(np.max(np.abs(arr-other)))
        assert md==0 and job.file_sha(a/item)==job.file_sha(b/item),item
        result[item]=dict(max_diff=md,sha=job.file_sha(a/item),shape=arr.shape)
    for item in ['step_stats.json','diagnostics.json','tail.json']:
        assert job.file_sha(a/item)==job.file_sha(b/item),item
    def physical(p):
        rows=job.read(p/'forces.json')
        for row in rows:assert row.pop('force_s')>=0
        return rows
    assert physical(a)==physical(b)
    return result

if __name__=='__main__':
    job.compare=compare
    job.main()
