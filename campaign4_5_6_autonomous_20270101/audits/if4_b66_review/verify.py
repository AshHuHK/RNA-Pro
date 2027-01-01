"""Recompute tables in memory without changing the sealed report."""
from frozen import D,z,confirm
import diagnose
import runpy
def same(q,data):
    assert (D/q).parent==D
    if q=='challenge.json':
        import json
        def stable(t):
            del t['section65']['when']
            return t
        assert stable(json.loads(data))==stable(z.load(D/q))
    else:
        assert (D/q).read_bytes()==data.encode(),q
    print(q,'ok')
if __name__=='__main__':
    import frozen
    for k,t in confirm().items():
        assert all(t['sha']==z.load(D/f)[k]['sha'] and t['n']==z.load(D/f)[k]['n'] for f in ('before.json','after.json'))
    frozen.write=diagnose.write=same
    diagnose.run()
    runpy.run_path(str(D/'challenge.py'),run_name='__main__')
    print('PASS')
