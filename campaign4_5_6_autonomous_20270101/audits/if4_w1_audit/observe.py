"""Timestamp the peer's published sources, freeze files and the appearance of results, without opening result payloads."""
from base69 import *
import time
prev={}
q=D/'timeline.jsonl';writable(q)
with q.open('x') as out:
    for _ in range(2700):
        stop()
        snap={}
        for p in sorted(A.iterdir()):
            if p.is_symlink() or p.name.startswith('.') or p.name=='runtime':continue
            t=p.stat()
            snap[p.name]=[None] if p.is_dir() else [t.st_size,t.st_mtime_ns,sha(p) if t.st_size<2000000 and (p.suffix in ('.py','.sha256','.md','.sh') or p.name=='SHA256SUMS') else None]
        new={k:v for k,v in snap.items() if prev.get(k)!=v}
        if new:print(dump(dict(utc=stamp(),updates=new)),file=out,flush=True)
        prev=snap
        state=load(T/'state.json')
        if state['next_section']!=68 or (D/'end_observation').exists():break
        time.sleep(4)
