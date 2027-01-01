from base76 import *
import time
seen={}
with (D/'timeline.jsonl').open('x',buffering=1) as h:
    while True:
        stop()
        for f in sorted(A.glob('*')):
            if not f.is_file() or f.suffix not in ('.py','.md','.lock','.time','.sha256','.sh') and f.name!='SHA256SUMS':continue
            try:
                info=f.stat()
                if info.st_size>10485760:continue
                key=f.name;hash=sha(f)
                if seen.get(key)!=hash:
                    print(dump(dict(when=stamp(),mtime=info.st_mtime,name=key,n=info.st_size,sha=hash)),file=h);seen[key]=hash
            except FileNotFoundError:continue
        if (A/'SHA256SUMS').is_file() or (D/'runtime/end').is_file():break
        time.sleep(4)
