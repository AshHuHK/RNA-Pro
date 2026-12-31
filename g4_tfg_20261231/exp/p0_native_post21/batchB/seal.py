"""Verify and seal each sample so the shared replay interface can reuse batch B."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
with (D/'state_r1.json').open() as f:
    note=json.load(f)
assert note['verified_after']==note['verified_before']==4092
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
q=sorted(D.glob('8*/2026123*/metrics.json'))
assert len(q)==note['files']==18
for m in q:
    a=json.loads(m.read_text())
    assert all(h(m.parent/file)==v for file,v in a['hashes'].items())
    path=m.parent/'SHA256SUMS'
    data=''.join(f'{h(f)}  {f.name}\n' for f in sorted(m.parent.iterdir()) if f.is_file() and f.name!='SHA256SUMS')
    if path.exists():assert path.read_text()==data
    else:
        with path.open('x') as f:f.write(data)
print('batchB sealed',len(q))
