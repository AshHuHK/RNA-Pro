"""CPU-constructed atomic prefixes and actual W0-format neural inputs."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
rows=json.loads((D/'input_hashes.json').read_bytes())
assert len(rows)==len({(q['name'],q['seed']) for q in rows})==12
counter=0
for r in rows:
    p=D/'results'/r['name']/str(r['seed'])/r['arm']
    data=json.loads((p/'features.json').read_bytes())
    assert len(r)==10
    for name,h in r.items():
        if name in ('seed','arm','name'):continue
        assert h==data[name]['sha256'],(p,name)
        counter+=1
print('CPU prefix matches',counter,'of',12*7)
