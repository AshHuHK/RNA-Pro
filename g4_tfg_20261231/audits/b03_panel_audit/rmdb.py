"""Metadata-only audit of two local public RDAT files."""
import re
from census import HERE,ROOT,load,source,save,SRC
qs={k:v['seq'] for k,v in load(HERE/'reference/index.json').items() if v['panel']=='Post21'}
out={}
for mod in ['DMS','2A3']:
    f=source(ROOT/f'RFMcoFold_P0B_shape_20261210/raw_shape/archii/ARCHII_{mod}_0000.rdat')
    n=0;hits={k:[] for k in qs}
    with f.open() as stream:
        for line in stream:
            if not line.startswith('ANNOTATION_DATA:'): continue
            m=re.search(r'\bsequence:([A-Za-z]+)',line)
            if not m: continue
            n+=1
            seq=m[1].upper().replace('T','U')
            for k,q in qs.items():
                if q in seq: hits[k].append([line.split()[0],int(q==seq)])
    out[mod]=dict(annotations_with_sequence=n,contains=hits)
save('rmdb.json',dict(summary=out,sha256=SRC))
print(out)
