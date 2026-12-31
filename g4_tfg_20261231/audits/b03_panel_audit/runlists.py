"""Export only immutable identifiers and sequences for inference. Do not export observed masks."""
from census import *
for part in ('Pre21','Post21'):
    seq=load(RF/'evidence/g4_sets/data/sequences.json')
    q=tsv(HERE/(part+'.tsv'))
    assert len(q)==12
    data=[]
    for r in q:
        assert split(r['ordinal1'])==part and seqhash(seq[r['id']])==r['sha256']
        data.append(dict(id=r['id'],sequence=seq[r['id']],sha256=r['sha256']))
    table('runlist_'+part+'.tsv',data)
