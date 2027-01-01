import sys,collections
from pathlib import Path as P
from dev_probe import read_cif,tools
from hpolish_rna import safety
original=safety.subprocess.run
pairs=[]
def run(*a,**kw):
    v=original(*a,**kw)
    if '-NOVDWOUT' in a[0]:
        hits={};hb=set()
        for line in v.stdout.splitlines():
            if not line.strip():continue
            q=line.split(':')
            k=tuple(sorted(q[3:5]))
            if q[2]=='hb':hb.add(k)
            if q[2]=='bo' and float(q[7])<=-.4:hits[k]=line
        pairs.extend(hits[k] for k in sorted(hits.keys()-hb))
    return v
safety.subprocess.run=run
for path in P(sys.argv[1]).glob('*/*/*/polished.cif'):
    s=read_cif(path)
    pairs.clear()
    safety.assess_probe(s,s.xyz,'on',tools)
    for pair in pairs:print('/'.join(path.parts[-4:-1]),pair,sep='\t')
