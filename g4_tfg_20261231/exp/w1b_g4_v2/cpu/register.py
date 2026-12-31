"""Compare observed cWW registers against Native under the same tape, offline."""
import sys, csv
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'offline'))
from score import geom,SEQ,coord,ROOT,reference,digest
out=[]
with (D.parent/'offline/rows.tsv').open() as h:
    rows=list(csv.DictReader(h,delimiter='\t'))
for r in rows:
    key={k:r[k] for k in ['id','seed','entity','arm','eff_amp','label']}
    n=key['id']
    folder='{entity}_{arm}_a'.format(**key)+f"{round(100*float(key['eff_amp'])):02d}"
    file=ROOT/n/key['seed']/folder/(key['label']+'.npz')
    assert digest(file)==r['sha']
    x=coord(file,SEQ[n])
    seq=SEQ[n]
    ref,y,native,initial,_=reference(n,int(key['seed']))
    current=geom.cww(x,seq,range(len(seq)))
    assert len(current)==int(r['cww']) and len(initial)==int(r['native_cww'])
    assert sum(p in initial for p in current)==int(r['retained'])
    additions=[(i,j) for i,j in current if [i,j] not in initial]
    hist=Counter(i+j for i,j in current)
    def fmt(pairs):return ','.join(f'{seq[i]}{i}-{seq[j]}{j}' for i,j in pairs)
    out.append(dict(key,native=len(initial),current=len(current),retained=int(r['retained']),
                    additions=len(additions),pair_list_0based=fmt(current),new_pairs_0based=fmt(additions),
                    native_pairs_0based=fmt(initial),index_sum_histogram=dict(sorted(hist.items()))))
if '--final' in sys.argv:assert len(rows)==184
with (D/'register.tsv').open('w') as f:
    w=csv.DictWriter(f,list(out[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(out)
for q in out:
    if q['label']=='polished' and q['arm']=='Arm_AntiTrapV2':print(q)
