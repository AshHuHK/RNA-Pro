"""Verify locked eligibility and deduplicate non-F slots for independent controls."""
import csv,sys,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parent
sel=W/'selection/selections_locked.json'
assert hashlib.sha256(sel.read_bytes()).hexdigest()=='f442267b5afe0764a8819078873d6a1d7baab215dc67a755a33445f65149215f'
locked=json.loads(sel.read_text())
assert len(locked['targets'])==12
rows=[]
count=changed=fallback=0
for n,r in locked['targets'].items():
    slots=r['slots']
    assert not r['failures'] and slots[0]['slot']==0
    assert len({s['tape_sha'] for s in slots})==1 and all(s['eligible'] and not any(s['gates'].values()) for s in slots)
    indices=r['selected']
    a,b,c=[indices[k] for k in ('R0_Slot1','R1_Conf3D','R2_Conf3D_WithF')]
    assert a==(n!='8FYH')
    assert max(slots[a:],key=lambda x:x['ranking_score'])['slot']==b
    assert max(slots,key=lambda x:x['ranking_score'])['slot']==c
    assert c in (b,0)
    count+=len(slots)-1
    changed+=int(a!=b)
    fallback+=int(a!=0 and not c)
    print(n,a,b,c)
    for i in sorted({a,b,c}-{0}):
        item=slots[i]
        assert item['slot']==i
        rows.append(dict(id=n,seed=locked['seed'],slot=i,methods=','.join(k for k,v in indices.items() if v==i),
                    tape_sha=item['tape_sha'],directory=item['directory'],manifest_sha=item['manifest_sha256']))
assert count==44 and len(rows)==11+changed
print('slots',count,'changed',changed,'optional_F',fallback,'distinct_non_F',len(rows))
with (D/'decoy_slots.tsv').open('x') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for path in sorted((W/'oof').glob('*/*/slot*/forces.json')):
    for i,r in enumerate(json.loads(path.read_text())):
        if r['assignment_ties']>1:
            print('tie',path.relative_to(W),i+94,r['assignment_ties'],r['assignment_costs'],r.get('gap_ion_pairs'))
