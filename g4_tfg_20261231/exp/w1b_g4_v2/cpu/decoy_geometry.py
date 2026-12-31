"""Count overlap with the locked Oracle for attribution of decoy effects, offline."""
from pathlib import Path
import csv,hashlib,json
D=Path(__file__).resolve().parent
p=D.parents[2]/'audits/b03_panel_audit/oracle_decoys.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
data=json.loads(p.read_bytes())
rows=[]
def memberships(q):
    return [sorted(r) for r in q],[sorted(a+b) for a,b in zip(q,q[1:])],{(i,j) for r in q for i,j in zip(r,r[1:]+r[:1])}
for n in ('7Q48','7SXP','8Q4O','8U5R_A','8TNS'):
    l,q,e=memberships(data[n]['Q'])
    for j in ('Jrev','Jswap'):
        ld,qd,ed=memberships(data[n][j])
        assert len(e)==len(ed)
        r=dict(id=n,label=j,same_directed_edges=len(e&ed),n_edges=len(e),same_layers=sum(i==k for i,k in zip(l,ld)),
               n_layers=len(l),same_octets=sum(i==k for i,k in zip(q,qd)),n_octets=len(q),
               overlap_by_gap=','.join(str(len(set(i)&set(k))) for i,k in zip(q,qd)))
        rows.append(r)
        print(*r.values())
with (D/'decoy_geometry.tsv').open('w') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
