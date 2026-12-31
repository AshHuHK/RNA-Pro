from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parents[1]
def read(p):return json.loads((D/p).read_bytes())
def edges(q):
    return {(a,b) for row in q for a,b in zip(row,row[1:]+row[:1])}
p=D/'selection/selections_locked.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='8ea37e042eb66ac9b18e83053778d967be75901b8c5f8ede59939bf8a3636084'
doc=read('selection/selections_locked.json')['targets']
pool=read('candidates_P6plus2.json')['targets']
targets=read('verify/choices.json')['Jswap']
output=[]
for name,slot in targets:
    rows=pool[name]['slots']
    q=rows[slot-1]['rings']
    j=[row.copy() for row in q]
    j[0][0],j[1][1]=j[1][1],j[0][0]
    assert len(edges(q)-edges(j))==len(edges(j)-edges(q))==4
    assert not any(edges(j)==edges(r['rings']) for r in rows)
    rev=[[x[0]]+x[:0:-1] for x in q]
    hits=[r['slot'] for r in rows if edges(r['rings'])==edges(rev)]
    rec=doc[name]['slots'][str(slot)]
    print(name,slot,'Jrev',hits,'cmd', [rec[k] for k in ('self_path','self_rings','self_edges','coord_contacts')])
    output.append(dict(id=name,slot=slot,Jswap=j,Jrev=rev,Jrev_in_pool=hits,tape_sha=rec['tape_sha']))
for k in (6,8):
    opts=[z for v in doc.values() for s,z in v['slots'].items() if 0<int(s)<=k]
    print(k,len(opts),'safe',sum(r['safe'] for r in opts),'safe cmd >=1',sum(r['safe'] and r['self_rings']>=1 for r in opts),'safe cmd path',sum(r['safe'] and r['self_path'] for r in opts))
with (D/'verify/controls_needed.json').open('x') as f:json.dump(output,f,indent=2)
