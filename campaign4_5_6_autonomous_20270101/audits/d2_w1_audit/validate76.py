"""Verify the sealed package, chronology evidence and optionally regenerate the adjudication from both B caches."""
from base76 import *
def lock(p,h=None):
    if h:check(p,h)
    lines=p.read_text().splitlines()
    for row in lines:
        digest,name=row.split('  ',1)
        q=(p.parent/name).resolve()
        assert q.is_relative_to(T)
        check(q,digest)
    return len(lines)
def inventory():
    catalogs=[(A72,'d0e0a6e2fcd3fcdb72c1cce8216f484771459301f9d7f0a2e2560d1f90e7c540'),
              (B73,'4022204d0f0f9c4b97c85786991fa6d2612ff259094e4a62a478e1a36005d891'),
              (A,'d0a8938464aa52e725cdc618b596f328af5a160c77f6e29d4e7fb69b14714e75')]
    out=[]
    for root,sig in catalogs:
        p=root/'SHA256SUMS'
        out.append(dict(source=root.name,manifest=p.name,count=lock(p,sig),sha=sig))
    timeline=[json.loads(l) for l in (D/'timeline.jsonl').read_text().splitlines()]
    for p in [A/(k+'.lock') for k in ('pool','coverage','train_pool','fit','weights','eval','scores')]+[A/'review75/SHA256SUMS']:
        h=sha(p);events=[r for r in timeline if r['name']==p.name and r['sha']==h]
        if p.name!='SHA256SUMS':assert events
        out.append(dict(source=p.parent.name,manifest=p.name,count=lock(p),sha=h,when=events[0]['when'] if events else ''))
    return out
def same(f,rows):
    rows=list(rows)
    cols=list(dict.fromkeys(k for r in rows for k in r))
    data=io.StringIO();w=csv.DictWriter(data,fieldnames=cols,delimiter='\t',lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:dump(x) if type(x) in [list,tuple,set,dict] else x for k,x in r.items()})
    assert f.read_bytes()==data.getvalue().encode(),f
def verify():
    assert lock(D/'pre.sha256')==2
    assert lock(D/'replay.sha256')==32
    if (D/'SHA256SUMS').is_file():print('B',lock(D/'SHA256SUMS'),sha(D/'SHA256SUMS'))
    same(D/'archive_a.tsv',inventory())
    from cross76 import summarize
    from verdict76 import verify as gates
    result=summarize();result['gate_audit']=gates(result)
    for key,rows in result.items():same(D/(key+'.tsv'),rows)
    print('replicated',len(result),'tables from local replays')
    if '--full' in sys.argv:
        from coverage76 import run
        rows,clash,g,detail=run()
        for tag,q in [('coverage',rows),('clashes',clash),('stages',detail)]:same(D/(tag+'.tsv'),q)
        assert g==load(D/'decision.json')
        from training76 import train_cases,repeat
        bank=train_cases();summary=[];models=[]
        for layer in ['main','joint']:
            r,d=repeat(layer,bank);summary.extend(r);models.extend(d)
        same(D/'fit_replay.tsv',models);same(D/'train_pairs.tsv',summary)
        from controls76 import analyze
        from unsupported76 import analyze as unsupported
        same(D/'control_support.tsv',analyze());same(D/'unseen_roles.tsv',unsupported())
        print('coverage, fitting, controls PASS')
if __name__=='__main__':verify()
