"""Re-check without writing the historical input, candidate trees, predictions or manifests."""
import json,csv,sys
from base69 import D,T,A,load,read,sha,check
def verify():
    import gate69, countercheck
    assert countercheck.archive()==load(D/'archive_a.json')
    assert countercheck.displacement()==load(D/'dose_challenge.json')
    assert len(countercheck.receptor())==24
    def tab(p,arr):
        prev=read(p)
        assert len(prev)==len(arr) and all(str(x.get(k) if x.get(k)!=None else '')==v or
            (isinstance(x.get(k),list) and json.loads(v)==x[k]) for y,x in zip(prev,arr) for k,v in y.items()),p
    def verifyjson(p,data):assert data==load(p)
    gate69.table=tab;gate69.put=verifyjson
    gate69.run()
    assert not read(D/'new_blind_panel.tsv') and not load(D/'release_gate.json')['deployable']
    q=D/'assembly_candidates'
    assert len(read(q/'new_blind_panel.tsv'))==len(read(q/'review.tsv'))==4
    assert all(len(r)==2 for r in read(q/'new_blind_panel.tsv'))
    if "--full" in sys.argv:
        import replay
        replay.put=verifyjson
        for key in gate69.keys:
            for stage in "ab":replay.run(key,stage)
    import subprocess
    subprocess.run([sys.executable,"-B",__file__,"--panel"],check=True)
    print("PASS")
def verify_panel():
    q=D/"assembly_candidates"
    import panel69
    rs=panel69.screen();a,b,c=panel69.assemble()
    import base69
    for p,rows in [(D/'eligibility.tsv',rs),(q/'new_blind_panel.tsv',a),(q/'review.tsv',b)]:
        old=read(p);assert len(old)==len(rows)
        assert all((base69.dump(x[k]) if type(x[k]) in (tuple,list,dict,set) else str(x[k]))==s for x,y in zip(rows,old) for k,s in y.items()),p
    assert c==load(q/'frozen_ccd.json')
    print('PASS')
if __name__=='__main__':
    if '--panel' in sys.argv:verify_panel()
    else:verify()
