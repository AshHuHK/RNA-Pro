"""Offline annotations with frozen RNApolis, FR3D and comparator. Every input has a reference visibility mask."""
from facts import *
def run(wait=False):
    check(D/'lw.py','3395554ad27edfa7a583c4a116e7da719ac11038b88361f1146a42899c822391')
    todo={'ref_'+k for k in cases}|{tag(b,k,s)+'_'+m for b,k,s,m in itertools.product(PRED,cases,SEEDS,MODES)}
    assert len(todo)==171
    cache={}
    with subprocess.Popen(['bash','annotate.sh','lw.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as worker:
        while todo:
            stop();available=sorted((p for p in (D/'lw_input').glob('*.json') if p.stem in todo),key=lambda p:(not p.stem.startswith('ref_'),p.name))
            if not available:
                if not wait:break
                time.sleep(4);continue
            for q in available:
                stop()
                inp=load(q);k=inp.pop('id');assert k==q.stem
                h=hb(dump(inp).encode());out=D/'lw_calls'/q.name
                if out.exists():
                    v=load(out);assert v['id']==k and v['input_hash']==h
                elif h in cache:v=dict(cache[h],id=k)
                else:
                    print(dump(dict(inp,id=k)),file=worker.stdin,flush=True)
                    v=json.loads(worker.stdout.readline());assert v['id']==k
                    v['input_hash']=h
                assert set(map(tuple,v['rna']))&set(map(tuple,v['fr']))==set(map(tuple,v['joint']))
                cache[h]=v;put(out,v);todo.remove(k)
                print(k,len(v['rna']),len(v['fr']),len(v['joint']),len(todo),flush=True)
        worker.stdin.close();assert worker.wait(timeout=90)==0
    print(stamp(),'distinct',len(cache),'remaining',len(todo))
if __name__=='__main__':run('follow' in sys.argv)
