from base75 import *
guard()
import inputs75
def lock():
    import rdkit
    cpuinfo()
    print('rdkit',rdkit.__version__)
    refs={A:'d0e0a6e2fcd3fcdb72c1cce8216f484771459301f9d7f0a2e2560d1f90e7c540',B:'4022204d0f0f9c4b97c85786991fa6d2612ff259094e4a62a478e1a36005d891',P:'2aa8d29f508527bc840af136cd0ccdfc4c2f7eaa49eb6ec393ecdef471fc4cc8',D.parent/'if4_a65':'37d9bdc0a9d778ea9a32b3fbf9b3975a620bab671f87bcf6bbe65622b98d3b15'}
    for q,h in refs.items():
        assert sha(q/'SHA256SUMS')==h
        for line in (q/'SHA256SUMS').read_text().splitlines():
            a,b=line.split('  ',1);assert sha(q/b)==a,b
        print('verified',q.name,h)
    ix=inputs75.index()
    for s,n,g,m,l in [('train',27,5,6,3),('dev',6,3,2,2),('w0',8,8,None,None)]:
        u=[r for r in ix if r['split']==s];assert len(u)==n
        assert len({r['block'] for r in u})==g
        if m:
            j=[r for r in u if r['joint']]
            assert (len(j),len({r['block'] for r in j}))==(m,l)
    assert len(ix)==len({r['name'] for r in ix})==41 and len({r['block'] for r in ix})==16
    assert sum(bool(r['wrong']) for r in ix)==5
    dump('groups.tsv',ix)
    dump('seeds.tsv',(dict(name=r['name'],domain=d,kind=k,seed64=number('D2-P0-v1',r['name'],d,k)) for r in ix for d in (['ref','pred'] if r['split']=='w0' else ['ref']) for k in ('rigid','flex')))
if __name__=='__main__':lock()

