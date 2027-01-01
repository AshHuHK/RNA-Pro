"""Second complete independent replay. Build weighted numerator before normalization mass, as in locked model."""
from order76 import *
NEW=D/'runtime'/'same_order'
if __name__=='__main__':
    invariant_inputs();locks(A/'eval.lock','371b1196946bfc4f7d41b54d77df4900d39687993be909e82bcd1e19a763a701')
    sc.forward=swapped
    sc.WORK=NEW;NEW.mkdir()
    graphdb()
    # Distribute large and small jobs, no change to within-job ordering or batch shape.
    def work(job):
        _,name=job
        k=frame(name)
        return int(rows[name,'ref']['n'])*k['v'].numel()*len(receptor(k))
    todo=sorted(jobs(),key=work,reverse=True)
    assert len(todo)==16
    with ProcessPoolExecutor(6) as pool:list(pool.map(sc.replay,todo))
