"""CPU-only blind geometry audit before crystallographic scoring."""
from common import *
check(C/'lig_eval_core.py','557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a')
check(C/'graphs.json','eae438ed490bf2ba8b74e4209f1dd267c2f594971cb208c136a509e9ebc1d3a1')
check(C/'allatom.py','ef247a26e44ffd021872a226b61069fa307ccdf84e28ed5d15751b1dbdbebb97')
sys.path.insert(0,str(C))
import lig_eval_core as L
assert L.posebusters.__version__=='0.7.1' and set(KG)==set(L.Q)
def files(j):
    p=src(*j);o=dest(*j)
    return {'raw':p/'raw.npz','v4':o/'with_rollback.npz'}
def sub(j):
    a,k,s=j
    return D/'safety'/a/k/(str(s)+'.json')
def run(j):
    stop();a,k,s=j;fp=sub(j);p=src(*j);o=dest(*j)
    h=verify(o)['sha'];ff=files(j);sig={m:sha(path) for m,path in ff.items()}
    if fp.exists():
        row=load(fp);assert row['sig']==sig and row['manifest']==h
        return row
    assert sig['raw']==load(o/'identity.json')['source']
    report=load(o/'receipt.json');seq=L.Q[k]['seq'];key=L.Q[k]['ccd']
    u=arr(ff['raw']);v=arr(ff['v4'])
    assert set(u)==set(v) and all(eq(q,v[t]) for t,q in u.items() if t!='xyz')
    if report['status']!='accepted':assert eq(u['xyz'],v['xyz'])
    r=dict(job=j,manifest=h,sig=sig,score=load(p/'raw_conf.json')['ranking_score'],status=report['status'])
    for m,path in ff.items():
        x,z,ions=L.pred(path,k,0)
        g,detail=L.physical(x,z,ions,seq,key)
        b,det=L.pose(key,z,x,ions,seq);assert b['pb_n']==22
        g.update(b);g['safe']=bool(g['geometry_full'] and b['pb_pass'] and b['pb_complete'] and b['stereo_ok'])
        assert sum(g['sugar'+str(i)] for i in range(1,5))==g['tetra_fail']
        q=report['after' if m=='v4' else 'before']
        for t,w in [('geometry_full','safe'),('full15','nb15'),('full20','nb20'),('tetra_fail','flipped'),('bond_bad','bond_bad'),('outside_narrow','narrow'),('break_link','link_break'),('short_link','link_short')]:
            assert g[t]==q[w],(j,m,t,g[t],q[w])
        for i in range(1,5):assert g['sugar'+str(i)]==q['sugar_failures']["C%d'"%i]
        for key1 in ('pb_pass','stereo_ok','pb_complete'):assert g[key1]==q['chem'][key1],(j,m,key1)
        assert g['safe']==q['safe_with_pb']
        g.update(L.assess_probe({(i-1,n):b.astype(float) for (i,n),b in x.items()},seq))
        r[m]=g;r[m+'_details']=dict(detail,pose=det)
    put(fp,r)
    return r
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.pdb','.cif','.mmcif','.parquet','.pt') or p.is_relative_to(A/'eval') or p.is_relative_to(A/'polish'):raise PermissionError(p)
def main():
    todo=ALL[:];rows=[]
    sys.addaudithook(guard)
    with ProcessPoolExecutor(3) as pool:
        while todo:
            stop();ready=[j for j in todo if (dest(*j)/'SHA256SUMS').exists()]
            if not ready:time.sleep(5);continue
            for j,r in zip(ready,pool.map(run,ready),strict=True):
                rows.append(r);todo.remove(j)
                if len(rows)%5==0:print(stamp(),len(rows),flush=True)
    while not (D/'native.json').exists():stop();time.sleep(2)
    frozen=load(D/'native.json');by={tuple(q['job']):q for q in rows}
    assert len(by)==len(frozen)==120
    choices=[]
    for a,k in itertools.product(AA,KG):
        ordered=sorted((by[a,k,s] for s in SD),key=lambda r:(-r['score'],r['job'][2]))
        fr=[q for q in frozen if (q['arm'],q['id'])==(a,k)]
        assert len(fr)==len(ordered)==5
        used=dict(raw=False,v4=False)
        for n,(rec,v) in enumerate(zip(ordered,fr),1):
            assert rec['job'][2]==v['seed'] and rec['score']==v['score'] and n==v['rank'] and rec['manifest']==v['manifest']
            for m in used:
                ok=rec[m]['safe'] and not used[m];used[m]|=ok
                choices.append(dict(arm=a,id=k,seed=v['seed'],mode=m,rank=n,score=v['score'],native=n==1,safety=ok,passes=rec[m]['safe'],pose=rec['sig'][m],evidence=sha(sub(tuple(rec['job'])))))
    put(D/'blind_selection.json',choices);tab(D/'blind_selection.tsv',choices)
    print('LOCK_SAFETY',sha(D/'blind_selection.json'))
if __name__=='__main__':main()
