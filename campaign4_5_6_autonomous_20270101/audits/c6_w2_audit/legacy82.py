"""Use frozen §59 evaluator and pre-existing raw metrics. All new writes confined here."""
from base82 import *
sys.path.insert(0,str(R))
import score59 as old
L=D/'legacy'
old.D=L;old.ev.O=L/'measure_c4';old.ev.write=put;old.put=put;old.writable=init
inv=load(R/'inventory.json')
past={(z['slug'],z['mode']):z for f in ('baseline','final') for z in load(R/(f+'.json'))}
def score(job):
    r,mode=job;k=r['slug'];p=pinned(k);check(p,r['cif_sha'])
    save(L/'inputs'/p.name,p.read_bytes())
    if mode!='raw':
        o=dst(k,mode);a=load(o/'entry.json')
        assert a['key']==k and a['mode']==mode and a['ok'] and a['input']==sha(p)
        save(L/'pred'/mode/p.name,check(o/'final.cif',a['output']).read_bytes())
        save(L/'pred'/mode/(k+'.json'),check(o/'receipt.json',a['receipt']).read_bytes())
    y=old.measure(job)
    if (k,mode) in past:
        z=past[k,mode];assert z['pose']==y['pose']
        for t in ['safe','valid','pb_pass','probe_clashes','safe_path','false_paths','tetra_fail','full15','full20','break_link','short_link','Jrev_path','Jswap_path']:
            assert z.get(t)==y.get(t),(k,mode,t,z.get(t),y.get(t))
    return y
def stack():
    r,=[r for r in inv if r['slug']=='p0132'];k=r['slug'];assert r['target']=='8U5J_A' and r['seed']==20261242
    pri=json.loads(old.G[r['target']]['rings0']);rows=[]
    for mode in ['raw','oldV2','v4_allh','v42_allh']:
        z,n=old.together(T/r['path'],'polished' if mode=='oldV2' else 'raw')
        if mode.startswith('v4'):z['xyz']=old.metadata((dst(k,mode)/'final.cif').read_bytes())[1][None]
        x={(int(i),str(a)):v.astype(float) for i,a,v in zip(z['token'][:n],z['atom_name'][:n],z['xyz'][0,:n])}
        s=old.geom.rings(x,pri);st,=s['stacks'];a=[];b=[]
        for ring in pri:
            coords=np.array([x[i,t] for i in ring for t in 'N9 C8 N7 C5 C6 O6 N1 C2 N3 C4'.split()])
            a.append(np.mean([x[i,'O6'] for i in ring],axis=0))
            b.append(np.linalg.eigh(np.cov(coords.T))[1][:,0])
        h=np.abs(np.array(b)@(a[1]-a[0]))
        assert np.max(np.abs(h-st['heights']))<1.e-10
        rows.append(dict(mode=mode,ss1=st['heights'][0],ss2=st['heights'][1],eig1=h[0],eig2=h[1],margin=min(h)-2.7,tilt=st['tilt'],offset=max(st['offset']),path=s['path_ok'],valid=s['valid'],hits=s['hits']))
    tab(L/'stack82.tsv',rows)
if __name__=='__main__':
    for r in inv:
        p=pinned(r['slug']);save(L/'inputs'/p.name,p.read_bytes())
    vals=[];todo=[(r,m) for r in inv for m in ('raw','v4_allh','v42_allh')]
    with ProcessPoolExecutor(2) as pool:
        while todo:
            stop();jobs=[(r,m) for r,m in todo if m=='raw' or (dst(r['slug'],m)/'entry.json').exists()]
            if not jobs:time.sleep(5);continue
            for j,v in zip(jobs,pool.map(score,jobs),strict=True):
                vals.append(v);todo.remove(j)
                if len(vals)%20==0:print(stamp(),len(vals))
    assert len(vals)==402
    stack();vals.sort(key=lambda v:(v['slug'],v['mode']))
    put(L/'all.json',vals);tab(L/'all.tsv',vals);lock(L);print(stamp(),verify(L))
