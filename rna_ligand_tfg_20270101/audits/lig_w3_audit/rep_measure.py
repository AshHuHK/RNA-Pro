"""CPU-only scoring for the prior single-RNA and ion panels. No rank changes."""
from tools55 import *
import inspect
from concurrent.futures import ProcessPoolExecutor
assert sha(OLD/'SHA256SUMS')=='949dc429d5fa3a3a910a908f75ce5632bbf524938237ffcfd19a4849b3e592d7'
import lig as ev,scoring as sc
L=ev.L
ev.O=D/'one_ligand'
ev.write=put
sc.X=D
sc.put=put
# Rebind only the prediction filename in the former frozen ion evaluator.
def ion_measure(job):
    row,path=job
    src=inspect.getsource(sc.measure_ions)
    old="I/'results'/k/str(r['seed'])/a/'raw.npz'"
    assert src.count(old)==1
    f={};exec(compile(src.replace(old,'chosen_path'),'<prediction_path_only>','exec'),dict(vars(sc),chosen_path=path),f)
    return f['measure_ions'](row)[0]
def single(jobs,annotate=False):
    ev.O.mkdir(exist_ok=True);(D/'lw').mkdir(exist_ok=True)
    plan={h:(q,h,k) for q,h,k in jobs}
    skip=sum((ev.O/(h+'.json')).exists() for h in plan)
    print('unique',len(plan),'cached',skip)
    with ProcessPoolExecutor(max_workers=3) as pool:
        future=None
        if annotate:
            batch=[(None,k,k) for k in sorted({k for _,_,k in jobs})]+[(q,k,h) for q,h,k in plan.values()]
            future=pool.submit(sc.annotations,batch)
        for i,c in enumerate(pool.map(ev.metrics,plan.values()),1):
            if i%25==0:print(i,'of',len(plan),flush=True)
        if future:print('annotated',future.result())
def info(q):
    k=q['target'];p=q['panel'];m=q['base'];s=str(q['seed']);a=q['arm']
    if p=='W0':root=A48/'poses'/m/k/s/'NoForce'
    elif p=='C4':root=(U if m=='v2' else C)/'poses'/m/k/s/'NoForce'
    else:root=I/'results'/k/s/a
    hist=D/'history'/p/m/k/s/a
    raw=root/'raw.npz';sig=sha(raw)
    with np.load(raw,allow_pickle=False) as v:src=dict(v)
    for ver,folder in [('v31',hist)]+([('v30',root)] if p!='D2' else []):
        log=load(folder/'polish.json')
        assert sig==log['raw_sha']==q['raw_sha']
        if ver=='v31':assert log['kernel']==sha(D/'hpolish_v3_1.py')
        assert log['rollback']==bool(log['why']) and log['skipped']==log['raw']['safe']
        assert log['with_rollback_sha']==log[('raw' if log['rollback'] else 'fixed_budget')+'_sha']
        if log['skipped']:assert log['with_rollback_sha']==sig
        for st in (['raw'] if ver=='v31' else [])+['fixed_budget','with_rollback']:
            path=raw if st=='raw' else folder/(st+'.npz')
            h=sha(path);assert h==log[st+'_sha']
            with np.load(path,allow_pickle=False) as v:
                assert all(eq(v[t],src[t]) for t in src if t!='xyz') and v['xyz'].dtype==np.float32 and np.isfinite(v['xyz']).all()
                dx=v['xyz'][0].astype(float)-src['xyz'][0].astype(float)
            rna=src['token']<len(L.Q[k]['seq'])
            assert L.norm(dx[rna]).max()<1.48002
            if p=='D2':assert (dx[~rna]==0).all()
            else:
                dl=dx[~rna];assert L.norm(dl).max()<.22002 and L.norm(dl-dl.mean(0)).max()<2.e-5
            entry=dict(q,method='raw' if st=='raw' else ver,state=st,pose_sha=h,skip=False if st=='raw' else log['skipped'],
                    rollback=False if st=='raw' else log['rollback'],why=[] if st=='raw' else log['why'])
            yield entry,path,log['raw' if st=='raw' or st=='with_rollback' and log['rollback'] else 'fixed_budget']
def originals():
    records={}
    for p,rows in [('W0',load(B49/'poses.json')),('C4',load(OLD/'v1def_scores.json')+load(OLD/'v2_scores.json')),('D2',load(OLD/'ion_seeds.json'))]:
        for r in rows:
            if p=='W0' and r['arm']!='NoForce':continue
            a=r['arm'] if p=='D2' else 'NoForce';k=r['target']
            key=(p,r['base'],k,r['seed'],a,r.get('state','raw'))
            assert key not in records
            records[key]=r
    assert len(records)==234
    return records
def score():
    source=originals();compute=[];jobs=[];ions={};groups=[]
    for key,r in source.items():
        p,m,k,s,a,state=key
        if state!='raw':continue
        q=dict(panel=p,base=m,target=k,seed=s,arm=a,rank=r['rank'],raw_sha=r.get('pose_sha') or r['raw_sha'])
        for z,path,gate in info(q):
            h=z['pose_sha']
            groups.append((z,path,gate))
            if p=='D2':
                ions[h]=(dict(z,raw_sha=h),path)
            else:jobs.append((path,h,k))
    assert len(jobs)==360 and len(groups)==414
    single(jobs)
    byion={k:ion_measure(job) for k,job in ions.items()}
    tested=0
    for z,path,gate in groups:
        k=z['target'];h=z['pose_sha'];p=z['panel']
        if p=='D2':
            r=byion[h]
            metric={t:v for t,v in r.items() if t not in z}
            for key in ('all_safe_f1_2','all_safe_f1_3','tp2','tp3'):assert key in metric
        else:
            v=load(ev.O/(h+'.json'))
            assert v['target']==k and v['sha']==h
            metric=v['m'];assert metric['pb_n']==22 and metric['pb_complete'] and metric['probe_ok']
            for key in ('pb_pass','pb_complete','stereo_ok'):assert metric[key]==gate['chem'][key]
        z.update(metric)
        for k1,k2 in [('full20','nb20'),('full15','nb15'),('safe','safe'),('tetra_fail','flipped'),('outside_narrow','narrow'),('bond_bad','bond_bad')]:
            assert z[k1]==gate[k2],(path,k1,z[k1],gate[k2])
        z['safe_narrow']=z['safe'] and z['outside_narrow']==0
        if z['method']!='v31':
            target=source[p,z['base'],k,z['seed'],z['arm'],z['state']]
            assert (target.get('pose_sha') or target['raw_sha'])==h
            for key in set(metric)&set(target):
                assert metric[key]==target[key],(path,key,metric[key],target[key])
                tested+=1
        compute.append(z)
    print('checked W0 C4 V3.0 & raw, D2 raw',tested,'exact field matches')
    put(D/'history_scores.json',compute);table(D/'history_scores.tsv',compute)
if __name__=='__main__':score()
