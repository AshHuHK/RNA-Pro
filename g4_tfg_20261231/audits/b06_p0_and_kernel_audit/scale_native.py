"""Independent offline readout of sealed predictions from batch A/B, plus isolated ion controls."""
from pathlib import Path
import csv,json,hashlib,sys,math
from collections import Counter,defaultdict
from statistics import mean,median
from itertools import combinations
import numpy as np
D=Path(__file__).resolve().parent
T=D.parents[1]
B3=T/'audits/b03_panel_audit'
P0=T/'exp/p0_native_post21'
ION=T/'exp/p0_ion_pilot'
sys.path.insert(0,str(B3))
from census import sha,table,load,tsv
import evaluate as frozen
import bonds,allatom
IDX=load(B3/'reference/index.json')
EXT={r['id']:json.loads(r['Q']) for r in tsv(B3/'extended_reference.tsv')}
IDS=[r['id'] for r in tsv(B3/'runlist_Post21.tsv')]
A=set('7Q48 7Q6L 7QA2 7SXP 8FYH 8Q4O'.split())
SEEDS=[20261231,20261232,20261233]
NAMES=['lt15','lt20','break_gt2','short_lt13','missing_link','out152_170','c1_wrong','outliers','probe_clashes']
FIELDS=['rms_core_AA','rms_core_C1','rms_C1','tm_C3_fixed','lddt30','lddt15','clashscore','cww_f1','cww_extra','core_cww',
        'edge_recall','ring_recall','safe_ring_recall','ext_safe_ring_recall','ext_rms_core_AA','plddt','ranking_score']
def dump(name,d):
    (D/name).write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
def verify(folder):
    checks={}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        assert sha(folder/n)==h,n
        checks[n]=h
    return checks
def mask_check(f,ref=None,nextra=0):
    with np.load(f) as u:
        assert set(u.files)=={'schedule','eps0','eps','rotation','translation','sample_id'}
        n=u['eps0'].shape[1]
        assert u['eps0'].shape==(1,n,3) and u['eps'].shape==(200,1,n,3)
        assert u['rotation'].shape==(200,1,3,3) and u['translation'].shape==(200,1,1,3)
        assert u['sample_id'].tolist()==[0] and u['schedule'].shape==(201,) and np.all(np.diff(u['schedule'])<0)
        for key in u.files:
            assert np.isfinite(u[key]).all() and (u[key].dtype==np.float32 or key=='sample_id')
        if ref is not None:
            with np.load(ref) as v:
                for key in u.files:
                    a=u[key]
                    if nextra and key in ('eps','eps0'):a=a[...,:-nextra,:]
                    assert a.shape==v[key].shape and a.dtype==v[key].dtype and a.tobytes()==v[key].tobytes(),key
    return n
def extras(k,x,r,m):
    Q=r['rings0'];seq=r['seq']
    allQ=EXT.get(k,Q)
    core=set(sum(Q,[]))
    held=set(map(tuple,r['cww0']))
    extra=set(map(tuple,m['cww_pred']))-held
    competing=[(i,j) for i,j in extra if i in core or j in core]
    runs=[(i,j) for i,j in extra if (i+1,j-1) in extra and ({i,j,i+1,j-1}&core)]
    safe=m['safety_ok']
    # Independent flags. No causal claim from a single endpoint.
    f1=bool(runs)
    f2=bool(m['lt20'] or m['short_lt13'] or m['break_gt2'] or m['missing_link'] or m['c1_nonpositive'])
    f4=bool(m['safe_path'])
    f3=not m['path_ok']
    if k in EXT:
        y=frozen.atoms(np.load(B3/'reference'/f'{k}.npz'))
        ext=frozen.assess(x,y,dict(r,rings0=allQ))
    else:ext=m
    orients={e for q in Q for e in frozen.edges(q)}
    reverse_hits=sum(frozen.hg(x,j,i) for i,j in orients)
    seqg=[i for i,u in enumerate(seq) if u=='G']
    total_gg=sum(frozen.hg(x,i,j) for i in seqg for j in seqg if i!=j)
    return dict(safe_ring_recall=m['ring_recall'] if safe else 0.,cww_extra=len(extra),core_cww=len(competing),
                runs=len(runs),competing=sorted(competing),reverse_hits=reverse_hits,total_gg=total_gg,
                c1_wrong=len(m['c1_nonpositive']),chi_err=len(m['chi_err_gt90']),n_cycles=len(m['all_cycles']),
                ext_n_ring=ext['n_ring'],ext_valid=ext['valid'],ext_safe_ring_recall=ext['ring_recall'] if safe else 0.,
                ext_rms_core_AA=ext['rms_core_AA'],ext_path=ext['safe_path'],
                F1=f1,F2=f2,F3=f3,F4=f4,primary='F4' if f4 else 'F2' if f2 else 'F1' if f1 else 'F3')
def row(k,seed,folder,arm='Native'):
    r=IDX[k]
    assert r['panel']=='Post21' and k in IDS
    ch=verify(folder)
    f=folder/'native.npz';tape=folder/'tape.npz'
    pred=np.load(f)
    x=frozen.atoms(pred,0,r['seq'])
    if (folder/'metrics.json').exists():
        meta=load(folder/'metrics.json')
        assert all(ch[k]==h for k,h in meta['hashes'].items())
    else:
        meta=load(folder/'meta.json')
        assert ch['native.npz']==meta['native_sha'] and ch['tape.npz']==meta['tape_sha']
    assert meta['id']==k and meta['seed']==seed
    conf=load(folder/'conf.json')
    assert conf['ranking_score']==meta['ranking_score']
    n=int(meta.get('count',0))
    assert mask_check(tape,None if arm=='Native' else P0/'batchA'/k/str(seed)/'tape.npz',n)==len(x)+n
    m,=frozen.score(k,f)
    log=dict(arm=arm,seed=seed,family=r['family'],clean18=r['clean18'],group='with_stem' if r['cww0'] else 'no_stem',
             tape=ch['tape.npz'],**{key:conf[key] for key in ['plddt','pde','pae','ranking_score']})
    log.update(m)
    log.update(extras(k,x,r,m))
    log.update(bonds.audit(x,r['seq']))
    log.update(allatom.assess_probe(x,r['seq']))
    log.update(diff_s=meta.get('native_s',meta.get('diffusion_s')))
    if n:
        ion=np.load(folder/'ions.npz')
        pos=ion['xyz'][0].astype(float)
        assert len(pos)==n and np.isfinite(pos).all()
        centers=[np.mean([x[i,'O6'] for i in q],axis=0) for q in r['rings0']]
        mid=np.array([.5*(a+b) for a,b in zip(centers,centers[1:])])
        atom=np.array(list(x.values()))
        log['ion_mid_d']=[float(np.min(np.linalg.norm(p-mid,axis=1))) for p in pos]
        log['ion_RNA_min']=[float(np.min(np.linalg.norm(p-atom,axis=1))) for p in pos]
        log['ion_ion_min']=float(np.linalg.norm(pos[0]-pos[1])) if n==2 else None
    return log
def grouped(name,rows):
    cnt=Counter(r['primary'] for r in rows)
    targets=len({r['id'] for r in rows})
    data=dict(id=name,targets=targets,families=len({r['family'] for r in rows}),samples=len(rows),
              safe=sum(r['safety_ok'] for r in rows),safe_path=sum(r['safe_path'] for r in rows),
              safe_valid=sum(r['valid'] for r in rows if r['safety_ok']),valid=sum(r['valid'] for r in rows),
              rings=sum(r['n_ring'] for r in rows),hits=sum(r['hits'] for r in rows),edges=sum(r['n_edge'] for r in rows),
              ext_valid=sum(r['ext_valid'] for r in rows),ext_rings=sum(r['ext_n_ring'] for r in rows),
              ext_safe_valid=sum(r['ext_valid'] for r in rows if r['safety_ok']),
              competition=sum(r['core_cww']>0 for r in rows),n_any_cycle=sum(r['n_cycles']>0 for r in rows))
    for key in ('F1','F2','F3','F4'):
        data[key]=cnt[key];data[key+'_flag']=sum(r[key] for r in rows)
    for key in NAMES:data['sum_'+key]=sum(r[key] for r in rows)
    for key in FIELDS:
        vals=[r[key] for r in rows if r[key]!=None]
        data['mean_'+key]=round(mean(vals),6) if vals else None
    return data
def flat(rows,ions=False):
    keys='id family clean18 group arm seed primary F1 F2 F3 F4 safety_ok safe_path hits n_edge valid n_ring ext_valid ext_n_ring total_gg reverse_hits n_cycles runs'.split()+FIELDS+NAMES+['bond_min','bond_max','probe_worst','chi_err','tape','pred_sha','diff_s']
    if ions:keys+=['ion_mid_d','ion_RNA_min','ion_ion_min']
    return [{key:r.get(key) for key in keys} for r in rows]
def native():
    R=[]
    for k in IDS:
        for seed in SEEDS:
            p=P0/('batchA' if k in A else 'batchB')/k/str(seed)
            r=row(k,seed,p);R.append(r)
            print(k,seed,r['primary'],r['hits'],r['valid'],r['lt20'],r['outliers'],flush=True)
    assert len(R)==36 and sum(r['n_ring'] for r in R)==90 and sum(r['ext_n_ring'] for r in R)==102
    for k in IDS:
        assert len({r['tape'] for r in R if r['id']==k})==3
    dump('native.json',R);table(D/'native.tsv',flat(R))
    groups={'Post21':R,'no_stem':[r for r in R if r['group']=='no_stem'],'with_stem':[r for r in R if r['group']=='with_stem'],'clean18':[r for r in R if r['clean18']]}
    table(D/'strata.tsv',[grouped(k,g) for k,g in groups.items()])
    targets=[grouped(k,[r for r in R if r['id']==k]) for k in IDS]
    table(D/'targets.tsv',targets)
    rank=[]
    for k in IDS:
        g=[r for r in R if r['id']==k]
        winner=max(g,key=lambda r:(r['safety_ok'],r['ranking_score'],-r['seed']))
        raw=max(g,key=lambda r:(r['ranking_score'],-r['seed']))
        rms=min(g,key=lambda r:r['rms_core_AA'])
        safe=[r for r in g if r['safety_ok']]
        rank.append(dict(id=k,eligible=len(safe),raw_seed=raw['seed'],raw_safe=raw['safety_ok'],raw_rms=raw['rms_core_AA'],
                    top_seed=winner['seed'] if safe else None,top_rms=winner['rms_core_AA'] if safe else None,
                    best_safe_rms=min((r['rms_core_AA'] for r in safe),default=None),
                    posthoc_best_seed=rms['seed'],posthoc_best_rms=rms['rms_core_AA'],
                    best_safe_valid=max((r['valid'] for r in safe),default=0),best_valid=max(r['valid'] for r in g)))
    table(D/'ranking.tsv',rank)
def ions():
    data=[]
    for k in ['7Q48','7SXP']:
        for label in ['RNA','K1','K2','LI2']:
            data.append(row(k,SEEDS[0],ION/k/label,label))
        assert data[-4]['pred_sha']==sha(P0/'batchA'/k/str(SEEDS[0])/'native.npz')
        assert data[-1]['tape']==data[-2]['tape']
    dump('ions.json',data);table(D/'ions.tsv',flat(data,True))
if __name__=='__main__':
    if sys.argv[1]=='native':native()
    elif sys.argv[1]=='ions':ions()
    else:raise ValueError()
