"""Separate CPU-only reference scoring. Never imported by generation code."""
import sys,os
from pathlib import Path
B9=Path(__file__).resolve().parent
B6=B9.parent/'b06_p0_and_kernel_audit'
sys.path.insert(0,str(B6))
from scale_native import (IDX,EXT,IDS,A,SEEDS,P0,ION,B3,T,sha,table,load,verify,frozen,mask_check,bonds,allatom,extras)
from itertools import combinations
import json,numpy as np
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
allatom.D=B9/'runtime'
AD=T/'exp/w1_pilot'
BD=T/'exp/w1_pilot_decoys'
IM=T/'exp/w1_ion_multi'
PILOT=('7Q48','7SXP','8Q4O','8U5R_A')
G5=PILOT+('8TNS',)
G6=G5+('8FYH',)
HINT=B3/'oracle_decoys.json'
assert sha(HINT)=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
GRAPH=load(HINT)
REPAIR='Arm_RepairOnly'
A1='Arm1_C1Undir'
A2='Arm2_G4Dir'
NS='Arm2_NoStackDist'
AT='Arm_AntiTrap'
J1,J2='Jrev','Jswap'
STAGES=('raw','polished')
def p0(k,s):return P0/('batchA' if k in A else 'batchB')/k/str(s)
def eqnp(a,b,whole=False):
    with np.load(a) as aa,np.load(b) as bb:
        assert set(aa.files)==set(bb.files)
        for key in aa.files:
            x=aa[key];y=bb[key]
            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),(a,b,key)
    if whole:assert sha(a)==sha(b),(a,b)
def decoy_metrics(k,x):
    d=GRAPH[k]
    assert d['Q']==IDX[k]['rings0'] and d['stems']==IDX[k]['cww0']
    es=lambda q:{e for r in q for e in frozen.edges(r)}
    q=es(d['Q']);j=es(d['Jswap']);v=es(d['Jrev'])
    assert {(b,a) for a,b in q}==v and not q&v and len(q-j)==len(j-q)==4
    assert len(q)==4*len(d['Q'])
    hit=lambda E:sum(frozen.hg(x,i,j) for i,j in E)
    out={}
    for tag,sub in [('dropped',q-j),('injected',j-q),('shared',j&q)]:
        out[tag]=hit(sub)
        out[tag+'_list']=[[i,j,frozen.hg(x,i,j),*frozen.contacts(x,i,j)] for i,j in sorted(sub)]
    for tag in [J1,J2]:
        f=frozen.rings(x,d[tag])
        out.update({tag+'_'+i:f[i] for i in ['hits','valid','path_ok']})
    assert out['shared']+out['injected']==out['Jswap_hits']
    return out
def gyration(x,indices):
    v=frozen.points(x,[(i,"C1'") for i in sorted(indices)])
    return float(np.sqrt(np.mean(np.sum((v-v.mean(0))**2,axis=-1))))
def entities(k,arm,x,p):
    coord=[]
    if arm in ('K2','LI2'):
        with np.load(p) as f:
            assert list(map(str.upper,map(str,f['element'])))==[arm[:-1]]*2
            assert f['xyz'].shape==(1,2,3) and f['xyz'].dtype==np.float32
            coord=f['xyz'][0].astype(float)
        assert np.isfinite(coord).all()
    ds=[float(np.linalg.norm(p-y)) for p in coord for y in x.values()]
    ii=[float(np.linalg.norm(a-b)) for a,b in combinations(coord,2)]
    dl=ds+ii
    q=IDX[k]['rings0']
    sites=[]
    for z in coord:
        vals=[]
        for j,(a,b) in enumerate(zip(q,q[1:])):
            oxy=frozen.points(x,[(u,'O6') for u in a+b])
            d=np.linalg.norm(oxy-z,axis=1)
            vals.append(dict(gap=j,mid=float(np.linalg.norm(oxy.mean(0)-z)),d8=d.tolist(),minimum=float(d.min()),
                             maximum=float(d.max()),mean=float(d.mean()),spread=float(d.std())))
        sites.append(vals)
    # A single 2-layer gap cannot be assigned to two ions simultaneously.
    bij=None
    if len(sites)==2 and len(q)==3:
        bij=min([[sites[0][i],sites[1][1-i]] for i in (0,1)],key=lambda v:sum(j['mid']**2 for j in v))
    return dict(ion_lt15=sum(t<1.5 for t in dl),ion_lt20=sum(t<2. for t in dl),
                min_ion_RNA=min(ds,default=None),ion_pair=min(ii,default=None),
                sites=sites,assigned_gaps=[e['gap'] for e in bij] if bij else None,
                max_mid=max(e['mid'] for e in bij) if bij else None,
                assigned_d8_max=max(e['maximum'] for e in bij) if bij else None,
                assigned_d8_min=min(e['minimum'] for e in bij) if bij else None)
def measure(k,s,arm,b,stage,folder,meta,phase):
    seq=IDX[k]['seq']
    assert k in IDS and k in G6 and IDX[k]['panel']=='Post21' and s in SEEDS
    p=folder/('native.npz' if arm=='Native' else stage+'.npz')
    cf=load(folder/('conf.json' if arm=='Native' else stage+'_conf.json'))
    with np.load(p) as data:x=frozen.atoms(data,0,seq)
    m,=frozen.score(k,p)
    m.update(extras(k,x,IDX[k],m))
    m.update(bonds.audit(x,seq))
    m.update(decoy_metrics(k,x))
    m.update(entities(k,arm,x,folder/(stage+'_ions.npz')))
    assert m['missing_intra']==0
    assert m['hits']==m['shared']+m['dropped'] and m['reverse_hits']==m['Jrev_hits']
    ext=frozen.rings(x,EXT.get(k,IDX[k]['rings0']))
    six=m['safety_ok']
    seven=six and m['outliers']==0
    full=seven and m['ion_lt20']==0
    for key in ('safety_ok','safe_path','safe_ring_recall','ext_safe_ring_recall','ext_path','F2','F4','primary'):
        m[key+'_six']=m.pop(key)
    m.update(phase=phase,arm=arm,seed=s,budget=b,stage=stage,target_group='main' if k in PILOT else 'diagnostic',
             family=IDX[k]['family'],clean18=IDX[k]['clean18'],source=str(p.relative_to(T)),tape=meta['tape_sha'],
             ref_tape=sha(p0(k,s)/'tape.npz'),n_cww=len(m['cww_pred']),rg=gyration(x,range(len(seq))),
             rg_core=gyration(x,set(sum(IDX[k]['rings0'],[]))),safe7=seven,safe7_full=full,
             full_lt15=m['lt15']+m['ion_lt15'],full_lt20=m['lt20']+m['ion_lt20'],
             safe_path=seven and m['path_ok'],safe_valid=m['valid'] if seven else 0,
             safe_valid_full=m['valid'] if full else 0,safe_path_full=full and m['path_ok'],
             safe_ring_recall=m['ring_recall'] if seven else 0.,
             ext_safe_valid=ext['valid'] if seven else 0,ext_safe_ring_recall=ext['ring_recall'] if seven else 0.,
             ext_path=seven and ext['path_ok'],ext_hits=ext['hits'],ext_n_edge=ext['n_edge'],
             **{f:cf[f] for f in ('plddt','pde','pae','ranking_score')})
    if arm!='Native':
        for ext_k,own in {'clash_lt15':'lt15','clash_lt20':'lt20','o3p_gt2':'break_gt2','o3p_lt13':'short_lt13',
                          'o3p_missing':'missing_link','c1_chirality_nonpos':'c1_wrong','ccd_bond_outliers':'outliers',
                          'ccd_bonds':'bonds','safety_ok':'safe7','ion_clash_lt15':'ion_lt15','ion_clash_lt20':'ion_lt20',
                          'all_safety_ok':'safe7_full','all_clash_lt15':'full_lt15','all_clash_lt20':'full_lt20'}.items():
            assert meta[stage][ext_k]==m[own],(p,own,m[own],meta[stage][ext_k])
    m.update(allatom.assess_probe(x,seq))
    return m
