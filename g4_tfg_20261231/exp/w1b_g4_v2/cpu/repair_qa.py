"""Paired, truth-free checks of repair geometry, tail decisions and sealed design."""
import sys, os, json, csv, hashlib
from pathlib import Path
import numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT/'src'))
from design import design
from routes import ref_for
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
def verify(d):
    lines=(d/'SHA256SUMS').read_text().splitlines()
    assert lines
    for line in lines:
        h,k=line.split('  ',1)
        assert sha(d/k)==h,(d,k)
verify(ROOT/'src')
ccd=read(ROOT/'src/ccd_targets.json')['distances']
def point_metrics(p,label,m):
    with np.load(p/(label+'.npz'),allow_pickle=False) as f:
        xyz=f['xyz'][0]
        assert xyz.dtype==np.float32
        lookup={(i,u):j for j,(i,u) in enumerate(zip(f['token'],f['atom_name']))}
        seq=dict(zip(f['token'],f['res_name']))
    one,two=[],[]
    for i,b in seq.items():
        for l,r,hop,ideal in ccd[b]:
            x,y=lookup.get((i,l)),lookup.get((i,r))
            if x is None or y is None:
                assert 'OP3' in (l,r)
                continue
            (one if hop==1 else two).append((x,y,ideal))
    assert len(one)==m[label]['ccd_bonds']
    def deviations(pairs):
        i,j,t=zip(*pairs)
        d=np.linalg.norm(xyz[list(i)]-xyz[list(j)],axis=-1)-np.asarray(t,dtype=np.float32)
        return float(np.sqrt(np.mean(d*d))),float(np.abs(d).max())
    bR,bM=deviations(one)
    aR,aM=deviations(two)
    links=np.asarray([np.linalg.norm(xyz[lookup[i,"O3'"]]-xyz[lookup[i+1,'P']]) for i in range(len(seq)-1)])
    narrow=int(((links<1.52)|(links>1.70)).sum())
    assert narrow==m[label]['o3p_out_152_170']
    c=xyz[[lookup[i,"C1'"] for i in range(len(seq))]]
    cdist=np.linalg.norm(c[:,None]-c[None,:],axis=-1)
    return dict(bond_rms=bR,bond_absmax=bM,dist13_rms=aR,dist13_absmax=aM,o3p_out=narrow,
                o3p_min=float(links.min()),o3p_max=float(links.max())),cdist
rows=[]
for n,s,e,arms in design('all'):
    ref=ref_for(n,s)
    for arm,amp in arms:
        p=ROOT/'results'/n/str(s)/f'{e}_{arm}_a{round(amp*100):02d}'
        if not (p/'SHA256SUMS').exists():continue
        verify(p)
        m=read(p/'meta.json')
        assert m['src_sha']==sha(ROOT/'src/SHA256SUMS')
        assert m['oracle']==(amp!=0 and arm!='Arm_AntiTrapV2')
        if not m['oracle']:assert 'rings' not in m and 'stems' not in m and 'hint_sha' not in m
        assert m['sha_native']==sha(ref/'native.npz')
        assert m['rna_tape_sha']==sha(ref/'tape.npz')
        if not amp and e=='RNA':assert m['native_exact']
        h=read(p/'tail.json')
        assert len(h)==40 and [r['i'] for r in h]==list(range(160,200))
        assert all(r['microsteps']==len(r['backtracks'])==4 and r['max_atom_move']<.1001 for r in h)
        raw,x=point_metrics(p,'raw',m)
        pol,y=point_metrics(p,'polished',m)
        rows.append(dict(id=n,seed=s,entity=e,arm=arm,eff_amp=amp,oracle=m['oracle'],
            native_exact=int(m.get('native_exact',False)),v1_exact=int(m.get('w1_exact',False)),
            vjps=m['vjps'],microsteps=4*len(h),backtracks=sum(r['rollbacks'] for r in h),rejected=sum(r['rejected'] for r in h),
            tail_frames_bad=sum(r['bad_end']>0 for r in h),max_motion=max(r['max_atom_move'] for r in h),
            c1_abschange_max_lt12=float(np.abs(x-y)[x<12].max()),c1_abschange_max=float(np.abs(x-y).max()),
            **{'raw_'+k:v for k,v in raw.items()},**{'polished_'+k:v for k,v in pol.items()}))
if '--final' in sys.argv:
    assert len(rows)==len(list((ROOT/'results').glob('*/*/*/SHA256SUMS')))==92
    assert sum(q['native_exact'] for q in rows)==16
    assert sum(q['v1_exact'] for q in rows)==27
    assert sum(q['oracle'] for q in rows)==42
    assert sum(q['vjps'] for q in rows)==44*66
with (D/'repair_qa.tsv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
print('N',len(rows))
for k in ('native_exact','v1_exact','oracle','vjps','microsteps','backtracks','rejected','tail_frames_bad','raw_o3p_out','polished_o3p_out'):
    print(k,'total',sum(r[k] for r in rows))
for k in ('max_motion','c1_abschange_max_lt12','c1_abschange_max','raw_bond_rms','polished_bond_rms','raw_dist13_rms','polished_dist13_rms','polished_bond_absmax'):
    v=np.asarray([r[k] for r in rows],dtype=np.float32)
    print(k,'mean, max',v.mean(),v.max())
