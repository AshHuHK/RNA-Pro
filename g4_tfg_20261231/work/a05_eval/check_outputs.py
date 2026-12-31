"""Offline FP32 QA after inference. Does not load experimental coordinates."""
import sys,os,hashlib,json,csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[1]
AUDIT=TEAM/'audits/b03_panel_audit'
BATCH=TEAM/'exp/p0_native_post21/batchA'
ION=TEAM/'exp/p0_ion_pilot'
IDS=['7Q48','7Q6L','7QA2','7SXP','8FYH','8Q4O']
SEEDS=(20261231,20261232,20261233)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert digest(AUDIT/'oracle_decoys.json')=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
labels=read(AUDIT/'oracle_decoys.json')
with open(AUDIT/'extended_reference.tsv') as f:
    extended={r['id']:json.loads(r['Q']) for r in csv.DictReader(f,delimiter='\t') if r['id'] in IDS}

def score(pos,Q):
    hits=valid=0
    for q in Q:
        hh=0
        for i,j in zip(q,q[1:]+q[:1]):
            d=[np.linalg.norm(pos[i,a]-pos[j,b]) for a,b in [('N1','O6'),('N2','N7')]]
            hh+=int(all(2.4<=v<=3.6 for v in d))
        P=np.stack([pos[i,a] for i in q for a in 'N9 C8 N7 C5 C6 O6 N1 C2 N3 C4'.split()])
        flatness=np.linalg.svd(P-P.mean(0),compute_uv=False)[-1]/np.sqrt(np.float32(40))
        hits+=hh
        valid+=int(hh==4 and flatness<=.65)
    return hits,valid

def audit(name,seed,arm):
    base=BATCH/name/str(seed)
    d=base if arm=='native' else ION/name/arm
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        assert digest(d/p)==h
    conf=read(d/'conf.json')
    assert all(np.isfinite(conf[k]) for k in ('plddt','pde','pae','ranking_score'))
    meta=read(d/'meta.json')
    assert meta['id']==name and meta['seed']==seed
    with np.load(d/'native.npz') as a:
        xyz,tok,names=a['xyz'][0],a['token'],a['atom_name']
        assert np.isfinite(xyz).all() and xyz.dtype==np.float32
        seq=read(d/'input.json')[0]['sequences'][0]['rnaSequence']['sequence']
        assert all(seq[i]==b for i,b in zip(tok,a['res_name']))
        assert len(conf['per_atom_plddt'])==len(xyz)+meta['count']
        assert len(conf['pair_pae'])==len(seq)+meta['count']
        pos=dict(zip(zip(tok,names),xyz))
        assert len(pos)==len(xyz)
    with np.load(d/'tape.npz') as t, np.load(base/'tape.npz') as original:
        assert t['eps'].shape==(200,1,len(xyz)+meta['count'],3)
        for k in original.files:
            w=t[k][...,:len(xyz),:] if k in ('eps0','eps') else t[k]
            assert w.tobytes()==original[k].tobytes()
    i,j=np.triu_indices(len(tok),1)
    use=(tok[i]!=tok[j]) & ~((tok[i]+1==tok[j]) & (names[i]=="O3'") & (names[j]=='P'))
    ds=np.linalg.norm(xyz[i[use]]-xyz[j[use]],axis=-1)
    dists=np.array([np.linalg.norm(pos[i,"O3'"]-pos[i+1,'P']) for i in range(len(seq)-1)])
    bad=0
    for i,s in enumerate(seq):
        M=np.stack([pos[i,n]-pos[i,"C1'"] for n in ("O4'","C2'",'N9' if s in 'AG' else 'N1')])
        bad+=int(np.dot(np.cross(M[0],M[1]),M[2])<=0)
    counts=dict(lt15=int(sum(ds<1.5)),lt20=int(sum(ds<2.)),gt2=int(sum(dists>2.)),lt13=int(sum(dists<1.3)),missing=0,c1_nonpos=bad)
    assert counts['lt20']==meta['geometry'][0]['clash_lt20']
    Q=labels[name]['Q']
    hits,valid=score(pos,Q)
    QE=extended.get(name,Q)
    eh,ev=score(pos,QE)
    ion_nearest=[]
    if meta['count']:
        with np.load(d/'ions.npz') as f:
            for coord in f['xyz'][0]:
                ion_nearest.append(float(np.min(np.linalg.norm(xyz-coord,axis=1))))
    return dict(id=name,seed=seed,arm=arm,hits=hits,edges=4*len(Q),valid=valid,rings=len(Q),ext_hits=eh,
                ext_valid=ev,ext_rings=len(QE),safety_ok=int(not any(counts.values())),**counts,
                out152_170=meta['geometry'][0]['o3p_out_152_170'],min_ion_RNA_A=ion_nearest,
                **{k:conf[k] for k in ('plddt','pae','pde','ranking_score')},seconds=meta['diffusion_s'],
                native_sha=meta['native_sha'],tape_sha=meta['tape_sha'])

scope=sys.argv[1]
if scope=='ions':
    rows=[audit(i,SEEDS[0],arm) for i in ['7Q48','7SXP'] for arm in ('RNA','K1','K2','LI2')]
    for name in ('7Q48','7SXP'):
        assert digest(ION/name/'K2/tape.npz')==digest(ION/name/'LI2/tape.npz')
        assert digest(ION/name/'RNA/native.npz')==digest(BATCH/name/str(SEEDS[0])/'native.npz')
else:
    assert scope in ('first','batch')
    rows=[audit(i,s,'native') for s in (SEEDS[:1] if scope=='first' else SEEDS) for i in IDS]
with (HERE/(scope+'.tsv')).open('x') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print('n=',len(rows),'totals',{k:sum(r[k] for r in rows) for k in ('hits','edges','valid','rings','ext_hits','ext_valid','ext_rings','safety_ok','lt15','lt20','gt2','lt13','missing','c1_nonpos','out152_170')})
