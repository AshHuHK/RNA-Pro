"""CPU-only Wave 1C. Geometry, safety and Probe match the frozen Wave 1B scorer."""
import csv
import hashlib
import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
sys.dont_write_bytecode = True
D = Path(__file__).resolve().parent
T = D.parents[2]
ROOT = D.parent / 'results'
B3 = T / 'audits/b03_panel_audit'
B6 = T / 'audits/b06_p0_and_kernel_audit'
PILOT = T / 'exp/w1_pilot/src'
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', TMPDIR=str(D), HOME=str(D), NVIDIA_TF32_OVERRIDE='0')
import numpy as np

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    assert not path.is_symlink(), path
    return sha(path.read_bytes())

def load(path):
    return json.loads(path.read_text())

def encoded(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode()

def atomic(path, content):
    assert path.parent.resolve().is_relative_to(D)
    if path.exists() and digest(path) == sha(content):
        return
    tmp = path.with_name('.' + path.name + '.' + str(os.getpid()))
    with tmp.open('xb') as f:
        f.write(content)
    tmp.replace(path)

def emit(name, rows):
    s = io.StringIO()
    if rows:
        writer = csv.DictWriter(s, list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    atomic(D / (name + '.tsv'), s.getvalue().encode())

def pinned(root, checksum, keys):
    manifest = root / 'SHA256SUMS'
    assert digest(manifest) == checksum
    table = {Path(k): h for h,k in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    for key in keys:
        assert digest(root / key) == table[Path(key)], key

pinned(B3, '50f35215cbb7c6d248965e784be16cdda9f1306f75fd9f806e44b2b57f6176b4',
       ['geom.py','runlist_Post21.tsv','extended_reference.tsv','oracle_decoys.json'])
pinned(B6, 'a15748ded755ae00bd9368501395f92d76468220cb2eb15fb02d7907ecd3b46e',
       ['allatom.py','bonds.py','ccd.json'])
assert digest(PILOT / 'routes.py') == 'a94891086c0683ca1c7db2d60306a12622ebafc0a7572e6a144c44ef4fed42ec'
sys.path[:0] = [str(B3), str(B6), str(PILOT)]
import geom, allatom, bonds, routes
allatom.D = D
with (B3 / 'runlist_Post21.tsv').open() as f:
    SEQ = {r['id']:r['sequence'] for r in csv.DictReader(f, delimiter='\t')}
assert SEQ.keys() == routes.ROOTS.keys() and len(SEQ) == 12
Q = {k:r['Q'] for k,r in load(B3/'oracle_decoys.json').items() if k in SEQ}
with (B3 / 'extended_reference.tsv').open() as f:
    EXT = {r['id']:json.loads(r['Q']) for r in csv.DictReader(f, delimiter='\t')}
assert EXT.keys() <= Q.keys() == SEQ.keys()
pinned(B3, '50f35215cbb7c6d248965e784be16cdda9f1306f75fd9f806e44b2b57f6176b4',
       [f'reference/{n}.npz' for n in ('7Q48','7Q6L','7QA2','8U5R_A','8Q4O')])
CODE = digest(Path(__file__).resolve())
TOOLS = {k:digest(allatom.TOOLS/k) for k in ('reduce','probe','reduce_wwPDB_het_dict.txt')}
FIRST = 20261231
NEW = tuple(range(20261234,20261239))
LEGACY = tuple(('7Q48',s) for s in range(FIRST,FIRST+3)) + tuple(
    (n,FIRST) for n in ('7Q6L','7QA2','8U5R_A','8Q4O'))
FACTOR = {
    'RNA':('NoForceV2','HogOnly','TwoStage'),
    'LI2':('NoForceV2','HogOnly','CoordHog'),
    'K2':('NoForceV2','ExplicitCoord','HogOnly','CoordHog','CoordTwoStage'),
}
REPLAY = ('CoordTwoStage','NoForce_Restart','CoordTwoStage_Restart')
LABELS = ('raw','polished')
OLD = T / 'exp/w1b_g4_v2'
OLD_SHA = 'ab4378854555bb3b8983422c5f9b3d7e4ff76764492723de8c7e3a1af42dcbf7'

def design():
    for s in NEW:
        for e,arms in FACTOR.items():
            for arm in arms:
                yield '7Q48',s,e,arm,0. if arm=='NoForceV2' else .12
    for n,s in LEGACY:
        for arm in REPLAY:
            yield n,s,'K2',arm,0. if arm=='NoForce_Restart' else .12

JOBS = tuple(design())
assert len(JOBS) == len(set(JOBS)) == 76

def cohort(n,s):
    if n=='7Q48' and s in NEW:
        return 'new5'
    assert (n,s) in LEGACY
    return 'original3' if n=='7Q48' else 'other4'

def expected_vjps(arm):
    if arm.startswith('NoForce'):
        return 0
    return 83 if arm.endswith('_Restart') else 66

def coord(path, seq=None):
    with np.load(path, allow_pickle=False) as f:
        xyz = f['xyz']
        token,names = f['token'],f['atom_name']
        if seq is not None:
            assert xyz.dtype == np.float32 and xyz.shape == (1,len(token),3)
            assert set(token) == set(range(len(seq))) and len(set(f['chain_id'])) == 1
            assert list(f['res_name']) == [seq[i] for i in token]
            xyz = xyz[0]
        assert xyz.shape == (len(token),3) and np.isfinite(xyz).all()
        x = {(int(i),str(a)):r for i,a,r in zip(token,names,xyz.astype(np.float32))}
        assert len(x) == len(xyz)
        return x

def ions(path, entity):
    if entity == 'RNA':
        return []
    with np.load(path, allow_pickle=False) as f:
        z = f['xyz']
        assert z.shape == (1,2,3) and z.dtype == np.float32 and np.isfinite(z).all()
        assert [v.upper() for v in f['element']] == [entity[:-1]]*2
        return z[0]

def rms(x,y,members,atom=None):
    keys = sorted(k for k in x.keys() & y.keys() if k[0] in members and (not atom or k[1]==atom))
    a,b = [geom.points(z,keys) for z in (x,y)]
    a -= a.mean(0)
    b -= b.mean(0)
    u,_,vt = np.linalg.svd(a.T@b)
    if np.linalg.det(u@vt)<0:
        u[:,-1] *= -1
    return float(np.sqrt(np.mean(((a@(u@vt)-b)**2).sum(1))))

def safety(x, seq, ion):
    """Recompute every gate without importing the GPU implementation."""
    r = geom.safety(x,len(seq))
    b = bonds.audit(x,seq)
    assert not b['missing_intra']
    flips = 0
    for i,base in enumerate(seq):
        names = ("C1'","O4'","C2'",'N9' if base in 'AG' else 'N1')
        t = geom.points(x,[(i,k) for k in names])
        u,v,w = t[1:]-t[0]
        flips += int((np.cross(u,v)*w).sum()<=0)
    vals = dict(clash_lt15=r['lt15'],clash_lt20=r['lt20'],o3p_gt2=r['break_gt2'],
                o3p_lt13=r['short_lt13'],o3p_missing=r['missing_link'],
                c1_chirality_nonpos=flips,ccd_bond_outliers=b['outliers'])
    rna_ok = not any(vals.values())
    pts = list(x.values())
    c15 = c20 = 0
    for p in ion:
        ds = np.linalg.norm(np.stack(pts)-p,axis=1)
        c15 += int((ds<1.5).sum())
        c20 += int((ds<2.).sum())
        pts.append(p)
    vals.update(safety_ok=rna_ok,ccd_bonds=b['bonds'],ion_clash_lt15=c15,ion_clash_lt20=c20,
                all_clash_lt15=c15+r['lt15'],all_clash_lt20=c20+r['lt20'],
                all_safety_ok=rna_ok and c20==0)
    return vals

def geometry(x,q,safe):
    r = geom.rings(x,q)
    return dict(hits=r['hits'],rings=r['n_ring'],complete=r['complete'],valid=r['valid'],
                path_ok=bool(r['path_ok']),safe_path=bool(safe and r['path_ok']),
                safe_valid=r['valid'] if safe else 0)

@lru_cache(None)
def reference(n,s):
    if cohort(n,s)=='new5':
        ref = D.parent/'native'/n/str(s)
        assert ref.resolve()==ref
        manifest = ref/'SHA256SUMS'
        pinned(ref,digest(manifest),['native.npz','tape.npz','meta.json','input.json','native_conf.json'])
        meta = load(ref/'meta.json')
        assert (meta['name'],meta['seed'],meta['tape_sha'])==(n,s,digest(ref/'tape.npz'))
    else:
        ref = routes.ref_for(n,s)
    seq = SEQ[n]
    y = coord(B3/'reference'/f'{n}.npz')
    native = coord(ref/'native.npz',seq)
    pairs = geom.cww(native,seq,range(len(seq)))
    return ref,y,native,pairs,digest(ref/'tape.npz')

@lru_cache(None)
def tape_check(path,base):
    with np.load(base, allow_pickle=False) as r, np.load(path, allow_pickle=False) as t:
        assert set(t.files)==set(r.files)
        for k in t.files:
            z,v = t[k],r[k]
            if k in ('eps','eps0'):
                assert z.shape[-2] == v.shape[-2]+2 and np.isfinite(z).all()
                z = z[...,:-2,:]
            assert z.dtype==v.dtype and z.shape==v.shape and z.tobytes()==v.tobytes()
    return digest(path)

def seal(p,entity,amp):
    manifest = p/'SHA256SUMS'
    if not manifest.exists():
        return
    assert manifest.resolve() == manifest
    data = manifest.read_bytes()
    if not data or not data.endswith(b'\n'):
        return
    need = {'meta.json','raw.npz','polished.npz','raw_conf.json','polished_conf.json',
            'tail.json','step_stats.json'}
    if entity!='RNA':
        need.update(['raw_ions.npz','polished_ions.npz'])
    if amp:
        need.add('forces.json')
    lines = data.decode().splitlines()
    files = {k:h for h,k in (line.split('  ',1) for line in lines)}
    assert len(files)==len(lines) and files.keys()==need, (p,files.keys()^need)
    for k,h in files.items():
        assert digest(p/k)==h, p/k
    return sha(data),files

def row_pair(p,m,files,y,native,initial):
    n,s,e = m['name'],m['seed'],m['entity']
    seq = SEQ[n]
    core = set(sum(Q[n],[]))
    baseline = rms(native,y,core)
    rows = []
    for label in LABELS:
        x = coord(p/(label+'.npz'),seq)
        assert list(x)==list(native)
        if e=='RNA' and not m['eff_amp'] and label=='raw':
            assert np.stack(list(native.values())).tobytes() == np.stack(list(x.values())).tobytes()
        ion_file = label+'_ions.npz'
        ok = safety(x,seq,ions(p/ion_file,e))
        for k,v in ok.items():
            assert v==m[label][k], (p,label,k,v,m[label][k])
        safe = ok['all_safety_ok']
        primary = geometry(x,Q[n],safe)
        ext = geometry(x,EXT[n],safe) if n in EXT else primary
        current = geom.cww(x,seq,range(len(seq)))
        rank = load(p/(label+'_conf.json'))['ranking_score']
        assert np.isfinite(rank)
        value = rms(x,y,core)
        probe = allatom.assess_probe(x,seq)
        rows.append(dict(id=n,seed=s,entity=e,arm=m['arm'],eff_amp=m['eff_amp'],budget=m['budget'],
                         label=label,elapsed_s=m['elapsed_s'],vjps=m['vjps'],ranking_score=rank,
                         safe=safe,all15=ok['all_clash_lt15'],all20=ok['all_clash_lt20'],
                         **primary,**{'ext_'+k:v for k,v in ext.items()},
                         core=value,native_core=baseline,gain=baseline-value,
                         RMS_C1=rms(x,y,range(len(seq)),"C1'"),native_cww=len(initial),cww=len(current),
                         retained=sum(t in current for t in initial),**ok,**probe,
                         tape=m['tape_sha'],sha=files[label+'.npz'],ion_sha=files.get(ion_file,'')))
    return rows


@lru_cache(None)
def old_control(n,s):
    """Use the seven frozen K2 no-force controls as references only."""
    assert (n,s) in LEGACY
    sub = Path('results')/n/str(s)
    arm = sub/'K2_NoForceV2_a00'
    cache = f'offline/rows/{n}_{s}_K2_NoForceV2_a00.json'
    pinned(OLD,OLD_SHA,[cache,arm/'SHA256SUMS',sub/'K2_tape.npz'])
    source,files = seal(OLD/arm,'K2',0.)
    blob = load(OLD/cache)
    assert blob['sha']==sha(encoded(blob['payload']))
    info = blob['payload']['provenance']
    assert info['tools']==TOOLS and info['source']==source
    ref = routes.ref_for(n,s)
    assert tape_check(OLD/sub/'K2_tape.npz',ref/'tape.npz') == info['tape']
    rows = blob['payload']['rows']
    assert [r['label'] for r in rows]==list(LABELS)
    for r in rows:
        assert (r['id'],r['seed'],r['entity'],r['arm'],r['eff_amp'])==(n,s,'K2','NoForceV2',0.)
        assert r['sha']==files[r['label']+'.npz'] and r['ion_sha']==files[r['label']+'_ions.npz']
        assert r['tape']==info['tape']
    return [dict(r,origin='W1B',cohort=cohort(n,s),restart_sha='') for r in rows]

def controls():
    return [r for n,s in LEGACY for r in old_control(n,s)]

@lru_cache(None)
def restart_check(path,base):
    """Verify dimensions, interval, and separate second-pass draws. No global RNG."""
    assert path.resolve()==path
    with np.load(base,allow_pickle=False) as first, np.load(path,allow_pickle=False) as second:
        assert set(second.files)==set(first.files)|{'eps_restart'}
        for k in first.files:
            a,b = first[k],second[k]
            assert a.dtype==b.dtype and a.shape==b.shape and np.isfinite(b).all()
            if k=='schedule':
                assert a.tobytes()==b.tobytes()
                t = a[:-1]*np.where(a[1:]>1,np.float32(1.8),np.float32(1.0))
                assert int(np.argmin(abs(t-24)))==126 and int(np.flatnonzero(t<8)[0])==142
                assert int(((t>=1.2)&(t<=140)).sum())==66 and int((t<1.2).sum())==40
            elif k in ('rotation','translation','eps'):
                assert a[126:143].tobytes()!=b[126:143].tobytes()
        eps = second['eps_restart']
        assert eps.shape==first['eps0'].shape and eps.dtype==np.float32 and np.isfinite(eps).all()
        assert all(eps.tobytes()!=t['eps0'].tobytes() for t in (first,second))
    return digest(path)

def collect(final=False):
    home = D/'rows'
    home.mkdir(exist_ok=True)
    data,paths,inventory = [],[],[]
    tapes = {}
    # A watcher may call this function repeatedly in the same process.
    for fn in (reference,tape_check,old_control,restart_check):
        fn.cache_clear()
    assert digest(Path(__file__).resolve())==CODE
    for job in JOBS:
        n,s,e,arm,a = job
        group = cohort(n,s)
        folder = f'{e}_{arm}_a{round(a*100):02d}'
        p = ROOT/n/str(s)/folder
        cens = dict(cohort=group,id=n,seed=s,entity=e,arm=arm,eff_amp=a)
        out = home/f'{n}_{s}_{folder}.json'
        sealed = seal(p,e,a)
        if sealed is None:
            assert not out.exists(),f'Previously evaluated source missing: {p}'
            inventory.append(dict(cens,status='pending',vjps='',elapsed_s='',source_sha='',restart_sha=''))
            continue
        source,files = sealed
        m = load(p/'meta.json')
        assert tuple(m[k] for k in ('name','seed','entity','arm','eff_amp')) == job
        assert m['budget']==a and m['batch']==('native' if group=='new5' else routes.ROOTS[n])
        assert m['vjps']==expected_vjps(arm) and len(load(p/'tail.json'))==m['tail_slots']==40
        assert m['updates']==(217 if arm.endswith('_Restart') else 200)
        ref,y,x0,f0,rt = reference(n,s)
        assert m['sha_native']==digest(ref/'native.npz') and m['rna_tape_sha']==rt
        assert m['src_sha']==digest(D.parent/'src/SHA256SUMS')
        tp = p.parent/f'{e}_tape.npz'
        tape = rt if e=='RNA' else tape_check(tp,ref/'tape.npz')
        assert tapes.setdefault((n,s,e=='RNA'),tape)==tape==m['tape_sha']
        if group!='new5':
            assert tape==old_control(n,s)[0]['tape']
        rs = restart_check(p.parent/'tape_restart.npz',tp) if arm.endswith('_Restart') else ''
        assert rs==m['restart_sha']
        assert digest(p/'SHA256SUMS')==source
        provenance = dict(code=CODE,source=source,tape=tape,tools=TOOLS,restart_sha=rs,
                          native_sha=m['sha_native'],rna_tape_sha=rt)
        if out.exists():
            blob = load(out)
            assert blob['sha']==sha(encoded(blob['payload'])),out
            assert blob['payload']['provenance']==provenance,out
            rows = blob['payload']['rows']
        else:
            rows = [dict(r,origin='W1C',cohort=group,restart_sha=rs)
                    for r in row_pair(p,m,files,y,x0,f0)]
            payload = dict(provenance=provenance,rows=rows)
            atomic(out,encoded(dict(payload=payload,sha=sha(encoded(payload)))))
            print(n,s,folder,'polished safe rings/path',rows[-1]['safe_valid'],rows[-1]['safe_path'],flush=True)
        assert [r['label'] for r in rows]==list(LABELS)
        assert all(all(r[k]==v for k,v in cens.items()) and r['sha']==files[r['label']+'.npz']
                   and r['tape']==tape and r['restart_sha']==rs for r in rows)
        first = ('origin','cohort','id','seed','entity','arm','eff_amp','budget','label')
        for r in rows:
            data.append({k:r[k] for k in (*first,*sorted(r.keys()-set(first)))})
        paths.append(out)
        inventory.append(dict(cens,status='verified',vjps=m['vjps'],elapsed_s=m['elapsed_s'],
                              source_sha=source,restart_sha=rs))
    emit('inventory',inventory)
    emit('rows',data)
    print('verified',len(paths),'of',len(JOBS),'paired trajectories')
    if final:
        assert len(paths)==len(JOBS),'See inventory.tsv for pending trajectories'
    return data,paths

if __name__=='__main__':
    collect('--final' in sys.argv)
