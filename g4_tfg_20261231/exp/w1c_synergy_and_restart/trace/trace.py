#!/usr/bin/env python3
"""Offline Wave 1C audit of committed trajectories. CPU only, no truth or model inputs.

Use -B trace.py --self-test, -B trace.py for a snapshot, or -B trace.py --strict
to require all 76 trajectories. The audit reads manifests, tape arrays, prediction
arrays and diagnostics. It never loads reference coordinates or a topology registry.
"""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
WAVE = HERE.parent
EXP = WAVE.parent
V2 = EXP/'w1b_g4_v2'
PILOT = EXP/'w1_pilot/src'
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', HOME=str(HERE), TMPDIR=str(HERE),
                  XDG_CACHE_HOME=str(HERE), OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import argparse
import csv
from functools import lru_cache
import hashlib
import itertools
import json
import math
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

F = np.float32
np.seterr(invalid='raise', divide='raise', over='raise')
RESULTS = WAVE/'results'
CCD = EXP.parent/'audits/b06_p0_and_kernel_audit/ccd.json'
LO, HI = 142, 126
ARM = {'HogOnly':'Arm2_HogOnly', 'TwoStage':'Arm2_TwoStage', 'CoordHog':'CoordHog',
       'ExplicitCoord':'ExplicitCoord', 'CoordTwoStage':'CoordTwoStage'}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def parse(path):
    def number(value):
        f = float(value)
        check(math.isfinite(f), f'Nonfinite {path}')
        return f
    return json.loads(path.read_text(), parse_constant=number, parse_float=number)


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def pin(path, expected):
    check(sha(path) == expected, f'digest mismatch {path}')


def manifest(folder, partial=False):
    path = folder/'SHA256SUMS'
    text = path.read_text()
    pairs = [line.split('  ', 1) for line in text.splitlines()]
    names = {p.name for p in folder.iterdir() if p.is_file() and p != path}
    if not text or not text.endswith('\n') or len(pairs) != len(names):
        if partial:
            return None
        raise ValueError(f'incomplete manifest {folder}')
    check({name for digest, name in pairs} == names, f'manifest file set {folder}')
    for digest, name in pairs:
        check(not (folder/name).is_symlink(), f'symlink {folder/name}')
        pin(folder/name, digest)
    check(path.read_text() == text, f'changed manifest {folder}')
    return hashlib.sha256(text.encode()).hexdigest()


pin(CCD, '1810e4997fddf8e68e41b67e05cc256e6b01905b6cc99101c55f58efa2096cab')
BONDS = parse(CCD)['atoms']
pin(V2/'SHA256SUMS','ab4378854555bb3b8983422c5f9b3d7e4ff76764492723de8c7e3a1af42dcbf7')
V2_HASH = {key:digest for digest,key in
           (line.split('  ',1) for line in (V2/'SHA256SUMS').read_text().splitlines())}
pin(PILOT/'routes.py','a94891086c0683ca1c7db2d60306a12622ebafc0a7572e6a144c44ef4fed42ec')
pin(WAVE/'src/design.py','b3d1a4e46a3863620f4ce74170d833e854895143e7839b5ab30c9ad34df61d1c')
sys.path[:0] = [str(PILOT), str(WAVE/'src')]
from routes import ref_for
from design import NEW, amp, design


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def tape_arrays(t, n, seed, restart=False):
    shape = dict(schedule=(201,), eps0=(1,n,3), eps=(200,1,n,3),
                 rotation=(200,1,3,3), translation=(200,1,1,3), sample_id=(1,))
    if restart:
        shape['eps_restart'] = shape['eps0']
    check(t.keys() == shape.keys() and t['sample_id'].tolist() == [0], 'tape keys or sample')
    for k,v in t.items():
        check(v.shape == shape[k] and v.dtype == (np.int64 if k=='sample_id' else F)
              and np.isfinite(v).all(), f'tape dtype/shape {k}')
    # Same rotation sampler as the native host, cast once to FP32 before comparison.
    rot = Rotation.random(200,random_state=seed+(200000 if restart else 0)).as_matrix().astype(F)
    check(same(rot, t['rotation'][:,0]), 'seeded rotations')
    s = t['schedule']
    check((s[:-1]>s[1:]).all() and s[-1]==0, 'sigma schedule')
    times = s[:-1]*np.where(s[1:]>1, F(1.8), F(1))
    check(int(np.flatnonzero(times<8)[0])==LO and int(np.abs(times-24).argmin())==HI,
          'restart boundaries')
    check(np.flatnonzero((times>=1.2)&(times<=140)).tolist()==list(range(94,160))
          and np.flatnonzero(times<1.2).tolist()==list(range(160,200)), 'schedule windows')
    return times


@lru_cache(maxsize=None)
def reference(name, seed):
    if seed in NEW:
        ref = WAVE/'native'/name/str(seed)
        manifest(ref)
    else:
        ref = ref_for(name,seed)
    return ref, sha(ref/'tape.npz'), sha(ref/'native.npz')


@lru_cache(maxsize=None)
def tapes(name, seed, entity, restart):
    root = RESULTS/name/str(seed)
    ref, rna_hash, native_hash = reference(name,seed)
    rna = read_npz(ref/'tape.npz')
    n = rna['eps0'].shape[1]
    times = tape_arrays(rna, n, seed)
    t, digest = rna, rna_hash
    if entity != 'RNA':
        p = root/f'{entity}_tape.npz'
        digest = sha(p)
        if entity == 'LI2':
            pin(root/'K2_tape.npz',digest)
        if seed not in NEW:
            key = str(p.relative_to(WAVE))
            check(digest == V2_HASH[key], f'changed Phase 1B tape {key}')
        n += 2
        t = read_npz(p)
        tape_arrays(t, n, seed)
        for k,v in rna.items():
            check(same(v, t[k][...,:n-2,:] if k in ('eps','eps0') else t[k]),
                  f'changed RNA prefix {k}')
    rdigest = ''
    if restart:
        p = root/'tape_restart.npz'
        rdigest = sha(p)
        t2 = read_npz(p)
        tape_arrays(t2,n,seed,True)
        check(same(t['schedule'], t2['schedule']), 'changed pass2 schedule')
        for k in ('eps','rotation','translation'):
            check(all(not same(t[k][i], t2[k][i]) for i in range(HI, LO+1)),
                  f'reused pass2 {k}')
        e = t2['eps_restart']
        check(e.std(dtype=F) > 0 and all(not same(e,v) for u in (t,t2)
              for v in itertools.chain([u['eps0']],u['eps'])), 'reused restart noise')
    return times, n, digest, rdigest, rna_hash, native_hash, ref


def norm(d):
    return np.sqrt(np.sum(d*d, axis=-1, dtype=F))


def safety(folder, label, entity, n, reported):
    data = read_npz(folder/f'{label}.npz')
    tok = data['token']
    x = data['xyz']
    check(x.dtype==F and x.shape==(1,len(tok),3) and np.isfinite(x).all(), 'RNA xyz')
    x = x[0]
    keys = list(zip(tok, data['atom_name']))
    lookup = {k:i for i,k in enumerate(keys)}
    seq = dict(zip(tok, data['res_name']))
    check(len(lookup)==len(x) and set(seq)==set(range(len(seq))) and
          len(set(data['chain_id']))==1 and all(seq[i]==v for i,v in zip(tok,data['res_name'])),
          'RNA topology')
    edges, chirals = [], []
    for i,b in seq.items():
        chirals.append([lookup[i,k] for k in ("C1'","O4'","C2'",'N9' if b in 'AG' else 'N1')])
        for u,v in BONDS[b]:
            if 'OP3' in (u,v) and (i,'OP3') not in lookup:
                continue
            edges.append((lookup[i,u],lookup[i,v]))
    a,b = np.array(edges).T
    bonds = norm(x[a]-x[b])
    q = x[chirals]
    v = q[:,1:] - q[:,:1]
    sign = (np.cross(v[:,0],v[:,1])*v[:,2]).sum(axis=-1,dtype=F)
    u,v = np.array([(lookup[i,"O3'"],lookup[i+1,'P']) for i in range(len(seq)-1)]).T
    links = norm(x[u]-x[v])
    valid = np.triu(tok[:,None]!=tok[None,:],1)
    valid[u,v] = valid[v,u] = False
    a,b = np.nonzero(valid)
    heavy = norm(x[a]-x[b])
    result = dict(clash_lt15=int((heavy<1.5).sum()),clash_lt20=int((heavy<2).sum()),
                  c1_chirality_nonpos=int((sign<=0).sum()), o3p_missing=0,
                  o3p_gt2=int((links>2).sum()), o3p_lt13=int((links<1.3).sum()),
                  ccd_bond_outliers=int(((bonds<1)|(bonds>2)).sum()))
    result['safety_ok'] = not any(result.values())
    result.update(ccd_bonds=len(bonds), o3p_out_152_170=int(((links<1.52)|(links>1.70)).sum()))
    ion = folder/f'{label}_ions.npz'
    check(ion.exists()==(entity!='RNA'), 'ion presence')
    ion_d = np.empty(0,dtype=F)
    if entity!='RNA':
        z = read_npz(ion)
        check(z['xyz'].shape==(1,2,3) and z['xyz'].dtype==F and np.isfinite(z['xyz']).all()
              and [str(e).upper() for e in z['element']]==[entity[:-1]]*2, 'ion xyz')
        p = np.concatenate((x,z['xyz'][0]))
        ion_d = np.concatenate([norm(p[k]-p[:k]) for k in range(len(x),len(p))])
    check(len(x)+(2 if ion.exists() else 0)==n, 'atom count')
    for suffix,threshold in (('15',1.5),('20',2.)):
        result['ion_clash_lt'+suffix] = int((ion_d<threshold).sum())
        result['all_clash_lt'+suffix] = result['clash_lt'+suffix] + result['ion_clash_lt'+suffix]
    result['all_safety_ok'] = result['safety_ok'] and not result['ion_clash_lt20']
    for k,value in result.items():
        check(value==reported[k], f'{label} {k}: measured {value} logged {reported[k]}')
    for k,v in [('ccd_min',bonds.min()), ('ccd_max',bonds.max())]:
        check(abs(float(v)-reported[k])<2.e-6, f'{label} {k}')
    return result


def envelope(t):
    if t>60:
        return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:
        return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.


def visits(restart):
    return ([(i,False) for i in range(94,LO+1)]
            + ([(i,True) for i in range(HI,LO+1)] if restart else [])
            + [(i,False) for i in range(LO+1,160)])


def gain(s, t, n):
    expected = .12*envelope(t)*t
    check(s['t']==t and s['eff_amp']==.12 and 1.2<=t<=140
          and math.isclose(s['env'],envelope(t),rel_tol=1e-12)
          and math.isclose(s['requested_rms'],expected,rel_tol=1e-12), f'bad gain {s}')
    v, r = s['vjp_rms'], s['actual_rms']
    check(v>=0 and r>=0, 'negative RMS')
    before_clip = expected * min(1.,v/.01)
    tol = 5e-6*before_clip + 1.e-9
    check(r<=before_clip+tol and (v==0)==(r==0), f'RMS budget or zero mismatch {s}')
    clipped = r<before_clip-tol
    if clipped:
        # At least one clipped atom has magnitude 2.8*t. Per-atom vectors
        # are not saved so the exact clipping count cannot be reconstructed.
        check(r+tol>=2.8*t/math.sqrt(3*n), f'update too small even with clipping {s}')
    return dict(preclip_rms=before_clip, actual_over_t=r/t, actual_over_request=r/expected,
                floor=int(v<.01), cap_inferred=int(clipped))


def force(f, mode, t):
    check(f['arm']==ARM[mode] and f['t']==t, 'misaligned force')
    terms = f['terms']
    weights = {}
    if mode!='ExplicitCoord':
        weights['hog'] = 1.
    if 'Coord' in mode:
        weights['coord'] = 1.
    if mode in ('HogOnly','TwoStage') and f['stems']:
        weights['cww'] = .5
    late = t<12
    if 'TwoStage' in mode:
        weights.update(plan=.20 if late else 0.,pore_minr=.15 if late else 0.)
    check(f['weights']==weights and set(terms)=={k for k,v in weights.items() if v},
          f'invalid switch/weights {mode} {t}')
    row = dict(late=late, weights=weights, safe_norm=f['safe_norm'][0], phys_norm=f['phys_norm'][0])
    check(min(row['safe_norm'],row['phys_norm'])>=0, 'negative force norm')
    for k,obj in terms.items():
        loss,rms=obj['info']['loss'],obj['raw_rms'][0]
        check(loss>=0 and rms>=0,f'invalid {k}')
        row[k+'_loss'], row[k+'_rms'] = loss,rms
    if 'coord' in terms:
        d = np.asarray(f['ion_o6_distances'],dtype=F)
        costs = f['assignment_costs']
        check(d.shape in ((1,8),(2,8)) and (d>=0).all() and len(costs)==2 and min(costs)>=0,
              'coordination data')
        assignment = list(itertools.permutations(range(2), len(d)))[costs.index(min(costs))]
        loss = F(.5)*np.square(d-d.clip(F(2.5),F(3.2))).mean(dtype=F)
        check(f['ion_assignment']==list(assignment) and f['assignment_ties']==costs.count(min(costs))
              and row['coord_loss']==min(costs)
              and math.isclose(float(loss),min(costs),rel_tol=5e-6,abs_tol=1e-7),
              'coordination residual or assignment')
        row.update(ion_assignment=list(assignment), ion_ties=f['assignment_ties'],
                   contacts_in=int(((d>=2.5)&(d<=3.2)).sum()))
    if 'plan' in terms:
        check(0<=f['plane_masked']<=f['planes'] and f['planes']>0,'plane counts')
        row.update(plane_masked=f['plane_masked'], planes=f['planes'])
    return row


def trajectory(steps, logs, mode, times, n, restart, maxima):
    expected = visits(restart) if mode in ARM else []
    check(len(steps)==len(logs)==len(expected), 'invalid VJP count')
    check(len(maxima)==3 and min(maxima)>=0, 'invalid force/gradient/update maxima')
    if not expected:
        check(maxima==[0.,0.,0.], 'nonzero control update')
        return []
    check(maxima[2]<=2.8*float(times[94])+1e-4, 'global cap')
    detail = []
    for k, ((i,second),s,f) in enumerate(zip(expected,steps,logs)):
        check(s['i']==i and s['pass2'] is second, f'visit {k}, expected {(i,second)}')
        t = float(times[i])
        g = gain(s,t,n)
        row = dict(s, order=k, **g, **force(f,mode,t))
        check(row['vjp_rms']<=maxima[1]+1e-6 and row['actual_rms']<=maxima[2]+1e-5,
              'RMS greater than max')
        detail.append(row)
    check(sum(r['late'] for r in detail)==(29 if restart else 23), 'stage boundary')
    return detail


def tail(rows):
    check(len(rows)==40 and [r['i'] for r in rows]==list(range(160,200)), 'tail slots')
    for r in rows:
        bt = r['backtracks']
        check(len(bt)==r['microsteps']==4 and all(type(v) is int and 0<=v<=5 for v in bt)
              and r['rejected']==bt.count(5) and r['rollbacks']==sum(bt)
              and r['bad_end']>=0, f'tail accounting {r}')
        bound = .025*sum(.5**v for v in bt if v<5)
        check(0<=r['max_atom_move']<=bound+1.e-4, f'tail displacement {r}')
    return dict(microsteps=160, rollbacks=sum(r['rollbacks'] for r in rows),
                rejected_microsteps=sum(r['rejected'] for r in rows),
                tail_bad_slots=sum(r['bad_end']>0 for r in rows),
                max_bad_end=max(r['bad_end'] for r in rows),
                final_bad_end=rows[-1]['bad_end'],
                max_tail_move=max(r['max_atom_move'] for r in rows))


def fingerprint(steps, logs):
    # First 49 updates through 142 inclusive, before any restart noise.
    stripped = [{k:v for k,v in f.items() if k!='force_s'} for f in logs[:49]]
    b = json.dumps([steps[:49], stripped],sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()


def summarize(detail):
    if not detail:
        return {}
    def vals(k):
        return [r[k] for r in detail if k in r]
    out = dict(late_slots=sum(vals('late')), early_slots=len(detail)-sum(vals('late')),
               pass2_slots=sum(vals('pass2')), floor_slots=sum(vals('floor')),
               cap_inferred=sum(vals('cap_inferred')),zero_slots=vals('actual_rms').count(0),
               plane_masked=sum(vals('plane_masked')), planes=sum(vals('planes')))
    for key in ('actual_over_t','actual_over_request','vjp_rms','hog_loss','coord_loss'):
        v = vals(key)
        if v:
            out.update({key+'_min':min(v), key+'_mean':float(np.mean(v,dtype=F)),key+'_max':max(v)})
    if vals('ion_assignment'):
        a = vals('ion_assignment')
        out['ion_switches']=sum(i!=j for i,j in zip(a,a[1:]))
    return out


def inspect(folder, digest, source_digest, job):
    name, seed, entity, arm = job
    restart = arm.endswith('_Restart')
    gain_value = amp(arm)
    mode = arm.removesuffix('_Restart')
    m = parse(folder/'meta.json')
    ident = dict(name=name,seed=seed,entity=entity,arm=arm,eff_amp=gain_value)
    check(all(m[k]==v for k,v in ident.items()) and m['budget']==gain_value
          and m['oracle'] is bool(gain_value) and m['src_sha']==source_digest, 'run identity')
    check(m['updates']==(217 if restart else 200) and m['tail_slots']==40,'step counts')
    times,n,tp,rp,rna,native,ref = tapes(name,seed,entity,restart)
    check((m['atoms'],m['tape_sha'],m['restart_sha'],m['rna_tape_sha'],m['sha_native'])
          ==(n,tp,rp,rna,native), 'metadata and tape mismatch')
    if not gain_value:
        check('rings' not in m and 'stems' not in m, 'control graph')
        if entity=='RNA':
            check(m['native_exact'] is True and same(read_npz(ref/'native.npz')['xyz'],
                  read_npz(folder/'raw.npz')['xyz']), 'RNA control differs from native')
    fp = folder/'forces.json'
    check(fp.exists()==bool(gain_value), 'missing or unexpected forces')
    ref_arrays = read_npz(ref/'native.npz')
    for label in ('raw','polished'):
        check((folder/f'{label}_conf.json').is_file(), f'{label} confidence missing')
        arrays = read_npz(folder/f'{label}.npz')
        for key in ('token','atom_name','res_name','res_id','chain_id'):
            check(np.array_equal(ref_arrays[key],arrays[key]), f'{label} RNA ordering {key}')
    stats = parse(folder/'step_stats.json')
    logs = parse(fp) if gain_value else []
    check(len(stats)==m['vjps'], 'VJP count metadata')
    details = trajectory(stats,logs,mode,times,n,restart,m['max_force_grad_dx'])
    out = dict(ident,manifest_sha=digest, tape_sha=tp, restart_sha=rp, rna_tape_sha=rna,
               updates=m['updates'], vjps=len(stats), **summarize(details), **tail(parse(folder/'tail.json')))
    for label in ('raw','polished'):
        values = safety(folder,label,entity,n,m[label])
        out.update({label+'_'+k:v for k,v in values.items()})
    check(out['final_bad_end']==sum(out['polished_'+k] for k in
          ('o3p_lt13','o3p_gt2','c1_chirality_nonpos','ccd_bond_outliers')), 'tail final mismatch')
    if mode=='CoordTwoStage' and seed not in NEW:
        out['prefix_sha'] = fingerprint(stats,logs)
    return out,[dict(ident,**r) for r in details]


def save_tsv(name, rows):
    keys = ['name','seed','entity','arm','eff_amp']
    keys.extend(sorted({k for row in rows for k in row}-set(keys)))
    def render(x):
        if isinstance(x,(list,dict)):
            return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
        return x
    with tempfile.NamedTemporaryFile('w',dir=HERE,newline='',delete=False) as f:
        w = csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:render(v) for k,v in r.items()})
    os.chmod(f.name,0o644)
    os.replace(f.name,HERE/name)


def compare(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r['name'],r['seed']),{})[r['entity'],r['arm']]=r
    count = 0
    for (name,seed), group in grouped.items():
        check(len({r['rna_tape_sha'] for r in group.values()})==1, 'RNA tapes differ')
        ion = {v['tape_sha'] for (e,k),v in group.items() if e!='RNA'}
        restarted = {v['restart_sha'] for v in group.values() if v['restart_sha']}
        check(len(ion)<=1 and len(restarted)<=1, f'ion/restart tapes differ {name} {seed}')
        orig = group.get(('K2','CoordTwoStage'))
        rep = group.get(('K2','CoordTwoStage_Restart'))
        if orig and rep:
            check(orig['prefix_sha']==rep['prefix_sha'],f'prefix mismatch {name} {seed}')
            orig['prefix_checked']=rep['prefix_checked']=49
            count+=1
    return count


def tests():
    """Use saved pre-restart reports and synthetic trips through the second stage."""
    root = V2/'results/7Q48/20261231'
    tp = read_npz(root/'K2_tape.npz')
    times = tape_arrays(tp, tp['eps0'].shape[1], 20261231)
    for mode in ['CoordHog','ExplicitCoord','TwoStage']:
        ent = 'RNA' if mode=='TwoStage' else 'K2'
        p = root/f'{ent}_{ARM[mode]}_a12'
        manifest(p)
        meta = parse(p/'meta.json')
        n = meta['atoms']
        tail(parse(p/'tail.json'))
        for label in ('raw','polished'):
            safety(p,label,ent,n,meta[label])
        steps = parse(p/'step_stats.json')
        logs = parse(p/'forces.json')
        def run(second):
            order = visits(second)
            s = [dict(steps[i-94],pass2=rep) for i,rep in order]
            f = [dict(logs[i-94],force_s=.02 if second else .01) for i,_ in order]
            trajectory(s,f,mode,times,n,second,meta['max_force_grad_dx'])
            return fingerprint(s,f)
        check(run(False)==run(True),'time-independent prefix')
    first = dict(steps[0],pass2=False)
    for bad in (dict(first,actual_rms=first['actual_rms']*.16),dict(first,eff_amp=.16)):
        try:
            gain(bad,bad['t'],n)
        except ValueError:
            pass
        else:
            raise ValueError('bad gain accepted')
    for flag in (False,True):
        check(not trajectory([],[],'NoForce',times,n,flag,[0.,0.,0.]), 'unexpected control step')
    k = total = 0
    for name,seed,entity,arms in design('restart'):
        root = V2/'results'/name/str(seed)
        t = read_npz(root/'K2_tape.npz')
        rna = read_npz(reference(name,seed)[0]/'tape.npz')
        tape_arrays(t,t['eps0'].shape[1],seed)
        for key,value in rna.items():
            check(same(value,t[key][...,:-2,:] if key in ('eps','eps0') else t[key]),'RNA prefix')
        k += 1
    for path in sorted((V2/'results').glob('*/*/*/meta.json')):
        meta = parse(path)
        tail(parse(path.parent/'tail.json'))
        for label in ('raw','polished'):
            safety(path.parent,label,meta['entity'],meta['atoms'],meta[label])
            total += 1
    check(k==7 and total==184,'historical coverage')
    print('PASS 7 historical tape pairs, 184 endpoint safety checks, 3 historical force reports, '
          'synthetic 66/83 visits, controls, prefix ignoring force_s, and rejection of wrong gain')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--strict',action='store_true',help='require the full 76-arm matrix')
    ap.add_argument('--self-test',action='store_true',help='historical and injected test cases only')
    args = ap.parse_args()
    src = WAVE/'src/SHA256SUMS'
    source = 'f2a80d6d9f7f4e4da4c5f1eda10f2266f9f5da70303d21c3389d83874bca5ade'
    pin(src,source)
    for line in src.read_text().splitlines():
        expected, path = line.split('  ',1)
        pin(src.parent/path,expected)
    if args.self_test:
        tests()
        return
    expected = {RESULTS/n/str(s)/f'{e}_{k}_a{round(100*amp(k)):02d}':(n,s,e,k)
                for n,s,e,arms in design('all') for k in arms}
    check(len(expected)==76,'incorrect frozen roster')
    rows,steps = [],[]
    for path in sorted(RESULTS.glob('*/*/*/SHA256SUMS')):
        folder = path.parent
        check(folder in expected,f'unexpected run {folder}')
        digest = manifest(folder,partial=not args.strict)
        if digest is None:
            print('pending manifest',folder.name,file=sys.stderr)
            continue
        try:
            row,detail = inspect(folder,digest,source,expected[folder])
        except Exception as err:
            raise ValueError(f'{folder}: {err}') from err
        rows.append(row)
        steps.extend(detail)
    pairs = compare(rows)
    summary = dict(runs=len(rows),guided=sum(r['vjps']>0 for r in rows),
                   restart_runs=sum(bool(r['restart_sha']) for r in rows),matched_prefixes=pairs,
                   vjps=len(steps),pass2_vjps=sum(r['pass2'] for r in steps),
                   total_steps=sum(r['updates'] for r in rows),
                   tail_microsteps=sum(r['microsteps'] for r in rows),
                   backtracks=sum(r['rollbacks'] for r in rows),
                   rejected_microsteps=sum(r['rejected_microsteps'] for r in rows),
                   tail_slots_with_violations=sum(r['tail_bad_slots'] for r in rows),
                   raw_safe=sum(r['raw_all_safety_ok'] for r in rows),
                   polished_safe=sum(r['polished_all_safety_ok'] for r in rows),
                   raw_clashes=sum(r['raw_all_clash_lt20'] for r in rows),
                   polished_clashes=sum(r['polished_all_clash_lt20'] for r in rows),
                   rms_floor=sum(r['floor'] for r in steps),
                   cap_inferred=sum(r['cap_inferred'] for r in steps))
    if args.strict:
        for key, value in dict(runs=76,guided=54,restart_runs=14,matched_prefixes=7,
                               vjps=3683,pass2_vjps=119,total_steps=15438,tail_microsteps=12160).items():
            check(summary[key]==value,f'{key}: expected {value}, found {summary[key]}')
    if rows:
        save_tsv('runs.tsv',rows)
        save_tsv('steps.tsv',steps)
    print(json.dumps(summary,sort_keys=True))
    print('Audit covers committed outputs and logged guided visits. CPU regeneration verifies '
          'rotation seeds. Gaussian CUDA arrays are checked for sharing, shape and reuse, '
          'not regenerated. Unguided paths have no per-step force traces.')


if __name__=='__main__':
    main()
