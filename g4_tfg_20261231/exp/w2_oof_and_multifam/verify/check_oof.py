#!/usr/bin/env python3
"""CPU log audit. Run with -B and optionally --strict for the complete matrix.
Only the four JSON logs are hashed against each slot manifest. Safety is
checked from reported counters. No prediction or reference coordinates read.
"""
from pathlib import Path
import os,sys
HERE = Path(__file__).resolve().parent
WAVE = HERE.parent
TEAM = WAVE.parents[1]
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', HOME=str(HERE), TMPDIR=str(HERE),
                  XDG_CACHE_HOME=str(HERE), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', NVIDIA_TF32_OVERRIDE='0', LAYERNORM_TYPE='torch',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8')
import argparse
from collections import Counter
import csv, hashlib, itertools, json, math
import numpy as np

SEED = 20261231
PANEL = TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
PANEL_SHA = '36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
OOF = TEAM/'audits/b15_w1c_audit/oof_candidates.json'
OOF_SHA = '0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a'
BASE = TEAM/'exp/w1b_g4_v2/results'
LOGS = ('meta.json','step_stats.json','forces.json','tail.json')
F = np.float32


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(data):
    def finite(s):
        f = float(s)
        require(math.isfinite(f), 'nonfinite JSON number')
        return f
    return json.loads(data, parse_constant=finite, parse_float=finite)


def roster():
    raw = OOF.read_bytes()
    require(digest(raw)==OOF_SHA, 'OOF digest')
    doc = load(raw)
    raw = PANEL.read_bytes()
    require(digest(raw)==PANEL_SHA, 'sequence panel digest')
    panel = list(csv.DictReader(raw.decode().splitlines(),delimiter='\t'))
    require(len(panel)==len(doc)==12 and {r['id'] for r in panel}==set(doc), 'panel identities')
    jobs,folds = {},{}
    for row in panel:
        name,seq = row['id'],row['sequence']
        info = doc[name]
        require(seq==info['seq'] and digest(seq.encode())==row['sha256'], f'{name} sequence')
        if name=='8FYH':
            require(info['status']=='no_fold' and info['fold'] is None and not info['candidates'],
                    'no-fold control must stay outside the candidate slots')
            continue
        require(info['status']=='ok' and info['fold'] in ('fold1','fold2','fold3')
                and info['key']==info['fold']+'_'+name, f'{name} fold')
        folds[name]=info['fold']
        for slot,entry in enumerate(info['candidates'],1):
            rings = entry['candidate']['rings']
            members = [k for layer in rings for k in layer]
            require(entry['slot']==slot and all(len(r)==4 for r in rings)
                    and len(members)==len(set(members))
                    and all(type(k) is int and 0<=k<len(seq) and seq[k]=='G' for k in members),
                    f'{name} slot {slot} topology')
            jobs[name,slot] = rings
    require(len(jobs)==44 and len({n for n,_ in jobs})==11
            and Counter(map(len,jobs.values()))=={2:22,3:18,4:4}, 'candidate denominator')
    return jobs,folds


def baseline(name):
    root = BASE/name/str(SEED)
    m = load((root/'K2_NoForceV2_a00/meta.json').read_bytes())
    tp = root/'K2_tape.npz'
    with tp.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    require((m['name'],m['seed'],m['entity'],m['arm'],m['vjps'],m['tape_sha'])
            ==(name,SEED,'K2','NoForceV2',0,sha), f'{name} no-force tape')
    with np.load(tp,allow_pickle=False) as z:
        s = z['schedule']
    require(s.dtype==F and s.shape==(201,) and s[-1]==0 and np.all(s[:-1]>s[1:]),
            f'{name} schedule')
    t = s[:-1]*np.where(s[1:]>1,F(1.8),F(1))
    require(np.flatnonzero((t>=1.2)&(t<=140)).tolist()==list(range(94,160))
            and np.flatnonzero(t<1.2).tolist()==list(range(160,200)) and t[136]>12>t[137],
            f'{name} schedule windows')
    return sha,t,m['atoms']


def committed(folder,strict):
    path = folder/'SHA256SUMS'
    if not path.is_file():
        return None
    require(not path.is_symlink(), 'manifest symlink')
    text = path.read_text()
    rows = [r.split('  ',1) for r in text.splitlines()]
    if not text.endswith('\n') or not all(len(row)==2 for row in rows):
        require(not strict, 'partial manifest')
        return None
    sums = {name.removeprefix('./'):sha for sha,name in rows}
    require(len(sums)==len(rows), 'repeated manifest entry')
    if not all(key in sums for key in LOGS):
        require(not strict, 'missing manifest entry')
        return None
    records = []
    for key in LOGS:
        p = folder/key
        require(not p.is_symlink(), 'log symlink')
        raw = p.read_bytes()
        require(digest(raw)==sums[key], f'changed {key}')
        records.append(load(raw))
    require(text==path.read_text(), 'manifest changed during read')
    return records


def envelope(t):
    if t>60:
        return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:
        return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.


def check_step(s,i,t,n):
    require(s['i']==i and s['pass2'] is False and s['t']==t and s['eff_amp']==.12,
            f'step {i} order/time/amplitude')
    env = envelope(t)
    requested = .12*env*t
    require(math.isclose(s['env'],env,rel_tol=1e-12)
            and math.isclose(s['requested_rms'],requested,rel_tol=1e-12), f'step {i} envelope')
    g,r = s['vjp_rms'],s['actual_rms']
    limit = requested*min(1.,g/.01)
    tol = 5e-6*limit+1.e-9
    require(g>=0 and 0<=r<=limit+tol and (g==0)==(r==0), f'step {i} VJP RMS')
    capped = r<limit-tol
    if capped:
        require(r+tol>=2.8*t/math.sqrt(3*n), f'step {i} impossible cap')
    return Counter(floor_steps=int(g<.01),cap_inferred=int(capped),zero_steps=int(r==0))


def check_tail(rows):
    require(len(rows)==40 and [v['i'] for v in rows]==list(range(160,200)), 'tail indices')
    for row in rows:
        bt = row['backtracks']
        require(len(bt)==row['microsteps']==4 and all(type(v) is int and 0<=v<=5 for v in bt)
                and row['rejected']==bt.count(5) and row['rollbacks']==sum(bt)
                and type(row['bad_end']) is int and row['bad_end']>=0,
                f"tail accounting at {row['i']}")
        cap = .025*sum(.5**v for v in bt if v<5)
        require(0<=row['max_atom_move']<=cap+1e-4, f"tail cap at {row['i']}")
    return Counter(tail_slots=len(rows),microsteps=4*len(rows),
                   rollbacks=sum(v['rollbacks'] for v in rows),
                   rejected=sum(v['rejected'] for v in rows),
                   bad_tail_slots=sum(v['bad_end']>0 for v in rows))


def safety(log):
    gates = ('clash_lt15','clash_lt20','o3p_missing','o3p_gt2','o3p_lt13',
             'c1_chirality_nonpos','ccd_bond_outliers')
    for k in (*gates,'ion_clash_lt15','ion_clash_lt20','all_clash_lt15','all_clash_lt20'):
        require(type(log[k]) is int and log[k]>=0, f'safety counter {k}')
    for k in ('','ion_','all_'):
        require(log[k+'clash_lt15']<=log[k+'clash_lt20'], 'clash threshold nesting')
    for k in ('clash_lt15','clash_lt20'):
        require(log[k]+log['ion_'+k]==log['all_'+k], f'safety sum {k}')
    ok = not any(log[k] for k in gates)
    require(log['safety_ok'] is ok and log['all_safety_ok'] is (ok and log['ion_clash_lt20']==0),
            'safety gate conjunction')
    return Counter({k:int(log[k]) for k in (*gates,'ion_clash_lt15','ion_clash_lt20',
            'all_clash_lt15','all_clash_lt20','safety_ok','all_safety_ok')})


def check_force(f,i,t,layers):
    late = t<12.
    require(f['arm']=='CoordTwoStage' and f['t']==t and f['edges']==4*layers
            and not f.get('stems') and not f.get('skipped'), f'force step {i}')
    want = dict(hog=1.,coord=1.,plan=.2 if late else 0.,pore_minr=.15 if late else 0.)
    require(want==f['weights'] and set(f['terms'])=={k for k,v in want.items() if v},
            f'force terms {i}')
    for term in f['terms'].values():
        require(term['info']['loss']>=0 and len(term['raw_rms'])==1 and term['raw_rms'][0]>=0,
                f'loss or norm {i}')
    require(f['safe_norm'][0]>=0 and f['phys_norm'][0]>=0, f'projected force {i}')
    if late:
        require(f['planes']==layers and 0<=f['plane_masked']<=layers,f'plane log {i}')
    costs = f['assignment_costs']
    require(len(costs)==(6 if layers==4 else 2) and min(costs)>=0 and
            f['terms']['coord']['info']['loss']==min(costs) and
            f['assignment_ties']==costs.count(min(costs)), f'coordination costs {i}')
    best = costs.index(min(costs))
    stats = Counter(vjps=1,late=int(late),ties=int(f['assignment_ties']>1),
                    masked_planes=f.get('plane_masked',0))
    if layers==4:
        # Six injective maps from ion index to gap, first minimum in lexicographic order.
        gaps = list(itertools.permutations(range(3),2))[best]
        order = sorted(range(2),key=gaps.__getitem__)
        pairs = [[gaps[k],k] for k in order]
        omitted = 3-sum(gaps)
        require(f['gap_by_ion']==list(gaps) and f['gap_ion_pairs']==pairs
                and f['omitted_gap']==omitted, f'four-layer assignment {i}')
        stats['four_layer_steps'] = 1
        stats[f'omitted_gap_{omitted}'] = 1
    else:
        order = list(list(itertools.permutations(range(2),layers-1))[best])
        require('omitted_gap' not in f, f'unexpected unassigned gap {i}')
    require(f['ion_assignment']==order, f'ion order {i}')
    # Check reported array dimensions only. Do not rescore structures.
    distances = f['ion_o6_distances']
    require(len(distances)==len(order) and all(len(r)==8 for r in distances),
            f'coordination log shape {i}')
    return stats


def audit(name,slot,rings,base,records,fold):
    meta,steps,forces,tail = records
    sha,times,n = base
    require((meta['name'],meta['seed'],meta['entity'],meta['arm'],meta['slot'])
            ==(name,SEED,'K2','CoordTwoStage',slot) and type(meta['slot']) is int,
            'slot identity')
    require(meta['oof_sha']==OOF_SHA and meta['rings']==rings and meta['oracle'] is False
            and meta['fold']==fold and meta['adjacency']==[[j,j+1] for j in range(len(rings)-1)],
            'OOF ring identity and direction')
    require(meta['tape_sha']==sha and meta.get('atoms',n)==n, 'shared K2 tape')
    require(meta['budget']==meta['eff_amp']==.12 and meta['updates']==200 and meta['tail_slots']==40
            and len(forces)==len(steps)==meta['vjps']==66,'step counts or gain')
    stats = check_tail(tail)
    for i,(s,f) in enumerate(zip(steps,forces),94):
        t = float(times[i])
        stats.update(check_step(s,i,t,n))
        stats.update(check_force(f,i,t,len(rings)))
    require(stats['late']==23,'switch count')
    polished = safety(meta['polished'])
    require(tail[-1]['bad_end']==sum(polished[k] for k in
            ('ccd_bond_outliers','o3p_gt2','o3p_lt13','c1_chirality_nonpos')), 'tail log mismatch')
    return stats,safety(meta['raw']),polished


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--strict',action='store_true',help='Require every frozen candidate slot')
    args = ap.parse_args()
    jobs,folds = roster()
    bases = {name:baseline(name) for name in sorted({n for n,_ in jobs})}
    folders = {WAVE/'oof'/name/str(SEED)/f'slot{slot}':(name,slot) for name,slot in jobs}
    foreign = {p.parent for p in (WAVE/'oof').glob('*/*/slot*/SHA256SUMS')}-set(folders)
    require(not foreign, f'unexpected OOF slot paths {sorted(foreign)}')
    stats,raw,polished,layers = Counter(),Counter(),Counter(),Counter()
    slots,missing,unsafe = Counter(),[],[]
    for folder,(name,slot) in folders.items():
        try:
            records = committed(folder,args.strict)
            if records is None:
                missing.append([name,slot])
                continue
            rings = jobs[name,slot]
            trace,pre,post = audit(name,slot,rings,bases[name],records,folds[name])
        except Exception as e:
            raise ValueError(f'{name} slot {slot}: {e}') from e
        if not post['all_safety_ok']:
            unsafe.append([name,slot])
        slots[name]+=1
        layers[len(rings)]+=1
        stats.update(trace)
        raw.update(pre)
        polished.update(post)
    count = sum(slots.values())
    require(stats['vjps']==66*count and stats['late']==23*count
            and stats['four_layer_steps']==66*layers[4] and stats['tail_slots']==40*count
            and stats['microsteps']==160*count, 'summary denominators')
    if args.strict:
        require(not missing and count==44, f'completed {count}/44, missing {missing}')
    print(json.dumps(dict(expected=len(jobs),completed=count,by_name=slots,by_layers=layers,
          missing=missing,no_fold='8FYH',tape_matches=count,trace=stats,logged_raw=raw,
          logged_polished=polished,unsafe_slots=unsafe),sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
