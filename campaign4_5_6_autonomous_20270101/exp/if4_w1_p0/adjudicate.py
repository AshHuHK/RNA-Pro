"""Frozen CPU scorekeeper. Reads numerical audit tables only. No model or coordinates."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal as Dec
from fractions import Fraction as Q
from pathlib import Path
from statistics import median

IDS = tuple(f'w{i:02d}' for i in range(1, 9))
DOMAINS = ('ref', 'pred')
TYPES = ('rigid', 'flex')
TRUE = 'TrueForce'
ORTHO = 'J_ortho_stack'
DECOYS = ('J_perm_DA', 'J_shift_stack', 'NonSpec_Compress')
ARMS_A = (TRUE, *DECOYS, ORTHO, 'RepulsionOnly')
ARMS_B = (*ARMS_A, 'Reverse', 'Random')
COMMON = 'id domain kind idx strain lrms hard arm E'.split()
EXTRA = 'dl D Datt Dpart Dpart_true part_gap accepted hard_after rna_move'.split()
EPS = Dec('1e-7')
CAP = Dec('.10')
HALF = Q(1, 2)

def need(ok, why):
    if not ok:
        raise ValueError(why)

def finite(s):
    d = Dec(s)
    need(d.is_finite(), f'nonfinite metric {s!r}')
    return d

def bit(s):
    need(s in ('0', '1'), f'invalid bit {s!r}')
    return int(s)

@dataclass(slots=True, frozen=True)
class Row:
    strain: int
    lrms: Dec
    hard: int
    E: Dec
    dl: Dec = Dec(0)
    D: Dec = Dec(0)
    Datt: Dec = Dec(0)
    Dpart: Dec = Dec(0)
    Dpart_true: Dec = Dec(0)
    part_gap: Dec = Dec(0)
    accepted: int = 0
    hard_after: int = 0
    rna_move: Dec = Dec(0)

    @property
    def down(self):
        return int(self.accepted and self.D > EPS and self.dl < 0)

def parse_row(d, stage):
    info = (int(d['strain']), finite(d['lrms']), bit(d['hard']), finite(d['E']))
    need(info[1] >= 0, 'negative L')
    if stage == 'a':
        return Row(*info)
    diag = d['arm'] in (*DECOYS, ORTHO)
    parts = [finite(d[f] if diag else d[f] or '0') for f in ('Dpart','Dpart_true','part_gap')]
    r = Row(*info, finite(d['dl']), finite(d['D']), finite(d['Datt']), *parts,
            bit(d['accepted']), bit(d['hard_after']), finite(d['rna_move']))
    need(min(r.D, r.Datt, *parts, r.rna_move) >= 0, 'negative RMS')
    need(r.accepted or (r.D == 0 and r.dl == 0), 'rejected but moved')
    return r

def parse(stream, stage):
    arms = ARMS_A if stage == 'a' else ARMS_B
    required = set(COMMON + (EXTRA if stage == 'b' else []))
    reader = csv.DictReader(stream, delimiter='\t')
    names = reader.fieldnames or []
    need(len(set(names)) == len(names) and required <= set(names), 'incomplete or duplicated header')
    data = defaultdict(dict)
    for line, d in enumerate(reader, 2):
        try:
            need(None not in d and None not in d.values(), 'wrong field count')
            t, dom, k, idx, arm = d['id'], d['domain'], d['kind'], int(d['idx']), d['arm']
            need(t in IDS and dom in DOMAINS and k in (*TYPES, 'real', 'crystal')
                 and arm in arms, 'unknown label')
            cell = data[t,dom,k,idx]
            need(arm not in cell, f'duplicate {arm}')
            r = parse_row(d, stage)
            if cell:
                first = next(iter(cell.values()))
                need((r.strain,r.lrms,r.hard) == (first.strain,first.lrms,first.hard),
                     'arms do not share initial state')
            cell[arm] = r
        except (ArithmeticError, ValueError, TypeError) as exc:
            raise ValueError(f'P0{stage} line {line}: {exc}') from exc
    for key, cell in data.items():
        need(set(cell) == set(arms), f'arm coverage {key}')
    return dict(data)

def validate_a(a):
    """Require exactly both domains on each target, all proposals, and the two anchors."""
    expected = set()
    kinds = {}
    has_flex = {(t,dom) for t,dom,k,i in a if k == 'flex'}
    for t in IDS:
        kinds[t] = TYPES if any((t,d) in has_flex for d in DOMAINS) else ('rigid',)
        for d in DOMAINS:
            expected.update([(t,d,'real',1),(t,d,'crystal',0)])
            for k in kinds[t]:
                expected.update((t,d,k,i) for i in range(512))
    need(set(a) == expected, f'P0a missing {len(expected-set(a))} extra {len(set(a)-expected)}')
    for t in IDS:
        for d in DOMAINS:
            for k in kinds[t]:
                histogram = Counter(a[t,d,k,i][TRUE].strain for i in range(512))
                spec = {0:512} if k == 'rigid' else dict.fromkeys(range(8),64)
                need(histogram == spec, f'bad strain counts {t}/{d}/{k}')
    wrong = [t for t in IDS if a[t,'pred','real',1][TRUE].lrms >= 2]
    need(len(wrong) == 5, f'expected 5 real misses, found {len(wrong)}')
    return kinds, wrong

def validate_b(b,a):
    expected = {(t,d,k,i) for (t,d,k,i),cell in a.items()
                if d == 'pred' and k in TYPES and 2 <= cell[TRUE].lrms < 4}
    expected.update((t,'pred','real',i) for t in IDS for i in (1,2,3))
    need(set(b) == expected, f'P0b missing {len(expected-set(b))} extra {len(set(b)-expected)}')
    for key, cell in b.items():
        if key in a:
            old, new = a[key][TRUE], cell[TRUE]
            need((old.strain,old.lrms,old.hard)==(new.strain,new.lrms,new.hard),
                 f'initial state changed {key}')

def avg(v):
    return sum(v, Q(0))/len(v) if v else None

def med(v):
    return median(v) if v else None

def auc(near,mid):
    """All pairs from one fixed internal conformer. Low energy wins, tie = 1/2."""
    from bisect import bisect_left, bisect_right
    if not near or not mid:
        return None
    middle = sorted(mid)
    return Q(sum(2*len(mid) - bisect_left(middle,e) - bisect_right(middle,e)
                 for e in near), 2*len(mid)*len(near))

def layer_a(rows):
    by_strain = defaultdict(lambda: ([],[]))
    for r in rows:
        if r.lrms < 4:
            by_strain[r.strain][int(r.lrms >= 2)].append(r.E)
    matched = [(lo,hi) for lo,hi in by_strain.values() if lo and hi]
    return dict(matched_strata=len(matched), pairs=sum(len(lo)*len(hi) for lo,hi in matched),
                A=avg([auc(lo,hi) for lo,hi in matched]))

def bins(rows):
    return dict(n=len(rows), near=sum(r.lrms<2 for r in rows),
                mid=sum(2<=r.lrms<4 for r in rows), far=sum(4<=r.lrms for r in rows))

def compare(scores, controls, metric):
    result = []
    for c in controls:
        gap = scores[TRUE] - scores[c]
        result.append(dict(metric=metric, arm=c, primary=int(c!=ORTHO),
                           true_score=scores[TRUE], control_score=scores[c],
                           margin=gap, pass_gap=int(gap>=Q(1,20))))
    return result

def verdict(count, contrasts):
    return dict(targets_pass=count, coverage_gate=count>=6,
                specificity=all(r['pass_gap'] for r in contrasts if r['primary']),
                specificity_incl_ortho=all(r['pass_gap'] for r in contrasts))

def adjudicate_a(a):
    types, wrong = validate_a(a)
    summary = dict(stage='P0a', real_misses=wrong, kinds=types, domains={})
    tables = dict(target=[],levels=[],real=[],comparisons=[])
    for d in DOMAINS:
        real_count = Counter()
        scores = defaultdict(list)
        passed = Counter()
        for t in IDS:
            samples = {k:[a[t,d,k,i] for i in range(512)] for k in types[t]}
            for arm in ARMS_A:
                base = dict(id=t,domain=d,arm=arm)
                for split in ('clean','all'):
                    all_layers, pooled = [], []
                    for k,cells in samples.items():
                        all_rows = [x[arm] for x in cells]
                        rows = [r for r in all_rows if split=='all' or not r.hard]
                        s = layer_a(rows)
                        pooled.extend(rows)
                        all_layers.append(s)
                        tables['levels'].append(dict(**base,split=split,kind=k,
                           total=len(all_rows),hard=sum(r.hard for r in all_rows),**bins(rows),**s))
                    n = bins(pooled)
                    available = [s['A'] for s in all_layers if s['A'] is not None]
                    raw = avg(available)
                    missing = [k for k in ('near','mid') if n[k]<16]
                    if raw is None:
                        missing.append('no_match')
                    value = HALF if missing else raw
                    ok = not missing and value >= Q(13,20)
                    hard = sum(cell[arm].hard for cells in samples.values() for cell in cells)
                    total = sum(map(len,samples.values()))
                    tables['target'].append(dict(**base,split=split,total=total,hard=hard,
                        hard_rate=Q(hard,total),**n,matched_kinds=len(available),
                        matched_strata=sum(s['matched_strata'] for s in all_layers),
                        pairs=sum(s['pairs'] for s in all_layers),raw_A=raw,
                        missing=','.join(missing),A=value,pass_target=int(ok)))
                    if split=='clean':
                        scores[arm].append(value)
                        passed[arm] += ok
                        near = [r.E for r in pooled if r.lrms < 2]
                        anchor = a[t,d,'real',1][arm]
                        crystal = a[t,d,'crystal',0][arm]
                        wins = bool(near) and med(near) < anchor.E
                        tables['real'].append(dict(**base,wrong_pred=int(t in wrong),n_near=len(near),
                            median_near_E=med(near),real_L=anchor.lrms,real_E=anchor.E,real_hard=anchor.hard,
                            crystal_L=crystal.lrms,crystal_E=crystal.E,crystal_hard=crystal.hard,
                            near_better=int(wins)))
                        real_count[arm] += wins and t in wrong
        m = {k:med(v) for k,v in scores.items()}
        contrast = compare(m,ARMS_A[1:],'median_A')
        tables['comparisons'] += [dict(domain=d, **r) for r in contrast]
        v = verdict(passed[TRUE],contrast)
        v['pass'] = v['coverage_gate'] and v['specificity']
        v['pass_incl_ortho'] = v['coverage_gate'] and v['specificity_incl_ortho']
        summary['domains'][d] = dict(v,median_A=m,targets_pass_by_arm=dict(passed),
                                     real_better_of_5_by_arm=dict(real_count))
    real = summary['domains']['pred']['real_better_of_5_by_arm'][TRUE]
    summary.update(real_better_of_5=real, real_gate=real>=2)
    for key in ('pass','pass_incl_ortho'):
        summary[key] = summary['real_gate'] and all(v[key] for v in summary['domains'].values())
    return summary,tables

def weighted_median(groups):
    """Each nonempty kind has mass one. At an exact half cut use both endpoints."""
    from math import lcm
    groups = [g for g in groups if g]
    if not groups:
        return None
    scale = lcm(*(len(g) for g in groups))
    mass = scale * len(groups)
    xs = sorted((x,scale//len(g)) for g in groups for x in g)
    seen = 0
    for i,(x,w) in enumerate(xs):
        seen += w
        if 2*seen == mass:
            return (x+xs[i+1][0])/2
        if 2*seen > mass:
            return x

def descend(rows):
    down = sum(r.down for r in rows)
    return dict(n=len(rows),hard=sum(r.hard for r in rows),
                accepted=sum(r.accepted for r in rows),
                after_hard=sum(r.hard_after for r in rows),
                cap_violations=sum(r.D>CAP for r in rows),
                rna_moved=sum(r.rna_move!=0 for r in rows),
                max_D=max((r.D for r in rows),default=None),
                down=down,pooled_rate=Q(down,len(rows)) if rows else None,
                pooled_median_dl=med([r.dl for r in rows]))

def dose(true,j):
    pairs = ((j.D,true.D),(j.Datt,true.Datt),(j.Dpart,j.Dpart_true))
    reasons = []
    ratios = {}
    for k,(v,denom) in zip(('D','Datt','Dpart'),pairs):
        ratios[k+'_ratio'] = Q(v)/Q(denom) if denom>=EPS else None
        if denom<EPS or v<=0:
            reasons.append(k+'_zero')
        elif not 19*denom <= 20*v <= 21*denom:
            reasons.append(k+'_imbalance')
    if j.Dpart_true<EPS or 10*j.part_gap<j.Dpart_true:
        reasons.append('component_gap')
    return dict(**ratios,true_D=true.D,D=j.D,true_Datt=true.Datt,Datt=j.Datt,
                true_Dpart=j.Dpart_true,Dpart=j.Dpart,gap=j.part_gap,
                identifiable=int(not reasons),failures=','.join(reasons))

def audit_doses(b):
    out, summary = [], {}
    for arm in (*DECOYS,ORTHO):
        results = defaultdict(list)
        for (t,d,k,i),cell in sorted(b.items()):
            result = dose(cell[TRUE],cell[arm])
            out.append(dict(id=t,domain=d,kind=k,idx=i,arm=arm,**result))
            results['real' if k=='real' else 'synthetic'].append(result)
        summary[arm] = {}
        for split in ('real','synthetic','all'):
            group = results[split] if split!='all' else results['real']+results['synthetic']
            reasons = Counter(k for r in group for k in r['failures'].split(',') if k)
            n_pass = sum(r['identifiable'] for r in group)
            summary[arm][split] = dict(n=len(group),identifiable=n_pass,
                                        fail=len(group)-n_pass,reasons=dict(reasons))
    return out,summary

def adjudicate_b(b,a):
    types, wrong = validate_a(a)
    validate_b(b,a)
    summary = dict(stage='P0b',real_misses=wrong,kinds=types)
    tables = dict(target=[],levels=[],real=[],comparisons=[])
    tables['doses'], summary['doses'] = audit_doses(b)
    summary['dose_gate'] = all(summary['doses'][arm]['all']['fail']==0 for arm in DECOYS)
    summary['dose_gate_incl_ortho'] = summary['dose_gate'] and summary['doses'][ORTHO]['all']['fail']==0
    cap = {arm:sum(cell[arm].D>CAP for cell in b.values()) for arm in ARMS_B}
    moved = {arm:sum(cell[arm].rna_move!=0 for cell in b.values()) for arm in ARMS_B}
    summary.update(step_cap_violations=cap, rna_moved=moved,
                   step_gate=not any(cap.values()) and not any(moved.values()))
    groups = defaultdict(list)
    for (t,d,k,i),cell in sorted(b.items()):
        groups[t,k].append(cell)
    rates = defaultdict(list)
    hits, real_hits = Counter(), Counter()
    for t in IDS:
        for arm in ARMS_B:
            base = dict(id=t,domain='pred',arm=arm)
            for split in ('all','clean'):
                strata = []
                for k in types[t]:
                    rows = [cell[arm] for cell in groups[t,k] if split=='all' or not cell[arm].hard]
                    tables['levels'].append(dict(**base,split=split,kind=k,**descend(rows)))
                    if rows:
                        strata.append(rows)
                pooled = [r for rows in strata for r in rows]
                rates_k = [Q(sum(r.down for r in rows), len(rows)) for rows in strata]
                dls_k = [[r.dl for r in rows] for rows in strata]
                rate = avg(rates_k) if strata else Q(0)
                delta = weighted_median(dls_k)
                ok = rate>=Q(3,5) and delta is not None and delta<=Dec('-.02')
                tables['target'].append(dict(**base,split=split,**descend(pooled),
                       kinds_observed=len(strata),kinds_expected=len(types[t]),
                       rate=rate,median_dl=delta,
                       mean_kind_medians=avg([Q(med(v)) for v in dls_k]),
                       pass_target=int(ok)))
                if split=='all':
                    rates[arm].append(rate)
                    hits[arm] += ok
            n_real = sum(cell[arm].down for cell in groups[t,'real'])
            for i in (1,2,3):
                r = b[t,'pred','real',i][arm]
                tables['real'].append(dict(**base,idx=i,wrong_pred=int(t in wrong),lrms=r.lrms,
                         dl=r.dl,accepted=r.accepted,D=r.D,hard=r.hard,hard_after=r.hard_after,
                         down=r.down,down_of_3=n_real,two_of_3=int(n_real>=2)))
            real_hits[arm] += n_real>=2 and t in wrong
    macro = {arm:avg(v) for arm,v in rates.items()}
    contrast = compare(macro,ARMS_B[1:],'macro_descent')
    tables['comparisons'] = [dict(domain='pred',**r) for r in contrast]
    summary.update(**verdict(hits[TRUE],contrast),macro_descent=macro,
                   targets_pass_by_arm=dict(hits),real_pass_of_5_by_arm=dict(real_hits),
                   real_pass_of_5=real_hits[TRUE],real_gate=real_hits[TRUE]>=2)
    for suffix in ('','_incl_ortho'):
        direction = summary['coverage_gate'] and summary['specificity'+suffix] and summary['real_gate']
        summary['direction_gate'+suffix] = direction
        summary['pass'+suffix] = direction and summary['step_gate'] and summary['dose_gate'+suffix]
    return summary,tables

def render(x):
    if isinstance(x,Q):
        return str(Dec(x.numerator)/x.denominator)
    if isinstance(x,Dec):
        return str(x)
    raise TypeError(type(x).__name__)

def file_text(summary,tables):
    docs = {}
    for name,rows in tables.items():
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:render(v) if isinstance(v,(Dec,Q)) else v for k,v in row.items()})
        docs[name+'.tsv']=buf.getvalue()
    docs['summary.json']=json.dumps(summary,sort_keys=True,default=render,indent=2)+'\n'
    return docs

def evaluate(source,stage):
    sha = {}
    def read(s):
        name = f'p0{s}.tsv'
        blob = (source/name).read_bytes()
        sha[name] = hashlib.sha256(blob).hexdigest()
        return parse(io.StringIO(blob.decode('utf-8')),s)
    a = read('a')
    result = adjudicate_a(a) if stage=='a' else adjudicate_b(read('b'),a)
    result[0]['sources_sha256'] = sha
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir',type=Path)
    parser.add_argument('out_dir',type=Path)
    parser.add_argument('stage',choices=['a','b'])
    args = parser.parse_args()
    need(args.input_dir.resolve()!=args.out_dir.resolve(),'output must be separate')
    summary,tables = evaluate(args.input_dir,args.stage)
    docs = file_text(summary,tables)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    need(not any((args.out_dir/name).exists() for name in docs),'output file already exists')
    for name,content in docs.items():
        with (args.out_dir/name).open('x',encoding='utf-8',newline='') as f:
            f.write(content)
    print(docs['summary.json'],end='')

if __name__ == '__main__':
    main()
