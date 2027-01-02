# NON_PRODUCTION_RESEARCH · Stage 2 HOLD
"""One-sided rational certificates for displacements from the supplied input.

A negative screen means UNKNOWN. Only integer-ratio comparisons can reject.
Coordinates are interpreted as their exact binary values. Bounds use decimal
units, and we allow the larger of binary and decimal displacement radii.
"""
from fractions import Fraction as F
from itertools import combinations
from math import sqrt

import numpy as np

from .common import conflicts, dist

TAG = 'NON_PRODUCTION_RESEARCH · Stage 2 HOLD'
EPS = F(1, 10**6)
TAU = 2 - EPS
DRIFT = F(45, 1000)
LINK = (F('1.52'), F('1.70'))
WEIGHTS = (F(2, 3), F(1, 3), F(1, 2))


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _cap(x):
    return max(F.from_float(float(x)), F(str(float(x))))


def _delta(x, i, j):
    # Subtract only after lifting both operands, even for mixed exponents.
    return [F.from_float(float(a)) - F.from_float(float(b)) for a, b in zip(x[i], x[j])]


def _sq(u):
    return sum(a*a for a in u)


def _bound(u, ri, rj, lo, hi, *, rigid=False, limited=False):
    """Compare squared distances with signed cutoffs. No square roots in a proof."""
    slack = F(0) if rigid else ri + rj
    if limited:
        slack = min(slack, DRIFT)
    d2 = _sq(u)
    low = lo - EPS - slack
    high = None if hi is None else hi + EPS + slack
    if low > 0 and d2 < low*low:
        side, cut, residual = 'low', low, low*low - d2
    elif high is not None and d2 > high*high:
        side, cut, residual = 'high', high, d2 - high*high
    else:
        return None
    return dict(u=list(map(str, u)), radii=[str(ri), str(rj)], same_rigid=rigid,
                lo=str(lo), hi=None if hi is None else str(hi), d2=str(d2),
                drift_limit=str(DRIFT) if limited else None, slack=str(slack),
                side=side, cutoff=str(cut), squared_slack=str(residual), eps=str(EPS))


def _joint(u, v, r, w):
    # min of two final squared distances <= weighted mean <= A + sqrt(B).
    a = w*_sq(u) + (1-w)*_sq(v) + r*r
    z = [w*x + (1-w)*y for x, y in zip(u, v)]
    b = 4*r*r*_sq(z)
    gap = TAU*TAU - a
    if gap <= 0 or gap*gap <= b:
        return None
    upper = float(a) + sqrt(float(b))  # Display only.
    return dict(u=list(map(str, u)), v=list(map(str, v)), radius=str(r), weight=str(w),
                A=str(a), four_r2_norm_z2=str(b), tau=str(TAU), gap=str(gap),
                squared_slack=str(gap*gap-b), upper_d2=upper, upper_d=sqrt(upper))


def _first_joint(t, x, caps, edges):
    """One witness per slot suffices. At least one neighbour must already clash."""
    fixed = t['heavy'] & (caps == 0)
    i, j = edges.T
    moving = np.union1d(i[(caps[i] > 0) & fixed[j]], j[(caps[j] > 0) & fixed[i]])
    n = len(x)
    ex = t['ex']
    for p in moving:
        r = float(caps[p])
        u = x[p] - x
        dd = np.einsum('ij,ij->i', u, u)
        near = np.flatnonzero(fixed & (dd < (2 + r + 1.e-6)**2))
        if len(near) < 2:
            continue
        codes = np.minimum(p, near)*n + np.maximum(p, near)
        idx = np.searchsorted(ex, codes)
        found = idx < len(ex)
        found[found] = ex[idx[found]] == codes[found]
        for j, k in combinations(near[~found], 2):
            if min(dd[j], dd[k]) >= 4:
                continue
            dot = float(u[j] @ u[k])
            for w in WEIGHTS:
                f = float(w)
                a = r*r + f*dd[j] + (1-f)*dd[k]
                if a >= 4:
                    continue
                z2 = f*f*dd[j] + (1-f)**2*dd[k] + 2*f*(1-f)*dot
                if (4-a)**2 <= 4*r*r*z2:
                    continue
                proof = _joint(_delta(x, p, j), _delta(x, p, k), _cap(r), w)
                if proof is not None:
                    return [dict(pivot=int(p), centres=[int(j), int(k)],
                                 centre_radii=['0', '0'], **proof)]
    return []


def certify(t, raw, caps):
    """Supply a validated common graph, input coordinates and total radius per atom.

    The cumulative stages are single_impossible, single_joint_impossible and
    full_impossible. Cross-class polymer links enter only in the last stage.
    Joint search stops at its first proof and is skipped after an original
    single-edge proof. Counts are returned witnesses, not disjoint failures.
    """
    x = np.asarray(raw, dtype=np.float64)
    r = np.asarray(caps, dtype=np.float64)
    n = len(x)
    _need(x.shape == (n, 3) and n > 0 and np.isfinite(x).all(), 'input coordinates')
    _need(r.shape == (n,) and np.isfinite(r).all() and np.all(r >= 0), 'radius')
    edges, d, kind = conflicts(t, x)
    i, j = edges.T
    clash, bonds = [], []
    for k in np.flatnonzero(d + r[i] + r[j] < 2):
        a, b = int(i[k]), int(j[k])
        proof = _bound(_delta(x, a, b), _cap(r[a]), _cap(r[b]), F(2), None)
        if proof is not None:
            clash.append(dict(edge=[a, b], kind=int(kind[k]), **proof))

    e, bc, link = t['bonds'], t['bc'], t['link']
    lo, hi = t['lo'], t['hi']
    i, j = e.T
    d = dist(x, e)
    slack = np.minimum(r[i]+r[j], np.where(bc == 0, np.inf, .045))
    for k in np.flatnonzero((d+slack < lo) | (d-slack > hi)):
        a, b = int(i[k]), int(j[k])
        code = int(bc[k])
        cross = bool(link[k] and code not in (0, 2))
        low, high = LINK if link[k] else (
            F(str(float(lo[k]))), None if np.isposinf(hi[k]) else F(str(float(hi[k]))))
        proof = _bound(_delta(x, a, b), _cap(r[a]), _cap(r[b]), low, high,
                       limited=code != 0)
        if proof is not None:
            bonds.append(dict(edge=[a, b], kind=code, link=bool(link[k]), cross=cross, **proof))
    nc = sum(b['cross'] for b in bonds)
    single = bool(clash) or len(bonds) > nc
    joint = [] if single else _first_joint(t, x, r, edges)
    full = single or bool(joint) or nc > 0
    return dict(tag=TAG, decision='IMPOSSIBLE' if full else 'UNKNOWN', eps=str(EPS),
                impossible=bool(clash), n_impossible=len(clash), clash_witnesses=clash,
                covalent_impossible=bool(bonds), n_bonds_impossible=len(bonds), bond_witnesses=bonds,
                single_impossible=single, joint_impossible=bool(joint), joint_searched=not single,
                joint_witnesses=joint, n_joint_impossible=len(joint),
                single_joint_impossible=single or bool(joint), cross_impossible=nc > 0,
                n_cross_impossible=nc, full_impossible=full,
                n_full_impossible=len(clash)+len(bonds)+len(joint))


def tests():
    """Replay the original 48, two-centre 80, and cross-link 10 exact cases."""
    rows = []

    def add(family, expected, proof, **inputs):
        rows.append(dict(family=family, inputs=inputs, proof=proof,
                         expected='IMPOSSIBLE' if expected else 'UNKNOWN',
                         actual='IMPOSSIBLE' if proof is not None else 'UNKNOWN'))

    zero = F(0)
    for label, ri, rj, rigid in [('frozen', zero, zero, False), ('one', zero, F('.20'), False),
                                 ('two', F('.15'), F('.20'), False), ('rigid', F('.15'), F('.20'), True)]:
        r = zero if rigid else ri+rj
        for side in ('low', 'high'):
            lo, hi = (F(2), None) if side == 'low' else LINK
            for gap in (-F('.03'), zero, EPS/2, EPS*999/1000, 2*EPS, F('.03')):
                if side == 'low' and gap == EPS*999/1000:
                    continue
                d = lo-r-gap if side == 'low' else hi+r+gap
                proof = _bound([d, zero, zero], ri, rj, lo, hi, rigid=rigid)
                feasible = None
                if gap <= 0:
                    change = max(zero, lo-d) if side == 'low' else -max(zero, d-hi)
                    left, right = (-change*ri/r, d+change*rj/r) if r else (zero, d)
                    _need(abs(left) <= ri and abs(right-d) <= rj and right-left >= lo and
                          (hi is None or right-left <= hi), 'feasible case')
                    feasible = [str(left), str(right)]
                add('single', gap > EPS, proof, policy=label, side=side, gap=str(gap),
                    initial=str(d), ri=str(ri), rj=str(rj), feasible_points=feasible)
    for r in map(F, ('.05', '.1', '.2', '.35')):
        d = 2-r
        proof = _bound([d, zero, zero], r, zero, F(2), None)
        _need(d+r == 2 and d*d+r*r < 4, 'opposite neighbours')
        add('single', False, proof, policy='opposite_fixed_endpoints', r=str(r),
            fixed_x=[str(-d), str(d)], mean_squared_upper=str(d*d+r*r))
    for r in map(F, ('.1', '.5', '.35', '1.48')):
        for deficit in (-F('.1'), zero, EPS/2, EPS, 2*EPS, F('.1')):
            q = [2-r-deficit, zero, zero]
            for w in WEIGHTS:
                add('joint', deficit > EPS, _joint(q, q, r, w), geometry='aligned',
                    radius=str(r), weight=str(w), deficit=str(deficit))
        q = [2-r, zero, zero]
        add('joint', True, _joint(q, [-q[0], zero, zero], r, F(1, 2)),
            geometry='opposite', radius=str(r))
        add('joint', False, _joint([2, zero, zero], [zero, 2, zero], r, F(1, 2)),
            geometry='orthogonal', radius=str(r))
    for side in ('low', 'high'):
        for gap in (-EPS, zero, EPS/2, EPS, 2*EPS):
            d = LINK[0]-DRIFT-gap if side == 'low' else LINK[1]+DRIFT+gap
            proof = _bound([d, zero, zero], F('1.48'), F('.35'), *LINK, limited=True)
            add('cross', gap > EPS, proof, side=side, initial=str(d), gap=str(gap))
    fp = sum(c['expected'] == 'UNKNOWN' and c['actual'] == 'IMPOSSIBLE' for c in rows)
    fn = sum(c['expected'] == 'IMPOSSIBLE' and c['actual'] == 'UNKNOWN' for c in rows)
    counts = {k: sum(c['family'] == k for c in rows) for k in ('single', 'joint', 'cross')}
    _need(counts == dict(single=48, joint=80, cross=10) and fp == fn == 0, 'analytic tests')
    return dict(tag=TAG, n=len(rows), n_single=48, n_joint=80, n_cross=10, joint_unknown=4,
                false_reject=fp, missed_strict_bounds=fn, eps=str(EPS),
                expected_impossible=sum(c['expected'] == 'IMPOSSIBLE' for c in rows), tests=rows)
