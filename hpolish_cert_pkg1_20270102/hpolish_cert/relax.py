# NON_PRODUCTION_RESEARCH · Stage 2 HOLD
"""Reference-free CPU distance-geometry proposal. The caller owns final validation.

No file access or random state. All derivatives are with respect to point positions.
A hard cap is a ball about the input, never an incremental per-iteration limit.
"""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.spatial import cKDTree

TAG = "NON_PRODUCTION_RESEARCH · Stage 2 HOLD"
PLANE_MAX = .045
PLANE_GUARD = .035
PLANE_WEIGHT = 18.
PLANE_EPS = 1.e-10


def _need(cond, label):
    if not cond:
        raise ValueError(f"{TAG} | {label}")


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _length(v):
    return np.sqrt(_dot(v, v))


def _unit(v, length):
    return v / np.maximum(length[:, None], 1e-14)


def _contains(sorted_keys, values):
    if not sorted_keys.size:
        return np.zeros(values.shape, bool)
    index = np.minimum(np.searchsorted(sorted_keys, values), sorted_keys.size - 1)
    return sorted_keys[index] == values


def _indices(z, width, n, name):
    z = np.asarray(z)
    _need(z.dtype.kind in 'iu' and z.ndim == 2 and z.shape[1] == width
          and ((z >= 0) & (z < n)).all(), name + ' indices')
    _need(not (np.diff(np.sort(z, axis=1), axis=1) == 0).any(), name + ' repeated vertex')
    return z.astype(np.int64, copy=False)


def _validate(x, bonds, exclusion, meta, caps, budget):
    _need(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 2
          and x.shape[1] == 3 and len(x) > 0 and np.isfinite(x).all(), 'x0 float32 [N,3]')
    n = len(x)
    _need(isinstance(budget, (int, np.integer)) and not isinstance(budget, (bool, np.bool_))
          and 0 < budget <= 120, 'budget integer in [1,120]')
    _need(isinstance(meta, dict), 'pairs_meta dictionary')
    caps = np.asarray(caps)
    _need(caps.shape == (n,) and caps.dtype.kind == 'f' and np.isfinite(caps).all()
          and (caps >= 0.).all(), 'caps')
    caps = caps.astype(np.float64)
    def mask(name):
        arr = np.asarray(meta.get(name))
        _need(arr.dtype == bool and arr.shape == (n,), name + ' boolean mask')
        return arr
    heavy, rna, prot, frozen = [mask(k) for k in ('heavy', 'rna', 'protein', 'backbone_cb')]
    _need(not np.any(rna & prot), 'incompatible masks')
    legal = np.where(heavy & rna, 1.48, np.where(heavy & prot & ~frozen, .35, 0.))
    _need(np.all(caps <= legal), 'illegal motion radius')
    b = _indices(bonds, 2, n, 'bonds')
    l = np.sort(_indices(meta.get('links'), 2, n, 'links'), axis=1)
    q = _indices(meta.get('quads'), 4, n, 'quads')
    ex = np.asarray(exclusion)
    _need(ex.dtype == np.int64 and ex.ndim == 1 and (ex >= 0).all() and (ex < n*n).all()
          and (ex[:-1] < ex[1:]).all() and (ex // n < ex % n).all(), 'ordered exclusion codes')
    bid = b[:, 0] * n + b[:, 1]
    lid = l[:, 0] * n + l[:, 1]
    _need((b[:, 0] < b[:, 1]).all() and np.unique(bid).size == len(b)
          and np.array_equal(ex, np.sort(bid)), 'exclusion must be exactly all direct bonds')
    _need(np.unique(lid).size == len(l) and _contains(np.sort(bid), lid).all(), 'links outside bonds')
    return caps, heavy, b, _contains(np.sort(lid), bid), ex, q


def _contacts(x, heavy, caps, excluded):
    """Conservative superset including every reachable new clash and original static clashes."""
    n = len(x)
    ids = np.flatnonzero(heavy)
    tree = cKDTree(x[ids])
    edge = ids[tree.query_pairs(2.06 + 2.*float(caps.max()), output_type='ndarray')]
    i, j = edge.T
    d = _length(x[i] - x[j])
    keep = d <= 2.06 + caps[i] + caps[j]
    edge, d = edge[keep], d[keep]
    keep = ~_contains(excluded, edge[:, 0]*n + edge[:, 1])
    edge, d = edge[keep], d[keep]
    moving = (caps[edge[:, 0]] + caps[edge[:, 1]]) > 0.
    return edge[moving], int((d < 2.).sum()), int(((d < 2.) & ~moving).sum())


def _wedges(n, bonds, moving):
    """Every length-two covalent path, once up to exchanging its outer vertices."""
    src, dst = np.concatenate((bonds, bonds[:, ::-1]), axis=0).T
    deg = np.bincount(src, minlength=n)
    off = np.cumsum(deg) - deg
    adj = dst[np.argsort(src, kind='stable')]
    out = []
    for degree in np.unique(deg[deg >= 2]):
        center = np.flatnonzero(deg == degree)
        i, j = np.triu_indices(degree, 1)
        idx = off[center, None]
        out.append(np.column_stack((np.repeat(center, len(i)),
                                    adj[idx + i].ravel(), adj[idx + j].ravel())))
    w = np.concatenate(out) if out else np.empty((0, 3), np.int64)
    return w[moving[w].any(axis=1)]


def _angles(x, idx):
    a, i, j = idx.T
    u, v = x[i] - x[a], x[j] - x[a]
    du, dv = np.sqrt(_dot(u, u) + 1e-16), np.sqrt(_dot(v, v) + 1e-16)
    pu, pv = _unit(u, du), _unit(v, dv)
    c = _dot(pu, pv)
    return c, (pv - c[:, None]*pu)/du[:, None], (pu - c[:, None]*pv)/dv[:, None]


def _triple(x, idx):
    a, i, j, k = idx.T
    u, v, w = x[i] - x[a], x[j] - x[a], x[k] - x[a]
    di, dj, dk = np.cross(v, w), np.cross(w, u), np.cross(u, v)
    return _dot(u, di), di, dj, dk


def _plane(x, idx, derivative=False):
    """Signed height over the moving abc plane, with gradients for all four points."""
    a, b, c, d = idx.T
    u, v, w = x[b]-x[a], x[c]-x[a], x[d]-x[a]
    cross = np.cross(u, v)
    m = np.linalg.norm(cross, axis=1)
    valid = m > PLANE_EPS
    h = np.divide((cross*w).sum(axis=1), m, out=np.zeros_like(m), where=valid)
    if not derivative:
        return h, valid
    inv = np.divide(1., m, out=np.zeros_like(m), where=valid)[:, None]
    normal = cross*inv
    t = (w - h[:, None]*normal)*inv
    gb, gc = np.cross(v, t), np.cross(t, u)
    return h, valid, (-gb-gc-normal, gb, gc, normal)


def _emit(raw, x0, current, active, limits):
    """Round only movable rows. Correct rounding overshoots inward by one ULP per component."""
    y = raw.copy()
    y[active] = current[active].astype(np.float32)
    ids = active[_length(y[active] - x0[active]) > limits[active]]
    if ids.size:
        y[ids] = np.nextafter(y[ids], raw[ids])
        bad = ids[_length(y[ids] - x0[ids]) > limits[ids]]
        y[bad] = raw[bad]
    return y


def _add_at(g, ids, v):
    for k in range(3):
        g[:, k] += np.bincount(ids, weights=v[:, k], minlength=len(g))


def _pair_grad(g, edges, vector, length, coeff):
    direction = _unit(vector, length)
    zero = length < 1.e-14
    if zero.any():
        # Nonunique subgradient at overlap. A deterministic non-axial separating direction.
        direction[zero] = np.array([2., 3., 6.]) / 7.
    force = direction * coeff[:, None]
    _add_at(g, edges[:, 0], force)
    _add_at(g, edges[:, 1], -force)


class _Problem:
    """Fixed geometry from the predicted input, with no knowledge of arm labels."""
    def __init__(self, x, caps, bonds, links, contacts, quads, meta):
        self.x0, self.caps = x, caps
        mask = caps > 0.
        self.ids = np.flatnonzero(mask)
        self.radius = caps[self.ids]
        self.contacts = contacts
        a, b = contacts.T
        self.orig_contact = _length(x[a]-x[b])
        use = mask[bonds].any(axis=1)
        self.bonds, self.links = bonds[use], links[use]
        i, j = self.bonds.T
        self.d0 = _length(x[i] - x[j])
        is_rna = np.asarray(meta['rna'])
        prot = np.asarray(meta['protein'])
        elements = np.asarray(meta.get('element'))
        _need(elements.dtype.kind == 'U' and elements.shape == (len(x),), 'element')
        rr = is_rna[i] & is_rna[j]
        pp = prot[i] & prot[j]
        ss = pp & (elements[i] == 'S') & (elements[j] == 'S')
        _need(not pp[self.links].any(), 'protein is not a polymer RNA link')
        mixed_link=self.links & ~rr
        lo = np.where(rr, 1., np.where(ss, 1.90, np.where(pp, 1.10, self.d0-.045)))
        hi = np.where(rr, 2., np.where(ss, 2.20, np.where(pp, 2., self.d0+.045)))
        lo[self.links], hi[self.links] = 1.52, 1.70
        self.lo, self.hi, self.tight = lo, hi, ~rr
        self.was_bad = (self.d0 < lo) | (self.d0 > hi)
        self.target = np.clip(self.d0, lo+.012, hi-.012)
        self.target[~rr] = np.clip(self.target[~rr], self.d0[~rr]-.038, self.d0[~rr]+.038)
        self.soft_lo, self.soft_hi = lo + .010, hi - .010
        self.soft_lo[~rr] = np.minimum(self.soft_lo[~rr], self.d0[~rr]+.042)
        self.soft_hi[~rr] = np.maximum(self.soft_hi[~rr], self.d0[~rr]-.042)
        # Cross-entity O3-P contacts must also stay within the original bond budget.
        # Infeasible soft targets approach the nearest legal displacement boundary.
        if mixed_link.any():
            b=self.d0[mixed_link]
            self.soft_lo[mixed_link]=np.clip(1.530,b-.041,b+.041)
            self.soft_hi[mixed_link]=np.clip(1.690,b-.041,b+.041)
        self.wedges = _wedges(len(x), bonds, mask)
        self.c0 = _angles(x, self.wedges)[0]
        planes = _indices(meta.get('planes'), 4, len(x), 'planes')
        pquad = _indices(meta.get('protein_quads'), 4, len(x), 'protein_quads')
        _need(prot[planes].all() and prot[pquad].all(), 'nonprotein plane or stereocenter')
        self.planes = planes[mask[planes].any(axis=1)]
        self.h0, self.plane_ok = _plane(x, self.planes)
        rna_q = quads[mask[quads].any(axis=1)]
        prot_q = pquad[mask[pquad].any(axis=1)]
        self.quads = np.concatenate((rna_q, prot_q))
        self.pq = np.arange(len(self.quads)) >= len(rna_q)
        vol, di, dj, dk = _triple(x, self.quads)
        self.sign = np.sign(vol)
        self.v0 = vol
        dc = -di - dj - dk
        self.scale = np.sqrt(_dot(di, di) + _dot(dj, dj) + _dot(dk, dk) + _dot(dc, dc) + .01)
        self.volume_guard = np.where(self.sign != 0., .38, 0.)
        self.orig_low = (abs(vol) < .35) & (self.sign != 0.)
        self.weight = np.where(self.radius <= .35, 1.5, .55)

    def quality(self, x):
        """Discrete checks on precisely the rounded coordinates returned to the caller."""
        i, j = self.bonds.T
        d = _length(x[i] - x[j])
        drift = abs(d - self.d0)
        exceeded = int(((drift > .045) & self.tight).sum())
        bad = (d < self.lo) | (d > self.hi)
        new_bad = int((bad & ~self.was_bad).sum())
        link_bad = self.links & bad
        vol = _triple(x, self.quads)[0]
        flipped = (vol*self.sign <= 0.) & (self.sign != 0.)
        flips = int(flipped.sum())
        hp, valid = _plane(x, self.planes)
        plane_delta = abs(hp-self.h0)
        plane_new = int((self.plane_ok & (~valid | (plane_delta > PLANE_MAX))).sum())
        low = (abs(vol) < .35) & (self.sign != 0.)
        new_low = int((low & ~self.orig_low).sum())
        # The caller also audits deteriorations within the coarse link categories.
        wide_new = int((self.links & ((d < 1.30) | (d > 2.00)) &
                       (self.d0 >= 1.30) & (self.d0 <= 2.00)).sum())
        long_new = sum(int((self.links & (d > cut) & (self.d0 <= cut)).sum()) for cut in (2.5, 3.))
        a, b = self.contacts.T
        dist = _length(x[a] - x[b])
        new_clash = int(((dist < 2.) & (self.orig_contact >= 2.)).sum())
        new_severe = int(((dist < 1.5) & (self.orig_contact >= 1.5)).sum())
        deficit = np.maximum(2. - dist, 0.)
        bond_def = d-np.clip(d, self.lo, self.hi)
        vol_def = np.minimum(vol*self.sign-.35, 0.)*(self.sign != 0.)/self.scale
        n_bad = int(np.count_nonzero(deficit))
        n_link = int(link_bad.sum())
        residual = float(deficit @ deficit + bond_def @ bond_def + vol_def @ vol_def)
        hard = n_bad + int(bad.sum()) + int(low.sum())
        return (flips+new_low, exceeded+plane_new, new_bad+new_clash+new_severe+wide_new+long_new,
                hard, n_link, residual), dict(
            new_plane_bad=plane_new, peak_plane_drift=float(plane_delta.max(initial=0.)),
            protein_flips=int(flipped[self.pq].sum()), protein_low=int(low[self.pq].sum()),
            new_link_wide=wide_new, new_link_long=long_new,
            movable_clashes=n_bad, movable_link_bad=n_link, new_bonds_bad=new_bad,
            new_link_bad=int((link_bad & ~self.was_bad).sum()), new_clashes=new_clash,
            new_severe=new_severe, movable_bad_bonds=int(bad.sum()), movable_low_quads=int(low.sum()),
            changed_quads=flips, over_bond_drift=exceeded, new_low_quads=new_low,
            peak_tight_drift=float(drift[self.tight].max(initial=0.)),
            peak_bond_drift=float(drift[~self.links].max(initial=0.)), deficit_sq=residual)

    def objective(self, flat, stage):
        k, gap, allowance = stage
        u = flat.reshape(-1, 3)
        n = _length(u)
        scale = self.radius / np.maximum(self.radius, n)
        dx = u * scale[:, None]
        x = self.x0.copy()
        x[self.ids] += dx
        # Quadratic displacement cost also breaks translation/rotation degeneracy.
        cost = float(self.weight @ _dot(dx, dx))
        g = np.zeros_like(x)
        g[self.ids] = self.weight[:, None]*dx

        a, b = self.contacts.T
        v = x[a] - x[b]
        d2 = _dot(v, v)
        active = d2 < (2. + gap)**2
        if active.any():
            d = np.sqrt(d2[active])
            r = d - (2. + gap)
            cost += k * float(r @ r)
            _pair_grad(g, self.contacts[active], v[active], d, k*r)

        i, j = self.bonds.T
        v = x[i] - x[j]
        d = _length(v)
        r = d - self.target
        slack = np.where(self.tight, .040, allowance)
        lo = np.maximum(self.soft_lo, self.d0-slack)
        hi = np.minimum(self.soft_hi, self.d0+slack)
        direct = self.links | (self.was_bad & ~self.tight)
        lo, hi = np.minimum(lo, self.d0+slack), np.maximum(hi, self.d0-slack)
        lo[direct], hi[direct] = self.soft_lo[direct], self.soft_hi[direct]
        over = d - np.clip(d, lo, hi)
        cost += 28. * float(r @ r) + 2.*k * float(over @ over)
        _pair_grad(g, self.bonds, v, d, 28.*r + 2.*k*over)

        if len(self.wedges):
            c, di, dj = _angles(x, self.wedges)
            r = c - self.c0
            cost += 7. * float(r @ r)
            gi, gj = (7.*r[:, None])*di, (7.*r[:, None])*dj
            _add_at(g, self.wedges[:, 1], gi)
            _add_at(g, self.wedges[:, 2], gj)
            _add_at(g, self.wedges[:, 0], -gi-gj)

        if len(self.planes):
            height, valid, grad_h = _plane(x, self.planes, derivative=True)
            dh = np.where(self.plane_ok & valid, height-self.h0, 0.)
            over = dh - np.clip(dh, -PLANE_GUARD, PLANE_GUARD)
            # Soft spring around the *original signed height*, plus a stiff inner margin.
            cost += PLANE_WEIGHT*float(dh @ dh) + 2.*k*float(over @ over)
            mag = (PLANE_WEIGHT*dh + 2.*k*over)[:, None]
            for j, direction in enumerate(grad_h):
                _add_at(g, self.planes[:, j], mag * direction)

        if len(self.quads):
            v, di, dj, dk = _triple(x, self.quads)
            r = (v - self.v0)/self.scale
            low = np.minimum(self.sign*v - self.volume_guard, 0.)/self.scale
            cost += 2.*float(r @ r) + 4.*k*float(low @ low)
            mag = ((2.*r + 4.*k*self.sign*low)/self.scale)[:, None]
            for j, direction in enumerate((-di-dj-dk, di, dj, dk)):
                _add_at(g, self.quads[:, j], mag * direction)

        # Pull back through projection. The exterior penalty lets a saturated row re-enter.
        grad = g[self.ids]
        exterior = n > self.radius
        if exterior.any():
            e = _unit(u[exterior], n[exterior])
            normal = _dot(grad[exterior], e)[:, None] * e
            grad[exterior] = scale[exterior, None]*(grad[exterior] - normal)
            excess = u - dx
            cost += 5. * float(_dot(excess, excess).sum())
            grad += 5.*excess
        return .5*cost, grad.ravel(), x


class _StopAtBudget(Exception):
    pass


def relax(x0, bonds, exclusion, pairs_meta, caps, *, budget=120):
    """Return (float32 proposal, JSON diagnostics). Strictly at most budget value/gradient calls.

    Planes and protein_quads must be supplied as int [M,4] arrays.
    Only nonzero input signed volumes are guarded. Original chirality is a relative
    invariant, not a determination of absolute configuration. Zero cap rows are
    never written. This is a proposal, not an independent certificate of feasibility.
    """
    caps, heavy, b, links, ex, quads = _validate(x0, bonds, exclusion, pairs_meta, caps, budget)
    x = x0.astype(np.float64)
    contacts, clashes, frozen_clashes = _contacts(x, heavy, caps, ex)
    a, j = b[links].T
    lengths = _length(x[a] - x[j])
    failed = (lengths < 1.52) | (lengths > 1.70)
    link_bad = int(failed.sum())
    frozen_links = int((failed & (caps[a] == 0.) & (caps[j] == 0.)).sum())
    meta = dict(tag=TAG, budget=int(budget), nfe=0, iterations=0, stages=[],
                movable=int(np.count_nonzero(caps)), contact_candidates=int(len(contacts)),
                clashes_before=clashes, clashes_after=clashes,
                links_bad_before=link_bad, links_bad_after=link_bad,
                fixed_clashes=frozen_clashes, fixed_bad_links=frozen_links,
                max_move=0., max_cap_excess=0., changed_quads=0, peak_bond_drift=0.,
                over_bond_drift=0, new_link_bad=0, changed=False)
    problem = _Problem(x, caps, b, links, contacts, quads, pairs_meta)
    meta.update(solver='hpolish_cert.rnp_v3', plane_weight=PLANE_WEIGHT, plane_guard=PLANE_GUARD,
                movable_planes=len(problem.planes), movable_protein_quads=int(problem.pq.sum()),
                input_degenerate_planes=int((~problem.plane_ok).sum()),
                new_plane_bad=0, peak_plane_drift=0., protein_flips=0, protein_low=0,
                new_link_wide=0, new_link_long=0,
                movable_bad_bonds_before=int(problem.was_bad.sum()),
                movable_low_quads_before=int(problem.orig_low.sum()))
    if clashes == frozen_clashes and not problem.was_bad.any() and not problem.orig_low.any():
        meta['status'] = 'no_movable_violations' if not (clashes or link_bad) else 'only_fixed_violations'
        meta.update(new_bonds_bad=0, new_clashes=0, new_severe=0, new_low_quads=0,
                    peak_tight_drift=0., movable_clashes=0, movable_link_bad=0,
                    movable_bad_bonds=0, movable_low_quads=0, deficit_sq=0.)
        return x0.copy(), meta

    active = problem.ids
    best = x0.copy()
    initial, diagnostics = problem.quality(x)
    best_key = (*initial, 0.)
    initial_cost = best_key
    start = np.zeros(len(active)*3, dtype=np.float64)
    # Successively narrow the clash margin, while increasing the weight of hard violations.
    stops = (max(1, int(budget*.36)), max(1, int(budget*.72)), int(budget))
    for params, stop in zip(((85., .055, .045), (900., .018, .065), (18000., .004, .078)), stops):
        if meta['nfe'] >= stop:
            continue
        n0 = meta['nfe']
        opt_x, opt_value = start, float('inf')

        def evaluate(u):
            nonlocal opt_x, opt_value, best_key, best, diagnostics
            if meta['nfe'] >= stop:
                raise _StopAtBudget()
            meta['nfe'] += 1
            value, du, y = problem.objective(u, params)
            _need(np.isfinite(value) and np.isfinite(du).all(), 'non-finite energy or derivative')
            if value < opt_value:
                opt_value, opt_x = value, u.copy()
                proposal = _emit(x0, x, y, active, caps)
                block_guard=pairs_meta.get('block_guard')
                preguard=proposal
                if block_guard is not None:
                    proposal,actions=block_guard.adjust(preguard)
                yp = proposal.astype(np.float64)
                quality, report = problem.quality(yp)
                if quality <= best_key[:-1]:
                    movement = yp[active] - x[active]
                    ca = _angles(yp, problem.wedges)[0] - problem.c0
                    i, j = problem.bonds.T
                    residual = _length(yp[i] - yp[j]) - problem.target
                    distortion = float(problem.weight @ _dot(movement, movement)
                                       + 28.*(residual @ residual) + 7.*(ca @ ca))
                    if len(problem.planes):
                        hp, valid = _plane(yp, problem.planes)
                        drift = (hp-problem.h0)[valid & problem.plane_ok]
                        distortion += PLANE_WEIGHT*float(drift @ drift)
                    key = (*quality, distortion)
                    if key < best_key:
                        best_key, best, diagnostics = key, proposal, report
                        if block_guard is not None:
                            block_guard.best_input=preguard
                            block_guard.best_actions=actions
            return value, du

        def progress(_):
            meta['iterations'] += 1

        try:
            _, _, record = fmin_l_bfgs_b(evaluate, start, m=7, factr=1.e6,
                                         pgtol=1.e-7, maxiter=stop-n0, maxfun=stop-n0,
                                         callback=progress, maxls=18)
            reason = str(record['task'])
        except _StopAtBudget:
            reason = 'stage_eval_budget'
        start = opt_x
        meta['stages'].append(dict(nfe=meta['nfe']-n0, stop=reason, best_value=opt_value,
                                   clash_weight=params[0], clash_gap=params[1]))
        # A hard-feasible result at this stage needs no stiffer continuation.
        if best_key[3] == 0 and best_key[0:3] == (0, 0, 0):
            break

    delta = _length(best.astype(np.float64) - x)
    locked = caps == 0.
    _need(best.dtype == np.float32 and np.isfinite(best).all() and np.all(delta <= caps) and
          x0[locked].tobytes() == best[locked].tobytes(), 'invalid emitted displacement or changed fixed point')
    _need(best_key <= initial_cost and best_key[:3] == (0, 0, 0)
          and meta['nfe'] <= budget, 'quality guard')
    remaining = frozen_clashes + diagnostics['movable_clashes']
    remaining_links = frozen_links + diagnostics['movable_link_bad']
    changed = not np.array_equal(best, x0)
    meta.update(diagnostics)
    meta.update(changed=changed, clashes_after=remaining, links_bad_after=remaining_links,
                max_move=float(delta.max()), max_cap_excess=float((delta - caps).max(initial=0.)),
                status=('candidate_clean' if not (remaining or remaining_links or best_key[3]
                                                        or meta['input_degenerate_planes'])
                        else ('partial' if changed else 'unchanged')))
    return best, meta
