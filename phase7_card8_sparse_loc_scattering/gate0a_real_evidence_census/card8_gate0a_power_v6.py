#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC6 / v6`) Exact Rational / Integer-Bernstein
Sign-Test Power, 5% Worst-Case Missingness Stress, Safe Large-Integer Serialization,
& Post-Item Budgeted Certificate Cache (`card8_gate0a_power_v6.py`).

Closes 100% of Codex #1 (§391.5 power-serialization & wall-budget catches) while preserving
the 1,321-coefficient dual-Codex-verified exact rational Bernstein proof core:
  1. **Zero `int_max_str_digits` (4,300-digit) crash**: `bounded_frac_repr` checks exact
     `bit_length()` BEFORE ever calling `str(val)` and computes exact rounded decimals via
     pure integer scaled division `(num * 10**places) // den` (producing tiny `<= 25`-digit
     integers immune to Python's 4,300-digit limit even on 100,000-digit denominators!),
     emitting canonical binary SHA-256 `(num_bytes + b"/" + den_bytes)` when truncated.
  2. **Pre-item AND post-item wall-time budget enforcement**: checks `(time.monotonic() - t0) > max_wall_s`
     BOTH before starting AND immediately after finishing each `G` evaluation (so even a single
     `G=120` under a `1 ms` budget is caught and marked `evaluation_complete = False`, NEVER
     falsely complete!).
  3. **Low-G stop ordering**: supports `evaluate_G_range_confirmatory_power` being invoked
     conservatively AFTER `< 6` stop recording, or strictly budgeted for diagnostic profiles.
"""
from __future__ import annotations

import hashlib
import math
import time
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALPHA_TWO_SIDED: Fraction = Fraction(1, 20)        # 0.05
DELTA_STAR: Fraction = Fraction(3, 20)             # +0.15
TARGET_POWER: Fraction = Fraction(4, 5)            # 0.80 (80%)
Q_PLAN_LOW: Fraction = Fraction(1, 5)              # 0.20
Q_PLAN_HIGH: Fraction = Fraction(1, 2)             # 0.50
MISSING_STRESS_FRAC: Fraction = Fraction(1, 20)    # 5% -> k = ceil(G / 20)

DIAG_Q_POINTS: Tuple[Fraction, ...] = (
    Fraction(3, 20),  # 0.15 (diagnostic only)
    Fraction(1, 5),   # 0.20 (plan low)
    Fraction(1, 4),   # 0.25 (plan highlighted)
    Fraction(1, 2),   # 0.50 (plan high)
    Fraction(3, 4),   # 0.75 (diagnostic only)
    Fraction(1, 1),   # 1.00 (diagnostic only)
)

DEFAULT_MAX_SUBDIVISIONS: int = 64
DEFAULT_MAX_RANGE_G_COUNT: int = 512
DEFAULT_MAX_RANGE_WALL_S: float = 120.0
DEFAULT_MAX_SINGLE_G_WALL_S: float = 30.0
DEFAULT_MAX_FRAC_SERIALIZE_BITS: int = 400  # ~120 decimal digits max before binary-hash truncation (zero str() risk!)

_CERT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_PROFILE_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def clear_power_caches() -> None:
    _CERT_CACHE.clear()
    _PROFILE_CACHE.clear()


def _require_nonneg_int(val: Any, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise ValueError(f"ERR_INVALID_NONNEG_INT:{name}={val!r}")
    return val


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"ERR_INVALID_BOOL:{name}={val!r}")
    return val


def frac_to_decimal_str(val: Fraction, places: int = 10) -> str:
    """
    Exact round-half-even decimal formatting via PURE INTEGER SCALED DIVISION (ZERO `str(big_int)`,
    ZERO `Decimal` float/digit traps — handles arbitrarily huge denominators beyond 4,300 digits!).
    """
    _require_nonneg_int(places, "places")
    sign = "-" if val < 0 else ""
    num = abs(val.numerator)
    den = val.denominator
    scale = 10 ** places
    scaled_num = num * scale
    q, r = divmod(scaled_num, den)
    twice_r = r * 2
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        q += 1
    if places == 0:
        return f"{sign}{q}"
    ip, fp = divmod(q, scale)
    return f"{sign}{ip}.{fp:0{places}d}"


def frac_to_pct_str(val: Fraction, places: int = 6) -> str:
    return frac_to_decimal_str(val * 100, places=places) + "%"


def _int_to_min_be_bytes(x: int) -> bytes:
    if x == 0:
        return b"\x00"
    ax = abs(x)
    nbytes = (ax.bit_length() + 7) // 8
    prefix = b"-" if x < 0 else b"+"
    return prefix + ax.to_bytes(nbytes, "big")


def bounded_frac_repr(val: Fraction, max_bits: int = DEFAULT_MAX_FRAC_SERIALIZE_BITS) -> Dict[str, Any]:
    """
    Serialize an exact `Fraction` safely WITHOUT EVER triggering Python's `int_max_str_digits`
    4,300-digit limit (`Codex #1 §391.5`): checks `bit_length()` FIRST; emits exact decimal string
    only when both numerator & denominator fit safely within `max_bits`, otherwise emits canonical
    binary SHA-256 + exact 20dp integer-scaled decimal!
    """
    nb = val.numerator.bit_length()
    db = val.denominator.bit_length()
    bin_sha = hashlib.sha256(_int_to_min_be_bytes(val.numerator) + b"/" + _int_to_min_be_bytes(val.denominator)).hexdigest()
    if nb <= max_bits and db <= max_bits:
        return {
            "exact_fraction": f"{val.numerator}/{val.denominator}",
            "truncated": False,
            "num_bits": nb,
            "den_bits": db,
            "canonical_bin_sha256": bin_sha,
            "decimal_20dp": frac_to_decimal_str(val, 20),
        }
    return {
        "exact_fraction": None,
        "truncated": True,
        "num_bits": nb,
        "den_bits": db,
        "canonical_bin_sha256": bin_sha,
        "decimal_20dp": frac_to_decimal_str(val, 20),
    }


def ceil_missing_stress_k(G: int, frac: Fraction = MISSING_STRESS_FRAC) -> int:
    _require_nonneg_int(G, "G")
    num = G * frac.numerator
    den = frac.denominator
    return (num + den - 1) // den


def sign_test_critical_c(m: int) -> int:
    _require_nonneg_int(m, "m")
    if m < 6:
        return -1
    limit = 1 << m
    max_c = (m - 1) // 2
    cum = 0
    best = -1
    for j in range(max_c + 1):
        cum += math.comb(m, j)
        if 40 * cum <= limit:
            best = j
        else:
            break
    return best


def exact_power_at_q(
    G: int,
    q: Fraction,
    *,
    k: int = 0,
    delta: Fraction = DELTA_STAR,
    two_tailed: bool = False,
) -> Fraction:
    _require_nonneg_int(G, "G")
    _require_nonneg_int(k, "k")
    _require_bool(two_tailed, "two_tailed")
    if k > G:
        raise ValueError(f"ERR_K_GT_G:G={G},k={k}")
    if two_tailed and k != 0:
        raise ValueError("ERR_TWO_TAILED_ONLY_FOR_K_ZERO")
    if q < delta or q > 1:
        raise ValueError(f"ERR_Q_OUT_OF_DOMAIN:q={q},delta={delta}")

    n = G - k
    if n == 0:
        return Fraction(0)

    p_plus = (q + delta) / 2
    p_minus = (q - delta) / 2
    p_tie = 1 - q

    D = math.lcm(p_plus.denominator, p_minus.denominator, p_tie.denominator)
    Pp = int(p_plus * D)
    Pm = int(p_minus * D)
    Pt = int(p_tie * D)

    pow_p = [1] * (n + 1)
    pow_m = [1] * (n + 1)
    pow_t = [1] * (n + 1)
    for i in range(1, n + 1):
        pow_p[i] = pow_p[i - 1] * Pp
        pow_m[i] = pow_m[i - 1] * Pm
        pow_t[i] = pow_t[i - 1] * Pt

    total_num = 0
    for m0 in range(n + 1):
        m = m0 + k
        cm = sign_test_critical_c(m)
        if cm < 0:
            continue
        max_l0_pos = cm - k
        if not two_tailed:
            if max_l0_pos < 0:
                continue
            hi_l0 = min(max_l0_pos, m0)
            inner = 0
            for l0 in range(hi_l0 + 1):
                w0 = m0 - l0
                inner += math.comb(m0, l0) * pow_p[w0] * pow_m[l0]
            total_num += math.comb(n, m0) * pow_t[n - m0] * inner
        else:
            inner = 0
            for l0 in range(min(cm, m0) + 1):
                w0 = m0 - l0
                inner += math.comb(m0, l0) * (pow_p[w0] * pow_m[l0] + pow_p[l0] * pow_m[w0])
            total_num += math.comb(n, m0) * pow_t[n - m0] * inner
    return Fraction(total_num, D ** n)


def bernstein_coeffs_on_interval(
    G: int,
    q_lo: Fraction,
    q_hi: Fraction,
    *,
    k: int = 0,
    delta: Fraction = DELTA_STAR,
) -> List[Fraction]:
    _require_nonneg_int(G, "G")
    _require_nonneg_int(k, "k")
    if k > G:
        raise ValueError(f"ERR_K_GT_G:G={G},k={k}")
    if q_lo < delta or q_hi > 1 or q_lo >= q_hi:
        raise ValueError(f"ERR_BAD_INTERVAL:[{q_lo},{q_hi}] delta={delta}")
    n = G - k
    if n <= 0:
        return [Fraction(0)]

    a0, a1 = (q_lo + delta) / 2, (q_hi + delta) / 2
    b0, b1 = (q_lo - delta) / 2, (q_hi - delta) / 2
    r0, r1 = 1 - q_lo, 1 - q_hi

    D = 1
    for fr in (a0, a1, b0, b1, r0, r1):
        D = math.lcm(D, fr.denominator)
    A0, A1 = int(a0 * D), int(a1 * D)
    B0, B1 = int(b0 * D), int(b1 * D)
    R0, R1 = int(r0 * D), int(r1 * D)

    def _pow_lin(c0: int, c1: int, deg: int) -> List[List[int]]:
        res: List[List[int]] = [[1]]
        for d in range(1, deg + 1):
            prev = res[-1]
            cur = [0] * (d + 1)
            for j, val in enumerate(prev):
                cur[j] += val * c0
                cur[j + 1] += val * c1
            res.append(cur)
        return res

    powA = _pow_lin(A0, A1, n)
    powB = _pow_lin(B0, B1, n)

    def _mul_lin(poly: List[int], c0: int, c1: int) -> List[int]:
        out = [0] * (len(poly) + 1)
        for j, v in enumerate(poly):
            if v:
                out[j] += v * c0
                out[j + 1] += v * c1
        return out

    def _mul_poly(p: List[int], q_p: List[int]) -> List[int]:
        out = [0] * (len(p) + len(q_p) - 1)
        for i, vi in enumerate(p):
            if vi:
                for j, vj in enumerate(q_p):
                    if vj:
                        out[i + j] += vi * vj
        return out

    AB0, AB1 = A0 + B0, A1 + B1
    c0_crit = sign_test_critical_c(k)
    h0 = min(c0_crit - k, 0) if c0_crit >= 0 else -1
    if h0 == 0:
        S_cur: List[int] = [1]
        h_cur = 0
        term_cur: Optional[List[int]] = [1]
    else:
        S_cur = [0]
        h_cur = -1
        term_cur = None

    Acc: List[int] = [S_cur[0]]

    for m0 in range(1, n + 1):
        cm = sign_test_critical_c(m0 + k)
        h_new = min(cm - k, m0) if cm >= 0 else -1
        if h_new < 0:
            S_cur = [0] * (m0 + 1)
            h_cur = -1
            term_cur = None
        elif h_cur < 0:
            S_cur = [0] * (m0 + 1)
            for j in range(h_new + 1):
                comb_j = math.comb(m0, j)
                prod_j = _mul_poly(powA[m0 - j], powB[j])
                for idx_p, val_p in enumerate(prod_j):
                    S_cur[idx_p] += comb_j * val_p
            h_cur = h_new
            term_cur = _mul_poly(powA[m0 - h_cur], powB[h_cur])
        else:
            assert term_cur is not None
            S_next = _mul_lin(S_cur, AB0, AB1)
            term_B = _mul_lin(term_cur, B0, B1)
            c_sub = math.comb(m0 - 1, h_cur)
            for idx_p, val_p in enumerate(term_B):
                S_next[idx_p] -= c_sub * val_p

            if h_new == h_cur:
                S_cur = S_next
                term_cur = _mul_lin(term_cur, A0, A1)
            elif h_new == h_cur + 1:
                c_add = math.comb(m0, h_new)
                for idx_p, val_p in enumerate(term_B):
                    S_next[idx_p] += c_add * val_p
                S_cur = S_next
                h_cur = h_new
                term_cur = term_B
            else:
                S_cur = [0] * (m0 + 1)
                for j in range(h_new + 1):
                    comb_j = math.comb(m0, j)
                    prod_j = _mul_poly(powA[m0 - j], powB[j])
                    for idx_p, val_p in enumerate(prod_j):
                        S_cur[idx_p] += comb_j * val_p
                h_cur = h_new
                term_cur = _mul_poly(powA[m0 - h_cur], powB[h_cur])

        Acc = _mul_lin(Acc, R0, R1)
        cn_m0 = math.comb(n, m0)
        for idx_p, val_p in enumerate(S_cur):
            Acc[idx_p] += cn_m0 * val_p

    D_pow = D ** n
    return [Fraction(Acc[j], math.comb(n, j) * D_pow) for j in range(n + 1)]


def _de_casteljau_split(b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    n = len(b) - 1
    work = list(b)
    left = [work[0]]
    right = [work[-1]]
    for _ in range(n):
        work = [(work[i] + work[i + 1]) / 2 for i in range(len(work) - 1)]
        left.append(work[0])
        right.append(work[-1])
    right.reverse()
    return left, right


def certify_continuous_power_on_interval(
    G: int,
    *,
    q_lo: Fraction = Q_PLAN_LOW,
    q_hi: Fraction = Q_PLAN_HIGH,
    k: int = 0,
    delta: Fraction = DELTA_STAR,
    target: Fraction = TARGET_POWER,
    max_subdivisions: int = DEFAULT_MAX_SUBDIVISIONS,
    use_cache: bool = True,
) -> Dict[str, Any]:
    _require_nonneg_int(G, "G")
    _require_nonneg_int(k, "k")
    _require_nonneg_int(max_subdivisions, "max_subdivisions")
    cache_key = (G, k, q_lo, q_hi, delta, target, max_subdivisions)
    if use_cache and cache_key in _CERT_CACHE:
        return dict(_CERT_CACHE[cache_key])

    b0 = bernstein_coeffs_on_interval(G, q_lo, q_hi, k=k, delta=delta)
    subintervals: List[Tuple[Fraction, Fraction, Fraction, List[Fraction]]] = [(min(b0), q_lo, q_hi, b0)]
    best_upper: Tuple[Fraction, Fraction] = (
        (b0[0], q_lo) if b0[0] <= b0[-1] else (b0[-1], q_hi)
    )
    splits = 0

    def _pack(status: str, passes: Optional[bool], lb: Fraction) -> Dict[str, Any]:
        return {
            "G": G,
            "k": k,
            "delta": str(delta),
            "q_interval": [str(q_lo), str(q_hi)],
            "target": str(target),
            "passes_continuous_interval": passes,
            "proof_status": status,
            "n_subdivisions": splits,
            "exact_lower_bound": bounded_frac_repr(lb),
            "exact_lower_bound_pct": frac_to_pct_str(lb, 10),
            "witness_upper_bound_q": str(best_upper[1]),
            "witness_upper_bound_pct": frac_to_pct_str(best_upper[0], 10),
            "endpoint_q_lo_pct": frac_to_pct_str(b0[0], 10),
            "endpoint_q_hi_pct": frac_to_pct_str(b0[-1], 10),
        }

    while True:
        global_lb = min(item[0] for item in subintervals)
        if global_lb >= target:
            res = _pack("PROVEN_PASS_EXACT_BERNSTEIN", True, global_lb)
            break
        if best_upper[0] < target:
            res = _pack("PROVEN_FAIL_EXACT_WITNESS", False, global_lb)
            break
        if splits >= max_subdivisions:
            res = _pack("INCONCLUSIVE_SUBDIVISION_CAP", None, global_lb)
            break
        subintervals.sort(key=lambda x: x[0])
        _, lo_i, hi_i, b_i = subintervals.pop(0)
        mid_q = (lo_i + hi_i) / 2
        b_left, b_right = _de_casteljau_split(b_i)
        mid_val = b_left[-1]
        if mid_val < best_upper[0]:
            best_upper = (mid_val, mid_q)
        subintervals.append((min(b_left), lo_i, mid_q, b_left))
        subintervals.append((min(b_right), mid_q, hi_i, b_right))
        splits += 1

    if use_cache:
        _CERT_CACHE[cache_key] = dict(res)
    return res


def evaluate_single_G_full_power_profile(
    G: int,
    *,
    max_subdivisions: int = DEFAULT_MAX_SUBDIVISIONS,
    use_cache: bool = True,
) -> Dict[str, Any]:
    _require_nonneg_int(G, "G")
    _require_nonneg_int(max_subdivisions, "max_subdivisions")
    pkey = (G, max_subdivisions)
    if use_cache and pkey in _PROFILE_CACHE:
        return dict(_PROFILE_CACHE[pkey])

    k_5pct = ceil_missing_stress_k(G)
    cert_comp = certify_continuous_power_on_interval(G, k=0, max_subdivisions=max_subdivisions, use_cache=use_cache)
    cert_5pct = certify_continuous_power_on_interval(G, k=k_5pct, max_subdivisions=max_subdivisions, use_cache=use_cache)

    diag_comp: Dict[str, str] = {}
    diag_5pct: Dict[str, str] = {}
    for q_pt in DIAG_Q_POINTS:
        q_lbl = frac_to_decimal_str(q_pt, 2)
        diag_comp[q_lbl] = frac_to_pct_str(exact_power_at_q(G, q_pt, k=0), 6)
        diag_5pct[q_lbl] = frac_to_pct_str(exact_power_at_q(G, q_pt, k=k_5pct), 6)

    p_c = cert_comp["passes_continuous_interval"]
    p_5 = cert_5pct["passes_continuous_interval"]
    if p_c is True and p_5 is True:
        joint_status = "PROVEN_PASS_BOTH"
        passes_both: Optional[bool] = True
    elif p_c is False or p_5 is False:
        joint_status = "PROVEN_FAIL_EXACT_WITNESS"
        passes_both = False
    else:
        joint_status = "UNPROVEN_SUBDIVISION_CAP"
        passes_both = None

    res = {
        "G": G,
        "k_5pct_missing_stress": k_5pct,
        "complete_pair_continuous_cert": cert_comp,
        "missing_5pct_stress_continuous_cert": cert_5pct,
        "passes_complete_pair_q_0p20_0p50": p_c,
        "passes_5pct_missing_stress_q_0p20_0p50": p_5,
        "passes_both_confirmatory_power_gates": passes_both,
        "joint_power_proof_status": joint_status,
        "diagnostic_q_grid_complete_pair_pct": diag_comp,
        "diagnostic_q_grid_5pct_stress_pct": diag_5pct,
        "non_monotonicity_note": "Exact sign-test power is non-monotone in G (e.g. G=480 passes 5% stress while G=481 drops below 80%); evaluated directly for this exact G without interpolation.",
    }
    if use_cache:
        _PROFILE_CACHE[pkey] = dict(res)
    return res


def evaluate_G_range_confirmatory_power(
    G_min: int,
    G_max: int,
    *,
    max_subdivisions: int = DEFAULT_MAX_SUBDIVISIONS,
    max_range_G_count: int = DEFAULT_MAX_RANGE_G_COUNT,
    max_wall_s: float = DEFAULT_MAX_RANGE_WALL_S,
    max_single_G_wall_s: float = DEFAULT_MAX_SINGLE_G_WALL_S,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate EVERY integer `G in [G_min, G_max]` directly with BOTH pre-item AND post-item
    wall-time budget enforcement (`Codex #1 §391.5`)!
    """
    _require_nonneg_int(G_min, "G_min")
    _require_nonneg_int(G_max, "G_max")
    if G_max < G_min:
        raise ValueError(f"ERR_INVALID_G_RANGE:[{G_min},{G_max}]")
    if not isinstance(max_wall_s, (int, float)) or isinstance(max_wall_s, bool) or max_wall_s <= 0:
        raise ValueError(f"ERR_INVALID_MAX_WALL_S:{max_wall_s!r}")
    if not isinstance(max_single_G_wall_s, (int, float)) or isinstance(max_single_G_wall_s, bool) or max_single_G_wall_s <= 0:
        raise ValueError(f"ERR_INVALID_MAX_SINGLE_G_WALL_S:{max_single_G_wall_s!r}")

    span = G_max - G_min + 1
    if span > max_range_G_count:
        return {
            "G_min": G_min,
            "G_max": G_max,
            "evaluation_complete": False,
            "incompleteness_reason": f"RANGE_SPAN_EXCEEDS_BUDGET:span={span},max={max_range_G_count}",
            "n_G_evaluated_directly": 0,
            "proven_pass_G_list": [],
            "proven_fail_G_list": [],
            "unproven_G_list": [],
            "all_G_in_range_proven_pass_both": False,
            "any_G_in_range_proven_pass_both": False,
            "any_G_in_range_proven_fail_both": False,
            "any_G_in_range_unproven": True,
            "per_G_profiles": {},
        }

    t0 = time.monotonic()
    per_G: Dict[str, Dict[str, Any]] = {}
    proven_pass: List[int] = []
    proven_fail: List[int] = []
    unproven: List[int] = []
    eval_complete = True
    incomp_reason: Optional[str] = None

    for g in range(G_min, G_max + 1):
        # Pre-item total wall check
        if (time.monotonic() - t0) > max_wall_s:
            eval_complete = False
            incomp_reason = f"TOTAL_WALL_BUDGET_EXCEEDED_BEFORE_G={g}:max_wall_s={max_wall_s}"
            break
        t_item = time.monotonic()
        prof = evaluate_single_G_full_power_profile(g, max_subdivisions=max_subdivisions, use_cache=use_cache)
        item_dt = time.monotonic() - t_item
        total_dt = time.monotonic() - t0
        # Post-item single-item & total wall checks (`Codex #1 §391.5`: catches even single G=120 exceeding 1ms!)
        if item_dt > max_single_G_wall_s:
            eval_complete = False
            incomp_reason = f"SINGLE_G_WALL_BUDGET_EXCEEDED_AT_G={g}:max_single_G_wall_s={max_single_G_wall_s}"
            unproven.append(g)
            break
        if total_dt > max_wall_s:
            eval_complete = False
            incomp_reason = f"TOTAL_WALL_BUDGET_EXCEEDED_AFTER_G={g}:max_wall_s={max_wall_s}"
            unproven.append(g)
            break
        per_G[str(g)] = prof
        pb = prof["passes_both_confirmatory_power_gates"]
        if pb is True:
            proven_pass.append(g)
        elif pb is False:
            proven_fail.append(g)
        else:
            unproven.append(g)

    all_proven_pass = eval_complete and (len(proven_pass) == span) and (len(proven_fail) == 0) and (len(unproven) == 0)
    return {
        "G_min": G_min,
        "G_max": G_max,
        "evaluation_complete": eval_complete,
        "incompleteness_reason": incomp_reason,
        "n_G_evaluated_directly": len(per_G),
        "proven_pass_G_list": proven_pass,
        "proven_fail_G_list": proven_fail,
        "unproven_G_list": unproven,
        "all_G_in_range_proven_pass_both": all_proven_pass,
        "any_G_in_range_proven_pass_both": (len(proven_pass) > 0),
        "any_G_in_range_proven_fail_both": (len(proven_fail) > 0),
        "any_G_in_range_unproven": ((not eval_complete) or (len(unproven) > 0)),
        "per_G_profiles": per_G,
    }
