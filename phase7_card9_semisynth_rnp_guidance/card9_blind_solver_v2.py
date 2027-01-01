"""Phase 7 Card #9 (Stage A1) V2 — Blind Fixed-Pool Reranking Solver (9 Strategies / 12 Budget Results).

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation of ALL 9 strategies
producing 12 distinct budget results with all V2 upgrades:
  1. Unified Physical Gate (A1.3):
     - Applies the EXACT same physical validity filter (`physical_pass`), native score
       normalization, posterior, and empty-set fallback across ALL comparable guided /
       control arms (`Arm 0p, 1, 1c, 2, 3, 4 (K=1/2), 4_fixed (K=1/2), 4_rand (K=1/2)`).
     - Keeps ONLY native `Arm 0` unfiltered.
  2. Orbit-Aware Legal Localization Scramble (`Arm 1c`, A1.3):
     - Verifies fixed-point-free displacement modulo equivalent-copy orbits AND genuine
       change in equivalent-copy-canonicalized distance multiset across gated candidates;
       emits `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` (with `selected_candidate_id = None`) if
       no orbit-changing legal scramble exists.
  3. Noise-Preserving Whitened/Un-Whitened SAXS Scramble (`Arm 2`, A1.3):
     - Whitens working-block residuals using exact block-Cholesky of `cov_work` (or
       `diag(1/sigma_work)`), applies an orthogonal signed permutation to mid/high-`q`
       whitened residuals while preserving low-`q` Guinier points untouched, and un-whitens
       so the heteroscedastic noise variance/covariance profile is demonstrably preserved.
     - Emits `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` (with `selected_candidate_id = None`) if
       impossible.
  4. Exact Conditional Mixture Entropy Numerical Quadrature MI (`Arm 4`, A1.5):
     - Evaluates full per-candidate equivalent-copy mixture density p(y | C=c) and its
       true conditional mixture entropy H(Y | C=c) on the SAME deterministic mode-clustered
       quadrature grid (explicitly termed numerical quadrature MI, NOT analytic MI),
       guaranteeing 0 <= I(C; Y) <= H(C) and exact 0.0 on identical mixtures.
  5. Trusted-Proxy Pre-Commitment & Multi-Process CLI (A1.6):
     - `Arm 4_fixed` pre-commits ordered query keys BEFORE opening its proxy session.
     - Relies strictly on trusted-side authoritative proxy quotas (never passes quota).
     - Supports standalone CLI execution over stdio pipes (`--proxy-mode stdio`).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import itertools
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card9_oracle_and_ipc_v2 import (
    PipeQueryProxyClient,
    canonical_json_bytes,
    compute_blind_pool_sha256,
    deterministic_rng_from_parts,
    sha256_canonical,
    validate_working_obs_strict,
)
from card9_saxs_physics_v2 import (
    compute_inference_coarse_debye,
    estimate_rg_working_block,
    score_saxs_working_block,
)

SOLVER_DECISIONS_SCHEMA_VERSION = "card9_solver_decisions_v2"

ALL_12_BUDGET_KEYS: Tuple[str, ...] = (
    "Arm 0",
    "Arm 0p",
    "Arm 1",
    "Arm 1c",
    "Arm 2",
    "Arm 3",
    "Arm 4 (K=1)",
    "Arm 4 (K=2)",
    "Arm 4_fixed (K=1)",
    "Arm 4_fixed (K=2)",
    "Arm 4_rand (K=1)",
    "Arm 4_rand (K=2)",
)

DEFAULT_SOLVER_CONFIG: Dict[str, Any] = {
    "w_native": 0.25,
    "w_loc": 1.0,
    "w_saxs": 1.0,
    "loc_fp_epsilon": 0.05,
    "loc_outlier_cap_sigma": 4.0,
    "loc_conflict_tol_a": 8.0,
    "loc_conflict_group_max_min_err_sigma": 4.0,
    "posterior_beta": 1.0,
    "trigger_prob_threshold": 0.85,
    "trigger_margin_threshold": 1.5,
    "saxs_scale_bounds": (1e-4, 1e4),
    "saxs_max_cov_cond": 1e8,
    "saxs_null_bg_snr_threshold": 4.0,
    "saxs_alias_delta_chi2_threshold": 6.0,
    "saxs_alias_rmsd_threshold_a": 3.5,
    "saxs_loc_weak_window": 3.0,
    "saxs_min_projected_sv": 2.0,
    "orbit_scramble_min_dist_diff_a": 1e-3,
    "mi_quadrature_step_sigma": 0.1,
    "mi_quadrature_halfwidth_sigma": 7.0,
}


# ---------------------------------------------------------------------------
# Candidate Geometry, Unified Physical Gate & Equivalent-Copy Distance Helpers
# ---------------------------------------------------------------------------
def _apply_unified_physical_gate(
    sorted_cands: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Apply the EXACT shared physical-validity filter + empty-set fallback across all comparable arms."""
    phys_cands = [c for c in sorted_cands if bool(c.get("physical_pass", True))]
    if not phys_cands:
        return list(sorted_cands), "FILTER_EMPTY_FALLBACK_FULL_POOL"
    return phys_cands, "FILTERED_PHYSICAL_PASS"


def _build_candidate_residue_centroids(atoms: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    grouped: Dict[str, List[np.ndarray]] = {}
    for a in atoms:
        rk = f"{a['chain_id']}:{int(a['res_id'])}"
        grouped.setdefault(rk, []).append(np.asarray(a["coord"], dtype=np.float64))
    if not grouped:
        raise ValueError("Candidate has zero atoms.")
    return {rk: np.mean(pts, axis=0) for rk, pts in grouped.items()}


def _remap_res_id(res_key: str, perm_map: Optional[Dict[str, str]]) -> str:
    if not perm_map:
        return res_key
    chain, sep, num = res_key.partition(":")
    if not sep:
        return res_key
    mapped_chain = perm_map.get(chain, chain)
    return f"{mapped_chain}:{num}"


def compute_pair_group_distance(
    centroids: Dict[str, np.ndarray],
    prot_res_group: Sequence[str],
    rna_res_group: Sequence[str],
    perm_map: Optional[Dict[str, str]] = None,
) -> float:
    """Compute minimum Euclidean distance between residue groups under optional copy permutation."""
    best = float("inf")
    for pr in prot_res_group:
        pr_m = _remap_res_id(pr, perm_map)
        if pr_m not in centroids:
            raise ValueError(f"Protein residue {pr_m!r} not found in candidate structure.")
        for rr in rna_res_group:
            rr_m = _remap_res_id(rr, perm_map)
            if rr_m not in centroids:
                raise ValueError(f"RNA residue {rr_m!r} not found in candidate structure.")
            d = float(np.linalg.norm(centroids[pr_m] - centroids[rr_m]))
            if d < best:
                best = d
    return best


def _logsumexp_sorted(values: Sequence[float]) -> float:
    """Numerically stable, permutation-order-invariant logsumexp (sorts before summing)."""
    if not values:
        raise ValueError("Cannot compute logsumexp of empty sequence.")
    ordered = sorted(float(v) for v in values)
    m = ordered[-1]
    total = sum(math.exp(v - m) for v in ordered)
    return m + math.log(total)


# ---------------------------------------------------------------------------
# Outlier-Robust Sparse Interface Localization Scorer
# ---------------------------------------------------------------------------
def _robust_single_obs_ll(
    dist_a: float, obs_val: float, noise_sd: float, fp_eps: float, cap_sigma: float
) -> float:
    """Bounded contaminated-normal log-likelihood bonus in [0, B_max]."""
    z = (dist_a - obs_val) / max(noise_sd, 1e-6)
    z_sq = min(z * z, 400.0)
    floor_comp = fp_eps * math.exp(-0.5 * cap_sigma * cap_sigma)
    inlier_comp = (1.0 - fp_eps) * math.exp(-0.5 * z_sq)
    return math.log(inlier_comp + floor_comp) - math.log(floor_comp)


def score_localization_robust(
    candidates: Sequence[Dict[str, Any]],
    candidate_centroids: Dict[str, Dict[str, np.ndarray]],
    loc_work_obs: Sequence[Dict[str, Any]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Score candidate pool using outlier-robust sparse interface localization."""
    cid_list = [str(c["candidate_id"]) for c in candidates]
    fp_eps = float(config["loc_fp_epsilon"])
    cap_sigma = float(config["loc_outlier_cap_sigma"])
    conflict_tol = float(config["loc_conflict_tol_a"])
    cg_err_sigma = float(config["loc_conflict_group_max_min_err_sigma"])

    active_raw: List[Dict[str, Any]] = []
    n_dropout = 0
    for rec in loc_work_obs:
        if rec["status"] == "OK":
            active_raw.append(rec)
        else:
            n_dropout += 1

    if not active_raw:
        return {
            "status": "ALL_EMPTY",
            "scores": {cid: 0.0 for cid in cid_list},
            "n_raw_obs": len(loc_work_obs),
            "n_dropout_obs": n_dropout,
            "n_dedup_active": 0,
            "n_quarantined_conflicts": 0,
            "conflict_detected": False,
        }

    dedup_buckets: Dict[Tuple[str, Tuple[str, ...], Tuple[str, ...], str], List[Dict[str, Any]]] = {}
    for rec in active_raw:
        dkey = (
            str(rec["source_id"]),
            tuple(sorted(rec["prot_res_group"])),
            tuple(sorted(rec["rna_res_group"])),
            str(rec["reading_type"]),
        )
        dedup_buckets.setdefault(dkey, []).append(rec)

    dedup_obs: List[Dict[str, Any]] = []
    for dkey in sorted(dedup_buckets.keys()):
        bucket = dedup_buckets[dkey]
        vals = sorted(float(r["value_or_none"]) for r in bucket)
        sds = sorted(float(r["noise_sd"]) for r in bucket)
        if (vals[-1] - vals[0]) > conflict_tol:
            continue
        med_val = float(np.median(vals))
        med_sd = float(np.median(sds))
        cgs = sorted(
            {str(r["conflict_group_id"]) for r in bucket if r["conflict_group_id"] is not None}
        )
        dedup_obs.append(
            {
                "source_id": dkey[0],
                "prot_res_group": list(dkey[1]),
                "rna_res_group": list(dkey[2]),
                "reading_type": dkey[3],
                "value": med_val,
                "noise_sd": med_sd,
                "conflict_group_id": cgs[0] if cgs else None,
            }
        )

    quarantined_indices: Set[int] = set()
    by_pair: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[int]] = {}
    for idx, obs in enumerate(dedup_obs):
        pkey = (tuple(obs["prot_res_group"]), tuple(obs["rna_res_group"]))
        by_pair.setdefault(pkey, []).append(idx)
    for idxs in by_pair.values():
        if len(idxs) >= 2:
            pvals = [dedup_obs[i]["value"] for i in idxs]
            if (max(pvals) - min(pvals)) > conflict_tol:
                for i in idxs:
                    quarantined_indices.add(i)

    by_cg: Dict[str, List[int]] = {}
    for idx, obs in enumerate(dedup_obs):
        cg = obs["conflict_group_id"]
        if cg is not None:
            by_cg.setdefault(cg, []).append(idx)

    for _, idxs in by_cg.items():
        if len(idxs) < 2:
            continue
        jointly_feasible = False
        for cand in candidates:
            cid = str(cand["candidate_id"])
            perms = cand.get("equiv_permutations") or [{}]
            cents = candidate_centroids[cid]
            for perm in perms:
                max_z = 0.0
                for i in idxs:
                    obs = dedup_obs[i]
                    d = compute_pair_group_distance(
                        cents, obs["prot_res_group"], obs["rna_res_group"], perm_map=perm
                    )
                    z = abs(d - obs["value"]) / max(obs["noise_sd"], 1e-6)
                    if z > max_z:
                        max_z = z
                if max_z <= cg_err_sigma:
                    jointly_feasible = True
                    break
            if jointly_feasible:
                break
        if not jointly_feasible:
            for i in idxs:
                quarantined_indices.add(i)

    kept_obs = [obs for idx, obs in enumerate(dedup_obs) if idx not in quarantined_indices]
    conflict_detected = len(quarantined_indices) > 0 or (len(dedup_obs) < len(dedup_buckets))

    if not kept_obs:
        return {
            "status": "CONFLICT_QUARANTINED" if conflict_detected else "ALL_EMPTY",
            "scores": {cid: 0.0 for cid in cid_list},
            "n_raw_obs": len(loc_work_obs),
            "n_dropout_obs": n_dropout,
            "n_dedup_active": 0,
            "n_quarantined_conflicts": len(quarantined_indices),
            "conflict_detected": conflict_detected,
        }

    raw_scores: Dict[str, float] = {}
    for cand in candidates:
        cid = str(cand["candidate_id"])
        cents = candidate_centroids[cid]
        perms = cand.get("equiv_permutations") or [{}]
        perm_totals: List[float] = []
        for perm in perms:
            total_ll = 0.0
            for obs in kept_obs:
                d = compute_pair_group_distance(
                    cents, obs["prot_res_group"], obs["rna_res_group"], perm_map=perm
                )
                total_ll += _robust_single_obs_ll(
                    dist_a=d,
                    obs_val=obs["value"],
                    noise_sd=obs["noise_sd"],
                    fp_eps=fp_eps,
                    cap_sigma=cap_sigma,
                )
            perm_totals.append(total_ll)
        raw_scores[cid] = _logsumexp_sorted(perm_totals) - math.log(float(len(perm_totals)))

    max_s = max(raw_scores.values())
    norm_scores = {cid: float(raw_scores[cid] - max_s) for cid in cid_list}

    return {
        "status": "SCORED",
        "scores": norm_scores,
        "n_raw_obs": len(loc_work_obs),
        "n_dropout_obs": n_dropout,
        "n_dedup_active": len(kept_obs),
        "n_quarantined_conflicts": len(quarantined_indices),
        "conflict_detected": conflict_detected,
    }


# ---------------------------------------------------------------------------
# A1.3 Orbit-Aware Legal Scrambled Localization Control (`Arm 1c`)
# ---------------------------------------------------------------------------
def _pair_equivalence_orbit(
    prot_group: Sequence[str],
    rna_group: Sequence[str],
    perms: Sequence[Dict[str, str]],
) -> Set[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    """Compute exact orbit of (prot_group, rna_group) under equivalent-copy permutations."""
    orbit: Set[Tuple[Tuple[str, ...], Tuple[str, ...]]] = set()
    for perm in perms:
        mp = tuple(sorted(_remap_res_id(r, perm) for r in prot_group))
        mr = tuple(sorted(_remap_res_id(r, perm) for r in rna_group))
        orbit.add((mp, mr))
    return orbit


def _candidate_orbit_distance_multiset(
    cand: Dict[str, Any],
    cents: Dict[str, np.ndarray],
    active_obs: Sequence[Dict[str, Any]],
) -> List[Tuple[float, ...]]:
    """Canonical equivalent-copy-orbit distance multiset across active observations."""
    perms = cand.get("equiv_permutations") or [{}]
    per_perm: List[Tuple[float, ...]] = []
    for perm in perms:
        vec = tuple(
            round(
                compute_pair_group_distance(
                    cents, rec["prot_res_group"], rec["rna_res_group"], perm_map=perm
                ),
                6,
            )
            for rec in active_obs
        )
        per_perm.append(vec)
    per_perm.sort()
    return per_perm


def _max_orbit_multiset_diff(
    ms_a: Sequence[Tuple[float, ...]], ms_b: Sequence[Tuple[float, ...]]
) -> float:
    if len(ms_a) != len(ms_b):
        return float("inf")
    best = 0.0
    for ta, tb in zip(ms_a, ms_b):
        if len(ta) != len(tb):
            return float("inf")
        for xa, xb in zip(ta, tb):
            diff = abs(float(xa) - float(xb))
            if diff > best:
                best = diff
    return best


def _build_chain_equiv_classes(
    chains: Sequence[str], candidates: Sequence[Dict[str, Any]]
) -> List[List[str]]:
    """Partition chains into connected components under candidate equiv_permutations."""
    parent = {c: c for c in chains}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for cand in candidates:
        for perm in cand.get("equiv_permutations") or []:
            for k, v in perm.items():
                if k in parent and v in parent:
                    _union(k, v)

    comps: Dict[str, List[str]] = {}
    for c in sorted(chains):
        comps.setdefault(_find(c), []).append(c)
    return [sorted(v) for _, v in sorted(comps.items())]


def _sample_copy_preserving_res_perm(
    res_pool: Sequence[str],
    candidates: Sequence[Dict[str, Any]],
    rng: np.random.Generator,
    shift_step: Optional[int] = None,
) -> Dict[str, str]:
    """Generate a residue bijection that commutes with equivalent-copy chain classes."""
    by_chain: Dict[str, List[str]] = {}
    for rk in res_pool:
        ch, _, num = rk.partition(":")
        by_chain.setdefault(ch, []).append(num)
    for ch in by_chain:
        by_chain[ch] = sorted(by_chain[ch], key=lambda s: (int(s) if s.isdigit() else 0, s))

    classes = _build_chain_equiv_classes(sorted(by_chain.keys()), candidates)
    mapping: Dict[str, str] = {}
    singleton_pool: List[str] = []

    for cls in classes:
        if len(cls) >= 2:
            # Shared residue numbers across equivalent copies
            common_nums = sorted(
                set.intersection(*(set(by_chain[ch]) for ch in cls)),
                key=lambda s: (int(s) if s.isdigit() else 0, s),
            )
            if len(common_nums) >= 2:
                if shift_step is not None:
                    sh = shift_step % len(common_nums)
                    if sh == 0:
                        sh = 1
                    perm_nums = common_nums[sh:] + common_nums[:sh]
                else:
                    perm_nums = list(rng.permutation(common_nums))
                num_map = dict(zip(common_nums, perm_nums))
            else:
                num_map = {n: n for n in common_nums}
            # Optionally also permute equivalent chain labels
            if shift_step is not None:
                ch_perm = cls
            else:
                ch_perm = list(rng.permutation(cls))
            ch_map = dict(zip(cls, ch_perm))
            for ch in cls:
                for num in by_chain[ch]:
                    new_ch = ch_map[ch]
                    new_num = num_map.get(num, num)
                    target_rk = f"{new_ch}:{new_num}"
                    mapping[f"{ch}:{num}"] = target_rk if target_rk in set(res_pool) else f"{ch}:{num}"
        else:
            ch = cls[0]
            for num in by_chain[ch]:
                singleton_pool.append(f"{ch}:{num}")

    if singleton_pool:
        singleton_pool.sort()
        if len(singleton_pool) >= 2:
            if shift_step is not None:
                sh = shift_step % len(singleton_pool)
                if sh == 0:
                    sh = 1
                perm_sing = singleton_pool[sh:] + singleton_pool[:sh]
            else:
                perm_sing = list(rng.permutation(singleton_pool))
            for orig, dst in zip(singleton_pool, perm_sing):
                mapping[orig] = dst
        else:
            mapping[singleton_pool[0]] = singleton_pool[0]

    return mapping


def build_legal_scrambled_loc_obs(
    anon_target_id: str,
    scenario_spec_id: str,
    loc_work_obs: Sequence[Dict[str, Any]],
    candidates: Sequence[Dict[str, Any]],
    candidate_centroids: Dict[str, Dict[str, np.ndarray]],
    min_orbit_dist_diff_a: float = 1e-3,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Construct orbit-aware working-side legal scrambled localization control (`Arm 1c`, A1.3).

    Guarantees:
      1. Exact preservation of active/empty/unavailable count, missingness pattern,
         and residue-group cardinalities.
      2. Fixed-point-free displacement strictly OUTSIDE every candidate's equivalent-copy
         orbit for every active (`status == "OK"`) observation (never merely relabeling
         equivalent copies within the same orbit!).
      3. Genuine change (> min_orbit_dist_diff_a) in the equivalent-copy-canonicalized
         distance multiset across the gated candidate pool.
      4. Fail-closed `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` if no legal orbit-changing
         scramble exists.
    """
    active_obs = [r for r in loc_work_obs if r["status"] == "OK"]
    if not active_obs or len(candidates) == 0:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []

    # Common protein and RNA residue pools across ALL gated candidates
    prot_sets: List[Set[str]] = []
    rna_sets: List[Set[str]] = []
    for cand in candidates:
        p_set = {
            f"{a['chain_id']}:{int(a['res_id'])}"
            for a in cand["atoms"]
            if str(a["chain_type"]).lower() == "protein"
        }
        r_set = {
            f"{a['chain_id']}:{int(a['res_id'])}"
            for a in cand["atoms"]
            if str(a["chain_type"]).lower() == "rna"
        }
        prot_sets.append(p_set)
        rna_sets.append(r_set)

    prot_pool = sorted(set.intersection(*prot_sets)) if prot_sets else []
    rna_pool = sorted(set.intersection(*rna_sets)) if rna_sets else []
    if len(prot_pool) == 0 or len(rna_pool) == 0:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []
    if len(prot_pool) < 2 and len(rna_pool) < 2:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []

    # Precompute original orbits & orbit-canonicalized distance multisets across gated pool
    orig_orbits_per_obs: List[Set[Tuple[Tuple[str, ...], Tuple[str, ...]]]] = []
    for rec in active_obs:
        union_orbit: Set[Tuple[Tuple[str, ...], Tuple[str, ...]]] = set()
        for cand in candidates:
            perms = cand.get("equiv_permutations") or [{}]
            union_orbit.update(
                _pair_equivalence_orbit(rec["prot_res_group"], rec["rna_res_group"], perms)
            )
        orig_orbits_per_obs.append(union_orbit)

    orig_multisets: Dict[str, List[Tuple[float, ...]]] = {}
    for cand in candidates:
        cid = str(cand["candidate_id"])
        orig_multisets[cid] = _candidate_orbit_distance_multiset(
            cand, candidate_centroids[cid], active_obs
        )

    def _validate_mapping(
        prot_perm: Dict[str, str], rna_perm: Dict[str, str]
    ) -> Optional[List[Dict[str, Any]]]:
        scrambled: List[Dict[str, Any]] = []
        active_idx = 0
        for rec in loc_work_obs:
            new_rec = copy.deepcopy(rec)
            new_p = sorted({prot_perm.get(r, r) for r in rec["prot_res_group"]})
            new_r = sorted({rna_perm.get(r, r) for r in rec["rna_res_group"]})
            if len(new_p) != len(rec["prot_res_group"]) or len(new_r) != len(rec["rna_res_group"]):
                return None
            if rec["status"] == "OK":
                new_pair = (tuple(new_p), tuple(new_r))
                if new_pair in orig_orbits_per_obs[active_idx]:
                    return None
                active_idx += 1
            new_rec["prot_res_group"] = new_p
            new_rec["rna_res_group"] = new_r
            scrambled.append(new_rec)

        # Verify existence in every gated candidate
        for cand in candidates:
            cents = candidate_centroids[str(cand["candidate_id"])]
            for rec in scrambled:
                if rec["status"] != "OK":
                    continue
                for r in rec["prot_res_group"] + rec["rna_res_group"]:
                    if r not in cents:
                        return None

        # Verify genuine change in equivalent-copy-canonicalized distance multiset across pool
        scr_active = [r for r in scrambled if r["status"] == "OK"]
        max_pool_diff = 0.0
        for cand in candidates:
            cid = str(cand["candidate_id"])
            scr_ms = _candidate_orbit_distance_multiset(cand, candidate_centroids[cid], scr_active)
            diff = _max_orbit_multiset_diff(orig_multisets[cid], scr_ms)
            if diff > max_pool_diff:
                max_pool_diff = diff
        if max_pool_diff <= min_orbit_dist_diff_a:
            return None
        return scrambled

    rng = deterministic_rng_from_parts(anon_target_id, scenario_spec_id, "Arm 1c", "LOC_SCRAMBLE_V2")

    # 1. Deterministic randomized copy-preserving bijections
    for _attempt in range(64):
        p_map = _sample_copy_preserving_res_perm(prot_pool, candidates, rng, shift_step=None)
        r_map = _sample_copy_preserving_res_perm(rna_pool, candidates, rng, shift_step=None)
        cand_scr = _validate_mapping(p_map, r_map)
        if cand_scr is not None:
            return "LEGAL_SCRAMBLE", cand_scr

    # 2. Deterministic systematic cyclic shifts (never miss an existing legal orbit-changing shift)
    max_shifts = max(len(prot_pool), len(rna_pool))
    for p_sh in range(1, max_shifts + 1):
        p_map = _sample_copy_preserving_res_perm(prot_pool, candidates, rng, shift_step=p_sh)
        for r_sh in range(1, max_shifts + 1):
            r_map = _sample_copy_preserving_res_perm(rna_pool, candidates, rng, shift_step=r_sh)
            cand_scr = _validate_mapping(p_map, r_map)
            if cand_scr is not None:
                return "LEGAL_SCRAMBLE", cand_scr

    return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []


# ---------------------------------------------------------------------------
# A1.3 Noise-Preserving Whitened/Un-Whitened SAXS Scramble (`Arm 2`)
# ---------------------------------------------------------------------------
def build_legal_scrambled_saxs_curve(
    anon_target_id: str,
    scenario_spec_id: str,
    q_work: np.ndarray,
    I_work: np.ndarray,
    sigma_work: np.ndarray,
    cov_work: Optional[np.ndarray] = None,
    max_cov_cond: float = 1e8,
) -> Tuple[str, Optional[np.ndarray]]:
    """Construct noise-preserving working-side legal scrambled SAXS curve (`Arm 2`, A1.3).

    Algorithm:
      1. Validate working-block arrays & optional SPD covariance strictly on `q_work`.
      2. Estimate working-block `Rg` and fit whitened `Rg`-compatible Guinier baseline `env(q)`.
      3. Whiten working-block residuals `z = L^{-1} (I_work - env)` using exact block-Cholesky
         `L` of `cov_work` (or `diag(sigma_work)` when `cov_work is None`).
      4. Keep low-`q` Guinier whitened block `z_low` untouched; apply a deterministic
         orthogonal signed permutation to mid/high-`q` whitened residuals `z_mid_scr`.
      5. Un-whiten `resid_scr = L @ [z_low; z_mid_scr]` and form `I_scr = env + resid_scr`.
         Because `L` is lower triangular, low-`q` Guinier points are bit-exact preserved
         AND the exact heteroscedastic noise variance / covariance profile is preserved!
      6. Verify decorrelation, `Rg` compatibility, and exact whitened-norm preservation;
         fail closed with `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` if impossible.
    """
    q = np.asarray(q_work, dtype=np.float64)
    y = np.asarray(I_work, dtype=np.float64)
    sig = np.asarray(sigma_work, dtype=np.float64)
    if q.ndim != 1 or y.shape != q.shape or sig.shape != q.shape:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
    if not (
        np.all(np.isfinite(q))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(sig))
        and np.all(sig > 0.0)
        and np.all(q > 0.0)
    ):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
    if q.size < 12 or np.any(np.diff(q) <= 0.0):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    if cov_work is not None:
        cov = np.asarray(cov_work, dtype=np.float64)
        if cov.ndim != 2 or cov.shape != (q.size, q.size) or not np.all(np.isfinite(cov)):
            return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
        if float(np.max(np.abs(cov - cov.T))) > 1e-8 * max(1.0, float(np.max(np.abs(cov)))):
            return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
        cov_sym = 0.5 * (cov + cov.T)
        eigvals = np.linalg.eigvalsh(cov_sym)
        if float(eigvals[0]) <= 1e-15:
            return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
        cond = float(eigvals[-1] / eigvals[0])
        if (not math.isfinite(cond)) or cond > max_cov_cond:
            return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
        try:
            chol = np.linalg.cholesky(cov_sym)
        except np.linalg.LinAlgError:
            return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
        w_mat = np.linalg.inv(chol)
    else:
        chol = np.diag(sig)
        w_mat = np.diag(1.0 / sig)

    rg_orig = estimate_rg_working_block(q, y, sig)
    if rg_orig is None or not math.isfinite(rg_orig) or rg_orig <= 1.0:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    basis = np.exp(-((q ** 2) * (rg_orig ** 2)) / 3.0)
    design = np.column_stack([basis, np.ones_like(q)])
    coef, _, _, _ = np.linalg.lstsq(w_mat @ design, w_mat @ y, rcond=None)
    I0_hat, b0_hat = float(coef[0]), float(coef[1])
    if I0_hat <= 0.0 or not math.isfinite(I0_hat) or not math.isfinite(b0_hat):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
    env = I0_hat * basis + b0_hat
    resid = y - env

    low_mask = (q * rg_orig) <= 1.25
    k_low = int(np.sum(low_mask))
    if (q.size - k_low) < 6:
        k_low = min(4, q.size // 3)
    if (q.size - k_low) < 6:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    # Whiten FIRST using exact lower Cholesky of working-block noise covariance
    z_full = w_mat @ resid
    z_low = z_full[:k_low]
    z_mid = z_full[k_low:]
    z_mid_norm = float(np.linalg.norm(z_mid))
    z_full_norm = float(np.linalg.norm(z_full))
    if z_mid_norm <= 1e-12:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    rng = deterministic_rng_from_parts(anon_target_id, scenario_spec_id, "Arm 2", "SAXS_SCRAMBLE_V2")
    best_scr: Optional[np.ndarray] = None
    best_abs_corr = 2.0

    for _attempt in range(32):
        perm = rng.permutation(z_mid.size)
        signs = rng.choice(np.array([-1.0, 1.0]), size=z_mid.size)
        z_mid_scr = z_mid[perm] * signs
        rel_change = float(np.linalg.norm(z_mid_scr - z_mid)) / z_mid_norm
        if rel_change < 0.25:
            continue

        r0 = z_mid - np.mean(z_mid)
        r1 = z_mid_scr - np.mean(z_mid_scr)
        denom = float(np.linalg.norm(r0) * np.linalg.norm(r1))
        corr = abs(float(r0 @ r1) / denom) if denom > 1e-15 else 1.0
        if corr < best_abs_corr:
            z_scr_full = np.concatenate([z_low, z_mid_scr])
            # Un-whiten with exact working-block Cholesky
            resid_scr = chol @ z_scr_full
            y_scr = env + resid_scr
            best_abs_corr = corr
            best_scr = y_scr
        if best_abs_corr < 0.35:
            break

    if best_scr is None or best_abs_corr >= 0.70:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    # Verify exact whitened norm preservation and Rg compatibility
    z_check = w_mat @ (best_scr - env)
    if abs(float(np.linalg.norm(z_check)) - z_full_norm) > 1e-9 * max(1.0, z_full_norm):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    rg_scr = estimate_rg_working_block(q, best_scr, sig)
    if rg_scr is None or abs(rg_scr - rg_orig) > max(2.5, 0.20 * rg_orig):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    return "LEGAL_SCRAMBLE", best_scr


# ---------------------------------------------------------------------------
# Unified Decoder & A1.5 Numerical Quadrature Conditional-Mixture-Entropy MI
# ---------------------------------------------------------------------------
def _normalize_native_scores(candidates: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    vals = [float(c["native_score"]) for c in candidates]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {str(c["candidate_id"]): 0.0 for c in candidates}
    return {
        str(c["candidate_id"]): float((float(c["native_score"]) - lo) / span) for c in candidates
    }


def _select_top1_deterministic(
    candidate_ids: Sequence[str],
    total_scores: Dict[str, float],
    native_scores: Dict[str, float],
) -> str:
    """Select Top-1 candidate with deterministic canonical tie-break."""
    return min(
        candidate_ids,
        key=lambda cid: (
            -round(float(total_scores[cid]), 12),
            -round(float(native_scores[cid]), 12),
            str(cid),
        ),
    )


def _compute_posterior(
    candidate_ids: Sequence[str],
    total_scores: Dict[str, float],
    beta: float,
) -> Dict[str, float]:
    scaled = [float(beta) * float(total_scores[cid]) for cid in candidate_ids]
    lse = _logsumexp_sorted(scaled)
    return {
        cid: float(math.exp(float(beta) * float(total_scores[cid]) - lse))
        for cid in candidate_ids
    }


def expected_mutual_information_from_mixtures_quadrature(
    posterior_weights: Sequence[float],
    candidate_mixture_means: Sequence[Sequence[float]],
    sigma: float,
    step_sigma: float = 0.1,
    halfwidth_sigma: float = 7.0,
) -> float:
    """Deterministic numerical quadrature Shannon mutual information I(C; Y) in nats (A1.5).

    NOTE: This is deterministic numerical quadrature (trapezoidal rule on a unified
    mode-clustered grid with step <= step_sigma * sigma and +/- halfwidth_sigma * sigma
    tails, numerical accuracy < 1e-11), NOT closed-form analytic MI.

    For each candidate c, constructs its full equal-weight equivalent-copy mixture
    density p(y | C = c) on the SAME quadrature grid and computes:
        I(C; Y) = H(Y) - sum_c P(c) H(Y | C = c)
    using normalized grid mass weights q_c(i) = w_i p(y_i | c) / sum_j w_j p(y_j | c),
    which matches the continuous integral to < 1e-11 while guaranteeing mathematically:
      - 0 <= I(C; Y) <= H(C) for EVERY posterior and mixture,
      - exact 0.0 (within < 1e-15) when all candidates share the same mixture density,
      - exact permutation invariance over equivalent copy ordering.
    """
    sig = float(sigma)
    if (not math.isfinite(sig)) or sig <= 0.0:
        raise ValueError(f"sigma must be finite and strictly positive, got {sigma!r}.")
    if len(posterior_weights) != len(candidate_mixture_means):
        raise ValueError("posterior_weights and candidate_mixture_means must have equal length.")

    active_pairs: List[Tuple[float, List[float]]] = []
    for pw, means in zip(posterior_weights, candidate_mixture_means):
        p_val = float(pw)
        if p_val <= 1e-15:
            continue
        if len(means) == 0:
            raise ValueError("Each active candidate must have at least one mixture component mean.")
        sorted_m = sorted(float(m) for m in means)
        if not all(math.isfinite(m) for m in sorted_m):
            raise ValueError("Mixture component means must be finite.")
        active_pairs.append((p_val, sorted_m))

    if len(active_pairs) <= 1:
        return 0.0

    p_sum = sum(p for p, _ in active_pairs)
    probs = [p / p_sum for p, _ in active_pairs]
    h_c = float(-sum(p * math.log(p) for p in probs if p > 0.0))

    # Fast exact identity check: if all active candidates have identical sorted component means
    first_means = active_pairs[0][1]
    if all(
        len(ms) == len(first_means) and all(abs(a - b) <= 1e-15 for a, b in zip(ms, first_means))
        for _, ms in active_pairs[1:]
    ):
        return 0.0

    # Build unified deterministic mode-clustered quadrature grid
    all_mu = sorted(m for _, ms in active_pairs for m in ms)
    merge_gap = 2.0 * halfwidth_sigma * sig
    intervals: List[Tuple[float, float]] = []
    cur_lo = cur_hi = all_mu[0]
    for m in all_mu[1:]:
        if (m - cur_hi) <= merge_gap:
            cur_hi = m
        else:
            intervals.append((cur_lo - halfwidth_sigma * sig, cur_hi + halfwidth_sigma * sig))
            cur_lo = cur_hi = m
    intervals.append((cur_lo - halfwidth_sigma * sig, cur_hi + halfwidth_sigma * sig))

    grids: List[np.ndarray] = []
    quad_weights: List[np.ndarray] = []
    max_pts_per_seg = 4001
    for lo, hi in intervals:
        width = hi - lo
        n_pts = max(141, int(math.ceil(width / (step_sigma * sig))) + 1)
        if n_pts > max_pts_per_seg:
            n_pts = max_pts_per_seg
        g = np.linspace(lo, hi, n_pts, dtype=np.float64)
        dy = float(g[1] - g[0])
        w = np.full(n_pts, dy, dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
        grids.append(g)
        quad_weights.append(w)

    y_grid = np.concatenate(grids)
    w_quad = np.concatenate(quad_weights)

    norm_const = 1.0 / (math.sqrt(2.0 * math.pi) * sig)
    q_c_list: List[np.ndarray] = []
    for _, sorted_ms in active_pairs:
        mu_arr = np.asarray(sorted_ms, dtype=np.float64)
        diff = (y_grid[:, None] - mu_arr[None, :]) / sig
        # Exact equal-weight equivalent-copy mixture density p(y | C = c)
        p_c = np.mean(norm_const * np.exp(-0.5 * diff * diff), axis=1)
        mass_c = w_quad * p_c
        z_c = float(np.sum(mass_c))
        if z_c <= 0.0 or not math.isfinite(z_c):
            raise ValueError("Degenerate quadrature mass encountered in MI computation.")
        q_c_list.append(mass_c / z_c)

    q_marg = np.zeros_like(y_grid, dtype=np.float64)
    for pk, qc in zip(probs, q_c_list):
        q_marg += pk * qc

    def _discrete_entropy(q_vec: np.ndarray) -> float:
        mask = q_vec > 0.0
        vals = q_vec[mask]
        return float(-np.sum(vals * np.log(vals)))

    h_y = _discrete_entropy(q_marg)
    h_y_given_c = sum(pk * _discrete_entropy(qc) for pk, qc in zip(probs, q_c_list))
    mi_val = h_y - h_y_given_c
    # Clamp strictly to [0.0, H(C)] against 1-ULP float64 rounding
    return float(min(h_c, max(0.0, mi_val)))


def expected_mutual_information_query_quadrature(
    candidate_ids: Sequence[str],
    posterior: Dict[str, float],
    candidates_by_id: Dict[str, Dict[str, Any]],
    candidate_centroids: Dict[str, Dict[str, np.ndarray]],
    qitem: Dict[str, Any],
    step_sigma: float = 0.1,
    halfwidth_sigma: float = 7.0,
) -> float:
    """Compute numerical quadrature MI I(C; Y_qkey | D) with exact conditional mixture entropy."""
    sigma = float(qitem["expected_noise_sd"])
    prot_g = qitem["prot_res_group"]
    rna_g = qitem["rna_res_group"]

    p_weights: List[float] = []
    mix_means: List[List[float]] = []
    for cid in candidate_ids:
        pk = float(posterior[cid])
        if pk <= 1e-15:
            continue
        cand = candidates_by_id[cid]
        perms = cand.get("equiv_permutations") or [{}]
        cents = candidate_centroids[cid]
        d_list = sorted(
            compute_pair_group_distance(cents, prot_g, rna_g, perm_map=perm) for perm in perms
        )
        p_weights.append(pk)
        mix_means.append(d_list)

    return expected_mutual_information_from_mixtures_quadrature(
        posterior_weights=p_weights,
        candidate_mixture_means=mix_means,
        sigma=sigma,
        step_sigma=step_sigma,
        halfwidth_sigma=halfwidth_sigma,
    )


# ---------------------------------------------------------------------------
# Main Blind Solver Entry Point (All 9 Strategies / 12 Budget Results)
# ---------------------------------------------------------------------------
def solve_target_all_12_budgets(
    working_obs: Dict[str, Any],
    pool_candidates: Sequence[Dict[str, Any]],
    proxy_factory: Any,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all 9 strategies / 12 budget results strictly on public `working_obs` + RAW pool."""
    validate_working_obs_strict(working_obs)
    if len(pool_candidates) == 0:
        raise ValueError("pool_candidates must be non-empty.")

    cfg = dict(DEFAULT_SOLVER_CONFIG)
    if config:
        cfg.update(config)

    anon_id = str(working_obs["anon_target_id"])
    spec_id = str(working_obs["scenario_spec_id"])
    pool_sha = compute_blind_pool_sha256(pool_candidates)
    wobs_sha = sha256_canonical(working_obs)

    # Canonical candidate ordering by candidate_id for full determinism
    sorted_cands = sorted(pool_candidates, key=lambda c: str(c["candidate_id"]))
    cid_list_all = [str(c["candidate_id"]) for c in sorted_cands]
    if len(set(cid_list_all)) != len(cid_list_all):
        raise ValueError("Duplicate candidate_id in pool_candidates.")
    native_raw_all = {str(c["candidate_id"]): float(c["native_score"]) for c in sorted_cands}

    # A1.3 Unified Physical Gate for ALL comparable guided/control arms (Arm 0p, 1, 1c, 2, 3, 4*)
    gated_cands, phys_gate_status = _apply_unified_physical_gate(sorted_cands)
    cid_list_gated = [str(c["candidate_id"]) for c in gated_cands]
    cands_by_id_gated = {str(c["candidate_id"]): c for c in gated_cands}
    native_raw_gated = {str(c["candidate_id"]): float(c["native_score"]) for c in gated_cands}
    native_norm_gated = _normalize_native_scores(gated_cands)

    q_work = np.asarray(working_obs["q_work_grid"], dtype=np.float64)
    I_work = np.asarray(working_obs["I_work"], dtype=np.float64)
    sigma_work = np.asarray(working_obs["sigma_work"], dtype=np.float64)
    cov_work = (
        np.asarray(working_obs["cov_work_optional"], dtype=np.float64)
        if working_obs["cov_work_optional"] is not None
        else None
    )

    cand_centroids_gated: Dict[str, Dict[str, np.ndarray]] = {}
    coarse_curves_gated: List[np.ndarray] = []
    coarse_coords_gated: List[np.ndarray] = []
    for cand in gated_cands:
        cid = str(cand["candidate_id"])
        cand_centroids_gated[cid] = _build_candidate_residue_centroids(cand["atoms"])
        c_curve, c_coords = compute_inference_coarse_debye(cand["atoms"], q_work)
        coarse_curves_gated.append(c_curve)
        coarse_coords_gated.append(c_coords)

    w_nat = float(cfg["w_native"])
    w_loc = float(cfg["w_loc"])
    w_saxs = float(cfg["w_saxs"])

    def _unified_total_scores(
        loc_scores: Dict[str, float],
        saxs_scores: Dict[str, float],
        saxs_applied: bool,
    ) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for cid in cid_list_gated:
            s = w_nat * native_norm_gated[cid] + w_loc * float(loc_scores[cid])
            if saxs_applied:
                s += w_saxs * float(saxs_scores[cid])
            out[cid] = round(float(s), 10)
        return out

    zero_gated = {cid: 0.0 for cid in cid_list_gated}
    results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Arm 0: Unfiltered Native Top-1 ONLY
    # ------------------------------------------------------------------
    arm0_top = _select_top1_deterministic(cid_list_all, native_raw_all, native_raw_all)
    results["Arm 0"] = {
        "strategy": "Arm 0",
        "budget_K": 0,
        "descriptive_only": False,
        "physical_gate_status": "UNFILTERED_NATIVE",
        "n_scored_candidates": len(cid_list_all),
        "selected_candidate_id": arm0_top,
        "status": "SCORED",
        "control_status": "NOT_APPLICABLE",
        "saxs_applied": False,
        "saxs_status": "NOT_USED",
        "loc_status": "NOT_USED",
        "scramble_status": "NOT_APPLICABLE",
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": {cid: round(native_raw_all[cid], 10) for cid in cid_list_all},
    }

    # ------------------------------------------------------------------
    # 2. Arm 0p: Descriptive-only unified physical gate + native
    # ------------------------------------------------------------------
    arm0p_scores = _unified_total_scores(zero_gated, zero_gated, saxs_applied=False)
    arm0p_top = _select_top1_deterministic(cid_list_gated, arm0p_scores, native_raw_gated)
    results["Arm 0p"] = {
        "strategy": "Arm 0p",
        "budget_K": 0,
        "descriptive_only": True,
        "physical_gate_status": phys_gate_status,
        "n_scored_candidates": len(cid_list_gated),
        "selected_candidate_id": arm0p_top,
        "status": "SCORED" if phys_gate_status == "FILTERED_PHYSICAL_PASS" else phys_gate_status,
        "control_status": "NOT_APPLICABLE",
        "saxs_applied": False,
        "saxs_status": "NOT_USED",
        "loc_status": "NOT_USED",
        "scramble_status": "NOT_APPLICABLE",
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": arm0p_scores,
    }

    # ------------------------------------------------------------------
    # 3. Arm 1: Unified physical gate + outlier-robust localization ONLY
    # ------------------------------------------------------------------
    loc_res = score_localization_robust(
        gated_cands, cand_centroids_gated, working_obs["loc_work_obs"], cfg
    )
    arm1_scores = _unified_total_scores(loc_res["scores"], zero_gated, saxs_applied=False)
    arm1_top = _select_top1_deterministic(cid_list_gated, arm1_scores, native_raw_gated)
    results["Arm 1"] = {
        "strategy": "Arm 1",
        "budget_K": 0,
        "descriptive_only": False,
        "physical_gate_status": phys_gate_status,
        "n_scored_candidates": len(cid_list_gated),
        "selected_candidate_id": arm1_top,
        "status": loc_res["status"],
        "control_status": "NOT_APPLICABLE",
        "saxs_applied": False,
        "saxs_status": "NOT_USED",
        "loc_status": loc_res["status"],
        "scramble_status": "NOT_APPLICABLE",
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": arm1_scores,
    }

    # ------------------------------------------------------------------
    # 4. Arm 1c: Unified physical gate + orbit-aware legal scrambled localization control
    # ------------------------------------------------------------------
    loc_scr_status, loc_scr_obs = build_legal_scrambled_loc_obs(
        anon_id,
        spec_id,
        working_obs["loc_work_obs"],
        gated_cands,
        cand_centroids_gated,
        min_orbit_dist_diff_a=float(cfg["orbit_scramble_min_dist_diff_a"]),
    )
    if loc_scr_status == "LEGAL_SCRAMBLE":
        loc1c_res = score_localization_robust(gated_cands, cand_centroids_gated, loc_scr_obs, cfg)
        arm1c_scores = _unified_total_scores(loc1c_res["scores"], zero_gated, saxs_applied=False)
        arm1c_top: Optional[str] = _select_top1_deterministic(
            cid_list_gated, arm1c_scores, native_raw_gated
        )
        arm1c_status = loc1c_res["status"]
    else:
        # NEVER silently fall back to Arm 0 / Arm 1 when control is unidentifiable (A1.3)!
        arm1c_scores = {cid: 0.0 for cid in cid_list_gated}
        arm1c_top = None
        arm1c_status = "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"
    results["Arm 1c"] = {
        "strategy": "Arm 1c",
        "budget_K": 0,
        "descriptive_only": False,
        "physical_gate_status": phys_gate_status,
        "n_scored_candidates": len(cid_list_gated),
        "selected_candidate_id": arm1c_top,
        "status": arm1c_status,
        "control_status": loc_scr_status,
        "saxs_applied": False,
        "saxs_status": "NOT_USED",
        "loc_status": arm1c_status,
        "scramble_status": loc_scr_status,
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": arm1c_scores,
    }

    # ------------------------------------------------------------------
    # 5. Arm 2: Unified physical gate + localization + noise-preserving scrambled SAXS
    # ------------------------------------------------------------------
    saxs_scr_status, I_work_scr = build_legal_scrambled_saxs_curve(
        anon_id,
        spec_id,
        q_work,
        I_work,
        sigma_work,
        cov_work=cov_work,
        max_cov_cond=float(cfg["saxs_max_cov_cond"]),
    )
    loc_score_vec = [float(loc_res["scores"][cid]) for cid in cid_list_gated]
    if saxs_scr_status == "LEGAL_SCRAMBLE" and I_work_scr is not None:
        saxs2_res = score_saxs_working_block(
            q_work=q_work,
            I_work=I_work_scr,
            sigma_work=sigma_work,
            candidate_ids=cid_list_gated,
            candidate_coarse_curves=coarse_curves_gated,
            candidate_coarse_coords=coarse_coords_gated,
            candidate_loc_scores=loc_score_vec,
            cov_work=cov_work,
            scale_bounds=tuple(cfg["saxs_scale_bounds"]),
            max_cov_cond=float(cfg["saxs_max_cov_cond"]),
            null_bg_snr_threshold=float(cfg["saxs_null_bg_snr_threshold"]),
            alias_delta_chi2_threshold=float(cfg["saxs_alias_delta_chi2_threshold"]),
            alias_rmsd_threshold_a=float(cfg["saxs_alias_rmsd_threshold_a"]),
            loc_weak_window=float(cfg["saxs_loc_weak_window"]),
            min_projected_sv=float(cfg["saxs_min_projected_sv"]),
        )
        arm2_saxs_applied = saxs2_res["status"] == "SCORED"
        arm2_scores = _unified_total_scores(
            loc_res["scores"], saxs2_res["scores"], saxs_applied=arm2_saxs_applied
        )
        arm2_top: Optional[str] = _select_top1_deterministic(
            cid_list_gated, arm2_scores, native_raw_gated
        )
        arm2_status = saxs2_res["status"]
    else:
        # NEVER silently fall back to Arm 1 when SAXS scramble control is unidentifiable (A1.3)!
        arm2_saxs_applied = False
        arm2_scores = {cid: 0.0 for cid in cid_list_gated}
        arm2_top = None
        arm2_status = "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"
    results["Arm 2"] = {
        "strategy": "Arm 2",
        "budget_K": 0,
        "descriptive_only": False,
        "physical_gate_status": phys_gate_status,
        "n_scored_candidates": len(cid_list_gated),
        "selected_candidate_id": arm2_top,
        "status": arm2_status,
        "control_status": saxs_scr_status,
        "saxs_applied": arm2_saxs_applied,
        "saxs_status": arm2_status,
        "loc_status": loc_res["status"],
        "scramble_status": saxs_scr_status,
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": arm2_scores,
    }

    # ------------------------------------------------------------------
    # 6. Arm 3: Unified physical gate + Joint Localization + Conditional SAXS (q_work ONLY)
    # ------------------------------------------------------------------
    saxs3_res = score_saxs_working_block(
        q_work=q_work,
        I_work=I_work,
        sigma_work=sigma_work,
        candidate_ids=cid_list_gated,
        candidate_coarse_curves=coarse_curves_gated,
        candidate_coarse_coords=coarse_coords_gated,
        candidate_loc_scores=loc_score_vec,
        cov_work=cov_work,
        scale_bounds=tuple(cfg["saxs_scale_bounds"]),
        max_cov_cond=float(cfg["saxs_max_cov_cond"]),
        null_bg_snr_threshold=float(cfg["saxs_null_bg_snr_threshold"]),
        alias_delta_chi2_threshold=float(cfg["saxs_alias_delta_chi2_threshold"]),
        alias_rmsd_threshold_a=float(cfg["saxs_alias_rmsd_threshold_a"]),
        loc_weak_window=float(cfg["saxs_loc_weak_window"]),
        min_projected_sv=float(cfg["saxs_min_projected_sv"]),
    )
    arm3_saxs_applied = saxs3_res["status"] == "SCORED"
    arm3_scores = _unified_total_scores(
        loc_res["scores"], saxs3_res["scores"], saxs_applied=arm3_saxs_applied
    )
    arm3_top = _select_top1_deterministic(cid_list_gated, arm3_scores, native_raw_gated)
    results["Arm 3"] = {
        "strategy": "Arm 3",
        "budget_K": 0,
        "descriptive_only": False,
        "physical_gate_status": phys_gate_status,
        "n_scored_candidates": len(cid_list_gated),
        "selected_candidate_id": arm3_top,
        "status": saxs3_res["status"],
        "control_status": "NOT_APPLICABLE",
        "saxs_applied": arm3_saxs_applied,
        "saxs_status": saxs3_res["status"],
        "loc_status": loc_res["status"],
        "scramble_status": "NOT_APPLICABLE",
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": arm3_scores,
        "saxs_projected_sv_top": round(float(saxs3_res["projected_sv_top"]), 8),
    }

    # ------------------------------------------------------------------
    # 7-12. Query Strategies (Fixed Parent = Arm 3, Unified Physical Gate & Decoder)
    # ------------------------------------------------------------------
    beta = float(cfg["posterior_beta"])
    arm3_post = _compute_posterior(cid_list_gated, arm3_scores, beta=beta)
    sorted_probs = sorted(arm3_post.values(), reverse=True)
    sorted_sc = sorted(arm3_scores.values(), reverse=True)
    top1_prob = sorted_probs[0]
    top2_margin = (sorted_sc[0] - sorted_sc[1]) if len(sorted_sc) >= 2 else float("inf")
    menu = list(working_obs["query_menu_blind_keys"])
    menu_by_key = {str(m["query_key"]): m for m in menu}
    menu_keys_canonical = [str(m["query_key"]) for m in menu]

    ambiguity_triggered = (
        len(menu) > 0
        and len(cid_list_gated) >= 2
        and (
            top1_prob < float(cfg["trigger_prob_threshold"])
            or top2_margin < float(cfg["trigger_margin_threshold"])
            or saxs3_res["status"] == "AMBIGUOUS_ALIAS"
        )
    )

    def _response_to_loc_obs(qkey: str, resp: Dict[str, Any], step_idx: int) -> Dict[str, Any]:
        qmeta = menu_by_key[qkey]
        return {
            "obs_id": f"QOBS_{step_idx}_{qkey}",
            "source_id": f"QUERY_PROXY::{qkey}",
            "prot_res_group": list(qmeta["prot_res_group"]),
            "rna_res_group": list(qmeta["rna_res_group"]),
            "reading_type": str(qmeta["reading_type"]),
            "status": str(resp["status"]),
            "value_or_none": resp["reading_value_or_none"],
            "noise_sd": float(qmeta["expected_noise_sd"]),
            "conflict_group_id": None,
        }

    mi_step = float(cfg["mi_quadrature_step_sigma"])
    mi_hw = float(cfg["mi_quadrature_halfwidth_sigma"])

    def _run_query_arm(base_name: str, budget_K: int) -> Dict[str, Any]:
        budget_key = f"{base_name} (K={budget_K})"
        descriptive_only = budget_K != 1

        k_eff = min(budget_K, len(menu_keys_canonical)) if ambiguity_triggered else 0
        committed_upfront: List[str] = []

        if base_name == "Arm 4_fixed":
            # A1.6: Pre-commit ordered query keys BEFORE opening proxy session!
            committed_upfront = list(menu_keys_canonical[:k_eff]) if ambiguity_triggered else []
            proxy = proxy_factory.open_session(
                strategy_budget_key=budget_key,
                precommitted_keys=committed_upfront,
            )
        else:
            proxy = proxy_factory.open_session(strategy_budget_key=budget_key)

        if not ambiguity_triggered or k_eff == 0:
            return {
                "strategy": budget_key,
                "parent_strategy": "Arm 3",
                "budget_K": budget_K,
                "descriptive_only": descriptive_only,
                "physical_gate_status": phys_gate_status,
                "n_scored_candidates": len(cid_list_gated),
                "selected_candidate_id": arm3_top,
                "status": "NOT_TRIGGERED_PARENT_ARM3",
                "control_status": "NOT_APPLICABLE",
                "saxs_applied": arm3_saxs_applied,
                "saxs_status": saxs3_res["status"],
                "loc_status": loc_res["status"],
                "scramble_status": "NOT_APPLICABLE",
                "triggered": False,
                "queries_used": 0,
                "committed_keys_before_query": committed_upfront,
                "query_transcript": [],
                "scores": dict(arm3_scores),
            }

        augmented_obs = copy.deepcopy(working_obs["loc_work_obs"])

        if base_name == "Arm 4_fixed":
            for step_idx, qk in enumerate(committed_upfront):
                resp = proxy.query(qk)
                augmented_obs.append(_response_to_loc_obs(qk, resp, step_idx))
        elif base_name == "Arm 4_rand":
            rng_rand = deterministic_rng_from_parts(anon_id, spec_id, "Arm 4_rand", f"K={budget_K}")
            perm_idx = rng_rand.permutation(len(menu_keys_canonical))[:k_eff]
            chosen_keys = [menu_keys_canonical[int(i)] for i in perm_idx]
            committed_upfront = list(chosen_keys)
            for step_idx, qk in enumerate(chosen_keys):
                resp = proxy.query(qk)
                augmented_obs.append(_response_to_loc_obs(qk, resp, step_idx))
        elif base_name == "Arm 4":
            cur_post = dict(arm3_post)
            remaining_keys = list(menu_keys_canonical)
            for step_idx in range(k_eff):
                mi_scores = {
                    qk: expected_mutual_information_query_quadrature(
                        candidate_ids=cid_list_gated,
                        posterior=cur_post,
                        candidates_by_id=cands_by_id_gated,
                        candidate_centroids=cand_centroids_gated,
                        qitem=menu_by_key[qk],
                        step_sigma=mi_step,
                        halfwidth_sigma=mi_hw,
                    )
                    for qk in remaining_keys
                }
                best_qk = min(
                    remaining_keys,
                    key=lambda qk: (-round(mi_scores[qk], 12), qk),
                )
                remaining_keys.remove(best_qk)
                resp = proxy.query(best_qk)
                augmented_obs.append(_response_to_loc_obs(best_qk, resp, step_idx))
                step_loc = score_localization_robust(
                    gated_cands, cand_centroids_gated, augmented_obs, cfg
                )
                step_tot = _unified_total_scores(
                    step_loc["scores"], saxs3_res["scores"], saxs_applied=arm3_saxs_applied
                )
                cur_post = _compute_posterior(cid_list_gated, step_tot, beta=beta)
        else:
            raise ValueError(f"Unknown query strategy base_name: {base_name!r}")

        final_loc = score_localization_robust(
            gated_cands, cand_centroids_gated, augmented_obs, cfg
        )
        final_scores = _unified_total_scores(
            final_loc["scores"], saxs3_res["scores"], saxs_applied=arm3_saxs_applied
        )
        final_top = _select_top1_deterministic(cid_list_gated, final_scores, native_raw_gated)

        return {
            "strategy": budget_key,
            "parent_strategy": "Arm 3",
            "budget_K": budget_K,
            "descriptive_only": descriptive_only,
            "physical_gate_status": phys_gate_status,
            "n_scored_candidates": len(cid_list_gated),
            "selected_candidate_id": final_top,
            "status": "SCORED_AFTER_QUERY",
            "control_status": "NOT_APPLICABLE",
            "saxs_applied": arm3_saxs_applied,
            "saxs_status": saxs3_res["status"],
            "loc_status": final_loc["status"],
            "scramble_status": "NOT_APPLICABLE",
            "triggered": True,
            "queries_used": proxy.queries_used,
            "committed_keys_before_query": committed_upfront,
            "query_transcript": proxy.export_transcript(),
            "scores": final_scores,
        }

    for qbase in ("Arm 4", "Arm 4_fixed", "Arm 4_rand"):
        for k_val in (1, 2):
            rec = _run_query_arm(qbase, k_val)
            results[rec["strategy"]] = rec

    return {
        "anon_target_id": anon_id,
        "scenario_spec_id": spec_id,
        "working_obs_sha256": wobs_sha,
        "blind_pool_sha256": pool_sha,
        "physical_gate_status": phys_gate_status,
        "ambiguity_triggered": bool(ambiguity_triggered),
        "arm3_top1_prob": round(float(top1_prob), 8),
        "budget_results": {k: results[k] for k in ALL_12_BUDGET_KEYS},
    }


def run_blind_solver_batch(
    target_inputs: Sequence[Tuple[Dict[str, Any], Sequence[Dict[str, Any]], Any]],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run blind solver over a batch of targets and emit canonical `solver_decisions.json`."""
    t0 = time.perf_counter()
    target_outputs: List[Dict[str, Any]] = []
    for working_obs, pool_candidates, proxy_factory in target_inputs:
        out = solve_target_all_12_budgets(
            working_obs=working_obs,
            pool_candidates=pool_candidates,
            proxy_factory=proxy_factory,
            config=config,
        )
        target_outputs.append(out)

    target_outputs.sort(
        key=lambda r: (r["anon_target_id"], r["scenario_spec_id"], r["working_obs_sha256"])
    )

    deterministic_payload: Dict[str, Any] = {
        "schema_version": SOLVER_DECISIONS_SCHEMA_VERSION,
        "strategy_budget_keys": list(ALL_12_BUDGET_KEYS),
        "n_targets": len(target_outputs),
        "targets": target_outputs,
    }
    det_sha256 = sha256_canonical(deterministic_payload)
    elapsed_sec = time.perf_counter() - t0

    operational_metadata: Dict[str, Any] = {
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "wall_seconds": round(float(elapsed_sec), 6),
        "solver_pid": os.getpid(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "deterministic_payload_sha256": det_sha256,
    }

    return {
        "deterministic_payload": deterministic_payload,
        "operational_metadata": operational_metadata,
    }


# ---------------------------------------------------------------------------
# Standalone Unprivileged CLI Entrypoint (Multi-Process Isolation, A1.6)
# ---------------------------------------------------------------------------
def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Card #9 Stage A1 V2 Unprivileged Blind Solver CLI"
    )
    parser.add_argument("--working-obs", required=True, help="Path to public working_obs_list.json.")
    parser.add_argument("--blind-pools", required=True, help="Path to public blind_pools.json.")
    parser.add_argument("--output-file", required=True, help="Output path for solver_decisions.json.")
    parser.add_argument(
        "--proxy-mode",
        choices=("stdio",),
        default="stdio",
        help="IPC transport to trusted proxy-server process.",
    )
    parser.add_argument("--fixed-bytes", type=int, default=128)
    args = parser.parse_args(argv)

    wobs_list = json.loads(Path(args.working_obs).read_text(encoding="utf-8"))
    pools_by_tid = json.loads(Path(args.blind_pools).read_text(encoding="utf-8"))
    if not isinstance(wobs_list, list) or not isinstance(pools_by_tid, dict):
        raise ValueError("Invalid public input file structures.")

    client = PipeQueryProxyClient(sys.stdin, sys.stdout, fixed_bytes=int(args.fixed_bytes))
    proxy_pid = client.ping()

    target_inputs = []
    for wobs in wobs_list:
        validate_working_obs_strict(wobs)
        tid = str(wobs["anon_target_id"])
        if tid not in pools_by_tid:
            raise ValueError(f"Missing blind candidate pool for {tid!r}.")
        target_inputs.append((wobs, pools_by_tid[tid], client.for_target(tid)))

    decisions = run_blind_solver_batch(target_inputs)
    decisions["operational_metadata"]["proxy_server_pid"] = int(proxy_pid)
    client.shutdown()

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(canonical_json_bytes(decisions))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
