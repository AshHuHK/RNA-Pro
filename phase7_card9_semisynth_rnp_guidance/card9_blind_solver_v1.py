"""Phase 7 Card #9 (Stage A1) — Blind Fixed-Pool Reranking Solver (9 Strategies / 12 Budget Results).

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation of ALL 9 strategies
producing 12 distinct budget results:
  Non-query (6):
    - `Arm 0`  : Native Top-1 + deterministic tie-break
    - `Arm 0p` : Descriptive-only fixed physical sanity filter + native + deterministic tie-break
    - `Arm 1`  : Outlier-robust sparse interface localization ONLY
                 (separates opportunity vs dropout [never negative evidence],
                 contaminated-mixture false-positive robustness, duplicate-source
                 deduplication, conflict quarantine, equivalent-copy permutation invariance)
    - `Arm 1c` : Working-side legal scrambled localization control (explicit legality gate)
    - `Arm 2`  : Localization + working-side legal scrambled SAXS control (explicit legality gate)
    - `Arm 3`  : Joint Localization + Conditional X-ray SAXS strictly on `q_work`
  Query (3 strategies x {K=1 primary, K=2 secondary descriptive} = 6):
    - `Arm 4 (K=1)`, `Arm 4 (K=2)`           : Active expected-MI selector (parent = Arm 3)
    - `Arm 4_fixed (K=1)`, `Arm 4_fixed (K=2)`: Upfront non-adaptive fixed selector (parent = Arm 3)
    - `Arm 4_rand (K=1)`, `Arm 4_rand (K=2)`  : Deterministic seeded-random selector (parent = Arm 3)

Outputs canonical `solver_decisions.json` separating `deterministic_payload` from
`operational_metadata`.
"""

from __future__ import annotations

import copy
import datetime
import math
import platform
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy

from card9_oracle_and_ipc_v1 import (
    SealedQueryProxyFactory,
    deterministic_rng_from_parts,
    sha256_canonical,
    validate_working_obs_strict,
)
from card9_saxs_physics_v1 import (
    compute_inference_coarse_debye,
    estimate_rg_working_block,
    score_saxs_working_block,
)

SOLVER_DECISIONS_SCHEMA_VERSION = "card9_solver_decisions_v1"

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
}


# ---------------------------------------------------------------------------
# Candidate Geometry & Equivalent-Copy Distance Helpers
# ---------------------------------------------------------------------------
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
def _robust_single_obs_ll(dist_a: float, obs_val: float, noise_sd: float, fp_eps: float, cap_sigma: float) -> float:
    """Bounded contaminated-normal log-likelihood bonus in [0, B_max].

    Gross outliers/false positives saturate smoothly at 0.0 instead of diverging to -inf.
    """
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
    """Score candidate pool using outlier-robust sparse interface localization.

    Properties guaranteed:
      1. Opportunity vs dropout: `EMPTY`/`UNAVAILABLE` contribute EXACTLY 0.0 (never negative evidence).
      2. Duplicate-source deduplication: multiple entries sharing (source_id, prot_group, rna_group,
         reading_type) collapse to a single deduplicated observation (zero double voting).
      3. Mutually exclusive conflicts: contradictory same-pair OK readings OR unresolvable
         `conflict_group_id` groups are quarantined (weight 0.0, flagged in metadata).
      4. Outlier/false-positive contamination: bounded contaminated-mixture likelihood.
      5. Equivalent-copy permutation invariance: exact sorted-logsumexp over candidate
         `equiv_permutations`.
    """
    cid_list = [str(c["candidate_id"]) for c in candidates]
    fp_eps = float(config["loc_fp_epsilon"])
    cap_sigma = float(config["loc_outlier_cap_sigma"])
    conflict_tol = float(config["loc_conflict_tol_a"])
    cg_err_sigma = float(config["loc_conflict_group_max_min_err_sigma"])

    # Step 1: Filter strictly active OK observations; dropouts contribute ZERO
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

    # Step 2: Deduplicate duplicate sources -> key = (source_id, sorted prot_group, sorted rna_group, reading_type)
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
        # If same source contradicts itself beyond tolerance, flag conflict inside bucket
        if (vals[-1] - vals[0]) > conflict_tol:
            continue
        med_val = float(np.median(vals))
        med_sd = float(np.median(sds))
        cgs = sorted({str(r["conflict_group_id"]) for r in bucket if r["conflict_group_id"] is not None})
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

    # Step 3: Conflict detection & quarantine
    quarantined_indices: set = set()
    # 3a. Same residue-pair numeric contradiction across different sources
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

    # 3b. Explicit mutually exclusive `conflict_group_id` check across candidate pool
    by_cg: Dict[str, List[int]] = {}
    for idx, obs in enumerate(dedup_obs):
        cg = obs["conflict_group_id"]
        if cg is not None:
            by_cg.setdefault(cg, []).append(idx)

    for cg_id, idxs in by_cg.items():
        if len(idxs) < 2:
            continue
        # Check whether ANY candidate (under ANY equivalent-copy permutation) jointly
        # satisfies all restraints in this conflict group within cg_err_sigma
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

    # Step 4: Score every candidate with exact equivalent-copy permutation invariance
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
        # Symmetric average in log-probability space -> exact copy-permutation invariance
        raw_scores[cid] = _logsumexp_sorted(perm_totals) - math.log(float(len(perm_totals)))

    # Shift relative to max so top loc score is 0.0 (preserves exact differences)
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
# Working-Side Legal Scrambled Controls (`Arm 1c` and `Arm 2`)
# ---------------------------------------------------------------------------
def build_legal_scrambled_loc_obs(
    anon_target_id: str,
    scenario_spec_id: str,
    loc_work_obs: Sequence[Dict[str, Any]],
    candidates: Sequence[Dict[str, Any]],
    candidate_centroids: Dict[str, Dict[str, np.ndarray]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Construct working-side legal scrambled localization control (`Arm 1c`).

    Matches exact count, OK/EMPTY/UNAVAILABLE missingness, and residue-group
    cardinality while enforcing a fixed-point-free derangement of active residue
    pairs strictly among working pool residues. Fails closed with
    `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` if no legal derangement exists.
    """
    active_obs = [r for r in loc_work_obs if r["status"] == "OK"]
    if not active_obs:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []

    # Collect available protein and RNA residue IDs from candidate pool
    ref_atoms = candidates[0]["atoms"]
    prot_pool = sorted({f"{a['chain_id']}:{int(a['res_id'])}" for a in ref_atoms if str(a["chain_type"]).lower() == "protein"})
    rna_pool = sorted({f"{a['chain_id']}:{int(a['res_id'])}" for a in ref_atoms if str(a["chain_type"]).lower() == "rna"})
    if len(prot_pool) < 2 or len(rna_pool) < 2:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []

    rng = deterministic_rng_from_parts(anon_target_id, scenario_spec_id, "Arm 1c", "LOC_SCRAMBLE")

    # Attempt to find a legal fixed-point-free permutation of protein/RNA residue labels
    for _attempt in range(32):
        prot_perm = dict(zip(prot_pool, list(rng.permutation(prot_pool))))
        rna_perm = dict(zip(rna_pool, list(rng.permutation(rna_pool))))
        scrambled: List[Dict[str, Any]] = []
        all_displaced = True
        for rec in loc_work_obs:
            new_rec = copy.deepcopy(rec)
            new_p = sorted({prot_perm.get(r, r) for r in rec["prot_res_group"]})
            new_r = sorted({rna_perm.get(r, r) for r in rec["rna_res_group"]})
            if len(new_p) != len(rec["prot_res_group"]) or len(new_r) != len(rec["rna_res_group"]):
                all_displaced = False
                break
            if rec["status"] == "OK":
                orig_pair = (tuple(sorted(rec["prot_res_group"])), tuple(sorted(rec["rna_res_group"])))
                new_pair = (tuple(new_p), tuple(new_r))
                if orig_pair == new_pair:
                    all_displaced = False
                    break
            new_rec["prot_res_group"] = new_p
            new_rec["rna_res_group"] = new_r
            scrambled.append(new_rec)
        if all_displaced:
            # Verify all scrambled residue IDs exist in every candidate
            valid_everywhere = True
            for cand in candidates:
                cents = candidate_centroids[str(cand["candidate_id"])]
                for rec in scrambled:
                    if rec["status"] != "OK":
                        continue
                    for r in rec["prot_res_group"] + rec["rna_res_group"]:
                        if r not in cents:
                            valid_everywhere = False
                            break
                    if not valid_everywhere:
                        break
                if not valid_everywhere:
                    break
            if valid_everywhere:
                return "LEGAL_SCRAMBLE", scrambled

    return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", []


def build_legal_scrambled_saxs_curve(
    anon_target_id: str,
    scenario_spec_id: str,
    q_work: np.ndarray,
    I_work: np.ndarray,
    sigma_work: np.ndarray,
) -> Tuple[str, Optional[np.ndarray]]:
    """Construct working-side legal scrambled SAXS curve (`Arm 2`).

    Preserves q_work, intensity scale, noise level, and low-q working-block Rg
    compatibility while deterministically scrambling mid/high-q shape residuals
    orthogonal to the Guinier envelope. Fails closed with
    `UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE` if impossible (e.g., pure background,
    non-finite input, or insufficient shape points).
    """
    q = np.asarray(q_work, dtype=np.float64)
    y = np.asarray(I_work, dtype=np.float64)
    sig = np.asarray(sigma_work, dtype=np.float64)
    if q.ndim != 1 or y.shape != q.shape or sig.shape != q.shape:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(y)) and np.all(np.isfinite(sig)) and np.all(sig > 0.0)):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
    if q.size < 12:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    rg_orig = estimate_rg_working_block(q, y, sig)
    if rg_orig is None or not math.isfinite(rg_orig) or rg_orig <= 1.0:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    # Fit smooth Rg-compatible Guinier envelope I_guin(q) = I0 * exp(-q^2 Rg^2 / 3) + b0 on q_work ONLY
    basis = np.exp(-((q ** 2) * (rg_orig ** 2)) / 3.0)
    design = np.column_stack([basis, np.ones_like(q)])
    w = 1.0 / sig
    coef, _, _, _ = np.linalg.lstsq(design * w[:, None], y * w, rcond=None)
    I0_hat, b0_hat = float(coef[0]), float(coef[1])
    if I0_hat <= 0.0 or not math.isfinite(I0_hat):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None
    env = I0_hat * basis + b0_hat
    resid = y - env

    # Preserve low-q Guinier zone (q * Rg <= 1.25), scramble mid/high-q shape residual
    low_mask = (q * rg_orig) <= 1.25
    mid_idx = np.where(~low_mask)[0]
    if mid_idx.size < 6:
        # Keep first 4 low-q points and scramble remainder if molecule is very small
        mid_idx = np.arange(min(4, q.size // 3), q.size)
    if mid_idx.size < 6:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    mid_resid = resid[mid_idx]
    mid_norm = float(np.linalg.norm(mid_resid))
    if mid_norm <= 1e-12:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    rng = deterministic_rng_from_parts(anon_target_id, scenario_spec_id, "Arm 2", "SAXS_SCRAMBLE")
    best_scr: Optional[np.ndarray] = None
    best_abs_corr = 2.0

    for _attempt in range(24):
        perm = rng.permutation(mid_idx.size)
        # Random sign flip + permutation of whitened mid/high-q shape residuals
        signs = rng.choice(np.array([-1.0, 1.0]), size=mid_idx.size)
        cand_mid = mid_resid[perm] * signs
        # Check decorrelation from original residual
        r0 = mid_resid - np.mean(mid_resid)
        r1 = cand_mid - np.mean(cand_mid)
        denom = float(np.linalg.norm(r0) * np.linalg.norm(r1))
        corr = abs(float(r0 @ r1) / denom) if denom > 1e-15 else 1.0
        if corr < best_abs_corr:
            best_abs_corr = corr
            y_scr = y.copy()
            y_scr[mid_idx] = env[mid_idx] + cand_mid
            best_scr = y_scr
        if best_abs_corr < 0.35:
            break

    if best_scr is None or best_abs_corr >= 0.70:
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    rg_scr = estimate_rg_working_block(q, best_scr, sig)
    if rg_scr is None or abs(rg_scr - rg_orig) > max(2.5, 0.20 * rg_orig):
        return "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", None

    return "LEGAL_SCRAMBLE", best_scr


# ---------------------------------------------------------------------------
# Unified Decoder & Exact Deterministic Expected Mutual Information Selector
# ---------------------------------------------------------------------------
def _normalize_native_scores(candidates: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    vals = [float(c["native_score"]) for c in candidates]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {str(c["candidate_id"]): 0.0 for c in candidates}
    return {str(c["candidate_id"]): float((float(c["native_score"]) - lo) / span) for c in candidates}


def _select_top1_deterministic(
    candidate_ids: Sequence[str],
    total_scores: Dict[str, float],
    native_scores: Dict[str, float],
) -> str:
    """Select Top-1 candidate with deterministic canonical tie-break."""
    return min(
        candidate_ids,
        key=lambda cid: (-round(float(total_scores[cid]), 12), -round(float(native_scores[cid]), 12), str(cid)),
    )


def _compute_posterior(
    candidate_ids: Sequence[str],
    total_scores: Dict[str, float],
    beta: float,
) -> Dict[str, float]:
    scaled = [float(beta) * float(total_scores[cid]) for cid in candidate_ids]
    lse = _logsumexp_sorted(scaled)
    return {cid: float(math.exp(float(beta) * float(total_scores[cid]) - lse)) for cid in candidate_ids}


def _expected_mutual_information_query(
    candidate_ids: Sequence[str],
    posterior: Dict[str, float],
    candidates_by_id: Dict[str, Dict[str, Any]],
    candidate_centroids: Dict[str, Dict[str, np.ndarray]],
    qitem: Dict[str, Any],
    n_grid: int = 61,
) -> float:
    """Deterministic quadrature expected Shannon mutual information I(C; Y_qkey | D).

    Computes H(Y) - H(Y | C) where Y | C=k ~ N(mu_k, sigma^2) using candidate
    distance predictions under equivalent-copy symmetry. Zero RNG, 100% deterministic.
    """
    sigma = float(qitem["expected_noise_sd"])
    prot_g = qitem["prot_res_group"]
    rna_g = qitem["rna_res_group"]

    # For each candidate, build uniform mixture over its equivalent copy permutations
    comp_weights: List[float] = []
    comp_means: List[float] = []
    for cid in candidate_ids:
        pk = float(posterior[cid])
        if pk <= 1e-15:
            continue
        cand = candidates_by_id[cid]
        perms = cand.get("equiv_permutations") or [{}]
        cents = candidate_centroids[cid]
        w_each = pk / float(len(perms))
        for perm in perms:
            d = compute_pair_group_distance(cents, prot_g, rna_g, perm_map=perm)
            comp_weights.append(w_each)
            comp_means.append(d)

    if len(comp_means) <= 1:
        return 0.0

    w_arr = np.asarray(comp_weights, dtype=np.float64)
    w_arr /= float(np.sum(w_arr))
    mu_arr = np.asarray(comp_means, dtype=np.float64)

    y_min = float(np.min(mu_arr)) - 4.0 * sigma
    y_max = float(np.max(mu_arr)) + 4.0 * sigma
    if (y_max - y_min) <= 1e-12:
        return 0.0
    grid = np.linspace(y_min, y_max, n_grid, dtype=np.float64)
    dy = float(grid[1] - grid[0])

    # Evaluate Gaussian mixture density p(y) on deterministic grid
    norm_const = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
    diff = (grid[:, None] - mu_arr[None, :]) / sigma
    pdf_mat = norm_const * np.exp(-0.5 * diff * diff)
    py = pdf_mat @ w_arr
    py_safe = np.maximum(py, 1e-300)
    # Trapezoidal integration of -p(y) log p(y)
    integrand = -py * np.log(py_safe)
    h_y = float(np.trapz(integrand, dx=dy))
    h_y_given_c = 0.5 * math.log(2.0 * math.pi * math.e * (sigma ** 2))
    return max(0.0, h_y - h_y_given_c)


# ---------------------------------------------------------------------------
# Main Blind Solver Entry Point (All 9 Strategies / 12 Budget Results)
# ---------------------------------------------------------------------------
def solve_target_all_12_budgets(
    working_obs: Dict[str, Any],
    pool_candidates: Sequence[Dict[str, Any]],
    proxy_factory: SealedQueryProxyFactory,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all 9 strategies / 12 budget results strictly on public `working_obs` + RAW pool.

    Enforces:
      - Strict schema validation (`validate_working_obs_strict`),
      - Zero access to sealed oracle bundle / `q_hold` / unqueried responses,
      - Independent `SealedQueryProxy` session per `(strategy, K)`.
    """
    validate_working_obs_strict(working_obs)
    if len(pool_candidates) == 0:
        raise ValueError("pool_candidates must be non-empty.")

    cfg = dict(DEFAULT_SOLVER_CONFIG)
    if config:
        cfg.update(config)

    anon_id = str(working_obs["anon_target_id"])
    spec_id = str(working_obs["scenario_spec_id"])

    # Canonical candidate ordering by candidate_id for full determinism
    sorted_cands = sorted(pool_candidates, key=lambda c: str(c["candidate_id"]))
    cid_list = [str(c["candidate_id"]) for c in sorted_cands]
    if len(set(cid_list)) != len(cid_list):
        raise ValueError("Duplicate candidate_id in pool_candidates.")
    cands_by_id = {str(c["candidate_id"]): c for c in sorted_cands}
    native_raw = {str(c["candidate_id"]): float(c["native_score"]) for c in sorted_cands}
    native_norm = _normalize_native_scores(sorted_cands)

    # Precompute residue centroids & inference-side coarse Debye curves on q_work ONLY
    q_work = np.asarray(working_obs["q_work_grid"], dtype=np.float64)
    I_work = np.asarray(working_obs["I_work"], dtype=np.float64)
    sigma_work = np.asarray(working_obs["sigma_work"], dtype=np.float64)
    cov_work = (
        np.asarray(working_obs["cov_work_optional"], dtype=np.float64)
        if working_obs["cov_work_optional"] is not None
        else None
    )

    cand_centroids: Dict[str, Dict[str, np.ndarray]] = {}
    coarse_curves: List[np.ndarray] = []
    coarse_coords: List[np.ndarray] = []
    for cand in sorted_cands:
        cid = str(cand["candidate_id"])
        cand_centroids[cid] = _build_candidate_residue_centroids(cand["atoms"])
        c_curve, c_coords = compute_inference_coarse_debye(cand["atoms"], q_work)
        coarse_curves.append(c_curve)
        coarse_coords.append(c_coords)

    w_nat = float(cfg["w_native"])
    w_loc = float(cfg["w_loc"])
    w_saxs = float(cfg["w_saxs"])

    def _unified_total_scores(
        loc_scores: Dict[str, float],
        saxs_scores: Dict[str, float],
        saxs_applied: bool,
    ) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for cid in cid_list:
            s = w_nat * native_norm[cid] + w_loc * float(loc_scores[cid])
            if saxs_applied:
                s += w_saxs * float(saxs_scores[cid])
            out[cid] = round(float(s), 10)
        return out

    results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Arm 0: Native Top-1
    # ------------------------------------------------------------------
    arm0_top = _select_top1_deterministic(cid_list, native_raw, native_raw)
    results["Arm 0"] = {
        "strategy": "Arm 0",
        "budget_K": 0,
        "descriptive_only": False,
        "selected_candidate_id": arm0_top,
        "status": "SCORED",
        "saxs_applied": False,
        "saxs_status": "NOT_USED",
        "loc_status": "NOT_USED",
        "scramble_status": "NOT_APPLICABLE",
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": {cid: round(native_raw[cid], 10) for cid in cid_list},
    }

    # ------------------------------------------------------------------
    # 2. Arm 0p: Descriptive-only physical sanity filter + native
    # ------------------------------------------------------------------
    phys_cids = [str(c["candidate_id"]) for c in sorted_cands if bool(c.get("physical_pass", True))]
    if not phys_cids:
        phys_cids = list(cid_list)
        arm0p_status = "FILTER_EMPTY_FALLBACK_NATIVE"
    else:
        arm0p_status = "SCORED"
    arm0p_top = _select_top1_deterministic(phys_cids, native_raw, native_raw)
    results["Arm 0p"] = {
        "strategy": "Arm 0p",
        "budget_K": 0,
        "descriptive_only": True,
        "selected_candidate_id": arm0p_top,
        "status": arm0p_status,
        "saxs_applied": False,
        "saxs_status": "NOT_USED",
        "loc_status": "NOT_USED",
        "scramble_status": "NOT_APPLICABLE",
        "triggered": False,
        "queries_used": 0,
        "query_transcript": [],
        "scores": {cid: round(native_raw[cid], 10) for cid in cid_list},
    }

    # ------------------------------------------------------------------
    # 3. Arm 1: Outlier-robust sparse interface localization ONLY
    # ------------------------------------------------------------------
    loc_res = score_localization_robust(sorted_cands, cand_centroids, working_obs["loc_work_obs"], cfg)
    zero_saxs = {cid: 0.0 for cid in cid_list}
    arm1_scores = _unified_total_scores(loc_res["scores"], zero_saxs, saxs_applied=False)
    arm1_top = _select_top1_deterministic(cid_list, arm1_scores, native_raw)
    results["Arm 1"] = {
        "strategy": "Arm 1",
        "budget_K": 0,
        "descriptive_only": False,
        "selected_candidate_id": arm1_top,
        "status": loc_res["status"],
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
    # 4. Arm 1c: Working-side legal scrambled localization control
    # ------------------------------------------------------------------
    loc_scr_status, loc_scr_obs = build_legal_scrambled_loc_obs(
        anon_id, spec_id, working_obs["loc_work_obs"], sorted_cands, cand_centroids
    )
    if loc_scr_status == "LEGAL_SCRAMBLE":
        loc1c_res = score_localization_robust(sorted_cands, cand_centroids, loc_scr_obs, cfg)
        arm1c_scores = _unified_total_scores(loc1c_res["scores"], zero_saxs, saxs_applied=False)
        arm1c_top = _select_top1_deterministic(cid_list, arm1c_scores, native_raw)
        arm1c_status = loc1c_res["status"]
    else:
        arm1c_scores = _unified_total_scores(zero_saxs, zero_saxs, saxs_applied=False)
        arm1c_top = _select_top1_deterministic(cid_list, arm1c_scores, native_raw)
        arm1c_status = "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"
    results["Arm 1c"] = {
        "strategy": "Arm 1c",
        "budget_K": 0,
        "descriptive_only": False,
        "selected_candidate_id": arm1c_top,
        "status": arm1c_status,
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
    # 5. Arm 2: Localization + working-side legal scrambled SAXS control
    # ------------------------------------------------------------------
    saxs_scr_status, I_work_scr = build_legal_scrambled_saxs_curve(
        anon_id, spec_id, q_work, I_work, sigma_work
    )
    loc_score_vec = [float(loc_res["scores"][cid]) for cid in cid_list]
    if saxs_scr_status == "LEGAL_SCRAMBLE" and I_work_scr is not None:
        saxs2_res = score_saxs_working_block(
            q_work=q_work,
            I_work=I_work_scr,
            sigma_work=sigma_work,
            candidate_ids=cid_list,
            candidate_coarse_curves=coarse_curves,
            candidate_coarse_coords=coarse_coords,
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
        arm2_scores = _unified_total_scores(loc_res["scores"], saxs2_res["scores"], saxs_applied=arm2_saxs_applied)
        arm2_status = saxs2_res["status"]
    else:
        arm2_saxs_applied = False
        arm2_scores = _unified_total_scores(loc_res["scores"], zero_saxs, saxs_applied=False)
        arm2_status = "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE"
    arm2_top = _select_top1_deterministic(cid_list, arm2_scores, native_raw)
    results["Arm 2"] = {
        "strategy": "Arm 2",
        "budget_K": 0,
        "descriptive_only": False,
        "selected_candidate_id": arm2_top,
        "status": arm2_status,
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
    # 6. Arm 3: Joint Localization + Conditional SAXS strictly on q_work
    # ------------------------------------------------------------------
    saxs3_res = score_saxs_working_block(
        q_work=q_work,
        I_work=I_work,
        sigma_work=sigma_work,
        candidate_ids=cid_list,
        candidate_coarse_curves=coarse_curves,
        candidate_coarse_coords=coarse_coords,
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
    arm3_scores = _unified_total_scores(loc_res["scores"], saxs3_res["scores"], saxs_applied=arm3_saxs_applied)
    arm3_top = _select_top1_deterministic(cid_list, arm3_scores, native_raw)
    results["Arm 3"] = {
        "strategy": "Arm 3",
        "budget_K": 0,
        "descriptive_only": False,
        "selected_candidate_id": arm3_top,
        "status": saxs3_res["status"],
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
    # 7-12. Query Strategies (Fixed Parent = Arm 3, Unified Decoder)
    # ------------------------------------------------------------------
    beta = float(cfg["posterior_beta"])
    arm3_post = _compute_posterior(cid_list, arm3_scores, beta=beta)
    sorted_probs = sorted(arm3_post.values(), reverse=True)
    sorted_sc = sorted(arm3_scores.values(), reverse=True)
    top1_prob = sorted_probs[0]
    top2_margin = (sorted_sc[0] - sorted_sc[1]) if len(sorted_sc) >= 2 else float("inf")
    menu = list(working_obs["query_menu_blind_keys"])
    menu_by_key = {str(m["query_key"]): m for m in menu}
    menu_keys_canonical = [str(m["query_key"]) for m in menu]

    ambiguity_triggered = (
        len(menu) > 0
        and len(cid_list) >= 2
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

    def _run_query_arm(base_name: str, budget_K: int) -> Dict[str, Any]:
        budget_key = f"{base_name} (K={budget_K})"
        descriptive_only = budget_K != 1  # K=1 is SOLE primary Gate 4 budget; K=2 secondary descriptive
        proxy = proxy_factory.open_session(strategy_budget_key=budget_key, quota_K=budget_K)

        if not ambiguity_triggered or budget_K == 0:
            return {
                "strategy": budget_key,
                "parent_strategy": "Arm 3",
                "budget_K": budget_K,
                "descriptive_only": descriptive_only,
                "selected_candidate_id": arm3_top,
                "status": "NOT_TRIGGERED_PARENT_ARM3",
                "saxs_applied": arm3_saxs_applied,
                "saxs_status": saxs3_res["status"],
                "loc_status": loc_res["status"],
                "scramble_status": "NOT_APPLICABLE",
                "triggered": False,
                "queries_used": 0,
                "committed_keys_before_query": [],
                "query_transcript": [],
                "scores": dict(arm3_scores),
            }

        k_eff = min(budget_K, len(menu_keys_canonical))
        augmented_obs = copy.deepcopy(working_obs["loc_work_obs"])
        committed_upfront: List[str] = []

        if base_name == "Arm 4_fixed":
            # Strictly non-adaptive: commit ordered query keys upfront BEFORE seeing any response
            committed_upfront = list(menu_keys_canonical[:k_eff])
            for step_idx, qk in enumerate(committed_upfront):
                resp = proxy.query(qk)
                augmented_obs.append(_response_to_loc_obs(qk, resp, step_idx))
        elif base_name == "Arm 4_rand":
            # Deterministic seeded random selection without replacement
            rng_rand = deterministic_rng_from_parts(anon_id, spec_id, "Arm 4_rand", f"K={budget_K}")
            perm_idx = rng_rand.permutation(len(menu_keys_canonical))[:k_eff]
            chosen_keys = [menu_keys_canonical[int(i)] for i in perm_idx]
            committed_upfront = list(chosen_keys)
            for step_idx, qk in enumerate(chosen_keys):
                resp = proxy.query(qk)
                augmented_obs.append(_response_to_loc_obs(qk, resp, step_idx))
        elif base_name == "Arm 4":
            # Active expected-disambiguation selector: step 2 may depend on delivered answer #1
            cur_post = dict(arm3_post)
            remaining_keys = list(menu_keys_canonical)
            for step_idx in range(k_eff):
                mi_scores = {
                    qk: _expected_mutual_information_query(
                        candidate_ids=cid_list,
                        posterior=cur_post,
                        candidates_by_id=cands_by_id,
                        candidate_centroids=cand_centroids,
                        qitem=menu_by_key[qk],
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
                # Update posterior via unified decoder for any subsequent adaptive step
                step_loc = score_localization_robust(sorted_cands, cand_centroids, augmented_obs, cfg)
                step_tot = _unified_total_scores(step_loc["scores"], saxs3_res["scores"], saxs_applied=arm3_saxs_applied)
                cur_post = _compute_posterior(cid_list, step_tot, beta=beta)
        else:
            raise ValueError(f"Unknown query strategy base_name: {base_name!r}")

        final_loc = score_localization_robust(sorted_cands, cand_centroids, augmented_obs, cfg)
        final_scores = _unified_total_scores(final_loc["scores"], saxs3_res["scores"], saxs_applied=arm3_saxs_applied)
        final_top = _select_top1_deterministic(cid_list, final_scores, native_raw)

        return {
            "strategy": budget_key,
            "parent_strategy": "Arm 3",
            "budget_K": budget_K,
            "descriptive_only": descriptive_only,
            "selected_candidate_id": final_top,
            "status": "SCORED_AFTER_QUERY",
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
        "working_obs_sha256": sha256_canonical(working_obs),
        "ambiguity_triggered": bool(ambiguity_triggered),
        "arm3_top1_prob": round(float(top1_prob), 8),
        "budget_results": {k: results[k] for k in ALL_12_BUDGET_KEYS},
    }


def run_blind_solver_batch(
    target_inputs: Sequence[Tuple[Dict[str, Any], Sequence[Dict[str, Any]], SealedQueryProxyFactory]],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run blind solver over a batch of targets and emit canonical `solver_decisions.json`.

    Cleanly separates `deterministic_payload` (bit-exact reproducible across cold starts)
    from `operational_metadata` (timestamps, runtime, environment versions).
    """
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

    # Canonical sort by (anon_target_id, scenario_spec_id, working_obs_sha256)
    target_outputs.sort(key=lambda r: (r["anon_target_id"], r["scenario_spec_id"], r["working_obs_sha256"]))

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
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "deterministic_payload_sha256": det_sha256,
    }

    return {
        "deterministic_payload": deterministic_payload,
        "operational_metadata": operational_metadata,
    }
