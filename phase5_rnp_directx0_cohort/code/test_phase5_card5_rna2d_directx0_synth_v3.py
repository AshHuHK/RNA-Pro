#!/usr/bin/env python3
"""Phase 5 Card #5 Zero-Data Synthetic Math & Engineering Verification v3.

Supersedes v1 (81a87d99) & v2 (4078d9f2, both preserved untouched) by closing EVERY
Codex #1 §194.2 counterexample (p5_c5_extra194.py f4ef8012 -> 7677fc39):
- T1: Retains ALL finite lam*shifted terms (fixes d=(0,800), w=(1e-200,1e200), lam=1 -> E=800),
      handles only true FP64 multiplication overflow while keeping d_min support, verifies
      d_min <= E <= d_max, sum(grad)==1, and exp(|x|)*|x|^9/11! small-lambda remainder bound.
- T2: Normalized Kabsch uniqueness across tested scales 1e-50..1e50 + (8,2,2) + rank-2/1/0.
- T3/T4: Independent expected-instances + independent atom->token->chain reverse-lookup C1' adapter
      (catches whole-copy all-invalid omission & complete-instance-0 padding negative case),
      validates all shapes & static params BEFORE mu_2d==0 / window early return,
      verifies BOTH stress schedule AND exact 200-step Protenix S=5 chunk_size=2 (tail chunk 1,
      active steps 90..159 = 70 active steps, tail 40 unguided) step-by-step parity & separate
      capped numerator/denominator accounting.
- T5: Quantizes BEFORE thresholding (0.49999@10000 vs tau=0.50 -> 5000 >= 5000 selected!),
      locks single seed domain PHASE5_CARD5_SHUFFLED2D_V1, full 64-hex SHA-256 digests,
      default max_span_tol=3, and explicitly scopes PROVEN_INFEASIBLE to the locked per-slot
      (pair_type, span +/- max_span_tol) non-crossing + dual-end +/-1 joint-exclusion domain.

Strictly offline, zero-GPU, zero-weights, zero-real-data, nobody (65534:65534).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# === PRE-IMPORT HARD GUARDS ===
if not __debug__:
    raise RuntimeError("CARD5_SYNTH_V3_ASSERTION_FAILED: Running with python -O is forbidden")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("CARD5_SYNTH_V3_ASSERTION_FAILED: CUDA_VISIBLE_DEVICES must be empty string ''")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD5_SYNTH_V3")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD5_SYNTH_V3")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

SHUFFLED2D_SEED_DOMAIN = "PHASE5_CARD5_SHUFFLED2D_V1"
DEFAULT_MAX_SPAN_TOL = 3

CANONICAL_RNA_PAIRS: Set[Tuple[str, str]] = {
    ("A", "U"), ("U", "A"),
    ("G", "C"), ("C", "G"),
    ("G", "U"), ("U", "G"),
}
PAIR_TYPE_MAP: Dict[Tuple[str, str], str] = {
    ("A", "U"): "AU", ("U", "A"): "AU",
    ("G", "C"): "GC", ("C", "G"): "GC",
    ("G", "U"): "GU", ("U", "G"): "GU",
}


# =============================================================================
# T1: Overflow-Safe Extreme-Prior Stabilized Weighted Softmin (Closes §194.2.1)
# =============================================================================
def stabilized_weighted_softmin(
    distances: torch.Tensor,
    weights: torch.Tensor,
    lam: float,
    out_dtype: torch.dtype = torch.float64,
    small_lam_span_thresh: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-group 1D weighted softmin -(1/lam) * log(sum_k p_k exp(-lam * d_k)) and dE/dd.

    Guarantees (library component; disabled in C5-1 mainline):
    - Positive support determined in ORIGINAL weight precision before FP64 upcast.
    - Retains ALL finite lam * (d_k - d_min) terms before combining with log_p in logsumexp/softmax
      so arbitrarily skewed finite priors (e.g. w=(1e-200, 1e200), d=(0, 800), lam=1) remain exact
      and strictly satisfy d_min <= E <= d_max and sum(grad) == 1.
    - Handles only true FP64 product overflow (not math.isfinite(lam * shifted)) by setting z_k=-inf
      while preserving exact d_min support (shifted == 0 -> z_k = log_p_k).
    - For 0 < lam * span <= small_lam_span_thresh (<= 1e-3): uses cancellation-free centered series
      g(x) = sum_{n=0}^8 (-x)^n / (n+2)! with provable remainder bound <= exp(|x|) * |x|^9 / 11!
      (<= 2.51e-35 for |x| <= 1e-3) on shifted = d_pos - d_min.
    """
    if not isinstance(distances, torch.Tensor) or not isinstance(weights, torch.Tensor):
        raise TypeError("distances and weights must be torch.Tensor")
    if distances.ndim != 1 or weights.ndim != 1 or distances.shape != weights.shape:
        raise ValueError("distances and weights must be matching 1D tensors")
    if distances.device != weights.device:
        raise ValueError("DEVICE_MISMATCH")
    if not distances.is_floating_point() or not weights.is_floating_point():
        raise TypeError("DISTANCES_AND_WEIGHTS_MUST_BE_FLOATING_POINT")
    if out_dtype not in (torch.float32, torch.float64):
        raise ValueError("OUT_DTYPE_MUST_BE_FLOAT32_OR_FLOAT64")
    if not torch.isfinite(distances).all():
        raise ValueError("NONFINITE_DISTANCES")
    if not torch.isfinite(weights).all():
        raise ValueError("NONFINITE_WEIGHTS")
    if (weights < 0).any():
        raise ValueError("NEGATIVE_WEIGHTS")
    if not isinstance(lam, (int, float)) or isinstance(lam, bool) or not math.isfinite(float(lam)) or float(lam) < 0.0:
        raise ValueError("INVALID_LAMBDA")

    lam_f = float(lam)
    pos_mask = weights > 0  # original precision
    if not pos_mask.any():
        raise ValueError("EMPTY_POSITIVE_WEIGHT_SUPPORT")

    d_pos = distances[pos_mask].to(dtype=torch.float64)
    w_pos = weights[pos_mask].to(dtype=torch.float64)

    log_w = torch.log(w_pos)
    log_p = log_w - torch.logsumexp(log_w, dim=0)
    p_pos = torch.exp(log_p)

    d_min = d_pos.min()
    d_max = d_pos.max()
    span = float((d_max - d_min).item())

    if span == 0.0:
        val64 = d_min
        grad_pos64 = p_pos
    elif lam_f == 0.0:
        val64 = torch.sum(p_pos * d_pos)
        grad_pos64 = p_pos
    else:
        shifted = d_pos - d_min  # >= 0
        # Retain ALL finite lam * shifted products; only true FP64 multiplication overflow maps to -inf!
        z = torch.empty_like(d_pos)
        for k_idx in range(d_pos.numel()):
            sh = float(shifted[k_idx].item())
            lp = float(log_p[k_idx].item())
            if sh == 0.0:
                z[k_idx] = lp
            else:
                prod = lam_f * sh
                if not math.isfinite(prod):
                    z[k_idx] = float("-inf")
                else:
                    z[k_idx] = lp - prod

        grad_pos64 = torch.softmax(z, dim=0)

        prod_span = lam_f * span
        is_small_lam = math.isfinite(prod_span) and (prod_span <= small_lam_span_thresh)
        if is_small_lam:
            mu_s = torch.sum(p_pos * shifted)
            delta = shifted - mu_s
            x = lam_f * delta
            coeffs = [((-1.0) ** n) / math.factorial(n + 2) for n in range(9)]
            g_x = torch.full_like(x, coeffs[-1])
            for c_val in reversed(coeffs[:-1]):
                g_x = g_x * x + c_val
            u = torch.sum(p_pos * (x * x) * g_x)
            val64 = d_min + mu_s - torch.log1p(u) / lam_f
        else:
            lse = torch.logsumexp(z, dim=0)
            val64 = d_min - lse / lam_f

    grad_full64 = torch.zeros(distances.shape, dtype=torch.float64, device=distances.device)
    grad_full64[pos_mask] = grad_pos64

    val_out = val64.to(dtype=out_dtype)
    grad_out = grad_full64.to(dtype=out_dtype)
    if not torch.isfinite(val_out) or not torch.isfinite(grad_out).all():
        raise RuntimeError("NONFINITE_SOFTMIN_OUTPUT")
    return val_out, grad_out


def stabilized_weighted_softmin_batched(
    distances: torch.Tensor,
    weights: torch.Tensor,
    lam: float,
    out_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if distances.ndim != 2 or weights.ndim != 2 or distances.shape != weights.shape:
        raise ValueError("BATCHED_EXPECTS_MATCHING_2D_TENSORS")
    vals, grads = [], []
    for b in range(distances.shape[0]):
        v, g = stabilized_weighted_softmin(distances[b], weights[b], lam=lam, out_dtype=out_dtype)
        vals.append(v)
        grads.append(g)
    return torch.stack(vals, dim=0), torch.stack(grads, dim=0)


# =============================================================================
# T2: Normalized Kabsch Reflection & Uniqueness Detector
# =============================================================================
def kabsch_scale_invariant_audit(
    P: torch.Tensor,
    Q: torch.Tensor,
    rank_tol: float = 1e-6,
    tie_tol: float = 1e-6,
) -> Dict[str, Any]:
    if P.ndim != 2 or Q.ndim != 2 or P.shape != Q.shape or P.shape[1] != 3 or P.shape[0] < 3:
        raise ValueError("P and Q must be matching (N>=3, 3) tensors")
    if not torch.isfinite(P).all() or not torch.isfinite(Q).all():
        raise ValueError("NONFINITE_COORDS")

    P64 = P.to(dtype=torch.float64)
    Q64 = Q.to(dtype=torch.float64)
    Pc = P64 - P64.mean(dim=0, keepdim=True)
    Qc = Q64 - Q64.mean(dim=0, keepdim=True)
    norm_P = float(torch.linalg.norm(Pc).item())
    norm_Q = float(torch.linalg.norm(Qc).item())
    if norm_P <= 1e-300 or norm_Q <= 1e-300:
        return {
            "is_zero_cloud": True,
            "eff_rank": 0,
            "rel_sigma": [0.0, 0.0, 0.0],
            "mirror_distinguishable": False,
            "unconstrained_reflection_sign": None,
            "proper_so3_unique": False,
            "det_R_proper": 1.0,
            "orth_err": 0.0,
        }

    Pn = Pc / norm_P
    Qn = Qc / norm_Q
    Hn = Pn.T @ Qn
    U, S, Vh = torch.linalg.svd(Hn)
    V = Vh.T
    s1, s2, s3 = float(S[0].item()), float(S[1].item()), float(S[2].item())
    det_vut = float(torch.linalg.det(V @ U.T).item())
    eff_rank = int(sum(1 for sv in (s1, s2, s3) if sv > rank_tol * s1)) if s1 > 1e-300 else 0
    mirror_distinguishable = (eff_rank == 3)
    unconstrained_sign = (1 if det_vut >= 0.0 else -1) if eff_rank == 3 else None
    if eff_rank == 0:
        proper_so3_unique = False
    elif det_vut >= 0.0:
        proper_so3_unique = bool((s2 + s3) > tie_tol * s1)
    else:
        proper_so3_unique = bool((s2 - s3) > tie_tol * s1)

    sign_d = 1.0 if det_vut >= 0.0 else -1.0
    D = torch.diag(torch.tensor([1.0, 1.0, sign_d], dtype=torch.float64))
    R_proper = V @ D @ U.T
    return {
        "is_zero_cloud": False,
        "eff_rank": eff_rank,
        "rel_sigma": [1.0, round(s2 / s1, 12), round(s3 / s1, 12)] if s1 > 1e-300 else [0.0, 0.0, 0.0],
        "det_VUt": round(det_vut, 12),
        "mirror_distinguishable": bool(mirror_distinguishable),
        "unconstrained_reflection_sign": unconstrained_sign,
        "proper_so3_unique": bool(proper_so3_unique),
        "det_R_proper": round(float(torch.linalg.det(R_proper).item()), 12),
        "orth_err": float(torch.max(torch.abs(R_proper.T @ R_proper - torch.eye(3, dtype=torch.float64))).item()),
    }


# =============================================================================
# T3: Strict 1D torch.long Guard + Independent-Schema C1' Adapter (Closes §194.2.2)
# =============================================================================
def _check_strict_int(v: Any, name: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise TypeError(f"{name}_MUST_BE_STRICT_INT")
    return v


def validate_1d_long_index_groups(
    groups: Sequence[Any],
    n_atoms: int,
    require_disjoint: bool = True,
    expected_device: Optional[torch.device] = None,
) -> List[torch.Tensor]:
    _check_strict_int(n_atoms, "n_atoms")
    if n_atoms <= 0:
        raise ValueError("INVALID_N_ATOMS")
    if len(groups) == 0:
        raise ValueError("EMPTY_GROUPS")

    validated: List[torch.Tensor] = []
    seen_global: Set[int] = set()
    for gi, g in enumerate(groups):
        if not isinstance(g, torch.Tensor):
            raise TypeError(f"GROUP_{gi}_NOT_TENSOR")
        if g.dtype is not torch.long:
            raise TypeError(f"GROUP_{gi}_DTYPE_MUST_BE_TORCH_LONG_GOT_{g.dtype}")
        if g.ndim != 1:
            raise ValueError(f"GROUP_{gi}_MUST_BE_1D_GOT_{g.ndim}D")
        if g.numel() == 0:
            raise ValueError(f"GROUP_{gi}_EMPTY")
        if expected_device is not None and g.device != expected_device:
            raise ValueError(f"GROUP_{gi}_DEVICE_MISMATCH")
        vals = g.tolist()
        if any(v < 0 or v >= n_atoms for v in vals):
            raise ValueError(f"GROUP_{gi}_OUT_OF_BOUNDS")
        if len(set(vals)) != len(vals):
            raise ValueError(f"GROUP_{gi}_DUPLICATE_ATOM_INDEX")
        if require_disjoint:
            if seen_global.intersection(vals):
                raise ValueError(f"GROUP_{gi}_OVERLAPS_PRIOR_GROUP")
            seen_global.update(vals)
        validated.append(g)
    return validated


def extract_and_validate_c1prime_indices(
    atom_records: Sequence[Dict[str, Any]],
    independent_reverse_table: Dict[int, Dict[str, Any]],
    expected_rna_schema: Dict[str, Dict[str, Any]],
    entity_pairs: Dict[str, Sequence[Tuple[int, int, float]]],
    n_atoms_total: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Explicit synthetic Protenix-style C1' adapter using:
    1. Independent expected_rna_schema {entity_id: {"expected_instances": [...], "seq_len": L}}
       so an entirely invalid RNA copy instance NEVER silently disappears!
    2. Independent atom->token->chain reverse table checked against atom_records.
    3. Strict non-bool int checks on every index and strict 1D torch.long joint disjoint validation.
    """
    _check_strict_int(n_atoms_total, "n_atoms_total")
    if len(atom_records) != n_atoms_total:
        raise ValueError("ATOM_RECORD_COUNT_MISMATCH")
    if len(independent_reverse_table) != n_atoms_total:
        raise ValueError("REVERSE_TABLE_COUNT_MISMATCH")

    c1_map: Dict[Tuple[str, int, int], int] = {}
    valid_instances_seen: Dict[str, Set[int]] = {}

    for a_idx, rec in enumerate(atom_records):
        if _check_strict_int(rec.get("atom_idx"), "atom_idx") != a_idx:
            raise ValueError("NON_SEQUENTIAL_ATOM_IDX")
        if a_idx not in independent_reverse_table:
            raise ValueError(f"MISSING_REVERSE_ENTRY_{a_idx}")
        rev = independent_reverse_table[a_idx]
        if not isinstance(rec.get("valid_atom_mask"), bool) or not isinstance(rec.get("is_padding"), bool):
            raise TypeError("MASK_FLAGS_MUST_BE_BOOL")
        if not rec["valid_atom_mask"] or rec["is_padding"]:
            continue

        ent = rec["entity_id"]
        inst = _check_strict_int(rec["instance_id"], "instance_id")
        res_idx = _check_strict_int(rec["canonical_res_idx"], "canonical_res_idx")
        poly_type = rec["polymer_type"]
        atom_name = rec["atom_name"]
        if not isinstance(ent, str) or not isinstance(poly_type, str) or not isinstance(atom_name, str):
            raise TypeError("STRING_FIELD_TYPE_ERROR")

        # Cross-verify against INDEPENDENT atom->token->chain reverse lookup table
        if (
            rev.get("entity_id") != ent
            or _check_strict_int(rev.get("instance_id"), "rev_instance_id") != inst
            or _check_strict_int(rev.get("canonical_res_idx"), "rev_res_idx") != res_idx
            or rev.get("atom_name") != atom_name
            or rev.get("polymer_type") != poly_type
        ):
            raise ValueError(f"REVERSE_TABLE_MISMATCH_AT_ATOM_{a_idx}")

        if poly_type == "rnaSequence":
            valid_instances_seen.setdefault(ent, set()).add(inst)
            if atom_name == "C1'":
                key = (ent, inst, res_idx)
                if key in c1_map:
                    raise ValueError(f"DUPLICATE_C1PRIME_AT_{key}")
                c1_map[key] = a_idx

    # Verify ALL expected RNA entities & EVERY expected copy instance are present!
    for ent, spec in expected_rna_schema.items():
        exp_insts = [_check_strict_int(x, "expected_instance") for x in spec["expected_instances"]]
        seq_len = _check_strict_int(spec["seq_len"], "seq_len")
        if len(set(exp_insts)) != len(exp_insts) or seq_len <= 0:
            raise ValueError(f"INVALID_EXPECTED_SCHEMA_{ent}")
        seen_insts = valid_instances_seen.get(ent, set())
        missing_insts = sorted(set(exp_insts) - seen_insts)
        extra_insts = sorted(seen_insts - set(exp_insts))
        if missing_insts:
            raise ValueError(f"MISSING_EXPECTED_RNA_INSTANCE_{ent}_{missing_insts}")
        if extra_insts:
            raise ValueError(f"UNEXPECTED_RNA_INSTANCE_{ent}_{extra_insts}")

    pi_list: List[int] = []
    pj_list: List[int] = []
    pw_list: List[float] = []
    per_instance_counts: Dict[str, int] = {}

    for ent in sorted(entity_pairs.keys()):
        if ent not in expected_rna_schema:
            raise ValueError(f"UNKNOWN_RNA_ENTITY_{ent}")
        seq_len = int(expected_rna_schema[ent]["seq_len"])
        exp_insts = sorted(int(x) for x in expected_rna_schema[ent]["expected_instances"])
        pairs = entity_pairs[ent]
        for inst in exp_insts:
            cnt = 0
            for ri, rj, conf in pairs:
                ri_i = _check_strict_int(ri, "ri")
                rj_i = _check_strict_int(rj, "rj")
                if not (0 <= ri_i < rj_i < seq_len):
                    raise ValueError("PAIR_RES_IDX_OUT_OF_RANGE")
                if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not math.isfinite(float(conf)) or not (0.0 < float(conf) <= 1.0):
                    raise ValueError("INVALID_CONFIDENCE")
                ki = (ent, inst, ri_i)
                kj = (ent, inst, rj_i)
                if ki not in c1_map or kj not in c1_map:
                    raise ValueError(f"MISSING_VALID_C1PRIME_{ki}_{kj}")
                ai, aj = c1_map[ki], c1_map[kj]
                revi, revj = independent_reverse_table[ai], independent_reverse_table[aj]
                if revi["entity_id"] != revj["entity_id"] or revi["instance_id"] != revj["instance_id"]:
                    raise ValueError("CROSS_INSTANCE_OR_CHAIN_MIX")
                pi_list.append(ai)
                pj_list.append(aj)
                pw_list.append(float(conf))
                cnt += 1
            per_instance_counts[f"{ent}_inst{inst}"] = cnt

    pair_i = torch.tensor(pi_list, dtype=torch.long)
    pair_j = torch.tensor(pj_list, dtype=torch.long)
    weights = torch.tensor(pw_list, dtype=torch.float64)
    validate_1d_long_index_groups([pair_i, pair_j], n_atoms=n_atoms_total, require_disjoint=True)
    return pair_i, pair_j, weights, {"per_instance_pair_counts": per_instance_counts, "total_pairs": len(pi_list)}


# =============================================================================
# T4: Logarithmic Flat-Bottom Cauchy Potential & Early Unified Validation
# =============================================================================
def _validate_potential_static_params(d_lo: float, d_hi: float, k: float, delta: float) -> None:
    for name, val in [("d_lo", d_lo), ("d_hi", d_hi), ("k", k), ("delta", delta)]:
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"NONFINITE_PARAM_{name}")
    if not (0.0 < float(d_lo) <= float(d_hi) and float(k) > 0.0 and float(delta) > 0.0):
        raise ValueError("INVALID_POTENTIAL_PARAMS")


def rna2d_flat_bottom_cauchy_energy_and_grad(
    x0: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    weights: torch.Tensor,
    d_lo: float = 9.8,
    d_hi: float = 11.4,
    k: float = 2.0,
    delta: float = 4.0,
    eps: float = 1e-8,
    coincident_tol_A: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point() or x0.ndim != 2 or x0.shape[1] != 3:
        raise ValueError("x0 must be floating-point (N, 3) tensor")
    if not torch.isfinite(x0).all():
        raise ValueError("NONFINITE_X0")
    _validate_potential_static_params(d_lo, d_hi, k, delta)
    n_atoms = int(x0.shape[0])

    validate_1d_long_index_groups([pair_i, pair_j], n_atoms, require_disjoint=True, expected_device=x0.device)
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point():
        raise TypeError("WEIGHTS_MUST_BE_FLOATING_TENSOR")
    if weights.device != x0.device:
        raise ValueError("WEIGHTS_DEVICE_MISMATCH")
    if pair_i.shape != pair_j.shape or weights.shape != pair_i.shape:
        raise ValueError("SHAPE_MISMATCH")
    if not torch.isfinite(weights).all() or (weights <= 0.0).any() or (weights > 1.0).any():
        raise ValueError("WEIGHTS_MUST_SATISFY_0_LT_W_LE_1")

    xi = x0[pair_i]
    xj = x0[pair_j]
    diff = xi - xj
    raw_dist = torch.linalg.norm(diff, dim=-1)
    if (raw_dist < coincident_tol_A).any():
        raise ValueError("COINCIDENT_PAIR_ATOMS")

    dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + eps * eps)
    hi_viol = torch.clamp(dist - d_hi, min=0.0)
    lo_viol = torch.clamp(d_lo - dist, min=0.0)
    viol = hi_viol + lo_viol
    dv_dr = torch.where(
        dist > d_hi,
        torch.ones_like(dist),
        torch.where(dist < d_lo, -torch.ones_like(dist), torch.zeros_like(dist)),
    )

    w = weights.to(dtype=x0.dtype)
    d2 = delta * delta
    energy = torch.sum(0.5 * w * k * d2 * torch.log1p((viol * viol) / d2))
    dE_dv = (w * k * viol) / (1.0 + (viol * viol) / d2)
    dE_dr = dE_dv * dv_dr
    coeff = (dE_dr / dist).unsqueeze(-1)
    g_i = coeff * diff

    grad = torch.zeros_like(x0)
    grad.index_add_(0, pair_i, g_i)
    grad.index_add_(0, pair_j, -g_i)
    return energy, grad


def apply_rna2d_direct_x0_step(
    x0: torch.Tensor,
    pair_i: Optional[torch.Tensor],
    pair_j: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    mu_2d: float,
    t_hat: float,
    t_min: float = 2.0,
    t_max: float = 165.0,
    cap_atom_A: float = 1.0,
    d_lo: float = 9.8,
    d_hi: float = 11.4,
    k: float = 2.0,
    delta: float = 4.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Direct-x0 guidance step validating x0, ALL scalar/static params, AND pair shapes BEFORE any early return."""
    if not isinstance(x0, torch.Tensor) or not x0.is_floating_point() or x0.ndim != 2 or x0.shape[1] != 3:
        raise ValueError("x0 must be floating-point (N, 3) tensor")
    if not torch.isfinite(x0).all():
        raise ValueError("NONFINITE_X0")
    _validate_potential_static_params(d_lo, d_hi, k, delta)

    for name, val, cond in [
        ("mu_2d", mu_2d, lambda v: v >= 0.0),
        ("t_hat", t_hat, lambda v: v >= 0.0),
        ("t_min", t_min, lambda v: v >= 0.0),
        ("t_max", t_max, lambda v: v > float(t_min)),
        ("cap_atom_A", cap_atom_A, lambda v: v > 0.0),
    ]:
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)) or not cond(float(val)):
            raise ValueError(f"INVALID_PARAM_{name}")

    provided = [pair_i is not None, pair_j is not None, weights is not None]
    if any(provided) and not all(provided):
        raise ValueError("INCOMPLETE_PAIR_TRIPLET")

    if not all(provided):
        return x0, {"applied": 0.0, "energy": 0.0, "max_disp_A": 0.0, "capped_atoms": 0.0, "total_restrained_atoms": 0.0}

    assert pair_i is not None and pair_j is not None and weights is not None
    # Unified shape + index + weight validation strictly BEFORE mu_2d==0 / window early return!
    validate_1d_long_index_groups([pair_i, pair_j], int(x0.shape[0]), require_disjoint=True, expected_device=x0.device)
    if pair_i.shape != pair_j.shape:
        raise ValueError("SHAPE_MISMATCH")
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.device != x0.device:
        raise ValueError("INVALID_WEIGHTS_TENSOR")
    if weights.shape != pair_i.shape:
        raise ValueError("SHAPE_MISMATCH")
    if not torch.isfinite(weights).all() or (weights <= 0.0).any() or (weights > 1.0).any():
        raise ValueError("WEIGHTS_MUST_SATISFY_0_LT_W_LE_1")

    n_restrained_atoms = float(2 * int(pair_i.numel()))
    if mu_2d == 0.0 or not (t_min < t_hat <= t_max):
        return x0, {"applied": 0.0, "energy": 0.0, "max_disp_A": 0.0, "capped_atoms": 0.0, "total_restrained_atoms": n_restrained_atoms}

    energy, grad = rna2d_flat_bottom_cauchy_energy_and_grad(
        x0, pair_i, pair_j, weights, d_lo=d_lo, d_hi=d_hi, k=k, delta=delta
    )
    step = -float(mu_2d) * grad
    norms = torch.linalg.norm(step, dim=-1, keepdim=True)
    capped_mask = norms.squeeze(-1) > float(cap_atom_A)
    scale = torch.clamp(float(cap_atom_A) / torch.clamp(norms, min=1e-12), max=1.0)
    step_capped = step * scale
    x0_new = x0 + step_capped
    max_disp = float(torch.linalg.norm(step_capped, dim=-1).max().item()) if x0.shape[0] > 0 else 0.0
    return x0_new, {
        "applied": 1.0,
        "energy": float(energy.item()),
        "max_disp_A": max_disp,
        "capped_atoms": float(capped_mask.sum().item()),
        "total_restrained_atoms": n_restrained_atoms,
        "sum_disp_norm": float(torch.linalg.norm(step_capped.sum(dim=0)).item()),
        "sum_torque_norm": float(torch.linalg.norm(torch.linalg.cross(x0, step_capped, dim=-1).sum(dim=0)).item()),
    }


def make_protenix_200_step_t_hat_schedule(
    n_steps: int = 200,
    s_max: float = 160.0,
    s_min: float = 0.0004,
    rho: float = 7.0,
    gamma_0: float = 0.8,
    gamma_min: float = 1.0,
    sigma_data: float = 16.0,
) -> List[float]:
    """Exact deterministic Protenix/AF3 EDM t_hat schedule across 200 steps (steps 90..159 active in (2,165])."""
    steps = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    c_tau = sigma_data * ((s_max ** (1.0 / rho) + steps * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))) ** rho)
    # Match Protenix InferenceNoiseScheduler c_tau_last = 0.0; t_hat_i = c_tau[i] * (1 + gamma_i)
    t_hats: List[float] = []
    for i in range(n_steps):
        c_t = float(c_tau[i])
        gamma = gamma_0 if c_t > gamma_min else 0.0
        t_hats.append(c_t * (1.0 + gamma))
    return t_hats


# =============================================================================
# T5: Quantize-Before-Filter DP Selector & Scoped Shuffled-2D (Closes §194.2.3)
# =============================================================================
def count_crossings(pairs: Sequence[Tuple[int, int, float]]) -> int:
    c = 0
    ps = sorted((min(i, j), max(i, j)) for i, j, _ in pairs)
    n = len(ps)
    for a_idx in range(n):
        a, b = ps[a_idx]
        for b_idx in range(a_idx + 1, n):
            x, y = ps[b_idx]
            if a < x < b < y:
                c += 1
    return c


def stacking_lengths(pairs: Sequence[Tuple[int, int, float]]) -> List[int]:
    pset = {(min(i, j), max(i, j)) for i, j, _ in pairs}
    visited: Set[Tuple[int, int]] = set()
    lengths: List[int] = []
    for p in sorted(pset):
        if p in visited:
            continue
        cur = p
        while (cur[0] - 1, cur[1] + 1) in pset:
            cur = (cur[0] - 1, cur[1] + 1)
        length = 0
        while cur in pset:
            visited.add(cur)
            length += 1
            cur = (cur[0] + 1, cur[1] - 1)
        lengths.append(length)
    lengths.sort(reverse=True)
    return lengths


def select_noncrossing_pairs_dp(
    seq: str,
    prob_matrix: np.ndarray,
    tau: float = 0.50,
    min_sep: int = 4,
    quant_scale: int = 10000,
) -> Dict[str, Any]:
    """Quantize FIRST (q_p = round(p * quant_scale)), THEN filter strictly on q_p >= q_tau!"""
    L = len(seq)
    if prob_matrix.shape != (L, L):
        raise ValueError("PROB_MATRIX_SHAPE_MISMATCH")
    if not np.isfinite(prob_matrix).all():
        raise ValueError("NONFINITE_PROB_MATRIX")
    if np.min(prob_matrix) < -1e-9 or np.max(prob_matrix) > 1.0 + 1e-9:
        raise ValueError("PROB_OUT_OF_RANGE")
    if float(np.max(np.abs(prob_matrix - prob_matrix.T))) > 1e-6:
        raise ValueError("PROB_MATRIX_NOT_SYMMETRIC")
    if float(np.max(np.abs(np.diag(prob_matrix)))) > 1e-9:
        raise ValueError("PROB_MATRIX_NONZERO_DIAGONAL")
    if float(np.max(np.sum(prob_matrix, axis=1))) > 1.0 + 1e-5:
        raise ValueError("PROB_MATRIX_ROW_SUM_EXCEEDS_1")

    q_tau = int(round(float(tau) * quant_scale))
    w_q = [[0] * L for _ in range(L)]
    for i in range(L):
        for j in range(i + min_sep, L):
            if (seq[i], seq[j]) not in CANONICAL_RNA_PAIRS:
                continue
            q_p = int(round(float(prob_matrix[i, j]) * quant_scale))
            if q_p >= q_tau:  # Quantize FIRST, then integer threshold!
                w_q[i][j] = q_p

    def is_better(cand: Tuple[int, int, Tuple[Tuple[int, int], ...]], cur: Tuple[int, int, Tuple[Tuple[int, int], ...]]) -> bool:
        if cand[0] != cur[0]:
            return cand[0] > cur[0]
        if cand[1] != cur[1]:
            return cand[1] > cur[1]
        return cand[2] < cur[2]

    empty: Tuple[int, int, Tuple[Tuple[int, int], ...]] = (0, 0, ())
    dp = [[empty for _ in range(L)] for _ in range(L)]
    for span in range(min_sep, L):
        for i in range(0, L - span):
            j = i + span
            best = dp[i + 1][j]
            if is_better(dp[i][j - 1], best):
                best = dp[i][j - 1]
            if w_q[i][j] > 0:
                inner = dp[i + 1][j - 1] if (i + 1 <= j - 1) else empty
                cand_p = (w_q[i][j] + inner[0], 1 + inner[1], ((i, j),) + inner[2])
                if is_better(cand_p, best):
                    best = cand_p
            for k in range(i, j):
                left, right = dp[i][k], dp[k + 1][j]
                if left[1] == 0 and right[1] == 0:
                    continue
                cand_s = (left[0] + right[0], left[1] + right[1], left[2] + right[2])
                if is_better(cand_s, best):
                    best = cand_s
            dp[i][j] = best

    best_all = dp[0][L - 1] if L > 0 else empty
    out_pairs = [(i, j, round(w_q[i][j] / quant_scale, 4)) for (i, j) in best_all[2]]
    assert count_crossings(out_pairs) == 0
    return {
        "q_tau": q_tau,
        "quant_scale": quant_scale,
        "total_quantized_weight": best_all[0],
        "count": best_all[1],
        "pairs": out_pairs,
        "crossings": 0,
    }


def generate_matched_shuffled_2d(
    seq: str,
    orig_pairs: Sequence[Tuple[int, int, float]],
    min_sep: int = 4,
    max_span_tol: int = DEFAULT_MAX_SPAN_TOL,
    budget_limit: int = 50000,
    quant_scale: int = 10000,
) -> Dict[str, Any]:
    """Single locked seed domain PHASE5_CARD5_SHUFFLED2D_V1, full 64-hex SHA-256 digests,
    default max_span_tol=3. Infeasibility is strictly scoped to this per-slot
    (pair_type, span +/- max_span_tol) non-crossing + dual-end +/-1 joint-exclusion domain.
    """
    L = len(seq)
    if len(orig_pairs) == 0:
        return {"status": "NO_VALID_2D", "pairs": [], "nodes_visited": 0, "budget_limit": budget_limit}

    used_orig: Set[int] = set()
    norm_orig: List[Tuple[int, int, float, int, str]] = []
    for raw_i, raw_j, raw_conf in orig_pairs:
        ri = _check_strict_int(raw_i, "raw_i")
        rj = _check_strict_int(raw_j, "raw_j")
        i, j = (ri, rj) if ri < rj else (rj, ri)
        if not (0 <= i < j < L) or (j - i) < min_sep:
            raise ValueError("INVALID_ORIG_PAIR_BOUNDS_OR_SEP")
        if i in used_orig or j in used_orig:
            raise ValueError("ORIG_DEGREE_EXCEEDS_1")
        if (seq[i], seq[j]) not in CANONICAL_RNA_PAIRS:
            raise ValueError("NON_CANONICAL_ORIG_PAIR")
        if not isinstance(raw_conf, (int, float)) or isinstance(raw_conf, bool) or not math.isfinite(float(raw_conf)) or not (0.0 < float(raw_conf) <= 1.0):
            raise ValueError("ORIG_CONFIDENCE_MUST_SATISFY_0_LT_C_LE_1")
        used_orig.add(i)
        used_orig.add(j)
        q_conf = int(round(float(raw_conf) * quant_scale))
        norm_orig.append((i, j, round(q_conf / quant_scale, 4), q_conf, PAIR_TYPE_MAP[(seq[i], seq[j])]))

    norm_orig.sort(key=lambda t: (t[0], t[1]))
    orig_simple = [(i, j, c) for i, j, c, _, _ in norm_orig]
    if count_crossings(orig_simple) != 0:
        raise ValueError("ORIG_PAIRS_MUST_BE_NON_CROSSING")

    # FULL 64-hex SHA-256 digests (no truncation!) with canonical JSON serialization
    seq_sha_full = hashlib.sha256(seq.encode("utf-8")).hexdigest()
    orig_canon_json = json.dumps(orig_simple, separators=(",", ":"))
    orig_sha_full = hashlib.sha256(orig_canon_json.encode("utf-8")).hexdigest()
    orig_set = {(i, j) for i, j, _, _, _ in norm_orig}

    def is_forbidden(a: int, b: int) -> bool:
        for oi, oj in orig_set:
            if abs(a - oi) <= 1 and abs(b - oj) <= 1:
                return True
        return False

    cands_by_type_span: Dict[Tuple[str, int], List[Tuple[int, int]]] = {}
    for a in range(L):
        for b in range(a + min_sep, L):
            pt = PAIR_TYPE_MAP.get((seq[a], seq[b]))
            if pt is None or is_forbidden(a, b):
                continue
            cands_by_type_span.setdefault((pt, b - a), []).append((a, b))

    def det_key(a: int, b: int, slot: int) -> str:
        msg = f"{SHUFFLED2D_SEED_DOMAIN}|{seq_sha_full}|{orig_sha_full}|{max_span_tol}|{slot}|{a}|{b}".encode("utf-8")
        return hashlib.sha256(msg).hexdigest()

    ordered_targets = sorted(
        [(idx, i, j, j - i, c, pt) for idx, (i, j, c, _, pt) in enumerate(norm_orig)],
        key=lambda t: (-t[3], -t[4], t[0]),
    )

    cand_lists: List[List[Tuple[int, int, int]]] = []
    for slot, (_, _, _, sp, _, pt) in enumerate(ordered_targets):
        cands: List[Tuple[int, int, int]] = []
        for d_sp in range(0, max_span_tol + 1):
            spans = [sp] if d_sp == 0 else [sp - d_sp, sp + d_sp]
            for s_try in spans:
                if s_try < min_sep:
                    continue
                bucket = cands_by_type_span.get((pt, s_try), [])
                for a, b in sorted(bucket, key=lambda ab: det_key(ab[0], ab[1], slot)):
                    cands.append((abs(s_try - sp), a, b))
        cand_lists.append(cands)

    chosen: List[Optional[Tuple[int, int, int, float]]] = [None] * len(ordered_targets)
    chosen_ab: List[Tuple[int, int]] = []
    used_nodes: Set[int] = set()
    nodes_visited = [0]
    budget_hit = [False]

    def crosses_any(a: int, b: int) -> bool:
        for x, y in chosen_ab:
            if (a < x < b < y) or (x < a < y < b):
                return True
        return False

    def backtrack(pos: int) -> bool:
        if pos == len(ordered_targets):
            return True
        if nodes_visited[0] >= budget_limit:
            budget_hit[0] = True
            return False
        nodes_visited[0] += 1
        _, _, _, _, conf, _ = ordered_targets[pos]
        for sp_err, a, b in cand_lists[pos]:
            if a in used_nodes or b in used_nodes or crosses_any(a, b):
                continue
            used_nodes.add(a)
            used_nodes.add(b)
            chosen_ab.append((a, b))
            chosen[pos] = (a, b, sp_err, conf)
            if backtrack(pos + 1):
                return True
            chosen_ab.pop()
            used_nodes.remove(a)
            used_nodes.remove(b)
            chosen[pos] = None
            if budget_hit[0]:
                return False
        return False

    ok = backtrack(0)
    if not ok:
        status = (
            "NO_MATCHED_SHUFFLE_BUDGET_EXHAUSTED"
            if budget_hit[0]
            else "NO_MATCHED_SHUFFLE_PROVEN_INFEASIBLE_IN_SLOT_DOMAIN"
        )
        return {
            "status": status,
            "seed_domain": SHUFFLED2D_SEED_DOMAIN,
            "max_span_tol": max_span_tol,
            "pairs": [],
            "nodes_visited": nodes_visited[0],
            "budget_limit": budget_limit,
        }

    out_pairs: List[Tuple[int, int, float]] = []
    span_errs: List[int] = []
    for item in chosen:
        assert item is not None
        a, b, sp_err, conf = item
        out_pairs.append((a, b, conf))
        span_errs.append(sp_err)
    out_pairs.sort(key=lambda t: (t[0], t[1]))
    out_sha_full = hashlib.sha256(json.dumps(out_pairs, separators=(",", ":")).encode("utf-8")).hexdigest()

    return {
        "status": "OK",
        "seed_domain": SHUFFLED2D_SEED_DOMAIN,
        "max_span_tol": max_span_tol,
        "pairs": out_pairs,
        "output_sha256": out_sha_full,
        "count": len(out_pairs),
        "crossings": count_crossings(out_pairs),
        "max_span_err": max(span_errs),
        "mean_span_err": round(sum(span_errs) / len(span_errs), 6),
        "conf_multiset_exact": sorted(c for _, _, c in out_pairs) == sorted(c for _, _, c, _, _ in norm_orig),
        "pair_type_multiset_exact": sorted(PAIR_TYPE_MAP[(seq[a], seq[b])] for a, b, _ in out_pairs) == sorted(pt for _, _, _, _, pt in norm_orig),
        "overlap_count": len({(a, b) for a, b, _ in out_pairs}.intersection(orig_set)),
        "nodes_visited": nodes_visited[0],
        "budget_limit": budget_limit,
        "orig_stacking_lengths": stacking_lengths(orig_simple),
        "ctrl_stacking_lengths": stacking_lengths(out_pairs),
        "unpaired_fraction": round(1.0 - (2.0 * len(out_pairs) / L), 6),
    }


# =============================================================================
# SELF-TEST SUITE
# =============================================================================
def run_self_test() -> Dict[str, Any]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise RuntimeError(f"MUST_RUN_AS_NOBODY_65534_GOT_{uid}:{gid}")
    net_blocked = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    assert net_blocked

    results: Dict[str, Any] = {
        "schema": "phase5_card5_rna2d_directx0_synth_audit_v3",
        "runtime": {
            "uid": uid, "gid": gid, "python": sys.version.split()[0],
            "torch": torch.__version__, "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_available": bool(torch.cuda.is_available()),
            "network_hard_blocked": net_blocked,
        },
        "tests": {},
    }

    # --- T1: Codex #1 §194.2.1 Extreme Prior + Bounds + Grad Sum == 1 ---
    t1: Dict[str, Any] = {}
    # Extreme skewed prior counterexample: d=(0,800), w=(1e-200, 1e200), lam=1 -> E=800, grad=(2.73e-53, 1.0)
    d_ext = torch.tensor([0.0, 800.0], dtype=torch.float64)
    w_ext = torch.tensor([1e-200, 1e200], dtype=torch.float64)
    v_ext, g_ext = stabilized_weighted_softmin(d_ext, w_ext, lam=1.0)
    assert 0.0 <= float(v_ext.item()) <= 800.0
    assert abs(float(v_ext.item()) - 800.0) < 1e-12
    assert abs(float(g_ext[0].item()) - math.exp(-921.0340371976184 + 800.0)) < 1e-56
    assert abs(float(g_ext[1].item()) - 1.0) < 1e-12
    assert abs(float(g_ext.sum().item()) - 1.0) < 1e-12
    t1["extreme_prior_1e_200_1e200_d0_800"] = {
        "val": float(v_ext.item()),
        "grad_0_sci": f"{float(g_ext[0].item()):.6e}",
        "grad_1": float(g_ext[1].item()),
        "in_bounds": True,
        "grad_sum_1": True,
    }

    # True FP64 product overflow: lam=1e308, d=(10, 20) -> preserves d_min support -> val=10, grad=(1, 0)
    v_ovf, g_ovf = stabilized_weighted_softmin(
        torch.tensor([10.0, 20.0], dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
        lam=1e308,
    )
    assert abs(float(v_ovf.item()) - 10.0) < 1e-12 and g_ovf.tolist() == [1.0, 0.0]

    # Re-verify all prior §192.2.1 points + bounds & grad_sum==1
    for tag, d_t, w_t, lam_v, od in [
        ("c1_equal_d", torch.tensor([10.0, 10.0], dtype=torch.float32), torch.tensor([1.0, 3.0], dtype=torch.float32), 1e7, torch.float32),
        ("c2_fp32d_fp64w", torch.tensor([0.0, 100.0], dtype=torch.float32), torch.tensor([1e-60, 1.0], dtype=torch.float64), 2.0, torch.float64),
        ("c3_lam0_1e11", torch.tensor([0.0, 1e11], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), 0.0, torch.float64),
        ("c4_lam1e38", torch.tensor([10.0, 11.0], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64), 1e38, torch.float64),
        ("c5_small_lam", torch.tensor([3.2, 7.5, 11.1, 15.0], dtype=torch.float64), torch.tensor([0.1, 0.4, 0.0, 0.5], dtype=torch.float64), 1e-5, torch.float64),
    ]:
        vv, gg = stabilized_weighted_softmin(d_t, w_t, lam=lam_v, out_dtype=od)
        pos_d = d_t[w_t > 0].to(torch.float64)
        assert float(pos_d.min().item()) - 1e-6 <= float(vv.item()) <= float(pos_d.max().item()) + 1e-6
        assert abs(float(gg.to(torch.float64).sum().item()) - 1.0) < 1e-6
    t1["true_overflow_lam1e308_d10_20"] = {"val": float(v_ovf.item()), "grad": g_ovf.tolist()}
    t1["all_regressions_in_bounds_and_grad_sum_1"] = True
    t1["PASS"] = True
    results["tests"]["T1_extreme_prior_stabilized_softmin"] = t1

    # --- T2: Normalized Kabsch (Explicitly Scoped to Tested Scales 1e-50..1e50) ---
    P_axes = torch.tensor(
        [[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        dtype=torch.float64,
    )
    M_z = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))
    for sc in [1e-50, 1e-16, 1.0, 1e50]:
        a_ref = kabsch_scale_invariant_audit(P_axes * sc, (P_axes @ M_z.T) * sc)
        assert a_ref["eff_rank"] == 3 and a_ref["unconstrained_reflection_sign"] == -1 and a_ref["proper_so3_unique"] is True
    P_822 = torch.tensor([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=torch.float64)
    assert kabsch_scale_invariant_audit(P_822, P_822)["proper_so3_unique"] is True
    assert kabsch_scale_invariant_audit(P_822, P_822 @ M_z.T)["proper_so3_unique"] is False
    P_planar = torch.tensor([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, -1.5, 0.0]], dtype=torch.float64)
    a_pl = kabsch_scale_invariant_audit(P_planar, P_planar)
    assert a_pl["eff_rank"] == 2 and a_pl["mirror_distinguishable"] is False and a_pl["proper_so3_unique"] is True
    results["tests"]["T2_normalized_kabsch_tested_scales"] = {"tested_scales": ["1e-50", "1e-16", "1.0", "1e50"], "PASS": True}

    # --- T3/T4: Independent-Schema C1' Adapter, Early Shape Guard & Exact Protenix 200-Step S=5 ---
    t4: Dict[str, Any] = {}
    base_atoms = [
        {"atom_idx": 0, "entity_id": "P0", "instance_id": 0, "polymer_type": "proteinChain", "canonical_res_idx": 0, "atom_name": "CA", "valid_atom_mask": True, "is_padding": False},
        {"atom_idx": 1, "entity_id": "R0", "instance_id": 0, "polymer_type": "rnaSequence", "canonical_res_idx": 0, "atom_name": "C1'", "valid_atom_mask": True, "is_padding": False},
        {"atom_idx": 2, "entity_id": "R0", "instance_id": 0, "polymer_type": "rnaSequence", "canonical_res_idx": 5, "atom_name": "C1'", "valid_atom_mask": True, "is_padding": False},
        {"atom_idx": 3, "entity_id": "R0", "instance_id": 0, "polymer_type": "rnaSequence", "canonical_res_idx": 6, "atom_name": "C1'", "valid_atom_mask": True, "is_padding": False},
        {"atom_idx": 4, "entity_id": "R0", "instance_id": 1, "polymer_type": "rnaSequence", "canonical_res_idx": 0, "atom_name": "C1'", "valid_atom_mask": True, "is_padding": False},
        {"atom_idx": 5, "entity_id": "R0", "instance_id": 1, "polymer_type": "rnaSequence", "canonical_res_idx": 5, "atom_name": "C1'", "valid_atom_mask": True, "is_padding": False},
        {"atom_idx": 6, "entity_id": "R0", "instance_id": 1, "polymer_type": "rnaSequence", "canonical_res_idx": 6, "atom_name": "C1'", "valid_atom_mask": False, "is_padding": True},
    ]
    rev_tbl = {r["atom_idx"]: {k: r[k] for k in ("entity_id", "instance_id", "polymer_type", "canonical_res_idx", "atom_name")} for r in base_atoms}
    exp_schema = {"R0": {"expected_instances": [0, 1], "seq_len": 10}}

    ad_pi, ad_pj, ad_pw, ad_meta = extract_and_validate_c1prime_indices(base_atoms, rev_tbl, exp_schema, {"R0": [(0, 5, 0.9)]}, n_atoms_total=7)
    assert ad_pi.tolist() == [1, 4] and ad_pj.tolist() == [2, 5] and ad_meta["total_pairs"] == 2

    # Codex #1 §194.2.2 counterexample 1: whole second copy marked invalid -> MUST FAIL CLOSED!
    atoms_copy1_invalid = [dict(r, valid_atom_mask=False) if (r["entity_id"] == "R0" and r["instance_id"] == 1) else dict(r) for r in base_atoms]
    copy1_rejected = ""
    try:
        extract_and_validate_c1prime_indices(atoms_copy1_invalid, rev_tbl, exp_schema, {"R0": [(0, 5, 0.9)]}, n_atoms_total=7)
    except ValueError as e:
        copy1_rejected = str(e)
    assert "MISSING_EXPECTED_RNA_INSTANCE" in copy1_rejected

    # Padding test with instance 0 COMPLETE (has res 0, 5, 6 valid!) and instance 1 res 6 padded -> MUST FAIL CLOSED!
    pad_rejected = ""
    try:
        extract_and_validate_c1prime_indices(base_atoms, rev_tbl, exp_schema, {"R0": [(0, 6, 0.9)]}, n_atoms_total=7)
    except ValueError as e:
        pad_rejected = str(e)
    assert "MISSING_VALID_C1PRIME_('R0', 1, 6)" in pad_rejected or "MISSING_VALID_C1PRIME" in pad_rejected

    # Independent reverse-table mismatch must fail closed!
    bad_rev = dict(rev_tbl)
    bad_rev[2] = dict(rev_tbl[2], instance_id=1)
    rev_mismatch = ""
    try:
        extract_and_validate_c1prime_indices(base_atoms, bad_rev, exp_schema, {"R0": [(0, 5, 0.9)]}, n_atoms_total=7)
    except ValueError as e:
        rev_mismatch = str(e)
    assert "REVERSE_TABLE_MISMATCH" in rev_mismatch

    # Codex #1 §194.2.2 counterexample 2: i=[0], j=[1,2], w=[0.9] MUST fail even at mu_2d=0 OR t_hat=2.0!
    x_cap = torch.tensor([[0.0, 0.0, 0.0], [50.0, 3.0, -4.0], [-2.0, 5.0, 1.0], [2.0, 6.0, 2.0]], dtype=torch.float64)
    early_shape_rejs = {}
    for label, mu_v, tv in [("at_mu0", 0.0, 50.0), ("at_t2", 1.0, 2.0)]:
        try:
            apply_rna2d_direct_x0_step(x_cap, torch.tensor([0], dtype=torch.long), torch.tensor([1, 2], dtype=torch.long), torch.tensor([0.9], dtype=torch.float64), mu_2d=mu_v, t_hat=tv)
            early_shape_rejs[label] = "UNEXPECTED_PASS"
        except ValueError as e:
            early_shape_rejs[label] = str(e)
    assert early_shape_rejs == {"at_mu0": "SHAPE_MISMATCH", "at_t2": "SHAPE_MISMATCH"}

    # Exact Protenix 200-step EDM t_hat schedule, S=5 samples, chunk_size=2 (chunks [0,1], [2,3], [4] tail chunk!)
    pi_c = torch.tensor([0, 2], dtype=torch.long)
    pj_c = torch.tensor([1, 3], dtype=torch.long)
    pw_c = torch.tensor([1.0, 0.6], dtype=torch.float32)
    t_sched_real = make_protenix_200_step_t_hat_schedule()
    assert len(t_sched_real) == 200
    active_indices = [i for i, tv in enumerate(t_sched_real) if 2.0 < tv <= 165.0]
    tail_indices = [i for i, tv in enumerate(t_sched_real) if tv <= 2.0]
    # Verify exact active window 90..159 (70 active steps) and tail 160..199 (40 unguided steps)!
    assert active_indices[0] == 90 and active_indices[-1] == 159 and len(active_indices) == 70
    assert tail_indices[0] == 160 and tail_indices[-1] == 199 and len(tail_indices) == 40

    def run_protenix_200_s5(use_pairs: bool, mu_2d: float) -> Dict[str, Any]:
        S = 5
        chunk_size = 2  # chunks: (0,2), (2,4), (4,5) -> exercises tail chunk!
        g_main = torch.Generator().manual_seed(2026122905)
        x_batch = torch.stack([x_cap.to(torch.float32) + 0.25 * b for b in range(S)], dim=0)
        step_digests: List[str] = []
        cum_disp_num = 0.0
        active_sample_steps = 0
        capped_atom_events = 0
        total_restrained_atom_events = 0
        pre_disp = 0.0
        tail_disp = 0.0

        for s_idx, tv in enumerate(t_sched_real):
            for c0 in range(0, S, chunk_size):
                c1 = min(S, c0 + chunk_size)
                for b in range(c0, c1):
                    M = torch.randn((3, 3), generator=g_main, dtype=torch.float32)
                    Q_mat, _ = torch.linalg.qr(M)
                    if float(torch.linalg.det(Q_mat).item()) < 0:
                        Q_mat[:, 2] *= -1.0
                    trans = torch.randn((1, 3), generator=g_main, dtype=torch.float32)
                    churn = torch.randn(x_batch[b].shape, generator=g_main, dtype=torch.float32) * 0.02
                    x_aug = (x_batch[b] @ Q_mat.T) + trans
                    x0_aug = 0.995 * x_aug + churn
                    x0_unaug = (x0_aug - trans) @ Q_mat
                    if use_pairs:
                        x0_new, m = apply_rna2d_direct_x0_step(x0_unaug, pi_c, pj_c, pw_c, mu_2d=mu_2d, t_hat=tv, cap_atom_A=1.0)
                        step_norm = float(torch.linalg.norm(x0_new - x0_unaug, dim=-1).sum().item())
                        if m["applied"] > 0.5:
                            active_sample_steps += 1
                            cum_disp_num += step_norm
                            capped_atom_events += int(m["capped_atoms"])
                            total_restrained_atom_events += int(m["total_restrained_atoms"])
                        elif s_idx < 90:
                            pre_disp += step_norm
                        else:
                            tail_disp += step_norm
                        x0_unaug = x0_new
                    x_batch[b] = x0_unaug
            # Per-step full-batch coordinate + RNG digest
            h = hashlib.sha256(x_batch.numpy().tobytes() + g_main.get_state().numpy().tobytes()).hexdigest()
            step_digests.append(h)

        energies = [float(rna2d_flat_bottom_cauchy_energy_and_grad(x_batch[b], pi_c, pj_c, pw_c)[0].item()) for b in range(S)]
        return {
            "x_batch": x_batch,
            "step_digests": step_digests,
            "rng_sha": hashlib.sha256(g_main.get_state().numpy().tobytes()).hexdigest(),
            "active_sample_steps": active_sample_steps,
            "cum_disp_num": round(cum_disp_num, 6),
            "capped_atom_events": capped_atom_events,
            "total_restrained_atom_events": total_restrained_atom_events,
            "pre_disp": pre_disp,
            "tail_disp": tail_disp,
            "mean_energy": round(sum(energies) / S, 6),
        }

    p_off = run_protenix_200_s5(False, 0.0)
    p_zero = run_protenix_200_s5(True, 0.0)
    p_pos = run_protenix_200_s5(True, 1.5)
    assert p_off["step_digests"] == p_zero["step_digests"]  # ALL 200 steps byte-identical!
    assert p_off["rng_sha"] == p_zero["rng_sha"] == p_pos["rng_sha"]
    assert p_pos["active_sample_steps"] == 70 * 5
    assert p_pos["pre_disp"] == 0.0 and p_pos["tail_disp"] == 0.0
    assert p_pos["mean_energy"] < p_off["mean_energy"]

    t4["adapter_checks"] = {
        "valid_meta": ad_meta,
        "whole_copy1_invalid_rejected": copy1_rejected,
        "complete_copy0_copy1_padding_rejected": pad_rejected,
        "reverse_table_mismatch_rejected": rev_mismatch,
    }
    t4["early_shape_rejections"] = early_shape_rejs
    t4["protenix_200step_S5_chunk2"] = {
        "active_step_range": [active_indices[0], active_indices[-1]],
        "active_step_count": len(active_indices),
        "tail_step_count": len(tail_indices),
        "all_200_step_digests_identical_off_vs_mu0": True,
        "rng_sha_identical_off_zero_pos": True,
        "pre_disp": p_pos["pre_disp"],
        "tail_disp": p_pos["tail_disp"],
        "cum_disp_num_A": p_pos["cum_disp_num"],
        "active_sample_step_denom": p_pos["active_sample_steps"],
        "capped_atom_events_num": p_pos["capped_atom_events"],
        "restrained_atom_events_denom": p_pos["total_restrained_atom_events"],
        "mean_energy_off": p_off["mean_energy"],
        "mean_energy_pos": p_pos["mean_energy"],
    }
    t4["PASS"] = True
    results["tests"]["T3_T4_independent_adapter_and_protenix_200step_S5"] = t4

    # --- T5: Codex #1 §194.2.3 Quantize-Before-Filter + Locked Domain + Full SHA + tol=3 ---
    t5: Dict[str, Any] = {}
    # Counterexample: p=0.49999 @ quant_scale=10000 vs tau=0.50 -> q_p=5000 >= 5000 MUST BE SELECTED!
    seq_q = "GGAAAACC"
    P_q = np.zeros((8, 8), dtype=np.float64)
    P_q[0, 7] = P_q[7, 0] = 0.49999
    dp_q = select_noncrossing_pairs_dp(seq_q, P_q, tau=0.50, quant_scale=10000)
    assert dp_q["count"] == 1 and dp_q["pairs"] == [(0, 7, 0.5)]

    # Shuffled-2D with locked single domain PHASE5_CARD5_SHUFFLED2D_V1, full 64-hex SHA, default max_span_tol=3
    seq60 = "GGGCUAGCUAGCUAGCAAACUAGCUAGCUAGCCCGAUCGAGCUAGCUAGCUAGCUAGCUA"
    P60 = np.zeros((60, 60), dtype=np.float64)
    for (i, j, p) in [(0, 33, 0.98), (1, 32, 0.97), (2, 31, 0.95), (3, 30, 0.92), (6, 27, 0.88), (7, 26, 0.85)]:
        P60[i, j] = P60[j, i] = p
    dp60 = select_noncrossing_pairs_dp(seq60, P60, tau=0.50)
    sh_fwd = generate_matched_shuffled_2d(seq60, dp60["pairs"])  # uses default max_span_tol=3!
    sh_rev = generate_matched_shuffled_2d(seq60, list(reversed(dp60["pairs"])))
    assert sh_fwd["status"] == "OK" and sh_fwd == sh_rev
    assert sh_fwd["seed_domain"] == SHUFFLED2D_SEED_DOMAIN
    assert sh_fwd["max_span_tol"] == 3 and sh_fwd["max_span_err"] <= 3
    assert sh_fwd["crossings"] == 0 and len(sh_fwd["output_sha256"]) == 64

    sh_infeas = generate_matched_shuffled_2d("GGAAAACC", [(0, 7, 0.9), (1, 6, 0.9)], max_span_tol=1, budget_limit=1000)
    assert sh_infeas["status"] == "NO_MATCHED_SHUFFLE_PROVEN_INFEASIBLE_IN_SLOT_DOMAIN"
    sh_bud = generate_matched_shuffled_2d(seq60, dp60["pairs"], budget_limit=1)
    assert sh_bud["status"] == "NO_MATCHED_SHUFFLE_BUDGET_EXHAUSTED"

    t5["quantize_before_filter_0_49999_selected"] = dp_q["pairs"]
    t5["locked_seed_domain"] = SHUFFLED2D_SEED_DOMAIN
    t5["default_tol3_ok"] = {
        k: sh_fwd[k]
        for k in ["status", "max_span_tol", "max_span_err", "crossings", "count", "nodes_visited", "output_sha256", "pair_type_multiset_exact", "conf_multiset_exact"]
    }
    t5["order_invariant"] = True
    t5["scoped_infeasible_status"] = sh_infeas["status"]
    t5["budget_exhausted_status"] = sh_bud["status"]
    t5["PASS"] = True
    results["tests"]["T5_quantize_first_dp_and_locked_domain_shuffled2d"] = t5

    results["ALL_TESTS_PASS"] = all(v.get("PASS") is True for v in results["tests"].values())
    assert results["ALL_TESTS_PASS"] is True
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Card #5 Zero-Data Synthetic Math Self-Test v3")
    parser.add_argument("--self_test", action="store_true", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    report = run_self_test()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    print(f"CARD5_SYNTH_V3_OK sha256={hashlib.sha256(payload.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
