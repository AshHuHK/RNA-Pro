#!/usr/bin/env python3
"""Phase 5 Card #2C Stage-1a: Zero-GPU Read-Only Checkpoint Spectrum & Conditioning-Layer Audit of protenix-v2.pt.

Strictly implements:
  - PHASE5_CARD2C_STAGE1A_CKPT_SPECTRUM_PRELOCK_v1.md (`fc3753ac...`)
  - Codex #1 §101 execution conditions:
      * Single target file anchored by SHA-256 `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`
      * CPU-only (`CUDA_VISIBLE_DEVICES=""`), `UID 65534` (`nobody`), non-optimized (`-O` rejected), single-thread
      * `torch.load(..., map_location="cpu", weights_only=True, mmap=True)` (fail-closed, NO fallback)
      * Single leading `"module."` prefix stripping with collision/non-tensor/missing-key/non-finite abort
      * Zero model instantiation, zero forward passes, zero writes, zero real targets/GPU/eval
      * Exact cross-layer width derivation & verification from measured `c_z`
      * Row-0-subtracted FP64 centering (`X0 = X - X[0:1]`; `Xc = X0 - X0.mean(0)`) avoiding 0.1 rounding rank-1 bug
      * Strict `>` comparisons on 5 pre-locked FP64/FP32 numerical-rank thresholds
      * Forced dimensionality overlap disclosure `max(0, r_A + r_B - c)` + strict z_trunk vs pair_z coordinate hygiene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
DEFAULT_CKPT = ROOT / "Protenix" / "checkpoint" / "protenix-v2.pt"
EXPECTED_BASE_CKPT_SHA256 = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
C2C = ROOT / "RFM_rnp_exec" / "phase5_card2c_trunk_path"
PRELOCK_SHA256 = "fc3753ac0c0a372e49e97c9b9d6b80b1f9dbfc12854cee386b177c437da251de"

EPS_FP64 = float(np.finfo(np.float64).eps)  # 2.220446049250313e-16
EPS_FP32 = float(np.finfo(np.float32).eps)  # 1.1920928955078125e-07


def _reject_optimized_mode() -> None:
    if not __debug__ or getattr(sys.flags, "optimize", 0) != 0:
        raise RuntimeError("Python -O/-OO optimization mode is forbidden.")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_tensor_prefix16(t: torch.Tensor) -> str:
    # Raw byte representation (safe for fp16/bf16/fp32/fp64 via uint8 view!)
    tc = t.detach().cpu().contiguous()
    raw_bytes = tc.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(str(tc.dtype).encode("ascii"))
    h.update(repr(tuple(tc.shape)).encode("ascii"))
    h.update(raw_bytes)
    return h.hexdigest()[:16]


def load_model_state_dict_strict(
    ckpt_path: Path,
    *,
    expected_sha256: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Fail-closed CPU read-only loader matching protenix_card2_engine.py:180-183 with collision checks."""
    _require(ckpt_path.exists() and ckpt_path.is_file(), f"Checkpoint missing or not file: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    if expected_sha256 is not None:
        _require(actual_sha == expected_sha256,
                 f"Checkpoint SHA-256 mismatch: {actual_sha} != {expected_sha256}")

    # Strictly weights_only=True, CPU, mmap=True; NEVER fall back to weights_only=False!
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    _require(isinstance(obj, Mapping), f"Checkpoint top-level is not a mapping: {type(obj).__name__}")
    top_keys = sorted(str(k) for k in obj.keys())
    _require("model" in obj and isinstance(obj["model"], Mapping),
             f"Checkpoint missing mapping 'model'; top_keys={top_keys}")

    raw_model = obj["model"]
    sd: Dict[str, torch.Tensor] = {}
    n_prefixed = 0
    n_unprefixed = 0
    for rk, v in raw_model.items():
        _require(isinstance(rk, str), f"Non-string key in model dict: {type(rk).__name__}")
        _require(isinstance(v, torch.Tensor), f"Non-tensor entry in model dict for key '{rk}': {type(v).__name__}")
        if rk.startswith("module."):
            sk = rk.removeprefix("module.")
            n_prefixed += 1
        else:
            sk = rk
            n_unprefixed += 1
        _require(sk not in sd, f"Key collision after stripping 'module.' prefix: '{sk}' (from '{rk}')")
        sd[sk] = v

    meta = {
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": actual_sha,
        "ckpt_size_bytes": int(ckpt_path.stat().st_size),
        "top_level_keys": top_keys,
        "n_total_model_tensors": len(sd),
        "n_module_prefixed_keys": n_prefixed,
        "n_unprefixed_keys": n_unprefixed,
    }
    return sd, meta


def summarize_raw_tensor(name: str, t: torch.Tensor) -> Dict[str, Any]:
    """Raw-dtype finiteness, exact-zero & magnitude summary BEFORE any FP64 upcast."""
    td = t.detach().cpu()
    numel = int(td.numel())
    n_nonfinite = int((~torch.isfinite(td)).sum().item()) if td.is_floating_point() else 0
    if n_nonfinite > 0:
        raise ValueError(f"Non-finite values detected in raw tensor '{name}': n_nonfinite={n_nonfinite}")

    t64 = td.to(torch.float64)
    abs_raw = td.abs() if td.is_floating_point() else t64.abs()
    n_zero = int((td == 0).sum().item())
    frac_zero = float(n_zero / numel) if numel > 0 else 0.0
    is_zero = (n_zero == numel)
    max_abs = 0.0 if is_zero else float(t64.abs().max().item())
    if is_zero:
        min_abs_nz = None
    else:
        nz = t64.abs()[td != 0]
        min_abs_nz = float(nz.min().item())
    frob = 0.0 if is_zero else float(torch.linalg.vector_norm(t64).item())

    return {
        "name": name,
        "shape": list(td.shape),
        "raw_dtype": str(td.dtype),
        "numel": numel,
        "n_nonfinite": n_nonfinite,
        "n_exact_zero": n_zero,
        "frac_exact_zero": frac_zero,
        "is_identically_zero": is_zero,
        "max_abs": max_abs,
        "min_abs_nonzero": min_abs_nz,
        "frobenius_norm_fp64": frob,
        "tensor_sha256_prefix16": sha256_tensor_prefix16(td),
    }


def center_rows_fp64_exact(w64: torch.Tensor) -> torch.Tensor:
    """Center along dim=0 (output bins) by subtracting row 0 first so constant columns become exact 0.0 (fixes 0.1 rounding bug)."""
    _require(w64.ndim == 2 and w64.dtype == torch.float64, "center_rows_fp64_exact expects 2D float64 tensor")
    if w64.shape[0] <= 1:
        return torch.zeros_like(w64)
    w0 = w64 - w64[0:1, :]
    wc = w0 - w0.mean(dim=0, keepdim=True)
    # Explicitly zero columns where all entries in raw w64 were identical (guarantees exact 0.0)
    const_cols = (w0 == 0.0).all(dim=0)
    if bool(const_cols.any().item()):
        wc[:, const_cols] = 0.0
    return wc


def analyze_matrix_fp64_svd(name: str, w64: torch.Tensor, raw_summary: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Optional[torch.Tensor], int]:
    """Compute exact FP64 SVD, 5 pre-locked strict-`>` numerical ranks, energy effective rank, and row-space basis at rank_fp32_eps."""
    _require(w64.ndim == 2 and w64.dtype == torch.float64, f"Expected 2D float64 matrix for {name}, got {w64.shape} {w64.dtype}")
    _require(bool(torch.isfinite(w64).all().item()), f"Non-finite values in derived FP64 matrix {name}")
    m, n = int(w64.shape[0]), int(w64.shape[1])
    is_zero = bool((w64 == 0.0).all().item())
    frob = 0.0 if is_zero else float(torch.linalg.vector_norm(w64).item())

    if is_zero:
        out = {
            "name": name,
            "shape": [m, n],
            "is_identically_zero": True,
            "frobenius_norm_fp64": 0.0,
            "s_max": 0.0,
            "s_min": 0.0,
            "s_median": 0.0,
            "condition_number": None,
            "effective_rank_energy": None,
            "ranks": {
                "rank_fp64_eps": 0,
                "rank_fp32_eps": 0,
                "rank_rel_1e5": 0,
                "rank_rel_1e3": 0,
                "rank_rel_1e2": 0,
            },
            "thresholds": {
                "tol_fp64_eps": 0.0,
                "tol_fp32_eps": 0.0,
                "tol_rel_1e5": 0.0,
                "tol_rel_1e3": 0.0,
                "tol_rel_1e2": 0.0,
            },
            "singular_values_top10": [],
            "singular_values_bottom10": [],
            "singular_values_full": ([0.0] * min(m, n)) if min(m, n) <= 64 else None,
        }
        if raw_summary is not None:
            out["raw_tensor_summary"] = raw_summary
        return out, None, 0

    _, s, vh = torch.linalg.svd(w64, full_matrices=False)
    s_np = s.detach().cpu().numpy().astype(np.float64)
    s_max = float(s_np[0])
    s_min = float(s_np[-1])
    s_med = float(np.median(s_np))
    cond = (s_max / s_min) if s_min > 0.0 else None

    # Energy entropy effective rank strictly over p > 0 terms
    e = s_np * s_np
    e_sum = float(e.sum())
    if e_sum > 0.0:
        p = e / e_sum
        p_pos = p[p > 0.0]
        eff_rank = float(math.exp(float(-(p_pos * np.log(p_pos)).sum())))
    else:
        eff_rank = None

    mn_max = float(max(m, n))
    tols = {
        "tol_fp64_eps": mn_max * EPS_FP64 * s_max,
        "tol_fp32_eps": mn_max * EPS_FP32 * s_max,
        "tol_rel_1e5": 1e-5 * s_max,
        "tol_rel_1e3": 1e-3 * s_max,
        "tol_rel_1e2": 1e-2 * s_max,
    }
    ranks = {
        "rank_fp64_eps": int((s_np > tols["tol_fp64_eps"]).sum()),
        "rank_fp32_eps": int((s_np > tols["tol_fp32_eps"]).sum()),
        "rank_rel_1e5": int((s_np > tols["tol_rel_1e5"]).sum()),
        "rank_rel_1e3": int((s_np > tols["tol_rel_1e3"]).sum()),
        "rank_rel_1e2": int((s_np > tols["tol_rel_1e2"]).sum()),
    }
    r32 = ranks["rank_fp32_eps"]
    basis_row = vh[:r32, :].clone() if r32 > 0 else None

    out = {
        "name": name,
        "shape": [m, n],
        "is_identically_zero": False,
        "frobenius_norm_fp64": frob,
        "s_max": s_max,
        "s_min": s_min,
        "s_median": s_med,
        "condition_number": cond,
        "effective_rank_energy": eff_rank,
        "ranks": ranks,
        "thresholds": tols,
        "singular_values_top10": [float(x) for x in s_np[:10]],
        "singular_values_bottom10": [float(x) for x in s_np[-10:]],
        "singular_values_full": ([float(x) for x in s_np] if min(m, n) <= 64 else None),
    }
    if raw_summary is not None:
        out["raw_tensor_summary"] = raw_summary
    return out, basis_row, r32


def compute_subspace_alignment_fp64(
    label: str,
    coord_space: str,
    u_a: Optional[torch.Tensor],
    r_a: int,
    u_b: Optional[torch.Tensor],
    r_b: int,
    ambient_dim: int,
) -> Dict[str, Any]:
    """Compute principal cosines & directional energy coverage between two row-spaces in the SAME coordinate space."""
    if u_a is None or u_b is None or r_a == 0 or r_b == 0:
        return {
            "label": label,
            "coordinate_space": coord_space,
            "skipped_due_to_zero_rank": True,
            "r_a": r_a,
            "r_b": r_b,
            "ambient_dim": ambient_dim,
        }
    _require(u_a.shape == (r_a, ambient_dim) and u_b.shape == (r_b, ambient_dim),
             f"Coordinate space dimension mismatch in {label}: {tuple(u_a.shape)} vs {tuple(u_b.shape)} (ambient {ambient_dim})")
    cross = u_a @ u_b.T  # [r_a, r_b]
    cos_vals = torch.linalg.svdvals(cross).clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float64)
    sq_sum = float((cos_vals * cos_vals).sum())
    coverage_a_by_b = sq_sum / float(r_a)
    forced_unit = max(0, r_a + r_b - ambient_dim)
    trivial_full_b = (r_b == ambient_dim)
    return {
        "label": label,
        "coordinate_space": coord_space,
        "skipped_due_to_zero_rank": False,
        "r_a": r_a,
        "r_b": r_b,
        "ambient_dim": ambient_dim,
        "forced_unit_cosines_by_dimensionality": forced_unit,
        "target_subspace_fills_ambient_trivial_coverage_1": trivial_full_b,
        "coverage_fraction_of_A_by_B": coverage_a_by_b,
        "principal_cosines_max": float(cos_vals[0]),
        "principal_cosines_min": float(cos_vals[-1]),
        "principal_cosines_median": float(np.median(cos_vals)),
        "principal_cosines_top10": [float(x) for x in cos_vals[:10]],
        "principal_cosines_bottom10": [float(x) for x in cos_vals[-10:]],
        "non_causal_note": (
            "Purely descriptive entry-layer linear geometry; forced_unit_cosines = max(0, r_a+r_b-c). "
            "When r_b == ambient_dim, coverage is identically 1.0 by dimensionality alone and is NOT evidence of learned alignment or functional coupling."
        ),
    }


def audit_state_dict_spectrum(
    sd: Mapping[str, torch.Tensor],
    ckpt_meta: Mapping[str, Any],
    *,
    is_synthetic_smoke: bool = False,
) -> Dict[str, Any]:
    """Audit all pre-locked Stage-1a conditioning & readout tensors with strict cross-layer dimensional checks."""
    zero_matrices: List[str] = []

    def _get(key: str) -> torch.Tensor:
        _require(key in sd, f"Missing required source-defined parameter key: '{key}'")
        return sd[key]

    def _audit_2d(key: str) -> Tuple[Dict[str, Any], Optional[torch.Tensor], int, torch.Tensor]:
        t = _get(key)
        _require(t.ndim == 2, f"Expected 2D matrix for '{key}', got shape {list(t.shape)}")
        rs = summarize_raw_tensor(key, t)
        w64 = t.detach().cpu().to(torch.float64)
        sp, basis, r32 = analyze_matrix_fp64_svd(key, w64, raw_summary=rs)
        if sp["is_identically_zero"]:
            zero_matrices.append(key)
        return sp, basis, r32, w64

    def _audit_1d(key: str) -> Tuple[Dict[str, Any], torch.Tensor]:
        t = _get(key)
        _require(t.ndim == 1, f"Expected 1D tensor for '{key}', got shape {list(t.shape)}")
        rs = summarize_raw_tensor(key, t)
        return rs, t.detach().cpu().to(torch.float64)

    # 1. Distogram Head (`head.py:33-56`) — derive measured `c_z` here!
    dist_w_sp, u_dist_raw, r_dist_raw, w_dist64 = _audit_2d("distogram_head.linear.weight")
    dist_b_rs, _ = _audit_1d("distogram_head.linear.bias")
    out_bins, c_z = int(w_dist64.shape[0]), int(w_dist64.shape[1])
    _require(int(dist_b_rs["shape"][0]) == out_bins,
             f"distogram_head.linear.bias len {dist_b_rs['shape'][0]} != out_bins {out_bins}")
    w_dist_cent64 = center_rows_fp64_exact(w_dist64)
    dist_cent_sp, u_dist_cent, r_dist_cent = analyze_matrix_fp64_svd("distogram_head.linear.weight__bin_mean_centered", w_dist_cent64)
    if dist_cent_sp["is_identically_zero"]:
        zero_matrices.append("distogram_head.linear.weight__bin_mean_centered")

    # 2. Diffusion Conditioning (`diffusion.py:55-107`) — strict cross-layer width checks against measured `c_z`!
    dc_ln_rs, dc_ln64 = _audit_1d("diffusion_module.diffusion_conditioning.layernorm_z.weight")
    dc_w_sp, _, _, w_dc64 = _audit_2d("diffusion_module.diffusion_conditioning.linear_no_bias_z.weight")
    _require(w_dc64.shape == (c_z, 2 * c_z),
             f"Cross-layer dim mismatch: diffusion_conditioning.linear_no_bias_z shape {list(w_dc64.shape)} != [{c_z}, {2*c_z}]")
    _require(dc_ln64.shape == (2 * c_z,),
             f"Cross-layer dim mismatch: diffusion_conditioning.layernorm_z.weight shape {list(dc_ln64.shape)} != [{2*c_z}]")

    w_dc_z64 = w_dc64[:, :c_z]
    w_dc_relpe64 = w_dc64[:, c_z:]
    w_dc_z_ln64 = w_dc_z64 * dc_ln64[:c_z][None, :]
    dc_z_sp, u_dc_z, r_dc_z = analyze_matrix_fp64_svd("diffusion_conditioning.linear_no_bias_z__z_trunk_half", w_dc_z64)
    dc_relpe_sp, _, _ = analyze_matrix_fp64_svd("diffusion_conditioning.linear_no_bias_z__relpe_half", w_dc_relpe64)
    dc_z_ln_sp, u_dc_z_ln, r_dc_z_ln = analyze_matrix_fp64_svd("diffusion_conditioning.linear_no_bias_z__z_trunk_half_ln_gain_weighted", w_dc_z_ln64)
    for k_der, sp_der in [
        ("diffusion_conditioning.linear_no_bias_z__z_trunk_half", dc_z_sp),
        ("diffusion_conditioning.linear_no_bias_z__relpe_half", dc_relpe_sp),
        ("diffusion_conditioning.linear_no_bias_z__z_trunk_half_ln_gain_weighted", dc_z_ln_sp),
    ]:
        if sp_der["is_identically_zero"]:
            zero_matrices.append(k_der)

    # Transition z1 & z2 full enumeration (including layernorm1.bias if present!)
    transitions_out: Dict[str, Any] = {}
    for tz in ("transition_z1", "transition_z2"):
        pfx = f"diffusion_module.diffusion_conditioning.{tz}."
        tz_keys = sorted(k for k in sd.keys() if k.startswith(pfx))
        _require(len(tz_keys) > 0, f"Missing all keys under {pfx}")
        tz_rec: Dict[str, Any] = {}
        for k in tz_keys:
            t = sd[k]
            if t.ndim == 2:
                sp, _, _, _ = _audit_2d(k)
                tz_rec[k] = sp
            elif t.ndim == 1:
                rs, _ = _audit_1d(k)
                tz_rec[k] = rs
            else:
                tz_rec[k] = summarize_raw_tensor(k, t)
        transitions_out[tz] = tz_rec

    # 3. AtomAttentionEncoder (`transformer.py:675-685, 805-820`) — strict cross-layer width check!
    atom_ln_z_rs, atom_ln_z64 = _audit_1d("diffusion_module.atom_attention_encoder.layernorm_z.weight")
    atom_w_z_sp, u_atom_z, r_atom_z, w_atom_z64 = _audit_2d("diffusion_module.atom_attention_encoder.linear_no_bias_z.weight")
    _require(int(w_atom_z64.shape[1]) == c_z and atom_ln_z64.shape == (c_z,),
             f"Cross-layer dim mismatch in atom_attention_encoder z: W={list(w_atom_z64.shape)}, ln={list(atom_ln_z64.shape)}, expected c_z={c_z}")
    atom_ln_s_rs, atom_ln_s64 = _audit_1d("diffusion_module.atom_attention_encoder.layernorm_s.weight")
    atom_w_s_sp, _, _, w_atom_s64 = _audit_2d("diffusion_module.atom_attention_encoder.linear_no_bias_s.weight")
    _require(int(w_atom_s64.shape[1]) == int(atom_ln_s64.shape[0]),
             f"atom_attention_encoder s dim mismatch: W={list(w_atom_s64.shape)}, ln={list(atom_ln_s64.shape)}")

    # 4. DiffusionTransformer blocks (`transformer.py:96, 186-191`) — discover ALL blocks.* indices!
    blk_pat = re.compile(r"^diffusion_module\.diffusion_transformer\.blocks\.(\d+)\.")
    blk_indices = sorted({int(m.group(1)) for k in sd.keys() if (m := blk_pat.match(k))})
    _require(len(blk_indices) > 0, "No diffusion_module.diffusion_transformer.blocks.* keys found!")
    _require(blk_indices == list(range(len(blk_indices))),
             f"Non-contiguous DiffusionTransformer block indices: {blk_indices}")

    dt_blocks: List[Dict[str, Any]] = []
    dt_w_rows: List[torch.Tensor] = []
    for bi in blk_indices:
        k_ln = f"diffusion_module.diffusion_transformer.blocks.{bi}.attention_pair_bias.layernorm_z.weight"
        k_w = f"diffusion_module.diffusion_transformer.blocks.{bi}.attention_pair_bias.linear_nobias_z.weight"
        bl_ln_rs, bl_ln64 = _audit_1d(k_ln)
        bl_w_sp, _, _, bl_w64 = _audit_2d(k_w)
        _require(int(bl_w64.shape[1]) == c_z and bl_ln64.shape == (c_z,),
                 f"Cross-layer dim mismatch on DT block {bi}: W={list(bl_w64.shape)}, ln={list(bl_ln64.shape)}, c_z={c_z}")
        dt_w_rows.append(bl_w64)
        dt_blocks.append({
            "block_idx": bi,
            "layernorm_z": bl_ln_rs,
            "linear_nobias_z": bl_w_sp,
        })
    w_dt_stacked64 = torch.cat(dt_w_rows, dim=0)
    dt_stacked_sp, u_dt_stacked, r_dt_stacked = analyze_matrix_fp64_svd(
        f"diffusion_transformer.all_{len(blk_indices)}_blocks.attention_pair_bias.linear_nobias_z__stacked",
        w_dt_stacked64,
    )

    # 5. ConfidenceHead pair readouts (`confidence.py:90-132`)
    conf_out: Dict[str, Any] = {}
    for ck_w, ck_ln in [
        ("confidence_head.linear_no_bias_pae.weight", "confidence_head.pae_ln.weight"),
        ("confidence_head.linear_no_bias_pde.weight", "confidence_head.pde_ln.weight"),
    ]:
        cw_sp, _, _, cw64 = _audit_2d(ck_w)
        cln_rs, cln64 = _audit_1d(ck_ln)
        _require(int(cw64.shape[1]) == c_z and cln64.shape == (c_z,),
                 f"Cross-layer dim mismatch in {ck_w}: W={list(cw64.shape)}, ln={list(cln64.shape)}, c_z={c_z}")
        conf_out[ck_w] = cw_sp
        conf_out[ck_ln] = cln_rs
        b_key = ck_ln.replace(".weight", ".bias")
        if b_key in sd:
            conf_out[b_key], _ = _audit_1d(b_key)

    # 6. Constraint embedder key enumeration
    ce_keys = sorted(k for k in sd.keys() if k.startswith("constraint_embedder."))

    # 7. Coordinate-Space-Isolated Subspace Alignment (Descriptive ONLY, Non-Causal!)
    subspace_geo = {
        "z_trunk_space": {
            "dist_centered_vs_dc_z_trunk_half": compute_subspace_alignment_fp64(
                "row(W_dist_centered) vs row(W_dc_z)", "z_trunk",
                u_dist_cent, r_dist_cent, u_dc_z, r_dc_z, c_z,
            ),
            "dist_centered_vs_dc_z_trunk_half_ln_gain_weighted": compute_subspace_alignment_fp64(
                "row(W_dist_centered) vs row(W_dc_z_ln)", "z_trunk",
                u_dist_cent, r_dist_cent, u_dc_z_ln, r_dc_z_ln, c_z,
            ),
            "note_dc_z_ln": "Gain-weighted half excludes joint LayerNorm([z_trunk, relpe]) mean and variance effects.",
        },
        "pair_z_space": {
            "atom_encoder_z_vs_dt_all_blocks_pair_bias_stacked": compute_subspace_alignment_fp64(
                "row(W_atom_z) vs row(W_dt_stacked)", "pair_z",
                u_atom_z, r_atom_z, u_dt_stacked, r_dt_stacked, c_z,
            ),
        },
    }

    return {
        "schema": "phase5_card2c_stage1a_ckpt_spectrum_v1",
        "is_synthetic_smoke": is_synthetic_smoke,
        "uid": os.getuid(),
        "script_sha256": sha256_file(Path(__file__)),
        "prelock_sha256": sha256_file(C2C / "PHASE5_CARD2C_STAGE1A_CKPT_SPECTRUM_PRELOCK_v1.md") if not is_synthetic_smoke else PRELOCK_SHA256,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "eps_fp64": EPS_FP64,
            "eps_fp32": EPS_FP32,
        },
        "checkpoint_metadata": dict(ckpt_meta),
        "measured_dimensions": {
            "c_z": c_z,
            "distogram_out_bins": out_bins,
            "atom_encoder_c_atompair": int(w_atom_z64.shape[0]),
            "atom_encoder_c_s": int(w_atom_s64.shape[1]),
            "atom_encoder_c_atom": int(w_atom_s64.shape[0]),
            "diffusion_transformer_n_blocks": len(blk_indices),
            "diffusion_transformer_n_heads_blk0": int(dt_w_rows[0].shape[0]),
            "cross_layer_width_consistency_verified": True,
        },
        "zero_matrices": sorted(set(zero_matrices)),
        "constraint_embedder_keys": {
            "count": len(ce_keys),
            "keys": ce_keys,
        },
        "distogram_head": {
            "linear_weight_raw": dist_w_sp,
            "linear_weight_bin_mean_centered": dist_cent_sp,
            "linear_bias": dist_b_rs,
        },
        "diffusion_conditioning": {
            "layernorm_z_weight": dc_ln_rs,
            "linear_no_bias_z_full": dc_w_sp,
            "linear_no_bias_z_trunk_half": dc_z_sp,
            "linear_no_bias_z_relpe_half": dc_relpe_sp,
            "linear_no_bias_z_trunk_half_ln_gain_weighted": dc_z_ln_sp,
            "transitions": transitions_out,
        },
        "atom_attention_encoder": {
            "layernorm_z_weight": atom_ln_z_rs,
            "linear_no_bias_z_weight": atom_w_z_sp,
            "layernorm_s_weight": atom_ln_s_rs,
            "linear_no_bias_s_weight": atom_w_s_sp,
        },
        "diffusion_transformer_pair_bias": {
            "n_blocks": len(dt_blocks),
            "n_zero_blocks": sum(b["linear_nobias_z"]["is_identically_zero"] for b in dt_blocks),
            "block_rank_fp32_eps_min_max": [
                min(b["linear_nobias_z"]["ranks"]["rank_fp32_eps"] for b in dt_blocks),
                max(b["linear_nobias_z"]["ranks"]["rank_fp32_eps"] for b in dt_blocks),
            ],
            "block_frob_min_max": [
                min(b["linear_nobias_z"]["frobenius_norm_fp64"] for b in dt_blocks),
                max(b["linear_nobias_z"]["frobenius_norm_fp64"] for b in dt_blocks),
            ],
            "stacked_all_blocks": dt_stacked_sp,
            "per_block": dt_blocks,
        },
        "confidence_head_pair_readouts": conf_out,
        "subspace_alignment_descriptive_non_causal": subspace_geo,
        "interpretive_boundaries": [
            "Strictly read-only CPU tensor weight audit; zero model instantiation, zero forward passes, zero real targets, zero GPU.",
            "Single-layer non-zero norms, numerical ranks, and linear subspace overlaps do NOT prove end-to-end functional coupling through LayerNorm, Transition MLPs, DiffusionTransformer, or 200-step sampling.",
            "LayerNorm gains initialize to 1; only the linear maps noted in upstream source used zero-initialization.",
            "Subspace alignment reports forced_unit_cosines = max(0, r_a + r_b - c); when r_b == c_z, coverage = 1.0 identically by dimensionality alone.",
        ],
    }


# ---------------------------------------------------------------------------
# Pure Synthetic CPU Smoke Test (ZERO access to real protenix-v2.pt!)
# ---------------------------------------------------------------------------

def _make_synth_ckpt_dict(c_z: int = 8, bins: int = 6, n_blk: int = 2, atom_zero: bool = False) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(20261229)
    # Build W_dist with rank 3 + independent constant-across-bins direction => raw rank 4, centered rank 3!
    u_r = torch.randn((bins, 3), generator=g, dtype=torch.float64)
    u_r = u_r - u_r.mean(dim=0, keepdim=True)  # centered columns
    v_r = torch.randn((3, c_z), generator=g, dtype=torch.float64)
    v_const = torch.randn((1, c_z), generator=g, dtype=torch.float64)
    # Project v_const orthogonal to v_r so adding constant bin row strictly increases rank by +1!
    q_r, _ = torch.linalg.qr(v_r.T)  # [c_z, 3]
    v_const = v_const - (v_const @ q_r) @ q_r.T
    w_dist = (u_r @ v_r + torch.ones((bins, 1), dtype=torch.float64) @ v_const).float()

    sd: Dict[str, torch.Tensor] = {
        "module.distogram_head.linear.weight": w_dist,
        "module.distogram_head.linear.bias": torch.randn((bins,), generator=g),
        "module.diffusion_module.diffusion_conditioning.layernorm_z.weight": torch.ones((2 * c_z,)),
        "module.diffusion_module.diffusion_conditioning.linear_no_bias_z.weight": torch.randn((c_z, 2 * c_z), generator=g),
        "module.diffusion_module.diffusion_conditioning.transition_z1.layernorm1.weight": torch.ones((c_z,)),
        "module.diffusion_module.diffusion_conditioning.transition_z1.layernorm1.bias": torch.zeros((c_z,)),
        "module.diffusion_module.diffusion_conditioning.transition_z1.linear_no_bias_a.weight": torch.randn((2 * c_z, c_z), generator=g),
        "module.diffusion_module.diffusion_conditioning.transition_z2.layernorm1.weight": torch.ones((c_z,)),
        "module.diffusion_module.diffusion_conditioning.transition_z2.layernorm1.bias": torch.zeros((c_z,)),
        "module.diffusion_module.diffusion_conditioning.transition_z2.linear_no_bias_a.weight": torch.randn((2 * c_z, c_z), generator=g),
        "module.diffusion_module.atom_attention_encoder.layernorm_z.weight": torch.ones((c_z,)),
        "module.diffusion_module.atom_attention_encoder.linear_no_bias_z.weight": (
            torch.zeros((4, c_z)) if atom_zero else torch.randn((4, c_z), generator=g)
        ),
        "module.diffusion_module.atom_attention_encoder.layernorm_s.weight": torch.ones((6,)),
        "module.diffusion_module.atom_attention_encoder.linear_no_bias_s.weight": torch.randn((4, 6), generator=g),
        "module.confidence_head.pae_ln.weight": torch.ones((c_z,)),
        "module.confidence_head.pae_ln.bias": torch.zeros((c_z,)),
        "module.confidence_head.linear_no_bias_pae.weight": torch.randn((5, c_z), generator=g),
        "module.confidence_head.pde_ln.weight": torch.ones((c_z,)),
        "module.confidence_head.pde_ln.bias": torch.zeros((c_z,)),
        "module.confidence_head.linear_no_bias_pde.weight": torch.randn((5, c_z), generator=g),
    }
    for bi in range(n_blk):
        sd[f"module.diffusion_module.diffusion_transformer.blocks.{bi}.attention_pair_bias.layernorm_z.weight"] = torch.ones((c_z,))
        sd[f"module.diffusion_module.diffusion_transformer.blocks.{bi}.attention_pair_bias.linear_nobias_z.weight"] = torch.randn((4, c_z), generator=g)
    return sd


def run_smoke_test(smoke_out: Optional[Path] = None, require_nobody: bool = False) -> Dict[str, Any]:
    _reject_optimized_mode()
    uid = os.getuid()
    if require_nobody:
        _require(uid == 65534, f"Expected UID 65534 (nobody), got {uid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "Smoke test must run CPU-only")
    torch.set_num_threads(1)

    checks: Dict[str, Any] = {"uid": uid}

    # 1) Constant-0.1 FP64 rounding counterexample (Codex #1 §101!) -> MUST yield exact rank 0 after centering!
    w_const01 = torch.full((3, 2), 0.1, dtype=torch.float64)
    wc_const01 = center_rows_fp64_exact(w_const01)
    sp_const01, _, r_const01 = analyze_matrix_fp64_svd("const_0p1_centered", wc_const01)
    _require(sp_const01["is_identically_zero"] is True and r_const01 == 0
             and sp_const01["condition_number"] is None and sp_const01["effective_rank_energy"] is None,
             f"0.1 constant centering bug not eliminated: {sp_const01}")
    checks["const_0p1_centering_exact_zero_rank"] = "PASS"

    # 2) Rank-preserving vs rank-dropping centered matrices
    w_rp = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]], dtype=torch.float64)
    sp_rp_raw, _, r_rp_raw = analyze_matrix_fp64_svd("rp_raw", w_rp)
    sp_rp_c, _, r_rp_c = analyze_matrix_fp64_svd("rp_cent", center_rows_fp64_exact(w_rp))
    _require(r_rp_raw == 2 and r_rp_c == 2, f"Expected rank-preserving 2->2, got {r_rp_raw}->{r_rp_c}")
    checks["rank_preserving_centering_2_to_2"] = "PASS"

    # 3) Subspace alignment verification: orthogonal (cov=0), nested unequal rank (cov=1), forced unit cosines!
    eye6 = torch.eye(6, dtype=torch.float64)
    al_orth = compute_subspace_alignment_fp64("orth", "z_trunk", eye6[:2], 2, eye6[2:5], 3, 6)
    al_nest = compute_subspace_alignment_fp64("nested", "z_trunk", eye6[:2], 2, eye6[:4], 4, 6)
    al_forc = compute_subspace_alignment_fp64("forced", "z_trunk", eye6[:4], 4, eye6[2:6], 4, 6)
    _require(abs(al_orth["coverage_fraction_of_A_by_B"]) <= 1e-12 and al_orth["forced_unit_cosines_by_dimensionality"] == 0, "Orth failed")
    _require(abs(al_nest["coverage_fraction_of_A_by_B"] - 1.0) <= 1e-12 and al_nest["forced_unit_cosines_by_dimensionality"] == 0, "Nested failed")
    _require(al_forc["forced_unit_cosines_by_dimensionality"] == 2 and abs(al_forc["coverage_fraction_of_A_by_B"] - 0.5) <= 1e-12, "Forced failed")
    checks["subspace_alignment_orth_nested_forced"] = "PASS"

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)

        # 4) Happy path + rank-dropping W_dist (4 -> 3) + identically-zero matrix listed cleanly!
        sd_ok = _make_synth_ckpt_dict(c_z=8, bins=6, n_blk=2, atom_zero=True)
        p_ok = tmp / "ok.pt"
        torch.save({"model": sd_ok, "step": 100}, p_ok)
        ok_sha = sha256_file(p_ok)
        loaded_sd, meta = load_model_state_dict_strict(p_ok, expected_sha256=ok_sha)
        rep = audit_state_dict_spectrum(loaded_sd, meta, is_synthetic_smoke=True)
        _require(rep["distogram_head"]["linear_weight_raw"]["ranks"]["rank_fp32_eps"] == 4
                 and rep["distogram_head"]["linear_weight_bin_mean_centered"]["ranks"]["rank_fp32_eps"] == 3,
                 "Expected rank-dropping 4 -> 3 on synthetic W_dist")
        _require("diffusion_module.atom_attention_encoder.linear_no_bias_z.weight" in rep["zero_matrices"]
                 and rep["atom_attention_encoder"]["linear_no_bias_z_weight"]["condition_number"] is None
                 and rep["atom_attention_encoder"]["linear_no_bias_z_weight"]["effective_rank_energy"] is None
                 and rep["subspace_alignment_descriptive_non_causal"]["pair_z_space"]["atom_encoder_z_vs_dt_all_blocks_pair_bias_stacked"]["skipped_due_to_zero_rank"] is True,
                 "Identically-zero matrix handling failed")
        checks["happy_path_rank_drop_4_to_3_and_zero_matrix"] = "PASS"

        # 5) Fail-closed negative rejections (9 distinct failures!)
        neg: Dict[str, str] = {}
        def _expect_fail(nm: str, fn) -> None:
            try:
                fn()
            except ValueError as e:
                neg[nm] = str(e)
                return
            raise AssertionError(f"Negative test {nm} was NOT rejected!")

        # 5a) Wrong SHA
        _expect_fail("wrong_sha256", lambda: load_model_state_dict_strict(p_ok, expected_sha256="0" * 64))
        # 5b) Missing 'model'
        p_nm = tmp / "no_model.pt"; torch.save({"other": {}}, p_nm)
        _expect_fail("missing_model_key", lambda: load_model_state_dict_strict(p_nm))
        # 5c) Prefix collision after stripping 'module.'
        sd_col = dict(sd_ok); sd_col["distogram_head.linear.weight"] = sd_ok["module.distogram_head.linear.weight"].clone()
        p_col = tmp / "col.pt"; torch.save({"model": sd_col}, p_col)
        _expect_fail("module_prefix_collision", lambda: load_model_state_dict_strict(p_col))
        # 5d) Non-tensor value inside model dict
        sd_nt = dict(sd_ok); sd_nt["module.bad_key"] = "not_a_tensor"
        p_nt = tmp / "nt.pt"; torch.save({"model": sd_nt}, p_nt)
        _expect_fail("non_tensor_value", lambda: load_model_state_dict_strict(p_nt))
        # 5e) Missing required key
        sd_mk = dict(sd_ok); del sd_mk["module.distogram_head.linear.bias"]
        p_mk = tmp / "mk.pt"; torch.save({"model": sd_mk}, p_mk)
        _expect_fail("missing_required_key", lambda: audit_state_dict_spectrum(*load_model_state_dict_strict(p_mk), is_synthetic_smoke=True))
        # 5f) Cross-layer width mismatch (W_dc wrong shape [8, 15] or [8, 14])
        sd_wm = dict(sd_ok); sd_wm["module.diffusion_module.diffusion_conditioning.linear_no_bias_z.weight"] = torch.randn(8, 14)
        p_wm = tmp / "wm.pt"; torch.save({"model": sd_wm}, p_wm)
        _expect_fail("cross_layer_width_mismatch", lambda: audit_state_dict_spectrum(*load_model_state_dict_strict(p_wm), is_synthetic_smoke=True))
        # 5g) Block missing BOTH pair-bias keys while other block keys exist!
        sd_bm = dict(sd_ok)
        del sd_bm["module.diffusion_module.diffusion_transformer.blocks.1.attention_pair_bias.layernorm_z.weight"]
        del sd_bm["module.diffusion_module.diffusion_transformer.blocks.1.attention_pair_bias.linear_nobias_z.weight"]
        sd_bm["module.diffusion_module.diffusion_transformer.blocks.1.dummy_other.weight"] = torch.ones(2)
        p_bm = tmp / "bm.pt"; torch.save({"model": sd_bm}, p_bm)
        _expect_fail("dt_block_missing_both_pair_bias_keys", lambda: audit_state_dict_spectrum(*load_model_state_dict_strict(p_bm), is_synthetic_smoke=True))
        # 5h) NaN value inside audited tensor
        sd_nan = dict(sd_ok); t_nan = sd_ok["module.distogram_head.linear.weight"].clone(); t_nan[0, 0] = float("nan")
        sd_nan["module.distogram_head.linear.weight"] = t_nan
        p_nan = tmp / "nan.pt"; torch.save({"model": sd_nan}, p_nan)
        _expect_fail("nan_in_audited_tensor", lambda: audit_state_dict_spectrum(*load_model_state_dict_strict(p_nan), is_synthetic_smoke=True))
        checks["negative_rejections"] = {"count": len(neg), "cases": neg}

    # 6) Python -O rejection
    r_opt = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--smoke_test"], capture_output=True, text=True)
    _require(r_opt.returncode != 0 and "optimization" in (r_opt.stderr + r_opt.stdout).lower(), "Failed to reject -O")
    checks["python_dash_O_rejected"] = {"rc": r_opt.returncode, "passed": True}

    checks["ALL_STAGE1A_SMOKE_TESTS_PASSED"] = True
    if smoke_out is not None:
        smoke_out.write_text(json.dumps(checks, indent=2))
    return checks


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #2C Stage-1a Read-Only Checkpoint Spectrum Audit")
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--smoke_out", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--expected_sha256", type=str, default=EXPECTED_BASE_CKPT_SHA256)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--require_nobody", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        res = run_smoke_test(smoke_out=args.smoke_out, require_nobody=args.require_nobody)
        print(json.dumps(res, indent=2))
        return

    uid = os.getuid()
    if args.require_nobody:
        _require(uid == 65534, f"Expected UID 65534 (nobody), got {uid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "Stage-1a real audit must run CPU-only with CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(1)
    if args.out is not None:
        _require(not args.out.exists() and not args.out.is_symlink(), f"Refusing to overwrite existing output: {args.out}")

    sd, meta = load_model_state_dict_strict(args.ckpt, expected_sha256=args.expected_sha256)
    rep = audit_state_dict_spectrum(sd, meta, is_synthetic_smoke=False)
    if args.out is not None:
        args.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({
        "schema": rep["schema"],
        "uid": rep["uid"],
        "ckpt_sha256": rep["checkpoint_metadata"]["ckpt_sha256"],
        "measured_dimensions": rep["measured_dimensions"],
        "zero_matrices": rep["zero_matrices"],
        "constraint_embedder_count": rep["constraint_embedder_keys"]["count"],
    }, indent=2))


if __name__ == "__main__":
    main()
